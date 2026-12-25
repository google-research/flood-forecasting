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
import ipaddress
import math
import os
import re
import shutil
import socket
import tempfile
import threading
import unicodedata
import urllib.parse
import uuid
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import pandas as pd
import shapely
import shapely.geometry
import xarray as xr
from shapely.geometry.base import BaseGeometry

from frontend.profile_manager import invalidate_zarr_inspect_cache
from openhydronet.multimet.utils.spatial import find_lat_lon_dims
from openhydronet.utils.file_paths import (
    is_dangerous_root,
    validate_safe_path_segment,
)

ALLOWED_REMOTE_SCHEMES: frozenset[str] = frozenset({'https', 'gs', 'gcs', 's3'})
MAX_POLYGON_VERTICES: int = 50_000
ZARR_FORMAT_V2: int = 2

SECONDS_PER_DAY: float = 86400.0
KELVIN_OFFSET: float = 273.15
PA_PER_KPA: float = 1000.0
HPA_PER_KPA: float = 10.0
MM_PER_M: float = 1000.0
J_PER_MJ: float = 1_000_000.0

KELVIN_UNITS: frozenset[str] = frozenset(
    {'k', 'kelvin', 'degk', 'deg_k', 'degree_kelvin', 'degrees_kelvin'}
)
KPA_UNITS: frozenset[str] = frozenset({'kpa', 'kilopascal', 'kilopascals'})
PA_UNITS: frozenset[str] = frozenset(
    {'pa', 'pascal', 'pascals', 'n m**-2', 'n m-2', 'n/m^2', 'n/m2'}
)
HPA_UNITS: frozenset[str] = frozenset(
    {
        'hpa',
        'mbar',
        'mb',
        'hectopascal',
        'hectopascals',
        'millibar',
        'millibars',
    }
)
RATE_MM_S_UNITS: frozenset[str] = frozenset(
    {
        'kg m**-2 s**-1',
        'kg m-2 s-1',
        'kg m^-2 s^-1',
        'kg/m2/s',
        'kg/m^2/s',
        'kg s-1 m-2',
        'mm/s',
        'mm s-1',
        'mm s**-1',
        'mm s^-1',
    }
)
RATE_M_S_UNITS: frozenset[str] = frozenset(
    {'m/s', 'm s-1', 'm s**-1', 'm s^-1'}
)
DEPTH_M_UNITS: frozenset[str] = frozenset(
    {'m', 'meter', 'meters', 'metre', 'metres'}
)
DEPTH_MM_UNITS: frozenset[str] = frozenset(
    {
        'mm',
        'millimeter',
        'millimeters',
        'millimetre',
        'millimetres',
        'kg m-2',
        'kg m**-2',
        'kg/m2',
        'kg/m^2',
    }
)
DAILY_M_UNITS: frozenset[str] = frozenset(
    {'m/day', 'm/d', 'm d-1', 'm day-1', 'm d**-1', 'm day**-1'}
)
JOULE_M2_UNITS: frozenset[str] = frozenset(
    {
        'j m**-2',
        'j m-2',
        'j/m^2',
        'j/m2',
        'j m^-2',
        'j m**-2 d**-1',
        'j/m^2/day',
        'j/m2/day',
    }
)
MJ_M2_UNITS: frozenset[str] = frozenset(
    {'mj m**-2', 'mj m-2', 'mj/m^2', 'mj/m2', 'mj m^-2'}
)

_REMOTE_CONNECT_TIMEOUT_S: float = 15.0
_REMOTE_READ_TIMEOUT_S: float = 60.0
_REMOTE_TOTAL_TIMEOUT_S: float = 120.0
_ASCII_MIN: int = 32
_ASCII_DEL: int = 127
_AREA_PROPERTY_KEYS: tuple[str, ...] = (
    'area_km2',
    'area',
    'basin_area',
    'SUB_AREA',
    'sub_area',
)
_BASIN_ID_PROPERTY_KEYS: tuple[str, ...] = (
    'basin_id',
    'catchment_id',
    'gauge_id',
    'HYBAS_ID',
    'hybas_id',
    'id',
)
_LOCALHOST_NAMES: frozenset[str] = frozenset(
    {'localhost', 'localhost.localdomain'}
)

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.RLock] = {}


def _has_control_or_whitespace(value: str) -> bool:
    """Return True if ``value`` contains ASCII/Unicode controls or spaces."""
    return any(
        ord(ch) < _ASCII_MIN
        or ord(ch) == _ASCII_DEL
        or ch.isspace()
        or unicodedata.category(ch)[0] == 'C'
        for ch in value
    )


def _system_boundary_roots() -> set[Path]:
    """Return filesystem/temp/home roots where symlink traversal stops."""
    roots: set[Path] = {Path('/')}
    for base in (Path.home(), Path(tempfile.gettempdir())):
        roots.add(base)
        with contextlib.suppress(OSError):
            roots.add(base.resolve())
    return roots


def _assert_no_user_symlinks(path: Path, *, label: str) -> None:
    """Reject ``path`` if it or any user-controlled ancestor is a symlink."""
    if path.is_symlink():
        raise ValueError(f'Refusing symlink {label}: {path}')
    stop_roots = _system_boundary_roots()
    cur = Path(os.path.abspath(path))  # noqa: PTH100
    while cur != cur.parent:
        if cur in stop_roots:
            break
        if cur.is_symlink():
            raise ValueError(f'Refusing symlink ancestor for {label}: {cur}')
        cur = cur.parent


def validate_output_dir(output_dir: Path | str) -> Path:
    """Validate an output directory path, rejecting roots and symlinks."""
    path = Path(output_dir)
    _assert_no_user_symlinks(path, label='output directory')
    if is_dangerous_root(path) or is_dangerous_root(path.resolve()):
        raise ValueError(f'Refusing dangerous root output directory: {path}')
    if path.exists() and not path.is_dir():
        raise ValueError(f'Output path exists and is not a directory: {path}')
    return path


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
        return (
            shapely.geometry.shape(raw_geom),
            feat_props,
            polygon_input.get('id'),
        )

    if 'type' in polygon_input and (
        'coordinates' in polygon_input or gtype in {'Polygon', 'MultiPolygon'}
    ):
        return shapely.geometry.shape(polygon_input), {}, None

    raise ValueError('Invalid GeoJSON dictionary structure.')


def _validate_polygon_geometry(geom: BaseGeometry) -> BaseGeometry:
    """Validate that ``geom`` is a bounded, valid, finite polygonal geometry."""
    poly_types = (shapely.geometry.Polygon, shapely.geometry.MultiPolygon)
    if not isinstance(geom, poly_types):
        raise TypeError(
            f'Geometry must be Polygon or MultiPolygon, got {geom.geom_type}.'
        )
    if geom.is_empty:
        raise ValueError('Polygon geometry must not be empty.')

    n_vertices = int(shapely.get_num_coordinates(geom))
    if n_vertices > MAX_POLYGON_VERTICES:
        raise ValueError(
            f'Polygon vertex count ({n_vertices}) exceeds maximum allowed'
            f' ({MAX_POLYGON_VERTICES}).'
        )

    coords = shapely.get_coordinates(geom)
    if coords.size == 0 or not np.all(np.isfinite(coords)):
        raise ValueError('Polygon geometry contains non-finite coordinates.')

    if not geom.is_valid:
        reason = shapely.is_valid_reason(geom)
        repaired = shapely.make_valid(geom)
        if isinstance(repaired, shapely.geometry.GeometryCollection):
            polys = [
                g
                for g in repaired.geoms
                if isinstance(g, poly_types) and not g.is_empty
            ]
            repaired = shapely.unary_union(polys) if polys else repaired
        if (
            not isinstance(repaired, poly_types)
            or repaired.is_empty
            or repaired.area <= 0.0
        ):
            raise ValueError(f'Invalid polygon geometry: {reason}.')
        geom = repaired

    if geom.area <= 0.0:
        raise ValueError('Polygon geometry must have positive area.')
    return geom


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


def decode_coord(val: Any) -> str:  # noqa: ANN401
    """Decode a Zarr coordinate scalar (bytes, ``np.bytes_``, or str) to str."""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode('utf-8', errors='replace')
    return str(val)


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


def _assert_public_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address, host_label: str
) -> None:
    """Raise ``ValueError`` if ``ip`` is non-public (SSRF guard)."""
    effective = getattr(ip, 'ipv4_mapped', None) or ip
    if (
        not effective.is_global
        or effective.is_private
        or effective.is_loopback
        or effective.is_link_local
        or effective.is_multicast
        or effective.is_reserved
        or effective.is_unspecified
    ):
        raise ValueError(
            f'Refusing remote Zarr URL targeting non-public IP ({effective})'
            f' for host {host_label!r}.'
        )


def _validate_https_host(parsed: urllib.parse.SplitResult, uri: str) -> None:
    """Validate an ``https://`` host against localhost and SSRF IP ranges."""
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f'Invalid https:// Zarr URL host: {uri!r}.')
    port = parsed.port  # Validates port range if specified.
    lower_host = hostname.lower().rstrip('.')
    if lower_host in _LOCALHOST_NAMES or lower_host.endswith('.localhost'):
        raise ValueError(
            f'Refusing remote Zarr URL targeting localhost: {uri!r}.'
        )
    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        _assert_public_ip(literal_ip, hostname)
        return

    try:
        addrinfo = socket.getaddrinfo(
            hostname, port or 443, type=socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise ValueError(
            f'Could not resolve remote Zarr host {hostname!r}.'
        ) from exc
    if not addrinfo:
        raise ValueError(
            f'No IP addresses resolved for remote host {hostname!r}.'
        )
    for _, _, _, _, sockaddr in addrinfo:
        _assert_public_ip(ipaddress.ip_address(sockaddr[0]), hostname)


def validate_remote_zarr_url(uri: str) -> str:
    """Validate a remote Zarr URI against scheme allowlist and SSRF rules."""
    if not uri or _has_control_or_whitespace(uri):
        raise ValueError(f'Invalid remote Zarr URI: {uri!r}.')
    parsed = urllib.parse.urlsplit(uri)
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
    if not parsed.netloc:
        raise ValueError(f'Remote Zarr URI is missing host/bucket: {uri!r}.')
    if '..' in parsed.path.split('/'):
        raise ValueError(
            f'Remote Zarr URI must not contain traversal segments: {uri!r}.'
        )
    if scheme == 'https':
        _validate_https_host(parsed, uri)
    return uri


def _remote_storage_options(scheme: str) -> dict[str, Any]:
    """Return timeout-enforcing fsspec ``storage_options`` for ``scheme``."""
    if scheme == 'https':
        try:
            import aiohttp  # noqa: PLC0415
        except ImportError:
            return {}
        return {
            'client_kwargs': {
                'timeout': aiohttp.ClientTimeout(
                    total=_REMOTE_TOTAL_TIMEOUT_S,
                    connect=_REMOTE_CONNECT_TIMEOUT_S,
                    sock_connect=_REMOTE_CONNECT_TIMEOUT_S,
                    sock_read=_REMOTE_READ_TIMEOUT_S,
                ),
            }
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


@contextlib.contextmanager
def validate_and_open_zarr(source: str | Path) -> Iterator[xr.Dataset]:
    """Validate and open a local/remote Zarr store, always closing on exit."""
    uri = str(source)
    if '://' in uri:
        validate_remote_zarr_url(uri)
        scheme = urllib.parse.urlsplit(uri).scheme.lower()
        storage_options = _remote_storage_options(scheme)
        fs, fs_path = fsspec.core.url_to_fs(uri, **storage_options)
        clean_path = fs_path.rstrip('/')
        if fs.exists(f'{clean_path}/zarr.json'):
            is_consolidated = False
        elif fs.exists(f'{clean_path}/.zmetadata'):
            is_consolidated = True
        elif fs.exists(f'{clean_path}/.zgroup'):
            is_consolidated = False
        else:
            raise FileNotFoundError(
                f'Remote Zarr archive not found at {uri!r}.'
            )
        ds = xr.open_zarr(
            uri,
            consolidated=is_consolidated,
            decode_timedelta=False,
            storage_options=storage_options or None,
        )
    else:
        local_path = Path(source)
        _assert_no_user_symlinks(local_path, label='Zarr store')
        if not local_path.exists():
            raise FileNotFoundError(f'Local Zarr archive not found at {uri!r}.')
        if (local_path / 'zarr.json').is_file():
            is_consolidated = False
        elif (local_path / '.zmetadata').is_file():
            is_consolidated = True
        elif (local_path / '.zgroup').is_file():
            is_consolidated = False
        else:
            raise FileNotFoundError(f'Path {uri!r} is not a valid Zarr store.')
        ds = xr.open_zarr(
            str(local_path),
            consolidated=is_consolidated,
            decode_timedelta=False,
        )

    try:
        yield ds
    finally:
        ds.close()


def _get_path_lock(target_path: Path) -> threading.RLock:
    """Return a process-wide re-entrant lock keyed by resolved ``path``."""
    resolved = target_path.resolve()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[resolved] = lock
        return lock


@contextlib.contextmanager
def zarr_path_lock(target_path: Path) -> Iterator[None]:
    """Acquire the process-wide per-path ``RLock`` for ``target_path``."""
    with _get_path_lock(target_path):
        yield


def _safe_rmtree_sibling(path: Path, *, parent: Path) -> None:
    """Delete a temporary sibling directory strictly inside ``parent``."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink():
        raise ValueError(f'Refusing to remove symlink staging dir: {path}')
    resolved_parent = parent.resolve()
    resolved_path = path.resolve()
    if (
        resolved_path == resolved_parent
        or resolved_path.parent != resolved_parent
        or is_dangerous_root(resolved_path)
    ):
        raise ValueError(
            f'Refusing to delete {path} outside expected parent {parent}.'
        )
    shutil.rmtree(path)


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
) -> None:
    """Atomically write ``ds`` as consolidated Zarr v2 with 3-way rollback."""
    parent_dir = validate_output_dir(target_path.parent)
    parent_dir.mkdir(parents=True, exist_ok=True)
    _assert_no_user_symlinks(target_path, label='Zarr target')
    if is_dangerous_root(target_path) or is_dangerous_root(
        target_path.resolve()
    ):
        raise ValueError(f'Refusing dangerous root Zarr target: {target_path}')

    with zarr_path_lock(target_path):
        ds_chunked, encoding = _build_chunk_encoding(ds, chunk_spec)
        token = uuid.uuid4().hex[:12]
        tmp_dir = target_path.with_name(f'.{target_path.name}.{token}.tmp')
        bak_dir = target_path.with_name(f'.{target_path.name}.{token}.bak')
        try:
            ds_chunked.to_zarr(
                store=str(tmp_dir),
                mode='w',
                zarr_format=ZARR_FORMAT_V2,
                consolidated=True,
                encoding=encoding or None,
            )
            had_existing = target_path.exists()
            if had_existing:
                target_path.replace(bak_dir)
            try:
                tmp_dir.replace(target_path)
            except BaseException:
                if (
                    had_existing
                    and not target_path.exists()
                    and bak_dir.exists()
                ):
                    bak_dir.replace(target_path)
                raise
            if had_existing and bak_dir.exists():
                _safe_rmtree_sibling(bak_dir, parent=parent_dir)
        finally:
            if tmp_dir.exists():
                _safe_rmtree_sibling(tmp_dir, parent=parent_dir)
        invalidate_zarr_inspect_cache(target_path)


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


def dir_size_bytes(path: Path) -> int:
    """Return total byte size of non-symlink files under ``path``."""
    if path.is_symlink() or not path.exists():
        return 0
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        root_path = Path(root)
        dirs[:] = [d for d in dirs if not (root_path / d).is_symlink()]
        for fname in files:
            fpath = root_path / fname
            with contextlib.suppress(OSError):
                if not fpath.is_symlink() and fpath.is_file():
                    total += fpath.stat().st_size
    return total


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


def validate_http_server_url(server_url: object) -> str | None:
    """Return a validated ``http``/``https`` URL without controls or spaces."""
    if not isinstance(server_url, str):
        return None
    candidate = server_url.strip()
    if not candidate or _has_control_or_whitespace(candidate):
        return None
    try:
        parsed = urllib.parse.urlsplit(candidate)
        _ = parsed.port
    except ValueError:
        return None
    if parsed.scheme.lower() not in {'http', 'https'} or not parsed.netloc:
        return None
    return candidate


__all__ = [
    'ALLOWED_REMOTE_SCHEMES',
    'DAILY_M_UNITS',
    'DEPTH_MM_UNITS',
    'DEPTH_M_UNITS',
    'HPA_PER_KPA',
    'HPA_UNITS',
    'JOULE_M2_UNITS',
    'J_PER_MJ',
    'KELVIN_OFFSET',
    'KELVIN_UNITS',
    'KPA_UNITS',
    'MAX_POLYGON_VERTICES',
    'MJ_M2_UNITS',
    'MM_PER_M',
    'PA_PER_KPA',
    'PA_UNITS',
    'RATE_MM_S_UNITS',
    'RATE_M_S_UNITS',
    'SECONDS_PER_DAY',
    'ZARR_FORMAT_V2',
    'atomic_write_zarr_v2',
    'clamp_nonnegative_finite',
    'decode_coord',
    'dir_size_bytes',
    'dir_size_mb',
    'extract_grid_axes',
    'extract_outlet_coords',
    'normalize_basin_coords',
    'normalize_unit_str',
    'parse_polygon_input',
    'resolve_lat_lon_dims',
    'sanitize_preview_list',
    'to_naive_utc_index',
    'to_naive_utc_timestamp',
    'validate_and_open_zarr',
    'validate_http_server_url',
    'validate_output_dir',
    'validate_positive_area_km2',
    'validate_remote_zarr_url',
    'zarr_path_lock',
]
