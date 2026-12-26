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

"""Vector hydrography I/O for RiverATLAS, HydroRIVERS, and MERIT-Basins."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
import pyogrio
import pyogrio.raw
import shapely

from openhydronet.multimet.utils.spatial import bboxes_intersect

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openhydronet.multimet.catchment_delineation.hydrography import (
        Partition,
        Reach,
    )

_MIN_PFAF_STEM_PARTS: int = 3
_BBOX_COORDS_LEN: int = 4
_MIN_COMID_LEN: int = 2
_MAX_LON_DEG: float = 180.0
_MIN_LON_DEG: float = -180.0

RIVERATLAS_FILENAMES: tuple[str, ...] = (
    'RiverATLAS_v10.gpkg',
    'RiverATLAS_v10.geoparquet',
    'RiverATLAS_v10.parquet',
    'RiverATLAS_v10.shp',
    'RiverATLAS_v10.gdb',
)
HYDRORIVERS_FILENAME: str = 'HydroRIVERS_v10.shp'
RIVERATLAS_PREFERRED_NAMES: tuple[str, ...] = (
    *RIVERATLAS_FILENAMES,
    HYDRORIVERS_FILENAME,
)
RIVERATLAS_REGIONAL_GLOBS: tuple[str, ...] = (
    'RiverATLAS_v10*.shp',
    'HydroRIVERS_v10*.shp',
)
PARQUET_VECTOR_SUFFIXES: frozenset[str] = frozenset({'.parquet', '.geoparquet'})
SUPPORTED_VECTOR_FILE_SUFFIXES: frozenset[str] = frozenset(
    {'.shp', '.gpkg', '.parquet', '.geoparquet'}
)
_RIVERATLAS_NESTED_GLOBS: tuple[str, ...] = (
    'RiverATLAS_v10*.gpkg',
    'RiverATLAS_v10*.geoparquet',
    'RiverATLAS_v10*.parquet',
    'RiverATLAS_v10*.gdb',
)


class VectorSource(NamedTuple):
    """Resolved vector file/container, optional spatial bounds, and layer."""

    path: Path
    bounds: tuple[float, float, float, float] | None = None
    layer: str | None = None


@dataclass(frozen=True)
class _ExtraFieldSpec:
    """Schema descriptor for one optional extra reach attribute."""

    out_key: str
    col_name: str
    kind: str
    default: int | float | None
    digits: int | None = None


@dataclass(frozen=True)
class _ReachSchema:
    """Column schema for reading normalized Reach records from a shapefile."""

    dataset: str
    missing_label: str
    id_col: str
    order_col: str
    order_sql: str
    area_col: str
    next_down_col: str
    length_col: str
    extras: tuple[_ExtraFieldSpec, ...]


_HYDRORIVERS_SCHEMA = _ReachSchema(
    dataset='hydroatlas',
    missing_label='HydroRIVERS shapefile',
    id_col='HYRIV_ID',
    order_col='ORD_STRA',
    order_sql='ORD_STRA',
    area_col='UPLAND_SKM',
    next_down_col='NEXT_DOWN',
    length_col='LENGTH_KM',
    extras=(
        _ExtraFieldSpec('river_class', 'ORD_CLAS', 'int', None),
        _ExtraFieldSpec('hydrobasins_unit', 'HYBAS_L12', 'int', 0),
        _ExtraFieldSpec('local_catchment_km2', 'CATCH_SKM', 'float', 0.0, 2),
        _ExtraFieldSpec('mean_discharge_m3s', 'DIS_AV_CMS', 'float', 0.0, 2),
        _ExtraFieldSpec('dist_to_ocean_km', 'DIST_DN_KM', 'float', 0.0, 1),
        _ExtraFieldSpec('main_river', 'MAIN_RIV', 'int', 0),
    ),
)

_MERIT_RIVERS_SCHEMA = _ReachSchema(
    dataset='merit-hydro',
    missing_label='MERIT-Basins river partition',
    id_col='COMID',
    order_col='order',
    order_sql='"order"',
    area_col='uparea',
    next_down_col='NextDownID',
    length_col='lengthkm',
    extras=(
        _ExtraFieldSpec('sinuosity', 'sinuosity', 'float', 1.0, 2),
        _ExtraFieldSpec('slope', 'slope', 'float', 0.0, 4),
    ),
)


def is_null_value(val: object) -> bool:
    """Return True if a DBF attribute value is null, pd.NA, or non-finite."""
    if val is None or val is pd.NA or val is pd.NaT:
        return True
    if isinstance(val, (float, np.floating)):
        return not math.isfinite(float(val))
    return False


def safe_int_at(arr: np.ndarray | None, idx: int, default: int = 0) -> int:
    """Extract an integer from a nullable column array at ``idx``."""
    return default if arr is None or is_null_value(arr[idx]) else int(arr[idx])


def safe_float_at(
    arr: np.ndarray | None, idx: int, default: float = 0.0
) -> float:
    """Extract a finite float from a nullable column array at ``idx``."""
    if arr is None or is_null_value(arr[idx]):
        return default
    fval = float(arr[idx])
    return fval if math.isfinite(fval) else default


def split_antimeridian_bbox(
    bbox: tuple[float, float, float, float] | None,
) -> tuple[tuple[float, float, float, float] | None, ...]:
    """Validate and split a bbox across +/-180 deg when min_lon > max_lon."""
    if bbox is None:
        return (None,)
    if len(bbox) != _BBOX_COORDS_LEN or not all(math.isfinite(v) for v in bbox):
        raise ValueError(
            f'bbox must contain 4 finite floats (min_lon, min_lat, max_lon, '
            f'max_lat); got {bbox!r}.'
        )
    min_lon, min_lat, max_lon, max_lat = bbox
    if min_lat > max_lat:
        raise ValueError(
            f'bbox min_lat ({min_lat}) must be <= max_lat ({max_lat}).'
        )
    if min_lon > max_lon:
        return (
            (min_lon, min_lat, _MAX_LON_DEG, max_lat),
            (_MIN_LON_DEG, min_lat, max_lon, max_lat),
        )
    return (bbox,)


def _extract_parquet_geom_col(schema: object, schema_set: set[str]) -> str:
    """Return the primary geometry column name from GeoParquet metadata."""
    geom_col = 'geometry'
    metadata = getattr(schema, 'metadata', None)
    if metadata and b'geo' in metadata:
        try:
            geo_meta = json.loads(metadata[b'geo'].decode('utf-8'))
            primary = geo_meta.get('primary_column')
            if isinstance(primary, str) and primary in schema_set:
                geom_col = primary
        except (ValueError, UnicodeDecodeError):
            pass
    return geom_col


def _read_parquet_layer(
    path: Path,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    columns: Sequence[str] | None = None,
    read_geometry: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Read raw attribute columns and optional WKB geometries from Parquet."""
    import geopandas as gpd  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    schema = pq.read_schema(path)
    schema_names = list(schema.names)
    schema_set = set(schema_names)
    geom_col = _extract_parquet_geom_col(schema, schema_set)

    if columns is not None:
        avail_cols = [
            c
            for c in dict.fromkeys(columns)
            if c in schema_set and c != geom_col
        ]
    else:
        avail_cols = [c for c in schema_names if c != geom_col]

    if not read_geometry and bbox is None:
        table = pq.read_table(path, columns=avail_cols)
        cols = {c: table[c].to_numpy(zero_copy_only=False) for c in avail_cols}
        return cols, None

    read_cols = (
        [*avail_cols, geom_col] if geom_col in schema_set else avail_cols
    )
    if bbox is not None:
        try:
            gdf = gpd.read_parquet(path, columns=read_cols, bbox=bbox)
        except ValueError:
            gdf = gpd.read_parquet(path, columns=read_cols)
        if len(gdf) > 0:
            geom_arr = gdf.geometry.to_numpy()
            mask = gdf.geometry.notna().to_numpy() & shapely.intersects(
                geom_arr, shapely.box(*bbox)
            )
            gdf = gdf.loc[mask]
    else:
        gdf = gpd.read_parquet(path, columns=read_cols)

    if len(gdf) == 0:
        if read_geometry:
            return {}, None
        return {c: np.empty(0) for c in avail_cols}, None

    cols = {c: gdf[c].to_numpy() for c in avail_cols}
    wkb = shapely.to_wkb(gdf.geometry.to_numpy()) if read_geometry else None
    return cols, wkb


def read_raw_layer(  # noqa: PLR0913
    path: str | Path,
    *,
    layer: str | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    where: str | None = None,
    columns: Sequence[str] | None = None,
    read_geometry: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Read raw attribute columns and optional WKB geometries."""
    path_obj = Path(path)
    if path_obj.suffix.lower() in PARQUET_VECTOR_SUFFIXES:
        return _read_parquet_layer(
            path_obj,
            bbox=bbox,
            columns=columns,
            read_geometry=read_geometry,
        )
    meta, _, wkb, field_arrays = pyogrio.raw.read(
        str(path_obj),
        layer=layer,
        bbox=bbox,
        where=where,
        columns=list(columns) if columns is not None else None,
        read_geometry=read_geometry,
    )
    if read_geometry and (wkb is None or len(wkb) == 0):
        return {}, None
    cols = dict(zip(meta['fields'], field_arrays, strict=False))
    return cols, wkb


def _extract_pfaf_code(stem: str) -> str | None:
    """Extract Pfafstetter code from a MERIT-Basins filename stem if present."""
    parts = stem.split('_')
    if len(parts) >= _MIN_PFAF_STEM_PARTS and parts[1].lower() == 'pfaf':
        code = parts[2].replace('MERIT', '').replace('.', '').strip()
        if code.isdigit():
            return code
    return None


def _parse_valid_bounds(
    raw_bounds: object,
) -> tuple[float, float, float, float] | None:
    """Return a 4-tuple of finite bounds floats, or None when invalid."""
    if (
        not isinstance(raw_bounds, (tuple, list, np.ndarray))
        or len(raw_bounds) != _BBOX_COORDS_LEN
    ):
        return None
    b0, b1, b2, b3 = (float(raw_bounds[i]) for i in range(_BBOX_COORDS_LEN))
    return (
        (b0, b1, b2, b3)
        if all(math.isfinite(v) for v in (b0, b1, b2, b3))
        else None
    )


def discover_partitions(
    directory: str | Path,
    glob_pattern: str = '*.shp',
) -> tuple[Partition, ...]:
    """Discover shapefile partitions and their bounds via pyogrio.read_info."""
    from openhydronet.multimet.catchment_delineation.hydrography import (  # noqa: PLC0415
        Partition,
    )

    base_dir = Path(directory).expanduser().resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(
            f'Hydrography directory does not exist: {base_dir}'
        )

    candidates = (
        base_dir / 'pfaf_level_02',
        base_dir / 'pfaf_level_01',
        base_dir,
    )
    shp_paths = next(
        (
            matches
            for d in candidates
            if d.is_dir() and (matches := sorted(d.glob(glob_pattern)))
        ),
        [],
    )
    if not shp_paths:
        all_m = sorted(base_dir.rglob(glob_pattern))
        shp_paths = [p for p in all_m if 'pfaf_level_02' in p.parts] or all_m

    partitions: list[Partition] = []
    for path in shp_paths:
        bounds = _parse_valid_bounds(
            pyogrio.read_info(str(path)).get('total_bounds')
        )
        if bounds is not None:
            partitions.append(
                Partition(
                    path=path,
                    bounds=bounds,
                    name=path.name,
                    pfaf_code=_extract_pfaf_code(path.stem),
                )
            )
    return tuple(partitions)


def merit_partitions_for_level1(
    partitions: Sequence[Partition],
    pfaf1: int | str,
) -> tuple[Partition, ...]:
    """Return MERIT-Basins partitions sharing a level-1 Pfafstetter digit."""
    prefix = str(pfaf1).strip()[:1]
    if not prefix or not prefix.isdigit():
        raise ValueError(f'Invalid level-1 Pfafstetter digit: {pfaf1!r}')
    matched = tuple(
        p
        for p in partitions
        if p.pfaf_code is not None and p.pfaf_code.startswith(prefix)
    )
    if not matched:
        raise LookupError(
            f'No MERIT-Basins partitions found for level-1 Pfafstetter {prefix}'
        )
    return matched


def merit_partition_for_comid(
    partitions: Sequence[Partition],
    comid: int,
) -> Partition:
    """Locate the MERIT-Basins partition containing a given COMID."""
    comid_str = str(int(comid))
    if len(comid_str) < _MIN_COMID_LEN:
        raise LookupError(f'Invalid MERIT COMID: {comid}')
    pfaf2, pfaf1 = comid_str[:2], comid_str[:1]
    for prefix in (pfaf2, pfaf1):
        for p in partitions:
            if p.pfaf_code == prefix:
                return p
    raise LookupError(
        f'No MERIT-Basins partition found for COMID {comid} '
        f'(checked Pfafstetter prefixes {pfaf2!r} and {pfaf1!r}).'
    )


def _build_where_clause(
    schema: _ReachSchema,
    min_stream_order: int | None,
    min_upstream_area_km2: float | None,
) -> str | None:
    """Build SQL WHERE clause with validated finite filter thresholds."""
    clauses: list[str] = []
    if min_stream_order is not None:
        clauses.append(f'{schema.order_sql} >= {int(min_stream_order)}')
    if min_upstream_area_km2 is not None:
        area_val = float(min_upstream_area_km2)
        if not math.isfinite(area_val):
            raise ValueError(
                'min_upstream_area_km2 must be finite; '
                f'got {min_upstream_area_km2!r}.'
            )
        clauses.append(f'{schema.area_col} >= {area_val}')
    return ' AND '.join(clauses) if clauses else None


def _extract_reach_extra(
    schema: _ReachSchema,
    cols: dict[str, np.ndarray],
    idx: int,
    order_val: int,
) -> dict[str, float | int]:
    """Extract schema-defined extra attributes for reach row ``idx``."""
    extra: dict[str, float | int] = {}
    for spec in schema.extras:
        arr = cols.get(spec.col_name)
        if spec.kind == 'int':
            default_int = (
                order_val if spec.default is None else int(spec.default)
            )
            extra[spec.out_key] = safe_int_at(arr, idx, default_int)
        else:
            default_flt = 0.0 if spec.default is None else float(spec.default)
            val = safe_float_at(arr, idx, default_flt)
            extra[spec.out_key] = (
                round(val, spec.digits) if spec.digits is not None else val
            )
    return extra


def is_readable_vector_source(path: Path) -> bool:
    """Return True for a supported vector file or non-empty `.gdb` directory."""
    if path.is_file():
        return path.suffix.lower() in SUPPORTED_VECTOR_FILE_SUFFIXES
    if path.is_dir() and path.suffix.lower() == '.gdb':
        return any(path.glob('*.gdbtable'))
    return False


def _parse_valid_bounds(
    raw_bounds: object,
) -> tuple[float, float, float, float] | None:
    """Return a 4-tuple of finite bounds floats, or None when invalid."""
    if not isinstance(raw_bounds, (tuple, list, np.ndarray)):
        return None
    if len(raw_bounds) != _BBOX_COORDS_LEN:
        return None
    vals = tuple(float(raw_bounds[i]) for i in range(_BBOX_COORDS_LEN))
    if not all(math.isfinite(v) for v in vals):
        return None
    return (vals[0], vals[1], vals[2], vals[3])


def list_river_layers(
    path: Path,
    *,
    required_id_col: str = 'HYRIV_ID',
) -> list[tuple[str | None, tuple[float, float, float, float] | None]]:
    """Return ``(layer_name, bounds)`` entries containing ``required_id_col``.

    For multi-layer containers (`.gdb` and `.gpkg`), inspects each layer via
    ``pyogrio.list_layers`` / ``pyogrio.read_info`` and retains only layers
    that contain ``required_id_col``. For single-layer files (`.shp`,
    `.parquet`, `.geoparquet`), returns ``[(None, bounds)]``.
    """
    suffix = path.suffix.lower()
    if suffix in PARQUET_VECTOR_SUFFIXES:
        return [(None, None)]
    if suffix in ('.gdb', '.gpkg'):
        matched: list[
            tuple[str | None, tuple[float, float, float, float] | None]
        ] = []
        for layer_info in pyogrio.list_layers(str(path)):
            layer_name = str(layer_info[0])
            info = pyogrio.read_info(str(path), layer=layer_name)
            if required_id_col in set(info.get('fields', ())):
                matched.append(
                    (layer_name, _parse_valid_bounds(info.get('total_bounds')))
                )
        return matched
    info = pyogrio.read_info(str(path))
    return [(None, _parse_valid_bounds(info.get('total_bounds')))]


def _expand_vector_source(
    path: Path,
    *,
    required_id_col: str = 'HYRIV_ID',
    fallback_bounds: tuple[float, float, float, float] | None = None,
) -> list[VectorSource]:
    """Expand a vector file or container into one or more `VectorSource`s."""
    suffix = path.suffix.lower()
    if suffix in ('.gdb', '.gpkg'):
        layers = list_river_layers(path, required_id_col=required_id_col)
        if not layers:
            raise ValueError(
                f'No layer containing {required_id_col!r} found in {path}'
            )
        return [
            VectorSource(path, bounds or fallback_bounds, layer)
            for layer, bounds in layers
        ]
    return [VectorSource(path, fallback_bounds, None)]


def _resolve_nested_riveratlas_sources(resolved: Path) -> list[VectorSource]:
    """Return expanded nested RiverATLAS containers under `resolved`, if any."""
    for pattern in _RIVERATLAS_NESTED_GLOBS:
        nested = [
            p
            for p in sorted(resolved.rglob(pattern))
            if is_readable_vector_source(p)
        ]
        if nested:
            expanded: list[VectorSource] = []
            for p in nested:
                expanded.extend(_expand_vector_source(p))
            return expanded
    return []


def resolve_hydrorivers_sources(
    path: str | Path,
) -> list[VectorSource]:
    """Resolve a HydroRIVERS or CC-BY-4.0 RiverATLAS v1.0 vector source.

    Accepts a single vector file (`.shp`, `.gpkg`, `.geoparquet`, `.parquet`),
    an ESRI File Geodatabase directory (`RiverATLAS_v10.gdb`), or a directory
    containing either a global RiverATLAS/HydroRIVERS archive or regional
    `RiverATLAS_v10_*.shp` / `HydroRIVERS_v10_*.shp` shapefiles.
    """
    resolved = Path(path).expanduser().resolve()
    if is_readable_vector_source(resolved):
        return _expand_vector_source(resolved)
    if not resolved.is_dir() or resolved.suffix.lower() == '.gdb':
        raise FileNotFoundError(
            f'RiverATLAS / HydroRIVERS source does not exist: {resolved}'
        )
    for name in RIVERATLAS_FILENAMES:
        cand = resolved / name
        if is_readable_vector_source(cand):
            return _expand_vector_source(cand)
    nested_sources = _resolve_nested_riveratlas_sources(resolved)
    if nested_sources:
        return nested_sources
    ra_partitions = discover_partitions(resolved, RIVERATLAS_REGIONAL_GLOBS[0])
    if ra_partitions:
        return [VectorSource(p.path, p.bounds, None) for p in ra_partitions]
    hr_cand = resolved / HYDRORIVERS_FILENAME
    if is_readable_vector_source(hr_cand):
        return _expand_vector_source(hr_cand)
    hr_partitions = discover_partitions(resolved, RIVERATLAS_REGIONAL_GLOBS[1])
    if hr_partitions:
        return [VectorSource(p.path, p.bounds, None) for p in hr_partitions]
    raise FileNotFoundError(
        'No RiverATLAS v1.0 or HydroRIVERS v1.0 vector files found in '
        f'{resolved}'
    )


def _passes_parquet_filters(
    orders_col: np.ndarray | None,
    areas_col: np.ndarray | None,
    idx: int,
    min_stream_order: int | None,
    min_upstream_area_km2: float | None,
) -> bool:
    """Return True if row ``idx`` passes order/area thresholds (nulls fail)."""
    if min_stream_order is not None:
        if orders_col is None or is_null_value(orders_col[idx]):
            return False
        if int(orders_col[idx]) < int(min_stream_order):
            return False
    if min_upstream_area_km2 is not None:
        if areas_col is None or is_null_value(areas_col[idx]):
            return False
        if float(areas_col[idx]) < float(min_upstream_area_km2):
            return False
    return True


def _read_reaches(
    sources: Sequence[VectorSource],
    schema: _ReachSchema,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    min_stream_order: int | None = None,
    min_upstream_area_km2: float | None = None,
) -> list[Reach]:
    """Read normalized Reach records across one or more vector sources."""
    from openhydronet.multimet.catchment_delineation.hydrography import (  # noqa: PLC0415
        Reach,
    )

    sub_bboxes = split_antimeridian_bbox(bbox)
    where_clause = _build_where_clause(
        schema, min_stream_order, min_upstream_area_km2
    )
    req_cols = [
        schema.id_col,
        schema.order_col,
        schema.area_col,
        schema.next_down_col,
        schema.length_col,
        *(spec.col_name for spec in schema.extras),
    ]
    reaches: list[Reach] = []
    seen_ids: set[int] = set()

    for shp_path, part_bounds, layer in sources:
        if not is_readable_vector_source(shp_path):
            raise FileNotFoundError(
                f'{schema.missing_label} does not exist: {shp_path}'
            )
        is_parquet = shp_path.suffix.lower() in PARQUET_VECTOR_SUFFIXES
        for sub_bbox in sub_bboxes:
            if (
                sub_bbox is not None
                and part_bounds is not None
                and not bboxes_intersect(sub_bbox, part_bounds)
            ):
                continue
            cols, wkb = read_raw_layer(
                shp_path,
                layer=layer,
                bbox=sub_bbox,
                where=None if is_parquet else where_clause,
                columns=req_cols,
            )
            if wkb is None:
                continue
            geoms = shapely.from_wkb(wkb)
            ids_col = cols[schema.id_col]
            orders_col = cols.get(schema.order_col)
            areas_col = cols.get(schema.area_col)
            next_col = cols.get(schema.next_down_col)
            len_col = cols.get(schema.length_col)

            for i, geom in enumerate(geoms):
                if geom is None or geom.is_empty or is_null_value(ids_col[i]):
                    continue
                if is_parquet and not _passes_parquet_filters(
                    orders_col,
                    areas_col,
                    i,
                    min_stream_order,
                    min_upstream_area_km2,
                ):
                    continue
                rid = int(ids_col[i])
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                order_val = safe_int_at(orders_col, i, 1)
                reaches.append(
                    Reach(
                        reach_id=rid,
                        dataset=schema.dataset,
                        stream_order=order_val,
                        upstream_area_km2=round(
                            safe_float_at(areas_col, i, 0.0), 1
                        ),
                        next_down=safe_int_at(next_col, i, 0),
                        length_km=round(safe_float_at(len_col, i, 0.0), 2),
                        geometry=geom,
                        extra=_extract_reach_extra(schema, cols, i, order_val),
                    )
                )
    return reaches


def read_hydrorivers(
    shp_path: str | Path | Sequence[VectorSource],
    *,
    bbox: tuple[float, float, float, float] | None = None,
    min_stream_order: int | None = None,
    min_upstream_area_km2: float | None = None,
) -> list[Reach]:
    """Read HydroRIVERS or RiverATLAS v1.0 reaches via pyogrio/geopandas."""
    sources: Sequence[VectorSource] = (
        resolve_hydrorivers_sources(shp_path)
        if isinstance(shp_path, (str, Path))
        else shp_path
    )
    return _read_reaches(
        sources,
        _HYDRORIVERS_SCHEMA,
        bbox=bbox,
        min_stream_order=min_stream_order,
        min_upstream_area_km2=min_upstream_area_km2,
    )


def read_merit_basins_rivers(
    partitions_or_dir: Sequence[Partition] | str | Path,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    min_stream_order: int | None = None,
    min_upstream_area_km2: float | None = None,
) -> list[Reach]:
    """Read MERIT-Basins river reaches across intersecting partitions."""
    partitions: Sequence[Partition] = (
        discover_partitions(partitions_or_dir, 'riv_pfaf_*.shp')
        if isinstance(partitions_or_dir, (str, Path))
        else partitions_or_dir
    )
    return _read_reaches(
        [VectorSource(part.path, part.bounds, None) for part in partitions],
        _MERIT_RIVERS_SCHEMA,
        bbox=bbox,
        min_stream_order=min_stream_order,
        min_upstream_area_km2=min_upstream_area_km2,
    )
