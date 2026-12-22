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

"""Coordinate-table reading and vector/Caravan export I/O for CLI."""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import fsspec
import geopandas as gpd
import pandas as pd

from openhydronet.multimet.utils.gcs import (
    is_gcs_path,
    upload_file_to_gcs,
    validate_gcs_uri,
)
from openhydronet.utils.file_paths import WINDOWS_RESERVED_NAMES

_LAT_COLUMN_ALLOWLIST: tuple[str, ...] = (
    'latitude',
    'lat',
    'gauge_lat',
    'caravan:gauge_lat',
    'outlet_lat',
    'pour_point_lat',
)
_LON_COLUMN_ALLOWLIST: tuple[str, ...] = (
    'longitude',
    'lon',
    'long',
    'lng',
    'gauge_lon',
    'caravan:gauge_lon',
    'outlet_lon',
    'pour_point_lon',
)
_ID_COLUMN_ALLOWLIST: tuple[str, ...] = (
    'gauge_id',
    'catchment_id',
    'station_id',
    'hybas_id',
    'id',
    'caravan:gauge_id',
)
_EXPECTED_COORD_PARTS: int = 2
_CARAVAN_PREFIX_PARTS: int = 3
_SAFE_SUBDATASET_RE = re.compile(r'^[a-z0-9][a-z0-9-]*$')
_SUPPORTED_GEOJSON_EXTS: tuple[str, ...] = ('.geojson', '.json')
_SUPPORTED_PARQUET_EXTS: tuple[str, ...] = ('.parquet', '.geoparquet')
_SUPPORTED_VECTOR_EXTS: tuple[str, ...] = (
    *_SUPPORTED_GEOJSON_EXTS,
    *_SUPPORTED_PARQUET_EXTS,
    '.shp',
)
_SHP_COLUMNS: tuple[str, ...] = (
    'gauge_id',
    'area',
    'gauge_lat',
    'gauge_lon',
    'geometry',
)


def parse_coord_str(coord_str: str) -> tuple[float, float]:
    """Parse a coordinate string like '39.6828,-88.7729' into (lat, lon)."""
    parts = coord_str.strip().split(',')
    if len(parts) != _EXPECTED_COORD_PARTS:
        parts = coord_str.strip().split()
    if len(parts) != _EXPECTED_COORD_PARTS:
        raise ValueError(
            f"Invalid coordinate format '{coord_str}'. Expected 'lat,lon'."
        )
    return float(parts[0]), float(parts[1])


def _resolve_column(
    fieldnames: list[str],
    explicit_col: str | None,
    allowlist: tuple[str, ...],
    role: str,
    *,
    required: bool,
) -> str | None:
    """Resolve a column name strictly without substring guessing."""
    if explicit_col is not None:
        if explicit_col not in fieldnames:
            raise ValueError(
                f"Specified {role} column '{explicit_col}' not found in "
                f'columns: {fieldnames}'
            )
        return explicit_col

    lower_to_actual: dict[str, list[str]] = {}
    for col in fieldnames:
        lower_to_actual.setdefault(col.strip().lower(), []).append(col)

    matched: list[str] = []
    for candidate in allowlist:
        if candidate in lower_to_actual:
            matched.extend(lower_to_actual[candidate])

    if len(matched) > 1:
        raise ValueError(
            f'Ambiguous {role} columns {matched} in file. Please specify '
            f'--{role}-col explicitly.'
        )
    if len(matched) == 1:
        return matched[0]
    if required:
        raise ValueError(
            f'Coordinate file must contain an explicit {role} column '
            f'(one of {allowlist}). Found columns: {fieldnames}'
        )
    return None


def _read_csv_preserving_id(
    csv_source: str | Path, id_col_arg: str | None
) -> pd.DataFrame:
    """Read a CSV with the resolved ID column forced to ``str`` dtype."""
    try:
        header_df = pd.read_csv(csv_source, nrows=0)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"Coordinate file '{csv_source}' is empty or has no header."
        ) from exc
    fieldnames = [str(c) for c in header_df.columns]
    id_col = _resolve_column(
        fieldnames, id_col_arg, _ID_COLUMN_ALLOWLIST, 'id', required=False
    )
    dtype_arg = {id_col: str} if id_col is not None else None
    return pd.read_csv(csv_source, dtype=dtype_arg)


def _read_single_coord_table(
    path_str: str, id_col_arg: str | None = None
) -> pd.DataFrame:
    """Read a single CSV or Parquet coordinate table without path fallback."""
    if not is_gcs_path(path_str):
        local_p = Path(path_str).expanduser()
        if not local_p.exists():
            raise FileNotFoundError(
                f"Coordinate input path does not exist: '{path_str}'"
            )
        if local_p.is_dir():
            caravan_files = sorted(local_p.rglob('attributes_other_*.csv'))
            if not caravan_files:
                raise FileNotFoundError(
                    'No Caravan attribute coordinate files '
                    f"('attributes_other_*.csv') found under '{local_p}'."
                )
            return pd.concat(
                [_read_csv_preserving_id(f, id_col_arg) for f in caravan_files],
                ignore_index=True,
            )
        if local_p.stat().st_size == 0:
            raise ValueError(
                f"Coordinate file '{path_str}' is empty or has no header."
            )
        path_str = str(local_p)

    if path_str.endswith(_SUPPORTED_PARQUET_EXTS):
        return pd.read_parquet(path_str)
    return _read_csv_preserving_id(path_str, id_col_arg)


def _load_coords_table(
    file_path: str | Path,
    lat_col_arg: str | None = None,
    lon_col_arg: str | None = None,
    id_col_arg: str | None = None,
    area_col_arg: str | None = None,
) -> tuple[list[tuple[float, float]], list[str | None], list[float | None]]:
    """Parse coords, optional IDs, and optional expected areas in one pass."""
    path_str = (
        validate_gcs_uri(file_path)
        if is_gcs_path(file_path)
        else str(file_path)
    )
    df = _read_single_coord_table(path_str, id_col_arg=id_col_arg)
    if df.empty and len(df.columns) == 0:
        raise ValueError(
            f"Coordinate file '{file_path}' is empty or has no header."
        )

    fieldnames = [str(c) for c in df.columns]
    lat_col = _resolve_column(
        fieldnames, lat_col_arg, _LAT_COLUMN_ALLOWLIST, 'lat', required=True
    )
    lon_col = _resolve_column(
        fieldnames, lon_col_arg, _LON_COLUMN_ALLOWLIST, 'lon', required=True
    )
    id_col = _resolve_column(
        fieldnames, id_col_arg, _ID_COLUMN_ALLOWLIST, 'id', required=False
    )
    if lat_col is None or lon_col is None:
        raise ValueError('Failed to resolve required lat/lon columns.')

    coords = list(
        zip(
            pd.to_numeric(df[lat_col], errors='raise').astype(float),
            pd.to_numeric(df[lon_col], errors='raise').astype(float),
            strict=True,
        )
    )
    if id_col is not None:
        ids: list[str | None] = [
            str(v).strip() if pd.notna(v) and str(v).strip() != '' else None
            for v in df[id_col]
        ]
    else:
        ids = [None] * len(coords)

    if area_col_arg is not None:
        if area_col_arg not in df.columns:
            raise ValueError(
                f"--area-col '{area_col_arg}' not found in "
                f'columns {list(df.columns)}.'
            )
        areas: list[float | None] = [
            float(v) if pd.notna(v) else None
            for v in pd.to_numeric(df[area_col_arg], errors='raise')
        ]
    else:
        areas = [None] * len(coords)

    return coords, ids, areas


def load_coords_from_file(
    file_path: str | Path,
    lat_col_arg: str | None = None,
    lon_col_arg: str | None = None,
    id_col_arg: str | None = None,
) -> tuple[list[tuple[float, float]], list[str | None]]:
    """Parse lat/lon coordinates and optional IDs from an explicit path."""
    coords, ids, _ = _load_coords_table(
        file_path,
        lat_col_arg=lat_col_arg,
        lon_col_arg=lon_col_arg,
        id_col_arg=id_col_arg,
    )
    return coords, ids


load_coords_from_csv = load_coords_from_file


def _sanitize_json_value(obj: Any) -> Any:  # noqa: ANN401 - recursive JSON tree
    """Replace non-finite floats with None for strict RFC 8259 JSON export."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _dumps_geojson(payload: Any, *, indent: int | None = None) -> str:  # noqa: ANN401
    """Serialize a GeoJSON payload strictly per RFC 8259 (no bare NaN)."""
    return json.dumps(
        _sanitize_json_value(payload), indent=indent, allow_nan=False
    )


def _sanitize_feature_for_export(feat: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a Feature without substituting 0.0 defaults."""
    props = dict(feat.get('properties') or {})
    gid = props.get('gauge_id')
    if gid is None:
        gid = props.get('catchment_id')
    if gid is None or str(gid).strip() == '':
        raise KeyError(
            'Feature is missing required gauge_id / catchment_id property.'
        )
    gid_str = str(gid).strip()

    geom = feat.get('geometry')
    status = str(props.get('status', 'SUCCESS'))
    if geom is None or status.startswith('MISSING_DATA'):
        nan_val = float('nan')
        return {
            'type': 'Feature',
            'properties': {
                'gauge_id': gid_str,
                'area': nan_val,
                'gauge_lat': nan_val,
                'gauge_lon': nan_val,
                'catchment_id': gid_str,
                'area_km2': nan_val,
                'status': status,
            },
            'geometry': None,
        }

    raw_area = (
        props['area']
        if 'area' in props and props['area'] is not None
        else props.get('area_km2')
    )
    if raw_area is None:
        raise KeyError(
            f"Feature '{gid_str}' is missing required area / area_km2."
        )
    area_val = float(raw_area)

    outlet_val = props.get('outlet')
    if isinstance(outlet_val, dict):
        if (
            outlet_val.get('latitude') is None
            or outlet_val.get('longitude') is None
        ):
            raise KeyError(
                f"Feature '{gid_str}' outlet is missing latitude/longitude."
            )
        snapped_lat = float(outlet_val['latitude'])
        snapped_lon = float(outlet_val['longitude'])
    else:
        if props.get('gauge_lat') is None or props.get('gauge_lon') is None:
            raise KeyError(
                f"Feature '{gid_str}' is missing outlet coordinates."
            )
        snapped_lat = float(props['gauge_lat'])
        snapped_lon = float(props['gauge_lon'])

    return {
        'type': 'Feature',
        'properties': {
            'gauge_id': gid_str,
            'area': round(area_val, 4),
            'gauge_lat': round(snapped_lat, 6),
            'gauge_lon': round(snapped_lon, 6),
            'catchment_id': gid_str,
            'area_km2': round(area_val, 4),
            'status': status,
        },
        'geometry': geom,
    }


def _validate_subdataset_name(subdataset: str) -> str:
    """Validate that a partition subdataset name is path-traversal safe."""
    if (
        not _SAFE_SUBDATASET_RE.fullmatch(subdataset)
        or subdataset in WINDOWS_RESERVED_NAMES
    ):
        raise ValueError(
            f'Invalid Caravan subdataset name {subdataset!r}: must start with '
            'a letter or digit, contain only lowercase letters, digits, and '
            "hyphens (for example, 'camels' or 'camels-us'), and not be a "
            'reserved device name.'
        )
    return subdataset


def _extract_caravan_subdataset(gauge_id: str) -> str:
    """Extract and validate Caravan subdataset prefix from '<ds>_<id>'."""
    parts = gauge_id.strip().split('_')
    if len(parts) < _EXPECTED_COORD_PARTS or not parts[0]:
        raise ValueError(
            f"Gauge ID '{gauge_id}' does not follow the Caravan "
            "'<subdataset>_<id>' naming convention required by "
            '--preserve-caravan-dirs.'
        )
    subdataset = (
        parts[1]
        if parts[0].upper() == 'CARAVAN'
        and len(parts) >= _CARAVAN_PREFIX_PARTS
        and parts[1]
        else parts[0]
    )
    return _validate_subdataset_name(subdataset.lower())


def _features_to_geodataframe(
    sanitized_features: list[dict[str, Any]],
) -> gpd.GeoDataFrame:
    """Convert sanitized Feature dicts (including None geometries) to a GDF."""
    if not sanitized_features:
        return gpd.GeoDataFrame(
            columns=[
                'gauge_id',
                'area',
                'gauge_lat',
                'gauge_lon',
                'catchment_id',
                'area_km2',
                'status',
                'geometry',
            ],
            geometry='geometry',
            crs='EPSG:4326',
        )
    gdf = gpd.GeoDataFrame.from_features(sanitized_features, crs='EPSG:4326')
    contract_cols = [c for c in _SHP_COLUMNS if c in gdf.columns]
    other_cols = [c for c in gdf.columns if c not in contract_cols]
    return gdf[contract_cols + other_cols]


def _validate_output_vector_path(target: str) -> str:
    """Validate an output vector path (extension and optional GCS URI)."""
    out_str = validate_gcs_uri(target) if is_gcs_path(target) else target
    if not out_str.lower().endswith(_SUPPORTED_VECTOR_EXTS):
        raise ValueError(
            f'Unsupported output vector format {Path(out_str).suffix!r} for '
            f'{out_str!r}. Supported extensions: .geojson, .json, .parquet, '
            '.geoparquet, .shp.'
        )
    return out_str


def _write_vector_file(
    target: str,
    gdf: gpd.GeoDataFrame,
    sanitized_features: list[dict[str, Any]],
    *,
    indent: int | None = None,
) -> None:
    """Write a single GeoParquet, Shapefile, or RFC 8259 GeoJSON file."""
    remote = is_gcs_path(target)
    out_str = _validate_output_vector_path(target)
    lower = out_str.lower()

    if lower.endswith(_SUPPORTED_PARQUET_EXTS):
        if not remote:
            Path(out_str).parent.mkdir(parents=True, exist_ok=True)
        gdf.to_parquet(out_str)
        return

    if lower.endswith('.shp'):
        shp_gdf = gdf[[c for c in _SHP_COLUMNS if c in gdf.columns]]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_shp = Path(tmpdir) / Path(out_str).name
            shp_gdf.to_file(tmp_shp, encoding='utf-8')
            tmp_cpg = tmp_shp.with_suffix('.cpg')
            if not tmp_cpg.exists():
                tmp_cpg.write_text('UTF-8\n', encoding='utf-8')
            if remote:
                gcs_parent = out_str.rsplit('/', 1)[0]
                for part in Path(tmpdir).iterdir():
                    upload_file_to_gcs(part, f'{gcs_parent}/{part.name}')
            else:
                out_parent = Path(out_str).parent
                out_parent.mkdir(parents=True, exist_ok=True)
                for part in Path(tmpdir).iterdir():
                    shutil.copy(part, out_parent / part.name)
        return

    fc = {'type': 'FeatureCollection', 'features': sanitized_features}
    text = _dumps_geojson(fc, indent=indent) + '\n'
    if remote:
        with fsspec.open(out_str, 'w', encoding='utf-8') as handle:
            handle.write(text)
    else:
        out_path = Path(out_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding='utf-8')


def _write_partition_outputs(
    target_folder: str,
    subdataset: str,
    sanitized_features: list[dict[str, Any]],
    formats: list[str],
    *,
    base_dir: Path | None = None,
) -> None:
    """Write GeoParquet, GeoJSON, and/or Shapefile outputs for a partition."""
    _validate_subdataset_name(subdataset)
    if not is_gcs_path(target_folder):
        resolved_target = Path(target_folder).resolve()
        if base_dir is not None and not resolved_target.is_relative_to(
            base_dir.resolve()
        ):
            raise ValueError(
                f'Refusing to write partition {subdataset!r} outside output '
                f'directory {base_dir.resolve()}: {resolved_target}'
            )
        resolved_target.mkdir(parents=True, exist_ok=True)

    gdf = _features_to_geodataframe(sanitized_features)
    stem = f'{target_folder}/{subdataset}_basin_shapes'

    if 'geoparquet' in formats or 'parquet' in formats:
        _write_vector_file(f'{stem}.geoparquet', gdf, sanitized_features)
    if 'geojson' in formats:
        _write_vector_file(f'{stem}.geojson', gdf, sanitized_features)
    if 'shp' in formats:
        _write_vector_file(f'{stem}.shp', gdf, sanitized_features)
