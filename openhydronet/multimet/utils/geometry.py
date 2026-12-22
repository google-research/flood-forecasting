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

"""Catchment geometry loader and normalizer for MultiMet."""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import stat
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import fsspec
import geopandas as gpd
import pandas as pd
import pyproj
import shapely
import shapely.geometry
import shapely.geometry.polygon

from openhydronet.multimet.utils.gcs import configure_gcp_project
from openhydronet.multimet.utils.spatial import BoundingBox
from openhydronet.utils.file_paths import atomic_write_path, get_cache_root

if TYPE_CHECKING:
    from collections.abc import Sequence

    from shapely.geometry.base import BaseGeometry

    SingleGeometrySource = (
        str | os.PathLike[str] | gpd.GeoDataFrame | dict[str, Any]
    )
    GeometrySource = SingleGeometrySource | Sequence[SingleGeometrySource]

logger = logging.getLogger(__name__)

CANDIDATE_ID_COLUMNS: tuple[str, ...] = (
    'basin_id', 'basin', 'gauge_id', 'gauge', 'station_id', 'HYBAS_ID',
    'hybas_id', 'Official_ID', 'official_id', 'watershed_id', 'provider_id',
    'COMID', 'hru_id', 'site_no', 'ID', 'id', 'name'
)  # fmt: skip

SUPPORTED_GEOMETRY_EXTENSIONS: tuple[str, ...] = (
    '.shp', '.geojson', '.gpkg', '.json', '.parquet', '.geoparquet'
)  # fmt: skip

_GAUGE_POINT_SUFFIXES: tuple[str, ...] = (
    '_gauges.shp', '_gauges.geojson', '_gauges.gpkg', '_gauge.shp'
)  # fmt: skip
_SHP_COMPANION_EXTENSIONS: tuple[str, ...] = (
    '.dbf', '.shx', '.prj', '.cpg', '.sbn', '.sbx', '.qix', '.xml'
)  # fmt: skip
_GENERIC_DIR_NAMES: frozenset[str] = frozenset(
    {'staged_shapefiles', 'data', 'shapes'}
)
_REMOTE_PROTOCOLS: frozenset[str] = frozenset({'gs', 'gcs', 's3'})
_GLOB_CHARS: tuple[str, ...] = ('*', '?', '[')
_PRIVATE_DIR_MODE = 0o700
_PRIVATE_FILE_MODE = 0o600
_GROUP_OTHER_MASK = 0o077
_SQ_METERS_PER_KM2 = 1_000_000.0


def _ensure_private_cache_dir(path: Path) -> Path:
    """Create a 0o700 user-private cache directory and verify ownership/mode."""
    cache_root = get_cache_root()
    if path == cache_root or cache_root in path.parents:
        cache_root.parent.mkdir(parents=True, exist_ok=True)
        cur = cache_root
        cur.mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)
        for part in path.relative_to(cache_root).parts:
            cur /= part
            cur.mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir(mode=_PRIVATE_DIR_MODE, exist_ok=True)

    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f'Geometry cache path is not a directory: {path}')
    if hasattr(os, 'geteuid'):
        if st.st_uid != os.geteuid():
            raise PermissionError(
                f'Geometry cache directory is not owned by current user: {path}'
            )
        if (st.st_mode & _GROUP_OTHER_MASK) != 0:
            raise PermissionError(
                'Geometry cache directory is accessible by group/others:'
                f' {path}'
            )
    return path


def _validate_safe_cache_filename(name: str) -> str:
    """Reject path traversal or directory separators in remote filenames."""
    if (
        not name
        or name in {'.', '..'}
        or '..' in name
        or '/' in name
        or '\\' in name
        or '\x00' in name
        or PurePosixPath(name).name != name
    ):
        raise ValueError(f'Unsafe remote geometry filename: {name!r}')
    return name


def _is_basin_geometry_file(path_str: str) -> bool:
    """Return True if path has a supported vector suffix and is not a gauge."""
    lower = path_str.lower()
    return lower.endswith(SUPPORTED_GEOMETRY_EXTENSIONS) and not lower.endswith(
        _GAUGE_POINT_SUFFIXES
    )


def find_vector_file_in_dir(dataset_dir: str | Path) -> Path | None:
    """Find the primary watershed polygon file in a dataset directory."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        return None
    name = dataset_dir.name.lower()
    for pref in (
        f'{name}_basin_shapes.shp',
        f'{name}_basins.shp',
        f'{name}.shp',
        f'{name}.geojson',
        f'{name}.geoparquet',
        f'{name}.parquet',
    ):
        if (candidate := dataset_dir / pref).exists():
            return candidate

    if shps := sorted(dataset_dir.glob('*.shp')):
        basin_shps = [
            s
            for s in shps
            if 'gauge' not in s.name.lower() and 'point' not in s.name.lower()
        ]
        return basin_shps[0] if basin_shps else shps[0]

    for ext in SUPPORTED_GEOMETRY_EXTENSIONS[1:]:
        if matches := sorted(dataset_dir.glob(f'*{ext}')):
            return matches[0]
    return None


def _collect_dir_datasets(directory: Path) -> dict[str, Path]:
    """Collect dataset key-to-vector-file mappings from a single directory."""
    direct_vfs = sorted(
        f
        for f in directory.iterdir()
        if f.is_file()
        and f.suffix.lower() in SUPPORTED_GEOMETRY_EXTENSIONS
        and 'gauge' not in f.name.lower()
        and 'point' not in f.name.lower()
    )
    if len(direct_vfs) > 1:
        use_stem = directory.name in _GENERIC_DIR_NAMES
        return {
            (vf.stem if use_stem else f'{directory.name}_{vf.stem}'): vf
            for vf in direct_vfs
        }
    vf = find_vector_file_in_dir(directory)
    return {directory.name: vf} if vf is not None else {}


def find_all_dataset_dirs(root_dir: str | Path) -> dict[str, Path]:
    """Recursively find all dataset directories with vector files."""
    root_dir = Path(root_dir)
    if root_datasets := _collect_dir_datasets(root_dir):
        return root_datasets

    datasets: dict[str, Path] = {}
    for dirpath, dirnames, _ in root_dir.walk():
        if dirpath == root_dir:
            continue
        if found := _collect_dir_datasets(dirpath):
            for ds_key, vf in found.items():
                if ds_key in datasets:
                    logger.warning(
                        'Duplicate dataset key %r under %s: replacing %s with'
                        ' %s.',
                        ds_key,
                        root_dir,
                        datasets[ds_key],
                        vf,
                    )
                datasets[ds_key] = vf
            dirnames.clear()
    return datasets


def _discover_geometry_files(directory: str | os.PathLike[str]) -> list[str]:
    """Recursively discover supported basin geometry files in a directory."""
    return sorted(
        str(dirpath / fname)
        for dirpath, _, files in Path(directory).walk()
        for fname in files
        if _is_basin_geometry_file(fname)
    )


def _expand_remote_source(raw_s: str, protocol: str) -> list[str]:
    """Expand a remote GCS/S3 file, directory, or glob URI."""
    if protocol in {'gs', 'gcs'}:
        configure_gcp_project()
    fs, path = fsspec.core.url_to_fs(raw_s)
    if any(ch in path for ch in _GLOB_CHARS):
        matches = sorted(fs.glob(path))
        if not matches:
            raise FileNotFoundError(
                f'No files matched remote glob pattern: {raw_s}'
            )
    elif fs.isdir(path):
        matches = [path]
    elif fs.isfile(path):
        return [raw_s]
    else:
        raise FileNotFoundError(f'Remote geometry path does not exist: {raw_s}')
    resolved = [
        f'{protocol}://{sub}'
        for m in matches
        for sub in (sorted(fs.find(m)) if fs.isdir(m) else [m])
        if _is_basin_geometry_file(sub)
    ]
    if not resolved:
        raise FileNotFoundError(
            f'No supported geometry files found for: {raw_s}'
        )
    return resolved


def _expand_path_source(raw_s: str) -> list[str]:
    """Expand a single local or remote path, directory, or glob into files."""
    protocol, _ = fsspec.core.split_protocol(raw_s)
    if protocol in _REMOTE_PROTOCOLS:
        return _expand_remote_source(raw_s, protocol)

    expanded = Path(os.path.expandvars(raw_s)).expanduser()
    if expanded.is_dir():
        if files := _discover_geometry_files(expanded):
            return files
        exts = ', '.join(SUPPORTED_GEOMETRY_EXTENSIONS)
        raise FileNotFoundError(
            f'No supported geometry files ({exts}) found in directory:'
            f' {expanded}'
        )
    if expanded.is_file():
        return [str(expanded)]
    if any(ch in str(expanded) for ch in _GLOB_CHARS):
        parts = expanded.parts
        first_wild = next(
            (
                i
                for i, p in enumerate(parts)
                if any(c in p for c in _GLOB_CHARS)
            ),
            len(parts),
        )
        base = Path(*parts[:first_wild]) if first_wild > 0 else Path()
        matches = (
            sorted(base.glob('/'.join(parts[first_wild:])))
            if base.exists()
            else []
        )
        if not matches:
            raise FileNotFoundError(
                f'No files matched glob pattern: {expanded}'
            )
        resolved = [
            f
            for match in matches
            for f in (
                _discover_geometry_files(match)
                if match.is_dir()
                else (
                    [str(match)]
                    if match.is_file() and _is_basin_geometry_file(match.name)
                    else []
                )
            )
        ]
        if not resolved:
            raise FileNotFoundError(
                f'No supported geometry files matched glob pattern: {expanded}'
            )
        return resolved
    raise FileNotFoundError(f'Geometry source path does not exist: {expanded}')


def _resolve_geometry_sources(
    source: GeometrySource,
) -> list[str | gpd.GeoDataFrame | dict[str, Any]]:
    """Resolve paths, lists, globs, or directories into discrete sources."""
    raw_items: list[Any] = (
        list(source) if isinstance(source, (list, tuple, set)) else [source]
    )
    seen: set[str] = set()
    resolved: list[str | gpd.GeoDataFrame | dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, (gpd.GeoDataFrame, dict)):
            resolved.append(item)
            continue
        if not isinstance(item, (str, os.PathLike)):
            raise TypeError(f'Unsupported geometry source type: {type(item)}')
        raw_s = str(item).strip()
        if not raw_s:
            continue
        proto, _ = fsspec.core.split_protocol(raw_s)
        if (
            not isinstance(item, os.PathLike)
            and ',' in raw_s
            and (
                proto
                or not Path(os.path.expandvars(raw_s)).expanduser().exists()
            )
        ):
            candidates = [p.strip() for p in raw_s.split(',') if p.strip()]
        else:
            candidates = [raw_s]
        for cand in candidates:
            for path_str in _expand_path_source(cand):
                p_proto, _ = fsspec.core.split_protocol(path_str)
                norm = (
                    path_str
                    if p_proto
                    else str(Path(path_str).resolve(strict=False))
                )
                if norm not in seen:
                    seen.add(norm)
                    resolved.append(path_str)
    return resolved


def _discover_remote_bundle_files(
    fs: fsspec.AbstractFileSystem,
    remote_path: str,
    primary_name: str,
) -> list[str]:
    """Return remote files to cache, with shapefile sidecars before primary."""
    primary_pure = PurePosixPath(primary_name)
    primary_ext = primary_pure.suffix
    if primary_ext.lower() != '.shp':
        return [remote_path]
    parent = PurePosixPath(remote_path).parent
    prefix = '' if parent == PurePosixPath('.') else f'{parent.as_posix()}/'
    stem, is_upper = primary_pure.stem, primary_ext.isupper()
    companions = [
        cand
        for ext in _SHP_COMPANION_EXTENSIONS
        if fs.exists(
            cand := f'{prefix}{stem}{ext.upper() if is_upper else ext}'
        )
        is True
    ]
    companions.append(remote_path)
    return companions


def _cache_remote_geometry_bundle(
    fs: fsspec.AbstractFileSystem,
    remote_path: str,
    source_str: str,
) -> Path:
    """Cache a remote multi-file vector bundle into a 0o700 user-private dir."""
    geom_cache_root = _ensure_private_cache_dir(get_cache_root() / 'geometries')
    remote_pure = PurePosixPath(remote_path)
    parent_dir = (
        ''
        if remote_pure.parent == PurePosixPath('.')
        else remote_pure.parent.as_posix()
    )
    dir_hash = hashlib.sha256(
        f'{source_str}\0{parent_dir}'.encode()
    ).hexdigest()[:24]
    cache_dir = _ensure_private_cache_dir(geom_cache_root / dir_hash).resolve()

    primary_name = _validate_safe_cache_filename(remote_pure.name)
    local_target = (cache_dir / primary_name).resolve()
    if not local_target.is_relative_to(cache_dir):
        raise ValueError(
            f'Remote geometry filename escapes cache directory: {remote_path!r}'
        )
    if local_target.exists():
        return local_target

    bundle_files = _discover_remote_bundle_files(fs, remote_path, primary_name)
    logger.info(
        'Caching remote geometry bundle from %s to %s', source_str, local_target
    )
    for remote_file in bundle_files:
        fname = _validate_safe_cache_filename(PurePosixPath(remote_file).name)
        dest = (cache_dir / fname).resolve()
        if not dest.is_relative_to(cache_dir):
            raise ValueError(
                f'Remote companion file escapes cache dir: {remote_file!r}'
            )
        with atomic_write_path(
            dest, suffix=f'_{fname}', mode=_PRIVATE_FILE_MODE
        ) as tmp_dest:
            getter = fs.get_file if hasattr(fs, 'get_file') else fs.get
            getter(remote_file, str(tmp_dest))
    return local_target


def _iter_polygons(geom: BaseGeometry) -> list[shapely.Polygon]:
    """Recursively collect non-empty Polygon parts from any geometry."""
    if geom.is_empty:
        return []
    if isinstance(geom, shapely.Polygon):
        return [geom]
    if geom.geom_type in {'MultiPolygon', 'GeometryCollection'}:
        parts: list[shapely.Polygon] = []
        for part in shapely.get_parts(geom):
            parts.extend(_iter_polygons(part))
        return parts
    return []


def extract_polygonal(geom: BaseGeometry) -> BaseGeometry:
    """Extract only Polygon/MultiPolygon parts from a GeometryCollection."""
    if geom.geom_type != 'GeometryCollection':
        return geom
    polys = _iter_polygons(geom)
    if not polys:
        return shapely.geometry.Polygon()
    return polys[0] if len(polys) == 1 else shapely.unary_union(polys)


def _read_path_geodataframe(source_str: str) -> gpd.GeoDataFrame:
    """Read a local or remote geometry file path into a GeoDataFrame."""
    proto, _ = fsspec.core.split_protocol(source_str)
    if proto in _REMOTE_PROTOCOLS:
        if proto in {'gs', 'gcs'}:
            configure_gcp_project()
        fs, path = fsspec.core.url_to_fs(source_str)
        ext = PurePosixPath(path).suffix.lower()
        if ext in {'.geojson', '.json'}:
            with fsspec.open(source_str, 'r') as f:
                return gpd.read_file(f)
        if ext in {'.parquet', '.geoparquet'}:
            with fsspec.open(source_str, 'rb') as f:
                return gpd.read_parquet(f)
        return gpd.read_file(
            _cache_remote_geometry_bundle(fs, path, source_str)
        )
    if Path(source_str).suffix.lower() in {'.parquet', '.geoparquet'}:
        return gpd.read_parquet(source_str)
    return gpd.read_file(source_str)


def _read_raw_geodataframe(source: SingleGeometrySource) -> gpd.GeoDataFrame:
    """Read a single local, remote, GeoJSON-dict, or in-memory source."""
    if isinstance(source, gpd.GeoDataFrame):
        return source.copy()
    if isinstance(source, (str, os.PathLike)):
        return _read_path_geodataframe(str(source))
    if isinstance(source, dict):
        features = (
            source.get('features', [source])
            if source.get('type') == 'FeatureCollection'
            else [source]
        )
        return gpd.GeoDataFrame.from_features(features, crs='EPSG:4326')
    raise TypeError(f'Unsupported geometry source type: {type(source)}')


def _extract_basin_ids(
    gdf: gpd.GeoDataFrame,
    source: SingleGeometrySource,
    id_column: str | None,
) -> pd.Index:
    """Resolve non-null string basin IDs from columns, index, or stem."""
    if id_column is not None:
        if id_column not in gdf.columns:
            raise KeyError(
                f"Specified id_column '{id_column}' not found in dataset:"
                f' {source}'
            )
        raw_ids: pd.Series | pd.Index = gdf[id_column]
    elif (
        found := next(
            (c for c in CANDIDATE_ID_COLUMNS if c in gdf.columns), None
        )
    ) is not None:
        raw_ids = gdf[found]
    elif gdf.index.name in CANDIDATE_ID_COLUMNS or (
        not gdf.index.empty and not isinstance(gdf.index, pd.RangeIndex)
    ):
        raw_ids = gdf.index
    else:
        stem = (
            f'{Path(source).stem}_'
            if isinstance(source, (str, os.PathLike))
            else ''
        )
        return pd.Index([f'{stem}basin_{i}' for i in range(len(gdf))])

    if n_missing := int(pd.isna(raw_ids).sum()):
        raise ValueError(
            f'Found {n_missing} missing/NaN basin IDs in geometry source:'
            f' {source}'
        )
    return pd.Index(raw_ids.astype(str), name='basin_id')


def _load_single_basin_geometry(
    source: SingleGeometrySource,
    id_column: str | None = None,
    target_crs: str = 'EPSG:4326',
) -> gpd.GeoDataFrame:
    """Load and standardize a single geometry source."""
    gdf = _read_raw_geodataframe(source)
    if gdf.empty:
        return gpd.GeoDataFrame(columns=['geometry'], crs=target_crs)
    if gdf.geometry.name != 'geometry':
        gdf = gdf.rename_geometry('geometry')

    if gdf.crs is None:
        gdf = gdf.set_crs(target_crs)
    elif gdf.crs.to_string() != target_crs:
        gdf = gdf.to_crs(target_crs)

    gdf = gdf.set_index(_extract_basin_ids(gdf, source, id_column))
    gdf.index.name = 'basin_id'

    geom_col = gdf['geometry']
    invalid_mask = (
        geom_col.notna() & (~geom_col.is_empty) & (~geom_col.is_valid)
    )
    if invalid_mask.any():
        repaired = shapely.make_valid(geom_col.loc[invalid_mask].to_numpy())
        gdf.loc[invalid_mask, 'geometry'] = [
            extract_polygonal(g) for g in repaired
        ]
    return gdf[gdf['geometry'].notna() & (~gdf['geometry'].is_empty)]


def load_basin_geometries(
    source: GeometrySource,
    id_column: str | None = None,
    target_crs: str = 'EPSG:4326',
    *,
    drop_duplicates: bool = True,
) -> gpd.GeoDataFrame:
    """Load and standardize basin geometries into a WGS84 GeoDataFrame."""
    discrete_sources = _resolve_geometry_sources(source)
    if not discrete_sources:
        raise ValueError(f'No geometry sources found for: {source}')

    gdfs = [
        single
        for src in discrete_sources
        if not (
            single := _load_single_basin_geometry(
                src, id_column=id_column, target_crs=target_crs
            )
        ).empty
    ]
    if not gdfs:
        raise ValueError(
            'Input geometry dataset is empty or contains no valid geometries.'
        )

    combined = (
        gdfs[0]
        if len(gdfs) == 1
        else gpd.GeoDataFrame(
            pd.concat(gdfs, axis=0), crs=target_crs, geometry='geometry'
        )
    )
    if combined.index.duplicated().any():
        num_dups = int(combined.index.duplicated().sum())
        if drop_duplicates:
            logger.warning(
                'Dropping %d duplicate basin IDs from combined geometries.',
                num_dups,
            )
            combined = combined[~combined.index.duplicated(keep='first')]
        else:
            dups = list(combined.index[combined.index.duplicated()].unique())
            raise ValueError(
                f'Found {num_dups} duplicate basin IDs across sources'
                f' (samples: {dups[:5]}).'
            )
    return combined


def get_bounding_box(
    gdf: gpd.GeoDataFrame,
    buffer_degrees: float = 0.1,
) -> tuple[float, float, float, float]:
    """Return total bounding box (min_lon, min_lat, max_lon, max_lat)."""
    return BoundingBox.from_geodataframe(
        gdf, buffer_degrees=buffer_degrees
    ).to_tuple()


@functools.lru_cache(maxsize=1)
def _get_wgs84_geod() -> pyproj.Geod:
    """Return a cached WGS84 ellipsoidal Geod calculator."""
    return pyproj.Geod(ellps='WGS84')


def _orient_polygon_ccw(poly: shapely.Polygon) -> shapely.Polygon:
    """Orient polygon to canonical CCW exterior and CW interior rings."""
    if hasattr(shapely, 'orient_polygons'):
        return shapely.orient_polygons(poly)
    return shapely.geometry.polygon.orient(poly, sign=1.0)


def geodesic_area_km2(geom: BaseGeometry | None) -> float:
    """Compute WGS84 geodesic area in km2 for polygonal geometries."""
    if geom is None or geom.is_empty:
        return 0.0
    polys = _iter_polygons(geom)
    if not polys:
        return 0.0
    geod = _get_wgs84_geod()
    total_m2 = sum(
        abs(float(geod.geometry_area_perimeter(_orient_polygon_ccw(poly))[0]))
        for poly in polys
    )
    return total_m2 / _SQ_METERS_PER_KM2
