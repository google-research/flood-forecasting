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

"""Build a stratified multi-continent reference watershed benchmark dataset."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from benchmarks._common import (
    AREA_COLUMN_CANDIDATES,
    get_quadrant,
    get_size_tier,
)
from openhydronet.multimet.utils.geometry import (
    CANDIDATE_ID_COLUMNS,
    extract_polygonal,
    geodesic_area_km2,
)

_EPSG_WGS84: int = 4326
_MAX_SAMPLES_PER_TIER: int = 45
_TARGET_PER_CONTINENT: int = 200
_MIN_ROUND_AREA_KM2: float = 0.01
_CARAVAN_PREFIX_RE = re.compile(r'^caravan_', re.IGNORECASE)

_COORD_COLS: list[str] = [
    'gauge_id', 'latitude', 'longitude', 'calculated_drain_area',
]  # fmt: skip
_ID_CANDIDATES: tuple[str, ...] = (
    'gauge_id', 'Unnamed: 0', 'index',
    *(c for c in CANDIDATE_ID_COLUMNS if c != 'gauge_id'),
)  # fmt: skip
_LAT_CANDIDATES: tuple[str, ...] = (
    'latitude', 'lat', 'gauge_lat', 'CARAVAN:gauge_lat', 'caravan:gauge_lat',
)  # fmt: skip
_LON_CANDIDATES: tuple[str, ...] = (
    'longitude', 'lon', 'gauge_lon', 'CARAVAN:gauge_lon', 'caravan:gauge_lon',
)  # fmt: skip
_AREA_CANDIDATES: tuple[str, ...] = (
    'calculated_drain_area', *AREA_COLUMN_CANDIDATES, 'area',
)  # fmt: skip
_CONTINENTS: tuple[str, ...] = (
    'Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania',
)  # fmt: skip
_CONTINENT_ALIASES: dict[str, str] = {
    'Australia': 'Oceania',
    'Australia/Oceania': 'Oceania',
}
_EXPORT_COLS: list[str] = [
    'gauge_id', 'continent', 'hemisphere', 'size_tier',
    'latitude', 'longitude', 'reference_area_km2', 'geometry_wkt',
]  # fmt: skip


def _resolve_shapefiles(shape_inputs: list[str | Path]) -> list[Path]:
    """Expand --shapes files and directories without hidden fallback paths."""
    shp_paths: list[Path] = []
    for raw in shape_inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            shp_paths.append(p)
        elif p.is_dir():
            matched = sorted(p.rglob('*_basin_shapes.shp'))
            if not matched:
                raise FileNotFoundError(f'No *_basin_shapes.shp found in {p}')
            shp_paths.extend(matched)
        else:
            raise FileNotFoundError(f'Shapefile path does not exist: {p}')
    if not shp_paths:
        raise FileNotFoundError('No shapefiles found from --shapes arguments.')
    return shp_paths


def _find_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    return next((cand for cand in candidates if cand in columns), None)


def _load_coords_csv(csv_path: Path) -> pd.DataFrame:
    """Load and normalize a single coordinate CSV table."""
    if not csv_path.is_file():
        raise FileNotFoundError(f'Coordinate CSV does not exist: {csv_path}')
    df = pd.read_csv(csv_path, dtype=str)
    cols = list(df.columns)
    id_col = _find_col(cols, _ID_CANDIDATES)
    lat_col = _find_col(cols, _LAT_CANDIDATES)
    lon_col = _find_col(cols, _LON_CANDIDATES)
    area_col = _find_col(cols, _AREA_CANDIDATES)
    if id_col is None or lat_col is None or lon_col is None:
        raise KeyError(f'CSV {csv_path} missing ID/lat/lon columns: {cols}')

    raw_ids = df[id_col]
    df = df.loc[raw_ids.notna() & (raw_ids.astype(str).str.strip() != '')]
    norm = pd.DataFrame(
        {
            'gauge_id': df[id_col].astype(str).str.strip(),
            'latitude': pd.to_numeric(df[lat_col], errors='coerce'),
            'longitude': pd.to_numeric(df[lon_col], errors='coerce'),
            'calculated_drain_area': (
                pd.to_numeric(df[area_col], errors='coerce')
                if area_col is not None
                else float('nan')
            ),
        }
    ).dropna(subset=['gauge_id', 'latitude', 'longitude'])
    stripped = norm.assign(
        gauge_id=norm['gauge_id'].str.replace(
            _CARAVAN_PREFIX_RE, '', regex=True
        )
    )
    return pd.concat([norm, stripped], ignore_index=True).drop_duplicates(
        subset=['gauge_id'], keep='first'
    )


def _load_all_coords(raw_csvs: list[str] | None) -> pd.DataFrame:
    """Load and deduplicate all user-supplied coordinate CSV files."""
    csv_paths = list(
        dict.fromkeys(Path(p).expanduser().resolve() for p in (raw_csvs or []))
    )
    if not csv_paths:
        return pd.DataFrame(columns=_COORD_COLS)
    return pd.concat(
        [_load_coords_csv(cp) for cp in csv_paths], ignore_index=True
    ).drop_duplicates(subset=['gauge_id'], keep='first')


def _normalize_world_continents(world: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Ensure WGS84 CRS and canonical continent labels on world polygons."""
    if world.crs is None:
        world = world.set_crs('EPSG:4326')
    elif world.crs.to_epsg() != _EPSG_WGS84:
        world = world.to_crs(epsg=_EPSG_WGS84)

    lower_map = {c.lower(): c for c in world.columns}
    cont_col = next(
        (lower_map[c] for c in ('continent', 'region_un') if c in lower_map),
        None,
    )
    if cont_col is None:
        raise KeyError(
            f'World GeoJSON missing continent/region_un: {list(world.columns)}'
        )
    out = world[[cont_col, 'geometry']].rename(columns={cont_col: 'continent'})
    out['continent'] = (
        out['continent'].astype(str).str.strip().replace(_CONTINENT_ALIASES)
    )
    return out


def _attach_shapefile_fields(
    shapes_gdf: gpd.GeoDataFrame, coords_df: pd.DataFrame
) -> pd.DataFrame:
    """Attach coordinate and area columns from CSVs and shapefile fallbacks."""
    base = shapes_gdf[['gauge_id', 'geometry']]
    merged = (
        base.merge(coords_df, on='gauge_id', how='left')
        if not coords_df.empty
        else base.assign(
            latitude=float('nan'),
            longitude=float('nan'),
            calculated_drain_area=float('nan'),
        )
    )
    shp_cols = list(shapes_gdf.columns)
    for dst, cands in (
        ('latitude', _LAT_CANDIDATES),
        ('longitude', _LON_CANDIDATES),
        ('calculated_drain_area', _AREA_CANDIDATES),
    ):
        if (src := _find_col(shp_cols, cands)) is not None:
            merged[dst] = merged[dst].fillna(
                pd.Series(
                    pd.to_numeric(shapes_gdf[src].to_numpy(), errors='coerce'),
                    index=merged.index,
                )
            )
    return merged.dropna(
        subset=['gauge_id', 'latitude', 'longitude', 'geometry']
    ).copy()


def _repair_and_fill_areas(merged: pd.DataFrame) -> pd.DataFrame:
    """Repair invalid geometries and backfill non-positive areas."""
    invalid = ~merged['geometry'].is_valid
    if invalid.any():
        merged.loc[invalid, 'geometry'] = [
            extract_polygonal(shapely.make_valid(g))
            for g in merged.loc[invalid, 'geometry']
        ]
    merged = merged[~merged['geometry'].is_empty].copy()
    if merged.empty:
        return merged

    areas = pd.to_numeric(merged['calculated_drain_area'], errors='coerce')
    bad = (~np.isfinite(areas)) | (areas <= 0.0)
    merged['calculated_drain_area'] = areas
    if bad.any():
        merged.loc[bad, 'calculated_drain_area'] = merged.loc[
            bad, 'geometry'
        ].apply(geodesic_area_km2)
    return merged[
        np.isfinite(merged['calculated_drain_area'])
        & (merged['calculated_drain_area'] > 0.0)
    ].copy()


def _merge_shapefile_with_world(
    shp_p: Path, coords_df: pd.DataFrame, world: gpd.GeoDataFrame
) -> pd.DataFrame | None:
    """Load one shapefile, attach coordinates/areas, and join continents."""
    shapes_gdf = gpd.read_file(shp_p)
    if shapes_gdf.crs is None:
        raise ValueError(f'Shapefile {shp_p} has no CRS defined.')
    if shapes_gdf.crs.to_epsg() != _EPSG_WGS84:
        shapes_gdf = shapes_gdf.to_crs(epsg=_EPSG_WGS84)

    id_col = _find_col(list(shapes_gdf.columns), _ID_CANDIDATES)
    if id_col is None:
        raise KeyError(
            f'Shapefile {shp_p} missing gauge_id: {list(shapes_gdf.columns)}'
        )
    shapes_gdf = shapes_gdf.rename(columns={id_col: 'gauge_id'})
    ids = shapes_gdf['gauge_id']
    shapes_gdf = shapes_gdf.loc[
        ids.notna() & (ids.astype(str).str.strip() != '')
    ].copy()
    if shapes_gdf.empty:
        return None
    shapes_gdf['gauge_id'] = shapes_gdf['gauge_id'].astype(str).str.strip()

    merged = _repair_and_fill_areas(
        _attach_shapefile_fields(shapes_gdf, coords_df)
    )
    if merged.empty:
        return None

    pts = gpd.GeoDataFrame(
        merged[['gauge_id']],
        geometry=gpd.points_from_xy(merged['longitude'], merged['latitude']),
        crs='EPSG:4326',
    )
    joined = gpd.sjoin(pts, world, how='left', predicate='intersects')
    joined = joined[~joined.index.duplicated(keep='first')]
    merged['continent'] = joined['continent'].to_numpy()
    merged = merged.dropna(subset=['continent'])
    return merged if not merged.empty else None


def _stratified_sample_basins(all_basins: pd.DataFrame) -> pd.DataFrame:
    """Sample balanced basins across continents and drainage-area tiers."""
    cols = [*_COORD_COLS, 'continent', 'geometry']
    candidates: list[pd.DataFrame] = []
    for cont in _CONTINENTS:
        pool = all_basins.loc[all_basins['continent'] == cont, cols].copy()
        if pool.empty:
            continue
        pool['size_tier'] = pool['calculated_drain_area'].apply(get_size_tier)
        tiers = [
            sub.sample(n=min(len(sub), _MAX_SAMPLES_PER_TIER), random_state=42)
            for _, sub in pool.groupby('size_tier')
        ]
        cont_df = pd.concat(tiers, ignore_index=True)
        if len(cont_df) > _TARGET_PER_CONTINENT:
            cont_df = cont_df.sample(n=_TARGET_PER_CONTINENT, random_state=42)
        elif len(cont_df) < _TARGET_PER_CONTINENT and len(pool) > len(cont_df):
            rem = pool[~pool['gauge_id'].isin(cont_df['gauge_id'])]
            n_add = min(_TARGET_PER_CONTINENT - len(cont_df), len(rem))
            cont_df = pd.concat(
                [cont_df, rem.sample(n=n_add, random_state=42)],
                ignore_index=True,
            )
        candidates.append(cont_df)

    if not candidates:
        found = sorted(all_basins['continent'].dropna().unique())
        raise ValueError(
            f'No basins matched {list(_CONTINENTS)}. Found: {found}'
        )

    final_df = pd.concat(candidates, ignore_index=True)
    final_df['hemisphere'] = list(
        map(get_quadrant, final_df['latitude'], final_df['longitude'])
    )
    final_df['geometry_wkt'] = final_df['geometry'].apply(lambda g: g.wkt)
    areas = final_df['calculated_drain_area'].to_numpy(dtype=np.float64)
    final_df['reference_area_km2'] = np.where(
        areas >= _MIN_ROUND_AREA_KM2, np.round(areas, 2), areas
    )
    return final_df[_EXPORT_COLS].copy()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m benchmarks.tools.build_benchmark_dataset',
        description='Build stratified reference watershed benchmark dataset.',
    )
    add = parser.add_argument
    add('--shapes', nargs='+', required=True, help='Shapefile paths or dirs.')
    add('--coords-csv', nargs='*', default=[], help='Coordinate CSV path(s).')
    add('--world-geojson', type=Path, required=True, help='World GeoJSON path.')
    add('--output', type=Path, required=True, help='Output Parquet file path.')
    return parser


def main(argv: list[str] | None = None) -> int:
    """Build benchmark parquet from explicit user-supplied input paths."""
    args = _build_parser().parse_args(argv)
    shp_paths = _resolve_shapefiles(args.shapes)
    world_path = Path(args.world_geojson).expanduser().resolve()
    if not world_path.is_file():
        raise FileNotFoundError(
            f'World GeoJSON file does not exist: {world_path}'
        )

    coords_df = _load_all_coords(args.coords_csv)
    world = _normalize_world_continents(gpd.read_file(world_path))
    merged_frames = [
        m
        for shp_p in shp_paths
        if (m := _merge_shapefile_with_world(shp_p, coords_df, world))
        is not None
    ]
    if not merged_frames:
        raise ValueError(
            'No valid benchmark basins matched shapefiles, coords, and world.'
        )

    all_basins = pd.concat(merged_frames, ignore_index=True).drop_duplicates(
        subset=['gauge_id'], keep='first'
    )
    out_df = _stratified_sample_basins(all_basins)
    out_file = Path(args.output).expanduser().resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_file, index=False)
    sys.stdout.write(
        f'Benchmark dataset created: {len(out_df)} basins -> {out_file}\n'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
