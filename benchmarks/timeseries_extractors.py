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

"""Benchmark harness for MultiMet catchment-averaged timeseries extraction.

Reconstructs catchment-averaged MultiMet timeseries (``CPC``, ``IMERG``,
``HRES``) from gridded Zarr archives (``--archive-store PRODUCT=URI``) for a
benchmark basin dataset (``--dataset``) over one or more date windows
(``--date-windows START:END``) and compares against canonical MultiMet Zarr
stores (``--canonical-dir``).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import logging
import math
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fsspec
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import shapely.geometry
import shapely.geometry.base
import xarray as xr
from shapely import wkb, wkt

from benchmarks._common import (
    AREA_COLUMN_CANDIDATES,
    MaskErrorSpec,
    compute_mask_and_error_stats,
    get_size_tier,
    normalize_time_index,
    normalize_utc_date,
    positive_int,
    render_markdown_table,
    resolve_benchmark_dataset_path,
    storage_locations_overlap,
    wrap_longitudes_to_180,
)
from openhydronet.multimet.timeseries_extractors.config import (
    FORECAST_LEAD_DAYS,
    MISSING_FRACTION_VAR,
    PRODUCT_BANDS,
    PRODUCT_TYPES,
    Product,
    ProductType,
)
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    GriddedArchiveError,
    extract_from_archive,
    get_archive_spec,
    open_gridded_archive,
)
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
    join_store_path,
)
from openhydronet.multimet.utils.gcs import (
    configure_gcp_project,
    gcs_path_exists,
    is_gcs_path,
)
from openhydronet.multimet.utils.geometry import (
    CANDIDATE_ID_COLUMNS,
    extract_polygonal,
    geodesic_area_km2,
)
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from shapely.geometry.base import BaseGeometry

logger = logging.getLogger(__name__)

SUPPORTED_BENCHMARK_PRODUCTS: tuple[str, ...] = ('CPC', 'IMERG', 'HRES')
MAX_DAYS_PER_EXTRACTION_CHUNK: dict[str, int] = {
    'CPC': 732, 'IMERG': 62, 'HRES': 16,
}  # fmt: skip

HRES_TIER1_END = pd.Timestamp('2023-01-10')
HRES_TIER2_START = pd.Timestamp('2023-01-11')
HRES_TIER2_END = pd.Timestamp('2023-07-11')
HRES_TIER3_START = pd.Timestamp('2023-07-12')
AREA_MISMATCH_REL_THRESHOLD = 0.50

_REF_AREA_MIN = 1e-6
_MIN_CORR_PTS = 2
_VAR_EPS = 1e-12
_ERR_TOL_1E3, _ERR_TOL_1E5 = 1e-3, 1e-5
_PCT_SCALE = 100.0
_UNCOND_PENALTY = -1e9
_LEAD_INT_ATOL = 1e-9
_MIN_PLURAL_UNIT_LEN = 3

_ISO_TS_PART = (
    r'\d{4}-\d{2}-\d{2}'
    r'(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?'
    r'(?:[Zz]|[+-]\d{2}:?\d{2})?'
)
_DATE_WINDOW_RE = re.compile(
    rf'^(?P<start>{_ISO_TS_PART})\s*:\s*(?P<end>{_ISO_TS_PART})$'
)
_CF_TIMEDELTA_UNITS: dict[str, str] = {
    'd': 'D', 'day': 'D', 'h': 'h', 'hr': 'h', 'hour': 'h', 'm': 'min',
    'min': 'min', 'minute': 'min', 's': 's', 'sec': 's', 'second': 's',
    'ms': 'ms', 'millisecond': 'ms', 'us': 'us', 'microsecond': 'us',
    'ns': 'ns', 'nanosecond': 'ns',
}  # fmt: skip
_UNIT_SHORT_S: frozenset[str] = frozenset({'ms', 'us', 'ns'})

_TS_ERROR_SPEC = MaskErrorSpec(
    lhs_name='extracted',
    rhs_name='canonical',
    p50_key='median_abs_err',
    tolerances=(
        ('frac_within_1e_3', _ERR_TOL_1E3),
        ('frac_within_1e_5', _ERR_TOL_1E5),
    ),
    include_var_ratio=True,
    min_corr_pts=_MIN_CORR_PTS,
)
_PER_BASIN_ERROR_SPEC = MaskErrorSpec(
    lhs_name='extracted',
    rhs_name='canonical',
    p50_key='median_abs_err',
    include_var_ratio=True,
    include_pearson=False,
    min_corr_pts=_MIN_CORR_PTS,
)
_PCT_KEYS = (
    'both_valid_pct', 'both_nan_pct',
    'extracted_only_nan_pct', 'canonical_only_nan_pct',
)  # fmt: skip


def parse_product_uri_pairs(
    pairs: Sequence[str] | None, *, flag_name: str = '--archive-store'
) -> dict[str, str]:
    """Parse repeatable ``PRODUCT=URI`` CLI arguments into an uppercase dict."""
    out: dict[str, str] = {}
    for item in pairs or ():
        if '=' not in item:
            raise ValueError(f'Invalid {flag_name} {item!r}; use PRODUCT=URI.')
        key, uri = (part.strip() for part in item.split('=', 1))
        if not key or not uri:
            raise ValueError(f'Invalid {flag_name} {item!r}; empty side.')
        out[key.upper()] = uri
    return out


def classify_hres_upstream_tier(
    start_date: pd.Timestamp, end_date: pd.Timestamp
) -> str:
    """Classify a date window into its HRES upstream source tier."""
    s, e = normalize_utc_date(start_date), normalize_utc_date(end_date)
    if pd.isna(s) or pd.isna(e):
        raise ValueError(
            f'Invalid HRES tier date range: {start_date!r}..{end_date!r}.'
        )
    if e <= HRES_TIER1_END:
        return 'Tier 1 (WB2: 2016-01-01..2023-01-10)'
    if s >= HRES_TIER2_START and e <= HRES_TIER2_END:
        return 'Tier 2 (0.1 deg Archive: 2023-01-11..2023-07-11)'
    if s >= HRES_TIER3_START:
        return 'Tier 3 (ECMWF Open Data: 2023-07-12..2024-09-30)'
    return 'Mixed Tiers'


def parse_date_windows(
    window_specs: Sequence[str],
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Parse ``START:END`` date window strings into UTC Timestamp tuples."""
    if not window_specs:
        raise ValueError('At least one --date-windows START:END is required.')
    parsed: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    for spec in window_specs:
        for raw_tok in str(spec).split(','):
            tok = raw_tok.strip()
            if not tok:
                continue
            if (match := _DATE_WINDOW_RE.match(tok)) is not None:
                start_str, end_str = match.group('start'), match.group('end')
            elif tok.count(':') == 1:
                start_str, end_str = tok.split(':', 1)
            else:
                raise ValueError(
                    f'Invalid date window {tok!r}; use YYYY-MM-DD:YYYY-MM-DD.'
                )
            start_dt = normalize_utc_date(start_str.strip())
            end_dt = normalize_utc_date(end_str.strip())
            if pd.isna(start_dt) or pd.isna(end_dt):
                raise ValueError(f'Invalid date window {tok!r}.')
            if end_dt < start_dt:
                raise ValueError(
                    f'Invalid window {tok!r}: end < start ({end_str}).'
                )
            parsed.append(
                (start_dt, end_dt, f'{start_dt:%Y-%m-%d}:{end_dt:%Y-%m-%d}')
            )
    if not parsed:
        raise ValueError('No valid date windows found in --date-windows.')
    return parsed


def _resolve_and_check_dataset_path(
    dataset_path: str, *, project: str | None = None
) -> tuple[str, bool]:
    resolved, is_remote, _ = resolve_benchmark_dataset_path(
        dataset_path,
        check_exists=True,
        project=project,
        gcs_exists_fn=gcs_path_exists,
    )
    return resolved, is_remote


def _decode_geometry_value(val: object) -> BaseGeometry:
    """Decode one geometry cell (WKB bytes, WKT string, or Shapely geom)."""
    if val is None or isinstance(val, shapely.geometry.base.BaseGeometry):
        return shapely.geometry.Polygon() if val is None else val
    if isinstance(val, (bytes, bytearray, memoryview)):
        return wkb.loads(bytes(val))
    if isinstance(val, str):
        text = val.strip()
        return (
            shapely.geometry.Polygon()
            if not text or text.lower() == 'none'
            else wkt.loads(text)
        )
    if pd.isna(val):
        return shapely.geometry.Polygon()
    raise TypeError(f'Unsupported geometry value type: {type(val).__name__}')


def _clean_geometry(geom: BaseGeometry | None) -> BaseGeometry:
    if geom is None or geom.is_empty:
        return shapely.geometry.Polygon()
    return extract_polygonal(
        geom if geom.is_valid else shapely.make_valid(geom)
    )


def _extract_non_null_basin_ids(
    df: pd.DataFrame, *, dataset_path: str, id_column: str | None
) -> pd.Index:
    if id_column is not None:
        if id_column not in df.columns:
            raise KeyError(f'id_column {id_column!r} not in {dataset_path}.')
        raw_ids: pd.Series | pd.Index = df[id_column]
    elif (
        col := next((c for c in CANDIDATE_ID_COLUMNS if c in df.columns), None)
    ) is not None:
        raw_ids = df[col]
    elif not isinstance(df.index, pd.RangeIndex):
        raw_ids = df.index
    else:
        raise KeyError(
            f'No basin ID column in {dataset_path}; checked '
            f'{CANDIDATE_ID_COLUMNS}.'
        )
    if n_null := int(pd.isna(raw_ids).sum()):
        raise ValueError(f'Found {n_null} missing basin IDs in {dataset_path}.')
    return pd.Index(raw_ids.astype(str), name='basin_id')


def _read_raw_benchmark_gdf(
    resolved_path: str, *, is_remote: bool, dataset_path: str
) -> gpd.GeoDataFrame:
    ext = Path(resolved_path).suffix.lower()
    if ext in ('.parquet', '.geoparquet'):
        try:
            gdf = gpd.read_parquet(resolved_path)
        except ValueError:
            raw_df = pd.read_parquet(resolved_path)
            geom_col = next(
                (
                    c
                    for c in ('geometry_wkt', 'geometry')
                    if c in raw_df.columns
                ),
                None,
            )
            if geom_col is None:
                raise KeyError(
                    f"Parquet {dataset_path} lacks 'geometry_wkt'/'geometry'."
                ) from None
            gdf = gpd.GeoDataFrame(
                raw_df,
                geometry=[_decode_geometry_value(v) for v in raw_df[geom_col]],
                crs='EPSG:4326',
            )
    elif is_remote and ext in ('.geojson', '.json', '.gpkg'):
        with fsspec.open(resolved_path, 'rb') as fh:
            gdf = gpd.read_file(fh)
    else:
        gdf = gpd.read_file(resolved_path)

    if gdf.empty:
        raise ValueError(f'Benchmark dataset {dataset_path} is empty.')
    if gdf.geometry.name != 'geometry':
        gdf = gdf.rename_geometry('geometry')
    if gdf.crs is None:
        return gdf.set_crs('EPSG:4326')
    return gdf if gdf.crs.equals('EPSG:4326') else gdf.to_crs('EPSG:4326')


def _fill_str_col(
    gdf: gpd.GeoDataFrame, col: str, fallbacks: Sequence[str]
) -> list[str]:
    if col not in gdf.columns:
        return list(fallbacks)
    return [
        fb if (pd.isna(val) or not str(val).strip()) else str(val).strip()
        for val, fb in zip(gdf[col], fallbacks, strict=True)
    ]


def _attach_area_diagnostics(
    gdf: gpd.GeoDataFrame, area_mismatch_threshold: float
) -> gpd.GeoDataFrame:
    has_nonempty = np.array(
        [g is not None and not g.is_empty for g in gdf.geometry], dtype=bool
    )
    spherical_area = np.array(
        [geodesic_area_km2(g) for g in gdf.geometry], dtype=np.float64
    )
    ref_col = next(
        (c for c in AREA_COLUMN_CANDIDATES if c in gdf.columns), None
    )
    ref_area = (
        pd.to_numeric(gdf[ref_col], errors='coerce').to_numpy(dtype=np.float64)
        if ref_col is not None
        else np.full(len(gdf), np.nan, dtype=np.float64)
    )
    area_for_tier = np.where(
        np.isfinite(ref_area) & (ref_area > 0.0),
        ref_area,
        np.where(has_nonempty, spherical_area, np.nan),
    )
    has_ref = np.isfinite(ref_area) & (ref_area > _REF_AREA_MIN)
    valid_cmp = has_nonempty & has_ref
    area_rel_diff = np.where(
        valid_cmp,
        np.abs(spherical_area - ref_area) / np.where(has_ref, ref_area, 1.0),
        np.nan,
    )
    gdf['spherical_area_km2'] = spherical_area
    gdf['ref_area_km2'] = ref_area
    gdf['size_tier'] = _fill_str_col(
        gdf, 'size_tier', [get_size_tier(float(a)) for a in area_for_tier]
    )
    gdf['area_rel_diff'] = area_rel_diff
    gdf['is_geometry_revised'] = valid_cmp & (
        area_rel_diff > float(area_mismatch_threshold)
    )
    return gdf


def load_benchmark_dataset(
    dataset_path: str,
    *,
    id_column: str | None = None,
    area_mismatch_threshold: float = AREA_MISMATCH_REL_THRESHOLD,
    project: str | None = None,
) -> gpd.GeoDataFrame:
    """Load a benchmark basin dataset while preserving empty/None rows."""
    resolved_path, is_remote = _resolve_and_check_dataset_path(
        dataset_path, project=project
    )
    gdf = _read_raw_benchmark_gdf(
        resolved_path, is_remote=is_remote, dataset_path=dataset_path
    )
    basin_index = _extract_non_null_basin_ids(
        gdf, dataset_path=dataset_path, id_column=id_column
    )
    gdf = gpd.GeoDataFrame(
        gdf.drop(columns=['geometry']),
        geometry=[_clean_geometry(g) for g in gdf.geometry],
        crs='EPSG:4326',
    ).set_index(basin_index)
    if gdf.index.duplicated().any():
        gdf = gdf[~gdf.index.duplicated(keep='first')].copy()

    gdf['dataset'] = _fill_str_col(
        gdf,
        'dataset',
        [b.split('_', 1)[0] if '_' in b else 'unknown' for b in gdf.index],
    )
    gdf['is_out_of_coverage'] = (
        [
            str(s).startswith('OUT_OF_COVERAGE')
            for s in gdf['delineation_status'].fillna('')
        ]
        if 'delineation_status' in gdf.columns
        else False
    )
    gdf = _attach_area_diagnostics(gdf, area_mismatch_threshold)
    keep = [
        'geometry', 'dataset', 'size_tier', 'ref_area_km2',
        'spherical_area_km2', 'area_rel_diff', 'is_geometry_revised',
        'is_out_of_coverage',
    ]  # fmt: skip
    return gdf[keep].copy()


def _positive_grid_resolution(coords: np.ndarray, default: float) -> float:
    diffs = np.abs(np.diff(np.unique(coords)))
    diffs = diffs[diffs > 0.0]
    return float(np.min(diffs)) if diffs.size > 0 else default


def build_product_weight_matrix(
    product: str,
    archive_uri: str,
    basins_gdf: gpd.GeoDataFrame,
    *,
    num_workers: int = 8,
) -> ZonalWeightMatrix:
    """Precompute the global ``ZonalWeightMatrix`` once for a product grid."""
    spec = get_archive_spec(product)
    with open_gridded_archive(archive_uri) as ds:
        raw_lats = np.asarray(ds['latitude'].to_numpy(), dtype=np.float64)
        raw_lons = np.asarray(ds['longitude'].to_numpy(), dtype=np.float64)

    wrapped_lons = wrap_longitudes_to_180(raw_lons)
    lons = (
        np.sort(wrapped_lons)
        if not np.array_equal(wrapped_lons, raw_lons)
        else wrapped_lons
    )

    return ZonalWeightMatrix.from_geodataframe(
        basins_gdf,
        raw_lats,
        lons,
        cell_res_lat=_positive_grid_resolution(raw_lats, spec.cell_res_lat),
        cell_res_lon=_positive_grid_resolution(lons, spec.cell_res_lon),
        num_workers=num_workers,
    )


def _empty_extracted_chunk(
    prod_enum: Product, basins_gdf: gpd.GeoDataFrame, dates: pd.DatetimeIndex
) -> xr.Dataset:
    basin_ids = [str(b) for b in basins_gdf.index]
    is_fc = PRODUCT_TYPES[prod_enum] == ProductType.FORECAST
    dims = ['basin', 'date', 'lead_time'] if is_fc else ['basin', 'date']
    coords: dict[str, Any] = {'basin': basin_ids, 'date': dates.to_numpy()}
    shape: tuple[int, ...] = (len(basin_ids), len(dates))
    if is_fc:
        leads = FORECAST_LEAD_DAYS[prod_enum]
        shape = (*shape, leads)
        coords['lead_time'] = pd.to_timedelta(
            np.arange(1, leads + 1), unit='D'
        ).to_numpy()
    data_vars = {
        band: (dims, np.full(shape, np.nan, dtype=np.float32))
        for band in PRODUCT_BANDS[prod_enum]
    }
    data_vars[MISSING_FRACTION_VAR[prod_enum]] = (
        dims,
        np.ones(shape, dtype=np.float32),
    )
    return xr.Dataset(data_vars=data_vars, coords=coords)


def extract_window_with_chunking(  # noqa: PLR0913
    product: str,
    archive_uri: str,
    basins_gdf: gpd.GeoDataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    *,
    weights_matrix: ZonalWeightMatrix,
    max_days_per_chunk: int | None = None,
) -> xr.Dataset:
    """Extract a date window from a gridded archive in memory-safe chunks."""
    prod_key = product.strip().upper()
    chunk_days = (
        max_days_per_chunk
        if max_days_per_chunk is not None
        else MAX_DAYS_PER_EXTRACTION_CHUNK.get(prod_key, 365)
    )
    if chunk_days < 1:
        raise ValueError(f'max_days_per_chunk must be >= 1, got {chunk_days}.')
    start_dt, end_dt = (
        normalize_utc_date(start_date),
        normalize_utc_date(end_date),
    )
    if pd.isna(start_dt) or pd.isna(end_dt):
        raise ValueError(
            f'Invalid extraction window: {start_date!r}..{end_date!r}.'
        )
    all_dates = pd.date_range(start_dt, end_dt, freq='1D')
    if len(all_dates) <= chunk_days:
        return extract_from_archive(
            prod_key,
            archive_uri,
            basins_gdf,
            f'{start_dt:%Y-%m-%d}',
            f'{end_dt:%Y-%m-%d}',
            weights_matrix=weights_matrix,
            use_bounding_box=False,
        )

    prod_enum = Product[prod_key]
    datasets: list[xr.Dataset] = []
    any_overlap, last_err = False, None
    for idx in range(0, len(all_dates), chunk_days):
        sub = all_dates[idx : idx + chunk_days]
        try:
            ds_part = extract_from_archive(
                prod_key,
                archive_uri,
                basins_gdf,
                f'{sub[0]:%Y-%m-%d}',
                f'{sub[-1]:%Y-%m-%d}',
                weights_matrix=weights_matrix,
                use_bounding_box=False,
            )
            any_overlap = True
        except GriddedArchiveError as exc:
            msg = str(exc)
            if 'has no overlap' not in msg and 'No timestamps found' not in msg:
                raise
            last_err = exc
            ds_part = _empty_extracted_chunk(prod_enum, basins_gdf, sub)
        datasets.append(ds_part)

    if not any_overlap and last_err is not None:
        raise last_err
    return xr.concat(datasets, dim='date')


def compute_per_basin_nse_kge(
    ext_2d: np.ndarray, can_2d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-basin ``(pearson_r, nse, kge)`` for ``(N_basins, N_pts)``."""
    n_basins = ext_2d.shape[0]
    r_arr = np.full(n_basins, np.nan, dtype=np.float64)
    nse_arr = np.full(n_basins, np.nan, dtype=np.float64)
    kge_arr = np.full(n_basins, np.nan, dtype=np.float64)

    for b in range(n_basins):
        valid = np.isfinite(ext_2d[b]) & np.isfinite(can_2d[b])
        if int(np.sum(valid)) < _MIN_CORR_PTS:
            continue
        ev, cv = (
            ext_2d[b, valid].astype(np.float64),
            can_2d[b, valid].astype(np.float64),
        )
        mse = float(np.mean((ev - cv) ** 2))
        c_mean, e_mean = float(np.mean(cv)), float(np.mean(ev))
        c_cent, e_cent = cv - c_mean, ev - e_mean
        c_var, e_var = (
            float(np.mean(c_cent * c_cent)),
            float(np.mean(e_cent * e_cent)),
        )
        if c_var <= _VAR_EPS and mse <= _VAR_EPS:
            r_arr[b] = nse_arr[b] = kge_arr[b] = 1.0
            continue
        if c_var > _VAR_EPS:
            nse_arr[b] = 1.0 - (mse / c_var)
        if c_var > _VAR_EPS and e_var > _VAR_EPS:
            c_std, e_std = math.sqrt(c_var), math.sqrt(e_var)
            r_val = float(
                np.clip(
                    float(np.mean(e_cent * c_cent)) / (e_std * c_std), -1.0, 1.0
                )
            )
            r_arr[b] = r_val
            if abs(c_mean) > _VAR_EPS:
                alpha, beta = e_std / c_std, e_mean / c_mean
                kge_arr[b] = 1.0 - math.sqrt(
                    (r_val - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2
                )
    return r_arr, nse_arr, kge_arr


def _summarize_skill_distribution(
    metric_arr: np.ndarray, basin_failed: np.ndarray, prefix: str
) -> dict[str, float]:
    finite_mask = np.isfinite(metric_arr)
    valid = metric_arr[finite_mask]
    nan = float('nan')
    pcts = (
        [float(v) for v in np.percentile(valid, [0, 1, 5, 10, 25, 50])]
        if valid.size > 0
        else [nan] * 6
    )
    mean_val = float(np.mean(valid)) if valid.size > 0 else nan

    uncond_mask = finite_mask | basin_failed
    if np.any(uncond_mask):
        uncond = np.where(
            finite_mask[uncond_mask], metric_arr[uncond_mask], _UNCOND_PENALTY
        )
        u_p10, u_p50 = (float(v) for v in np.percentile(uncond, [10, 50]))
    else:
        u_p10 = u_p50 = nan

    return {
        f'min_{prefix}': pcts[0], f'p1_{prefix}': pcts[1],
        f'p5_{prefix}': pcts[2], f'p10_{prefix}': pcts[3],
        f'p25_{prefix}': pcts[4], f'median_{prefix}': pcts[5],
        f'mean_{prefix}': mean_val,
        f'uncond_p10_{prefix}': u_p10, f'uncond_median_{prefix}': u_p50,
    }  # fmt: skip


def _remap_mask_stats(stats: dict[str, Any]) -> dict[str, Any]:
    stats['variance_ratio'] = stats.pop('var_ratio')
    stats.pop('has_nan_discrepancy')
    stats['has_extracted_only_nan_discrepancy'] = bool(
        stats['extracted_only_nan_count'] > 0
    )
    if stats['total_points'] == 0:
        for key in _PCT_KEYS:
            stats[key] = float('nan')
    return stats


def compute_array_metrics(
    ext_arr: np.ndarray, can_arr: np.ndarray
) -> dict[str, Any]:
    """Compute pooled and per-basin metrics on aligned ``(N_basins, ...)``."""
    if ext_arr.shape != can_arr.shape:
        raise ValueError(f'Shape mismatch: {ext_arr.shape} vs {can_arr.shape}.')
    n_basins = int(ext_arr.shape[0])
    stats = _remap_mask_stats(
        compute_mask_and_error_stats(ext_arr, can_arr, _TS_ERROR_SPEC)
    )
    if n_basins == 0 or ext_arr.size == 0:
        nse_arr = kge_arr = np.empty(0, dtype=np.float64)
        basin_failed = np.empty(0, dtype=bool)
    else:
        ext_2d, can_2d = (
            ext_arr.reshape(n_basins, -1),
            can_arr.reshape(n_basins, -1),
        )
        can_fin = np.sum(np.isfinite(can_2d), axis=1)
        both_fin = np.sum(np.isfinite(ext_2d) & np.isfinite(can_2d), axis=1)
        basin_failed = (both_fin < _MIN_CORR_PTS) & (can_fin >= _MIN_CORR_PTS)
        if stats['both_valid_count'] > 0:
            _, nse_arr, kge_arr = compute_per_basin_nse_kge(ext_2d, can_2d)
        else:
            nse_arr = kge_arr = np.full(n_basins, np.nan, dtype=np.float64)

    return {
        'n_basins': n_basins,
        **stats,
        **_summarize_skill_distribution(nse_arr, basin_failed, 'nse'),
        **_summarize_skill_distribution(kge_arr, basin_failed, 'kge'),
    }


def compute_per_basin_dataframe(
    *,
    product: str,
    variable: str,
    basins_gdf: gpd.GeoDataFrame,
    ext_arr: np.ndarray,
    can_arr: np.ndarray,
) -> pd.DataFrame:
    """Compute a detailed per-basin metric table for ``(product, variable)``."""
    n_basins = len(basins_gdf)
    ext_2d, can_2d = (
        ext_arr.reshape(n_basins, -1),
        can_arr.reshape(n_basins, -1),
    )
    r_arr, nse_arr, kge_arr = compute_per_basin_nse_kge(ext_2d, can_2d)
    rows = [
        {
            'product': product,
            'variable': variable,
            'gauge_id': str(basin_id),
            'dataset': str(meta['dataset']),
            'size_tier': str(meta['size_tier']),
            'ref_area_km2': float(meta['ref_area_km2']),
            'spherical_area_km2': float(meta['spherical_area_km2']),
            'area_rel_diff': float(meta['area_rel_diff']),
            'is_geometry_revised': bool(meta['is_geometry_revised']),
            **_remap_mask_stats(
                compute_mask_and_error_stats(
                    ext_2d[idx], can_2d[idx], _PER_BASIN_ERROR_SPEC
                )
            ),
            'pearson_r': float(r_arr[idx]),
            'nse': float(nse_arr[idx]),
            'kge': float(kge_arr[idx]),
        }
        for idx, (basin_id, meta) in enumerate(basins_gdf.iterrows())
    ]
    return pd.DataFrame(rows)


def _parse_lead_time_days(lead_da: xr.DataArray) -> np.ndarray:
    raw = lead_da.to_numpy()
    if np.issubdtype(raw.dtype, np.timedelta64):
        days_f = (pd.to_timedelta(raw) / pd.Timedelta(days=1)).to_numpy(
            dtype=np.float64
        )
    else:
        raw_u = lead_da.attrs.get('units')
        if raw_u is None or not str(raw_u).strip():
            days_f = np.asarray(raw, dtype=np.float64)
        else:
            tok = str(raw_u).strip().lower()
            norm = (
                tok[:-1]
                if len(tok) >= _MIN_PLURAL_UNIT_LEN
                and tok.endswith('s')
                and tok not in _UNIT_SHORT_S
                else tok
            )
            pd_unit = _CF_TIMEDELTA_UNITS.get(norm)
            if pd_unit is None:
                raise ValueError(f'Unsupported CF lead_time units {raw_u!r}.')
            days_f = (
                np.asarray(raw, dtype=np.float64)
                if pd_unit == 'D'
                else (
                    pd.to_timedelta(raw, unit=pd_unit) / pd.Timedelta(days=1)
                ).to_numpy(dtype=np.float64)
            )
    if not np.all(np.isfinite(days_f)):
        raise ValueError(f'Non-finite lead_time values: {days_f!r}.')
    lead_ints = np.rint(days_f).astype(int)
    if not np.allclose(days_f, lead_ints, rtol=0.0, atol=_LEAD_INT_ATOL):
        raise ValueError(f'Non-integer lead_time days: {days_f!r}.')
    if len(np.unique(lead_ints)) != len(lead_ints):
        raise ValueError(f'Duplicate lead_time days: {lead_ints.tolist()}.')
    return lead_ints


def _align_canonical_slice(  # noqa: PLR0913
    ds_canon: xr.Dataset,
    canonical_basin_map: Mapping[str, Any],
    matched_basin_ids: Sequence[str],
    target_dates: pd.DatetimeIndex,
    *,
    is_forecast: bool,
    lead_days: int = 10,
) -> xr.Dataset:
    raw_keys = [canonical_basin_map[b] for b in matched_basin_ids]
    canon_dates = normalize_time_index(ds_canon['date'].to_numpy())
    if canon_dates.has_duplicates:
        raise ValueError('Canonical store has duplicate floored dates.')
    date_map = {d: i for i, d in enumerate(canon_dates)}
    pairs = [
        (pos, date_map[d])
        for pos, d in enumerate(target_dates)
        if d in date_map
    ]
    if not pairs:
        raise ValueError(
            f'No requested dates [{target_dates[0]:%Y-%m-%d} .. '
            f'{target_dates[-1]:%Y-%m-%d}] in canonical store.'
        )
    present_pos, canon_idxs = zip(*pairs, strict=True)
    ds_sub = (
        ds_canon.sel(basin=raw_keys)
        .isel(date=list(canon_idxs))
        .assign_coords(
            basin=list(matched_basin_ids),
            date=target_dates[list(present_pos)].to_numpy(),
        )
    )
    if len(present_pos) != len(target_dates):
        ds_sub = ds_sub.reindex(date=target_dates.to_numpy(), fill_value=np.nan)
    if is_forecast:
        ds_sub = ds_sub.assign_coords(
            lead_time=_parse_lead_time_days(ds_sub['lead_time'])
        ).reindex(
            lead_time=np.arange(1, lead_days + 1, dtype=int), fill_value=np.nan
        )
    return ds_sub


def _cnt_pct_fmt(
    c_key: str, p_key: str, dec: int
) -> Callable[[pd.Series], str]:
    return lambda r: f'{int(r[c_key]):,} ({r[p_key]:.{dec}f}%)'


def _build_col_specs() -> dict[
    str, tuple[str, str, Callable[[pd.Series], str]]
]:
    specs: dict[str, tuple[str, str, Callable[[pd.Series], str]]] = {
        'upstream_tier': (
            'Upstream Tier',
            ':---',
            lambda r: str(r['upstream_tier']),
        ),
        'lead_time': ('Lead Day', '---:', lambda r: str(int(r['lead_time']))),
        'n_basins': ('Basins', '---:', lambda r: str(int(r['n_basins']))),
        'total_points': (
            'Total Points',
            '---:',
            lambda r: f'{int(r["total_points"]):,}',
        ),
        'both_valid': (
            'Both Valid (Count / %)',
            '---:',
            _cnt_pct_fmt('both_valid_count', 'both_valid_pct', 3),
        ),
        'both_nan': (
            'Both NaN (Count / %)',
            '---:',
            _cnt_pct_fmt('both_nan_count', 'both_nan_pct', 3),
        ),
        'ext_only_nan': (
            'Ext-Only NaN (Count / %)',
            '---:',
            _cnt_pct_fmt(
                'extracted_only_nan_count', 'extracted_only_nan_pct', 4
            ),
        ),
        'can_only_nan': (
            'Canon-Only NaN (Count / %)',
            '---:',
            _cnt_pct_fmt(
                'canonical_only_nan_count', 'canonical_only_nan_pct', 4
            ),
        ),
        'nan_flag': (
            'NaN Flag',
            ':---',
            lambda r: (
                f'`DISCREPANCY ({int(r["extracted_only_nan_count"]):,})`'
                if int(r['extracted_only_nan_count']) > 0
                else '`OK (0)`'
            ),
        ),
    }
    for k, hdr in (
        ('product', 'Product'),
        ('variable', 'Variable'),
        ('basin_subset', 'Basin Subset'),
        ('window', 'Date Window'),
        ('size_tier', 'Size Tier'),
        ('dataset', 'Dataset'),
    ):
        specs[k] = (hdr, ':---', lambda r, col=k: f'`{r[col]}`')
    for k, hdr in (
        ('pearson_r', 'Pearson $r$'),
        ('median_nse', 'Median NSE'),
        ('mean_nse', 'Mean NSE'),
        ('p10_nse', 'P10 NSE'),
        ('median_kge', 'Median KGE'),
        ('mean_kge', 'Mean KGE'),
        ('p10_kge', 'P10 KGE'),
        ('variance_ratio', 'Var Ratio'),
    ):
        specs[k] = (hdr, '---:', lambda r, col=k: f'{r[col]:.6f}')
    for k, hdr in (
        ('bias', 'Bias'),
        ('mae', 'MAE'),
        ('rmse', 'RMSE'),
        ('median_abs_err', 'P50 Err'),
        ('p95_abs_err', 'P95 Err'),
        ('p99_abs_err', 'P99 Err'),
        ('max_abs_err', 'Max Abs Err'),
    ):
        specs[k] = (hdr, '---:', lambda r, col=k: f'{r[col]:.4e}')
    return specs


_COL_SPECS = _build_col_specs()
_MASK_COLS = (
    'n_basins', 'total_points', 'both_valid', 'both_nan',
    'ext_only_nan', 'can_only_nan', 'nan_flag',
)  # fmt: skip
_CORE_SKILL = (
    'pearson_r', 'median_nse', 'mean_nse', 'median_kge',
    'mae', 'rmse', 'max_abs_err',
)  # fmt: skip
_HEADLINE_COLS = (
    'product', 'variable', *_MASK_COLS, 'pearson_r', 'median_nse', 'mean_nse',
    'p10_nse', 'median_kge', 'mean_kge', 'p10_kge', 'bias', 'mae', 'rmse',
    'variance_ratio', 'median_abs_err', 'p95_abs_err', 'p99_abs_err',
    'max_abs_err',
)  # fmt: skip
_GROUP_SKILL = (
    'pearson_r', 'median_nse', 'mean_nse', 'median_kge',
    'bias', 'mae', 'rmse', 'p95_abs_err', 'max_abs_err',
)  # fmt: skip


def _render_df_table(df: pd.DataFrame, col_keys: Sequence[str]) -> list[str]:
    return render_markdown_table(
        [_COL_SPECS[k][0] for k in col_keys],
        [[_COL_SPECS[k][2](r) for k in col_keys] for _, r in df.iterrows()],
        [_COL_SPECS[k][1] for k in col_keys],
    )


def _select_all_matched(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df['basin_subset'] == 'all_matched']
    return sub if not sub.empty else df


def _write_benchmark_markdown_report(  # noqa: PLR0913
    output_dir: Path,
    *,
    dataset_path: str,
    canonical_dir: str,
    archive_stores: Mapping[str, str],
    total_input_basins: int,
    matched_gdf: gpd.GeoDataFrame,
    results: Mapping[str, pd.DataFrame],
    timings: Mapping[str, dict[str, float]],
    area_mismatch_threshold: float = AREA_MISMATCH_REL_THRESHOLD,
) -> str:
    report_path = output_dir / 'benchmark_report.md'
    n_matched = len(matched_gdf)
    revised_gdf = matched_gdf[matched_gdf['is_geometry_revised']]
    n_revised = len(revised_gdf)
    summary_df = results['summary']
    all_summary = _select_all_matched(summary_df)
    tot_ext_nan = int(all_summary['extracted_only_nan_count'].sum())
    nan_status = (
        f'DISCREPANCY DETECTED ({tot_ext_nan:,} extracted-only NaN points)'
        if tot_ext_nan > 0
        else 'PASS (0 extracted-only NaN points across all_matched)'
    )
    lines: list[str] = [
        '# MultiMet Catchment Timeseries Reconstruction Benchmark Report',
        '',
        '## 1. Benchmark Configuration, Missing-Data Audit & Basin Matching',
        '',
        f'- **Input Basin Dataset**: `{dataset_path}`',
        f'- **Canonical MultiMet Store Root**: `{canonical_dir}`',
        f'- **Total Input Basins**: `{total_input_basins}`',
        (
            '- **Canonical Matched Basins (`all_matched`)**: '
            f'`{n_matched} / {total_input_basins}`'
        ),
        f'- **Missing-Data Audit (`extracted_only_nan`)**: **{nan_status}**',
        (
            '- **Protocol**: Zero fallback, zero imputation, explicit NaN '
            f'flags, all `{n_matched}` matched basins '
            f'(`{n_matched - n_revised}` unrevised, `{n_revised}` revised).'
        ),
        '',
        '### Gridded Archive Stores & Wall-Clock Performance',
        '',
        *render_markdown_table(
            [
                'Product',
                'Gridded Archive URI',
                'Weights (s)',
                'Extract (s)',
                'Eval (s)',
            ],
            [
                [
                    f'`{prod}`',
                    f'`{uri}`',
                    *(
                        f'{timings.get(prod, {}).get(k, 0.0):.2f}'
                        for k in ('weights_sec', 'extract_sec', 'eval_sec')
                    ),
                ]
                for prod, uri in archive_stores.items()
            ],
            [':---', ':---', '---:', '---:', '---:'],
        ),
    ]

    sections: tuple[tuple[int, str, pd.DataFrame, Sequence[str]], ...] = (
        (2, 'Primary Headline Summary Metrics', all_summary, _HEADLINE_COLS),
        (
            3,
            'Headline Metrics by Date Window & Upstream Source Tier',
            _select_all_matched(results['by_window']),
            (
                'product',
                'variable',
                'window',
                'upstream_tier',
                *_MASK_COLS,
                *_CORE_SKILL,
            ),
        ),
        (
            4,
            'Headline Metrics by Basin Size Tier',
            _select_all_matched(results['by_size_tier']),
            ('product', 'variable', 'size_tier', *_MASK_COLS, *_GROUP_SKILL),
        ),
        (
            5,
            'Headline Metrics by Source Dataset',
            _select_all_matched(results['by_dataset']),
            ('product', 'variable', 'dataset', *_MASK_COLS, *_GROUP_SKILL),
        ),
    )
    for num, title, tbl_df, cols in sections:
        lines.extend(
            [
                '',
                f'## {num}. {title} (`all_matched`, n={n_matched})',
                '',
                *_render_df_table(tbl_df, cols),
            ]
        )

    hres_lead_df = results['hres_by_lead']
    if not hres_lead_df.empty:
        lines.extend(
            [
                '',
                (
                    '## 6. Headline HRES Forecast Lead-Time Breakdown '
                    f'(`all_matched`, n={n_matched})'
                ),
                '',
                *_render_df_table(
                    _select_all_matched(hres_lead_df),
                    (
                        'variable',
                        'upstream_tier',
                        'lead_time',
                        *_MASK_COLS,
                        *_CORE_SKILL,
                    ),
                ),
            ]
        )

    if not revised_gdf.empty:
        pct_str = f'{area_mismatch_threshold * _PCT_SCALE:g}'
        rev_hdrs = [
            'Gauge ID', 'Dataset', 'Size Tier',
            'Reference Area ($\\text{km}^2$)',
            'Geodesic Polygon Area ($\\text{km}^2$)',
            'Relative Diff ($\\times$)',
        ]  # fmt: skip
        subset_cols = (
            'product', 'variable', 'basin_subset', 'n_basins', 'total_points',
            'both_valid', 'ext_only_nan', 'can_only_nan', *_CORE_SKILL,
        )  # fmt: skip
        lines.extend(
            [
                '',
                '## 7. Diagnostic Appendix: Polygon-Area Revision Attribution',
                '',
                (
                    '> **Note**: Headline tables include 100% of `all_matched` '
                    'basins. Below attributes upstream polygon revisions '
                    f'($|\\Delta A| / A_{{\\text{{ref}}}} > {pct_str}\\%$).'
                ),
                '',
                *render_markdown_table(
                    rev_hdrs,
                    [
                        [
                            f'`{gid}`',
                            f'`{r["dataset"]}`',
                            f'`{r["size_tier"]}`',
                            f'{r["ref_area_km2"]:.2f}',
                            f'{r["spherical_area_km2"]:.2f}',
                            f'{r["area_rel_diff"]:.2f}x',
                        ]
                        for gid, r in revised_gdf.iterrows()
                    ],
                    [':---', ':---', ':---', '---:', '---:', '---:'],
                ),
                '',
                (
                    '### Diagnostic Subset Comparison (`all_matched` vs. '
                    '`unrevised_geometry` vs. `revised_geometry`)'
                ),
                '',
                *_render_df_table(summary_df, subset_cols),
            ]
        )

    report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(report_path)


def _decode_basin_id(raw: object) -> str:
    if isinstance(raw, (bytes, bytearray, np.bytes_)):
        return bytes(raw).decode('utf-8').rstrip('\x00')
    return str(raw).rstrip('\x00')


def _open_canonical_stores_and_intersect_basins(  # noqa: PLR0913
    canonical_dir: str,
    target_products: Sequence[str],
    in_cov_gdf: gpd.GeoDataFrame,
    dataset_path: str,
    n_out_of_coverage: int,
    *,
    stack: contextlib.ExitStack,
) -> tuple[dict[str, xr.Dataset], dict[str, dict[str, Any]], list[str]]:
    canon_datasets: dict[str, xr.Dataset] = {}
    canon_basin_maps: dict[str, dict[str, Any]] = {}
    for prod_key in target_products:
        canon_uri = join_store_path(canonical_dir, prod_key, 'timeseries.zarr')
        ds_canon = stack.enter_context(open_gridded_archive(canon_uri))
        if 'basin' not in ds_canon.coords:
            raise KeyError(f"Canonical store {canon_uri} missing 'basin'.")
        canon_datasets[prod_key] = ds_canon
        canon_basin_maps[prod_key] = {
            _decode_basin_id(b): b for b in ds_canon['basin'].to_numpy()
        }

    common = set.intersection(*(set(m) for m in canon_basin_maps.values()))
    matched_ids = [str(b) for b in in_cov_gdf.index if str(b) in common]
    if not matched_ids:
        raise ValueError(
            f'Zero in-coverage basins from {dataset_path} '
            f'(n={len(in_cov_gdf)}, out_of_coverage={n_out_of_coverage}) '
            f'matched {list(target_products)} under {canonical_dir}.'
        )
    return canon_datasets, canon_basin_maps, matched_ids


def _format_tier_summary_window(tier_label: str) -> str:
    prefix = tier_label.split(':', 1)[0].strip()
    if prefix.count('(') > prefix.count(')'):
        prefix += ')'
    return f'ALL ({prefix})'


@dataclasses.dataclass(frozen=True)
class _EvalContext:
    matched_gdf: gpd.GeoDataFrame
    matched_ids: Sequence[str]
    basin_subsets: Sequence[tuple[str, np.ndarray]]
    parsed_windows: Sequence[tuple[pd.Timestamp, pd.Timestamp, str]]
    expected_dates: pd.DatetimeIndex
    writer: MultiMetZarrWriter | None
    num_workers: int
    rows_sink: dict[str, list[dict[str, Any]]]
    per_basin_dfs: list[pd.DataFrame]


def _append_window_and_lead_breakdowns(  # noqa: PLR0913
    *,
    base: Mapping[str, str],
    is_forecast: bool,
    lead_days: int,
    ctx: _EvalContext,
    date_map: Mapping[pd.Timestamp, int],
    ext_sub: np.ndarray,
    can_sub: np.ndarray,
) -> None:
    prod_key = base['product']
    tier_dates: dict[str, list[int]] = {}
    for s_dt, e_dt, win_label in ctx.parsed_windows:
        d_idxs = [
            date_map[d]
            for d in pd.date_range(s_dt, e_dt, freq='1D')
            if d in date_map
        ]
        if not d_idxs:
            continue
        tier = (
            classify_hres_upstream_tier(s_dt, e_dt)
            if prod_key == 'HRES'
            else 'Single Source'
        )
        tier_dates.setdefault(tier, []).extend(d_idxs)
        e_w = ext_sub[:, d_idxs, :] if is_forecast else ext_sub[:, d_idxs]
        c_w = can_sub[:, d_idxs, :] if is_forecast else can_sub[:, d_idxs]
        ctx.rows_sink['window'].append(
            {
                **base,
                'window': win_label,
                'upstream_tier': tier,
                'n_days': len(d_idxs),
                **compute_array_metrics(e_w, c_w),
            }
        )

    if prod_key == 'HRES' and len(ctx.parsed_windows) > 1:
        for tier, t_idxs in tier_dates.items():
            uniq = sorted(set(t_idxs))
            ctx.rows_sink['window'].append(
                {
                    **base,
                    'window': _format_tier_summary_window(tier),
                    'upstream_tier': tier,
                    'n_days': len(uniq),
                    **compute_array_metrics(
                        ext_sub[:, uniq, :], can_sub[:, uniq, :]
                    ),
                }
            )

    if not is_forecast:
        return

    lead_groups: list[tuple[str, list[int] | None]] = [('ALL', None)]
    if prod_key == 'HRES':
        lead_groups.extend(
            (t, sorted(set(idxs))) for t, idxs in tier_dates.items()
        )
    for tier, d_sel in lead_groups:
        n_days = len(ctx.expected_dates) if d_sel is None else len(d_sel)
        for l_idx in range(lead_days):
            e_sl = (
                ext_sub[:, :, l_idx]
                if d_sel is None
                else ext_sub[:, d_sel, l_idx]
            )
            c_sl = (
                can_sub[:, :, l_idx]
                if d_sel is None
                else can_sub[:, d_sel, l_idx]
            )
            ctx.rows_sink['hres_lead'].append(
                {
                    **base,
                    'upstream_tier': tier,
                    'lead_time': l_idx + 1,
                    'n_days': n_days,
                    **compute_array_metrics(e_sl, c_sl),
                }
            )


def _evaluate_variable_breakdowns(  # noqa: PLR0913
    *,
    prod_key: str,
    var_name: str,
    is_forecast: bool,
    lead_days: int,
    ctx: _EvalContext,
    ext_vals: np.ndarray,
    can_vals: np.ndarray,
) -> None:
    group_vals = {
        col: sorted(ctx.matched_gdf[col].unique())
        for col in ('size_tier', 'dataset')
    }
    date_map = {d: idx for idx, d in enumerate(ctx.expected_dates)}
    for subset_name, b_mask in ctx.basin_subsets:
        base = {
            'product': prod_key,
            'variable': var_name,
            'basin_subset': subset_name,
        }
        ext_sub, can_sub = ext_vals[b_mask], can_vals[b_mask]
        ctx.rows_sink['summary'].append(
            {
                **base,
                'n_windows': len(ctx.parsed_windows),
                'n_days': len(ctx.expected_dates),
                **compute_array_metrics(ext_sub, can_sub),
            }
        )
        for col_name, uniq_vals in group_vals.items():
            col_arr = ctx.matched_gdf[col_name].to_numpy()
            for val in uniq_vals:
                g_mask = b_mask & (col_arr == val)
                if np.any(g_mask):
                    ctx.rows_sink[col_name].append(
                        {
                            **base,
                            col_name: val,
                            **compute_array_metrics(
                                ext_vals[g_mask], can_vals[g_mask]
                            ),
                        }
                    )
        _append_window_and_lead_breakdowns(
            base=base,
            is_forecast=is_forecast,
            lead_days=lead_days,
            ctx=ctx,
            date_map=date_map,
            ext_sub=ext_sub,
            can_sub=can_sub,
        )


def _evaluate_single_product(  # noqa: PLR0913
    *,
    prod_key: str,
    archive_uri: str,
    canon_uri: str,
    ds_canon: xr.Dataset,
    prod_canon_basin_map: Mapping[str, Any],
    ctx: _EvalContext,
) -> dict[str, float]:
    prod_enum = Product[prod_key]
    is_forecast = PRODUCT_TYPES[prod_enum] == ProductType.FORECAST
    lead_days = FORECAST_LEAD_DAYS.get(prod_enum, 10) if is_forecast else 1

    t0 = time.perf_counter()
    weights = build_product_weight_matrix(
        prod_key, archive_uri, ctx.matched_gdf, num_workers=ctx.num_workers
    )
    weights_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    win_parts = [
        extract_window_with_chunking(
            prod_key, archive_uri, ctx.matched_gdf, s, e, weights_matrix=weights
        )
        for s, e, _ in ctx.parsed_windows
    ]
    extract_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    ds_ext = (
        win_parts[0]
        if len(win_parts) == 1
        else xr.concat(win_parts, dim='date')
    )
    ext_dates = normalize_time_index(ds_ext['date'].to_numpy())
    ds_ext = ds_ext.assign_coords(date=ext_dates)
    if ext_dates.duplicated().any():
        ds_ext = ds_ext.isel(
            date=np.where(~ext_dates.duplicated(keep='first'))[0]
        )
    ds_ext = ds_ext.sortby('date').reindex(
        basin=list(ctx.matched_ids),
        date=ctx.expected_dates.to_numpy(),
        fill_value=np.nan,
    )
    m_var = MISSING_FRACTION_VAR.get(prod_enum)
    if m_var and m_var in ds_ext.data_vars:
        ds_ext[m_var] = ds_ext[m_var].fillna(np.float32(1.0))

    ds_can = _align_canonical_slice(
        ds_canon,
        prod_canon_basin_map,
        ctx.matched_ids,
        ctx.expected_dates,
        is_forecast=is_forecast,
        lead_days=lead_days,
    )
    eval_vars = [
        b
        for b in PRODUCT_BANDS[prod_enum]
        if b in ds_ext.data_vars and b in ds_can.data_vars
    ]
    if not eval_vars:
        raise KeyError(
            f'No overlapping variables between {prod_key} '
            f'({list(ds_ext.data_vars)}) and {canon_uri}.'
        )

    dims = ('basin', 'date', 'lead_time') if is_forecast else ('basin', 'date')
    for var_name in eval_vars:
        ext_vals, can_vals = (
            np.asarray(
                ds[var_name]
                .transpose(*dims)
                .compute(scheduler='threads', num_workers=ctx.num_workers)
                .to_numpy(),
                dtype=np.float32,
            )
            for ds in (ds_ext, ds_can)
        )
        ctx.per_basin_dfs.append(
            compute_per_basin_dataframe(
                product=prod_key,
                variable=var_name,
                basins_gdf=ctx.matched_gdf,
                ext_arr=ext_vals,
                can_arr=can_vals,
            )
        )
        _evaluate_variable_breakdowns(
            prod_key=prod_key,
            var_name=var_name,
            is_forecast=is_forecast,
            lead_days=lead_days,
            ctx=ctx,
            ext_vals=ext_vals,
            can_vals=can_vals,
        )

    if ctx.writer is not None:
        ctx.writer.write_or_append(ds_ext, prod_enum, overwrite=True)
    return {
        'weights_sec': weights_sec,
        'extract_sec': extract_sec,
        'eval_sec': time.perf_counter() - t0,
    }


def _resolve_storage_locations(
    canonical_dir: str,
    output_dir: str,
    save_reconstructed_zarr: str | None,
    *,
    project: str | None = None,
) -> tuple[str, str | None]:
    if not str(canonical_dir or '').strip():
        raise ValueError('--canonical-dir must be explicitly provided.')
    if not str(output_dir or '').strip():
        raise ValueError('--output-dir must be explicitly provided.')
    resolved_canonical, _, _ = resolve_benchmark_dataset_path(
        canonical_dir, check_exists=False, project=project
    )
    resolved_save: str | None = None
    if save_reconstructed_zarr is not None:
        if not str(save_reconstructed_zarr).strip():
            raise ValueError(
                '--save-reconstructed-zarr must be non-empty when provided.'
            )
        resolved_save, _, _ = resolve_benchmark_dataset_path(
            save_reconstructed_zarr, check_exists=False, project=project
        )
    if storage_locations_overlap(resolved_save, resolved_canonical):
        raise ValueError(
            f'Refusing to overwrite --canonical-dir: '
            f'{save_reconstructed_zarr!r} overlaps {canonical_dir!r}.'
        )
    return resolved_canonical, resolved_save


def _validate_benchmark_request(  # noqa: PLR0913
    canonical_dir: str,
    output_dir: str,
    archive_stores: Mapping[str, str],
    products: Sequence[str] | None,
    *,
    save_reconstructed_zarr: str | None = None,
    area_mismatch_threshold: float = AREA_MISMATCH_REL_THRESHOLD,
    project: str | None = None,
) -> tuple[str, dict[str, str], list[str], str | None]:
    resolved_canonical, resolved_save = _resolve_storage_locations(
        canonical_dir, output_dir, save_reconstructed_zarr, project=project
    )
    if not archive_stores:
        raise ValueError(
            'At least one --archive-store PRODUCT=URI is required.'
        )
    if (
        not math.isfinite(area_mismatch_threshold)
        or area_mismatch_threshold < 0.0
    ):
        raise ValueError(
            'area_mismatch_threshold must be finite >= 0, got '
            f'{area_mismatch_threshold!r}.'
        )

    raw_stores = {
        str(k).strip().upper(): str(v).strip()
        for k, v in archive_stores.items()
    }
    raw_products = (
        [str(p).strip().upper() for p in products]
        if products is not None
        else list(raw_stores)
    )
    target_products = list(dict.fromkeys(raw_products))
    if not target_products:
        raise ValueError('No products specified for timeseries benchmark.')
    for prod_key in target_products:
        if prod_key not in SUPPORTED_BENCHMARK_PRODUCTS:
            raise ValueError(
                f'Unsupported benchmark product {prod_key!r}. Supported: '
                f'{SUPPORTED_BENCHMARK_PRODUCTS}.'
            )
        if prod_key not in raw_stores:
            raise ValueError(f'Missing --archive-store URI for {prod_key!r}.')
    norm_stores = {
        prod_key: resolve_benchmark_dataset_path(
            uri, check_exists=False, project=project
        )[0]
        for prod_key, uri in raw_stores.items()
    }
    return resolved_canonical, norm_stores, target_products, resolved_save


def run_timeseries_benchmark(  # noqa: PLR0913
    *,
    dataset_path: str,
    canonical_dir: str,
    archive_stores: Mapping[str, str],
    date_windows: Sequence[str],
    output_dir: str,
    products: Sequence[str] | None = None,
    save_reconstructed_zarr: str | None = None,
    id_column: str | None = None,
    area_mismatch_threshold: float = AREA_MISMATCH_REL_THRESHOLD,
    num_workers: int = 8,
    project: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Run the MultiMet catchment timeseries reconstruction benchmark."""
    resolved_canonical, norm_stores, target_products, resolved_save = (
        _validate_benchmark_request(
            canonical_dir,
            output_dir,
            archive_stores,
            products,
            save_reconstructed_zarr=save_reconstructed_zarr,
            area_mismatch_threshold=area_mismatch_threshold,
            project=project,
        )
    )
    parsed_windows = parse_date_windows(date_windows)
    if any(
        is_gcs_path(u)
        for u in (resolved_canonical, resolved_save, *norm_stores.values())
        if u
    ):
        configure_gcp_project(project)

    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    full_gdf = load_benchmark_dataset(
        dataset_path,
        id_column=id_column,
        area_mismatch_threshold=area_mismatch_threshold,
        project=project,
    )
    n_out_cov = int(full_gdf['is_out_of_coverage'].sum())
    in_cov_gdf = full_gdf[~full_gdf['is_out_of_coverage']].copy()

    rows_sink: dict[str, list[dict[str, Any]]] = {
        k: []
        for k in ('summary', 'size_tier', 'dataset', 'window', 'hres_lead')
    }
    per_basin_dfs: list[pd.DataFrame] = []
    timings: dict[str, dict[str, float]] = {}
    expected_dates = pd.DatetimeIndex(
        sorted(
            {
                d
                for s, e, _ in parsed_windows
                for d in pd.date_range(s, e, freq='1D')
            }
        )
    )

    with contextlib.ExitStack() as stack:
        canon_ds, canon_maps, matched_ids = (
            _open_canonical_stores_and_intersect_basins(
                resolved_canonical,
                target_products,
                in_cov_gdf,
                dataset_path,
                n_out_cov,
                stack=stack,
            )
        )
        matched_gdf = in_cov_gdf.loc[matched_ids].copy()
        rev_mask = matched_gdf['is_geometry_revised'].to_numpy(dtype=bool)
        basin_subsets: list[tuple[str, np.ndarray]] = [
            ('all_matched', np.ones(len(matched_gdf), dtype=bool)),
            *(
                (name, m)
                for name, m in (
                    ('unrevised_geometry', ~rev_mask),
                    ('revised_geometry', rev_mask),
                )
                if np.any(m)
            ),
        ]
        ctx = _EvalContext(
            matched_gdf=matched_gdf,
            matched_ids=matched_ids,
            basin_subsets=basin_subsets,
            parsed_windows=parsed_windows,
            expected_dates=expected_dates,
            writer=MultiMetZarrWriter(resolved_save) if resolved_save else None,
            num_workers=num_workers,
            rows_sink=rows_sink,
            per_basin_dfs=per_basin_dfs,
        )
        for prod_key in target_products:
            timings[prod_key] = _evaluate_single_product(
                prod_key=prod_key,
                archive_uri=norm_stores[prod_key],
                canon_uri=join_store_path(
                    resolved_canonical, prod_key, 'timeseries.zarr'
                ),
                ds_canon=canon_ds[prod_key],
                prod_canon_basin_map=canon_maps[prod_key],
                ctx=ctx,
            )

    results: dict[str, pd.DataFrame] = {}
    for sink_key, res_key, fname in (
        ('summary', 'summary', 'summary_metrics.csv'),
        ('size_tier', 'by_size_tier', 'metrics_by_size_tier.csv'),
        ('dataset', 'by_dataset', 'metrics_by_dataset.csv'),
        ('window', 'by_window', 'metrics_by_window.csv'),
        ('hres_lead', 'hres_by_lead', 'hres_metrics_by_lead.csv'),
    ):
        df = pd.DataFrame(rows_sink[sink_key])
        df.to_csv(out_dir_path / fname, index=False)
        results[res_key] = df

    per_basin_df = (
        pd.concat(per_basin_dfs, ignore_index=True)
        if per_basin_dfs
        else pd.DataFrame()
    )
    per_basin_df.to_parquet(
        out_dir_path / 'per_basin_metrics.parquet', index=False
    )
    per_basin_df.to_csv(out_dir_path / 'per_basin_metrics.csv', index=False)
    results['per_basin'] = per_basin_df

    report_path = _write_benchmark_markdown_report(
        out_dir_path,
        dataset_path=dataset_path,
        canonical_dir=resolved_canonical,
        archive_stores={k: norm_stores[k] for k in target_products},
        total_input_basins=len(full_gdf),
        matched_gdf=matched_gdf,
        results=results,
        timings=timings,
        area_mismatch_threshold=area_mismatch_threshold,
    )
    logger.info('Saved benchmark outputs to %s (%s)', out_dir_path, report_path)
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for MultiMet timeseries benchmarking."""
    p = argparse.ArgumentParser(
        prog='python -m benchmarks.timeseries_extractors',
        description=(
            'Reconstruct catchment-averaged MultiMet timeseries (CPC, IMERG, '
            'HRES) from gridded Zarr archives and compare vs. canonical stores.'
        ),
    )
    add = p.add_argument
    add(
        '--dataset',
        required=True,
        help='Benchmark dataset (.parquet/.geojson/.shp/.gpkg).',
    )
    add(
        '--canonical-dir',
        required=True,
        help='Root dir/URI with <PRODUCT>/timeseries.zarr.',
    )
    add(
        '--archive-store',
        dest='archive_stores',
        action='append',
        required=True,
        help='Repeatable PRODUCT=URI archive mapping.',
    )
    add(
        '--date-windows',
        nargs='+',
        required=True,
        help='One or more START:END date windows.',
    )
    add(
        '--output-dir',
        required=True,
        help='Output dir for CSVs, Parquet, and report.',
    )
    add(
        '--products',
        nargs='+',
        default=None,
        help='Product subset (CPC, IMERG, HRES).',
    )
    add(
        '--save-reconstructed-zarr',
        default=None,
        help='Optional dir for reconstructed Zarrs.',
    )
    add(
        '--id-column',
        default=None,
        help='Optional basin ID column in --dataset.',
    )
    add(
        '--area-mismatch-threshold',
        type=float,
        default=AREA_MISMATCH_REL_THRESHOLD,
        help='Relative area diff threshold (default: 0.50).',
    )
    add(
        '--num-workers',
        type=positive_int,
        default=8,
        help='Worker threads (default: 8).',
    )
    add(
        '--project', default=None, help='Optional GCP project for gs:// access.'
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``benchmarks.timeseries_extractors`` CLI."""
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s'
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        archive_stores = parse_product_uri_pairs(args.archive_stores)
        _validate_benchmark_request(
            args.canonical_dir,
            args.output_dir,
            archive_stores,
            args.products,
            save_reconstructed_zarr=args.save_reconstructed_zarr,
            area_mismatch_threshold=args.area_mismatch_threshold,
            project=args.project,
        )
        parse_date_windows(args.date_windows)
    except ValueError as exc:
        parser.error(str(exc))

    kwargs = vars(args)
    kwargs['dataset_path'] = kwargs.pop('dataset')
    kwargs['archive_stores'] = archive_stores
    run_timeseries_benchmark(**kwargs)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
