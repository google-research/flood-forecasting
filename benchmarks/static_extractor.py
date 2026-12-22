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

"""Global benchmarking suite for Caravan static attribute extraction."""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import shapely
import shapely.wkt
from scipy.stats import pearsonr, spearmanr
from tqdm.auto import tqdm

from benchmarks._common import (
    configure_worker_env,
    filter_and_sample_benchmark_df,
    format_percentile_tail,
    load_benchmark_parquet,
    percentile_ladder,
    positive_int,
    render_ascii_table,
    render_markdown_table,
)
from openhydronet.multimet.catchment_delineation.datasets import HYDROSHEDS_90M
from openhydronet.multimet.static_extractor.config import MAJORITY_PROPERTIES
from openhydronet.multimet.static_extractor.extractor import (
    ExtractorSpec,
    StaticAttributesExtractor,
    get_worker_extractor,
)
from openhydronet.multimet.static_extractor.schema import (
    ATTRIBUTE_REGISTRY,
    SOURCE_ERA5_CLIMATE,
)
from openhydronet.multimet.utils.gcs import gcs_path_exists
from openhydronet.multimet.utils.geometry import extract_polygonal

if TYPE_CHECKING:
    from collections.abc import Sequence

THEMATIC_DOMAINS: list[str] = [
    'Topography', 'Climate (HydroATLAS)', 'Caravan ERA5 Climate',
    'Hydrology', 'Soils & Geology', 'Land Cover', 'Anthropogenic',
]  # fmt: skip

_REGISTRY_CATEGORY_TO_DOMAIN: dict[str, str] = {
    'Topography': 'Topography',
    'Climate': 'Climate (HydroATLAS)',
    'Soils': 'Soils & Geology',
    'Land Cover': 'Land Cover',
    'Hydrology': 'Hydrology',
    'Anthropogenic': 'Anthropogenic',
}

_PREFIX_DOMAINS: tuple[tuple[tuple[str, ...], str], ...] = (
    (('ele_', 'slp_', 'sgr_', 'basin_area', 'area'), 'Topography'),
    (
        ('tmp_', 'pre_', 'pet_', 'aet_', 'ari_', 'cmi_', 'snw_', 'crf_',
         'run_', 'clz_', 'cls_'),
        'Climate (HydroATLAS)',
    ),
    (
        ('lka_', 'dis_', 'inu_', 'rev_', 'ria_', 'riv_', 'dor_', 'fmh_',
         'fec_', 'wet_', 'lkv_'),
        'Hydrology',
    ),
    (
        ('cly_', 'slt_', 'snd_', 'soc_', 'swc_', 'gwt_', 'kar_', 'ero_',
         'lit_'),
        'Soils & Geology',
    ),
    (
        ('for_', 'crp_', 'pst_', 'ire_', 'urb_', 'gla_', 'prm_', 'pac_',
         'glc_', 'pnv_', 'tbi_', 'tec_'),
        'Land Cover',
    ),
    (
        ('ppd_', 'nli_', 'rdd_', 'hft_', 'gdp_', 'hdi_', 'gad_', 'pop_'),
        'Anthropogenic',
    ),
)  # fmt: skip

_ATTR_METRIC_COLUMNS: tuple[str, ...] = (
    'attribute', 'category', 'type', 'n', 'ref_nan_count',
    'pred_nan_when_ref_valid', 'pearson_r', 'penalized_pearson_r',
    'spearman_rho', 'r2', 'mae', 'rmse', 'max_abs_error',
    'med_rel_error_pct', 'p75_rel_error_pct', 'p90_rel_error_pct',
    'p95_rel_error_pct', 'p99_rel_error_pct', 'max_rel_error_pct',
    'unconditional_within_1pct_pct', 'accuracy_pct',
    'unconditional_accuracy_pct', 'classes_count',
)  # fmt: skip

_CONT_NAN_FIELDS: tuple[str, ...] = (
    'pearson_r', 'penalized_pearson_r', 'spearman_rho', 'r2', 'mae', 'rmse',
    'max_abs_error', 'med_rel_error_pct', 'p75_rel_error_pct',
    'p90_rel_error_pct', 'p95_rel_error_pct', 'p99_rel_error_pct',
    'max_rel_error_pct', 'unconditional_within_1pct_pct',
)  # fmt: skip

_DOMAIN_HEADERS: list[str] = [
    'Thematic Domain', 'Attributes', 'Mean r', 'Penalized Mean r',
    'Median r', 'r >= 0.99 %', 'Med Rel Err %', 'Max Rel Err %', 'Max Abs Err',
]  # fmt: skip
_DS_HEADERS: list[str] = [
    'Dataset', 'Basins', 'Med Area Err %', 'Max Area Err %',
    'Med Attr Err %', 'Max Attr Err %', 'Cat Acc %', 'Mean Time',
]  # fmt: skip
_DETAIL_HEADERS: list[str] = [
    'Attribute', 'Thematic Domain', 'Pearson r', 'R^2',
    'Med Rel Err %', 'Max Rel Err %', 'Max Abs Err',
]  # fmt: skip
_MAJ_HEADERS: list[str] = [
    'Majority Attribute', 'Domain', 'Classes', 'Conditional Acc %',
    'Unconditional Acc % (NaN=wrong)',
]  # fmt: skip
_MAX_ERR_HEADERS: list[str] = [
    'Attribute', 'Thematic Domain', 'Pearson r', 'Med Rel Err %',
    'Max Rel Err %', 'Max Abs Err', 'MAE',
]  # fmt: skip

_MIN_CORR_SAMPLES = 2
_STD_RTOL = 1e-12
_TINY_STD_EPS = 1e-30
_NON_ZERO_EPS = 1e-5
_CONST_RTOL = 1e-5
_CONST_ATOL = 1e-8
_PCT_SCALE = 100.0
_R_HIGH_99 = 0.99
_R_HIGH_95 = 0.95
_R_HIGH_90 = 0.90
_HYDROSHEDS_MIN_LAT: float = HYDROSHEDS_90M.min_lat
_HYDROSHEDS_MAX_LAT: float = HYDROSHEDS_90M.max_lat
_REL_ERR_QS: tuple[float, ...] = (50.0, 75.0, 90.0, 95.0, 99.0, 100.0)
_R_TAIL_QS: tuple[float, ...] = (0.0, 1.0, 5.0, 10.0, 25.0, 50.0)


@dataclass(frozen=True)
class _WorkerTask:
    """Immutable specification for evaluating one basin in a worker."""

    row_dict: dict[str, Any]
    spec: ExtractorSpec
    era5_source: str


def get_attribute_category(attr_name: str) -> str:
    """Categorize an attribute name into canonical thematic domains."""
    defn = ATTRIBUTE_REGISTRY.get(attr_name)
    if defn is not None:
        if defn.source == SOURCE_ERA5_CLIMATE:
            return 'Caravan ERA5 Climate'
        return _REGISTRY_CATEGORY_TO_DOMAIN.get(defn.category, 'Other')
    for prefixes, domain in _PREFIX_DOMAINS:
        if attr_name.startswith(prefixes):
            return domain
    return 'Other'


def _round_or_nan(val: float, ndigits: int) -> float:
    return round(float(val), ndigits) if math.isfinite(val) else np.nan


def _finite_pairs(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Filter finite pairs and return counts of missing values."""
    yt_arr = np.asarray(y_true, dtype=np.float64)
    yp_arr = np.asarray(y_pred, dtype=np.float64)
    ref_fin, pred_fin = np.isfinite(yt_arr), np.isfinite(yp_arr)
    mask = ref_fin & pred_fin
    return (
        yt_arr[mask],
        yp_arr[mask],
        int((~ref_fin).sum()),
        int(ref_fin.sum()),
        int((ref_fin & ~pred_fin).sum()),
    )


def _compute_relative_error_stats(
    y_t: np.ndarray, abs_diff: np.ndarray, ref_valid_count: int
) -> dict[str, float]:
    """Compute relative error percentiles and unconditional within-1% rate."""
    non_zero = np.abs(y_t) > _NON_ZERO_EPS
    if np.any(non_zero):
        rel_errors = (abs_diff[non_zero] / np.abs(y_t[non_zero])) * _PCT_SCALE
        within_count = int(np.sum(rel_errors <= 1.0)) + int(
            np.sum(~non_zero & (abs_diff <= _NON_ZERO_EPS))
        )
        pcts = percentile_ladder(rel_errors, _REL_ERR_QS)
    else:
        within_count = int(np.sum(abs_diff <= _NON_ZERO_EPS))
        pcts = dict.fromkeys(('p50', 'p75', 'p90', 'p95', 'p99', 'max'), np.nan)

    uncond_within = (
        float(within_count / ref_valid_count * _PCT_SCALE)
        if ref_valid_count > 0
        else np.nan
    )
    return {
        'med_rel_error_pct': _round_or_nan(pcts['p50'], 3),
        'p75_rel_error_pct': _round_or_nan(pcts['p75'], 3),
        'p90_rel_error_pct': _round_or_nan(pcts['p90'], 3),
        'p95_rel_error_pct': _round_or_nan(pcts['p95'], 3),
        'p99_rel_error_pct': _round_or_nan(pcts['p99'], 3),
        'max_rel_error_pct': _round_or_nan(pcts['max'], 3),
        'unconditional_within_1pct_pct': _round_or_nan(uncond_within, 2),
    }


def _is_constant_array(arr: np.ndarray) -> tuple[bool, float]:
    """Check scale-invariant constancy and return ``(is_const, scale)``."""
    scale = float(np.max(np.abs(arr)))
    return float(np.std(arr)) <= max(_TINY_STD_EPS, _STD_RTOL * scale), scale


def compute_continuous_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute validation metrics for reference vs. extracted attributes.

    Penalized Pearson r scales positive correlations linearly by prediction
    coverage (``r * coverage``) and clamps negative correlations via
    ``min(r, r * coverage)`` so missingness never moves negative ``r`` upward.
    """
    y_t, y_p, ref_nan, ref_valid, pred_miss = _finite_pairs(y_true, y_pred)
    n = len(y_t)
    counts = {
        'n': n,
        'ref_nan_count': ref_nan,
        'pred_nan_when_ref_valid': pred_miss,
    }
    if n == 0:
        out = {**counts, **dict.fromkeys(_CONT_NAN_FIELDS, np.nan)}
        if ref_valid > 0:
            out['penalized_pearson_r'] = 0.0
            out['unconditional_within_1pct_pct'] = 0.0
        return out

    diff = y_p - y_t
    abs_diff = np.abs(diff)
    rel_stats = _compute_relative_error_stats(y_t, abs_diff, ref_valid)
    pearson_r_val = penalized_r_val = spearman_rho_val = r2_val = np.nan

    if n >= _MIN_CORR_SAMPLES:
        const_t, scale_t = _is_constant_array(y_t)
        const_p, _ = _is_constant_array(y_p)
        atol = _CONST_ATOL if scale_t == 0.0 else 0.0
        exact_const = bool(
            const_t
            and const_p
            and np.allclose(y_t, y_p, rtol=_CONST_RTOL, atol=atol)
        )
        if exact_const:
            pearson_r_val = spearman_rho_val = 1.0
        elif not (const_t or const_p):
            pearson_r_val = float(pearsonr(y_t, y_p)[0])
            spearman_rho_val = float(spearmanr(y_t, y_p)[0])

        coverage = float(n / ref_valid) if ref_valid > 0 else np.nan
        if not np.isnan(pearson_r_val) and ref_valid > 0:
            penalized_r_val = min(pearson_r_val, pearson_r_val * coverage)
        else:
            penalized_r_val = 0.0 if ref_valid > 0 else np.nan

        if not const_t:
            ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
            r2_val = 1.0 - float(np.sum(diff**2)) / ss_tot
        elif exact_const:
            r2_val = 1.0

    return {
        **counts,
        'pearson_r': _round_or_nan(pearson_r_val, 5),
        'penalized_pearson_r': _round_or_nan(penalized_r_val, 5),
        'spearman_rho': _round_or_nan(spearman_rho_val, 5),
        'r2': _round_or_nan(r2_val, 5),
        'mae': _round_or_nan(float(np.mean(abs_diff)), 4),
        'rmse': _round_or_nan(float(np.sqrt(np.mean(diff**2))), 4),
        'max_abs_error': _round_or_nan(float(np.max(abs_diff)), 4),
        **rel_stats,
    }


def compute_categorical_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Compute classification accuracy for discrete majority attributes."""
    y_t_f, y_p_f, ref_nan, ref_valid, pred_miss = _finite_pairs(y_true, y_pred)
    y_t, y_p = y_t_f.astype(np.int64), y_p_f.astype(np.int64)
    n = len(y_t)
    counts = {
        'n': n,
        'ref_nan_count': ref_nan,
        'pred_nan_when_ref_valid': pred_miss,
    }
    if n == 0:
        return {
            **counts,
            'accuracy_pct': np.nan,
            'unconditional_accuracy_pct': 0.0 if ref_valid > 0 else np.nan,
            'classes_count': 0,
        }
    matches = int(np.sum(y_t == y_p))
    uncond_acc = (
        float(matches / ref_valid * _PCT_SCALE) if ref_valid > 0 else np.nan
    )
    return {
        **counts,
        'accuracy_pct': round(float(matches / n * _PCT_SCALE), 2),
        'unconditional_accuracy_pct': _round_or_nan(uncond_acc, 2),
        'classes_count': len(np.unique(np.concatenate([y_t, y_p]))),
    }


def _is_in_hydrosheds_lat_bounds(lat: float) -> bool:
    """Return whether latitude lies within HydroSHEDS [-56.0, 60.0] bounds."""
    return _HYDROSHEDS_MIN_LAT <= lat <= _HYDROSHEDS_MAX_LAT


def _classify_missing_geometry_status(row_dict: dict[str, Any]) -> str:
    """Classify missing-geometry rows with latitude coverage precedence."""
    raw_status = row_dict.get('delineation_status')
    del_status = (
        ''
        if raw_status is None or pd.isna(raw_status)
        else str(raw_status).strip()
    )
    lat_val = row_dict.get('latitude')
    out_of_lat_bounds = (
        lat_val is not None
        and not pd.isna(lat_val)
        and math.isfinite(float(lat_val))
        and not _is_in_hydrosheds_lat_bounds(float(lat_val))
    )
    if del_status.startswith('OUT_OF_COVERAGE'):
        return del_status
    if out_of_lat_bounds:
        return (
            'OUT_OF_COVERAGE: latitude outside '
            f'[{_HYDROSHEDS_MIN_LAT:.1f}, {_HYDROSHEDS_MAX_LAT:.1f}]'
        )
    return del_status or 'MISSING_GEOMETRY'


def _worker_evaluate_basin(
    task: _WorkerTask, *, extractor: StaticAttributesExtractor | None = None
) -> dict[str, Any]:
    """Evaluate a single basin geometry inside a worker or in-process."""
    row = task.row_dict
    gauge_id = row['gauge_id']
    geom_wkt = row.get('geometry_wkt')
    ref_area = float(row['ref_area_km2'])
    base: dict[str, Any] = {
        'gauge_id': gauge_id,
        'dataset': row.get('dataset', 'unknown'),
        'size_tier': row.get('size_tier', 'unknown'),
        'country': row.get('country', 'unknown'),
        'ref_area_km2': ref_area,
        'calc_area_km2': np.nan,
        'area_bias_pct': np.nan,
        'abs_area_err_pct': np.nan,
        'subbasins_count': 0,
        'elapsed_sec': 0.0,
        'extracted_attrs': {},
        'status': 'SUCCESS',
    }
    t0 = time.time()
    ext = extractor or get_worker_extractor(task.spec)
    if geom_wkt is None or pd.isna(geom_wkt) or not str(geom_wkt).strip():
        base['elapsed_sec'] = round(time.time() - t0, 3)
        base['status'] = _classify_missing_geometry_status(row)
        return base

    geom = shapely.wkt.loads(str(geom_wkt))
    if not geom.is_valid:
        geom = extract_polygonal(shapely.make_valid(geom))
    if task.era5_source == 'none':
        res = ext._extract_attributes_for_polygon(  # noqa: SLF001 - skip climate
            geom, catchment_id=gauge_id, era5_source=None, skip_climate=True
        )
    else:
        res = ext.extract_attributes_for_polygon(
            geom, catchment_id=gauge_id, era5_source=task.era5_source
        )
    attrs = dict(res.attributes)
    calc_area = float(attrs.get('basin_area', res.area_km2))
    bias = (
        float((calc_area - ref_area) / ref_area * _PCT_SCALE)
        if ref_area > 0
        else np.nan
    )
    base.update(
        {
            'calc_area_km2': round(calc_area, 2),
            'area_bias_pct': _round_or_nan(bias, 2),
            'abs_area_err_pct': _round_or_nan(abs(bias), 2),
            'subbasins_count': int(res.n_subbasins),
            'elapsed_sec': round(time.time() - t0, 3),
            'extracted_attrs': attrs,
        }
    )
    return base


def _load_benchmark_parquet(
    dataset_path: str | Path,
) -> tuple[pd.DataFrame, str]:
    """Load a local, file://, GCS, or S3 benchmark Parquet table."""
    return load_benchmark_parquet(dataset_path, gcs_exists_fn=gcs_path_exists)


def _align_ref_pred(
    df: pd.DataFrame, results: list[dict[str, Any]], attr_names: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    gids = [r['gauge_id'] for r in results]
    ref_df = (
        df.drop_duplicates(subset=['gauge_id'], keep='first')
        .set_index('gauge_id')
        .reindex(gids)
    )
    pred_df = pd.DataFrame(
        [r.get('extracted_attrs', {}) for r in results], index=gids
    ).reindex(columns=attr_names)
    return ref_df, pred_df


def _to_float_matrix(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return (
        frame[cols]
        .apply(pd.to_numeric, errors='coerce')
        .to_numpy(dtype=np.float64)
    )


def _aggregate_attribute_metrics(
    df: pd.DataFrame, results: list[dict[str, Any]], era5_source: str
) -> tuple[pd.DataFrame, list[str]]:
    """Compute per-attribute validation metrics across evaluated basins."""
    attr_names = [
        c.removeprefix('ref_')
        for c in df.columns
        if c.startswith('ref_') and c != 'ref_area_km2'
    ]
    if era5_source == 'none':
        attr_names = [
            a
            for a in attr_names
            if get_attribute_category(a) != 'Caravan ERA5 Climate'
        ]
    in_cov = [
        r
        for r in results
        if not str(r.get('status', '')).startswith('OUT_OF_COVERAGE')
    ]
    ref_df, pred_df = _align_ref_pred(df, in_cov, attr_names)
    rows = []
    for attr in attr_names:
        y_t = pd.to_numeric(ref_df[f'ref_{attr}'], errors='coerce').to_numpy(
            dtype=np.float64
        )
        y_p = pd.to_numeric(pred_df[attr], errors='coerce').to_numpy(
            dtype=np.float64
        )
        is_cat = attr in MAJORITY_PROPERTIES
        metrics = (
            compute_categorical_metrics(y_t, y_p)
            if is_cat
            else compute_continuous_metrics(y_t, y_p)
        )
        rows.append(
            {
                'attribute': attr,
                'category': get_attribute_category(attr),
                'type': 'categorical' if is_cat else 'continuous',
                **metrics,
            }
        )
    return pd.DataFrame(rows).reindex(columns=_ATTR_METRIC_COLUMNS), attr_names


def _attach_basin_error_summaries(
    df: pd.DataFrame,
    results: list[dict[str, Any]],
    basin_metrics_df: pd.DataFrame,
    attr_names: list[str],
) -> pd.DataFrame:
    """Attach per-basin continuous relative errors and categorical accuracy."""
    n = len(results)
    ref_df, pred_df = _align_ref_pred(df, results, attr_names)
    cont_attrs = [a for a in attr_names if a not in MAJORITY_PROPERTIES]
    cat_attrs = [a for a in attr_names if a in MAJORITY_PROPERTIES]

    med_errs, max_errs = np.full(n, np.nan), np.full(n, np.nan)
    worst_attrs = ['none'] * n
    if cont_attrs and n > 0:
        ref_c = _to_float_matrix(ref_df, [f'ref_{a}' for a in cont_attrs])
        pred_c = _to_float_matrix(pred_df, cont_attrs)
        valid = (
            np.isfinite(ref_c)
            & np.isfinite(pred_c)
            & (np.abs(ref_c) > _NON_ZERO_EPS)
        )
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_err = np.where(
                valid,
                np.abs(pred_c - ref_c) / np.abs(ref_c) * _PCT_SCALE,
                np.nan,
            )
        rows_ok = np.where(valid.any(axis=1))[0]
        if rows_ok.size > 0:
            med_errs[rows_ok] = np.round(
                np.nanmedian(rel_err[rows_ok], axis=1), 2
            )
            max_errs[rows_ok] = np.round(np.nanmax(rel_err[rows_ok], axis=1), 2)
            for r_i, c_i in zip(
                rows_ok, np.nanargmax(rel_err[rows_ok], axis=1), strict=True
            ):
                worst_attrs[int(r_i)] = cont_attrs[int(c_i)]

    cat_accs = np.full(n, np.nan)
    if cat_attrs and n > 0:
        ref_k = _to_float_matrix(ref_df, [f'ref_{a}' for a in cat_attrs])
        pred_k = _to_float_matrix(pred_df, cat_attrs)
        valid_k = np.isfinite(ref_k) & np.isfinite(pred_k)
        total_k = valid_k.sum(axis=1)
        matches = (
            valid_k
            & (
                np.where(valid_k, ref_k, 0).astype(np.int64)
                == np.where(valid_k, pred_k, 0).astype(np.int64)
            )
        ).sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            cat_accs = np.where(
                total_k > 0, np.round(matches / total_k * _PCT_SCALE, 1), np.nan
            )

    basin_metrics_df['median_attr_rel_err_pct'] = med_errs
    basin_metrics_df['max_attr_rel_err_pct'] = max_errs
    basin_metrics_df['worst_attribute'] = worst_attrs
    basin_metrics_df['categorical_acc_pct'] = cat_accs
    return basin_metrics_df


def _idxmax_label(df: pd.DataFrame, value_col: str, label_col: str) -> str:
    clean = df[value_col].dropna()
    return str(df.loc[clean.idxmax(), label_col]) if not clean.empty else 'none'


def _build_domain_rows(
    attr_df: pd.DataFrame, cont: pd.DataFrame
) -> list[list[Any]]:
    """Build per-domain rows including 'Other' whenever present."""
    domains = [
        *THEMATIC_DOMAINS,
        *(['Other'] if (attr_df['category'] == 'Other').any() else []),
    ]
    rows: list[list[Any]] = []
    for dom in domains:
        sub = cont[cont['category'] == dom]
        pen_sub = sub['penalized_pearson_r'].dropna()
        vals = (
            [
                f'{sub["pearson_r"].mean():.4f}',
                f'{pen_sub.mean():.4f}' if not pen_sub.empty else 'N/A',
                f'{sub["pearson_r"].median():.5f}',
                f'{(sub["pearson_r"] >= _R_HIGH_99).mean() * _PCT_SCALE:.1f}%',
                f'{sub["med_rel_error_pct"].median():.2f}%',
                f'{sub["max_rel_error_pct"].max():.2f}%',
                f'{sub["max_abs_error"].max():.2f}',
            ]
            if not sub.empty
            else ['N/A'] * 7
        )
        rows.append([dom, int((attr_df['category'] == dom).sum()), *vals])
    return rows


def _detail_rows(
    sub: pd.DataFrame, *, use_mae: bool = False
) -> list[list[Any]]:
    """Format continuous attribute detail rows for top/bottom/max-err tables."""
    prec = 4 if use_mae else 5
    rows: list[list[Any]] = []
    for _, r in sub.iterrows():
        common = [
            f'{r["med_rel_error_pct"]:.2f}%',
            f'{r["max_rel_error_pct"]:.2f}%',
            f'{r["max_abs_error"]:.4f}',
        ]
        tail = (
            [*common, f'{r["mae"]:.4f}']
            if use_mae
            else [f'{r["r2"]:.5f}', *common]
        )
        rows.append(
            [r['attribute'], r['category'], f'{r["pearson_r"]:.{prec}f}', *tail]
        )
    return rows


def _build_report_context(
    attr_df: pd.DataFrame, basin_df: pd.DataFrame, total_wall_time: float
) -> dict[str, Any]:
    """Compute unified summary metrics and table specs for console/Markdown."""
    succ = int((basin_df['status'] == 'SUCCESS').sum())
    ooc = int(basin_df['status'].str.startswith('OUT_OF_COVERAGE').sum())
    total = len(basin_df)
    in_cov = total - ooc
    in_cov_pct = (_PCT_SCALE * succ / in_cov) if in_cov else 0.0
    cont = attr_df[attr_df['type'] == 'continuous']
    cat = attr_df[attr_df['type'] == 'categorical']
    n_era5 = int((attr_df['category'] == 'Caravan ERA5 Climate').sum())
    n_hydro = len(attr_df) - n_era5

    pen_r = cont['penalized_pearson_r'].dropna()
    pen_mean = float(pen_r.mean()) if not pen_r.empty else np.nan
    r99_n = int((cont['pearson_r'] >= _R_HIGH_99).sum())
    pct_r99 = float((cont['pearson_r'] >= _R_HIGH_99).mean() * _PCT_SCALE)
    pct_r95 = float((cont['pearson_r'] >= _R_HIGH_95).mean() * _PCT_SCALE)
    pct_r90 = float((cont['pearson_r'] >= _R_HIGH_90).mean() * _PCT_SCALE)
    miss_cells = int(attr_df['pred_nan_when_ref_valid'].sum())
    miss_attrs = int((attr_df['pred_nan_when_ref_valid'] > 0).sum())
    ref_nans = int(attr_df['ref_nan_count'].sum())
    cat_acc = float(cat['accuracy_pct'].mean())
    cat_uacc = float(cat['unconditional_accuracy_pct'].mean())
    mean_r = float(cont['pearson_r'].mean())
    med_r = float(cont['pearson_r'].median())
    med_rel = float(cont['med_rel_error_pct'].median())
    max_rel = float(cont['max_rel_error_pct'].max())
    max_abs = float(cont['max_abs_error'].max())
    sec_per_b = total_wall_time / max(1, total)

    r_tail = format_percentile_tail(pen_r, _R_TAIL_QS, precision=4)
    area_tail = format_percentile_tail(
        basin_df['abs_area_err_pct'], _REL_ERR_QS, precision=2, suffix='%'
    )
    worst_area = _idxmax_label(basin_df, 'abs_area_err_pct', 'gauge_id')
    worst_attr = _idxmax_label(cont, 'max_rel_error_pct', 'attribute')
    worst_abs = _idxmax_label(cont, 'max_abs_error', 'attribute')

    summary_items = [
        (
            'Total Basins Evaluated',
            f'{total} (In-Coverage: {in_cov}, Out-of-Coverage: {ooc})',
        ),
        (
            'Total Wall-Clock Time',
            f'{total_wall_time:.2f}s ({sec_per_b:.3f}s / basin)',
        ),
        (
            'In-Coverage Success Rate',
            (
                f'{succ} / {in_cov} ({in_cov_pct:.1f}%, '
                f'In-Coverage Failures: {in_cov - succ})'
            ),
        ),
        (
            'Total Attributes Checked',
            f'{len(attr_df)} ({n_hydro} HydroATLAS + {n_era5} Caravan ERA5)',
        ),
        (
            'Missing Preds (Ref Valid)',
            (
                f'{miss_cells} cells across {miss_attrs} / {len(attr_df)} '
                f'attributes (Ref NaN={ref_nans})'
            ),
        ),
        (
            'Continuous Attributes Mean r',
            f'{mean_r:.4f} (Penalized: {pen_mean:.4f})',
        ),
        ('Continuous Attributes Med r', f'{med_r:.5f}'),
        ('Penalized Pearson r Tail', r_tail),
        (
            'Attributes with r >= 0.99',
            f'{pct_r99:.1f}% ({r99_n} / {len(cont)})',
        ),
        ('Attributes with r >= 0.95', f'{pct_r95:.1f}%'),
        ('Attributes with r >= 0.90', f'{pct_r90:.1f}%'),
        (
            'Categorical Majority Acc',
            f'{cat_acc:.2f}% (Unconditional NaN=wrong: {cat_uacc:.2f}%)',
        ),
        ('Basin Area Error Tail (%)', f'{area_tail} (Worst: {worst_area})'),
        ('Median Attribute Rel Error', f'{med_rel:.2f}%'),
        (
            'Maximum Attribute Rel Error',
            f'{max_rel:.2f}% (Attribute: {worst_attr})',
        ),
        ('Maximum Absolute Error', f'{max_abs:.4f} (Attribute: {worst_abs})'),
    ]

    def _group_rows(col: str) -> list[list[Any]]:
        return [
            [
                str(k),
                len(g),
                f'{g["abs_area_err_pct"].median():.2f}%',
                f'{g["abs_area_err_pct"].max():.2f}%',
                f'{g["median_attr_rel_err_pct"].median():.2f}%',
                f'{g["max_attr_rel_err_pct"].max():.2f}%',
                f'{g["categorical_acc_pct"].mean():.1f}%',
                f'{g["elapsed_sec"].mean():.3f}s',
            ]
            for k, g in basin_df.groupby(col)
        ]

    tables = {
        'domain': (
            'Performance by Thematic Domain',
            _DOMAIN_HEADERS,
            _build_domain_rows(attr_df, cont),
        ),
        'dataset': (
            'Performance by Geographic Region / Dataset',
            _DS_HEADERS,
            _group_rows('dataset'),
        ),
        'tier': (
            'Performance by Basin Size Tier',
            ['Size Tier', *_DS_HEADERS[1:]],
            _group_rows('size_tier'),
        ),
        'majority': (
            'Discrete Categorical Majority Attributes Accuracy',
            _MAJ_HEADERS,
            [
                [
                    r['attribute'],
                    r['category'],
                    int(r['classes_count']),
                    f'{r["accuracy_pct"]:.2f}%',
                    f'{r["unconditional_accuracy_pct"]:.2f}%',
                ]
                for _, r in cat.iterrows()
            ],
        ),
        'top10': (
            'Top 10 Most Accurately Extracted Continuous Attributes',
            _DETAIL_HEADERS,
            _detail_rows(
                cont.sort_values('pearson_r', ascending=False).head(10)
            ),
        ),
        'bottom10': (
            'Bottom 10 Continuous Attributes by Correlation',
            _DETAIL_HEADERS,
            _detail_rows(
                cont.sort_values('pearson_r', ascending=True).head(10)
            ),
        ),
        'max_err': (
            'Top 10 Attributes by Maximum Relative Error',
            _MAX_ERR_HEADERS,
            _detail_rows(
                cont.sort_values('max_rel_error_pct', ascending=False).head(10),
                use_mae=True,
            ),
        ),
    }
    return {
        'n_hydro': n_hydro,
        'n_era5': n_era5,
        'summary_items': summary_items,
        'tables': tables,
    }


def _print_console_summary(ctx: dict[str, Any]) -> None:
    """Write executive summary and tables to stdout."""
    lines = [
        '\n' + '=' * 80,
        'GLOBAL CARAVAN STATIC ATTRIBUTE EXTRACTION BENCHMARK RESULTS',
        '=' * 80,
        *(f'{label:28s} : {value}' for label, value in ctx['summary_items']),
    ]
    for key in ('domain', 'dataset', 'tier', 'majority', 'max_err'):
        title, headers, rows = ctx['tables'][key]
        lines.append('')
        lines.extend(
            render_ascii_table(headers, rows, title=f'--- {title.upper()} ---')
        )
    lines.append('=' * 80)
    sys.stdout.write('\n'.join(lines) + '\n')


def _generate_markdown_report(report_path: Path, ctx: dict[str, Any]) -> None:
    """Write formatted GitHub markdown benchmark report."""
    lines = [
        '# Caravan Static Attributes Extractor: Global Benchmark Report',
        '',
        '> **Validation Benchmark** against published Caravan datasets',
        (
            f'> covering {ctx["n_hydro"]} HydroATLAS v1.0 Level 12 '
            'physiographic/hydro-environmental attributes and '
            f'{ctx["n_era5"]} ERA5 climate metrics.'
        ),
        '',
        '## 1. Executive Summary',
        '',
        *(f'- **{label}**: {value}' for label, value in ctx['summary_items']),
    ]
    section_keys = (
        'domain', 'dataset', 'tier', 'majority', 'top10', 'bottom10', 'max_err'
    )  # fmt: skip
    for sec_num, key in enumerate(section_keys, start=2):
        title, headers, rows = ctx['tables'][key]
        lines.extend(
            [
                '',
                f'## {sec_num}. {title}',
                '',
                *render_markdown_table(headers, rows),
            ]
        )
    lines.append('')
    report_path.write_text('\n'.join(lines), encoding='utf-8')


def _execute_tasks(
    tasks: list[_WorkerTask],
    workers: int,
    pre_ext: StaticAttributesExtractor,
) -> list[dict[str, Any]]:
    """Evaluate tasks in-process (workers<=1) or across a spawn pool."""
    tqdm_kw: dict[str, Any] = {
        'total': len(tasks),
        'desc': 'Evaluating basins',
        'unit': 'basin',
        'dynamic_ncols': True,
    }
    if workers <= 1:
        return [
            _worker_evaluate_basin(task, extractor=pre_ext)
            for task in tqdm(tasks, **tqdm_kw)
        ]
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context('spawn'),
        initializer=configure_worker_env,
    ) as executor:
        futures = {
            executor.submit(_worker_evaluate_basin, task): idx
            for idx, task in enumerate(tasks)
        }
        indexed = [
            (futures[fut], fut.result())
            for fut in tqdm(as_completed(futures), **tqdm_kw)
        ]
    indexed.sort(key=lambda pair: pair[0])
    return [r for _, r in indexed]


def run_benchmark(  # noqa: PLR0913
    dataset_path: str | Path,
    *,
    gdb_path: str | Path | None = None,
    era5_source: str = '',
    output_dir: str | Path = '',
    era5_cache_dir: str | Path | None = None,
    gridded_era5_uri: str | None = None,
    gcs_gdb_uri: str | None = None,
    gcs_era5_climate_uri: str | None = None,
    no_download: bool = False,
    samples: int | None = None,
    regions: list[str] | None = None,
    size_tiers: list[str] | None = None,
    workers: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the Caravan static attributes extraction benchmark."""
    if not dataset_path:
        raise ValueError('dataset_path must be explicitly provided.')
    if not gdb_path and not (no_download and gcs_gdb_uri):
        raise ValueError(
            'gdb_path (or gcs_gdb_uri with no_download=True) must be provided.'
        )
    if not output_dir:
        raise ValueError('output_dir must be explicitly provided.')
    era5_norm = era5_source.lower()
    if era5_norm not in {'hybas', 'gridded', 'none'}:
        raise ValueError("era5_source must be 'hybas', 'gridded', or 'none'.")

    df, ds_label = _load_benchmark_parquet(dataset_path)
    sys.stdout.write(
        f'Loaded benchmark dataset: {len(df)} reference basins from '
        f'{ds_label}\n'
    )
    region_col = 'dataset' if 'dataset' in df.columns else 'continent'
    df = filter_and_sample_benchmark_df(
        df,
        regions=regions,
        size_tiers=size_tiers,
        samples=samples,
        region_col=region_col,
    )
    n_datasets = df['dataset'].nunique() if 'dataset' in df.columns else 1
    sys.stdout.write(
        f'Benchmarking {len(df)} basins across {n_datasets} '
        f"datasets using {workers} workers (era5_source='{era5_norm}')...\n"
        'Initializing extractor...\n'
    )

    use_era5 = era5_norm != 'none'
    eff_cache = era5_cache_dir if use_era5 else None
    eff_grid = gridded_era5_uri if use_era5 else None
    eff_gcs_era5 = gcs_era5_climate_uri if use_era5 else None

    pre_ext = StaticAttributesExtractor(
        gdb_path=gdb_path,
        era5_source=era5_norm if use_era5 else None,
        era5_cache_dir=eff_cache,
        gridded_era5_uri=eff_grid,
        gcs_gdb_uri=gcs_gdb_uri,
        gcs_era5_climate_uri=eff_gcs_era5,
        no_download=no_download,
    )
    worker_spec = ExtractorSpec(
        gdb_path=str(pre_ext.gdb_path)
        if pre_ext.gdb_path is not None
        else None,
        era5_cache_dir=str(eff_cache) if eff_cache else None,
        gridded_era5_uri=eff_grid,
        gcs_gdb_uri=pre_ext.gcs_gdb_uri,
        gcs_era5_climate_uri=eff_gcs_era5,
        no_download=pre_ext.no_download,
    )
    tasks = [
        _WorkerTask(row_dict=rec, spec=worker_spec, era5_source=era5_norm)
        for rec in df.to_dict(orient='records')
    ]

    t0 = time.time()
    results = _execute_tasks(tasks, workers, pre_ext)
    total_wall_time = time.time() - t0

    basin_df = pd.DataFrame(
        [
            {k: v for k, v in r.items() if k != 'extracted_attrs'}
            for r in results
        ]
    )
    attr_df, attr_names = _aggregate_attribute_metrics(df, results, era5_norm)
    basin_df = _attach_basin_error_summaries(df, results, basin_df, attr_names)

    report_ctx = _build_report_context(attr_df, basin_df, total_wall_time)
    _print_console_summary(report_ctx)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    attr_csv = out_dir / 'benchmark_attribute_metrics.csv'
    basin_csv = out_dir / 'benchmark_basin_metrics.csv'
    report_md = out_dir / 'benchmark_report.md'
    attr_df.to_csv(attr_csv, index=False)
    basin_df.to_csv(basin_csv, index=False)
    _generate_markdown_report(report_md, report_ctx)
    sys.stdout.write(
        f'\nSaved attribute-level metrics to: {attr_csv}\n'
        f'Saved basin-level metrics to: {basin_csv}\n'
        f'Generated comprehensive Markdown report: {report_md}\n'
    )
    return attr_df, basin_df


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the static attributes benchmark."""
    parser = argparse.ArgumentParser(
        prog='python -m benchmarks.static_extractor',
        description='Run Caravan static attributes extraction benchmark.',
    )
    add = parser.add_argument
    add('--dataset', required=True, help='Benchmark Parquet path or URI.')
    add('--gdb-path', default=None, help='Local BasinATLAS .gdb/shp/parquet.')
    add(
        '--era5-source',
        required=True,
        choices=['hybas', 'gridded', 'none'],
        help="ERA5 source: 'hybas', 'gridded', or 'none'.",
    )
    add('-o', '--output-dir', required=True, help='Output directory.')
    add('--era5-cache-dir', default=None, help='Continental ERA5 tables dir.')
    add('--gridded-era5-uri', default=None, help='Gridded ERA5 Zarr URI/path.')
    add('--gcs-gdb-uri', default=None, help='Optional GCS URI for HydroATLAS.')
    add('--gcs-era5-climate-uri', default=None, help='Optional GCS ERA5 URI.')
    add('--no-download', action='store_true', help='Stream from GCS in memory.')
    add('--samples', type=positive_int, default=None, help='Subsample size.')
    add(
        '--regions',
        '--datasets',
        nargs='+',
        default=None,
        dest='regions',
        help='Filter by dataset/region names.',
    )
    add('--size-tiers', nargs='+', default=None, help='Filter size tiers.')
    add('--workers', type=positive_int, default=8, help='Workers (default: 8).')
    return parser


def main(args: Sequence[str] | None = None) -> int:
    """Run the ``benchmarks.static_extractor`` CLI."""
    configure_worker_env()
    parser = _build_parser()
    parsed = parser.parse_args(args)

    if not (parsed.gdb_path or (parsed.no_download and parsed.gcs_gdb_uri)):
        parser.error(
            'Either --gdb-path or --gcs-gdb-uri is required with --no-download.'
            if parsed.no_download
            else '--gdb-path is required unless --no-download and '
            '--gcs-gdb-uri are set.'
        )
    has_hybas = bool(
        parsed.era5_cache_dir
        or (parsed.no_download and parsed.gcs_era5_climate_uri)
    )
    if parsed.era5_source == 'hybas' and not has_hybas:
        parser.error(
            'Either --era5-cache-dir or --gcs-era5-climate-uri is required '
            "for --era5-source='hybas' with --no-download."
            if parsed.no_download
            else "--era5-cache-dir is required for --era5-source='hybas'."
        )
    if parsed.era5_source == 'gridded' and not parsed.gridded_era5_uri:
        parser.error(
            "--gridded-era5-uri is required for --era5-source='gridded'."
        )

    run_benchmark(
        dataset_path=parsed.dataset,
        gdb_path=parsed.gdb_path,
        era5_source=parsed.era5_source,
        output_dir=parsed.output_dir,
        era5_cache_dir=parsed.era5_cache_dir,
        gridded_era5_uri=parsed.gridded_era5_uri,
        gcs_gdb_uri=parsed.gcs_gdb_uri,
        gcs_era5_climate_uri=parsed.gcs_era5_climate_uri,
        no_download=parsed.no_download,
        samples=parsed.samples,
        regions=parsed.regions,
        size_tiers=parsed.size_tiers,
        workers=parsed.workers,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
