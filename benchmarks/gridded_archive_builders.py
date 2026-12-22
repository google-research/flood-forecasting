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

"""Benchmark harness for OpenHydroNet MultiMet gridded archive builders.

Rebuilds a date window from upstream NOAA PSL (``CPC``) or NASA GES DISC /
local granules (``IMERG``) into a Zarr store, compares against a reference
gridded archive store, and writes ``summary_metrics.csv``,
``daily_metrics.csv``, and ``benchmark_report.md`` to ``--output-dir``.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from benchmarks._common import (
    MaskErrorSpec,
    compute_mask_and_error_stats,
    normalize_time_index,
    normalize_utc_date,
    positive_int,
    render_markdown_table,
    resolve_benchmark_dataset_path,
    storage_locations_overlap,
    wrap_longitudes_to_180,
)
from openhydronet.multimet.gridded_archive_builders.build_cpc_archive import (
    CPC_VARIABLE,
    NOAA_PSL_URL_TEMPLATE,
    build_cpc_archive,
)
from openhydronet.multimet.gridded_archive_builders.build_imerg_archive import (
    DEFAULT_GESDISC_URL,
    IMERG_DAILY_SHORT_NAME,
    IMERG_VARIABLE,
    build_imerg_archive,
)
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    open_gridded_archive,
)
from openhydronet.multimet.utils.gcs import configure_gcp_project, is_gcs_path
from openhydronet.multimet.utils.http import (
    EarthdataSession,
    query_cmr_granules,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import xarray as xr

logger = logging.getLogger(__name__)

SUPPORTED_ARCHIVE_PRODUCTS: tuple[str, ...] = ('CPC', 'IMERG')
PRODUCT_VARIABLES: dict[str, tuple[str, ...]] = {
    'CPC': (CPC_VARIABLE,),
    'IMERG': (IMERG_VARIABLE,),
}

_HTTP_OK_MIN, _HTTP_OK_MAX = 200, 300
_MIN_CORR_CELLS = 2
_STD_RTOL, _TINY_SCALE = 1e-12, 1e-30
_ABS_ERR_TOL, _COORD_ATOL, _PCT_SCALE = 1e-5, 1e-4, 100.0
_PERCENTILE_QS = (50.0, 75.0, 90.0, 95.0, 99.0)
_PCT_KEYS = (
    'p50_abs_err',
    'p75_abs_err',
    'p90_abs_err',
    'p95_abs_err',
    'p99_abs_err',
)
_MAX_EXACT_PERCENTILE_CELLS = 20_000_000
_RESERVOIR_SIZE = 2_000_000

_GRID_ERROR_SPEC = MaskErrorSpec(
    lhs_name='rebuilt',
    rhs_name='ref',
    p50_key='p50_abs_err',
    tolerances=(('frac_within_1e_5', _ABS_ERR_TOL), ('frac_exact_match', 0.0)),
    include_moments=True,
    min_corr_pts=_MIN_CORR_CELLS,
)
_ERR_COLS: tuple[tuple[str, str], ...] = (
    ('mae', 'MAE'), ('rmse', 'RMSE'), ('bias', 'Bias'),
    ('p50_abs_err', 'P50 Abs Err'), ('p75_abs_err', 'P75 Abs Err'),
    ('p90_abs_err', 'P90 Abs Err'), ('p95_abs_err', 'P95 Abs Err'),
    ('p99_abs_err', 'P99 Abs Err'), ('max_abs_err', 'Max Abs Err'),
)  # fmt: skip


def _validate_product_and_dates(
    product: str, start_date: str, end_date: str
) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    prod_key = product.strip().upper()
    if prod_key not in SUPPORTED_ARCHIVE_PRODUCTS:
        raise ValueError(
            f'Unsupported product {product!r}; expected '
            f'{SUPPORTED_ARCHIVE_PRODUCTS}.'
        )
    if not str(start_date or '').strip() or not str(end_date or '').strip():
        raise ValueError('Both --start-date and --end-date are required.')
    start_ts = normalize_utc_date(start_date)
    end_ts = normalize_utc_date(end_date)
    if pd.isna(start_ts) or pd.isna(end_ts):
        raise ValueError(
            f'Invalid date range: start_date={start_date!r}, '
            f'end_date={end_date!r}.'
        )
    if end_ts < start_ts:
        raise ValueError(
            f'end_date ({end_date}) must be >= start_date ({start_date}).'
        )
    return prod_key, start_ts, end_ts


def _resolve_target_rebuilt_zarr(
    prod_key: str,
    *,
    output_dir: str,
    rebuilt_zarr: str | None,
    reference_zarr: str,
    project: str | None = None,
) -> tuple[Path, str, str]:
    if not str(reference_zarr or '').strip():
        raise ValueError('--reference-zarr must be explicitly provided.')
    if not str(output_dir or '').strip():
        raise ValueError('--output-dir must be explicitly provided.')
    if rebuilt_zarr is not None and not str(rebuilt_zarr).strip():
        raise ValueError('--rebuilt-zarr must be non-empty when provided.')
    out_dir = Path(output_dir).expanduser()
    raw_target = (
        str(rebuilt_zarr).strip()
        if rebuilt_zarr is not None
        else str(out_dir / f'rebuilt_{prod_key.lower()}.zarr')
    )
    resolved_ref, _, _ = resolve_benchmark_dataset_path(
        reference_zarr, check_exists=False, project=project
    )
    resolved_target, _, _ = resolve_benchmark_dataset_path(
        raw_target, check_exists=False, project=project
    )
    if storage_locations_overlap(resolved_target, resolved_ref):
        raise ValueError(
            f'Refusing to overwrite --reference-zarr: {resolved_target!r} '
            f'overlaps {resolved_ref!r}.'
        )
    return out_dir, resolved_target, resolved_ref


def _inspect_gesdisc_response(
    resp: object, probe_url: str
) -> tuple[bool, int, str]:
    status = int(getattr(resp, 'status_code', 0))
    hops = (*(getattr(resp, 'history', ()) or ()), resp)
    bad = [
        str(u)
        for h in hops
        if (u := getattr(h, 'url', None))
        and urllib.parse.urlparse(str(u)).scheme.lower() != 'https'
    ]
    if bad:
        return False, status, f'Insecure non-HTTPS redirect: {bad[0]}'

    headers = getattr(resp, 'headers', None) or {}
    ctype = next(
        (
            str(v).lower()
            for k, v in headers.items()
            if str(k).lower() == 'content-type'
        ),
        '',
    )
    final_url = str(getattr(resp, 'url', '') or '')
    final_host = (
        (urllib.parse.urlparse(final_url).hostname or '').lower().rstrip('.')
    )
    if (
        'text/html' in ctype
        or final_host == 'urs.earthdata.nasa.gov'
        or 'oauth' in final_url.lower()
    ):
        msg = (
            'Earthdata Login HTML redirect (authentication failed or '
            f'EULA not accepted) for {probe_url}'
        )
        return False, status, msg
    if _HTTP_OK_MIN <= status < _HTTP_OK_MAX:
        return True, status, f'Authenticated HTTP {status} OK for {probe_url}'
    return (
        False,
        status,
        f'NASA GES DISC returned HTTP {status} for {probe_url}',
    )


def verify_gesdisc_access(  # noqa: PLR0913
    sample_date: pd.Timestamp,
    *,
    gesdisc_url: str | None = None,
    username: str | None = None,
    password: str | None = None,
    token: str | None = None,
    netrc_path: str | None = None,
    timeout: int = 30,
) -> tuple[bool, int, str]:
    """Check whether NASA GES DISC is accessible for ``sample_date``."""
    short_name, version = IMERG_DAILY_SHORT_NAME, None
    if gesdisc_url:
        short_part, _, ver_part = (
            gesdisc_url.rstrip('/').rsplit('/', 1)[-1].partition('.')
        )
        short_name, version = (
            short_part or IMERG_DAILY_SHORT_NAME,
            ver_part or None,
        )
    sample_ts = normalize_utc_date(sample_date)
    if pd.isna(sample_ts):
        raise ValueError(f'Invalid sample_date value: {sample_date!r}.')

    with EarthdataSession(
        username=username, password=password, token=token, netrc_path=netrc_path
    ) as session:
        if not session.token and not (session.username and session.password):
            return False, 0, 'No NASA Earthdata credentials in env or ~/.netrc.'
        cmr_kw: dict[str, Any] = {'timeout': timeout, 'session': session}
        if version is not None:
            cmr_kw['version'] = version
        urls = [
            u
            for u in query_cmr_granules(short_name, sample_ts, **cmr_kw)
            if u.endswith(('.nc4', '.nc'))
        ]
        if not urls:
            msg = (
                f'No CMR NetCDF granules for {short_name} on '
                f'{sample_ts:%Y-%m-%d}.'
            )
            return False, 404, msg
        if urllib.parse.urlparse(urls[0]).scheme.lower() != 'https':
            return False, 0, f'Refusing non-HTTPS GES DISC URL: {urls[0]}'
        with session.get(urls[0], stream=True, timeout=timeout) as resp:
            return _inspect_gesdisc_response(resp, urls[0])


def _remap_grid_stats(stats: dict[str, Any]) -> dict[str, Any]:
    stats['total_grid_cells'] = stats.pop('total_points')
    stats.pop('has_nan_discrepancy')
    stats['has_rebuilt_only_nan_discrepancy'] = bool(
        stats['rebuilt_only_nan_count'] > 0
    )
    return stats


def _empty_grid_stats() -> dict[str, Any]:
    return _remap_grid_stats(
        compute_mask_and_error_stats(np.empty(0), np.empty(0), _GRID_ERROR_SPEC)
    )


def _pearson_from_moments(  # noqa: PLR0913
    n_valid: int,
    sx: float,
    sy: float,
    cov_mean: float,
    *,
    max_abs_err: float,
    max_abs_val: float,
) -> float:
    std_tol = max(_TINY_SCALE, _STD_RTOL * max(max_abs_val, _TINY_SCALE))
    if n_valid < _MIN_CORR_CELLS:
        return float('nan')
    if sx > std_tol and sy > std_tol:
        return float(np.clip(cov_mean / (sx * sy), -1.0, 1.0))
    if sx <= std_tol and sy <= std_tol and max_abs_err <= std_tol:
        return 1.0
    return float('nan')


def _compute_valid_stats(
    lv: np.ndarray, rv: np.ndarray
) -> tuple[dict[str, float], np.ndarray, float, float]:
    diff = lv - rv
    abs_err = np.abs(diff)
    max_abs_err = float(np.max(abs_err))
    mx, my = float(np.mean(lv)), float(np.mean(rv))
    lc, rc = lv - mx, rv - my
    sx = math.sqrt(float(np.mean(lc * lc)))
    sy = math.sqrt(float(np.mean(rc * rc)))
    cov_sum = float(np.dot(lc, rc))
    max_val = max(float(np.max(np.abs(lv))), float(np.max(np.abs(rv))))
    stats: dict[str, float] = {
        'bias': float(np.mean(diff)),
        'mae': float(np.mean(abs_err)),
        'rmse': math.sqrt(float(np.mean(diff * diff))),
        **dict(
            zip(
                _PCT_KEYS,
                (float(v) for v in np.percentile(abs_err, _PERCENTILE_QS)),
                strict=True,
            )
        ),
        'max_abs_err': max_abs_err,
        'frac_within_1e_5': float(np.mean(abs_err <= _ABS_ERR_TOL)),
        'frac_exact_match': float(np.mean(abs_err <= 0.0)),
        'rebuilt_mean': mx,
        'rebuilt_std': sx,
        'ref_mean': my,
        'ref_std': sy,
        'pearson_r': _pearson_from_moments(
            lv.size,
            sx,
            sy,
            cov_sum / lv.size,
            max_abs_err=max_abs_err,
            max_abs_val=max_val,
        ),
    }
    return stats, abs_err, cov_sum, max_val


def _compute_day_comparison(
    rebuilt_arr: np.ndarray, ref_arr: np.ndarray
) -> tuple[dict[str, Any], np.ndarray, float, float]:
    """Compute mask & error stats, abs_err, cov_sum, and scale in one pass."""
    lhs_nd = np.asarray(rebuilt_arr, dtype=np.float64)
    rhs_nd = np.asarray(ref_arr, dtype=np.float64)
    if lhs_nd.shape != rhs_nd.shape:
        raise ValueError(
            f'Grid shape mismatch: {lhs_nd.shape} vs {rhs_nd.shape}.'
        )
    if lhs_nd.size == 0:
        raise ValueError('Cannot compare empty arrays.')
    lhs_arr, rhs_arr = lhs_nd.ravel(), rhs_nd.ravel()
    lhs_fin, rhs_fin = np.isfinite(lhs_arr), np.isfinite(rhs_arr)
    both_valid = lhs_fin & rhs_fin
    n_valid = int(np.sum(both_valid))
    n_lhs_fin, n_rhs_fin = int(np.sum(lhs_fin)), int(np.sum(rhs_fin))
    n_lhs_only = n_rhs_fin - n_valid
    total = int(lhs_arr.size)
    inv = _PCT_SCALE / float(total)
    out = _empty_grid_stats()
    out.update(
        total_grid_cells=total,
        both_valid_count=n_valid,
        both_valid_pct=n_valid * inv,
        both_nan_count=total - n_lhs_fin - n_rhs_fin + n_valid,
        both_nan_pct=(total - n_lhs_fin - n_rhs_fin + n_valid) * inv,
        rebuilt_only_nan_count=n_lhs_only,
        rebuilt_only_nan_pct=n_lhs_only * inv,
        ref_only_nan_count=n_lhs_fin - n_valid,
        ref_only_nan_pct=(n_lhs_fin - n_valid) * inv,
        has_rebuilt_only_nan_discrepancy=n_lhs_only > 0,
    )
    if n_valid == 0:
        return out, np.empty(0, dtype=np.float64), 0.0, 0.0
    val_stats, abs_err, cov_sum, max_val = _compute_valid_stats(
        lhs_arr[both_valid], rhs_arr[both_valid]
    )
    out.update(val_stats)
    return out, abs_err, cov_sum, max_val


def _compute_grid_comparison_metrics(
    rebuilt_arr: np.ndarray, ref_arr: np.ndarray
) -> dict[str, Any]:
    """Compute mask confusion matrix and numerical accuracy on 2D/3D grids."""
    return _compute_day_comparison(rebuilt_arr, ref_arr)[0]


class _BoundedErrorSampler:
    """Exact abs-error buffer up to 20M cells, then Algorithm-R reservoir."""

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] | None = []
        self._res: np.ndarray | None = None
        self._seen = 0
        self._rng = np.random.default_rng(0)

    def _push(self, arr: np.ndarray) -> None:
        if arr.size == 0:
            return
        if self._res is None:
            self._res = np.empty(_RESERVOIR_SIZE, dtype=np.float64)
        take = max(0, min(_RESERVOIR_SIZE - self._seen, arr.size))
        if take:
            self._res[self._seen : self._seen + take] = arr[:take]
            self._seen += take
        rem = arr[take:]
        if rem.size:
            pos = np.arange(self._seen, self._seen + rem.size, dtype=np.int64)
            slots = self._rng.integers(0, pos + 1)
            keep = slots < _RESERVOIR_SIZE
            if np.any(keep):
                rev_s = slots[keep][::-1]
                _, first = np.unique(rev_s, return_index=True)
                self._res[rev_s[first]] = rem[keep][::-1][first]
            self._seen += rem.size

    def add(self, abs_err: np.ndarray) -> None:
        if abs_err.size == 0:
            return
        if (
            self._chunks is not None
            and self._seen + abs_err.size <= _MAX_EXACT_PERCENTILE_CELLS
        ):
            self._chunks.append(abs_err)
            self._seen += abs_err.size
            return
        if self._chunks is not None:
            chunks, self._chunks, self._seen = self._chunks, None, 0
            for c in chunks:
                self._push(c)
        self._push(abs_err)

    def percentiles(self) -> dict[str, float]:
        if self._chunks is not None:
            if not self._chunks:
                return dict.fromkeys(_PCT_KEYS, float('nan'))
            sample = np.concatenate(self._chunks)
        else:
            if self._res is None or self._seen == 0:
                return dict.fromkeys(_PCT_KEYS, float('nan'))
            sample = self._res[: min(self._seen, _RESERVOIR_SIZE)]
        return dict(
            zip(
                _PCT_KEYS,
                (float(v) for v in np.percentile(sample, _PERCENTILE_QS)),
                strict=True,
            )
        )


def _aggregate_daily_metrics(
    daily_metrics: Sequence[dict[str, Any]],
    sampler: _BoundedErrorSampler,
    *,
    daily_cov_sums: Sequence[float] | None = None,
    max_abs_val: float | None = None,
) -> dict[str, Any]:
    """Combine exact daily statistics via law of total variance/covariance."""
    tot = sum(int(d['total_grid_cells']) for d in daily_metrics)
    if tot == 0:
        raise ValueError('Cannot compare empty arrays.')
    cnts = {
        k: sum(int(d[f'{k}_count']) for d in daily_metrics)
        for k in ('both_valid', 'both_nan', 'rebuilt_only_nan', 'ref_only_nan')
    }
    inv = _PCT_SCALE / float(tot)
    out = _empty_grid_stats()
    out['total_grid_cells'] = tot
    for k, c in cnts.items():
        out[f'{k}_count'], out[f'{k}_pct'] = c, c * inv
    out['has_rebuilt_only_nan_discrepancy'] = cnts['rebuilt_only_nan'] > 0
    n_bv = cnts['both_valid']
    if n_bv == 0:
        return out

    vd = [d for d in daily_metrics if int(d['both_valid_count']) > 0]

    def _col(k: str) -> np.ndarray:
        return np.array([d[k] for d in vd], dtype=np.float64)

    w, n = _col('both_valid_count'), float(n_bv)
    mx_d, my_d, sx_d, sy_d, r_d = (
        _col('rebuilt_mean'), _col('ref_mean'),
        _col('rebuilt_std'), _col('ref_std'), _col('pearson_r'),
    )  # fmt: skip
    mx, my = float(np.sum(w * mx_d) / n), float(np.sum(w * my_d) / n)
    sx = math.sqrt(
        max(0.0, float(np.sum(w * (sx_d * sx_d + (mx_d - mx) ** 2))) / n)
    )
    sy = math.sqrt(
        max(0.0, float(np.sum(w * (sy_d * sy_d + (my_d - my) ** 2))) / n)
    )
    cov_sums = (
        np.array(
            [
                c
                for d, c in zip(daily_metrics, daily_cov_sums, strict=True)
                if int(d['both_valid_count']) > 0
            ],
            dtype=np.float64,
        )
        if daily_cov_sums is not None
        else w * np.where(np.isfinite(r_d), r_d * sx_d * sy_d, 0.0)
    )
    cxy = float(np.sum(cov_sums + w * (mx_d - mx) * (my_d - my)))
    max_err = float(np.max(_col('max_abs_err')))
    scale_val = (
        float(max_abs_val)
        if max_abs_val is not None
        else float(np.max(np.maximum(np.abs(mx_d) + sx_d, np.abs(my_d) + sy_d)))
    )

    out.update(
        bias=float(np.sum(w * _col('bias')) / n),
        mae=float(np.sum(w * _col('mae')) / n),
        rmse=math.sqrt(float(np.sum(w * (_col('rmse') ** 2)) / n)),
        **sampler.percentiles(),
        max_abs_err=max_err,
        frac_within_1e_5=float(
            np.sum(np.rint(w * _col('frac_within_1e_5'))) / n
        ),
        frac_exact_match=float(
            np.sum(np.rint(w * _col('frac_exact_match'))) / n
        ),
        rebuilt_mean=mx,
        rebuilt_std=sx,
        ref_mean=my,
        ref_std=sy,
        pearson_r=_pearson_from_moments(
            n_bv,
            sx,
            sy,
            cxy / n,
            max_abs_err=max_err,
            max_abs_val=scale_val,
        ),
    )
    return out


def _canonicalize_spatial_coords(ds: xr.Dataset) -> xr.Dataset:
    raw_lons = ds['longitude'].to_numpy()
    wrapped = wrap_longitudes_to_180(raw_lons)
    if not np.array_equal(wrapped, np.asarray(raw_lons, dtype=np.float64)):
        ds = ds.assign_coords(longitude=wrapped.astype(ds['longitude'].dtype))
    return ds.sortby(['latitude', 'longitude'])


def _check_and_align_spatial_coords(
    ds_reb_win: xr.Dataset, ds_ref_win: xr.Dataset
) -> tuple[xr.Dataset, xr.Dataset, dict[str, Any]]:
    meta: dict[str, Any] = {}
    for axis, short in (('latitude', 'lat'), ('longitude', 'lon')):
        reb_c = np.asarray(ds_reb_win[axis].to_numpy(), dtype=np.float64)
        ref_c = np.asarray(ds_ref_win[axis].to_numpy(), dtype=np.float64)
        if reb_c.size == 0 or ref_c.size == 0:
            raise ValueError(f'{axis.capitalize()} coordinate cannot be empty.')
        if reb_c.shape != ref_c.shape:
            raise ValueError(
                f'{axis.capitalize()} shape mismatch: {reb_c.shape} vs '
                f'{ref_c.shape}.'
            )
        meta[f'n_{short}'] = len(reb_c)
        meta[f'{short}_exact_match'] = bool(
            np.allclose(reb_c, ref_c, rtol=0.0, atol=_COORD_ATOL)
        )
        meta[f'max_{short}_abs_diff'] = float(np.max(np.abs(reb_c - ref_c)))

    if not (meta['lat_exact_match'] and meta['lon_exact_match']):
        ds_reb_win = _canonicalize_spatial_coords(ds_reb_win)
        ds_ref_win = _canonicalize_spatial_coords(ds_ref_win)
        for axis in ('latitude', 'longitude'):
            reb_c = np.asarray(ds_reb_win[axis].to_numpy(), dtype=np.float64)
            ref_c = np.asarray(ds_ref_win[axis].to_numpy(), dtype=np.float64)
            if not np.allclose(reb_c, ref_c, rtol=0.0, atol=_COORD_ATOL):
                diff = float(np.max(np.abs(reb_c - ref_c)))
                raise ValueError(
                    f'{axis.capitalize()} mismatch persists after '
                    f'canonicalization (max diff={diff:.6g}).'
                )
    return ds_reb_win, ds_ref_win, meta


def _validate_archive_coordinates(
    ds_reb: xr.Dataset,
    ds_ref: xr.Dataset,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> tuple[xr.Dataset, xr.Dataset, pd.DatetimeIndex, dict[str, Any]]:
    for label, ds in (('rebuilt', ds_reb), ('reference', ds_ref)):
        for req in ('time', 'latitude', 'longitude'):
            if req not in ds.coords and req not in ds.dims:
                raise KeyError(
                    f'Missing {req!r} coordinate in {label} archive.'
                )

    expected_dates = pd.date_range(start_ts, end_ts, freq='1D')
    t_slice = slice(f'{start_ts:%Y-%m-%d}', f'{end_ts:%Y-%m-%d}')
    ds_reb_win, ds_ref_win = ds_reb.sel(time=t_slice), ds_ref.sel(time=t_slice)
    reb_times = normalize_time_index(ds_reb_win['time'].to_numpy())
    ref_times = normalize_time_index(ds_ref_win['time'].to_numpy())
    for label, times in (('Reference', ref_times), ('Rebuilt', reb_times)):
        if times.has_duplicates:
            raise ValueError(f'{label} archive has duplicate floored dates.')
    if (
        len(ref_times) != len(expected_dates)
        or not (ref_times == expected_dates).all()
    ):
        raise ValueError(
            f'Reference dates ({len(ref_times)}) != expected '
            f'({len(expected_dates)}).'
        )

    time_ok = bool(
        len(reb_times) == len(expected_dates)
        and (reb_times == expected_dates).all()
    )
    ds_ref_win = ds_ref_win.assign_coords(time=ref_times)
    ds_reb_win = ds_reb_win.assign_coords(time=reb_times).reindex(
        time=ref_times, fill_value=np.nan
    )
    ds_reb_win, ds_ref_win, spatial_meta = _check_and_align_spatial_coords(
        ds_reb_win, ds_ref_win
    )
    return (
        ds_reb_win,
        ds_ref_win,
        expected_dates,
        {'time_exact_match': time_ok, **spatial_meta},
    )


def compare_gridded_archives(  # noqa: PLR0913
    *,
    product: str,
    rebuilt_zarr: str,
    reference_zarr: str,
    start_date: str,
    end_date: str,
    project: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare rebuilt vs. reference gridded Zarr stores in float64."""
    prod_key, start_ts, end_ts = _validate_product_and_dates(
        product, start_date, end_date
    )
    resolved_rebuilt, _, _ = resolve_benchmark_dataset_path(
        rebuilt_zarr, check_exists=False, project=project
    )
    resolved_reference, _, _ = resolve_benchmark_dataset_path(
        reference_zarr, check_exists=False, project=project
    )
    if is_gcs_path(resolved_rebuilt) or is_gcs_path(resolved_reference):
        configure_gcp_project(project)

    summary_rows: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []
    with (
        open_gridded_archive(resolved_rebuilt) as ds_reb,
        open_gridded_archive(resolved_reference) as ds_ref,
    ):
        ds_reb_win, ds_ref_win, expected_dates, coord_meta = (
            _validate_archive_coordinates(ds_reb, ds_ref, start_ts, end_ts)
        )
        for var_name in PRODUCT_VARIABLES[prod_key]:
            for label, ds, uri in (
                ('rebuilt', ds_reb_win, resolved_rebuilt),
                ('reference', ds_ref_win, resolved_reference),
            ):
                if var_name not in ds.data_vars:
                    raise KeyError(f'{var_name!r} missing in {label} ({uri}).')
            reb_da = ds_reb_win[var_name].transpose(
                'time', 'latitude', 'longitude'
            )
            ref_da = ds_ref_win[var_name].transpose(
                'time', 'latitude', 'longitude'
            )
            var_daily: list[dict[str, Any]] = []
            var_cov_sums: list[float] = []
            max_abs_val = 0.0
            sampler = _BoundedErrorSampler()
            for day_idx, dt in enumerate(expected_dates):
                reb_day = np.asarray(
                    reb_da.isel(time=day_idx).to_numpy(), dtype=np.float64
                )
                ref_day = np.asarray(
                    ref_da.isel(time=day_idx).to_numpy(), dtype=np.float64
                )
                day_m, abs_err, cov_sum, day_max_val = _compute_day_comparison(
                    reb_day, ref_day
                )
                sampler.add(abs_err)
                var_daily.append(day_m)
                var_cov_sums.append(cov_sum)
                max_abs_val = max(max_abs_val, day_max_val)
                daily_rows.append(
                    {
                        'product': prod_key,
                        'variable': var_name,
                        'date': f'{dt:%Y-%m-%d}',
                        **day_m,
                    }
                )
            summary_rows.append(
                {
                    'product': prod_key,
                    'variable': var_name,
                    'start_date': f'{start_ts:%Y-%m-%d}',
                    'end_date': f'{end_ts:%Y-%m-%d}',
                    'n_days': len(expected_dates),
                    **coord_meta,
                    **_aggregate_daily_metrics(
                        var_daily,
                        sampler,
                        daily_cov_sums=var_cov_sums,
                        max_abs_val=max_abs_val,
                    ),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(daily_rows)


def _mask_cells(
    row: pd.Series, *, include_both_nan: bool = True, include_flag: bool = False
) -> list[str]:
    reb_nan, ref_nan = (
        int(row['rebuilt_only_nan_count']),
        int(row['ref_only_nan_count']),
    )
    cells = [
        f'{int(row["total_grid_cells"]):,}',
        f'{int(row["both_valid_count"]):,} ({row["both_valid_pct"]:.4f}%)',
    ]
    if include_both_nan:
        cells.append(
            f'{int(row["both_nan_count"]):,} ({row["both_nan_pct"]:.4f}%)'
        )
    cells.extend(
        [
            f'{reb_nan:,} ({row["rebuilt_only_nan_pct"]:.6f}%)',
            f'{ref_nan:,} ({row["ref_only_nan_pct"]:.6f}%)',
        ]
    )
    if include_flag:
        cells.append(
            f'`DISCREPANCY ({reb_nan:,})`' if reb_nan > 0 else '`OK (0)`'
        )
    return cells


def _mask_headers(
    *, total_label: str = 'Total Cells', include_both_nan: bool = True
) -> list[str]:
    hdrs = [total_label, 'Both Valid (Count / %)']
    if include_both_nan:
        hdrs.append('Both NaN (Count / %)')
    return [*hdrs, 'Rebuilt-Only NaN (Count / %)', 'Ref-Only NaN (Count / %)']


def _fmt_parity(row: pd.Series, short: str) -> str:
    ok = bool(row[f'{short}_exact_match'])
    diff = row[f'max_{short}_abs_diff']
    return f'`{ok}` (`{diff:.2e}`)'


def _write_markdown_report(  # noqa: PLR0913
    output_dir: str | Path,
    summary_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    *,
    rebuilt_zarr: str,
    reference_zarr: str,
    build_elapsed_sec: float,
    compare_elapsed_sec: float,
) -> str:
    report_path = Path(output_dir) / 'benchmark_report.md'
    tot_reb_nan = int(summary_df['rebuilt_only_nan_count'].sum())
    banner = (
        f'DISCREPANCY DETECTED ({tot_reb_nan:,} rebuilt-only NaN cells)'
        if tot_reb_nan > 0
        else 'PASS (0 rebuilt-only NaN cells; zero silent NaN masking)'
    )
    coord_hdrs = [
        'Product', 'Variable', 'Date Window', 'Days',
        'Grid Shape (`lat x lon`)', 'Time Parity',
        'Lat Parity (`max diff`)', 'Lon Parity (`max diff`)',
    ]  # fmt: skip
    lines: list[str] = [
        '# Gridded Archive Builder Benchmark Report',
        '',
        f'- **Rebuilt Zarr Store**: `{rebuilt_zarr}`',
        f'- **Reference Zarr Store**: `{reference_zarr}`',
        f'- **Archive Build Wall Time**: `{build_elapsed_sec:.2f} s`',
        f'- **Grid Comparison Wall Time**: `{compare_elapsed_sec:.2f} s`',
        '',
        '## 1. Coordinate & Dimension Parity',
        '',
        *render_markdown_table(
            coord_hdrs,
            [
                [
                    f'`{r["product"]}`',
                    f'`{r["variable"]}`',
                    f'`{r["start_date"]} .. {r["end_date"]}`',
                    str(int(r['n_days'])),
                    f'`{int(r["n_lat"])} x {int(r["n_lon"])}`',
                    f'`{bool(r["time_exact_match"])}`',
                    _fmt_parity(r, 'lat'),
                    _fmt_parity(r, 'lon'),
                ]
                for _, r in summary_df.iterrows()
            ],
            [':---', ':---', ':---', '---:', ':---', ':---', ':---', ':---'],
        ),
        '',
        '## 2. Valid / NaN Cell Mask Confusion Matrix (Unmasked Full Grid)',
        '',
        f'- **Missing-Data Audit Status**: **{banner}**',
        '- **Protocol**: Zero fallback, zero imputation, full grid evaluated.',
        '',
        *render_markdown_table(
            [
                'Product',
                'Variable',
                *_mask_headers(total_label='Total Grid Cells'),
                'Discrepancy Flag',
            ],
            [
                [
                    f'`{r["product"]}`',
                    f'`{r["variable"]}`',
                    *_mask_cells(r, include_flag=True),
                ]
                for _, r in summary_df.iterrows()
            ],
            [':---', ':---', '---:', '---:', '---:', '---:', '---:', ':---'],
        ),
        '',
        '## 3. Numerical Accuracy & Companion Mask Breakdown',
        '',
        *render_markdown_table(
            [
                'Product',
                'Variable',
                *_mask_headers(include_both_nan=False),
                'Pearson $r$',
                *(hdr for _, hdr in _ERR_COLS),
                'Within `1e-5` (%)',
                'Exact Match (%)',
            ],
            [
                [
                    f'`{r["product"]}`',
                    f'`{r["variable"]}`',
                    *_mask_cells(r, include_both_nan=False),
                    f'{r["pearson_r"]:.8f}',
                    *(f'{r[k]:.6e}' for k, _ in _ERR_COLS),
                    f'{r["frac_within_1e_5"] * _PCT_SCALE:.4f}%',
                    f'{r["frac_exact_match"] * _PCT_SCALE:.4f}%',
                ]
                for _, r in summary_df.iterrows()
            ],
            [':---', ':---'] + ['---:'] * 16,
        ),
        '',
        '## 4. Daily Breakdown (with 4-Way Mask Counts)',
        '',
        *render_markdown_table(
            [
                'Date',
                'Variable',
                *_mask_headers(),
                'MAE',
                'RMSE',
                'Max Abs Err',
                'Within `1e-5` (%)',
            ],
            [
                [
                    f'`{r["date"]}`',
                    f'`{r["variable"]}`',
                    *_mask_cells(r),
                    *(f'{r[k]:.6e}' for k in ('mae', 'rmse', 'max_abs_err')),
                    f'{r["frac_within_1e_5"] * _PCT_SCALE:.4f}%',
                ]
                for _, r in daily_df.iterrows()
            ],
            [':---', ':---'] + ['---:'] * 9,
        ),
    ]
    report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(report_path)


def run_gridded_archive_benchmark(  # noqa: PLR0913
    *,
    product: str,
    start_date: str,
    end_date: str,
    reference_zarr: str,
    output_dir: str,
    rebuilt_zarr: str | None = None,
    cache_dir: str | None = None,
    cleanup_cache: bool = False,
    source_url_template: str = NOAA_PSL_URL_TEMPLATE,
    imerg_source: str = 'gesdisc',
    imerg_local_dir: str | None = None,
    imerg_local_format: str = 'nc4',
    gesdisc_url: str = DEFAULT_GESDISC_URL,
    earthdata_username: str | None = None,
    earthdata_password: str | None = None,
    earthdata_token: str | None = None,
    netrc_path: str | None = None,
    num_workers: int = 4,
    project: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a gridded archive over ``[start_date, end_date]`` and score it."""
    prod_key, start_ts, end_ts = _validate_product_and_dates(
        product, start_date, end_date
    )
    out_dir_path, target_rebuilt, resolved_ref = _resolve_target_rebuilt_zarr(
        prod_key,
        output_dir=output_dir,
        rebuilt_zarr=rebuilt_zarr,
        reference_zarr=reference_zarr,
        project=project,
    )
    out_dir_path.mkdir(parents=True, exist_ok=True)
    start_iso, end_iso = f'{start_ts:%Y-%m-%d}', f'{end_ts:%Y-%m-%d}'
    shared_kw: dict[str, Any] = {
        'target_zarr': target_rebuilt,
        'start_date': start_iso,
        'end_date': end_iso,
        'project': project,
        'cache_dir': cache_dir,
        'cleanup_cache': cleanup_cache,
        'overwrite': True,
        'extend_archive': False,
        'num_workers': num_workers,
    }

    t0_build = time.perf_counter()
    if prod_key == 'CPC':
        build_cpc_archive(
            start_year=int(start_ts.year),
            end_year=int(end_ts.year),
            source_url_template=source_url_template,
            **shared_kw,
        )
    else:
        auth_kw = {
            'username': earthdata_username,
            'password': earthdata_password,
            'token': earthdata_token,
            'netrc_path': netrc_path,
        }
        if imerg_source == 'gesdisc' and imerg_local_dir is None:
            ok, status, msg = verify_gesdisc_access(
                start_ts, gesdisc_url=gesdisc_url, **auth_kw
            )
            logger.info('NASA GES DISC preflight: %s (status=%d)', msg, status)
            if not ok:
                raise PermissionError(
                    f'NASA GES DISC access check failed: {msg}'
                )
        build_imerg_archive(
            source_type=imerg_source,
            local_format=imerg_local_format,
            gesdisc_url=gesdisc_url,
            batch_size=30,
            in_place=False,
            local_dir=imerg_local_dir,
            earthdata_username=earthdata_username,
            earthdata_password=earthdata_password,
            earthdata_token=earthdata_token,
            netrc_path=netrc_path,
            **shared_kw,
        )
    build_elapsed = time.perf_counter() - t0_build

    t0_cmp = time.perf_counter()
    summary_df, daily_df = compare_gridded_archives(
        product=prod_key,
        rebuilt_zarr=target_rebuilt,
        reference_zarr=resolved_ref,
        start_date=start_iso,
        end_date=end_iso,
        project=project,
    )
    compare_elapsed = time.perf_counter() - t0_cmp

    summary_df['build_wall_sec'] = build_elapsed
    summary_df['compare_wall_sec'] = compare_elapsed
    summary_df.to_csv(out_dir_path / 'summary_metrics.csv', index=False)
    daily_df.to_csv(out_dir_path / 'daily_metrics.csv', index=False)
    report_path = _write_markdown_report(
        out_dir_path,
        summary_df,
        daily_df,
        rebuilt_zarr=target_rebuilt,
        reference_zarr=resolved_ref,
        build_elapsed_sec=build_elapsed,
        compare_elapsed_sec=compare_elapsed,
    )
    logger.info('Saved benchmark outputs to %s (%s)', out_dir_path, report_path)
    return summary_df, daily_df


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for gridded archive benchmarking."""
    p = argparse.ArgumentParser(
        prog='python -m benchmarks.gridded_archive_builders',
        description=(
            'Rebuild CPC or IMERG from upstream and compare vs. a reference '
            'Zarr archive.'
        ),
    )
    add = p.add_argument
    add(
        '--product',
        required=True,
        choices=list(SUPPORTED_ARCHIVE_PRODUCTS),
        help="Product ('CPC' or 'IMERG').",
    )
    add(
        '--start-date', required=True, help='Inclusive start date (YYYY-MM-DD).'
    )
    add('--end-date', required=True, help='Inclusive end date (YYYY-MM-DD).')
    add('--reference-zarr', required=True, help='Reference Zarr path/URI.')
    add('--output-dir', required=True, help='Output directory.')
    add('--rebuilt-zarr', default=None, help='Optional rebuilt Zarr path.')
    add('--cache-dir', default=None, help='Optional staging cache dir.')
    add(
        '--cleanup-cache', action='store_true', help='Delete cache after build.'
    )
    add(
        '--source-url-template',
        default=NOAA_PSL_URL_TEMPLATE,
        help='CPC URL template.',
    )
    add(
        '--imerg-source',
        default='gesdisc',
        choices=['gesdisc', 'local'],
        help="IMERG source (default: 'gesdisc').",
    )
    add('--imerg-local-dir', default=None, help='Local IMERG granule dir.')
    add(
        '--imerg-local-format',
        default='nc4',
        choices=['nc4', 'h5'],
        help="Local IMERG format (default: 'nc4').",
    )
    add('--gesdisc-url', default=DEFAULT_GESDISC_URL, help='GES DISC base URL.')
    add(
        '--earthdata-username',
        default=None,
        help='Earthdata username (secrets via env/~/.netrc).',
    )
    add('--netrc-path', default=None, help='Optional custom .netrc path.')
    add(
        '--num-workers',
        type=positive_int,
        default=4,
        help='Workers (default: 4).',
    )
    add('--project', default=None, help='Optional GCP project for gs://.')
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``benchmarks.gridded_archive_builders`` CLI."""
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s'
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        prod_key, _, _ = _validate_product_and_dates(
            args.product, args.start_date, args.end_date
        )
        _resolve_target_rebuilt_zarr(
            prod_key,
            output_dir=args.output_dir,
            rebuilt_zarr=args.rebuilt_zarr,
            reference_zarr=args.reference_zarr,
            project=args.project,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if (
        args.product == 'IMERG'
        and args.imerg_source == 'local'
        and not args.imerg_local_dir
    ):
        parser.error('--imerg-local-dir is required when --imerg-source=local.')
    run_gridded_archive_benchmark(**vars(args))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
