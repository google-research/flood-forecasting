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

"""Shared helpers for OpenHydroNet repository benchmarks."""

from __future__ import annotations

import argparse
import math
import os
import posixpath
import re
import shutil
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fsspec
import numpy as np
import pandas as pd

from openhydronet.multimet.utils.gcs import (
    configure_gcp_project,
    gcs_path_exists,
    normalize_gcs_path,
    validate_gcs_uri,
)
from openhydronet.utils.file_paths import is_dangerous_root

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

ALLOWED_REMOTE_PROTOCOLS: frozenset[str] = frozenset({'gs', 'gcs', 's3'})
AREA_COLUMN_CANDIDATES: tuple[str, ...] = (
    'reference_area_km2',
    'ref_area_km2',
    'area_km2',
)

SIZE_TIER_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (100.0, 'Small (<100 km2)'),
    (500.0, 'Medium-Small (100-500 km2)'),
    (2500.0, 'Medium (500-2500 km2)'),
    (10000.0, 'Medium-Large (2500-10000 km2)'),
)
SIZE_TIER_LARGE = 'Large (>=10000 km2)'

_URI_SCHEME_RE = re.compile(r'^(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*)://')
_GCS_PREFIX_RE = re.compile(r'^(?P<scheme>gcs|gs):/+', re.IGNORECASE)
_S3_BUCKET_RE = re.compile(r'^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$')
_WILDCARD_CHARS = frozenset('*?[]')
_STD_RTOL = 1e-12
_TINY_SCALE = 1e-30
_LON_180 = 180.0
_LON_360 = 360.0
_NEG_180_ATOL = 1e-6
_PCT_MAX = 100
_PERCENTILE_QUANTILES: tuple[int, ...] = (50, 75, 90, 95, 99)


@dataclass(frozen=True)
class MaskErrorSpec:
    """Configuration for :func:`compute_mask_and_error_stats`."""

    lhs_name: str
    rhs_name: str
    p50_key: str = 'p50_abs_err'
    tolerances: tuple[tuple[str, float], ...] = ()
    include_moments: bool = False
    include_var_ratio: bool = False
    include_pearson: bool = True
    min_corr_pts: int = 2


def configure_worker_env() -> None:
    """Pin BLAS/OpenMP thread pools to 1 and disable gRPC fork issues."""
    for key, value in (
        ('OMP_NUM_THREADS', '1'),
        ('OPENBLAS_NUM_THREADS', '1'),
        ('MKL_NUM_THREADS', '1'),
        ('NUMEXPR_NUM_THREADS', '1'),
        ('GRPC_ENABLE_FORK_SUPPORT', '0'),
    ):
        os.environ.setdefault(key, value)


def positive_int(value: str, *, max_value: int | None = None) -> int:
    """Parse a strictly positive integer CLI flag value."""
    try:
        parsed = int(value)
    except ValueError as exc:
        msg = f'Expected a positive integer, got {value!r}.'
        raise argparse.ArgumentTypeError(msg) from exc
    if parsed <= 0:
        msg = f'Expected a positive integer (> 0), got {parsed}.'
        raise argparse.ArgumentTypeError(msg)
    if max_value is not None and parsed > max_value:
        msg = f'Value {parsed} exceeds allowed maximum ({max_value}).'
        raise argparse.ArgumentTypeError(msg)
    return parsed


def non_negative_int(value: str) -> int:
    """Parse a non-negative integer CLI flag value."""
    try:
        parsed = int(value)
    except ValueError as exc:
        msg = f'Expected a non-negative integer, got {value!r}.'
        raise argparse.ArgumentTypeError(msg) from exc
    if parsed < 0:
        msg = f'Expected a non-negative integer (>= 0), got {parsed}.'
        raise argparse.ArgumentTypeError(msg)
    return parsed


def positive_float(value: str) -> float:
    """Parse a finite strictly positive float CLI flag value."""
    try:
        parsed = float(value)
    except ValueError as exc:
        msg = f'Expected a positive float, got {value!r}.'
        raise argparse.ArgumentTypeError(msg) from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        msg = f'Expected a finite positive float (> 0), got {value!r}.'
        raise argparse.ArgumentTypeError(msg)
    return parsed


def get_size_tier(area_km2: float | None) -> str:
    """Classify watershed area (km^2) into canonical benchmark size tiers."""
    if area_km2 is None or not math.isfinite(float(area_km2)):
        return 'Unknown'
    val = float(area_km2)
    for upper, label in SIZE_TIER_THRESHOLDS:
        if val < upper:
            return label
    return SIZE_TIER_LARGE


def get_quadrant(lat: float, lon: float) -> str:
    """Classify latitude/longitude coordinates into NW/NE/SW/SE quadrants."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return 'Unknown'
    ns = 'N' if lat >= 0.0 else 'S'
    ew = 'E' if lon >= 0.0 else 'W'
    return f'{ns}{ew}'


def normalize_utc_date(val: str | pd.Timestamp) -> pd.Timestamp:
    """Normalize a date string or timestamp to tz-naive UTC midnight."""
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts.normalize()


def normalize_time_index(
    values: np.ndarray | pd.Index | Sequence[object],
) -> pd.DatetimeIndex:
    """Normalize a coordinate array to tz-naive UTC midnight DatetimeIndex."""
    idx = pd.to_datetime(values)
    if idx.tz is not None:
        idx = idx.tz_convert('UTC').tz_localize(None)
    return idx.normalize()


def wrap_longitudes_to_180(raw_lons: np.ndarray) -> np.ndarray:
    """Wrap ``[0, 360)`` longitudes to ``[-180, 180)``, guarding ``±180``."""
    lons = np.asarray(raw_lons, dtype=np.float64)
    if np.any(lons > _LON_180):
        has_neg_180 = bool(
            np.any(np.isclose(lons, -_LON_180, atol=_NEG_180_ATOL))
        )
        wrap_mask = lons > _LON_180 if has_neg_180 else lons >= _LON_180
        lons = np.where(wrap_mask, lons - _LON_360, lons)
    return lons


def _has_traversal_segment(path_str: str) -> bool:
    return '..' in re.split(r'[/\\]', path_str)


def decode_file_uri(uri: str) -> str:
    """Decode a local ``file://`` URI into a native OS filesystem path."""
    if '\x00' in uri:
        msg = f'NUL byte is not allowed in file:// URI: {uri!r}.'
        raise ValueError(msg)
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme.lower() != 'file':
        msg = f'Expected a file:// URI, got {uri!r}.'
        raise ValueError(msg)
    if parsed.params or parsed.query or parsed.fragment:
        msg = f'Unexpected query/fragment in file:// URI: {uri!r}.'
        raise ValueError(msg)
    if parsed.netloc and parsed.netloc.lower() != 'localhost':
        msg = (
            f'Unsupported remote file:// host {parsed.netloc!r} in {uri!r}. '
            'Only local file:// URIs are allowed.'
        )
        raise ValueError(msg)

    raw_unquoted = urllib.parse.unquote(parsed.path)
    if (
        '\x00' in raw_unquoted
        or '\\' in raw_unquoted
        or '::' in raw_unquoted
        or raw_unquoted.startswith('//')
        or _has_traversal_segment(raw_unquoted)
    ):
        msg = f'Unsafe file:// URI path rejected: {uri!r}.'
        raise ValueError(msg)

    decoded = urllib.request.url2pathname(parsed.path)
    if (
        not decoded
        or '\x00' in decoded
        or '::' in decoded
        or decoded.startswith(('//', '\\\\'))
        or _has_traversal_segment(decoded)
    ):
        msg = f'Unsafe or empty file:// URI path rejected: {uri!r}.'
        raise ValueError(msg)
    return decoded


def _canonicalize_gcs_prefix(raw: str) -> str:
    match = _GCS_PREFIX_RE.match(raw)
    if match is None:
        return raw
    return f'gs://{raw[match.end() :]}'


def _validate_s3_uri(raw: str) -> str:
    parsed = urllib.parse.urlparse(raw)
    bucket = parsed.netloc.strip()
    path = parsed.path or ''
    if not bucket or not _S3_BUCKET_RE.fullmatch(bucket):
        msg = f'Invalid S3 bucket in URI: {raw!r}.'
        raise ValueError(msg)
    if (
        parsed.params
        or parsed.query
        or parsed.fragment
        or '\x00' in raw
        or '\\' in path
        or any(ch in raw for ch in _WILDCARD_CHARS)
        or _has_traversal_segment(path)
    ):
        msg = f'Unsafe S3 URI rejected: {raw!r}.'
        raise ValueError(msg)
    return f's3://{bucket}{path}'


def _resolve_local_path(
    raw: str, *, check_exists: bool
) -> tuple[str, bool, str]:
    if '\x00' in raw or '::' in raw:
        msg = f'Unsafe local dataset path rejected: {raw!r}.'
        raise ValueError(msg)
    local_path = Path(raw).expanduser()
    if check_exists and not local_path.exists():
        msg = f'Benchmark dataset not found: {local_path}'
        raise FileNotFoundError(msg)
    return str(local_path), False, local_path.name


def _resolve_remote_uri(
    raw: str,
    scheme: str,
    *,
    check_exists: bool,
    project: str | None,
    gcs_exists_fn: Callable[[str], bool] | None,
) -> tuple[str, bool, str]:
    if scheme not in ALLOWED_REMOTE_PROTOCOLS:
        allowed = ', '.join(sorted(ALLOWED_REMOTE_PROTOCOLS))
        msg = (
            f'Unsupported URI scheme {scheme!r} in {raw!r}. '
            f'Allowed remote schemes: {allowed} (or local path / file://).'
        )
        raise ValueError(msg)

    if scheme in {'gs', 'gcs'}:
        resolved = validate_gcs_uri(
            normalize_gcs_path(_canonicalize_gcs_prefix(raw)),
            allow_wildcards=False,
        )
        configure_gcp_project(project)
        exists_fn = gcs_exists_fn or gcs_path_exists
        if check_exists and not exists_fn(resolved):
            msg = f'Benchmark dataset not found on GCS: {resolved}'
            raise FileNotFoundError(msg)
    else:
        resolved = _validate_s3_uri(raw)
        if check_exists:
            fs, fs_path = fsspec.core.url_to_fs(resolved)
            if not fs.exists(fs_path):
                msg = f'Benchmark dataset not found: {resolved}'
                raise FileNotFoundError(msg)

    label = resolved.rstrip('/').rsplit('/', 1)[-1]
    return resolved, True, label


def resolve_benchmark_dataset_path(
    dataset_path: str | Path,
    *,
    check_exists: bool = True,
    project: str | None = None,
    gcs_exists_fn: Callable[[str], bool] | None = None,
) -> tuple[str, bool, str]:
    """Validate and resolve a local, ``file://``, GCS, or S3 dataset path.

    Enforces an explicit protocol allowlist (``gs``, ``gcs``, ``s3``, and
    local paths / ``file://``) to prevent arbitrary ``fsspec`` SSRF or local
    protocol bypasses, and handles Windows ``file:///C:/...`` URIs cleanly.

    Returns:
        ``(resolved_path_or_uri, is_remote, display_label)``.
    """
    raw = str(dataset_path).strip()
    if not raw:
        msg = 'Dataset path must be a non-empty string.'
        raise ValueError(msg)
    if '::' in raw:
        msg = (
            f'Chained fsspec protocols are not allowed in dataset path: '
            f'{raw!r}.'
        )
        raise ValueError(msg)

    gcs_match = _GCS_PREFIX_RE.match(raw)
    if gcs_match is not None:
        return _resolve_remote_uri(
            raw,
            gcs_match.group('scheme').lower(),
            check_exists=check_exists,
            project=project,
            gcs_exists_fn=gcs_exists_fn,
        )

    scheme_match = _URI_SCHEME_RE.match(raw)
    if scheme_match is None:
        return _resolve_local_path(raw, check_exists=check_exists)

    scheme = scheme_match.group('scheme').lower()
    if scheme == 'file':
        return _resolve_local_path(
            decode_file_uri(raw), check_exists=check_exists
        )
    return _resolve_remote_uri(
        raw,
        scheme,
        check_exists=check_exists,
        project=project,
        gcs_exists_fn=gcs_exists_fn,
    )


def load_benchmark_parquet(
    dataset_path: str | Path,
    *,
    project: str | None = None,
    gcs_exists_fn: Callable[[str], bool] | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load a local, ``file://``, GCS, or S3 benchmark Parquet table."""
    resolved, _, label = resolve_benchmark_dataset_path(
        dataset_path,
        check_exists=True,
        project=project,
        gcs_exists_fn=gcs_exists_fn,
    )
    return pd.read_parquet(resolved), label


def normalize_storage_location(location: str | Path) -> str:
    """Normalize local paths, ``file://``, and remote URIs for alias checks."""
    raw = str(location).strip()
    gcs_match = _GCS_PREFIX_RE.match(raw)
    if gcs_match is not None:
        canonical = _canonicalize_gcs_prefix(raw)
        parsed = urllib.parse.urlparse(canonical)
        norm_path = posixpath.normpath(parsed.path) if parsed.path else ''
        norm_path = '' if norm_path in {'', '.', '/'} else norm_path
        return f'gs://{parsed.netloc}{norm_path}'.rstrip('/')

    scheme_match = _URI_SCHEME_RE.match(raw)
    if scheme_match is not None:
        scheme = scheme_match.group('scheme').lower()
        if scheme == 'file':
            return str(Path(decode_file_uri(raw)).expanduser().resolve())
        parsed = urllib.parse.urlparse(raw)
        norm_path = posixpath.normpath(parsed.path) if parsed.path else ''
        norm_path = '' if norm_path in {'', '.', '/'} else norm_path
        return f'{scheme}://{parsed.netloc}{norm_path}'.rstrip('/')

    return str(Path(raw).expanduser().resolve())


def same_storage_location(
    loc_a: str | Path | None, loc_b: str | Path | None
) -> bool:
    """Return True if two storage locations refer to the same path or URI."""
    if loc_a is None or loc_b is None:
        return False
    a_str = str(loc_a).strip()
    b_str = str(loc_b).strip()
    if not a_str or not b_str:
        return False
    return normalize_storage_location(a_str) == normalize_storage_location(
        b_str
    )


def storage_locations_overlap(
    loc_a: str | Path | None, loc_b: str | Path | None
) -> bool:
    """Return True if two storage locations are identical or parent/child."""
    if loc_a is None or loc_b is None:
        return False
    a_str = str(loc_a).strip()
    b_str = str(loc_b).strip()
    if not a_str or not b_str:
        return False
    norm_a = normalize_storage_location(a_str)
    norm_b = normalize_storage_location(b_str)
    if norm_a == norm_b:
        return True
    a_remote = _URI_SCHEME_RE.match(norm_a) is not None
    b_remote = _URI_SCHEME_RE.match(norm_b) is not None
    if a_remote != b_remote:
        return False
    if a_remote:
        return norm_a.startswith(f'{norm_b}/') or norm_b.startswith(
            f'{norm_a}/'
        )
    pa = Path(norm_a)
    pb = Path(norm_b)
    return pa.is_relative_to(pb) or pb.is_relative_to(pa)


def safe_rmtree_within(target: Path, parent: Path) -> None:
    """Safely delete ``target`` only when it is strictly inside ``parent``."""
    parent_resolved = parent.resolve()
    if target.is_symlink():
        msg = f'Refusing to remove symlink directory: {target}'
        raise ValueError(msg)
    target_resolved = target.resolve()
    if is_dangerous_root(target_resolved):
        msg = f'Refusing to delete dangerous root path: {target_resolved}'
        raise ValueError(msg)
    if target_resolved == parent_resolved or not target_resolved.is_relative_to(
        parent_resolved
    ):
        msg = (
            f'Refusing to remove directory outside {parent_resolved}: '
            f'{target_resolved}'
        )
        raise ValueError(msg)
    if not target_resolved.exists():
        return
    shutil.rmtree(target_resolved)


def _stratified_sample(
    df: pd.DataFrame,
    group_cols: list[str],
    samples: int,
    random_state: int,
) -> pd.DataFrame:
    groups = list(df.groupby(group_cols, observed=True, dropna=False))
    n_total = len(df)
    exact = [len(g) * samples / n_total for _, g in groups]
    counts = [
        min(len(g), max(1, int(q)))
        for (_, g), q in zip(groups, exact, strict=True)
    ]
    while sum(counts) > samples:
        idx = max(
            (i for i, c in enumerate(counts) if c > 0),
            key=lambda i: (counts[i] - exact[i], counts[i]),
        )
        counts[idx] -= 1
    while sum(counts) < samples:
        idx = max(
            (i for i, (_, g) in enumerate(groups) if counts[i] < len(g)),
            key=lambda i: exact[i] - counts[i],
        )
        counts[idx] += 1
    sampled_parts = [
        grp.sample(n=cnt, random_state=random_state)
        for (_, grp), cnt in zip(groups, counts, strict=True)
        if cnt > 0
    ]
    return pd.concat(sampled_parts, ignore_index=True)


_SAMPLE_RANDOM_STATE = 42


def filter_and_sample_benchmark_df(
    df: pd.DataFrame,
    *,
    regions: Sequence[str] | None = None,
    size_tiers: Sequence[str] | None = None,
    samples: int | None = None,
    region_col: str = 'continent',
) -> pd.DataFrame:
    """Filter a benchmark DataFrame by region/size tier and sample rows."""
    filtered = df.copy()
    if regions and region_col in filtered.columns:
        filtered = filtered[filtered[region_col].isin(regions)]
    if size_tiers and 'size_tier' in filtered.columns:
        filtered = filtered[filtered['size_tier'].isin(size_tiers)]

    if filtered.empty:
        msg = (
            'No basins remain after applying benchmark filters '
            f'(regions={list(regions) if regions else None}, '
            f'size_tiers={list(size_tiers) if size_tiers else None}).'
        )
        raise ValueError(msg)

    if samples is not None:
        if samples <= 0:
            msg = f'samples must be a positive integer, got {samples}.'
            raise ValueError(msg)
        if samples < len(filtered):
            group_cols = [
                col
                for col in (region_col, 'size_tier')
                if col in filtered.columns
            ]
            if group_cols:
                filtered = _stratified_sample(
                    filtered, group_cols, samples, _SAMPLE_RANDOM_STATE
                )
            else:
                filtered = filtered.sample(
                    n=samples, random_state=_SAMPLE_RANDOM_STATE
                )

    return filtered.reset_index(drop=True)


def _quantile_label(q: float, *, title_case: bool) -> str:
    if q == 0:
        return 'Min' if title_case else 'min'
    if q == _PCT_MAX:
        return 'Max' if title_case else 'max'
    prefix = 'P' if title_case else 'p'
    q_txt = str(int(q)) if float(q).is_integer() else str(q)
    return f'{prefix}{q_txt}'


def percentile_ladder(
    values: np.ndarray | pd.Series,
    quantiles: Sequence[float] = (0, 1, 5, 10, 25, 50),
) -> dict[str, float]:
    """Compute finite percentiles mapped to ``min``/``p{q}``/``max`` keys."""
    arr = pd.to_numeric(pd.Series(values), errors='coerce').to_numpy(
        dtype=np.float64
    )
    finite = arr[np.isfinite(arr)]
    keys = [_quantile_label(q, title_case=False) for q in quantiles]
    if finite.size == 0:
        return dict.fromkeys(keys, float('nan'))
    pcts = np.percentile(finite, list(quantiles))
    return dict(zip(keys, (float(v) for v in pcts), strict=True))


def format_percentile_tail(
    values: np.ndarray | pd.Series,
    quantiles: Sequence[float] = (0, 1, 5, 10, 25, 50),
    *,
    precision: int = 4,
    suffix: str = '',
) -> str:
    """Format finite percentile tails as ``Min=..., P1=..., ..., P50=...``."""
    ladder = percentile_ladder(values, quantiles)
    if all(not math.isfinite(v) for v in ladder.values()):
        return 'N/A'
    parts = [
        f'{_quantile_label(q, title_case=True)}='
        f'{ladder[_quantile_label(q, title_case=False)]:.{precision}f}{suffix}'
        for q in quantiles
    ]
    return ', '.join(parts)


def _empty_error_metrics(spec: MaskErrorSpec) -> dict[str, float]:
    metrics: dict[str, float] = {
        'bias': float('nan'),
        'mae': float('nan'),
        'rmse': float('nan'),
        spec.p50_key: float('nan'),
        'p75_abs_err': float('nan'),
        'p90_abs_err': float('nan'),
        'p95_abs_err': float('nan'),
        'p99_abs_err': float('nan'),
        'max_abs_err': float('nan'),
    }
    for tol_key, _ in spec.tolerances:
        metrics[tol_key] = float('nan')
    if spec.include_moments:
        for name in (spec.lhs_name, spec.rhs_name):
            metrics[f'{name}_mean'] = float('nan')
            metrics[f'{name}_std'] = float('nan')
    if spec.include_pearson:
        metrics['pearson_r'] = float('nan')
    if spec.include_var_ratio:
        metrics['var_ratio'] = float('nan')
    return metrics


def _compute_pearson_and_var_ratio(
    lv: np.ndarray,
    rv: np.ndarray,
    max_abs_err: float,
    spec: MaskErrorSpec,
) -> dict[str, float]:
    out: dict[str, float] = {}
    lhs_mean = float(np.mean(lv))
    rhs_mean = float(np.mean(rv))
    lhs_centered = lv - lhs_mean
    rhs_centered = rv - rhs_mean
    lhs_var = float(np.mean(lhs_centered * lhs_centered))
    rhs_var = float(np.mean(rhs_centered * rhs_centered))
    lhs_std = math.sqrt(lhs_var)
    rhs_std = math.sqrt(rhs_var)

    scale = max(
        float(np.max(np.abs(lv))),
        float(np.max(np.abs(rv))),
        _TINY_SCALE,
    )
    std_tol = max(_TINY_SCALE, _STD_RTOL * scale)
    var_tol = std_tol * std_tol

    if spec.include_moments:
        out[f'{spec.lhs_name}_mean'] = lhs_mean
        out[f'{spec.lhs_name}_std'] = lhs_std
        out[f'{spec.rhs_name}_mean'] = rhs_mean
        out[f'{spec.rhs_name}_std'] = rhs_std

    if spec.include_pearson:
        if lv.size < spec.min_corr_pts:
            pearson_r = float('nan')
        elif lhs_std > std_tol and rhs_std > std_tol:
            cov = float(np.mean(lhs_centered * rhs_centered))
            pearson_r = float(np.clip(cov / (lhs_std * rhs_std), -1.0, 1.0))
        elif (
            lhs_std <= std_tol and rhs_std <= std_tol and max_abs_err <= std_tol
        ):
            pearson_r = 1.0
        else:
            pearson_r = float('nan')
        out['pearson_r'] = pearson_r

    if spec.include_var_ratio:
        if lv.size < spec.min_corr_pts:
            var_ratio = float('nan')
        elif rhs_var > var_tol:
            var_ratio = lhs_var / rhs_var
        elif lhs_var <= var_tol and max_abs_err <= std_tol:
            var_ratio = 1.0
        else:
            var_ratio = float('nan')
        out['var_ratio'] = float(var_ratio)

    return out


def compute_mask_and_error_stats(
    lhs: np.ndarray,
    rhs: np.ndarray,
    spec: MaskErrorSpec,
) -> dict[str, Any]:
    """Compute exact 4-way NaN confusion matrix and pooled error statistics."""
    lhs_nd = np.asarray(lhs, dtype=np.float64)
    rhs_nd = np.asarray(rhs, dtype=np.float64)
    if lhs_nd.shape != rhs_nd.shape:
        msg = (
            f'Shape mismatch between {spec.lhs_name} {lhs_nd.shape} and '
            f'{spec.rhs_name} {rhs_nd.shape}.'
        )
        raise ValueError(msg)
    lhs_arr = lhs_nd.ravel()
    rhs_arr = rhs_nd.ravel()

    total = int(lhs_arr.size)
    lhs_fin = np.isfinite(lhs_arr)
    rhs_fin = np.isfinite(rhs_arr)
    both_valid = lhs_fin & rhs_fin
    n_valid = int(np.sum(both_valid))
    n_both_nan = int(np.sum((~lhs_fin) & (~rhs_fin)))
    n_lhs_only = int(np.sum((~lhs_fin) & rhs_fin))
    n_rhs_only = int(np.sum(lhs_fin & (~rhs_fin)))
    pct_scale = _PCT_MAX / total if total > 0 else 0.0

    out: dict[str, Any] = {
        'total_points': total,
        'both_valid_count': n_valid,
        'both_valid_pct': n_valid * pct_scale,
        'both_nan_count': n_both_nan,
        'both_nan_pct': n_both_nan * pct_scale,
        f'{spec.lhs_name}_only_nan_count': n_lhs_only,
        f'{spec.lhs_name}_only_nan_pct': n_lhs_only * pct_scale,
        f'{spec.rhs_name}_only_nan_count': n_rhs_only,
        f'{spec.rhs_name}_only_nan_pct': n_rhs_only * pct_scale,
        'has_nan_discrepancy': (n_lhs_only > 0) or (n_rhs_only > 0),
    }
    if n_valid == 0:
        out.update(_empty_error_metrics(spec))
        return out

    lv = lhs_arr[both_valid]
    rv = rhs_arr[both_valid]
    diff = lv - rv
    abs_err = np.abs(diff)
    p50, p75, p90, p95, p99 = np.percentile(abs_err, _PERCENTILE_QUANTILES)
    max_abs_err = float(np.max(abs_err))

    out.update(
        {
            'bias': float(np.mean(diff)),
            'mae': float(np.mean(abs_err)),
            'rmse': float(np.sqrt(np.mean(diff * diff))),
            spec.p50_key: float(p50),
            'p75_abs_err': float(p75),
            'p90_abs_err': float(p90),
            'p95_abs_err': float(p95),
            'p99_abs_err': float(p99),
            'max_abs_err': max_abs_err,
        }
    )
    for tol_key, tol in spec.tolerances:
        out[tol_key] = float(np.mean(abs_err <= tol))

    out.update(_compute_pearson_and_var_ratio(lv, rv, max_abs_err, spec))
    return out


def render_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    alignments: Sequence[str] | None = None,
) -> list[str]:
    """Render a standard GitHub-Flavored Markdown table as a list of lines."""
    align_tokens = (
        list(alignments)
        if alignments is not None
        else [':---'] + ['---:'] * (len(headers) - 1)
    )
    lines = [
        '| ' + ' | '.join(str(h) for h in headers) + ' |',
        '| ' + ' | '.join(align_tokens) + ' |',
    ]
    lines.extend(
        '| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows
    )
    return lines


def render_ascii_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    title: str | None = None,
    right_align: set[int] | None = None,
) -> list[str]:
    """Render an aligned plain-text console table as a list of lines."""
    str_headers = [str(h) for h in headers]
    str_rows = [[str(cell) for cell in row] for row in rows]
    n_cols = max([len(str_headers), *(len(r) for r in str_rows)], default=0)
    widths = [0] * n_cols
    for idx, header in enumerate(str_headers):
        widths[idx] = max(widths[idx], len(header))
    for row in str_rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    right_cols = (
        right_align if right_align is not None else set(range(1, n_cols))
    )

    def _fmt_row(cells: Sequence[str]) -> str:
        formatted = [
            cell.rjust(widths[idx])
            if idx in right_cols
            else cell.ljust(widths[idx])
            for idx, cell in enumerate(cells)
        ]
        return ' | '.join(formatted)

    sep = '-+-'.join('-' * w for w in widths)
    lines: list[str] = []
    if title:
        lines.append(title)
    lines.append(_fmt_row(str_headers))
    lines.append(sep)
    lines.extend(_fmt_row(row) for row in str_rows)
    return lines
