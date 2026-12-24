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

"""Return-period threshold estimation and exceedance classification.

Integrates with `openhydronet.return_periods` (USGS Bulletin 17C EMA + MGBT and
empirical Weibull plotting positions) alongside EV1 (Gumbel) method-of-moments
utilities for reanalysis records.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import numbers
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from openhydronet.maas.config import (
    CANONICAL_RETURN_PERIODS,
    DEFAULT_RETURN_PERIOD_METHOD,
    parse_finite_float,
)
from openhydronet.return_periods import (
    DistributionParameterError,
    DuplicateIndexError,
    GEMAFitter,
    InvalidFlowValueError,
    NotEnoughDataError,
    ReturnPeriodCalculator,
    extract_annual_maximums,
    simple_empirical_plotting_position,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

EULER_GAMMA: float = 0.5772156649015329
VALID_RETURN_PERIOD_METHODS: frozenset[str] = frozenset(
    {'gema', 'weibull', 'gumbel', 'ev1'}
)
# Immutable exceedance tiers: (rank, rp_key, label, risk_level, rp_text).
_EXCEEDANCE_TIERS: tuple[tuple[int, str, str, str, str], ...] = (
    (0, '', 'Normal', 'NORMAL', '< 2-yr'),
    (1, 'return_period_2', '2-Yr Warning', 'WARNING', '≥ 2-yr'),
    (2, 'return_period_5', '5-Yr Severe', 'SEVERE', '≥ 5-yr'),
    (3, 'return_period_20', '20-Yr+ Extreme', 'EXTREME', '≥ 20-yr'),
    (4, 'return_period_100', '100-Yr+ Extreme', 'EXTREME', '≥ 100-yr'),
)
UNASSESSED_LABEL: str = 'Not assessed'

_MIN_GUMBEL_YEARS: int = 8
_MIN_STD_YEARS: int = 2
_MIN_GUMBEL_MEAN: float = 1e-3
_MIN_GUMBEL_STD: float = 1e-12
_MIN_EV1_POINTS: int = 2
_MIN_KNOWN_RP_YRS: float = 2.0
_EV1_EXTREME_U: float = 30.0
_EV1_MIN_DENOM: float = 1e-12


def _require_min_int(value: object, name: str, minimum: int) -> int:
    """Validate that ``value`` is a non-boolean integer >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f'{name} must be an integer >= {minimum}, got {value!r}.'
        )
    return value


def _validate_return_period_value(period: object, *, name: str) -> float:
    """Validate a finite return period ``T > 1.0`` within float64 range."""
    t = float('nan')
    if not isinstance(period, bool) and isinstance(period, numbers.Real):
        with contextlib.suppress(OverflowError):
            t = float(period)
    if not math.isfinite(t) or t <= 1.0:
        raise ValueError(f'{name} must be finite and > 1.0, got {period!r}.')
    if -math.log1p(-1.0 / t) <= 0.0:
        raise ValueError(f'{name}={t} exceeds float64 precision.')
    return t


def format_rp_key(period: float) -> str:
    """Format a validated numeric return period into a `return_period_*` key."""
    fval = _validate_return_period_value(period, name='return_period')
    return (
        f'return_period_{int(fval)}'
        if fval.is_integer()
        else f'return_period_{fval:.15g}'
    )


def normalize_return_periods(
    return_periods: Iterable[float],
) -> tuple[float, ...]:
    """Validate, materialize, and deduplicate a non-empty sequence of RPs."""
    if isinstance(return_periods, (str, bytes)):
        raise TypeError(
            'return_periods must be a sequence of numbers, not a bare string.'
        )
    out: list[float] = []
    seen_keys: set[str] = set()
    for raw in return_periods:
        t = _validate_return_period_value(raw, name='return_period')
        key = format_rp_key(t)
        if key not in seen_keys:
            seen_keys.add(key)
            out.append(t)
    if not out:
        raise ValueError('return_periods must be a non-empty sequence.')
    return tuple(out)


def normalize_return_period_method(method: str) -> str:
    """Validate and normalize a return-period method (`ev1` -> `gumbel`)."""
    if not isinstance(method, str):
        raise TypeError(
            'Return period method must be a string, '
            f'got {type(method).__name__}.'
        )
    key = method.strip().lower()
    if key not in VALID_RETURN_PERIOD_METHODS:
        raise ValueError(
            f'Unsupported return period method {method!r}; expected one of '
            f'{sorted(VALID_RETURN_PERIOD_METHODS)}.'
        )
    return 'gumbel' if key == 'ev1' else key


def _to_peaks_series(
    series: pd.Series | Sequence[float] | np.ndarray,
    *,
    is_daily_hydrograph: bool = False,
    max_missing_days_in_year: int = 65,
    water_year_start_month: int = 1,
) -> pd.Series:
    """Convert an annual-maxima sequence or daily hydrograph to a Series."""
    if is_daily_hydrograph:
        if not isinstance(series, pd.Series) or not isinstance(
            series.index, pd.DatetimeIndex
        ):
            raise TypeError(
                'When `is_daily_hydrograph=True`, `series` must be a '
                '`pd.Series` indexed by a `pd.DatetimeIndex`.'
            )
        if pd.api.types.is_bool_dtype(series.dtype):
            raise TypeError(
                'hydrograph_series values must be real numeric flows; '
                f'got {series.dtype}.'
            )
        return extract_annual_maximums(
            hydrograph_series=series,
            max_missing_days_in_year=max_missing_days_in_year,
            water_year_start_month=water_year_start_month,
        )
    if isinstance(series, pd.Series):
        return series.copy()
    if isinstance(series, np.ndarray):
        raw = series
    else:
        seq = list(series)
        if any(isinstance(v, (bool, np.bool_)) for v in seq):
            raise TypeError(
                'peaks_series values must be real numeric flows; got bool.'
            )
        raw = np.asarray(seq)
    if raw.dtype == bool or (
        pd.api.types.is_object_dtype(raw.dtype)
        and any(isinstance(v, (bool, np.bool_)) for v in raw.ravel())
    ):
        raise TypeError(
            'peaks_series values must be real numeric flows; got bool.'
        )
    arr = np.asarray(raw, dtype=float).ravel()
    return pd.Series(arr, index=range(len(arr)), dtype=float)


def _validate_peaks_series_strict(peaks: pd.Series) -> np.ndarray:
    """Validate unique index, real numeric dtype, and finite non-neg flows."""
    dtype = peaks.dtype
    if (
        pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
        or (
            pd.api.types.is_object_dtype(dtype)
            and any(isinstance(v, (bool, np.bool_)) for v in peaks)
        )
    ):
        raise TypeError(
            f'peaks_series values must be real numeric flows; got {dtype}.'
        )
    if peaks.index.duplicated().any():
        raise DuplicateIndexError(
            'peaks_series cannot contain duplicate indices.'
        )
    try:
        vals = peaks.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise InvalidFlowValueError(
            'peaks_series values must be real numeric flows.'
        ) from exc
    if np.any(~np.isfinite(vals)) or np.any(vals < 0.0):
        raise InvalidFlowValueError(
            'peaks_series cannot contain negative, NaN, or infinite flows.'
        )
    return vals


def _fit_rpc(  # noqa: PLR0913
    series: pd.Series | Sequence[float] | np.ndarray,
    return_periods: Sequence[float],
    fitter: str,
    *,
    is_daily_hydrograph: bool = False,
    max_missing_days_in_year: int = 65,
    water_year_start_month: int = 1,
    regional_skew: float | None = None,
    regional_skew_mse: float | None = None,
) -> tuple[ReturnPeriodCalculator, dict[str, Any], int]:
    """Extract peaks, fit ``ReturnPeriodCalculator``, and evaluate quantiles."""
    norm_rps = normalize_return_periods(return_periods)
    peaks = _to_peaks_series(
        series,
        is_daily_hydrograph=is_daily_hydrograph,
        max_missing_days_in_year=max_missing_days_in_year,
        water_year_start_month=water_year_start_month,
    )
    rpc = ReturnPeriodCalculator(
        peaks_series=peaks,
        fitter=fitter,
        regional_skew=regional_skew,
        regional_skew_mse=regional_skew_mse,
    )
    quantiles = rpc.flow_values_from_return_periods(norm_rps)
    out: dict[str, Any] = {
        format_rp_key(t): round(float(q), 2)
        for t, q in zip(norm_rps, quantiles, strict=True)
    }
    return rpc, out, len(peaks)


def compute_return_periods(  # noqa: PLR0913
    series: pd.Series | Sequence[float] | np.ndarray,
    return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
    *,
    is_daily_hydrograph: bool = False,
    max_missing_days_in_year: int = 65,
    water_year_start_month: int = 1,
    regional_skew: float | None = None,
    regional_skew_mse: float | None = None,
) -> dict[str, Any]:
    """Compute return-period discharge thresholds via Bulletin 17C EMA."""
    rpc, out, n_years = _fit_rpc(
        series,
        return_periods,
        'gema',
        is_daily_hydrograph=is_daily_hydrograph,
        max_missing_days_in_year=max_missing_days_in_year,
        water_year_start_month=water_year_start_month,
        regional_skew=regional_skew,
        regional_skew_mse=regional_skew_mse,
    )
    fitter = rpc.fitter
    is_gema = isinstance(fitter, GEMAFitter)
    out.update(
        {
            'method': 'USGS Bulletin 17C EMA + MGBT (Log-Pearson Type III)',
            'years_of_record': n_years,
            'pilf_count': int(fitter.num_pilfs) if is_gema else 0,
            'pilf_threshold': round(float(fitter.pilf_threshold), 3)
            if is_gema
            else 0.0,
            'unit': 'm³/s',
        }
    )
    return out


def compute_empirical_weibull_return_periods(
    series: pd.Series | Sequence[float] | np.ndarray,
    return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
    *,
    is_daily_hydrograph: bool = False,
    max_missing_days_in_year: int = 65,
    water_year_start_month: int = 1,
) -> dict[str, Any]:
    """Compute empirical Weibull plotting positions with Jennings-Benson fit."""
    rpc, out, n_years = _fit_rpc(
        series,
        return_periods,
        'log_linear',
        is_daily_hydrograph=is_daily_hydrograph,
        max_missing_days_in_year=max_missing_days_in_year,
        water_year_start_month=water_year_start_month,
    )
    fitter = rpc.fitter
    sorted_flows, cond_probs = simple_empirical_plotting_position(
        fitter.sample, plotting_position_type='weibull'
    )
    p_pos = float(fitter.record_length) / float(fitter.total_record_length)
    probs = p_pos * cond_probs
    out.update(
        {
            'empirical_sorted_flows': [
                round(float(x), 3) for x in sorted_flows
            ],
            'empirical_exceedance_probabilities': [
                round(float(p), 6) for p in probs
            ],
            'empirical_return_periods': [
                round(float(t), 3) for t in 1.0 / probs
            ],
            'years_of_record': n_years,
            'method': 'Empirical Weibull plotting positions (log-linear fit)',
            'unit': 'm³/s',
        }
    )
    return out


def gumbel_frequency_factor(return_period_yrs: float) -> float:
    """EV1 (Gumbel) frequency factor K_T for method of moments (Chow, 1951)."""
    t = _validate_return_period_value(
        return_period_yrs, name='return_period_yrs'
    )
    return -(math.sqrt(6.0) / math.pi) * (
        EULER_GAMMA + math.log(-math.log1p(-1.0 / t))
    )


def _utc_calendar_day(raw: object) -> tuple[int, int, int] | None:
    """Parse a date, timestamp, or ISO-8601 string into UTC `(Y, M, D)`."""
    if isinstance(raw, np.datetime64):
        raw = None if np.isnat(raw) else str(np.datetime_as_string(raw, 'D'))
    dt: datetime | None = None
    if isinstance(raw, str):
        if cleaned := raw.strip():
            with contextlib.suppress(ValueError):
                dt = datetime.fromisoformat(cleaned)
    elif isinstance(raw, date) and not pd.isna(raw):
        if not isinstance(raw, datetime):
            return int(raw.year), int(raw.month), int(raw.day)
        dt = raw
    if dt is None:
        return None
    try:
        utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt
    except OverflowError:
        return None
    return int(utc_dt.year), int(utc_dt.month), int(utc_dt.day)


def _scan_annual_maxima(
    times: Iterable[object],
    values: Iterable[object],
    *,
    min_valid_days: int = 300,
) -> tuple[list[float], float, int]:
    """Single-pass scan returning `(annual_maxima, valid_sum, valid_count)`."""
    _require_min_int(min_valid_days, 'min_valid_days', 1)
    days_by_year: dict[int, set[tuple[int, int, int]]] = {}
    max_by_year: dict[int, float] = {}
    valid_sum, valid_count = 0.0, 0
    for raw_t, raw_v in zip(times, values, strict=True):
        fv = parse_finite_float(raw_v)
        if fv is None or fv < 0.0:
            continue
        day = _utc_calendar_day(raw_t)
        if day is None:
            continue
        valid_sum += fv
        valid_count += 1
        year = day[0]
        days_by_year.setdefault(year, set()).add(day)
        if fv > max_by_year.get(year, -1.0):
            max_by_year[year] = fv
    maxima = [
        max_by_year[yr]
        for yr in sorted(max_by_year)
        if len(days_by_year[yr]) >= min_valid_days
    ]
    return maxima, valid_sum, valid_count


def extract_annual_maxima(
    times: Iterable[object],
    values: Iterable[object],
    *,
    min_valid_days: int = 300,
) -> list[float]:
    """Calendar-year maxima for years with >= `min_valid_days` distinct days."""
    return _scan_annual_maxima(times, values, min_valid_days=min_valid_days)[0]


def compute_gumbel_return_periods(
    annual_maxima: Sequence[float] | np.ndarray,
    *,
    return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
    min_years: int = _MIN_GUMBEL_YEARS,
) -> dict[str, float] | None:
    """Fit EV1 by moments to annual maxima; returns `return_period_T` (m³/s)."""
    _require_min_int(min_years, 'min_years', _MIN_STD_YEARS)
    norm_rps = normalize_return_periods(return_periods)
    k_factors = [
        (format_rp_key(t), gumbel_frequency_factor(t)) for t in norm_rps
    ]
    cleaned: list[float] = []
    for raw in annual_maxima:
        fv = parse_finite_float(raw)
        if fv is None or fv < 0.0:
            raise ValueError(
                'annual_maxima must contain only finite non-negative values, '
                f'got {raw!r}.'
            )
        cleaned.append(fv)
    n = len(cleaned)
    if n < min_years:
        return None
    mean = sum(cleaned) / n
    if mean <= _MIN_GUMBEL_MEAN:
        return None
    std = math.sqrt(max(sum((x - mean) ** 2 for x in cleaned) / (n - 1), 0.0))
    if std <= _MIN_GUMBEL_STD:
        return None
    return {key: round(max(mean + k_t * std, 0.0), 2) for key, k_t in k_factors}


def _parse_return_period_items(
    rps: Mapping[str, Any] | None,
    *,
    min_period: float,
    strict_min_period: bool,
    require_positive: bool = False,
) -> list[tuple[float, float]]:
    """Extract deduplicated, period-sorted `(T, Q_T)` pairs from `rps`."""
    if not isinstance(rps, Mapping):
        return []
    by_period: dict[float, tuple[bool, float]] = {}
    for key, val in rps.items():
        skey = str(key)
        suffix = skey.removeprefix('return_period_')
        if (
            not skey.startswith('return_period_')
            or not suffix
            or suffix != suffix.strip()
        ):
            continue
        t, fv = parse_finite_float(suffix), parse_finite_float(val)
        if t is None or fv is None:
            continue
        too_small = (t <= min_period) if strict_min_period else (t < min_period)
        if too_small or (require_positive and fv <= 0.0):
            continue
        is_canonical = skey == format_rp_key(t)
        existing = by_period.get(t)
        if existing is None or (is_canonical and not existing[0]):
            by_period[t] = (is_canonical, fv)
    return [(t, fv) for t, (_, fv) in sorted(by_period.items())]


def ev1_fit_line(rps: Mapping[str, Any] | None) -> tuple[float, float] | None:
    """Least-squares EV1 line Q = a + b * K_T through known return levels."""
    pairs = _parse_return_period_items(
        rps, min_period=1.0, strict_min_period=True, require_positive=False
    )
    pts = [(gumbel_frequency_factor(t), q) for t, q in pairs]
    if len(pts) < _MIN_EV1_POINTS:
        return None
    n = len(pts)
    mean_k = sum(p[0] for p in pts) / n
    mean_q = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mean_k) ** 2 for p in pts)
    if sxx <= _EV1_MIN_DENOM:
        return None
    slope = sum((p[0] - mean_k) * (p[1] - mean_q) for p in pts) / sxx
    return None if slope <= 0.0 else (mean_q - slope * mean_k, slope)


def gumbel_quantile_from_return_periods(
    rps: Mapping[str, Any] | None, return_period_yrs: float
) -> float | None:
    """Interpolate Q_T from known return levels via the EV1 line."""
    line = ev1_fit_line(rps)
    if line is None:
        return None
    return round(
        max(
            line[0] + line[1] * gumbel_frequency_factor(return_period_yrs), 0.0
        ),
        2,
    )


def known_return_levels(
    rps: Mapping[str, Any] | None,
) -> list[tuple[float, float]]:
    """Sorted, strictly increasing `(T, Q_T)` pairs (`T >= 2 yr`, `Q_T > 0`)."""
    pts = _parse_return_period_items(
        rps,
        min_period=_MIN_KNOWN_RP_YRS,
        strict_min_period=False,
        require_positive=True,
    )
    levels: list[tuple[float, float]] = []
    for t, q in pts:
        if not levels or q > levels[-1][1]:
            levels.append((t, q))
    return levels


def estimate_return_period_years(
    value: float | None, rps: Mapping[str, Any] | None
) -> float | None:
    """Estimate the return period (years) of a flow value from return levels."""
    fv = parse_finite_float(value)
    levels = known_return_levels(rps) if fv is not None else []
    if fv is None or len(levels) < _MIN_EV1_POINTS or fv < levels[0][1]:
        return None
    ks = [(gumbel_frequency_factor(t), q) for t, q in levels]
    (k0, q0), (k1, q1) = ks[-2], ks[-1]
    for (ka, qa), (kb, qb) in itertools.pairwise(ks):
        if fv <= qb:
            (k0, q0), (k1, q1) = (ka, qa), (kb, qb)
            break
    k = k0 + (fv - q0) * (k1 - k0) / (q1 - q0)
    u = -(math.pi / math.sqrt(6.0)) * k - EULER_GAMMA
    if u > _EV1_EXTREME_U:
        return 1.0
    if u < -_EV1_EXTREME_U:
        return 1000.0
    denom = -math.expm1(-math.exp(u))
    if denom <= _EV1_MIN_DENOM:
        return 1000.0
    return round(min(max(1.0 / denom, 1.0), 1000.0), 1)


def thresholds_from_return_periods(
    rps: Mapping[str, Any] | None, source: str = ''
) -> dict[str, Any] | None:
    """Map return-period levels onto the MaaS 2/5/20/100-yr contract."""
    if not isinstance(rps, Mapping):
        return None
    parsed: dict[str, float] = {}
    for _, key, _, _, _ in _EXCEEDANCE_TIERS[1:]:
        val = parse_finite_float(rps.get(key))
        if val is None or val <= 0.0:
            return None
        parsed[key] = val
    return {
        'warning_2yr': parsed['return_period_2'],
        'danger_5yr': parsed['return_period_5'],
        'extreme_20yr': parsed['return_period_20'],
        'extreme_100yr': parsed['return_period_100'],
        'source': source,
        'unit': 'm³/s',
    }


def classify_exceedance(
    peak_flow: float | None,
    return_periods: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Classify peak-flow exceedance against model-specific return levels."""
    fpeak = parse_finite_float(peak_flow)
    valid_peak = fpeak if (fpeak is not None and fpeak >= 0.0) else None
    rps_map = return_periods if isinstance(return_periods, Mapping) else {}
    tiers_asc: list[tuple[int, float]] = []
    has_invalid_tier = False
    for rank_idx, key, _, _, _ in _EXCEEDANCE_TIERS[1:]:
        raw = rps_map.get(key)
        if raw is None:
            continue
        thr = parse_finite_float(raw)
        if thr is None or thr <= 0.0:
            has_invalid_tier = True
            break
        tiers_asc.append((rank_idx, thr))

    has_2yr = bool(tiers_asc) and tiers_asc[0][0] == 1
    non_monotonic = any(
        b <= a for (_, a), (_, b) in itertools.pairwise(tiers_asc)
    )
    if valid_peak is None or has_invalid_tier or not has_2yr or non_monotonic:
        return {
            'rank': -1,
            'label': UNASSESSED_LABEL,
            'risk_level': 'UNKNOWN',
            'return_period': 'N/A',
            'peak_flow': valid_peak,
            'threshold': None,
        }

    matched_rank, matched_threshold = 0, None
    for rank_idx, thr in reversed(tiers_asc):
        if valid_peak >= thr:
            matched_rank, matched_threshold = rank_idx, thr
            break
    rank, _, label, risk_level, rp_text = _EXCEEDANCE_TIERS[matched_rank]
    return {
        'rank': rank,
        'label': label,
        'risk_level': risk_level,
        'return_period': rp_text,
        'peak_flow': valid_peak,
        'threshold': matched_threshold,
    }


def fit_return_periods(
    series_or_peaks: pd.Series | Sequence[float] | np.ndarray,
    *,
    method: str = DEFAULT_RETURN_PERIOD_METHOD,
    return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
    min_years: int | None = None,
) -> dict[str, Any] | None:
    """Fit return periods using `'gema'`, `'weibull'`, or `'gumbel'`/`'ev1'`.

    A ``pd.Series`` indexed by a ``pd.DatetimeIndex`` is treated as a daily
    discharge hydrograph (annual maxima are extracted automatically, requiring
    at most 65 missing days per year). Do not pass pre-extracted annual maxima
    with a ``DatetimeIndex``; pass an integer-indexed ``pd.Series`` or plain
    sequence/array instead, or call ``compute_return_periods`` /
    ``compute_gumbel_return_periods`` directly (for timestamped annual peaks,
    ``extract_annual_maxima`` / ``summarize_reanalysis_return_periods`` accept
    ``min_valid_days=1``).

    Args:
        series_or_peaks: Daily discharge ``pd.Series`` (``DatetimeIndex``) or
            pre-extracted annual peak series/sequence/array in ``m³/s``.
        method: Estimator name (``'gema'``, ``'weibull'``, ``'gumbel'``, or
            ``'ev1'``).
        return_periods: Return periods in years (``> 1``) to evaluate.
        min_years: Optional minimum qualifying years (defaults to the
            estimator's minimum when omitted).

    Returns:
        Dictionary of ``return_period_<T>`` thresholds and summary metadata, or
        ``None`` when ``method`` is ``'gumbel'``/``'ev1'`` and fewer than
        ``min_years`` qualify (or annual peaks are degenerate).

    Raises:
        ValueError: If ``method``, ``return_periods``, or ``min_years`` is
            invalid, or if non-finite/negative/boolean values are supplied.
        NotEnoughDataError: If ``method`` is ``'gema'`` or ``'weibull'`` and
            fewer than ``min_years`` qualify.
        DuplicateIndexError: If ``series_or_peaks`` has duplicate timestamps.
        InvalidFlowValueError: If ``series_or_peaks`` contains invalid flows.
    """
    method_key = normalize_return_period_method(method)
    norm_rps = normalize_return_periods(return_periods)
    eff_min = (
        _require_min_int(min_years, 'min_years', _MIN_STD_YEARS)
        if min_years is not None
        else None
    )
    is_hydro = isinstance(series_or_peaks, pd.Series) and isinstance(
        series_or_peaks.index, pd.DatetimeIndex
    )
    peaks = _to_peaks_series(series_or_peaks, is_daily_hydrograph=is_hydro)
    vals = _validate_peaks_series_strict(peaks)

    if method_key == 'gumbel':
        rps = compute_gumbel_return_periods(
            vals,
            return_periods=norm_rps,
            min_years=_MIN_GUMBEL_YEARS if eff_min is None else eff_min,
        )
        if rps is None:
            return None
        return {
            **rps,
            'years_of_record': len(peaks),
            'method': 'EV1 (Gumbel, method of moments)',
            'unit': 'm³/s',
        }

    if eff_min is not None and len(peaks) < eff_min:
        raise NotEnoughDataError(
            f'Need at least {eff_min} years of annual peaks; got {len(peaks)}.'
        )
    if method_key == 'gema':
        return compute_return_periods(peaks, return_periods=norm_rps)
    return compute_empirical_weibull_return_periods(
        peaks, return_periods=norm_rps
    )


def summarize_reanalysis_return_periods(  # noqa: PLR0913
    times: Iterable[object],
    values: Iterable[object],
    *,
    method: str = DEFAULT_RETURN_PERIOD_METHOD,
    return_periods: Iterable[float] = CANONICAL_RETURN_PERIODS,
    min_years: int = _MIN_GUMBEL_YEARS,
    min_valid_days: int = 300,
    source_label: str = '',
    period_label: str = '',
) -> dict[str, Any] | None:
    """Extract annual maxima from reanalysis records and fit return levels."""
    method_key = normalize_return_period_method(method)
    _require_min_int(min_years, 'min_years', _MIN_STD_YEARS)
    norm_rps = normalize_return_periods(return_periods)
    maxima, valid_sum, valid_count = _scan_annual_maxima(
        times, values, min_valid_days=min_valid_days
    )
    if len(maxima) < min_years:
        return None
    try:
        fitted = fit_return_periods(
            maxima,
            method=method_key,
            return_periods=norm_rps,
            min_years=min_years,
        )
    except (NotEnoughDataError, DistributionParameterError, ValueError):
        return None
    if fitted is None:
        return None

    summary: dict[str, Any] = {
        **{
            k: v
            for k, v in fitted.items()
            if str(k).startswith('return_period_')
        },
        'method': fitted.get('method', method_key),
        'years_of_record': len(maxima),
        'mean_flow': round(valid_sum / valid_count, 3) if valid_count else None,
        'source': source_label,
        'period': period_label,
        'unit': 'm³/s',
    }
    for key in ('pilf_count', 'pilf_threshold'):
        if key in fitted:
            summary[key] = fitted[key]
    return summary


__all__ = [
    'CANONICAL_RETURN_PERIODS',
    'EULER_GAMMA',
    'UNASSESSED_LABEL',
    'VALID_RETURN_PERIOD_METHODS',
    'classify_exceedance',
    'compute_empirical_weibull_return_periods',
    'compute_gumbel_return_periods',
    'compute_return_periods',
    'estimate_return_period_years',
    'ev1_fit_line',
    'extract_annual_maxima',
    'fit_return_periods',
    'format_rp_key',
    'gumbel_frequency_factor',
    'gumbel_quantile_from_return_periods',
    'known_return_levels',
    'normalize_return_period_method',
    'normalize_return_periods',
    'summarize_reanalysis_return_periods',
    'thresholds_from_return_periods',
]
