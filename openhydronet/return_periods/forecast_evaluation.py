# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Return-period flood event detection evaluation utilities.

Provides upward threshold-crossing event extraction and distribution-matched
precision, recall, F1, and exceedance-weighted expected score evaluation across
forecast lead times using USGS Bulletin 17C (GEMA) and Log-Pearson Type III
return-period discharge quantiles.

By default, ``evaluate_forecast_return_periods`` enforces strict causal
windowing per lead time ``L >= 1``: a lead-``L`` forecast issued on day
``t_sim - L`` must strictly precede an observed flood starting on day ``t_obs``
(``t_sim - L <= t_obs - 1``), bounding the late-forecast offset to
``c = min(window_days, max(0, L - 1))`` while allowing full early warning up to
``window_days``.
"""

import functools
import logging
from collections.abc import Mapping, Sequence
from types import MappingProxyType

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from openhydronet.return_periods import (
    _validation,
    exceptions,
    return_period_calculator,
)

LOGGER = logging.getLogger(__name__)

RETURN_PERIODS: tuple[float, ...] = (1.01, 2.0, 5.0, 10.0, 20.0)
EXCEEDANCE_WEIGHTS: Mapping[float, float] = MappingProxyType(
    {
        1.01: 1.0,
        2.0: 0.5,
        5.0: 0.2,
        10.0: 0.1,
        20.0: 0.05,
    }
)
_EXCEEDANCE_WEIGHTS_ARR: NDArray[np.float64] = np.array(
    [EXCEEDANCE_WEIGHTS[rp] for rp in RETURN_PERIODS], dtype=float
)
_EXCEEDANCE_WEIGHTS_ARR.setflags(write=False)
PRIMARY_WINDOW_DAYS: int = 2
_EXPECTED_2D_NDIM: int = 2
_DEFAULT_MAX_LEADS: int = 7


def _validate_dates_index(dates: pd.DatetimeIndex) -> None:
    """Validate that ``dates`` is a ``pd.DatetimeIndex`` without ``NaT``."""
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError('dates must be a pandas.DatetimeIndex.')
    if dates.isna().any():
        raise ValueError('dates cannot contain NaT timestamps.')


def _causal_late_window(
    window_days: int,
    lead_day: int,
    *,
    causal: bool,
) -> int:
    """Return allowed late-forecast tolerance for a ``lead_day`` forecast.

    Under strict causality (``causal=True``), a lead-``L`` forecast for valid
    day ``t_sim`` is issued on day ``t_sim - L`` and must strictly precede an
    observed flood on day ``t_obs`` (``t_sim - L <= t_obs - 1``), which caps
    the late offset at ``min(window_days, max(0, L - 1))``.
    """
    if not causal:
        return window_days
    return min(window_days, max(0, lead_day - 1))


def get_up_crossing_indices(
    series: ArrayLike,
    threshold: float,
) -> NDArray[np.intp]:
    """Return indices where ``series`` crosses upward across ``threshold``.

    Index ``0`` is counted as an upward crossing if ``series[0] >= threshold``.
    For any index ``i >= 1``, both ``series[i]`` and ``series[i - 1]`` must be
    finite with ``series[i - 1] < threshold`` and ``series[i] >= threshold``.
    Interior ``NaN`` or ``±inf`` gaps do not act as below-threshold values and
    therefore do not split a single flood exceedance into multiple crossings.

    Args:
        series: 1D array-like of daily streamflow values.
        threshold: Return-period discharge threshold.

    Returns:
        1D integer NumPy array of upward-crossing event indices.

    Raises:
        ValueError: If ``series`` is not 1D.
    """
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f'series must be a 1D array; got shape {arr.shape}.')
    if not np.isfinite(threshold) or arr.size == 0:
        return np.empty(0, dtype=np.intp)
    valid = np.isfinite(arr)
    exceed = valid & (arr >= threshold)
    below = valid & (arr < threshold)
    up_cross = np.empty(len(arr), dtype=bool)
    up_cross[0] = exceed[0]
    up_cross[1:] = exceed[1:] & below[:-1]
    return np.flatnonzero(up_cross)


def _check_events_in_window(  # noqa: PLR0913 - flat explicit internal kwargs
    event_indices: NDArray[np.intp],
    ref_finite: NDArray[np.bool_],
    ref_hits: NDArray[np.bool_],
    window: tuple[int, int],
    *,
    discard_non_finite: bool,
    boundary_ambiguous: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Evaluate in ``O(N)`` whether each event matches ``ref_hits``.

    Checks whether any finite entry in ``[idx - window_before,
    idx + window_after]`` satisfies ``ref_hits`` using prefix sums. When
    ``boundary_ambiguous`` is provided, events whose left boundary ``lo`` is
    flagged (e.g. an observed exceedance at ``lo > 0`` preceded by a non-finite
    day ``lo - 1`` in onset mode) are marked non-evaluable.
    """
    if event_indices.size == 0 or ref_finite.size == 0:
        return np.empty(0, dtype=bool)

    window_before, window_after = window
    num_steps = len(ref_finite)
    # Clamp window widths to num_steps so extreme integers (e.g. 2**63 - 1)
    # cannot overflow signed int64 index arithmetic.
    w_before = min(int(window_before), num_steps)
    w_after = min(int(window_after), num_steps)
    exceed = ref_finite & ref_hits

    p_fin = np.empty(num_steps + 1, dtype=np.int64)
    p_fin[0] = 0
    np.cumsum(ref_finite, out=p_fin[1:])

    p_exc = np.empty(num_steps + 1, dtype=np.int64)
    p_exc[0] = 0
    np.cumsum(exceed, out=p_exc[1:])

    lo = np.maximum(0, event_indices - w_before)
    hi = np.minimum(num_steps, event_indices + w_after + 1)
    fin_counts = p_fin[hi] - p_fin[lo]
    evaluable = (
        fin_counts == (hi - lo) if discard_non_finite else fin_counts > 0
    )
    if boundary_ambiguous is not None:
        evaluable &= (~boundary_ambiguous[lo]) | ((p_exc[hi] - p_exc[lo]) > 0)

    return (p_exc[hi[evaluable]] - p_exc[lo[evaluable]]) > 0


def _filter_pre_onset_sim_events(
    raw_sim_events: NDArray[np.intp],
    obs_arr: NDArray[np.float64],
    obs_thresh: float,
    lead_day: int,
) -> tuple[NDArray[np.intp], int]:
    """Drop simulated crossings whose issue day is already flooding or NaN.

    Returns ``(kept_events, n_active_flood_excluded)``. A crossing at ``t_sim``
    is excluded from precision (neither hit nor false alarm) when
    ``obs_arr[t_sim - lead_day] >= obs_thresh`` (already flooding at issue
    time) or is non-finite (flood state unknown at issue time). When the issue
    day precedes the start of the record (``t_sim - lead_day < 0``), the
    crossing is excluded if ``obs_arr[0]`` is already ``>= obs_thresh`` or
    non-finite, and kept when ``obs_arr[0]`` is finite and below
    ``obs_thresh``.
    """
    num_steps = len(obs_arr)
    if raw_sim_events.size == 0 or num_steps == 0:
        return raw_sim_events[:0], 0
    # Clamp lead_day to num_steps so extreme Python ints (e.g. 2**63) cannot
    # overflow signed int64 subtraction.
    clamped_lead = min(int(lead_day), num_steps)
    in_bounds = raw_sim_events >= clamped_lead
    keep = np.ones(raw_sim_events.size, dtype=bool)
    n_active = 0
    if np.any(in_bounds):
        issue_vals = obs_arr[raw_sim_events[in_bounds] - clamped_lead]
        finite_issue = np.isfinite(issue_vals)
        active_issue = finite_issue & (issue_vals >= obs_thresh)
        n_active += int(np.sum(active_issue))
        keep[in_bounds] = finite_issue & (~active_issue)
    if np.any(~in_bounds):
        first_val = obs_arr[0]
        if not np.isfinite(first_val):
            keep[~in_bounds] = False
        elif first_val >= obs_thresh:
            keep[~in_bounds] = False
            n_active += int(np.sum(~in_bounds))
    return raw_sim_events[keep], n_active


def compute_precision_recall_f1_single_rp(  # noqa: PLR0913 - flat explicit kwargs
    obs: ArrayLike,
    sim: ArrayLike,
    obs_thresh: float,
    sim_thresh: float,
    window_days: int = PRIMARY_WINDOW_DAYS,
    *,
    late_window_days: int | None = None,
    lead_day: int | None = None,
) -> tuple[float, float, float, int, int]:
    """Compute precision, recall, F1, ``n_obs``, and ``n_sim`` for one RP.

    Uses distribution-matched evaluation: each observed up-crossing at
    ``t_obs`` matches if ``sim`` exceeds ``sim_thresh`` within
    ``[t_obs - window_days, t_obs + late_days]``. When ``lead_day`` is
    supplied (strict causal onset mode, used when ``causal=True``), simulated
    up-crossings whose forecast issue day ``t_sim - lead_day`` falls while
    ``obs`` is already at or above ``obs_thresh`` (or non-finite) are excluded
    from precision (neither hit nor false alarm — missed onsets are still
    penalized in recall and F1), and remaining pre-onset crossings must match
    an observed **onset** (up-crossing) within
    ``[t_sim - late_days, t_sim + window_days]``. When ``lead_day is None``,
    precision uses symmetric crossing-vs-exceedance matching (Nearing et al.,
    2024).

    Non-finite or non-positive thresholds (``<= 0.0``, e.g. from zero-flow
    point mass on intermittent rivers) are treated as undefined and return
    ``(nan, nan, nan, 0, 0)``. When ``n_obs > 0``, ``n_sim == 0``, and
    ``recall == 0.0`` with zero ``NaN``-discarded simulated crossings,
    ``f1 = 0.0``; if ``recall > 0.0`` or simulated crossings were dropped due
    to missing observations, ``f1 = nan``.

    Args:
        obs: 1D array-like of observed daily streamflow.
        sim: 1D array-like of simulated daily streamflow aligned with ``obs``.
        obs_thresh: Positive return-period discharge threshold for ``obs``.
        sim_thresh: Positive return-period discharge threshold for ``sim``.
        window_days: Early-warning tolerance in days (``>= 0``). Also sets the
            late-forecast tolerance when both ``late_window_days`` and
            ``lead_day`` are ``None``.
        late_window_days: Optional late-forecast tolerance in days (``>= 0``).
            When omitted, defaults to ``min(window_days, max(0, lead_day - 1))``
            if ``lead_day`` is set (strict causality), or ``window_days``
            otherwise (symmetric matching).
        lead_day: Optional 1-based forecast lead day (``>= 1``). When set,
            excludes simulated crossings issued during an already-active
            observed flood, matches remaining crossings strictly against
            observed up-crossing onsets, and defaults ``late_window_days`` to
            the strict causal bound ``min(window_days, lead_day - 1)``.

    Returns:
        Tuple ``(precision, recall, f1, n_obs, n_sim)`` where ``n_obs`` and
        ``n_sim`` are the counts of evaluable observed and simulated events.

    Raises:
        ValueError: If ``obs`` and ``sim`` do not have the same 1D length,
            either window bound is negative, or ``lead_day < 1``.
    """
    obs_arr = np.asarray(obs, dtype=np.float64)
    sim_arr = np.asarray(sim, dtype=np.float64)
    if obs_arr.ndim != 1 or sim_arr.ndim != 1 or len(obs_arr) != len(sim_arr):
        raise ValueError(
            'obs and sim must be 1D arrays of equal length; got shapes '
            f'{obs_arr.shape} and {sim_arr.shape}.'
        )
    w_days = _validation.require_int(window_days, 'window_days', min_val=0)
    resolved_lead = (
        None
        if lead_day is None
        else _validation.require_int(lead_day, 'lead_day', min_val=1)
    )
    if late_window_days is None:
        late_days = (
            w_days
            if resolved_lead is None
            else _causal_late_window(w_days, resolved_lead, causal=True)
        )
    else:
        late_days = _validation.require_int(
            late_window_days, 'late_window_days', min_val=0
        )

    if (
        not np.isfinite(obs_thresh)
        or obs_thresh <= 0.0
        or not np.isfinite(sim_thresh)
        or sim_thresh <= 0.0
    ):
        return np.nan, np.nan, np.nan, 0, 0

    raw_obs_events = get_up_crossing_indices(obs_arr, obs_thresh)
    raw_sim_events = get_up_crossing_indices(sim_arr, sim_thresh)
    n_active_excluded = 0
    obs_finite = np.isfinite(obs_arr)
    sim_finite = np.isfinite(sim_arr)
    ambiguous_onset: NDArray[np.bool_] | None = None
    if resolved_lead is not None:
        eval_sim_events, n_active_excluded = _filter_pre_onset_sim_events(
            raw_sim_events, obs_arr, obs_thresh, resolved_lead
        )
        obs_hit_mask = np.zeros(len(obs_arr), dtype=bool)
        obs_hit_mask[raw_obs_events] = True
        ambiguous_onset = np.zeros(len(obs_arr), dtype=bool)
        ambiguous_onset[1:] = (
            obs_finite[1:] & (obs_arr[1:] >= obs_thresh) & (~obs_finite[:-1])
        )
    else:
        eval_sim_events = raw_sim_events
        obs_hit_mask = obs_finite & (obs_arr >= obs_thresh)
    prec_hits = _check_events_in_window(
        eval_sim_events,
        obs_finite,
        obs_hit_mask,
        window=(late_days, w_days),
        discard_non_finite=True,
        boundary_ambiguous=ambiguous_onset,
    )
    rec_hits = _check_events_in_window(
        raw_obs_events,
        sim_finite,
        sim_finite & (sim_arr >= sim_thresh),
        window=(w_days, late_days),
        discard_non_finite=False,
    )
    n_obs = len(rec_hits)
    n_sim = len(prec_hits)
    n_nan_discarded = len(raw_sim_events) - n_active_excluded - n_sim

    precision = float(np.mean(prec_hits)) if n_sim > 0 else np.nan
    recall = float(np.mean(rec_hits)) if n_obs > 0 else np.nan

    if n_obs == 0:
        f1 = np.nan
    elif n_sim == 0:
        f1 = 0.0 if (n_nan_discarded == 0 and recall == 0.0) else np.nan
    elif precision + recall > 0.0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1, n_obs, n_sim


def compute_series_return_period_thresholds(  # noqa: PLR0913 - flat explicit kwargs
    values: ArrayLike,
    dates: pd.DatetimeIndex,
    fitter: str = 'gema',
    return_periods: Sequence[float] | None = None,
    *,
    max_missing_days_in_year: int = 100,
    water_year_start_month: int = 1,
) -> dict[float, float]:
    """Fit return-period discharge thresholds for a daily streamflow series.

    Validates input shapes, finiteness, non-negativity, ``return_periods``, and
    ``fitter`` upfront. When the extracted annual maximum series has fewer than
    5 positive peaks or yields a degenerate distribution fit (zero variance or
    non-convergence), logs a warning and returns ``np.nan`` for each requested
    return period.

    Args:
        values: 1D array-like of daily streamflow values (``>= 0``).
        dates: ``pd.DatetimeIndex`` of equal length corresponding to ``values``.
        fitter: Distribution fitter name (``'gema'``, ``'simple_lp3'``, or
            ``'log_linear'``).
        return_periods: Sequence of return periods in years (finite and
            ``> 1``). Defaults to ``RETURN_PERIODS``.
        max_missing_days_in_year: Maximum missing calendar days allowed per
            year (default ``100``).
        water_year_start_month: Starting month (1-12) of the hydrological year
            (default ``1`` for calendar year; ``10`` for Oct-Sep water year).

    Returns:
        Dictionary mapping each return period ``rp`` to its fitted discharge
        quantile (``float``, or ``np.nan`` when the fit is degenerate).

    Raises:
        TypeError: If ``dates`` is not a ``pd.DatetimeIndex``.
        ValueError: If ``values`` and ``dates`` differ in length, ``fitter`` is
            unknown, ``return_periods`` contains invalid values, or year
            extraction options are out of range.
        InvalidFlowValueError: If ``values`` contains negative or infinite
            flows.
    """
    _validate_dates_index(dates)
    target_rps = (
        list(RETURN_PERIODS)
        if return_periods is None
        else [float(rp) for rp in return_periods]
    )
    _validation.validate_return_periods(target_rps, name='return_periods')

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != len(dates):
        raise ValueError(
            f'values must be a 1D array matching len(dates)={len(dates)}; '
            f'got shape {arr.shape}.'
        )

    hydrograph = pd.Series(arr, index=dates, dtype=np.float64)
    try:
        calc = return_period_calculator.ReturnPeriodCalculator(
            hydrograph_series=hydrograph,
            fitter=fitter,
            max_missing_days_in_year=max_missing_days_in_year,
            water_year_start_month=water_year_start_month,
        )
        q_vals = calc.flow_values_from_return_periods(target_rps)
    except (
        exceptions.DistributionParameterError,
        exceptions.NotEnoughDataError,
    ) as exc:
        LOGGER.warning(
            'Degenerate return-period fit for fitter %r (%s); '
            'returning NaN thresholds.',
            fitter,
            exc,
        )
        return dict.fromkeys(target_rps, np.nan)
    return {
        rp: float(q_val) for rp, q_val in zip(target_rps, q_vals, strict=True)
    }


def _weighted_summary(values: Sequence[float]) -> tuple[float, float]:
    """Return ``(weighted_sum, normalized_weighted_mean)`` over finite RPs."""
    vals = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(vals)
    wt_sum = float(_EXCEEDANCE_WEIGHTS_ARR[mask].sum())
    if wt_sum <= 0.0:
        return np.nan, np.nan
    weighted_sum = float(np.dot(_EXCEEDANCE_WEIGHTS_ARR[mask], vals[mask]))
    return weighted_sum, weighted_sum / wt_sum


def _validate_threshold_mapping(
    thresholds: Mapping[float, float],
    name: str,
) -> None:
    """Validate that a caller threshold mapping covers ``RETURN_PERIODS``."""
    missing = [rp for rp in RETURN_PERIODS if rp not in thresholds]
    if missing:
        raise ValueError(
            f'{name} is missing required return period keys: {missing} '
            f'(expected all of {list(RETURN_PERIODS)}).'
        )


def _score_rp_metrics(  # noqa: PLR0913 - flat explicit internal kwargs
    obs_lead: NDArray[np.float64],
    sim_lead: NDArray[np.float64],
    obs_thresholds: Mapping[float, float],
    sim_thresholds: Mapping[float, float],
    *,
    window_days: int,
    late_days: int,
    lead_day: int | None = None,
    suffixes: tuple[str, ...],
    include_precision: bool = True,
    include_primary_counts: bool = False,
) -> dict[str, float | int]:
    """Compute per-RP and exceedance-weighted metrics for one scoring pass."""
    out: dict[str, float | int] = {}
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []

    for rp in RETURN_PERIODS:
        prec, rec, f1_val, n_obs, n_sim = compute_precision_recall_f1_single_rp(
            obs_lead,
            sim_lead,
            obs_thresholds[rp],
            sim_thresholds[rp],
            window_days=window_days,
            late_window_days=late_days,
            lead_day=lead_day,
        )
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1_val)
        if include_primary_counts:
            out[f'RP{rp:g}_NObs'] = n_obs
            out[f'RP{rp:g}_NSim'] = n_sim
            out[f'SimThresh_RP{rp:g}'] = sim_thresholds[rp]
        for sfx in suffixes:
            if include_precision:
                out[f'RP{rp:g}_Precision{sfx}'] = prec
            out[f'RP{rp:g}_Recall{sfx}'] = rec
            out[f'RP{rp:g}_F1{sfx}'] = f1_val

    exp_rec_val, exp_rec_norm = _weighted_summary(recs)
    _, exp_f1_norm = _weighted_summary(f1s)
    _, exp_prec_norm = _weighted_summary(precs)
    for sfx in suffixes:
        out[f'RP_ExpRecall{sfx}'] = exp_rec_val
        out[f'RP_ExpRecallNorm{sfx}'] = exp_rec_norm
        if include_precision:
            out[f'RP_ExpPrecisionNorm{sfx}'] = exp_prec_norm
        out[f'RP_ExpF1Norm{sfx}'] = exp_f1_norm
    return out


def _validate_eval_inputs(
    obs_2d: ArrayLike,
    sim_2d: ArrayLike,
    dates: pd.DatetimeIndex,
    lead_indices: Sequence[int] | None,
    windows: Sequence[int] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int], list[int]]:
    """Validate 2D arrays, valid-date index, lead indices, and windows."""
    _validate_dates_index(dates)
    obs_arr = np.asarray(obs_2d, dtype=np.float64)
    sim_arr = np.asarray(sim_2d, dtype=np.float64)
    if (
        obs_arr.ndim != _EXPECTED_2D_NDIM
        or sim_arr.ndim != _EXPECTED_2D_NDIM
        or obs_arr.shape != sim_arr.shape
        or obs_arr.shape[0] < 1
        or obs_arr.shape[0] != len(dates)
        or obs_arr.shape[1] < 1
    ):
        raise ValueError(
            'obs_2d and sim_2d must be non-empty 2D arrays of identical shape '
            f'with rows == len(dates)={len(dates)} and >= 1 lead column; '
            f'got {obs_arr.shape} and {sim_arr.shape}.'
        )
    num_leads = obs_arr.shape[1]
    resolved_leads = (
        list(range(min(_DEFAULT_MAX_LEADS, num_leads)))
        if lead_indices is None
        else [
            _validation.require_int(idx, 'lead_indices', min_val=0)
            for idx in lead_indices
        ]
    )
    if any(idx >= num_leads for idx in resolved_leads):
        raise ValueError(
            f'lead_indices {resolved_leads} out of bounds for {num_leads} '
            'columns.'
        )
    resolved_windows = (
        [0, PRIMARY_WINDOW_DAYS]
        if windows is None
        else [
            _validation.require_int(win, 'windows', min_val=0)
            for win in windows
        ]
    )
    return obs_arr, sim_arr, resolved_leads, resolved_windows


def evaluate_forecast_return_periods(  # noqa: PLR0913 - flat explicit public kwargs
    obs_2d: ArrayLike,
    sim_2d: ArrayLike,
    dates: pd.DatetimeIndex,
    *,
    obs_thresholds_gema: Mapping[float, float] | None = None,
    obs_thresholds_lp3: Mapping[float, float] | None = None,
    lead_indices: Sequence[int] | None = None,
    windows: Sequence[int] | None = None,
    causal: bool = True,
    compute_lp3_lead0: bool = False,
    max_missing_days_in_year: int = 100,
    water_year_start_month: int = 1,
) -> dict[str, float | int]:
    """Evaluate distribution-matched flood event detection across lead times.

    Both ``obs_2d`` and ``sim_2d`` must be 2D arrays of shape
    ``(N_dates, N_leads)`` aligned on **valid (target) dates** ``dates``
    (``len(dates) == N_dates``) — not ``BaseTester``'s issue-date coordinate
    ``D``. When adapting OpenHydroNet ``tester.py`` ``(date, time_step)``
    outputs, slice ``time_step >= 1`` (matching shape) and align each 1-based
    ``time_step`` ``L`` (0-based column ``k = L - 1``) to valid date
    ``D + L - 1``; each lead column may have its own missing-value mask.
    0-based column ``k`` corresponds to 1-based forecast lead day
    ``L = k + 1`` (reported under ``*_lead{L}``). Simulated
    alarms are evaluated against return-period thresholds fitted independently
    to each simulated lead column (distribution-matched evaluation).

    When ``causal=True`` (default), strict causal windowing bounds the allowed
    late-forecast tolerance to ``c = min(window_days, max(0, L - 1))`` so a
    lead-``L`` forecast issued on day ``t_sim - L`` must strictly precede an
    observed flood on day ``t_obs``.

    Exceedance-weighted summaries combine the 5 return periods in
    ``RETURN_PERIODS = (1.01, 2, 5, 10, 20)`` using ``EXCEEDANCE_WEIGHTS =
    {1.01: 1.0, 2.0: 0.5, 5.0: 0.2, 10.0: 0.1, 20.0: 0.05}``. Normalized
    summaries (``*Norm``) divide by the sum of weights over return periods
    whose metric is finite; unnormalized ``RP_ExpRecall`` omits that division.

    Returned key schema:
        - ``ObsThresh_RP{rp}``: Observed GEMA threshold for each ``rp``.
        - ``RP{rp}_{Precision|Recall|F1}[_w{W}]_lead{L}`` and
          ``RP_Exp{Recall|RecallNorm|PrecisionNorm|F1Norm}[_w{W}]_lead{L}``:
          Per-lead, per-window metrics. The primary window ``W = 2`` omits
          ``_w2`` (e.g., ``RP_ExpF1Norm_lead3``); all other windows include
          ``_w{W}`` (e.g., ``RP_ExpF1Norm_w0_lead3``).
        - Bare aliases (``RP{rp}_{Precision|Recall|F1}``, ``RP_Exp*``), event
          counts (``RP{rp}_NObs``, ``RP{rp}_NSim``), and ``SimThresh_RP{rp}``:
          Emitted when both ``0 in lead_indices`` (lead 1) and ``2 in windows``.
        - ``RP{rp}_{Recall|F1}_lp3`` and
          ``RP_Exp{Recall|RecallNorm|F1Norm}_lp3``: Emitted on ``lead_idx == 0``
          (window ``2``) when ``compute_lp3_lead0=True``.

    Args:
        obs_2d: 2D array-like of observed daily streamflow
            ``(N_dates, N_leads)`` indexed by valid date.
        sim_2d: 2D array-like of simulated daily streamflow
            ``(N_dates, N_leads)`` indexed by valid date.
        dates: ``pd.DatetimeIndex`` of valid (target) dates of length
            ``N_dates`` indexing axis 0.
        obs_thresholds_gema: Optional precomputed observed GEMA thresholds for
            all ``RETURN_PERIODS``. When omitted, fitted on the first column in
            ``lead_indices`` that contains finite observations.
        obs_thresholds_lp3: Optional precomputed observed ``simple_lp3``
            thresholds (used when ``compute_lp3_lead0=True``).
        lead_indices: 0-based lead columns to evaluate (defaults to
            ``range(min(7, N_leads))``; column ``k`` maps to ``_lead{k + 1}``).
        windows: Early-warning tolerances in days (defaults to ``(0, 2)``).
        causal: Whether to enforce strict causal late-window bounds
            ``min(window_days, lead_day - 1)`` (default ``True``). Set to
            ``False`` for symmetric ``±window_days`` matching (as in Nearing
            et al., 2024).
        compute_lp3_lead0: Whether to additionally compute ``simple_lp3``
            recall/F1 metrics on ``lead_idx == 0`` (lead 1, window 2; default
            ``False``). Requires ``0`` to be included in ``lead_indices``.
        max_missing_days_in_year: Maximum missing days per year for annual
            maximum extraction (default ``100``).
        water_year_start_month: Starting month (1-12) of the hydrological year
            (default ``1`` for calendar year; ``10`` for Oct-Sep water year).

    Returns:
        Dictionary mapping metric, threshold, and count names to their
        ``float`` or ``int`` values.

    Raises:
        TypeError: If ``dates`` is not a ``pd.DatetimeIndex``.
        ValueError: If array shapes, ``dates`` (``NaT``), ``lead_indices``,
            ``windows``, ``compute_lp3_lead0``, or caller-supplied threshold
            mappings are invalid.
        InvalidFlowValueError: If observed or simulated flows contain negative
            or infinite values.
    """
    obs_arr, sim_arr, resolved_leads, resolved_windows = _validate_eval_inputs(
        obs_2d, sim_2d, dates, lead_indices, windows
    )

    if compute_lp3_lead0 and 0 not in resolved_leads:
        raise ValueError(
            'compute_lp3_lead0=True requires lead index 0 to be included in '
            f'lead_indices; got {resolved_leads}.'
        )
    if obs_thresholds_lp3 is not None:
        _validate_threshold_mapping(obs_thresholds_lp3, 'obs_thresholds_lp3')

    fit_thresholds = functools.partial(
        compute_series_return_period_thresholds,
        dates=dates,
        max_missing_days_in_year=max_missing_days_in_year,
        water_year_start_month=water_year_start_month,
    )

    selected_obs = obs_arr[:, resolved_leads]
    if np.any(np.isinf(selected_obs) | (selected_obs < 0.0)):
        raise exceptions.InvalidFlowValueError(
            'obs_2d cannot contain negative or infinite flow values.'
        )

    if obs_thresholds_gema is None:
        if not resolved_leads:
            obs_thresholds_gema = dict.fromkeys(RETURN_PERIODS, np.nan)
        else:
            ref_lead = next(
                (
                    idx
                    for idx in resolved_leads
                    if np.any(np.isfinite(obs_arr[:, idx]))
                ),
                resolved_leads[0],
            )
            obs_thresholds_gema = fit_thresholds(
                obs_arr[:, ref_lead], fitter='gema'
            )
    else:
        _validate_threshold_mapping(obs_thresholds_gema, 'obs_thresholds_gema')

    out: dict[str, float | int] = {
        f'ObsThresh_RP{rp:g}': obs_thresholds_gema[rp] for rp in RETURN_PERIODS
    }

    for lead_idx in resolved_leads:
        obs_lead = obs_arr[:, lead_idx]
        sim_lead = sim_arr[:, lead_idx]
        sim_thresholds_gema = fit_thresholds(sim_lead, fitter='gema')
        lead_day = lead_idx + 1

        for window_days in resolved_windows:
            win_sfx = (
                '' if window_days == PRIMARY_WINDOW_DAYS else f'_w{window_days}'
            )
            lead_sfx = f'{win_sfx}_lead{lead_day}'
            is_primary_lead0 = (
                lead_idx == 0 and window_days == PRIMARY_WINDOW_DAYS
            )
            out.update(
                _score_rp_metrics(
                    obs_lead,
                    sim_lead,
                    obs_thresholds_gema,
                    sim_thresholds_gema,
                    window_days=window_days,
                    late_days=_causal_late_window(
                        window_days, lead_day, causal=causal
                    ),
                    lead_day=lead_day if causal else None,
                    suffixes=('', lead_sfx)
                    if is_primary_lead0
                    else (lead_sfx,),
                    include_precision=True,
                    include_primary_counts=is_primary_lead0,
                )
            )

        if lead_idx == 0 and compute_lp3_lead0:
            obs_lp3 = (
                fit_thresholds(obs_lead, fitter='simple_lp3')
                if obs_thresholds_lp3 is None
                else obs_thresholds_lp3
            )
            sim_lp3 = fit_thresholds(sim_lead, fitter='simple_lp3')
            out.update(
                _score_rp_metrics(
                    obs_lead,
                    sim_lead,
                    obs_lp3,
                    sim_lp3,
                    window_days=PRIMARY_WINDOW_DAYS,
                    late_days=_causal_late_window(
                        PRIMARY_WINDOW_DAYS, lead_day=1, causal=causal
                    ),
                    lead_day=1 if causal else None,
                    suffixes=('_lp3',),
                    include_precision=False,
                    include_primary_counts=False,
                )
            )

    return out
