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

"""Unit tests for return-period forecast evaluation utilities."""

import itertools
from collections.abc import Mapping

import numpy as np
import pandas as pd
import pytest

from openhydronet.return_periods import (
    EXCEEDANCE_WEIGHTS,
    PRIMARY_WINDOW_DAYS,
    RETURN_PERIODS,
    DistributionParameterError,
    GEMAFitter,
    InvalidFlowValueError,
    ReturnPeriodCalculator,
    compute_precision_recall_f1_single_rp,
    compute_series_return_period_thresholds,
    evaluate_forecast_return_periods,
    get_up_crossing_indices,
)
from openhydronet.return_periods import forecast_evaluation as fe

_DATES_12Y = pd.date_range('2000-01-01', '2011-12-31', freq='1D')


def _series_with_peaks(
    length: int,
    peaks: Mapping[int, float],
) -> np.ndarray:
    """Create a 1D baseline-zero array with specified index overrides."""
    arr = np.zeros(length, dtype=np.float64)
    for idx, val in peaks.items():
        arr[idx] = val
    return arr


@pytest.mark.unit
@pytest.mark.parametrize(
    ('series', 'threshold', 'expected'),
    [
        ([1.0, 5.0, 6.0, 2.0, 5.5, np.nan, 7.0], 5.0, [1, 4]),
        ([6.0, 7.0, 1.0, 5.0], 5.0, [0, 3]),
        ([1.0, np.inf, 6.0, -np.inf, 6.0, 1.0, 6.0], 5.0, [6]),
        ([np.inf, 1.0], 5.0, []),
        ([1.0, 5.0, 6.0], np.nan, []),
        ([], 5.0, []),
    ],
)
def test_get_up_crossing_indices_handles_edges_nans_and_infs(
    series: list[float],
    threshold: float,
    expected: list[int],
) -> None:
    """Verify upward crossings require a finite below-threshold predecessor."""
    crossings = get_up_crossing_indices(
        np.array(series, dtype=float), threshold
    )
    np.testing.assert_array_equal(crossings, np.array(expected, dtype=int))


@pytest.mark.unit
def test_get_up_crossing_indices_rejects_non_1d() -> None:
    """Verify non-1D inputs raise ValueError."""
    with pytest.raises(ValueError, match='1D'):
        get_up_crossing_indices(np.zeros((2, 2)), 5.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        'obs_peaks',
        'sim_peaks',
        'window_spec',
        'expected_counts',
        'expected_scores',
    ),
    [
        # Standard hit/miss within symmetric +/-2 window.
        (
            {5: 10.0, 15: 10.0},
            {6: 8.0},
            (PRIMARY_WINDOW_DAYS, None),
            (2, 1),
            (1.0, 0.5, 2.0 / 3.0),
        ),
        # Zero events in both obs and sim -> all NaN (not 1.0).
        (
            {},
            {},
            (PRIMARY_WINDOW_DAYS, None),
            (0, 0),
            (np.nan, np.nan, np.nan),
        ),
        # Real obs floods with zero simulated crossings -> R=0, F1=0, P=NaN.
        (
            {5: 10.0, 15: 10.0},
            {},
            (PRIMARY_WINDOW_DAYS, None),
            (2, 0),
            (np.nan, 0.0, 0.0),
        ),
        # NaN in obs window around sim crossing drops that sim alarm from n_sim.
        (
            {4: 10.0, 11: np.nan},
            {4: 10.0, 10: 10.0},
            (1, None),
            (1, 1),
            (1.0, 1.0, 1.0),
        ),
        # All sim events dropped due to obs NaN -> P=NaN, R=0, F1=NaN (not 0.0).
        (
            {2: 10.0, 7: np.nan},
            {7: 10.0},
            (1, None),
            (1, 0),
            (np.nan, 0.0, np.nan),
        ),
        # All-NaN sim window around obs event drops obs event from n_obs.
        (
            {5: 10.0},
            {4: np.nan, 5: np.nan, 6: np.nan},
            (1, None),
            (0, 0),
            (np.nan, np.nan, np.nan),
        ),
        # Leading/pre-flood NaN in sim: recall=1, n_sim=0 -> F1 must be NaN.
        (
            {5: 10.0, 6: 10.0},
            {4: np.nan, 5: 10.0, 6: 10.0},
            (2, None),
            (1, 0),
            (np.nan, 1.0, np.nan),
        ),
        # +inf in obs or sim reference window must not count as a valid hit.
        (
            {5: np.inf},
            {4: 10.0},
            (2, None),
            (0, 0),
            (np.nan, np.nan, np.nan),
        ),
        (
            {4: 10.0},
            {5: np.inf},
            (2, None),
            (1, 0),
            (np.nan, 0.0, 0.0),
        ),
        # Strict causal Lead 1 (late=0): 1 day late misses, 2 early hits.
        ({10: 10.0}, {11: 10.0}, (2, 0), (1, 1), (0.0, 0.0, 0.0)),
        ({10: 10.0}, {8: 10.0}, (2, 0), (1, 1), (1.0, 1.0, 1.0)),
        # Strict causal Lead 2 (late=1): 1 day late hits, 2 late misses.
        ({10: 10.0}, {11: 10.0}, (2, 1), (1, 1), (1.0, 1.0, 1.0)),
        ({10: 10.0}, {12: 10.0}, (2, 1), (1, 1), (0.0, 0.0, 0.0)),
        # Asymmetric causal NaN boundary (late=0, W=2): obs[t_sim - 1]=NaN is
        # outside [t_sim - 0, t_sim + 2] (kept), obs[t_sim + 2]=NaN drops alarm.
        ({9: np.nan, 11: 10.0}, {10: 10.0}, (2, 0), (1, 1), (1.0, 1.0, 1.0)),
        (
            {10: 10.0, 12: np.nan},
            {10: 10.0},
            (2, 0),
            (1, 0),
            (np.nan, 1.0, np.nan),
        ),
        # Boundary events at t=0 and t=n-1 plus huge windows (no int64 wrap).
        (
            {0: 10.0, 19: 10.0},
            {0: 10.0, 19: 10.0},
            (0, 0),
            (2, 2),
            (1.0, 1.0, 1.0),
        ),
        ({10: 10.0}, {10: 10.0}, (2**63 - 1, None), (1, 1), (1.0, 1.0, 1.0)),
        ({10: 10.0}, {10: 10.0}, (10**20, None), (1, 1), (1.0, 1.0, 1.0)),
    ],
)
def test_compute_precision_recall_f1_single_rp_cases(
    obs_peaks: dict[int, float],
    sim_peaks: dict[int, float],
    window_spec: tuple[int, int | None],
    expected_counts: tuple[int, int],
    expected_scores: tuple[float, float, float],
) -> None:
    """Verify event matching, NaN/inf handling, and causal window asymmetry."""
    window_days, late_window_days = window_spec
    obs = _series_with_peaks(20, obs_peaks)
    sim = _series_with_peaks(20, sim_peaks)
    prec, rec, f1_val, n_obs, n_sim = compute_precision_recall_f1_single_rp(
        obs,
        sim,
        obs_thresh=5.0,
        sim_thresh=5.0,
        window_days=window_days,
        late_window_days=late_window_days,
    )
    assert (n_obs, n_sim) == expected_counts
    np.testing.assert_allclose(
        [prec, rec, f1_val], expected_scores, equal_nan=True
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ('obs_thresh', 'sim_thresh'),
    [
        (0.0, 0.0),
        (0.0, 5.0),
        (5.0, 0.0),
        (-1.0, 5.0),
        (np.nan, 5.0),
        (5.0, np.nan),
    ],
)
def test_compute_precision_recall_f1_nonpositive_or_nan_thresholds_undefined(
    obs_thresh: float,
    sim_thresh: float,
) -> None:
    """Zero/negative/NaN thresholds return NaN metrics rather than 1.0."""
    obs = np.array([1.0, 2.0, 10.0, 1.0])
    sim = np.array([1.0, 1.0, 1.0, 10.0])
    prec, rec, f1_val, n_obs, n_sim = compute_precision_recall_f1_single_rp(
        obs, sim, obs_thresh=obs_thresh, sim_thresh=sim_thresh
    )
    assert (n_obs, n_sim) == (0, 0)
    assert np.all(np.isnan([prec, rec, f1_val]))


@pytest.mark.unit
@pytest.mark.parametrize(
    ('sim_len', 'extra_kwargs', 'match'),
    [
        (6, {}, 'equal length'),
        (5, {'window_days': -1}, 'window_days'),
        (5, {'window_days': np.nan}, 'window_days'),
        (5, {'window_days': 1.5}, 'window_days'),
        (5, {'window_days': True}, 'window_days'),
        (5, {'late_window_days': -1}, 'late_window_days'),
        (5, {'late_window_days': np.nan}, 'late_window_days'),
    ],
)
def test_compute_precision_recall_f1_validation(
    sim_len: int,
    extra_kwargs: dict[str, object],
    match: str,
) -> None:
    """Verify invalid shapes or non-integer/negative windows raise."""
    with pytest.raises(ValueError, match=match):
        compute_precision_recall_f1_single_rp(
            np.zeros(5),
            np.zeros(sim_len),
            obs_thresh=5.0,
            sim_thresh=5.0,
            **extra_kwargs,  # type: ignore[arg-type]
        )


@pytest.mark.unit
def test_compute_series_return_period_thresholds_matches_calculator(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify threshold fitting matches ReturnPeriodCalculator and validates."""
    rng = np.random.default_rng(42)
    flow = rng.lognormal(mean=1.2, sigma=0.7, size=len(_DATES_12Y))

    for fitter_name in ('gema', 'simple_lp3', 'log_linear'):
        thresholds = compute_series_return_period_thresholds(
            flow, _DATES_12Y, fitter=fitter_name
        )
        expected_q = ReturnPeriodCalculator(
            hydrograph_series=pd.Series(flow, index=_DATES_12Y),
            fitter=fitter_name,
        ).flow_values_from_return_periods(RETURN_PERIODS)
        q_list = [thresholds[rp] for rp in RETURN_PERIODS]
        np.testing.assert_allclose(q_list, expected_q)
        assert all(a <= b for a, b in itertools.pairwise(q_list))

    # Negative flow raises InvalidFlowValueError rather than silently clipping.
    bad_flow = flow.copy()
    bad_flow[10] = -1.0
    with pytest.raises(InvalidFlowValueError):
        compute_series_return_period_thresholds(bad_flow, _DATES_12Y)

    # Unknown fitter raises ValueError.
    with pytest.raises(ValueError, match='Unknown fitter'):
        compute_series_return_period_thresholds(
            flow, _DATES_12Y, fitter='invalid'
        )

    # Invalid or precision-exhausting RPs raise even on a short series.
    short_dates = pd.date_range('2000-01-01', '2002-12-31', freq='1D')
    short_flow = rng.lognormal(mean=1.0, sigma=0.5, size=len(short_dates))
    with pytest.raises(ValueError, match='return_periods'):
        compute_series_return_period_thresholds(
            short_flow, short_dates, return_periods=[-5.0, 2.0]
        )
    with pytest.raises(ValueError, match='float64 precision'):
        compute_series_return_period_thresholds(
            short_flow, short_dates, return_periods=[1e17]
        )

    # Fewer than 5 positive annual peaks returns NaNs and logs a warning.
    with caplog.at_level('WARNING'):
        nan_thresholds = compute_series_return_period_thresholds(
            short_flow, short_dates
        )
    assert all(np.isnan(val) for val in nan_thresholds.values())
    assert 'returning NaN thresholds' in caplog.text


@pytest.mark.unit
def test_compute_series_thresholds_handles_degenerate_mgbt_in_pop_peaks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify degenerate MGBT-retained peaks warn and return NaN thresholds."""
    flow = np.full(len(_DATES_12Y), 0.001, dtype=np.float64)
    annual_peaks = [0.01, 0.02, *([100.0] * 9), 100.0 + 1e-8]
    for year, peak_val in zip(range(2000, 2012), annual_peaks, strict=True):
        peak_idx = _DATES_12Y.get_loc(pd.Timestamp(f'{year}-06-15'))
        flow[peak_idx] = peak_val

    with pytest.raises(DistributionParameterError):
        GEMAFitter(data=annual_peaks)

    with caplog.at_level('WARNING'):
        thresholds = compute_series_return_period_thresholds(
            flow, _DATES_12Y, fitter='gema'
        )
    assert set(thresholds.keys()) == set(RETURN_PERIODS)
    assert all(np.isnan(val) for val in thresholds.values())
    assert 'Degenerate return-period fit' in caplog.text


@pytest.mark.unit
def test_evaluate_forecast_return_periods_causal_renorm_and_validation() -> (
    None
):
    """Verify strict causal multi-lead eval, defaults, and upfront checks."""
    rng = np.random.default_rng(42)
    obs_1d = rng.lognormal(mean=1.0, sigma=0.8, size=len(_DATES_12Y))
    sim_1d = obs_1d * rng.uniform(0.95, 1.05, size=len(_DATES_12Y))
    obs_2d = np.stack([obs_1d, obs_1d, obs_1d], axis=1)
    sim_2d = np.stack([sim_1d, sim_1d, sim_1d], axis=1)

    # Default compute_lp3_lead0 is False and obs_thresholds_gema=None works.
    metrics_default = evaluate_forecast_return_periods(
        obs_2d,
        sim_2d,
        _DATES_12Y,
        lead_indices=[0, 1, 2],
        windows=[0, PRIMARY_WINDOW_DAYS],
    )
    assert 'RP_ExpF1Norm_lp3' not in metrics_default
    assert 0.0 <= float(metrics_default['RP_ExpRecallNorm']) <= 1.0
    assert 0.0 <= float(metrics_default['RP_ExpF1Norm_lead1']) <= 1.0
    assert 0.0 <= float(metrics_default['RP_ExpF1Norm_w0_lead2']) <= 1.0
    assert len(EXCEEDANCE_WEIGHTS) == len(RETURN_PERIODS)

    # Strict causal vs symmetric difference on 1-day-late forecast:
    # Lead 1 (c=0) misses 1-day-late flood; Lead 2 (c=1) & causal=False hit it.
    obs_two = obs_2d[:, :2]
    sim_shift = np.column_stack([np.roll(obs_1d, 1), np.roll(obs_1d, 1)])
    res_causal = evaluate_forecast_return_periods(
        obs_two,
        sim_shift,
        _DATES_12Y,
        lead_indices=[0, 1],
        windows=[PRIMARY_WINDOW_DAYS],
        causal=True,
    )
    res_sym = evaluate_forecast_return_periods(
        obs_two,
        sim_shift,
        _DATES_12Y,
        lead_indices=[0, 1],
        windows=[PRIMARY_WINDOW_DAYS],
        causal=False,
    )
    assert float(res_causal['RP_ExpRecallNorm_lead1']) < float(
        res_causal['RP_ExpRecallNorm_lead2']
    )
    assert float(res_causal['RP_ExpRecallNorm_lead1']) < float(
        res_sym['RP_ExpRecallNorm_lead1']
    )

    # Partial-NaN denominator renormalization: force RP20 to have 0 events.
    obs_th = compute_series_return_period_thresholds(obs_1d, _DATES_12Y)
    partial_th = dict(obs_th)
    partial_th[20.0] = float(np.max(obs_1d)) * 10.0
    res_partial = evaluate_forecast_return_periods(
        obs_2d[:, :1],
        obs_2d[:, :1],
        _DATES_12Y,
        obs_thresholds_gema=partial_th,
        lead_indices=[0],
        windows=[PRIMARY_WINDOW_DAYS],
    )
    assert np.isnan(float(res_partial['RP20_Recall']))
    expected_wt = sum(EXCEEDANCE_WEIGHTS[rp] for rp in (1.01, 2.0, 5.0, 10.0))
    expected_sum = sum(
        EXCEEDANCE_WEIGHTS[rp] * float(res_partial[f'RP{rp:g}_Recall'])
        for rp in (1.01, 2.0, 5.0, 10.0)
    )
    np.testing.assert_allclose(
        float(res_partial['RP_ExpRecallNorm']),
        expected_sum / expected_wt,
        rtol=1e-12,
    )

    # Opt-in compute_lp3_lead0=True populates LP3 metrics (custom & fitted).
    metrics_lp3 = evaluate_forecast_return_periods(
        obs_2d,
        sim_2d,
        _DATES_12Y,
        obs_thresholds_lp3=obs_th,
        lead_indices=[0],
        windows=[PRIMARY_WINDOW_DAYS],
        compute_lp3_lead0=True,
    )
    assert 'RP_ExpF1Norm_lp3' in metrics_lp3

    # All-NaN col 0 with lead_indices=[0, 1] fits obs thresholds on col 1.
    obs_nan0 = obs_2d.copy()
    obs_nan0[:, 0] = np.nan
    res_nan0 = evaluate_forecast_return_periods(
        obs_nan0,
        sim_2d,
        _DATES_12Y,
        lead_indices=[0, 1],
        windows=[PRIMARY_WINDOW_DAYS],
    )
    assert np.isfinite(float(res_nan0['ObsThresh_RP2']))
    assert np.isfinite(float(res_nan0['RP_ExpRecallNorm_lead2']))

    # Zero events at all RPs -> NaN summaries.
    high_thresh = dict.fromkeys(RETURN_PERIODS, 1000.0)
    zero_metrics = evaluate_forecast_return_periods(
        np.ones((len(_DATES_12Y), 1)),
        np.ones((len(_DATES_12Y), 1)),
        _DATES_12Y,
        obs_thresholds_gema=high_thresh,
    )
    assert np.isnan(float(zero_metrics['RP_ExpRecallNorm']))
    assert np.isnan(float(zero_metrics['RP_ExpPrecisionNorm']))
    assert np.isnan(float(zero_metrics['RP_ExpF1Norm']))


@pytest.mark.unit
def test_evaluate_forecast_return_periods_validation() -> None:
    """Verify upfront validation on shapes, NaT, leads, windows, & kwargs."""
    obs_2d = np.ones((len(_DATES_12Y), 2), dtype=np.float64)
    sim_2d = np.ones((len(_DATES_12Y), 2), dtype=np.float64)
    with pytest.raises(ValueError, match='lead_indices'):
        evaluate_forecast_return_periods(
            obs_2d, sim_2d, _DATES_12Y, lead_indices=[5]
        )
    with pytest.raises(ValueError, match='lead_indices'):
        evaluate_forecast_return_periods(
            obs_2d,
            sim_2d,
            _DATES_12Y,
            lead_indices=[1.5],  # type: ignore[list-item]
        )
    with pytest.raises(ValueError, match='lead column'):
        evaluate_forecast_return_periods(
            np.empty((len(_DATES_12Y), 0)),
            np.empty((len(_DATES_12Y), 0)),
            _DATES_12Y,
        )
    with pytest.raises(ValueError, match='non-empty 2D arrays'):
        evaluate_forecast_return_periods(
            np.empty((0, 2)), np.empty((0, 2)), pd.DatetimeIndex([])
        )
    bad_dates = pd.DatetimeIndex([_DATES_12Y[0], pd.NaT])
    with pytest.raises(ValueError, match='NaT'):
        evaluate_forecast_return_periods(
            np.ones((2, 1)), np.ones((2, 1)), bad_dates, lead_indices=[]
        )
    with pytest.raises(ValueError, match='compute_lp3_lead0'):
        evaluate_forecast_return_periods(
            obs_2d,
            sim_2d,
            _DATES_12Y,
            lead_indices=[1],
            compute_lp3_lead0=True,
        )
    with pytest.raises(ValueError, match='missing required return period'):
        evaluate_forecast_return_periods(
            obs_2d, sim_2d, _DATES_12Y, obs_thresholds_gema={2.0: 10.0}
        )
    with pytest.raises(ValueError, match='windows'):
        evaluate_forecast_return_periods(
            obs_2d, sim_2d, _DATES_12Y, lead_indices=[], windows=[-1]
        )
    with pytest.raises(TypeError):
        evaluate_forecast_return_periods(
            obs_2d,
            sim_2d,
            _DATES_12Y,
            unknown_kwarg=True,  # type: ignore[call-arg]
        )


@pytest.mark.unit
def test_intermittent_river_zero_lp3_threshold_does_not_inflate_score() -> None:
    """Anti-correlated intermittent-river forecast gets no free LP3 F1."""
    rng = np.random.default_rng(123)
    obs = np.full(len(_DATES_12Y), 0.0, dtype=np.float64)
    sim = np.full(len(_DATES_12Y), 0.0, dtype=np.float64)
    # Year 2000 has zero peak -> SimpleLP3 RP1.01 threshold is 0.0.
    for year in range(2001, 2012):
        i_obs = _DATES_12Y.get_loc(pd.Timestamp(f'{year}-03-15'))
        i_sim = _DATES_12Y.get_loc(pd.Timestamp(f'{year}-09-15'))
        obs[i_obs] = float(rng.uniform(10.0, 30.0))
        sim[i_sim] = float(rng.uniform(10.0, 30.0))

    metrics = evaluate_forecast_return_periods(
        obs[:, None],
        sim[:, None],
        _DATES_12Y,
        lead_indices=[0],
        windows=[PRIMARY_WINDOW_DAYS],
        compute_lp3_lead0=True,
    )
    # RP1.01 threshold is 0.0 under LP3 -> must be NaN (not 1.0); F1 must be 0.
    assert np.isnan(float(metrics['RP1.01_F1_lp3']))
    assert float(metrics['RP_ExpF1Norm_lp3']) == pytest.approx(0.0)


@pytest.mark.unit
def test_causal_onset_precision_excludes_ongoing_flood_and_matches_onsets() -> (
    None
):
    """Forecast crossings issued mid-flood are excluded; others match onsets."""
    # Sustained flood on days 10..15 (single onset at day 10).
    obs = _series_with_peaks(25, dict.fromkeys(range(10, 16), 10.0))

    # Lead 2 crossing at day 14 (issued day 12, during active flood) -> excluded
    # from precision (n_sim=0, P=NaN), recall=0 (missed day 10), F1=0.
    sim_mid = _series_with_peaks(25, {14: 10.0, 15: 10.0})
    prec, rec, f1_val, n_obs, n_sim = compute_precision_recall_f1_single_rp(
        obs, sim_mid, 5.0, 5.0, window_days=2, late_window_days=1, lead_day=2
    )
    assert (n_obs, n_sim) == (1, 0)
    assert np.isnan(prec)
    assert rec == 0.0
    assert f1_val == 0.0

    # Same flood, plus a valid pre-onset crossing at day 9 (lead 2, issued day 7
    # when river is dry) -> only day 9 counts in precision (1/1 = 1.0).
    sim_pre_and_mid = _series_with_peaks(25, {9: 10.0, 14: 10.0})
    prec2, rec2, f1_2, n_obs2, n_sim2 = compute_precision_recall_f1_single_rp(
        obs,
        sim_pre_and_mid,
        5.0,
        5.0,
        window_days=2,
        late_window_days=1,
        lead_day=2,
    )
    assert (n_obs2, n_sim2) == (1, 1)
    assert (prec2, rec2, f1_2) == (1.0, 1.0, 1.0)

    # Lead 5 crossing at day 14 (issued day 9, before onset at 10) is 4 days
    # late (outside [12, 16]) -> NOT excluded, and does NOT match ongoing flood
    # tail on days 12..15 because no onset is in [12, 16] -> false positive!
    sim_late_pre = _series_with_peaks(25, {14: 10.0})
    prec3, rec3, f1_3, n_obs3, n_sim3 = compute_precision_recall_f1_single_rp(
        obs,
        sim_late_pre,
        5.0,
        5.0,
        window_days=2,
        late_window_days=2,
        lead_day=5,
    )
    assert (n_obs3, n_sim3) == (1, 1)
    assert (prec3, rec3, f1_3) == (0.0, 0.0, 0.0)

    # NaN on issue day (day 12) discards the simulated event and leaves F1=NaN.
    obs_nan_issue = obs.copy()
    obs_nan_issue[12] = np.nan
    prec4, rec4, f1_4, n_obs4, n_sim4 = compute_precision_recall_f1_single_rp(
        obs_nan_issue,
        sim_mid,
        5.0,
        5.0,
        window_days=2,
        late_window_days=1,
        lead_day=2,
    )
    assert (n_obs4, n_sim4) == (1, 0)
    assert np.isnan(prec4)
    assert rec4 == 0.0
    assert np.isnan(f1_4)

    with pytest.raises(ValueError, match='lead_day'):
        compute_precision_recall_f1_single_rp(
            obs, sim_mid, 5.0, 5.0, lead_day=0
        )


@pytest.mark.unit
def test_causal_onset_boundary_predecessor_nan_is_non_evaluable() -> None:
    """Boundary predecessor NaN before an exceedance marks event NaN."""
    # obs[8]=0, obs[9]=NaN, obs[10]=10: onset status at lo=10 is ambiguous.
    obs_ambig = _series_with_peaks(20, {9: np.nan, 10: 10.0})

    # w=0, lead=2: lo=10, issue day=8 (dry), must be non-evaluable (not P=0).
    sim_at_10 = _series_with_peaks(20, {10: 10.0})
    prec, rec, f1_val, n_obs, n_sim = compute_precision_recall_f1_single_rp(
        obs_ambig, sim_at_10, 5.0, 5.0, window_days=0, lead_day=2
    )
    assert (n_obs, n_sim) == (0, 0)
    assert np.all(np.isnan([prec, rec, f1_val]))

    # w=2, lead=4: sim[12]=10 has lo=10, issue day=8 (dry), all of [10, 15)
    # finite -> still ambiguous because obs[9]=NaN and obs[10]>=thresh.
    sim_at_12 = _series_with_peaks(20, {12: 10.0})
    prec2, rec2, f1_2, n_obs2, n_sim2 = compute_precision_recall_f1_single_rp(
        obs_ambig, sim_at_12, 5.0, 5.0, window_days=2, lead_day=4
    )
    assert (n_obs2, n_sim2) == (0, 0)
    assert np.all(np.isnan([prec2, rec2, f1_2]))

    # With another observed flood present, discarding the ambiguous sim event
    # yields n_obs=1, n_sim=0, recall=0.0, f1=NaN (not 0.0).
    obs_with_earlier = _series_with_peaks(20, {2: 10.0, 9: np.nan, 10: 10.0})
    prec3, rec3, f1_3, n_obs3, n_sim3 = compute_precision_recall_f1_single_rp(
        obs_with_earlier, sim_at_10, 5.0, 5.0, window_days=0, lead_day=2
    )
    assert (n_obs3, n_sim3) == (1, 0)
    assert np.isnan(prec3)
    assert rec3 == 0.0
    assert np.isnan(f1_3)

    # When obs[lo] < obs_thresh, obs[lo - 1]=NaN does NOT create ambiguity.
    obs_below_lo = _series_with_peaks(20, {9: np.nan, 11: 10.0})
    prec4, rec4, f1_4, n_obs4, n_sim4 = compute_precision_recall_f1_single_rp(
        obs_below_lo,
        sim_at_10,
        5.0,
        5.0,
        window_days=2,
        late_window_days=0,
        lead_day=2,
    )
    assert (n_obs4, n_sim4) == (1, 1)
    assert (prec4, rec4, f1_4) == (1.0, 1.0, 1.0)


@pytest.mark.unit
def test_direct_lead_day_defaults_late_window_causally() -> None:
    """Omitting late_window_days with lead_day enforces causal late bound."""
    obs = _series_with_peaks(20, {10: 10.0})

    # Lead 1 with w=2 defaults late_days to min(2, 0) = 0: 1-day-late forecast
    # at day 11 (issued day 10) must miss recall (not inherit late_days=2).
    sim_late1 = _series_with_peaks(20, {11: 10.0})
    prec1, rec1, f1_1, n_obs1, n_sim1 = compute_precision_recall_f1_single_rp(
        obs, sim_late1, 5.0, 5.0, window_days=2, lead_day=1
    )
    assert (n_obs1, n_sim1) == (1, 0)
    assert np.isnan(prec1)
    assert (rec1, f1_1) == (0.0, 0.0)

    # Lead 2 with w=3 defaults late_days to min(3, 1) = 1:
    # - sim[13] (issued day 11, river dry, 3 days late) must miss both P & R.
    # - sim[11] (issued day 9, river dry, 1 day late) hits both P & R.
    sim_late3 = _series_with_peaks(20, {13: 10.0})
    prec2, rec2, f1_2, n_obs2, n_sim2 = compute_precision_recall_f1_single_rp(
        obs, sim_late3, 5.0, 5.0, window_days=3, lead_day=2
    )
    assert (n_obs2, n_sim2) == (1, 1)
    assert (prec2, rec2, f1_2) == (0.0, 0.0, 0.0)

    prec3, rec3, f1_3, n_obs3, n_sim3 = compute_precision_recall_f1_single_rp(
        obs, sim_late1, 5.0, 5.0, window_days=3, lead_day=2
    )
    assert (n_obs3, n_sim3) == (1, 1)
    assert (prec3, rec3, f1_3) == (1.0, 1.0, 1.0)


@pytest.mark.unit
def test_pre_onset_filter_huge_lead_and_negative_issue_index() -> None:
    """Huge lead_day never overflows; issue_idx < 0 uses obs[0] flood state."""
    # lead_day=2**63 does not overflow and keeps event when obs[0] < thresh.
    obs_dry = _series_with_peaks(20, {10: 10.0})
    sim = _series_with_peaks(20, {10: 10.0})
    prec, rec, f1_val, n_obs, n_sim = compute_precision_recall_f1_single_rp(
        obs_dry, sim, 5.0, 5.0, window_days=2, lead_day=2**63
    )
    assert (n_obs, n_sim) == (1, 1)
    assert (prec, rec, f1_val) == (1.0, 1.0, 1.0)

    # issue_idx < 0 with obs[0] >= obs_thresh excludes sim crossing as active.
    obs_flood0 = _series_with_peaks(20, {0: 10.0, 1: 10.0, 10: 10.0})
    sim_early = _series_with_peaks(20, {1: 10.0})
    prec_a, rec_a, f1_a, n_obs_a, n_sim_a = (
        compute_precision_recall_f1_single_rp(
            obs_flood0, sim_early, 5.0, 5.0, window_days=0, lead_day=3
        )
    )
    assert (n_obs_a, n_sim_a) == (2, 0)
    assert np.isnan(prec_a)
    assert rec_a == 0.0
    assert f1_a == 0.0

    # issue_idx < 0 with obs[0] non-finite excludes sim crossing as unknown.
    obs_nan0 = _series_with_peaks(20, {0: np.nan, 10: 10.0})
    prec_n, rec_n, f1_n, n_obs_n, n_sim_n = (
        compute_precision_recall_f1_single_rp(
            obs_nan0, sim_early, 5.0, 5.0, window_days=0, lead_day=3
        )
    )
    assert (n_obs_n, n_sim_n) == (1, 0)
    assert np.isnan(prec_n)
    assert rec_n == 0.0
    assert np.isnan(f1_n)


@pytest.mark.unit
def test_boundary_ambiguous_keeps_confirmed_hit_in_window() -> None:
    """Ambiguous left boundary stays evaluable when another onset hits."""
    # obs[9]=NaN, obs[10]=10 (ambiguous lo=10), obs[11]=0, obs[12]=10 (onset).
    # late_window_days=0 keeps [lo, hi) = [10, 13) all-finite with lo=10.
    obs = _series_with_peaks(20, {9: np.nan, 10: 10.0, 12: 10.0})
    sim = _series_with_peaks(20, {10: 10.0})
    prec, rec, f1_val, n_obs, n_sim = compute_precision_recall_f1_single_rp(
        obs, sim, 5.0, 5.0, window_days=2, late_window_days=0, lead_day=2
    )
    assert (n_obs, n_sim) == (1, 1)
    assert (prec, rec, f1_val) == (1.0, 1.0, 1.0)


@pytest.mark.unit
@pytest.mark.parametrize('bad_val', [-1.0, np.inf, -np.inf])
def test_evaluate_rejects_invalid_obs_with_precomputed_thresholds(
    bad_val: float,
) -> None:
    """obs_2d negative/inf flows raise even with obs_thresholds_gema passed."""
    obs_2d = np.ones((len(_DATES_12Y), 1), dtype=np.float64)
    sim_2d = np.ones((len(_DATES_12Y), 1), dtype=np.float64)
    obs_2d[5, 0] = bad_val
    thresholds = dict.fromkeys(RETURN_PERIODS, 5.0)
    with pytest.raises(InvalidFlowValueError):
        evaluate_forecast_return_periods(
            obs_2d, sim_2d, _DATES_12Y, obs_thresholds_gema=thresholds
        )


@pytest.mark.unit
@pytest.mark.parametrize('bad_val', [-1.0, np.inf, -np.inf])
@pytest.mark.parametrize('use_precomputed', [False, True])
def test_evaluate_obs_validation_consistent_across_threshold_modes(
    bad_val: float,
    *,
    use_precomputed: bool,
) -> None:
    """Selected-lead invalid obs raises and unselected-lead is ignored."""
    rng = np.random.default_rng(11)
    base = rng.lognormal(mean=1.0, sigma=0.5, size=len(_DATES_12Y))
    thresholds = dict.fromkeys(RETURN_PERIODS, 5.0) if use_precomputed else None

    # Invalid value in a selected non-reference lead raises in both modes.
    obs_sel = np.column_stack([base, base.copy(), base])
    sim_sel = np.column_stack([base, base, base])
    obs_sel[10, 1] = bad_val
    with pytest.raises(InvalidFlowValueError):
        evaluate_forecast_return_periods(
            obs_sel,
            sim_sel,
            _DATES_12Y,
            lead_indices=[0, 1],
            obs_thresholds_gema=thresholds,
        )

    # Invalid value in an unselected lead column is ignored in both modes.
    obs_unsel = np.column_stack([base, base, base.copy()])
    obs_unsel[10, 2] = bad_val
    out = evaluate_forecast_return_periods(
        obs_unsel,
        sim_sel,
        _DATES_12Y,
        lead_indices=[0, 1],
        obs_thresholds_gema=thresholds,
    )
    assert 'ObsThresh_RP2' in out


@pytest.mark.unit
def test_filter_pre_onset_sim_events_empty_obs_returns_empty() -> None:
    """Empty obs array returns an empty slice even with nonempty events."""
    events = np.array([0, 3], dtype=np.intp)
    kept, n_active = fe._filter_pre_onset_sim_events(  # noqa: SLF001
        events, np.empty(0, dtype=np.float64), obs_thresh=5.0, lead_day=1
    )
    assert kept.size == 0
    assert kept.dtype == np.intp
    assert n_active == 0


@pytest.mark.unit
@pytest.mark.parametrize('use_precomputed', [False, True])
def test_evaluate_empty_lead_indices_skips_unselected_col_zero(
    *, use_precomputed: bool
) -> None:
    """Empty lead_indices ignores invalid col 0 and emits NaN when unset."""
    obs_2d = np.ones((len(_DATES_12Y), 2), dtype=np.float64)
    sim_2d = np.ones((len(_DATES_12Y), 2), dtype=np.float64)
    obs_2d[0, 0] = -1.0
    thresholds = dict.fromkeys(RETURN_PERIODS, 5.0) if use_precomputed else None
    out = evaluate_forecast_return_periods(
        obs_2d,
        sim_2d,
        _DATES_12Y,
        lead_indices=[],
        obs_thresholds_gema=thresholds,
    )
    assert set(out) == {f'ObsThresh_RP{rp:g}' for rp in RETURN_PERIODS}
    for rp in RETURN_PERIODS:
        val = out[f'ObsThresh_RP{rp:g}']
        if use_precomputed:
            assert val == 5.0
        else:
            assert np.isnan(val)
