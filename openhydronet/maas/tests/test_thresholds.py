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

"""Unit tests for `openhydronet.maas.thresholds` return periods & exceedance."""

from __future__ import annotations

import itertools
import math
import time

import numpy as np
import pandas as pd
import pytest

from openhydronet.maas.config import _FLOAT_RE, parse_finite_float
from openhydronet.maas.tests.conftest import build_daily_discharge_series
from openhydronet.maas.thresholds import (
    CANONICAL_RETURN_PERIODS,
    UNASSESSED_LABEL,
    classify_exceedance,
    compute_empirical_weibull_return_periods,
    compute_gumbel_return_periods,
    compute_return_periods,
    estimate_return_period_years,
    ev1_fit_line,
    extract_annual_maxima,
    fit_return_periods,
    format_rp_key,
    gumbel_frequency_factor,
    gumbel_quantile_from_return_periods,
    known_return_levels,
    normalize_return_period_method,
    normalize_return_periods,
    summarize_reanalysis_return_periods,
    thresholds_from_return_periods,
)
from openhydronet.return_periods import (
    DuplicateIndexError,
    InvalidFlowValueError,
    NotEnoughDataError,
)


@pytest.mark.unit
class TestReturnPeriodIntegration:
    """Tests direct integration with `ReturnPeriodCalculator`."""

    def test_compute_return_periods_gema_monotonic_and_positive(self) -> None:
        """Verify Bulletin 17C EMA return levels are positive and monotonic."""
        rng = np.random.default_rng(42)
        years = pd.date_range('1990-01-01', '2023-12-31', freq='D')
        seasonal = 1.0 + 0.6 * np.sin(2.0 * np.pi * years.dayofyear / 365.25)
        series = pd.Series(
            500.0 * seasonal * rng.lognormal(0.0, 0.35, size=len(years)),
            index=years,
        )

        rp = compute_return_periods(
            series, is_daily_hydrograph=True, water_year_start_month=10
        )
        levels = [rp[f'return_period_{t}'] for t in CANONICAL_RETURN_PERIODS]
        assert all(val is not None and val > 0.0 for val in levels)
        assert all(float(b) >= float(a) for a, b in itertools.pairwise(levels))
        assert rp['years_of_record'] >= 30
        assert 'USGS Bulletin 17C EMA' in str(rp.get('method', ''))

    def test_fit_return_periods_errors_duplicate_negative_and_min_years(
        self,
    ) -> None:
        """Verify duplicate index, negative daily flow, & min_years parity."""
        with pytest.raises(NotEnoughDataError):
            compute_return_periods([120.0, 150.0])

        dup_index = [2000, 2000, *range(2001, 2015)]
        dup_peaks = pd.Series(
            [100.0 + 25.0 * i for i in range(len(dup_index))], index=dup_index
        )
        with pytest.raises(DuplicateIndexError):
            compute_return_periods(dup_peaks)
        with pytest.raises(DuplicateIndexError):
            compute_empirical_weibull_return_periods(dup_peaks)
        for method in ('gema', 'weibull', 'gumbel'):
            with pytest.raises(DuplicateIndexError):
                fit_return_periods(dup_peaks, method=method)

        # Negative daily flow raises InvalidFlowValueError across all 3 methods.
        dates = pd.date_range('2000-01-01', '2012-12-31', freq='D')
        vals = np.full(len(dates), 100.0)
        for yr in range(2000, 2013):
            vals[dates == f'{yr}-05-01'] = 200.0 + (yr - 2000) * 15.0
        vals[10] = -5.0
        neg_daily = pd.Series(vals, index=dates)
        for method in ('gema', 'weibull', 'gumbel'):
            with pytest.raises(InvalidFlowValueError):
                fit_return_periods(neg_daily, method=method)

        # min_years is honored consistently across gema, weibull, and gumbel.
        peaks_10 = [100.0 + 25.0 * i for i in range(10)]
        for method in ('gema', 'weibull'):
            with pytest.raises(NotEnoughDataError):
                fit_return_periods(peaks_10, method=method, min_years=15)
        assert (
            fit_return_periods(peaks_10, method='gumbel', min_years=15) is None
        )
        fitted_6 = fit_return_periods(
            peaks_10[:6], method='gumbel', min_years=5
        )
        assert fitted_6 is not None
        assert fitted_6['years_of_record'] == 6

    def test_compute_empirical_weibull_and_zero_flow_jennings_benson(
        self,
    ) -> None:
        """Verify empirical Weibull fit & Jennings-Benson zero-flow scaling."""
        rng = np.random.default_rng(7)
        dates = pd.date_range('1985-01-01', '2024-12-31', freq='D')
        series = pd.Series(
            rng.gamma(shape=3.0, scale=150.0, size=len(dates)), index=dates
        )
        rp = compute_empirical_weibull_return_periods(
            series, is_daily_hydrograph=True
        )
        levels = [rp[f'return_period_{t}'] for t in CANONICAL_RETURN_PERIODS]
        assert all(val is not None and val > 0.0 for val in levels)
        assert all(float(b) >= float(a) for a, b in itertools.pairwise(levels))
        assert rp['years_of_record'] >= 35
        assert len(rp['empirical_sorted_flows']) == rp['years_of_record']
        assert 'Weibull' in str(rp.get('method', ''))

        pos_peaks = [100.0 + 40.0 * i for i in range(10)]
        peaks = [0.0, 0.0, *pos_peaks]
        rp_z = compute_empirical_weibull_return_periods(peaks)
        p_pos = len(pos_peaks) / len(peaks)
        assert rp_z['years_of_record'] == len(peaks)
        probs = rp_z['empirical_exceedance_probabilities']
        emp_rps = rp_z['empirical_return_periods']
        expected_max_prob = p_pos * (1.0 / (len(pos_peaks) + 1))
        assert min(probs) == pytest.approx(expected_max_prob, abs=1e-6)
        assert max(probs) == pytest.approx(
            p_pos * (len(pos_peaks) / (len(pos_peaks) + 1)), abs=1e-6
        )
        assert max(emp_rps) == pytest.approx(1.0 / expected_max_prob, abs=1e-2)
        assert max(emp_rps) > (len(pos_peaks) + 1)


@pytest.mark.unit
class TestGumbelAndExceedanceMath:
    """Tests Gumbel EV1 frequency factors, interpolation, and classification."""

    def test_gumbel_frequency_factor_and_rp_key_normalization(self) -> None:
        """Verify EV1 K_T formula, key precision, and empty-RP rejection."""
        gamma = 0.5772156649015329
        for rp in CANONICAL_RETURN_PERIODS:
            expected = -(math.sqrt(6.0) / math.pi) * (
                gamma + math.log(math.log(float(rp) / (float(rp) - 1.0)))
            )
            assert math.isclose(
                gumbel_frequency_factor(rp), expected, rel_tol=1e-12
            )
        for bad_rp in (1.0, 0.5, -2.0, float('nan'), float('inf'), True):
            with pytest.raises(ValueError, match='return_period_yrs'):
                gumbel_frequency_factor(bad_rp)

        assert format_rp_key(2.0) == 'return_period_2'
        assert format_rp_key(2.0000001) != 'return_period_2'
        assert format_rp_key(2.0000001) == 'return_period_2.0000001'
        with pytest.raises(ValueError, match='non-empty'):
            normalize_return_periods(())
        with pytest.raises(ValueError, match='non-empty'):
            compute_gumbel_return_periods(
                [100.0 + i for i in range(10)], return_periods=()
            )

    def test_extract_annual_maxima_and_gumbel_fit(self) -> None:
        """Verify UTC day deduplication, EV1 fitting, and fractional RPs."""
        assert (
            extract_annual_maxima(
                ['2020-01-01T00:00:00Z'] * 300,
                [150.0] * 300,
                min_valid_days=300,
            )
            == []
        )
        assert extract_annual_maxima(
            ['2020-01-01T23:00:00-05:00', '2020-01-01T10:00:00+00:00'],
            [320.0, 120.0],
            min_valid_days=2,
        ) == [320.0]
        for bad_min in (0, True):
            with pytest.raises(ValueError, match='min_valid_days'):
                extract_annual_maxima(
                    ['2020-01-01'], [10.0], min_valid_days=bad_min
                )

        times, values = [], []
        for year in range(2000, 2020):
            times.extend([f'{year}-05-01', f'{year}-08-01'])
            values.extend([100.0 + 15.0 * (year - 2000), 50.0])
        maxima = extract_annual_maxima(times, values, min_valid_days=2)
        assert len(maxima) == 20
        assert maxima[0] == 100.0
        assert maxima[-1] == 385.0

        rp = compute_gumbel_return_periods(maxima)
        assert rp is not None
        levels = [rp[f'return_period_{t}'] for t in CANONICAL_RETURN_PERIODS]
        assert all(float(b) > float(a) for a, b in itertools.pairwise(levels))

        fit = ev1_fit_line(rp)
        assert fit is not None
        assert fit[0] > 0.0
        assert fit[1] > 0.0
        # Flat or decreasing return levels produce slope <= 0 -> None.
        assert (
            ev1_fit_line({'return_period_2': 100.0, 'return_period_5': 100.0})
            is None
        )
        assert (
            ev1_fit_line({'return_period_2': 200.0, 'return_period_5': 100.0})
            is None
        )

        assert compute_gumbel_return_periods([100.0] * 15) is None
        assert compute_gumbel_return_periods([0.0] * 15) is None
        with pytest.raises(ValueError, match='non-negative'):
            compute_gumbel_return_periods([-5.0, *([100.0] * 10)])

        frac = compute_gumbel_return_periods(
            [200.0 + 30.0 * i for i in range(15)],
            return_periods=(1.5, 2.5, 10.0),
        )
        assert frac is not None
        assert set(frac) == {
            'return_period_1.5',
            'return_period_2.5',
            'return_period_10',
        }
        assert (
            frac['return_period_10']
            > frac['return_period_2.5']
            > frac['return_period_1.5']
        )

    def test_known_return_levels_ev1_interpolation_and_thresholds(self) -> None:
        """Verify EV1 interpolation, inverse RP estimation, & threshold map."""
        rp_dict = compute_gumbel_return_periods(
            [1000.0 + 100.0 * i for i in range(20)]
        )
        assert rp_dict is not None
        levels = known_return_levels(rp_dict)
        assert len(levels) == len(CANONICAL_RETURN_PERIODS)
        for rp, q_val in levels:
            interp_q = gumbel_quantile_from_return_periods(rp_dict, rp)
            assert interp_q is not None
            assert math.isclose(interp_q, q_val, abs_tol=0.5)
            est_rp = estimate_return_period_years(q_val, rp_dict)
            assert est_rp is not None
            assert math.isclose(est_rp, rp, rel_tol=0.05)

        rp = {
            'return_period_2': 500.0,
            'return_period_5': 750.0,
            'return_period_20': 1100.0,
            'return_period_100': 1600.0,
        }
        th = thresholds_from_return_periods(rp, source='unit_test')
        assert th == {
            'warning_2yr': 500.0,
            'danger_5yr': 750.0,
            'extreme_20yr': 1100.0,
            'extreme_100yr': 1600.0,
            'source': 'unit_test',
            'unit': 'm³/s',
        }
        assert thresholds_from_return_periods(None) is None
        assert (
            thresholds_from_return_periods({'return_period_2': 500.0}) is None
        )
        assert (
            thresholds_from_return_periods({**rp, 'return_period_100': 0.0})
            is None
        )

    def test_classify_exceedance_tiers_and_malformed_ladders(self) -> None:
        """Verify scientific tiers and UNKNOWN on ties, missing 2yr, or <=0."""
        assert 'offline fallback' not in UNASSESSED_LABEL.lower()
        rp = {
            'return_period_2': 100.0,
            'return_period_5': 200.0,
            'return_period_20': 400.0,
            'return_period_100': 600.0,
        }
        for flow, rank, risk, rp_label in (
            (50.0, 0, 'NORMAL', '< 2-yr'),
            (120.0, 1, 'WARNING', '≥ 2-yr'),
            (220.0, 2, 'SEVERE', '≥ 5-yr'),
            (450.0, 3, 'EXTREME', '≥ 20-yr'),
            (650.0, 4, 'EXTREME', '≥ 100-yr'),
        ):
            res = classify_exceedance(flow, rp)
            assert (res['rank'], res['risk_level'], res['return_period']) == (
                rank,
                risk,
                rp_label,
            )
            assert 'color' not in res

        for peak, bad_rp in (
            (None, rp),
            (-10.0, rp),
            (float('nan'), rp),
            (float('inf'), rp),
            (50.0, {}),
            (50.0, None),
            (50.0, {'return_period_2': None, 'return_period_5': float('nan')}),
            (50.0, {'return_period_2': 0.0, 'return_period_5': 200.0}),
            (50.0, {'return_period_2': -5.0, 'return_period_5': 200.0}),
            (250.0, {'return_period_5': 200.0, 'return_period_20': 400.0}),
            (
                150.0,
                {
                    'return_period_2': 100.0,
                    'return_period_5': 100.0,
                    'return_period_20': 400.0,
                },
            ),
            (
                250.0,
                {
                    'return_period_2': 300.0,
                    'return_period_5': 150.0,
                    'return_period_20': 400.0,
                },
            ),
        ):
            res = classify_exceedance(peak, bad_rp)
            assert res['rank'] == -1
            assert res['risk_level'] == 'UNKNOWN'
            assert res['label'] == UNASSESSED_LABEL
            assert 'color' not in res

    def test_method_normalization_reanalysis_generators_and_degenerate(
        self,
    ) -> None:
        """Verify method normalization, single-pass generators, & dry cells."""
        assert normalize_return_period_method('EV1') == 'gumbel'
        assert normalize_return_period_method(' GEMA ') == 'gema'
        assert normalize_return_period_method('weibull') == 'weibull'
        with pytest.raises(ValueError, match='Unsupported return period'):
            normalize_return_period_method('bogus')
        with pytest.raises(TypeError, match='must be a string'):
            normalize_return_period_method(42)  # type: ignore[arg-type]

        # Single-pass generators work in summarize_reanalysis_return_periods.
        gen_times, gen_vals = build_daily_discharge_series(
            start_year=2008, n_years=12
        )
        summary = summarize_reanalysis_return_periods(
            (t for t in gen_times), (v for v in gen_vals), method='gumbel'
        )
        assert summary is not None
        assert summary['years_of_record'] == 12
        assert summary['mean_flow'] is not None

        dates = pd.date_range('2010-01-01', '2021-12-31', freq='D')
        times = [d.strftime('%Y-%m-%d') for d in dates]
        for const_val in (0.0, 50.0):
            vals = [const_val] * len(times)
            for method in ('gema', 'gumbel', 'weibull'):
                assert (
                    summarize_reanalysis_return_periods(
                        times, vals, method=method
                    )
                    is None
                )

    def test_float_re_linear_time_bool_rejection_and_nat_skip(self) -> None:
        """Verify _FLOAT_RE has no ReDoS, bool rejection, and pd.NaT skip."""
        # Linear-time rejection of long digit prefix with trailing non-digit.
        evil = '1' * 10_000 + 'x'
        t0 = time.perf_counter()
        assert _FLOAT_RE.match(evil) is None
        assert parse_finite_float(evil) is None
        assert time.perf_counter() - t0 < 0.05

        # bool Series / arrays / lists rejected consistently across all methods.
        daily_idx = pd.date_range('2000-01-01', '2012-12-31', freq='D')
        bool_inputs: tuple[object, ...] = (
            pd.Series(
                np.ones(len(daily_idx), dtype=bool),
                index=daily_idx,
            ),
            pd.Series([True, False] * 6),
            pd.Series([True, *(100.0 + 10.0 * i for i in range(11))]),
            np.array([True, False] * 6, dtype=bool),
            [True, *(100.0 + 10.0 * i for i in range(11))],
        )
        for bad_series in bool_inputs:
            for method in ('gumbel', 'gema', 'weibull'):
                with pytest.raises(TypeError, match='real numeric flows'):
                    fit_return_periods(
                        bad_series,  # type: ignore[arg-type]
                        method=method,
                    )

        # pd.NaT and np.datetime64('NaT') skipped cleanly at min_valid_days=1.
        assert extract_annual_maxima(
            [pd.NaT, pd.Timestamp('2020-05-01'), np.datetime64('NaT')],
            [99_999.0, 250.0, 88_888.0],
            min_valid_days=1,
        ) == [250.0]

        nat_times: list[object] = [
            pd.Timestamp(f'{yr}-05-01') for yr in range(2005, 2017)
        ]
        nat_vals = [100.0 + 25.0 * i for i in range(len(nat_times))]
        nat_times.append(pd.NaT)
        nat_vals.append(999_999.0)
        summary = summarize_reanalysis_return_periods(
            nat_times, nat_vals, method='gumbel', min_valid_days=1
        )
        assert summary is not None
        assert summary['years_of_record'] == 12
        assert summary['mean_flow'] == pytest.approx(237.5)
