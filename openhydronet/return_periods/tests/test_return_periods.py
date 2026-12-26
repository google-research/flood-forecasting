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

"""Unit and benchmark tests for the ``openhydronet.return_periods`` package.

Includes verification against the published USGS Bulletin 17C Appendix 10
case studies (Moose River at Victory, VT and Orestimba Creek near Newman, CA)
and the USGS ``MGBT`` reference implementation (Cohn et al., 2013).
"""

import datetime
import pathlib
import subprocess
import sys
import warnings
from collections.abc import Callable
from typing import override

import matplotlib as mpl

mpl.use('Agg')

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from numpy.typing import ArrayLike, NDArray

import openhydronet.return_periods as rp_pkg
from openhydronet.return_periods import (
    PLOTTING_POSITION_TYPES,
    BaseFitter,
    DistributionParameterError,
    DuplicateIndexError,
    GEMAFitter,
    GrubbsBeckTester,
    InvalidFlowValueError,
    LogLogTrendFitter,
    MultipleGrubbsBeckTester,
    NotEnoughDataError,
    ReturnPeriodCalculator,
    ReturnPeriodError,
    SimpleLogPearson3Fitter,
    bulletin17b_station_skew_mse,
    empirical_pdf,
    extract_annual_maximums,
    extract_n_highest_peaks,
    extract_peaks_by_separation_and_threshold,
    mgbt_order_statistic_pvalue,
    pearson3_cdf,
    pearson3_invcdf,
    pearson3_parameters_from_moments,
    pearson3_pmf,
    sample_moments,
    simple_empirical_plotting_position,
    threshold_exceedance_empirical_plotting_position,
    weighted_skew,
)
from openhydronet.return_periods.generalized_expected_moments_algorithm import (
    _MAX_SKEW,
    _gamma_standardized_moments,
    _wilson_hilferty_standardized_moments,
)
from openhydronet.return_periods.grubbs_beck_tester import (
    scipy_stats as mgbt_scipy_stats,
)
from openhydronet.return_periods.plotting_utilities import (
    exceedance_probability_plot,
    histogram_plot,
    hydrograph_plot,
    return_periods_plot,
)

_TEST_DATA_DIR = pathlib.Path(__file__).resolve().parent / 'test_data'


def _read_peak_csv(filename: str) -> pd.Series:
    """Read an example peak-flow CSV into an integer-year-indexed Series."""
    df = pd.read_csv(_TEST_DATA_DIR / filename)
    return pd.Series(
        df['Peak Flow'].to_numpy(dtype=float),
        index=df['Year'].to_numpy(dtype=int),
        dtype=float,
    )


@pytest.fixture(scope='module')
def moose_peaks() -> pd.Series:
    """Full 75-year Moose River annual peak series (1947-2021)."""
    return _read_peak_csv('moose_river_example_data.csv')


@pytest.fixture(scope='module')
def moose_1947_2014(moose_peaks: pd.Series) -> pd.Series:
    """Bulletin 17C Table 10-2 Moose River record (1947-2014, 68 years)."""
    return moose_peaks.iloc[:68]


@pytest.fixture(scope='module')
def orestimba_peaks() -> pd.Series:
    """Bulletin 17C Example 2 Orestimba Creek annual peak series (82 years)."""
    return _read_peak_csv('orestimba_creek_example_data.csv')


@pytest.fixture(scope='module')
def synthetic_hydrograph() -> pd.Series:
    """Create a 3-year daily hydrograph with known annual and POT peaks."""
    dates = pd.date_range('2018-01-01', '2020-12-31', freq='D')
    series = pd.Series(np.full(len(dates), 10.0), index=dates)
    series.loc['2018-03-15'] = 500.0
    series.loc['2018-11-20'] = 300.0
    series.loc['2019-04-10'] = 800.0
    series.loc['2020-02-05'] = 650.0
    return series


class _DummyFitter(BaseFitter):
    """Concrete subclass of BaseFitter for testing base validation logic."""

    @override
    def exceedance_probabilities_from_flow_values(
        self,
        flows: ArrayLike,
    ) -> NDArray[np.float64]:
        return np.asarray(flows, dtype=float)

    @override
    def flow_values_from_exceedance_probabilities(
        self,
        exceedance_probabilities: ArrayLike,
    ) -> NDArray[np.float64]:
        return self._check_exceedance_probabilities(exceedance_probabilities)


@pytest.mark.unit
class TestBaseFitter:
    """Tests for ``BaseFitter`` data validation and transformations."""

    @pytest.mark.parametrize(
        ('data', 'expected_exception'),
        [
            ([0, 1, 2, 3, 4], NotEnoughDataError),
            ([-1, 1, 2, 3, 4, 5], InvalidFlowValueError),
            ([np.nan, 1, 2, 3, 4, 5], InvalidFlowValueError),
            ([np.inf, 1, 2, 3, 4, 5], InvalidFlowValueError),
            ([-np.inf, 1, 2, 3, 4, 5], InvalidFlowValueError),
        ],
    )
    def test_invalid_or_insufficient_data(
        self,
        data: list[float],
        expected_exception: type[ReturnPeriodError],
    ) -> None:
        """Verify negative, NaN/inf, or <5 positive flows raise errors."""
        with pytest.raises(expected_exception):
            _DummyFitter(data=data)
        assert issubclass(expected_exception, ReturnPeriodError)

    @pytest.mark.parametrize('log_transform', [True, False])
    def test_transform_and_untransform(self, *, log_transform: bool) -> None:
        """Verify transformations, defensive copy, and NaN/overflow guards."""
        raw = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        positive_data = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
        fitter = _DummyFitter(data=raw, log_transform=log_transform)
        # Mutating caller array must not alias fitter.raw_sample.
        raw[0] = -999.0
        assert fitter.raw_sample[0] == 0.0

        assert fitter.record_length == 5
        assert fitter.total_record_length == 6
        assert fitter.num_zero_flows == 1
        assert fitter.pilf_threshold == 0.0

        expected_transformed = (
            np.log10(positive_data) if log_transform else positive_data
        )
        np.testing.assert_allclose(
            fitter.transformed_sample, expected_transformed
        )
        np.testing.assert_allclose(
            fitter._untransform_data(fitter.transformed_sample),  # noqa: SLF001
            positive_data,
        )
        # All-NaN untransform raises cleanly without All-NaN RuntimeWarning.
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            with pytest.raises(DistributionParameterError, match='NaN'):
                fitter._untransform_data(np.array([np.nan]))  # noqa: SLF001

    @pytest.mark.parametrize(
        'bad_probs',
        [
            [0.0, 0.5],
            [0.5, 1.0],
            [-0.1, 0.5],
            [0.5, 1.1],
            [np.nan, 0.5],
            [np.inf, 0.5],
            [1e-17],
        ],
    )
    def test_check_exceedance_probabilities_rejects_out_of_bounds(
        self,
        bad_probs: list[float],
    ) -> None:
        """Verify exceedance probabilities outside (0, 1) raise ValueError."""
        fitter = _DummyFitter(data=[1, 2, 3, 4, 5])
        with pytest.raises(ValueError, match=r'[Ee]xceedance probabilit'):
            fitter.flow_values_from_exceedance_probabilities(bad_probs)


@pytest.mark.unit
class TestTheoreticalDistributionUtilities:
    """Tests for Pearson Type III functions and ``SimpleLogPearson3Fitter``."""

    @pytest.mark.parametrize(
        'moments',
        [
            [0.0, 0.0, 0.1],
            [0.0, -1.0, 0.1],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1e-200],
            [0.0, 1.0, 1e200],
            [np.nan, 1.0, 0.1],
            [0.0, np.nan, 0.1],
            [0.0, 1.0, np.nan],
            [np.inf, 1.0, 0.1],
            [0.0, np.inf, 0.1],
            [0.0, 1.0, -np.inf],
        ],
    )
    def test_invalid_pearson3_parameters(self, moments: list[float]) -> None:
        """Verify invalid std, zero/subnormal skew, or inf raises error."""
        with pytest.raises(DistributionParameterError):
            pearson3_parameters_from_moments(moments=moments)

    def test_wrong_moments_length(self) -> None:
        """Verify moments tuple of length != 3 raises ValueError."""
        with pytest.raises(ValueError, match='3 moments'):
            pearson3_parameters_from_moments(moments=[1.0, 2.0])

    @pytest.mark.parametrize(
        ('moments', 'expected_params'),
        [
            ([0.0, 1.0, 1.0], (-2.0, 4.0, 0.5)),
            ([0.0, 1.0, -1.0], (2.0, 4.0, -0.5)),
        ],
    )
    def test_pearson3_parameters_from_moments(
        self,
        moments: list[float],
        expected_params: tuple[float, float, float],
    ) -> None:
        """Verify moment-to-parameter conversion for pos. & neg. skew."""
        params = pearson3_parameters_from_moments(moments=moments)
        np.testing.assert_allclose(params, expected_params)

    def test_pearson3_cdf_invcdf_roundtrip_and_small_skew_normal_limit(
        self,
    ) -> None:
        """Verify roundtrip, near-zero-skew monotonicity, & Normal limit."""
        percentiles = np.linspace(0.05, 0.95, 19)
        for skew in (0.6, -0.6, 1e-4, -1e-4, 1e-6, -1e-6, 1e-20, -1e-20):
            moments = (3.2, 0.4, skew)
            quantiles = pearson3_invcdf(
                percentiles=percentiles, moments=moments
            )
            recovered = pearson3_cdf(values=quantiles, moments=moments)
            np.testing.assert_allclose(recovered, percentiles, rtol=1e-6)

        # Tiny skew matches Normal(3.0, 1.0) without gamma cancellation.
        np.testing.assert_allclose(
            pearson3_cdf([2.0, 3.0, 4.0], [3.0, 1.0, 1e-20]),
            [0.15865525, 0.5, 0.84134475],
            atol=1e-6,
        )

        # Near-zero skew (|skew| = 1e-4) stays strictly monotonic in far tail
        # and avoids mean/tau cancellation at large mean.
        tail_rps = np.array([1e5, 2e5, 3e5, 4e5, 5e5, 1e6])
        near_sym = 10.0 ** np.array(
            [-1.5, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 1.5 - 1e-5]
        )
        q_tail = GEMAFitter(near_sym).flow_values_from_exceedance_probabilities(
            1.0 / tail_rps
        )
        assert np.all(np.diff(q_tail) > 0.0)
        np.testing.assert_allclose(
            pearson3_invcdf(0.99, (1e12, 1.0, 1e-4)) - 1e12,
            pearson3_invcdf(0.99, (0.0, 1.0, 1e-4)),
            atol=1e-4,
        )
        # Smooth transition across WH/gamma boundary at |skew| = 2e-3.
        np.testing.assert_allclose(
            pearson3_invcdf(0.9999, (0.0, 1.0, 1.9999e-3)),
            pearson3_invcdf(0.9999, (0.0, 1.0, 2.0001e-3)),
            atol=1e-5,
        )

    def test_pearson3_cdf_clamps_outside_support(self) -> None:
        """Verify pearson3_cdf returns 0.0 / 1.0 outside support tau."""
        cdf_pos = pearson3_cdf(
            values=[-5.0, -2.0, 0.0], moments=[0.0, 1.0, 1.0]
        )
        assert not np.any(np.isnan(cdf_pos))
        assert cdf_pos[0] == 0.0
        assert cdf_pos[1] == 0.0

        cdf_neg = pearson3_cdf(values=[0.0, 2.0, 5.0], moments=[0.0, 1.0, -1.0])
        assert not np.any(np.isnan(cdf_neg))
        assert cdf_neg[1] == 1.0
        assert cdf_neg[2] == 1.0

    def test_pearson3_pmf_and_edge_validation(self) -> None:
        """Verify pearson3_pmf matches CDF diffs and rejects unsorted edges."""
        bins = np.linspace(-1.99, 10.0, 25)
        pmf = pearson3_pmf(bin_edges=bins, moments=[0.0, 1.0, 1.0])
        assert len(pmf) == len(bins) - 1
        assert np.all(pmf >= 0.0)
        np.testing.assert_allclose(
            np.sum(pmf),
            pearson3_cdf([10.0], [0.0, 1.0, 1.0])[0]
            - pearson3_cdf([-1.99], [0.0, 1.0, 1.0])[0],
        )
        with pytest.raises(ValueError, match='monotonically'):
            pearson3_pmf(bin_edges=[4.0, 2.0], moments=[0.0, 1.0, 1.0])

    def test_sample_moments_and_constant_ulp_guard(self) -> None:
        """Verify Bulletin 17C moments and 1-ULP constant-array guard."""
        data = np.asarray([1.0, 2.0, 4.0, 7.0, 11.0])
        mean, std, skew = sample_moments(data)
        expected_std = np.sqrt(np.sum((data - 5.0) ** 2) / 4.0)
        expected_skew = (5.0 / (4.0 * 3.0)) * np.sum(
            ((data - 5.0) / expected_std) ** 3
        )
        np.testing.assert_allclose(
            (mean, std, skew), (5.0, expected_std, expected_skew)
        )
        # Constant log10(3.0)*7 must have exact 0.0 std/skew despite ULP mean.
        assert sample_moments(np.log10([3.0] * 7))[1:] == (0.0, 0.0)
        # Extreme linear magnitude must stay finite with zero RuntimeWarnings.
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            m_big, s_big, g_big = sample_moments(
                [1e200, 2e200, 3e200, 4e200, 5e200]
            )
        assert np.all(np.isfinite((m_big, s_big, g_big)))
        with pytest.raises(InvalidFlowValueError):
            sample_moments([1.0, 2.0, np.inf, 4.0])

    def test_station_skew_mse_and_weighted_skew_validation(self) -> None:
        """Verify invalid record lengths, extreme MSEs, & non-finite skew."""
        with pytest.raises(ValueError, match='record_length'):
            bulletin17b_station_skew_mse(0, 0.5)
        with pytest.raises(ValueError, match='finite'):
            bulletin17b_station_skew_mse(20, np.nan)
        np.testing.assert_allclose(
            weighted_skew(0.5, 1e308, 0.5, 1e308), 0.5, rtol=1e-12
        )
        np.testing.assert_allclose(
            weighted_skew(2.0, 1e308, 2.0, 1e308), 2.0, rtol=1e-12
        )
        for bad in (
            (np.nan, 0.1, 0.2, 0.1),
            (0.5, 0.1, np.nan, 0.1),
            (0.5, 0.1, 0.2, np.nan),
            (0.5, 0.1, 0.2, np.inf),
            (0.5, 0.1, np.inf, 0.1),
            (0.5, 0.0, 0.2, 0.1),
        ):
            with pytest.raises(ValueError, match=r'finite|positive'):
                weighted_skew(*bad)

    @pytest.mark.parametrize(
        ('fitter_cls', 'rtol'),
        [
            (SimpleLogPearson3Fitter, 1e-6),
            (LogLogTrendFitter, 1e-5),
        ],
    )
    def test_zero_flow_jennings_benson_and_linear_nonnegativity(
        self,
        orestimba_peaks: pd.Series,
        fitter_cls: type[BaseFitter],
        rtol: float,
    ) -> None:
        """Verify Jennings-Benson adjustment and non-negative quantiles."""
        fitter = fitter_cls(data=orestimba_peaks)
        p_pos = 70.0 / 82.0
        np.testing.assert_allclose(
            fitter.flow_values_from_exceedance_probabilities(
                [p_pos, 0.90, 0.99]
            ),
            [0.0, 0.0, 0.0],
        )
        aeps = np.asarray([0.50, 0.20, 0.10, 0.04, 0.02, 0.01, 0.002])
        q_est = fitter.flow_values_from_exceedance_probabilities(aeps)
        assert np.all(q_est > 0.0)
        np.testing.assert_allclose(
            fitter.exceedance_probabilities_from_flow_values(q_est),
            aeps,
            rtol=rtol,
        )
        np.testing.assert_allclose(
            fitter.exceedance_probabilities_from_flow_values([0.0]),
            [p_pos],
            rtol=1e-12,
        )

        # Linear space (log_transform=False) must stay non-negative, monotonic,
        # and right-continuous at Q = 0.0.
        lin_fitter = fitter_cls(data=orestimba_peaks, log_transform=False)
        lin_aeps = [0.01, 0.1, 0.5, 0.7, 0.8, 0.85, 0.86, 0.95]
        q_lin = lin_fitter.flow_values_from_exceedance_probabilities(lin_aeps)
        assert np.all(q_lin >= 0.0)
        assert np.all(np.diff(q_lin) <= 0.0)
        p_near_zero = lin_fitter.exceedance_probabilities_from_flow_values(
            [0.0, 1e-12]
        )
        np.testing.assert_allclose(p_near_zero[0], p_near_zero[1], rtol=1e-6)
        assert 0.0 < p_near_zero[0] <= p_pos

    @pytest.mark.parametrize(
        'fitter_cls',
        [SimpleLogPearson3Fitter, LogLogTrendFitter, GEMAFitter],
    )
    @pytest.mark.parametrize('const_data', [[100.0] * 5, [3.0] * 7, [7.0] * 5])
    def test_fitters_reject_constant_data(
        self,
        fitter_cls: type[BaseFitter],
        const_data: list[float],
    ) -> None:
        """Verify all fitters reject constant arrays including 1-ULP cases."""
        with pytest.raises(DistributionParameterError):
            fitter_cls(data=const_data)

    @pytest.mark.parametrize(
        'fitter_cls',
        [SimpleLogPearson3Fitter, GEMAFitter],
    )
    @pytest.mark.parametrize(
        ('rs', 'mse'),
        [
            (0.2, None),
            (None, 0.2),
            (np.nan, 0.1),
            (0.1, np.nan),
            (0.1, np.inf),
            (np.inf, 0.1),
        ],
    )
    def test_fitters_reject_invalid_regional_skew(
        self,
        moose_1947_2014: pd.Series,
        fitter_cls: type[SimpleLogPearson3Fitter | GEMAFitter],
        rs: float | None,
        mse: float | None,
    ) -> None:
        """Verify mismatched or non-finite regional skew inputs raise."""
        with pytest.raises(ValueError, match=r'regional_skew'):
            fitter_cls(
                data=moose_1947_2014,
                regional_skew=rs,
                regional_skew_mse=mse,
            )


@pytest.mark.unit
class TestEmpiricalDistributionUtilities:
    """Tests for empirical plotting positions and ``LogLogTrendFitter``."""

    def test_empirical_pdf_and_bounds(self) -> None:
        """Verify empirical_pdf normalizes bins and validates inputs."""
        data = np.linspace(0.0, 100.0, 101)
        hist, bin_edges = empirical_pdf(data, num_bins=10)
        assert len(hist) == 10
        assert len(bin_edges) == 11
        np.testing.assert_allclose(np.sum(hist), 1.0)
        with pytest.raises(ValueError, match='finite'):
            empirical_pdf([1.0, np.nan, 3.0])
        with pytest.raises(ValueError, match='num_bins'):
            empirical_pdf(data, num_bins=5_000_000)
        for bad_bins in (np.nan, 2.5, True):
            with pytest.raises(ValueError, match='num_bins'):
                empirical_pdf(data, num_bins=bad_bins)  # type: ignore[arg-type]

    @pytest.mark.parametrize('plotting_type', list(PLOTTING_POSITION_TYPES))
    def test_simple_empirical_plotting_position_monotonicity(
        self,
        plotting_type: str,
    ) -> None:
        """Verify sorted data is ascending and exceedance probs descending."""
        data = [100.0, 10.0, 50.0, 50.0, 200.0, 5.0, 50.0]
        sorted_data, probs = simple_empirical_plotting_position(
            data=data,
            plotting_position_type=plotting_type,
        )
        assert np.all(np.diff(sorted_data) >= 0)
        assert np.all(np.diff(probs) < 0)
        assert np.all((probs > 0.0) & (probs < 1.0))

    def test_threshold_exceedance_plotting_position_scalar_and_multi(
        self,
    ) -> None:
        """Verify Hirsch-Stedinger positions for scalar & multi-threshold."""
        data = np.asarray([10.0, 20.0, 30.0, 100.0, 200.0, 300.0, 400.0, 500.0])
        s1, p1 = simple_empirical_plotting_position(data, 'weibull')
        s2, p2 = threshold_exceedance_empirical_plotting_position(
            data, thresholds=0.0, plotting_position_type='weibull'
        )
        np.testing.assert_allclose(s1, s2)
        np.testing.assert_allclose(p1, p2)

        s_pilf, p_pilf = threshold_exceedance_empirical_plotting_position(
            data, thresholds=100.0, plotting_position_type='weibull'
        )
        np.testing.assert_allclose(s_pilf, np.sort(data))
        assert np.all(p_pilf[3:] < 0.625)
        assert np.all(p_pilf[:3] > 0.625)
        assert np.all(np.diff(p_pilf) < 0)

        # Multi-threshold historical (80y, T=500) + systematic (20y, T=0):
        # Q=450 has exact Hirsch-Stedinger p = 0.05 + 0.95*(1/19) = 0.10.
        all_q = np.concatenate(
            [
                [600.0, 700.0, 800.0],
                np.zeros(77),
                [550.0, 650.0],
                np.linspace(50.0, 450.0, 18),
            ]
        )
        all_t = np.concatenate([np.full(80, 500.0), np.zeros(20)])
        sd, pp = threshold_exceedance_empirical_plotting_position(all_q, all_t)
        idx_450 = int(np.where(sd == 450.0)[0][0])
        np.testing.assert_allclose(pp[idx_450], 0.10, atol=1e-12)
        finite_p = pp[np.isfinite(pp)]
        assert np.all((finite_p > 0.0) & (finite_p < 1.0))
        assert np.all(np.diff(finite_p) < 0.0)

        # Censored historical (80y, T=1000) + systematic w/ PILFs (20y, T=50):
        # all 78 censored historical years must remain NaN, and perceptible
        # probabilities must be strictly descending.
        hist_q = np.concatenate([[1200.0, 1500.0], np.zeros(78)])
        sys_q = np.concatenate(
            [[10.0, 20.0, 30.0, 40.0], np.linspace(60, 800, 16)]
        )
        sd2, pp2 = threshold_exceedance_empirical_plotting_position(
            np.concatenate([hist_q, sys_q]),
            np.concatenate([np.full(80, 1000.0), np.full(20, 50.0)]),
        )
        assert int(np.sum(np.isnan(pp2))) == 78
        assert np.all(np.diff(pp2[np.isfinite(pp2)]) < 0.0)

        # -inf systematic thresholds are preserved; +inf gap years stay NaN.
        _, pp_inf = threshold_exceedance_empirical_plotting_position(
            [10.0, 20.0, 150.0, 50.0, 200.0],
            [-np.inf, -np.inf, -np.inf, 100.0, 100.0],
        )
        np.testing.assert_allclose(
            pp_inf, [0.80, 0.60, np.nan, 0.26666667, 0.13333333], atol=1e-6
        )
        _, pp_gap = threshold_exceedance_empirical_plotting_position(
            [0.0, 10.0, 60.0, 80.0, 200.0],
            [np.inf, 50.0, 50.0, 50.0, 50.0],
        )
        assert np.isnan(pp_gap[0])
        assert np.all(np.diff(pp_gap[np.isfinite(pp_gap)]) < 0.0)
        assert sd2.size == 100

    def test_log_log_trend_fitter_roundtrip_overflow_and_zero_slope(
        self,
        moose_peaks: pd.Series,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify LogLogTrendFitter roundtrip, scaling, & slope guard."""
        fitter = LogLogTrendFitter(data=moose_peaks)
        probs = np.linspace(0.05, 0.95, 10)
        flows = fitter.flow_values_from_exceedance_probabilities(probs)
        np.testing.assert_allclose(
            fitter.exceedance_probabilities_from_flow_values(flows),
            probs,
            rtol=1e-5,
        )
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            extreme_p = fitter.exceedance_probabilities_from_flow_values([1e50])
            # Shifted, huge, and tiny linear datasets fit without warnings.
            for lin_data in (
                [1e10, 1e10 + 1.0, 1e10 + 2.0, 1e10 + 3.0, 1e10 + 4.0],
                [1e300, 2e300, 3e300, 4e300, 5e300],
                [1e-305, 2e-305, 3e-305, 4e-305, 5e-305],
            ):
                lf = LogLogTrendFitter(data=lin_data, log_transform=False)
                assert lf.slope > 0.0
            with pytest.raises(DistributionParameterError):
                LogLogTrendFitter(
                    data=[1e10, 1e10, 1e10, 1e10, 1e10 + 1e-5],
                    log_transform=False,
                )
            tiny_f = LogLogTrendFitter(
                data=[1e-5, 2e-5, 3e-5, 4e-5, 5e-5], log_transform=False
            )
            assert np.isfinite(
                tiny_f.exceedance_probabilities_from_flow_values([1e305])
            ).all()
        assert np.isfinite(extreme_p).all()

        monkeypatch.setattr(np, 'polyfit', lambda *_args, **_kwargs: (0.0, 0.5))
        with pytest.raises(DistributionParameterError, match='slope'):
            LogLogTrendFitter(data=[10.0, 20.0, 30.0, 40.0, 50.0])


@pytest.mark.unit
class TestGrubbsBeckAndMGBT:
    """Tests for ``MultipleGrubbsBeckTester`` and ``GrubbsBeckTester``."""

    def test_mgbt_single_order_statistic_pvalue_and_extreme_omega(self) -> None:
        """Verify orthogonal-t p-values on Orestimba and extreme +/-1e200."""
        np.testing.assert_allclose(
            mgbt_order_statistic_pvalue(n=82, r=30, omega=-2.04091670),
            0.0006675,
            rtol=1e-3,
        )
        np.testing.assert_allclose(
            mgbt_order_statistic_pvalue(n=82, r=31, omega=-1.70491268),
            0.0400,
            rtol=1e-2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            assert mgbt_order_statistic_pvalue(50, 1, -1e200) < 1e-6
            assert mgbt_order_statistic_pvalue(50, 1, 1e200) > 1.0 - 1e-6
            assert mgbt_order_statistic_pvalue(20, 1, -1e308) < 1e-6

    @pytest.mark.parametrize(
        ('n', 'r', 'omega'),
        [
            (2, 1, -1.0),
            (10, 0, -1.0),
            (10, 9, -1.0),
            (10, 10, -1.0),
            (10, 1, np.nan),
            (10, 1, np.inf),
        ],
    )
    def test_mgbt_order_statistic_pvalue_validates_bounds(
        self,
        n: int,
        r: int,
        omega: float,
    ) -> None:
        """Verify mgbt_order_statistic_pvalue rejects invalid n, r, or omega."""
        with pytest.raises(ValueError, match='must'):
            mgbt_order_statistic_pvalue(n=n, r=r, omega=omega)

    def test_mgbt_quadrature_small_sample_and_nonfinite_raises(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify n=5,6 MGBT succeeds and non-finite quadrature raises."""
        assert 0.0 < mgbt_order_statistic_pvalue(n=5, r=2, omega=-2.0) < 1.0
        assert 0.0 < mgbt_order_statistic_pvalue(n=6, r=3, omega=-2.0) < 1.0

        monkeypatch.setattr(
            mgbt_scipy_stats.nct,
            'sf',
            lambda x, **_kwargs: np.full_like(x, np.nan, dtype=float),
        )
        with pytest.raises(DistributionParameterError, match='non-finite'):
            mgbt_order_statistic_pvalue(n=10, r=1, omega=-2.0)

    def test_mgbt_moose_and_orestimba_benchmarks(
        self,
        moose_1947_2014: pd.Series,
        moose_peaks: pd.Series,
        orestimba_peaks: pd.Series,
    ) -> None:
        """Verify default raw-discharge MGBT on Moose River and Orestimba."""
        tester_68 = MultipleGrubbsBeckTester(data=moose_1947_2014)
        assert tester_68.klow == 0
        assert tester_68.threshold == -np.inf
        assert tester_68.pilf_threshold == 0.0
        assert len(tester_68.out_of_population_sample) == 0
        assert len(tester_68.in_population_sample) == 68

        assert MultipleGrubbsBeckTester(data=moose_peaks).klow == 0

        tester_o = MultipleGrubbsBeckTester(data=orestimba_peaks)
        assert tester_o.klow == 30
        assert tester_o.num_zero_flows == 12
        assert len(tester_o.out_of_population_sample) == 18
        assert len(tester_o.in_population_sample) == 52
        np.testing.assert_allclose(tester_o.pilf_threshold, 782.0, rtol=1e-6)
        np.testing.assert_allclose(10.0**tester_o.threshold, 782.0, rtol=1e-6)

    def test_mgbt_heavy_ties_constant_tail_and_zero_short_circuit(self) -> None:
        """Verify heavy lower ties, 1-ULP tails, and zero short-circuit."""
        # Heavy lower ties: klow == 0 must reset threshold to -inf.
        tied = np.concatenate([np.full(12, 10.0), np.linspace(1e3, 1e4, 10)])
        t_tied = MultipleGrubbsBeckTester(data=tied)
        assert t_tied.klow == 0
        assert t_tied.threshold == -np.inf
        assert t_tied.pilf_threshold == 0.0

        # 1-ULP constant upper tail must not trigger spurious censoring.
        assert MultipleGrubbsBeckTester(data=[2.97, *([3.0] * 7)]).klow == 0

        # Many zeros (>= n // 2) uses O(n_pos) PeakFQ Lu/Stedinger GB fallback
        # without quadrature, catching clear positive low outliers too.
        t_many_zeros = MultipleGrubbsBeckTester(
            data=[1.0, 2.0, 3.0, 4.0, 5.0],
            num_zero_flows=50_000,
            is_log_transformed=True,
        )
        assert t_many_zeros.klow == 50_000
        assert t_many_zeros.p_values.size == 0

        t_half_zeros_outlier = MultipleGrubbsBeckTester(
            data=[*([0.0] * 11), 0.47, 4.06, 7.38, 8.04, 8.16, 12.34, 12.34]
        )
        assert t_half_zeros_outlier.klow == 12
        assert t_half_zeros_outlier.p_values.size == 0
        np.testing.assert_allclose(
            t_half_zeros_outlier.pilf_threshold, 4.06, rtol=1e-6
        )

        # Huge log10 threshold guards pilf_threshold overflow cleanly.
        t_huge = MultipleGrubbsBeckTester(
            data=[1.0, *np.linspace(400.0, 408.0, 9)],
            is_log_transformed=True,
        )
        with pytest.raises(DistributionParameterError, match='float64'):
            _ = t_huge.pilf_threshold

        with pytest.raises(ValueError, match='num_zero_flows'):
            MultipleGrubbsBeckTester(
                data=[1.0, 2.0, 3.0, 4.0, 5.0],
                num_zero_flows=np.nan,  # type: ignore[arg-type]
            )

    def test_legacy_bulletin17b_grubbs_beck_tester(self) -> None:
        """Verify Bulletin 17B GrubbsBeckTester in raw & log10 modes."""
        rng = np.random.default_rng(42)
        in_pop_log = np.sort(rng.normal(loc=3.5, scale=0.15, size=19))
        tester_log = GrubbsBeckTester(
            data=np.concatenate([[1.5], in_pop_log]),
            is_log_transformed=True,
        )
        assert tester_log.klow == 1
        assert len(tester_log.out_of_population_sample) == 1
        assert tester_log.out_of_population_sample[0] == 1.5
        assert len(tester_log.in_population_sample) == 19
        assert tester_log.threshold == float(in_pop_log[0])

        # Default raw-discharge mode matches log10 mode with pilf_threshold.
        raw_flows = 10.0 ** np.concatenate([[1.5], in_pop_log])
        tester_raw = GrubbsBeckTester(data=raw_flows)
        assert tester_raw.klow == 1
        np.testing.assert_allclose(
            tester_raw.pilf_threshold, 10.0 ** float(in_pop_log[0]), rtol=1e-12
        )

        # Defensive copy prevents mutating internal state.
        in_copy = tester_raw.in_population_sample
        in_copy[0] = -999.0
        assert tester_raw.in_population_sample[0] != -999.0

        tester_no_outlier = GrubbsBeckTester(data=10.0**in_pop_log)
        assert tester_no_outlier.klow == 0
        assert len(tester_no_outlier.out_of_population_sample) == 0
        assert tester_no_outlier.threshold == -np.inf
        assert tester_no_outlier.pilf_threshold == 0.0


@pytest.mark.unit
class TestBulletin17CBenchmarksAndEMA:
    """End-to-end verification against USGS Bulletin 17C Appendix 10 tables."""

    def test_bulletin17c_example1_moose_river(
        self,
        moose_1947_2014: pd.Series,
    ) -> None:
        """Verify Moose River station/weighted skew against B17C Table 10-5."""
        fitter_station = GEMAFitter(data=moose_1947_2014)
        assert fitter_station.pilf_threshold == 0.0
        np.testing.assert_allclose(fitter_station.moments[2], 0.397, atol=1e-3)
        np.testing.assert_allclose(
            bulletin17b_station_skew_mse(68, fitter_station.moments[2]),
            0.101,
            atol=1e-3,
        )

        simple_fitter = SimpleLogPearson3Fitter(data=moose_1947_2014)
        np.testing.assert_allclose(
            fitter_station.moments, simple_fitter.moments, rtol=1e-10
        )

        aeps = [0.10, 0.04, 0.02, 0.01, 0.005, 0.002]
        published_q = [3261.0, 3911.0, 4422.0, 4957.0, 5519.0, 6313.0]
        np.testing.assert_allclose(
            fitter_station.flow_values_from_exceedance_probabilities(aeps),
            published_q,
            rtol=5e-4,
        )

        fitter_weighted = GEMAFitter(
            data=moose_1947_2014,
            regional_skew=0.44,
            regional_skew_mse=0.078,
        )
        np.testing.assert_allclose(fitter_weighted.moments[2], 0.421, atol=1e-3)

    def test_bulletin17c_example2_orestimba_creek(
        self,
        orestimba_peaks: pd.Series,
    ) -> None:
        """Verify Orestimba Creek PILF + EMA against Bulletin 17C Table 10-9."""
        fitter = GEMAFitter(data=orestimba_peaks)
        np.testing.assert_allclose(fitter.pilf_threshold, 782.0, rtol=1e-6)
        np.testing.assert_allclose(
            fitter.moments, (3.0227, 0.6821, -0.9291), atol=5e-4
        )

        aeps = [0.50, 0.20, 0.10, 0.04, 0.02, 0.01, 0.005, 0.002]
        published_q = [
            1339.0,
            4026.0,
            6328.0,
            9426.0,
            11690.0,
            13820.0,
            15800.0,
            18150.0,
        ]
        np.testing.assert_allclose(
            fitter.flow_values_from_exceedance_probabilities(aeps),
            published_q,
            rtol=5e-4,
        )

        fitter_b17b = GEMAFitter(
            data=orestimba_peaks, use_multiple_grubbs_beck=False
        )
        assert fitter_b17b.pilf_threshold > 0.0
        assert np.all(
            np.isfinite(
                fitter_b17b.flow_values_from_exceedance_probabilities(aeps)
            )
        )

    def test_gema_near_zero_skew_limit_cycle_and_narrow_interval(self) -> None:
        """Verify tiny skew, B17B |G|=0.90 discontinuity, & narrow intervals."""
        symmetric_in_pop = np.linspace(2.5, 4.5, 41)
        fitter_zero = GEMAFitter(
            data=10.0 ** np.concatenate([[0.5, 0.6], symmetric_in_pop])
        )
        assert np.all(np.isfinite(fitter_zero.moments))
        assert np.all(
            np.isfinite(
                fitter_zero.flow_values_from_exceedance_probabilities(
                    [0.5, 0.1, 0.01]
                )
            )
        )

        # Opposing regional skew near |G| = 0.90 must converge cleanly.
        d = (
            np.array([1.0, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.6, 2.0, 2.6, 3.5])
            ** 0.68
        )
        fitter_lc = GEMAFitter(
            np.concatenate([[0.0, 0.0], 10.0**d]),
            regional_skew=-0.5,
            regional_skew_mse=0.05,
        )
        assert np.all(np.isfinite(fitter_lc.moments))

        # Narrow finite interval in linear EMA must stay variance-positive.
        fitter_narrow = GEMAFitter(
            [0.0, 1e-4, *np.linspace(100.0, 1000.0, 10)],
            log_transform=False,
            use_multiple_grubbs_beck=False,
        )
        assert np.all(np.isfinite(fitter_narrow.moments))

        # Singular lower=0 interval with alpha < 1 (skew = 9) must use exact
        # gamma ratios instead of GL-8 polynomial quadrature.
        z1, z2, _ = _gamma_standardized_moments(
            x_low=np.array([-np.inf]),
            x_high=np.array([-2.0 / 9.0 + 4.5 * 0.00099]),
            z_low=np.array([-np.inf]),
            z_high=np.array([-2.0 / 9.0 + 4.5 * 0.00099]),
            moments=(0.0, 1.0, 9.0),
        )
        assert np.isfinite(z1[0])
        assert z2[0] >= z1[0] ** 2

    def test_zero_flow_scale_invariance_and_linear_scaling(
        self,
        orestimba_peaks: pd.Series,
    ) -> None:
        """Verify scale invariance in log space and large/tiny linear scales."""
        orest = orestimba_peaks.to_numpy()
        scale = 1e-6
        fitter_cfs = GEMAFitter(data=orest)
        fitter_scaled = GEMAFitter(data=orest * scale)

        assert isinstance(fitter_cfs.outlier_tester, MultipleGrubbsBeckTester)
        assert isinstance(
            fitter_scaled.outlier_tester, MultipleGrubbsBeckTester
        )
        assert fitter_cfs.num_pilfs == 30
        assert fitter_cfs.outlier_tester.klow == 30
        assert fitter_scaled.outlier_tester.klow == 30
        np.testing.assert_allclose(
            fitter_cfs.outlier_tester.p_values,
            fitter_scaled.outlier_tester.p_values,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            fitter_cfs.moments[1:], fitter_scaled.moments[1:], rtol=1e-12
        )
        aeps = [0.5, 0.1, 0.01, 0.002]
        np.testing.assert_allclose(
            fitter_scaled.flow_values_from_exceedance_probabilities(aeps),
            fitter_cfs.flow_values_from_exceedance_probabilities(aeps) * scale,
            rtol=1e-11,
        )

        # Linear-space EMA must converge across extreme discharge scales.
        for lin_scale in (1e-10, 1e4, 1e7):
            assert np.all(
                np.isfinite(
                    GEMAFitter(orest * lin_scale, log_transform=False).moments
                )
            )

    def test_gema_exceedance_probabilities_allows_zero_flow(
        self,
        orestimba_peaks: pd.Series,
    ) -> None:
        """Verify GEMAFitter returns 1.0 for Q=0 and evaluates LP-III on Q>0."""
        fitter = GEMAFitter(data=orestimba_peaks)
        probs = fitter.exceedance_probabilities_from_flow_values(
            [0.0, 10.0, 100.0]
        )
        assert probs.shape == (3,)
        assert probs[0] == 1.0
        assert 0.0 < probs[2] < probs[1] < 1.0

        with pytest.raises(InvalidFlowValueError):
            fitter.exceedance_probabilities_from_flow_values([-1.0, 10.0])

    def test_gema_log_transform_false_with_and_without_pilfs(
        self,
        moose_1947_2014: pd.Series,
        orestimba_peaks: pd.Series,
    ) -> None:
        """Verify GEMAFitter(log_transform=False) sets linear PILF bounds."""
        gema_lin = GEMAFitter(data=moose_1947_2014, log_transform=False)
        simple_lin = SimpleLogPearson3Fitter(
            data=moose_1947_2014, log_transform=False
        )
        assert not gema_lin.log_transform
        assert gema_lin.pilf_threshold == 0.0
        np.testing.assert_allclose(
            gema_lin.moments, simple_lin.moments, rtol=1e-10
        )

        gema_orest_lin = GEMAFitter(data=orestimba_peaks, log_transform=False)
        assert isinstance(
            gema_orest_lin.outlier_tester, MultipleGrubbsBeckTester
        )
        assert gema_orest_lin.num_pilfs == 30
        assert gema_orest_lin.outlier_tester.klow == 30
        np.testing.assert_allclose(
            gema_orest_lin.pilf_threshold, 782.0, rtol=1e-6
        )
        assert gema_orest_lin._pilf_low_bound == 0.0  # noqa: SLF001
        aeps = np.asarray([0.5, 0.2, 0.1, 0.01])
        q_lin = gema_orest_lin.flow_values_from_exceedance_probabilities(aeps)
        assert np.all(np.isfinite(q_lin))
        assert np.all(q_lin >= 0.0)
        assert np.all(np.diff(q_lin) > 0.0)
        np.testing.assert_allclose(
            gema_orest_lin.exceedance_probabilities_from_flow_values(q_lin),
            aeps,
            rtol=1e-5,
        )
        p_lin = gema_orest_lin.exceedance_probabilities_from_flow_values(
            [0.0, 10.0, 100.0]
        )
        assert np.all((p_lin > 0.0) & (p_lin <= 1.0))

    def test_wilson_hilferty_upper_tail_yhi_nine_symmetry(self) -> None:
        """Verify Wilson-Hilferty upper tail does not zero finite yhi=9.0."""
        z_low = np.asarray([8.5, 8.9])
        z_high = np.asarray([9.0, 9.0])
        z1_pos, z2_pos, z3_pos = _wilson_hilferty_standardized_moments(
            z_low=z_low, z_high=z_high, skew=0.0
        )
        z1_neg, z2_neg, z3_neg = _wilson_hilferty_standardized_moments(
            z_low=-z_high, z_high=-z_low, skew=0.0
        )
        np.testing.assert_allclose(z1_pos, -z1_neg, rtol=1e-10)
        np.testing.assert_allclose(z2_pos, z2_neg, rtol=1e-10)
        np.testing.assert_allclose(z3_pos, -z3_neg, rtol=1e-10)
        assert np.all((z_low**2 <= z2_pos) & (z2_pos <= z_high**2))

    def test_gema_degenerate_variance_and_extreme_positive_skew(
        self,
        moose_1947_2014: pd.Series,
    ) -> None:
        """Verify EMA raises on degenerate variance & bounds extreme skew."""
        near_const = [100.0, 100.0, 100.0, 100.0, 100.0, 100.00001]
        with pytest.raises(DistributionParameterError, match='variance'):
            GEMAFitter(data=near_const)

        fitters = [
            GEMAFitter(data=np.asarray([10.0] * 99 + [1e12], dtype=float)),
            GEMAFitter(
                data=moose_1947_2014,
                regional_skew=500.0,
                regional_skew_mse=1e-6,
            ),
            GEMAFitter(
                data=moose_1947_2014,
                regional_skew=-500.0,
                regional_skew_mse=1e-6,
            ),
        ]
        for fitter in fitters:
            assert -_MAX_SKEW <= fitter.moments[2] <= _MAX_SKEW
            q = fitter.flow_values_from_exceedance_probabilities(
                [0.5, 0.1, 0.01]
            )
            assert np.all(np.isfinite(q))

        with pytest.raises(DistributionParameterError, match='float64'):
            fitters[1]._untransform_data(np.asarray([400.0]))  # noqa: SLF001
        with pytest.raises(DistributionParameterError):
            SimpleLogPearson3Fitter(
                data=moose_1947_2014,
                regional_skew=1e300,
                regional_skew_mse=0.1,
            )


@pytest.mark.unit
class TestExtractPeaksUtilities:
    """Tests for ``extract_peaks_utilities`` functions."""

    def test_extract_annual_maximums_calendar_water_year_and_distinct_days(
        self,
        synthetic_hydrograph: pd.Series,
    ) -> None:
        """Verify AMS calendar/water years, distinct day counting, & leap yr."""
        cal_peaks = extract_annual_maximums(synthetic_hydrograph)
        assert list(cal_peaks.index) == [2018, 2019, 2020]
        np.testing.assert_allclose(cal_peaks.to_numpy(), [500.0, 800.0, 650.0])

        wy_peaks = extract_annual_maximums(
            synthetic_hydrograph,
            max_missing_days_in_year=120,
            water_year_start_month=10,
        )
        assert wy_peaks.loc[2019] == 800.0

        # 300 duplicate rows on 1 day must not pass as a complete year.
        dup_day = pd.Series(
            np.full(300, 50.0), index=pd.DatetimeIndex(['2020-01-01'] * 300)
        )
        assert extract_annual_maximums(dup_day).empty

        # Leap year 2020 with 365 valid days (1 missing) fails max_missing=0.
        leap_miss1 = pd.Series(
            np.full(365, 100.0),
            index=pd.date_range('2020-01-01', periods=365, freq='D'),
        )
        assert extract_annual_maximums(
            leap_miss1, max_missing_days_in_year=0
        ).empty

        # Midnight-DST timezones (e.g. America/Sao_Paulo, America/Santiago)
        # must not raise NonExistentTimeError / AmbiguousTimeError.
        for tz_name in (
            'America/Sao_Paulo',
            'America/Santiago',
            'America/Havana',
        ):
            tz_dates = pd.date_range(
                '2018-01-01 12:00', '2018-12-31 12:00', freq='D', tz='UTC'
            ).tz_convert(tz_name)
            tz_series = pd.Series(np.full(len(tz_dates), 42.0), index=tz_dates)
            tz_peaks = extract_annual_maximums(
                tz_series, max_missing_days_in_year=0
            )
            assert tz_peaks.loc[2018] == 42.0

        # Non-ns year 9999 succeeds without datetime.date year overflow.
        y9999_dates = pd.date_range(
            '9999-01-01', '9999-12-31', freq='D', unit='s'
        )
        y9999_peaks = extract_annual_maximums(
            pd.Series(np.full(len(y9999_dates), 25.0), index=y9999_dates),
            max_missing_days_in_year=0,
        )
        assert y9999_peaks.loc[9999] == 25.0

    def test_extract_pot_top_n_and_exact_boundary(
        self,
        synthetic_hydrograph: pd.Series,
    ) -> None:
        """Verify chronological POT/top-N, exact boundaries, & non-ns dates."""
        pot = extract_peaks_by_separation_and_threshold(
            synthetic_hydrograph,
            min_peak_separation=pd.Timedelta('60D'),
            min_peak_quantile=0.95,
        )
        assert pot.index.is_monotonic_increasing
        np.testing.assert_allclose(pot.to_numpy(), [500.0, 300.0, 800.0, 650.0])
        assert len(pot.loc['2018':'2019']) == 3

        top2 = extract_n_highest_peaks(
            synthetic_hydrograph,
            num_peaks=2,
            min_peak_separation=pd.Timedelta('90D'),
        )
        assert len(top2) == 2
        assert top2.index.is_monotonic_increasing
        np.testing.assert_allclose(top2.to_numpy(), [800.0, 650.0])

        # Peaks separated by *exactly* min_peak_separation are both retained.
        dates = pd.date_range('2020-01-01', periods=120, freq='D')
        s_edge = pd.Series(np.ones(len(dates)), index=dates)
        s_edge.loc['2020-01-10'] = 500.0
        s_edge.loc['2020-02-09'] = 400.0  # exactly 30D later
        s_edge.loc['2020-02-10'] = 350.0
        top2_edge = extract_n_highest_peaks(
            s_edge, num_peaks=2, min_peak_separation=pd.Timedelta('30D')
        )
        np.testing.assert_allclose(top2_edge.to_numpy(), [500.0, 400.0])

        # Boolean Series, huge datetime.timedelta, & year-2500 unit='s' work.
        bool_s = pd.Series([False, True, False, True], index=dates[:4])
        assert (
            len(
                extract_peaks_by_separation_and_threshold(
                    bool_s,
                    min_peak_separation=datetime.timedelta(days=200_000),
                    min_peak_quantile=0.5,
                )
            )
            == 1
        )
        future_s = pd.Series(
            [1.0, 10.0, 2.0],
            index=pd.date_range('2500-01-01', periods=3, freq='D', unit='s'),
        )
        future_peaks = extract_peaks_by_separation_and_threshold(
            future_s,
            min_peak_separation=pd.Timedelta('1D'),
            min_peak_quantile=0.5,
        )
        assert list(future_peaks.to_numpy()) == [10.0]

    @pytest.mark.parametrize(
        ('fn', 'kwargs', 'exc_type', 'match'),
        [
            (
                extract_annual_maximums,
                {'max_missing_days_in_year': 365},
                ValueError,
                'max_missing_days_in_year',
            ),
            (
                extract_annual_maximums,
                {'water_year_start_month': 1.5},
                TypeError,
                'water_year_start_month',
            ),
            (
                extract_peaks_by_separation_and_threshold,
                {'min_peak_separation': pd.Timedelta('0D')},
                ValueError,
                'min_peak_separation',
            ),
            (
                extract_peaks_by_separation_and_threshold,
                {'min_peak_separation': pd.NaT},
                ValueError,
                'min_peak_separation',
            ),
            (
                extract_n_highest_peaks,
                {'num_peaks': 2, 'min_peak_separation': pd.NaT},
                ValueError,
                'min_peak_separation',
            ),
            (
                extract_peaks_by_separation_and_threshold,
                {'min_peak_quantile': 1.0},
                ValueError,
                'min_peak_quantile',
            ),
            (
                extract_n_highest_peaks,
                {'num_peaks': 0},
                ValueError,
                'num_peaks',
            ),
            (
                extract_n_highest_peaks,
                {'num_peaks': np.nan},
                TypeError,
                'num_peaks',
            ),
        ],
    )
    def test_extract_peaks_parameter_validation(
        self,
        synthetic_hydrograph: pd.Series,
        fn: Callable[..., pd.Series],
        kwargs: dict[str, object],
        exc_type: type[Exception],
        match: str,
    ) -> None:
        """Verify invalid extraction parameters (including NaT/NaN) raise."""
        with pytest.raises(exc_type, match=match):
            fn(synthetic_hydrograph, **kwargs)

    def test_extract_peaks_invalid_values_and_nat_index(
        self,
        synthetic_hydrograph: pd.Series,
    ) -> None:
        """Verify negative/inf, NaT index, bare-int sep, & non-numeric raise."""
        for bad_val, fn, extra in (
            (-5.0, extract_annual_maximums, {}),
            (np.inf, extract_n_highest_peaks, {'num_peaks': 2}),
        ):
            bad = synthetic_hydrograph.copy()
            bad.iloc[0] = bad_val
            with pytest.raises(InvalidFlowValueError):
                fn(bad, **extra)

        with pytest.raises(TypeError, match='min_peak_separation'):
            extract_n_highest_peaks(
                synthetic_hydrograph,
                num_peaks=2,
                min_peak_separation=90,  # type: ignore[arg-type]
            )

        dt_vals = pd.Series(
            pd.date_range('2020-01-01', periods=5),
            index=pd.date_range('2020-01-01', periods=5),
        )
        with pytest.raises(TypeError, match='real numeric'):
            extract_annual_maximums(dt_vals)

        nat_series = pd.Series(
            [10.0, 500.0, 20.0],
            index=pd.DatetimeIndex(['2020-01-01', pd.NaT, '2020-01-03']),
        )
        with pytest.raises(ValueError, match='NaT'):
            extract_n_highest_peaks(nat_series, num_peaks=2)


@pytest.mark.unit
class TestReturnPeriodCalculatorAndPlotting:
    """Tests for ``ReturnPeriodCalculator`` and plotting utilities."""

    @pytest.mark.parametrize(
        ('kwargs', 'match'),
        [
            ({'fitter': 'unknown'}, 'Unknown fitter'),
            ({'fitter': BaseFitter}, 'concrete BaseFitter'),
            ({'fitter': 'gema', 'regional_skew': 0.2}, 'regional_skew'),
            (
                {
                    'fitter': 'log_linear',
                    'regional_skew': 0.2,
                    'regional_skew_mse': 0.1,
                },
                'only supported',
            ),
            (
                {'fitter': 'simple_lp3', 'use_multiple_grubbs_beck': False},
                'only supported',
            ),
        ],
    )
    def test_calculator_invalid_init_options_raise(
        self,
        moose_peaks: pd.Series,
        kwargs: dict[str, object],
        match: str,
    ) -> None:
        """Verify invalid or incompatible init options raise ValueError."""
        with pytest.raises(ValueError, match=match):
            ReturnPeriodCalculator(peaks_series=moose_peaks, **kwargs)  # type: ignore[arg-type]

    def test_calculator_requires_fitter_and_rejects_bad_peaks_types(
        self,
        moose_peaks: pd.Series,
    ) -> None:
        """Verify missing fitter, non-Series, and datetime peaks raise."""
        with pytest.raises(TypeError, match='fitter'):
            ReturnPeriodCalculator(peaks_series=moose_peaks)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match=r'pandas\.Series'):
            ReturnPeriodCalculator(
                peaks_series=[10.0, 20.0, 30.0, 40.0, 50.0],  # type: ignore[arg-type]
                fitter='gema',
            )
        with pytest.raises(TypeError, match='real numeric'):
            ReturnPeriodCalculator(
                peaks_series=pd.Series(pd.date_range('2020-01-01', periods=10)),
                fitter='simple_lp3',
            )

    def test_calculator_return_periods_and_percentiles_roundtrip(
        self,
        moose_peaks: pd.Series,
    ) -> None:
        """Verify forward/inverse conversions, scalar ndarray, & defaults."""
        rpc = ReturnPeriodCalculator(peaks_series=moose_peaks, fitter='gema')
        assert rpc.fitter_name == 'gema'

        return_periods = np.asarray([2.0, 5.0, 10.0, 25.0, 50.0, 100.0])
        flows = rpc.flow_values_from_return_periods(return_periods)
        np.testing.assert_allclose(
            rpc.return_periods_from_flow_values(flows),
            return_periods,
            rtol=1e-5,
        )

        # Scalar inputs consistently return 0-d np.ndarray across methods.
        for scalar_res in (
            rpc.flow_values_from_exceedance_probabilities(0.1),
            rpc.exceedance_probabilities_from_flow_values(2500.0),
            rpc.percentiles_from_flow_values(2500.0),
            rpc.percentiles_from_flow_values(2500.0, non_exceedance=False),
            rpc.flow_values_from_return_periods(10.0),
            rpc.return_periods_from_flow_values(2500.0),
        ):
            assert isinstance(scalar_res, np.ndarray)

        # Default percentiles_from_flow_values inverts flow_values_from_*.
        percentiles = np.linspace(0.1, 0.9, 9)
        p_flows = rpc.flow_values_from_percentiles(percentiles)
        np.testing.assert_allclose(
            rpc.percentiles_from_flow_values(p_flows),
            percentiles,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            rpc.percentiles_from_flow_values(p_flows, non_exceedance=False),
            1.0 - percentiles,
            rtol=1e-5,
        )
        with pytest.raises(ValueError, match='percentiles'):
            rpc.flow_values_from_percentiles([50.0, 90.0])
        with pytest.raises(ValueError, match='float64 precision'):
            rpc.flow_values_from_percentiles(1e-20)

        assert (
            ReturnPeriodCalculator(
                peaks_series=moose_peaks, fitter='simple_lp3'
            ).fitter_name
            == 'simple_lp3'
        )
        assert (
            ReturnPeriodCalculator(
                peaks_series=moose_peaks, fitter=LogLogTrendFitter
            ).fitter_name
            == 'log_linear'
        )

    def test_calculator_duplicate_index_or_nan_raises(self) -> None:
        """Verify duplicate index or NaN in peaks_series raises error."""
        s_dup = pd.Series(
            [100.0, 200.0, 300.0, 400.0, 500.0], index=[1, 1, 2, 3, 4]
        )
        with pytest.raises(DuplicateIndexError):
            ReturnPeriodCalculator(peaks_series=s_dup, fitter='gema')

        s_nan = pd.Series(
            [100.0, np.nan, 300.0, 400.0, 500.0, 600.0],
            index=[1, 2, 3, 4, 5, 6],
        )
        with pytest.raises(InvalidFlowValueError):
            ReturnPeriodCalculator(peaks_series=s_nan, fitter='gema')

    @pytest.mark.parametrize(
        'bad_rps',
        [
            [0.0],
            [0.0, 2.0],
            [1.0],
            [-5.0, 2.0],
            [np.nan, 2.0],
            [np.inf, 2.0],
            [1e17],
        ],
    )
    def test_calculator_invalid_return_periods_raises_without_warning(
        self,
        moose_peaks: pd.Series,
        bad_rps: list[float],
    ) -> None:
        """Verify invalid or precision-exhausting RPs raise with no warnings."""
        rpc = ReturnPeriodCalculator(peaks_series=moose_peaks, fitter='gema')
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            with pytest.raises(ValueError, match=r'[Rr]eturn period'):
                rpc.flow_values_from_return_periods(bad_rps)

    def test_lazy_matplotlib_import_and_clean_dir(self) -> None:
        """Verify package import skips matplotlib and ``dir()`` stays clean."""
        repo_root = str(pathlib.Path(__file__).resolve().parents[3])
        code = (
            'import sys, openhydronet.return_periods as rp; '
            'assert "matplotlib.pyplot" not in sys.modules; '
            'assert "matplotlib" not in sys.modules; '
            'assert hasattr(rp, "ReturnPeriodCalculator"); '
            'assert "_PLOTTING_EXPORTS" not in dir(rp)'
        )
        proc = subprocess.run(  # noqa: S603
            [sys.executable, '-c', code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

        assert rp_pkg.plotting_utilities is not None
        assert rp_pkg.hydrograph_plot is hydrograph_plot
        with pytest.raises(AttributeError):
            _ = rp_pkg.does_not_exist

    def test_hydrograph_plot_preserves_timestamps_and_handles_errors(
        self,
        synthetic_hydrograph: pd.Series,
    ) -> None:
        """Verify exact peak dates, float years, and no leaked figures."""
        pot_peaks = extract_peaks_by_separation_and_threshold(
            synthetic_hydrograph,
            min_peak_separation=pd.Timedelta('60D'),
            min_peak_quantile=0.95,
        )
        fig, ax = hydrograph_plot(
            hydrograph_series=synthetic_hydrograph,
            return_period_values={2.0: 400.0, 10.0: 700.0},
            peaks_series=pot_peaks,
            show=False,
        )
        try:
            offsets = ax.collections[0].get_offsets()
            expected_x = mdates.date2num(pot_peaks.index.to_pydatetime())
            np.testing.assert_allclose(offsets[:, 0], expected_x, atol=1e-6)
            np.testing.assert_allclose(offsets[:, 1], pot_peaks.to_numpy())
        finally:
            plt.close(fig)

        # Float calendar years work cleanly; invalid RangeIndex leaks no figure.
        float_peaks = pd.Series([500.0, 800.0], index=[2018.0, 2019.0])
        fig_f, _ = hydrograph_plot(
            synthetic_hydrograph, {2.0: 400.0}, peaks_series=float_peaks
        )
        plt.close(fig_f)

        open_before = len(plt.get_fignums())
        for bad_call in (
            lambda: hydrograph_plot(
                synthetic_hydrograph,
                {2.0: 400.0},
                peaks_series=pd.Series([500.0, 800.0], index=[0, 1]),
            ),
            lambda: hydrograph_plot(
                pd.Series(['a', 'b'], index=synthetic_hydrograph.index[:2]),
                {2.0: 400.0},
            ),
            lambda: hydrograph_plot(
                synthetic_hydrograph,
                {'bad': 400.0},  # type: ignore[dict-item]
            ),
            lambda: hydrograph_plot(
                [1.0, 2.0],  # type: ignore[arg-type]
                {2.0: 400.0},
            ),
        ):
            with pytest.raises((TypeError, ValueError)):
                bad_call()
        assert len(plt.get_fignums()) == open_before

    @pytest.mark.parametrize(
        'plot_fn',
        [exceedance_probability_plot, return_periods_plot],
    )
    def test_log_scale_plots_use_geomspace_and_respect_existing_ax(
        self,
        moose_1947_2014: pd.Series,
        plot_fn: Callable[..., tuple[object, object]],
    ) -> None:
        """Verify geomspace grids, SubFigure root fig, and high-skew safety."""
        fitter = GEMAFitter(data=moose_1947_2014)
        fig, ax = plot_fn(fitter=fitter, show=False)
        try:
            x_vals = np.asarray(ax.lines[0].get_xdata(), dtype=float)
            np.testing.assert_allclose(
                np.diff(np.log10(x_vals)),
                np.full(len(x_vals) - 1, np.log10(x_vals[1] / x_vals[0])),
                rtol=1e-6,
            )
        finally:
            plt.close(fig)

        # Existing SubFigure Axes returns the root Figure.
        root_fig = plt.figure()
        try:
            sub_ax = root_fig.subfigures(1, 2)[0].subplots()
            ret_fig, ret_ax = plot_fn(fitter=fitter, ax=sub_ax, show=False)
            assert ret_fig is root_fig
            assert ret_ax is sub_ax
        finally:
            plt.close(root_fig)

        # Extreme positive skew must plot cleanly without float64 overflow.
        ext_fitter = GEMAFitter(data=np.asarray([10.0] * 99 + [1e12]))
        fig_ext, _ = plot_fn(fitter=ext_fitter, show=False)
        plt.close(fig_ext)

    def test_calculator_plot_methods_and_exact_peak_dates(
        self,
        orestimba_peaks: pd.Series,
    ) -> None:
        """Verify all ReturnPeriodCalculator plot methods and error paths."""
        dates = pd.date_range('2010-01-01', '2020-12-31', freq='D')
        rng = np.random.default_rng(123)
        hydro = pd.Series(
            rng.lognormal(mean=4.0, sigma=0.8, size=len(dates)), index=dates
        )

        rpc_hydro = ReturnPeriodCalculator(
            hydrograph_series=hydro, fitter='gema'
        )
        rpc_orest = ReturnPeriodCalculator(
            peaks_series=orestimba_peaks, fitter='gema'
        )
        rpc_lp3 = ReturnPeriodCalculator(
            peaks_series=orestimba_peaks, fitter='simple_lp3'
        )
        rpc_ll = ReturnPeriodCalculator(
            peaks_series=orestimba_peaks, fitter='log_linear'
        )
        rpc_lin = ReturnPeriodCalculator(
            peaks_series=orestimba_peaks, fitter='gema', log_transform=False
        )

        for plot_fn in (
            rpc_hydro.plot_fitted_distribution,
            lambda: rpc_hydro.plot_return_periods(max_return_period=100),
            lambda: rpc_hydro.plot_exceedance_probabilities(
                min_exceedance_prob=0.01
            ),
            rpc_orest.plot_fitted_distribution,
            rpc_orest.plot_return_periods,
            rpc_orest.plot_exceedance_probabilities,
            rpc_lp3.plot_fitted_distribution,
            rpc_ll.plot_fitted_distribution,
            rpc_lin.plot_return_periods,
            lambda: histogram_plot(rpc_orest.fitter),
        ):
            fig, ax = plot_fn()
            try:
                assert fig is not None
                assert ax is not None
            finally:
                plt.close(fig)

        with pytest.raises(ValueError, match='float64 precision'):
            return_periods_plot(rpc_orest.fitter, max_return_period=1e17)
        with pytest.raises(ValueError, match='float64 precision'):
            exceedance_probability_plot(
                rpc_orest.fitter, min_exceedance_prob=1e-17
            )

        # plot_hydrograph places extracted AMS peaks on true peak timestamps.
        fig_h, ax_h = rpc_hydro.plot_hydrograph(show=False)
        try:
            offsets = ax_h.collections[0].get_offsets()
            expected_dates = [
                hydro.loc[f'{yr}-01-01' : f'{yr}-12-31'].idxmax()
                for yr in range(2010, 2021)
            ]
            np.testing.assert_allclose(
                offsets[:, 0], mdates.date2num(expected_dates), atol=1e-6
            )
        finally:
            plt.close(fig_h)

        # Error paths: missing hydrograph and unsupported custom fitter plot.
        with pytest.raises(ValueError, match='Hydrograph series'):
            rpc_orest.plot_hydrograph(show=False)
        rpc_custom = ReturnPeriodCalculator(
            peaks_series=orestimba_peaks, fitter=_DummyFitter
        )
        with pytest.raises(NotImplementedError):
            rpc_custom.plot_fitted_distribution(show=False)


@pytest.mark.unit
def test_extract_separated_peaks_sorts_unsorted_series_chronologically() -> (
    None
):
    """Peak extraction returns chronological order even for unsorted input."""
    dates = pd.DatetimeIndex(['2020-03-10', '2020-01-05', '2020-02-15'])
    series = pd.Series([30.0, 10.0, 20.0], index=dates)
    peaks = extract_n_highest_peaks(
        series,
        num_peaks=3,
        min_peak_separation=pd.Timedelta(days=5),
    )
    assert list(peaks.index) == sorted(dates)
    assert list(peaks.to_numpy()) == [10.0, 20.0, 30.0]


@pytest.mark.unit
@pytest.mark.parametrize('skew', [1e-4, -1e-4, 1e-13, -1e-13])
def test_pearson3_cdf_preserves_nan_for_tiny_skew(skew: float) -> None:
    """pearson3_cdf preserves NaN inputs in tiny-skew approximations."""
    out = pearson3_cdf(np.array([np.nan, 2.0, np.nan]), (2.0, 1.0, skew))
    assert np.isnan(out[0])
    assert np.isnan(out[2])
    assert np.isfinite(out[1])
