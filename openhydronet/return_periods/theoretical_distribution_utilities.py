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

"""Utilities for working with the Pearson Type III distribution.

Implements moment-to-parameter conversions, cumulative distribution functions,
quantile (inverse CDF) functions, unbiased sample moment estimators, regional
skew weighting, and ``SimpleLogPearson3Fitter`` following USGS Bulletin 17C
(England et al., 2019): https://pubs.usgs.gov/tm/04/b05/tm4b5.pdf
"""

from collections.abc import Sequence
from typing import override

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special as scipy_special

from openhydronet.return_periods import _validation, base_fitter, exceptions

# Minimum absolute skew magnitude to avoid 4 / skew^2 singularity in fitters.
MIN_ABS_SKEW: float = 1e-4

# Threshold below which Pearson III CDF/PPF reduce to the exact Normal limit.
_NORMAL_LIMIT_ABS_SKEW: float = 1e-12

# Threshold below which Pearson III CDF/PPF use Wilson-Hilferty instead of
# SciPy Boost igamma (which hits a precision cliff for alpha >= ~4e6, i.e.
# |skew| <= 1e-3). At |skew| = 2e-3 (alpha = 1e6), mismatch is < 4e-7.
_WH_LIMIT_ABS_SKEW: float = 2e-3

# Skew magnitude bounds before computing 4 / skew^2 in float64.
_MIN_PARAM_ABS_SKEW: float = 1e-150
_MAX_PARAM_ABS_SKEW: float = 1e150

# Minimum relative standard deviation for non-degenerate sample fitting.
_MIN_REL_STD: float = 1e-12

_NUM_PEARSON3_MOMENTS: int = 3
_MIN_BIN_EDGES: int = 2
_MIN_SKEW_SAMPLE_SIZE: int = 3
_B17B_MSE_A_SKEW_BREAKPOINT: float = 0.90
_B17B_MSE_B_SKEW_BREAKPOINT: float = 1.50
_MAX_B17B_EXPONENT: float = 300.0


def _wilson_hilferty_poly(skew: float) -> tuple[float, float, float, float]:
    """Return Wilson-Hilferty cubic coefficients ``(a0, a1, a2, a3)``."""
    g = float(skew)
    g2 = g * g
    return (
        -g * (3888.0 - 108.0 * g2 + g2 * g2) / 23328.0,
        (1.0 - g2 / 36.0) ** 2,
        (g / 6.0) * (1.0 - g2 / 36.0),
        g2 / 108.0,
    )


def _wilson_hilferty_z_to_y(
    z: NDArray[np.float64],
    skew: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Map standardized Pearson III ``z`` to Wilson-Hilferty normal ``y``."""
    u = 0.5 * skew * z
    inside = u > -1.0
    safe_u = np.where(inside, u, 0.0)
    c_m1 = np.where(inside, np.expm1(np.log1p(safe_u) / 3.0), -1.0)
    y = (6.0 / skew) * (c_m1 + (skew * skew) / 36.0)
    return y, inside


def _validate_moments(
    moments: Sequence[float] | NDArray[np.float64],
) -> tuple[float, float, float]:
    """Validate a 3-element ``(mean, std, skew)`` tuple for Pearson III."""
    if len(moments) != _NUM_PEARSON3_MOMENTS:
        raise ValueError(
            '3 moments (mean, standard deviation, skew) are required to '
            'parameterize a Pearson Type III distribution.'
        )

    mean, std, skew = map(float, moments)
    if not np.all(np.isfinite((mean, std, skew))):
        raise exceptions.DistributionParameterError(
            'Non-finite value in moments.'
        )
    if std <= 0.0:
        raise exceptions.DistributionParameterError(
            f'Standard deviation must be > 0, got {std}.'
        )
    if skew == 0.0:
        raise exceptions.DistributionParameterError(
            f'Skew must be != 0 for a Pearson III distribution, got {skew}.'
        )
    return mean, std, skew


def pearson3_parameters_from_moments(
    moments: Sequence[float] | NDArray[np.float64],
) -> tuple[float, float, float]:
    """Convert mean, standard deviation, and skew into Pearson III parameters.

    Follows the parameterization in USGS Bulletin 17C Appendix 7 (p. 79)::

        alpha = 4 / skew ^ 2
        beta = 0.5 * std * skew
        tau = mean - 2 * std / skew

    Args:
        moments: Sequence of three floats ``(mean, std, skew)``.

    Returns:
        Tuple of ``(tau, alpha, beta)`` corresponding to the location bound,
        shape, and scale parameters of the Pearson Type III distribution.

    Raises:
        ValueError: If ``moments`` does not contain exactly 3 elements.
        DistributionParameterError: If ``std <= 0``, ``skew == 0``, any moment
            is non-finite, or extreme moments overflow Pearson III parameters.
    """
    mean, std, skew = _validate_moments(moments)
    if abs(skew) < _MIN_PARAM_ABS_SKEW or abs(skew) > _MAX_PARAM_ABS_SKEW:
        raise exceptions.DistributionParameterError(
            f'Skew magnitude {abs(skew):.3e} is outside the finite float64 '
            'range for Pearson III parameters.'
        )

    alpha = 4.0 / (skew * skew)
    beta = 0.5 * std * skew
    tau = mean - 2.0 * std / skew

    if not (np.all(np.isfinite((tau, alpha, beta))) and alpha > 0.0):
        raise exceptions.DistributionParameterError(
            'Extreme moments produced invalid Pearson III parameters '
            f'(tau={tau}, alpha={alpha}, beta={beta}).'
        )

    return tau, alpha, beta


def pearson3_cdf(
    values: ArrayLike,
    moments: Sequence[float] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate the Pearson Type III cumulative distribution function.

    Values outside the semi-infinite support of the Pearson Type III
    distribution (``values <= tau`` when ``beta > 0``, or ``values >= tau``
    when ``beta < 0``) are clamped to ``0.0`` and ``1.0`` respectively instead
    of returning ``NaN``. For ``0 < |skew| < 2e-3``, uses the exact Normal
    limit (``< 1e-12``) or cancellation-free Wilson-Hilferty approximation to
    avoid large-``alpha`` regularized-gamma precision loss.

    Args:
        values: Points at which to evaluate the CDF.
        moments: Sequence of ``(mean, std, skew)``.

    Returns:
        NumPy array of cumulative non-exceedance probabilities in ``[0, 1]``.

    Raises:
        ValueError: If ``moments`` does not contain exactly 3 elements.
        DistributionParameterError: If ``moments`` are non-finite, ``std <= 0``,
            ``skew == 0``, or extreme moments overflow Pearson III parameters.
    """
    mean, std, skew = _validate_moments(moments)
    arr = np.asarray(values, dtype=float)
    z = (arr - mean) / std
    if abs(skew) < _NORMAL_LIMIT_ABS_SKEW:
        return np.asarray(scipy_special.ndtr(z), dtype=float)
    if abs(skew) < _WH_LIMIT_ABS_SKEW:
        y, inside = _wilson_hilferty_z_to_y(z, skew)
        out_of_support = 0.0 if skew > 0.0 else 1.0
        result = np.where(inside, scipy_special.ndtr(y), out_of_support)
        return np.asarray(
            np.where(np.isnan(arr), np.nan, result),
            dtype=float,
        )

    _, alpha, beta = pearson3_parameters_from_moments((mean, std, skew))
    scaled = np.maximum(0.0, alpha + (2.0 / skew) * z)
    gamma_fn = scipy_special.gammainc if beta > 0 else scipy_special.gammaincc
    return np.asarray(gamma_fn(alpha, scaled), dtype=float)


def pearson3_invcdf(
    percentiles: ArrayLike,
    moments: Sequence[float] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate the inverse CDF (quantile function) of a Pearson III model.

    For ``0 < |skew| < 2e-3``, uses the exact Normal quantile limit
    (``< 1e-12``) or cancellation-free Wilson-Hilferty expansion to guarantee
    strict monotonicity and avoid large-``alpha`` gamma precision loss.

    Args:
        percentiles: Cumulative non-exceedance probabilities in ``(0, 1)``.
        moments: Sequence of ``(mean, std, skew)``.

    Returns:
        NumPy array of quantile values corresponding to ``percentiles``.

    Raises:
        ValueError: If any percentile is outside ``(0, 1)`` or ``moments`` does
            not contain exactly 3 elements.
        DistributionParameterError: If ``moments`` are non-finite, ``std <= 0``,
            ``skew == 0``, or extreme moments overflow Pearson III parameters.
    """
    probs = _validation.validate_unit_interval_probs(
        percentiles, 'percentiles', check_complement_precision=False
    )

    mean, std, skew = _validate_moments(moments)
    if abs(skew) < _NORMAL_LIMIT_ABS_SKEW:
        return np.asarray(mean + std * scipy_special.ndtri(probs), dtype=float)
    if abs(skew) < _WH_LIMIT_ABS_SKEW:
        y = scipy_special.ndtri(probs)
        a0, a1, a2, a3 = _wilson_hilferty_poly(skew)
        k_val = a0 + y * (a1 + y * (a2 + y * a3))
        return np.asarray(mean + std * k_val, dtype=float)

    _, alpha, beta = pearson3_parameters_from_moments((mean, std, skew))
    inv_fn = (
        scipy_special.gammaincinv if beta > 0 else scipy_special.gammainccinv
    )
    return np.asarray(mean + (inv_fn(alpha, probs) - alpha) * beta, dtype=float)


def pearson3_pmf(
    bin_edges: ArrayLike,
    moments: Sequence[float] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate discrete probability mass within consecutive bin intervals.

    Args:
        bin_edges: Monotonically non-decreasing sequence of bin boundaries
            (at least 2 finite values).
        moments: Sequence of ``(mean, std, skew)``.

    Returns:
        1D NumPy array of length ``len(bin_edges) - 1`` containing the
        probability mass within each bin interval.

    Raises:
        ValueError: If ``bin_edges`` has fewer than 2 entries, contains
            non-finite values, or is not monotonically non-decreasing, or if
            ``moments`` does not contain exactly 3 elements.
        DistributionParameterError: If ``moments`` are invalid for Pearson III.
    """
    edges = np.asarray(bin_edges, dtype=float).ravel()
    if edges.size < _MIN_BIN_EDGES or np.any(~np.isfinite(edges)):
        raise ValueError(
            'bin_edges must contain at least 2 finite boundary values.'
        )
    if np.any(np.diff(edges) < 0.0):
        raise ValueError('bin_edges must be monotonically non-decreasing.')
    cdf = pearson3_cdf(values=edges, moments=moments)
    return np.diff(cdf)


def sample_moments(
    data: ArrayLike,
) -> tuple[float, float, float]:
    """Calculate unbiased sample moments per USGS Bulletin 17C Equations 5-7.

    Specifically (Bulletin 17C main-body Equations 5, 6, and 7)::

        mean = (1 / n) * sum(X_i)
        std = sqrt((1 / (n - 1)) * sum((X_i - mean) ^ 2))
        skew = (n / ((n - 1) * (n - 2))) * sum(((X_i - mean) / std) ^ 3)

    Args:
        data: Sequence, array, or ``pd.Series`` of observations (at least 3
            finite values).

    Returns:
        Tuple of ``(mean, std, skew)``.

    Raises:
        InvalidFlowValueError: If any observation is NaN or infinite.
        NotEnoughDataError: If fewer than 3 observations are provided.
    """
    arr = np.asarray(data, dtype=float).ravel()
    if np.any(~np.isfinite(arr)):
        raise exceptions.InvalidFlowValueError(
            'Observations passed to sample_moments must be finite.'
        )
    n = len(arr)
    if n < _MIN_SKEW_SAMPLE_SIZE:
        raise exceptions.NotEnoughDataError(
            f'At least {_MIN_SKEW_SAMPLE_SIZE} observations are required to '
            f'compute skew; got {n}.'
        )

    # Guard exact constant arrays before computing mean/std so 1-ULP IEEE 754
    # rounding noise in np.mean cannot be normalized into bogus O(1) skew.
    if float(np.ptp(arr)) == 0.0:
        return float(arr[0]), 0.0, 0.0

    # Shift by arr[0] and normalize deviations by max(|dev|) so huge/tiny
    # linear scales (e.g. 1e200 or 1e-305) never overflow or underflow.
    mean = float(arr[0] + np.mean(arr - arr[0]))
    dev = arr - mean
    scale = float(np.max(np.abs(dev)))
    if scale == 0.0:
        return mean, 0.0, 0.0
    unit_dev = dev / scale
    unit_std = float(np.sqrt(np.sum(unit_dev * unit_dev) / (n - 1)))
    std = float(scale * unit_std)
    if unit_std == 0.0 or std == 0.0:
        return mean, 0.0, 0.0
    skew = float((n / ((n - 1) * (n - 2))) * np.sum((unit_dev / unit_std) ** 3))
    return mean, std, skew


def bulletin17b_station_skew_mse(
    record_length: int,
    station_skew: float,
) -> float:
    """Approximate the MSE of station skew using Bulletin 17B Equation 6.

    Args:
        record_length: Number of annual peak observations ``n`` (must be
            ``>= 1``).
        station_skew: Finite station skew coefficient ``G``.

    Returns:
        Estimated mean square error of the station skew ``MSE_G``.

    Raises:
        ValueError: If ``record_length <= 0``, ``station_skew`` is non-finite,
            or the resulting MSE overflows float64.
    """
    if record_length <= 0:
        raise ValueError(
            f'record_length must be strictly positive; got {record_length}.'
        )
    skew_val = float(station_skew)
    if not np.isfinite(skew_val):
        raise ValueError(f'station_skew must be finite; got {station_skew}.')

    abs_g = abs(skew_val)
    a = (
        -0.33 + 0.08 * abs_g
        if abs_g <= _B17B_MSE_A_SKEW_BREAKPOINT
        else -0.52 + 0.30 * abs_g
    )
    b = 0.94 - 0.26 * abs_g if abs_g <= _B17B_MSE_B_SKEW_BREAKPOINT else 0.55
    exponent = a - b * float(np.log10(record_length / 10.0))
    if not np.isfinite(exponent) or exponent > _MAX_B17B_EXPONENT:
        raise ValueError(
            f'station_skew={station_skew} produces an overflowing MSE '
            f'(log10 exponent={exponent:.2f}).'
        )
    return float(10.0**exponent)


def weighted_skew(
    station_skew: float,
    station_skew_mse: float,
    regional_skew: float,
    regional_skew_mse: float,
) -> float:
    """Compute generalized weighted skew per Bulletin 17C Equation 10 / 7-10.

    Args:
        station_skew: Finite at-site skew estimate ``G``.
        station_skew_mse: Finite strictly positive MSE of at-site skew.
        regional_skew: Finite regional skew estimate ``G_bar``.
        regional_skew_mse: Finite strictly positive MSE of regional skew.

    Returns:
        Variance-weighted skew coefficient ``G_w``.

    Raises:
        ValueError: If any argument is non-finite or either MSE is ``<= 0``.
    """
    vals = (
        float(station_skew),
        float(station_skew_mse),
        float(regional_skew),
        float(regional_skew_mse),
    )
    if not np.all(np.isfinite(vals)):
        raise ValueError('All skew and MSE inputs must be finite.')
    st_skew, st_mse, reg_skew, reg_mse = vals
    if st_mse <= 0.0 or reg_mse <= 0.0:
        raise ValueError('Skew MSE values must be strictly positive.')
    # Scale MSEs by their maximum so extreme finite MSEs (e.g. 1e308) cannot
    # overflow reg_mse + st_mse to inf.
    mse_scale = max(reg_mse, st_mse)
    w_st = reg_mse / mse_scale
    w_reg = st_mse / mse_scale
    w_sum = w_st + w_reg
    result = float((w_st / w_sum) * st_skew + (w_reg / w_sum) * reg_skew)
    if not np.isfinite(result):
        raise ValueError('Weighted skew computation overflowed float64 range.')
    return result


def validate_regional_skew(
    regional_skew: float | None,
    regional_skew_mse: float | None,
) -> tuple[float, float] | None:
    """Validate optional ``(regional_skew, regional_skew_mse)`` arguments.

    Args:
        regional_skew: Optional finite regional skew coefficient ``G_bar``.
        regional_skew_mse: Optional finite positive MSE ``MSE_G_bar``.

    Returns:
        Validated ``(float(regional_skew), float(regional_skew_mse))`` tuple,
        or ``None`` when both arguments are ``None``.

    Raises:
        ValueError: If only one is provided, either is non-finite, or
            ``regional_skew_mse <= 0``.
    """
    if (regional_skew is None) != (regional_skew_mse is None):
        raise ValueError(
            'Both `regional_skew` and `regional_skew_mse` must be provided '
            'together, or both must be None.'
        )
    if regional_skew is not None and regional_skew_mse is not None:
        reg_skew = float(regional_skew)
        if not np.isfinite(reg_skew):
            raise ValueError(
                f'regional_skew must be finite; got {regional_skew}.'
            )
        reg_mse = float(regional_skew_mse)
        if not np.isfinite(reg_mse) or reg_mse <= 0.0:
            raise ValueError(
                'regional_skew_mse must be finite and strictly positive; '
                f'got {regional_skew_mse}.'
            )
        return reg_skew, reg_mse
    return None


def adjust_skew(
    skew: float,
    *,
    record_length: int | None = None,
    regional_prior: tuple[float, float] | None = None,
    station_skew_mse: float | None = None,
    bounds: tuple[float | None, float | None] = (None, None),
) -> float:
    """Optionally weight skew with a regional prior and clamp to safe bounds.

    Args:
        skew: At-site station skew estimate ``G``.
        record_length: Annual peak record length used to approximate at-site
            station skew MSE via Bulletin 17B Equation 6 when
            ``regional_prior`` is given without an explicit
            ``station_skew_mse``.
        regional_prior: Optional ``(regional_skew, regional_skew_mse)`` tuple.
        station_skew_mse: Optional precomputed at-site station skew MSE.
        bounds: Optional ``(min_skew, max_skew)`` clipping bounds (``None``
            leaves a side unbounded).

    Returns:
        Adjusted non-zero skew coefficient (magnitude at least
        ``MIN_ABS_SKEW``).

    Raises:
        ValueError: If ``regional_prior`` is provided without
            ``station_skew_mse`` or a positive ``record_length``, or if
            skew weighting inputs are invalid/overflow.
    """
    out = float(skew)
    if regional_prior is not None:
        regional_skew, regional_skew_mse = regional_prior
        if station_skew_mse is not None:
            mse_g = station_skew_mse
        else:
            if record_length is None:
                raise ValueError(
                    'record_length is required when regional_prior is given '
                    'without station_skew_mse.'
                )
            mse_g = bulletin17b_station_skew_mse(
                record_length=record_length,
                station_skew=out,
            )
        out = weighted_skew(
            station_skew=out,
            station_skew_mse=mse_g,
            regional_skew=regional_skew,
            regional_skew_mse=regional_skew_mse,
        )
    min_skew, max_skew = bounds
    if min_skew is not None or max_skew is not None:
        out = float(np.clip(out, min_skew, max_skew))
    if abs(out) < MIN_ABS_SKEW:
        out = MIN_ABS_SKEW if out >= 0.0 else -MIN_ABS_SKEW
    return out


class SimpleLogPearson3Fitter(base_fitter.BaseFitter):
    """Fits a Pearson Type III distribution directly from sample moments.

    When zero-flow years (``num_zero_flows > 0``) are present in the record,
    applies the Jennings and Benson (1969) / USGS Bulletin 17B Appendix 5
    conditional probability adjustment
    ``p_uncond(q) = (N_pos / N_total) * p_cond(q)``.

    Attributes:
        moments: Fitted ``(mean, std, skew)`` in fitting space.
    """

    def __init__(
        self,
        data: ArrayLike,
        *,
        log_transform: bool = True,
        regional_skew: float | None = None,
        regional_skew_mse: float | None = None,
    ):
        """Fit a Log-Pearson Type III distribution using method of moments.

        When ``regional_skew`` and ``regional_skew_mse`` are provided, combines
        the at-site station skew with the regional skew via ``weighted_skew``,
        approximating the at-site station skew MSE using the USGS Bulletin 17B
        Equation 6 formula (``bulletin17b_station_skew_mse``) rather than the
        full Bulletin 17C EMA asymptotic station-skew variance.

        Args:
            data: Sequence, array, or ``pd.Series`` of annual peak flows.
            log_transform: Whether to log10-transform flow data before fitting.
            regional_skew: Optional finite regional skew coefficient ``G_bar``.
            regional_skew_mse: Optional finite positive MSE ``MSE_G_bar``.

        Raises:
            ValueError: If regional skew arguments are mismatched or invalid.
            InvalidFlowValueError: If any flow is negative, NaN, or infinite.
            NotEnoughDataError: If fewer than 5 positive flows are provided.
            DistributionParameterError: If the positive observations have zero
                or numerically degenerate variance.
        """
        regional_prior = validate_regional_skew(
            regional_skew, regional_skew_mse
        )
        super().__init__(data=data, log_transform=log_transform)
        mean, std, skew = sample_moments(self.transformed_sample)
        std_scale = (
            max(1.0, abs(mean))
            if self.log_transform
            else (abs(mean) if abs(mean) > 0.0 else 1.0)
        )
        if not np.isfinite(std) or std <= _MIN_REL_STD * std_scale:
            raise exceptions.DistributionParameterError(
                f'Standard deviation must be finite and > 0, got {std}.'
            )
        skew = adjust_skew(
            skew,
            record_length=self.record_length,
            regional_prior=regional_prior,
        )
        moments = (mean, std, skew)
        pearson3_parameters_from_moments(moments)
        self.moments: tuple[float, float, float] = moments

    @override
    def exceedance_probabilities_from_flow_values(
        self,
        flows: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate annual exceedance probabilities for given flow values."""
        return self._exceedance_with_zero_adjustment(
            flows,
            lambda x: 1.0 - pearson3_cdf(values=x, moments=self.moments),
        )

    @override
    def flow_values_from_exceedance_probabilities(
        self,
        exceedance_probabilities: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate flow quantiles for given exceedance probabilities."""
        return self._quantiles_with_zero_adjustment(
            exceedance_probabilities,
            lambda cond_p: pearson3_invcdf(
                percentiles=1.0 - cond_p,
                moments=self.moments,
            ),
        )
