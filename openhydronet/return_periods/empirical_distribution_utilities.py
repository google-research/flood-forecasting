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

"""Utilities for working with empirical flood frequency distributions.

Implements empirical probability density histograms, standard plotting position
formulas (Weibull, Cunnane, Gringorten, Hazen, Blom, Median, APL), the
Hirsch-Stedinger (1987) threshold-exceedance plotting position estimator from
USGS Bulletin 17C Appendix 5, and a log-log linear trend fitter:
https://pubs.usgs.gov/tm/04/b05/tm4b5.pdf
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import override

import numpy as np
from numpy.typing import ArrayLike, NDArray

from openhydronet.return_periods import base_fitter, exceptions

# Plotting position parameter `a` in p_i = (i - a) / (n + 1 - 2a) from
# USGS Bulletin 17C Table 5-1 (p. 76).
PLOTTING_POSITION_TYPES: Mapping[str, float] = MappingProxyType(
    {
        'weibull': 0.0,
        'median': 0.3175,
        'apl': 0.35,
        'blom': 0.375,
        'cunnane': 0.4,
        'gringorten': 0.44,
        'hazen': 0.5,
    }
)

# Upper bound on histogram bins to guard against pathological memory allocation.
_MAX_HISTOGRAM_BINS = 1_000_000

# Exponent clamp preventing overflow warnings in 10**(-10**y) on extreme flows.
_MAX_DOUBLE_LOG_Y = 300.0

# Minimum relative span for non-degenerate double-log regression.
_MIN_REL_SPAN = 1e-12


def _validate_finite_1d(data: ArrayLike, *, caller: str) -> NDArray[np.float64]:
    """Validate a non-empty 1D array of finite float values."""
    arr = np.asarray(data, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f'Cannot compute {caller} on empty data.')
    if np.any(~np.isfinite(arr)):
        raise ValueError('data must contain only finite values.')
    return arr


def _get_plotting_alpha(plotting_position_type: str) -> float:
    """Validate and return the plotting position parameter ``a``."""
    if not isinstance(plotting_position_type, str):
        raise TypeError(
            'plotting_position_type must be a string, got '
            f'{type(plotting_position_type).__name__}.'
        )
    alpha = PLOTTING_POSITION_TYPES.get(plotting_position_type.lower())
    if alpha is None:
        valid = ', '.join(sorted(PLOTTING_POSITION_TYPES))
        raise ValueError(
            f'Invalid plotting_position_type {plotting_position_type!r}. '
            f'Expected one of: {valid}.'
        )
    return alpha


def _plotting_positions(n: int, alpha: float) -> NDArray[np.float64]:
    """Compute descending Bulletin 17C Eq. 5-1 plotting positions for ``n``."""
    ranks = np.arange(n, 0, -1, dtype=float)
    return (ranks - alpha) / (n + 1.0 - 2.0 * alpha)


def empirical_pdf(
    data: ArrayLike,
    num_bins: int = 10,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calculate an empirical probability mass histogram over equal-width bins.

    Note:
        Despite the function name, the returned bin heights are discrete
        probability masses summing to ``1.0`` (divide by ``np.diff(bin_edges)``
        for probability density).

    Args:
        data: Sequence, array, or ``pd.Series`` of finite observations.
        num_bins: Integer number of histogram bins
            (``1 <= num_bins <= 1_000_000``).

    Returns:
        Tuple of ``(hist, bin_edges)`` where ``hist`` sums to ``1.0`` and
        ``bin_edges`` has length ``num_bins + 1``.

    Raises:
        ValueError: If ``num_bins`` is not an integer in range or ``data`` is
            empty or non-finite.
    """
    if (
        isinstance(num_bins, bool)
        or not isinstance(num_bins, (int, np.integer))
        or num_bins < 1
        or num_bins > _MAX_HISTOGRAM_BINS
    ):
        raise ValueError(
            f'num_bins must be an integer in 1..{_MAX_HISTOGRAM_BINS}, '
            f'got {num_bins!r}.'
        )
    arr = _validate_finite_1d(data, caller='empirical_pdf')
    hist, bin_edges = np.histogram(arr, bins=int(num_bins), density=False)
    return hist.astype(float) / float(np.sum(hist)), bin_edges


def simple_empirical_plotting_position(
    data: ArrayLike,
    plotting_position_type: str = 'weibull',
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calculate empirical exceedance probabilities via Bulletin 17C Eq. 5-1.

    Sorts the observations in ascending order (smallest to largest flow) and
    assigns descending exceedance probabilities
    ``p_i = (i - a) / (n + 1 - 2a)``, where ``i = n`` for the smallest flood
    and ``i = 1`` for the largest flood.

    Args:
        data: Sequence, array, or ``pd.Series`` of peak flow observations.
        plotting_position_type: Name of plotting position formula in
            ``PLOTTING_POSITION_TYPES``.

    Returns:
        Tuple of ``(sorted_data, exceedance_probabilities)`` where
        ``sorted_data`` is sorted ascending and ``exceedance_probabilities`` is
        sorted descending.

    Raises:
        ValueError: If ``plotting_position_type`` is unknown, ``data`` is
            empty, or ``data`` contains non-finite values.
    """
    alpha = _get_plotting_alpha(plotting_position_type)
    arr = _validate_finite_1d(data, caller='plotting positions')
    return np.sort(arr), _plotting_positions(len(arr), alpha)


def _broadcast_thresholds(
    thresholds: ArrayLike,
    n: int,
) -> NDArray[np.float64]:
    """Validate and broadcast scalar or per-observation thresholds."""
    thresh_arr = np.asarray(thresholds, dtype=float)
    if np.any(np.isnan(thresh_arr)):
        raise ValueError('thresholds cannot contain NaN values.')
    if thresh_arr.ndim == 0 or thresh_arr.size == 1:
        return np.full(n, float(thresh_arr.item()), dtype=float)
    flat = thresh_arr.ravel()
    if len(flat) != n:
        raise ValueError(
            f'Length of thresholds ({len(flat)}) must match '
            f'length of data ({n}).'
        )
    return flat


def threshold_exceedance_empirical_plotting_position(
    data: ArrayLike,
    thresholds: ArrayLike,
    plotting_position_type: str = 'weibull',
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calculate Hirsch-Stedinger threshold-exceedance plotting positions.

    Implements the Hirsch and Stedinger (1987) plotting position estimator
    described in USGS Bulletin 17C Appendix 5 (Equations 5-2 to 5-8, pp. 76-78)
    for records with Potentially Influential Low Flood (PILF) or historical
    perception thresholds in ``O(N log N)`` time.

    Observations censored below a higher perception threshold (``T_i > T_min``)
    or in unmonitored gap years (``T_i = +inf``) remain ``np.nan``. Observations
    at the lowest perception threshold ``T_min`` falling below ``T_min`` (e.g.,
    PILFs under a scalar threshold) receive plotting positions in
    ``(p_cumulative, 1.0)``.

    Args:
        data: Sequence, array, or ``pd.Series`` of peak flow observations of
            length ``n``.
        thresholds: Either a scalar perception/PILF threshold ``T`` applied
            across the record, or a sequence of per-year perception lower
            thresholds of length ``n`` (``-inf`` marks uncensored systematic
            years; ``+inf`` marks unmonitored gap years).
        plotting_position_type: Name of plotting position formula in
            ``PLOTTING_POSITION_TYPES``.

    Returns:
        Tuple of ``(sorted_data, exceedance_probabilities)`` where
        ``sorted_data`` is sorted ascending and every defined entry in
        ``exceedance_probabilities`` lies strictly in ``(0, 1)`` and is
        descending across perceptible observations.

    Raises:
        ValueError: If ``data`` is empty, contains non-finite values, or
            ``thresholds`` has an incompatible length or contains NaN.
    """
    alpha = _get_plotting_alpha(plotting_position_type)
    arr = _validate_finite_1d(data, caller='plotting positions')
    n = len(arr)
    thresh_per_obs = _broadcast_thresholds(thresholds, n)

    order = np.argsort(arr, kind='mergesort')
    sorted_data = arr[order]
    sorted_thresh = thresh_per_obs[order]
    asc_unique = np.unique(sorted_thresh)
    valid_thresh = asc_unique[asc_unique < np.inf]
    m = len(valid_thresh)

    exceedance_probs = np.full(n, np.nan, dtype=float)
    if m == 0:
        return sorted_data, exceedance_probs

    # Observation i is eligible in band j = [T_j, T_{j+1}) (with T_m = +inf)
    # iff T_i <= T_j (j >= a_i) AND x_i < T_{j+1} (j >= c_i - 1). Because both
    # are lower bounds on j, their intersection is j >= max(a_i, c_i - 1).
    req_band = np.maximum(
        np.searchsorted(valid_thresh, sorted_thresh, side='left'),
        np.searchsorted(valid_thresh, sorted_data, side='right') - 1,
    )
    eligible_by_band = np.cumsum(np.bincount(req_band, minlength=m + 1))
    band_starts = np.searchsorted(sorted_data, valid_thresh, side='left')

    p_cumulative = 0.0
    for j in range(m - 1, -1, -1):
        lo = int(band_starts[j])
        hi = n if j == m - 1 else int(band_starts[j + 1])
        if lo >= hi:
            continue

        # Only observations with perception threshold <= t_low are perceptible
        # in [t_low, t_high) (Bulletin 17C Eq. 5-7 / 5-8).
        t_low = float(valid_thresh[j])
        local_perceptible = sorted_thresh[lo:hi] <= t_low
        k_band = int(np.sum(local_perceptible))
        if k_band == 0:
            continue

        eligible_years = int(eligible_by_band[j])
        cond_prob = float(k_band) / float(eligible_years)
        p_next = p_cumulative + (1.0 - p_cumulative) * cond_prob

        band_indices = np.nonzero(local_perceptible)[0] + lo
        rel_positions = _plotting_positions(k_band, alpha)
        exceedance_probs[band_indices] = (
            p_cumulative + (p_next - p_cumulative) * rel_positions
        )
        p_cumulative = p_next

    # Assign below-minimum-threshold PILF observations strictly belonging to
    # the lowest perception threshold when remaining probability mass exists.
    if p_cumulative < 1.0:
        min_thresh = float(valid_thresh[0])
        remaining = np.nonzero(
            np.isnan(exceedance_probs) & (sorted_thresh <= min_thresh)
        )[0]
        if remaining.size > 0:
            rel_positions = _plotting_positions(int(remaining.size), alpha)
            exceedance_probs[remaining] = (
                p_cumulative + (1.0 - p_cumulative) * rel_positions
            )

    return sorted_data, exceedance_probs


class LogLogTrendFitter(base_fitter.BaseFitter):
    """Fits a double-log linear trend to empirical exceedance probabilities.

    Regresses ``y = log10(-log10(p))`` against ``x = log10(Q)`` (or linear
    ``Q`` when ``log_transform=False``) using empirical plotting positions:
    ``log10(-log10(p)) = intercept + slope * x``.

    When zero-flow years (``num_zero_flows > 0``) are present, applies the
    Jennings and Benson (1969) conditional probability adjustment.

    Attributes:
        slope: Fitted positive regression slope.
        intercept: Fitted regression intercept.
    """

    def __init__(
        self,
        data: ArrayLike,
        *,
        plotting_position_type: str = 'weibull',
        log_transform: bool = True,
    ):
        """Fit a double-log linear regression to empirical plotting positions.

        Args:
            data: Sequence, array, or ``pd.Series`` of peak flow values.
            plotting_position_type: Name of plotting position formula in
                ``PLOTTING_POSITION_TYPES``.
            log_transform: Whether to ``log10``-transform flow data.

        Raises:
            ValueError: If ``plotting_position_type`` is invalid.
            InvalidFlowValueError: If ``data`` contains negatives or NaN/inf.
            NotEnoughDataError: If fewer than 5 positive flows are provided.
            DistributionParameterError: If observations have zero variance or
                the fitted slope/intercept is non-finite or non-positive.
        """
        super().__init__(data=data, log_transform=log_transform)

        sorted_sample, exceedance_probabilities = (
            simple_empirical_plotting_position(
                data=self.sample,
                plotting_position_type=plotting_position_type,
            )
        )
        transformed_sorted = self._transform_data(sorted_sample)
        x_span = float(np.ptp(transformed_sorted))
        x_mean = float(
            transformed_sorted[0]
            + np.mean(transformed_sorted - transformed_sorted[0])
        )
        x_scale = (
            max(1.0, abs(x_mean))
            if self.log_transform
            else (abs(x_mean) if abs(x_mean) > 0.0 else 1.0)
        )
        if not np.isfinite(x_span) or x_span <= _MIN_REL_SPAN * x_scale:
            raise exceptions.DistributionParameterError(
                'Cannot fit LogLogTrendFitter on constant data with zero '
                'variance.'
            )
        y_data = np.log10(-np.log10(exceedance_probabilities))
        # Center and scale x before polyfit so shifted, huge (1e300), or tiny
        # (1e-305) linear-space records stay well-conditioned without warnings.
        dx = (transformed_sorted - x_mean) / x_span
        slope_scaled, intercept_scaled = np.polyfit(dx, y_data, deg=1)
        self.slope: float = float(slope_scaled / x_span)
        self.intercept: float = float(intercept_scaled - self.slope * x_mean)
        if (
            not np.isfinite(self.slope)
            or not np.isfinite(self.intercept)
            or self.slope <= 0.0
        ):
            raise exceptions.DistributionParameterError(
                'Cannot fit LogLogTrendFitter: fitted slope must be finite '
                f'and strictly positive, got slope={self.slope}, '
                f'intercept={self.intercept}.'
            )

    @override
    def exceedance_probabilities_from_flow_values(
        self,
        flows: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate exceedance probabilities from the double-log linear fit."""

        def _cond_exceedance(x: NDArray[np.float64]) -> NDArray[np.float64]:
            with np.errstate(over='ignore'):
                y = np.clip(
                    self.intercept + self.slope * x,
                    -_MAX_DOUBLE_LOG_Y,
                    _MAX_DOUBLE_LOG_Y,
                )
            return np.power(10.0, -np.power(10.0, y))

        return self._exceedance_with_zero_adjustment(flows, _cond_exceedance)

    @override
    def flow_values_from_exceedance_probabilities(
        self,
        exceedance_probabilities: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate flow quantiles from the double-log linear fit."""
        return self._quantiles_with_zero_adjustment(
            exceedance_probabilities,
            lambda cond_p: (
                (np.log10(-np.log10(cond_p)) - self.intercept) / self.slope
            ),
        )
