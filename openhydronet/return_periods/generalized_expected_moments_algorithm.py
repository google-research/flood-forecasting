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

"""Expected Moments Algorithm (EMA) for Log-Pearson Type III flood frequency.

Implements the Generalized Expected Moments Algorithm (Cohn et al., 1997) with
Multiple Grubbs-Beck Test (MGBT) low-outlier screening following USGS Bulletin
17C Appendix 7 (England et al., 2019, pp. 79-85):
https://pubs.usgs.gov/tm/04/b05/tm4b5.pdf
"""

from collections.abc import Sequence
from typing import override

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special as scipy_special

from openhydronet.return_periods import (
    base_fitter,
    exceptions,
    grubbs_beck_tester,
    theoretical_distribution_utilities,
)

# Relative convergence tolerance on the L-infinity moment change.
_CONVERGENCE_TOLERANCE = 1e-10

# Maximum number of EMA outer iterations before stopping.
_MAX_ITERATIONS = 1000

# Minimum negative skew bound (matching PeakFQ `sk141 = -1.41`) used when
# censoring intervals exist, ensuring alpha = 4 / skew^2 >= 2 and preventing
# EM divergence on heavily left-censored negatively skewed samples.
_MIN_SKEW = -1.41

# Maximum positive skew bound matching the USGS Bulletin 17B/17C Appendix 3
# Pearson III table limit so alpha = 4 / skew^2 >= 4/81 stays well-conditioned.
_MAX_SKEW = 9.0

# Minimum admissible standard deviation (sqrt(1e-12)) during EMA iterations
# before declaring the fitted distribution degenerate.
_MIN_STD = 1e-6

# Skew tolerance below which Wilson-Hilferty reduces to the exact Normal limit.
_ZERO_SKEW_TOL = 1e-12

# Probability floor below which interval endpoints fall back to closest point.
_MIN_INTERVAL_PROB = 1e-300

# Small-skew transition bounds for C^1 cosine blending between Wilson-Hilferty
# and exact regularized-gamma moments (avoids float64 cancellation in tau^3).
_SMALL_SKEW_LOWER = 0.005
_SMALL_SKEW_UPPER = 0.010

# Minimum uncensored sample size required for Bulletin 17C Eq. 7-5 c3 factor.
_MIN_EXACT_FOR_SKEW_CORRECTION = 2

# Relative width and log-density variation bounds for shifted 8-point
# Gauss-Legendre quadrature on narrow finite gamma intervals.
_NARROW_INTERVAL_REL_WIDTH = 1e-3
_NARROW_INTERVAL_MAX_LOG_PDF_SPAN = 5.0
_GL8_NODES, _GL8_WEIGHTS = scipy_special.roots_legendre(8)
_GL8_NODES.setflags(write=False)
_GL8_WEIGHTS.setflags(write=False)


def _apply_closest_endpoint_fallback(
    moments: tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
    ],
    valid: NDArray[np.bool_],
    z_low: NDArray[np.float64],
    z_high: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Fall back to closest endpoint when interval probability vanishes."""
    z1, z2, z3 = moments
    if np.all(valid):
        return z1, z2, z3
    z_closest = np.where(np.abs(z_low) < np.abs(z_high), z_low, z_high)
    return (
        np.where(valid, z1, z_closest),
        np.where(valid, z2, z_closest**2),
        np.where(valid, z3, z_closest**3),
    )


def _wilson_hilferty_standardized_moments(
    z_low: NDArray[np.float64],
    z_high: NDArray[np.float64],
    skew: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute standardized Pearson III interval moments via Wilson-Hilferty.

    Evaluates ``E[Z^k | z_low <= Z <= z_high]`` for ``k = 1, 2, 3`` where
    ``Z = (X - mu) / sigma`` by transforming endpoints via the inverse
    Wilson-Hilferty cube-root map, computing truncated standard-normal moments
    ``ey[i] = E[Y^i | y_lo <= Y <= y_hi]`` by integration-by-parts recursion,
    and expanding the cubic polynomial ``Z ≈ a0 + a1*Y + a2*Y^2 + a3*Y^3``.
    """
    g = float(skew)
    z_l_arr = np.asarray(z_low, dtype=float)
    z_h_arr = np.asarray(z_high, dtype=float)
    z_l_clipped = np.clip(z_l_arr, -1e20, 1e20)
    z_h_clipped = np.clip(z_h_arr, -1e20, 1e20)

    if abs(g) < _ZERO_SKEW_TOL:
        y_l, y_u = z_l_clipped, z_h_clipped
    else:
        u_l = 0.5 * g * z_l_clipped
        u_h = 0.5 * g * z_h_clipped
        c_m1_l = np.where(
            u_l > -1.0,
            np.expm1(np.log1p(np.where(u_l > -1.0, u_l, 0.0)) / 3.0),
            -1.0,
        )
        c_m1_h = np.where(
            u_h > -1.0,
            np.expm1(np.log1p(np.where(u_h > -1.0, u_h, 0.0)) / 3.0),
            -1.0,
        )
        y_l = np.clip((6.0 / g) * ((g * g) / 36.0 + c_m1_l), -1e20, 1e20)
        y_u = np.clip((6.0 / g) * ((g * g) / 36.0 + c_m1_h), -1e20, 1e20)

    y_low, y_high = np.minimum(y_l, y_u), np.maximum(y_l, y_u)
    p0 = np.maximum(
        np.where(
            y_low > 0.0,
            scipy_special.ndtr(-y_low) - scipy_special.ndtr(-y_high),
            scipy_special.ndtr(y_high) - scipy_special.ndtr(y_low),
        ),
        0.0,
    )
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
    phi_low = np.exp(-0.5 * (y_low**2)) * inv_sqrt_2pi
    phi_high = np.exp(-0.5 * (y_high**2)) * inv_sqrt_2pi

    valid = p0 > _MIN_INTERVAL_PROB
    safe_p0 = np.where(valid, p0, 1.0)
    y_low_safe = np.where(scipy_special.ndtr(y_low) > 0.0, y_low, 0.0)
    y_high_safe = np.where(scipy_special.ndtr(-y_high) > 0.0, y_high, 0.0)

    ey = np.zeros((10, len(y_low)), dtype=float)
    ey[0] = 1.0
    ey[1] = np.where(valid, (-phi_high + phi_low) / safe_p0, 0.0)
    for i in range(2, 10):
        boundary = (
            -(y_high_safe ** (i - 1)) * phi_high
            + (y_low_safe ** (i - 1)) * phi_low
        )
        ey[i] = np.where(valid, boundary / safe_p0 + (i - 1) * ey[i - 2], 0.0)

    # Wilson-Hilferty cubic polynomial coefficients and powers Z, Z^2, Z^3.
    a0 = -g * (3888.0 - 108.0 * (g**2) + (g**4)) / 23328.0
    a1 = (1.0 - (g**2) / 36.0) ** 2
    a2 = (g / 6.0) * (1.0 - (g**2) / 36.0)
    a3 = (g**2) / 108.0
    poly = np.array([a0, a1, a2, a3], dtype=float)
    p2 = np.convolve(poly, poly)
    p3 = np.convolve(p2, poly)

    return _apply_closest_endpoint_fallback(
        (poly @ ey[:4], p2 @ ey[:7], p3 @ ey[:10]),
        valid,
        z_l_arr,
        z_h_arr,
    )


def _regularized_gamma_interval(
    alpha: float,
    low: NDArray[np.float64],
    high: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute ``P(alpha, high) - P(alpha, low)`` without tail cancellation."""
    use_upper = low >= alpha
    diff = np.empty_like(low, dtype=float)
    if np.any(~use_upper):
        m = ~use_upper
        diff[m] = scipy_special.gammainc(alpha, high[m]) - (
            scipy_special.gammainc(alpha, low[m])
        )
    if np.any(use_upper):
        m = use_upper
        diff[m] = scipy_special.gammaincc(alpha, low[m]) - (
            scipy_special.gammaincc(alpha, high[m])
        )
    return np.maximum(diff, 0.0)


def _narrow_gamma_interval_moments(
    low: NDArray[np.float64],
    high: NDArray[np.float64],
    alpha: float,
    scale_ratio: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute standardized moments on narrow finite gamma intervals via GL-8.

    Integrates directly against shifted log-density ``(alpha - 1) * log(y) - y``
    on ``[low, high]`` (with ``scale_ratio = beta / sigma = 0.5 * skew``) so
    ``E[Z^2] >= E[Z]^2`` holds to machine precision even when
    ``high - low << sqrt(alpha)``.
    """
    half_width = 0.5 * (high - low)[:, np.newaxis]
    mid = 0.5 * (low + high)[:, np.newaxis]
    y_nodes = mid + half_width * _GL8_NODES[np.newaxis, :]
    z_nodes = scale_ratio * (y_nodes - alpha)

    # Shift log-density per row before exponentiating to avoid underflow.
    log_pdf = (alpha - 1.0) * np.log(np.maximum(y_nodes, 1e-300)) - y_nodes
    log_pdf = log_pdf - np.max(log_pdf, axis=1, keepdims=True)
    weights = np.exp(log_pdf) * _GL8_WEIGHTS[np.newaxis, :]
    norm = np.sum(weights, axis=1, keepdims=True)
    probs = weights / norm

    z1 = np.sum(probs * z_nodes, axis=1)
    z2 = np.sum(probs * (z_nodes**2), axis=1)
    z3 = np.sum(probs * (z_nodes**3), axis=1)
    return z1, z2, z3


def _gamma_standardized_moments(
    x_low: NDArray[np.float64],
    x_high: NDArray[np.float64],
    z_low: NDArray[np.float64],
    z_high: NDArray[np.float64],
    moments: Sequence[float] | NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute standardized Pearson III interval moments via gamma ratios."""
    sigma = float(moments[1])
    tau, alpha, beta = (
        theoretical_distribution_utilities.pearson3_parameters_from_moments(
            moments
        )
    )
    if beta > 0.0:
        lower = np.maximum(0.0, (x_low - tau) / beta)
        upper = np.maximum(lower, (x_high - tau) / beta)
    else:
        lower = np.maximum(0.0, (x_high - tau) / beta)
        upper = np.maximum(lower, (x_low - tau) / beta)

    s = beta / sigma
    d0 = _regularized_gamma_interval(alpha, lower, upper)
    d1 = _regularized_gamma_interval(alpha + 1.0, lower, upper)
    d2 = _regularized_gamma_interval(alpha + 2.0, lower, upper)
    d3 = _regularized_gamma_interval(alpha + 3.0, lower, upper)

    valid = d0 > _MIN_INTERVAL_PROB
    safe_d0 = np.where(valid, d0, 1.0)
    g1 = alpha * (d1 / safe_d0)
    g2 = alpha * (alpha + 1.0) * (d2 / safe_d0)
    g3 = alpha * (alpha + 1.0) * (alpha + 2.0) * (d3 / safe_d0)

    dy1 = g1 - alpha
    dy2 = g2 - 2.0 * alpha * g1 + alpha**2
    dy3 = g3 - 3.0 * alpha * g2 + 3.0 * (alpha**2) * g1 - alpha**3

    z1, z2, z3 = _apply_closest_endpoint_fallback(
        (s * dy1, (s**2) * dy2, (s**3) * dy3),
        valid,
        z_low,
        z_high,
    )

    # Narrow interior finite intervals suffer O(alpha^3) cancellation in
    # dy2/dy3; replace them with shifted 8-point Gauss-Legendre quadrature when
    # lower > 0 (avoiding the y = 0 singularity for alpha < 1) and the
    # log-density varies smoothly across the interval.
    safe_lower = np.where(lower > 0.0, lower, 1.0)
    safe_upper = np.where(np.isfinite(upper) & (upper > 0.0), upper, 1.0)
    log_pdf_span = np.abs(
        (alpha - 1.0) * np.log(safe_upper / safe_lower)
        - (safe_upper - safe_lower)
    )
    narrow = (
        (lower > 0.0)
        & np.isfinite(upper)
        & (upper > lower)
        & (
            (upper - lower)
            <= _NARROW_INTERVAL_REL_WIDTH * max(1.0, np.sqrt(alpha))
        )
        & (log_pdf_span <= _NARROW_INTERVAL_MAX_LOG_PDF_SPAN)
    )
    if np.any(narrow):
        nz1, nz2, nz3 = _narrow_gamma_interval_moments(
            lower[narrow],
            upper[narrow],
            alpha=alpha,
            scale_ratio=s,
        )
        z1 = np.where(narrow, nz1, z1)
        z2 = np.where(narrow, nz2, z2)
        z3 = np.where(narrow, nz3, z3)

    return z1, z2, z3


class GEMAFitter(base_fitter.BaseFitter):
    """Fits a Log-Pearson Type III distribution via Bulletin 17C EMA + MGBT.

    Note:
        Supports systematic annual peak records with automatic MGBT (or legacy
        Bulletin 17B) left-censored PILF screening. Arbitrary user-supplied
        historical flood perception thresholds are not yet exposed.

    Attributes:
        moments: Converged ``(mean, std, skew)`` in fitting space.
        iterations: Number of EMA iterations performed.
        outlier_tester: Low-outlier screening tester instance.
    """

    def __init__(
        self,
        data: ArrayLike,
        *,
        log_transform: bool = True,
        use_multiple_grubbs_beck: bool = True,
        regional_skew: float | None = None,
        regional_skew_mse: float | None = None,
    ):
        """Initialize and fit the Expected Moments Algorithm (EMA) model.

        Args:
            data: Sequence, array, or ``pd.Series`` of annual peak streamflow
                observations (may include zero flows, which are censored as
                PILFs).
            log_transform: Whether to apply a base-10 logarithmic transform.
            use_multiple_grubbs_beck: If ``True`` (default), screens for low
                outliers using the official Bulletin 17C Multiple Grubbs-Beck
                Test (``MultipleGrubbsBeckTester``). If ``False``, uses the
                legacy Bulletin 17B ``GrubbsBeckTester``.
            regional_skew: Optional finite regional skew ``G_bar`` for weighted
                skew estimation (Bulletin 17C Equation 7-10). At-site station
                skew MSE is approximated via Bulletin 17B Equation 6
                (``bulletin17b_station_skew_mse``) using the total record
                length.
            regional_skew_mse: Optional finite positive MSE ``MSE_G_bar``.

        Raises:
            ValueError: If regional skew arguments are mismatched or invalid.
            InvalidFlowValueError: If ``data`` contains negatives or NaN/inf.
            NotEnoughDataError: If fewer than 5 positive peaks are provided
                (or fewer than 10 when ``use_multiple_grubbs_beck=False``).
            DistributionParameterError: If the retained sample has degenerate
                variance or EMA fails to converge.
        """
        self._regional_prior = (
            theoretical_distribution_utilities.validate_regional_skew(
                regional_skew, regional_skew_mse
            )
        )
        super().__init__(data=data, log_transform=log_transform)

        self._set_data_intervals(
            use_multiple_grubbs_beck=use_multiple_grubbs_beck
        )
        self.iterations: int = 0
        self.moments: tuple[float, float, float] = self._fit_pearson3_moments()

    @property
    def num_pilfs(self) -> int:
        """Return count of left-censored low outliers (including zeros)."""
        return self._num_pilfs

    @override
    def exceedance_probabilities_from_flow_values(
        self,
        flows: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate annual exceedance probabilities for given flow values.

        Note:
            When ``log_transform=True``, returns unclipped ``1.0`` at
            ``Q == 0.0`` (matching the continuous Log-Pearson Type III limit).
            Positive flows are clipped strictly inside ``(0, 1)``.
        """
        arr = self._validate_flow_array(flows, allow_zero=True)
        exceedance = np.ones(arr.shape, dtype=float)
        pos_mask = (
            arr > 0.0 if self.log_transform else np.ones(arr.shape, dtype=bool)
        )
        if np.any(pos_mask):
            transformed = self._transform_data(arr[pos_mask])
            cdf = self._clip_probabilities(
                theoretical_distribution_utilities.pearson3_cdf(
                    values=transformed,
                    moments=self.moments,
                )
            )
            exceedance[pos_mask] = 1.0 - cdf
        return exceedance

    @override
    def flow_values_from_exceedance_probabilities(
        self,
        exceedance_probabilities: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate flow quantiles for given exceedance probabilities."""
        probs = self._check_exceedance_probabilities(exceedance_probabilities)
        transformed_flows = theoretical_distribution_utilities.pearson3_invcdf(
            percentiles=1.0 - probs,
            moments=self.moments,
        )
        return self._untransform_data(transformed_flows)

    def _min_std_floor(self, mean: float) -> float:
        """Return scale-appropriate degenerate standard deviation floor."""
        if self.log_transform:
            return _MIN_STD
        scale = abs(mean) if abs(mean) > 0.0 else 1.0
        return _MIN_STD * scale

    def _set_data_intervals(self, *, use_multiple_grubbs_beck: bool) -> None:
        """Screen for PILFs and record EMA lower/upper censoring bounds."""
        tester: (
            grubbs_beck_tester.MultipleGrubbsBeckTester
            | grubbs_beck_tester.GrubbsBeckTester
        )
        if use_multiple_grubbs_beck:
            tester = grubbs_beck_tester.MultipleGrubbsBeckTester(
                data=self.transformed_sample,
                num_zero_flows=self.num_zero_flows,
                is_log_transformed=self.log_transform,
            )
        else:
            tester = grubbs_beck_tester.GrubbsBeckTester(
                data=self.transformed_sample,
                num_zero_flows=self.num_zero_flows,
                is_log_transformed=self.log_transform,
            )

        num_pilfs = tester.klow
        if self.log_transform:
            in_pop = tester.in_population_sample
        else:
            # Low-outlier screening operates in log10 space even on linear
            # inputs; retain matching upper order statistics in linear space.
            sorted_linear = np.sort(self.transformed_sample)
            n_retained = len(tester.in_population_sample)
            in_pop = sorted_linear[len(sorted_linear) - n_retained :]

        self.outlier_tester = tester
        self._in_population_sample = in_pop
        self._num_pilfs = num_pilfs
        self._pilf_low_bound = -np.inf if self.log_transform else 0.0
        self._pilf_threshold = float(in_pop[0]) if num_pilfs > 0 else None

    def _run_ema_loop(
        self,
        init_moments: tuple[float, float, float],
        *,
        pilf_threshold: float,
        regional_prior: tuple[float, float] | None = None,
        station_skew_mse: float | None = None,
    ) -> tuple[tuple[float, float, float], int]:
        """Run EMA fixed-point iteration on censored + exact observations."""
        x_exact = self._in_population_sample
        n_exact = len(x_exact)
        n_pilfs = self._num_pilfs
        n_total = float(n_exact + n_pilfs)
        c2 = float(n_exact) / float(n_exact - 1) if n_exact > 1 else 1.0
        c3 = (
            float(n_exact**2) / float((n_exact - 1) * (n_exact - 2))
            if n_exact > _MIN_EXACT_FOR_SKEW_CORRECTION
            else 1.0
        )
        # All PILF intervals share identical [pilf_low_bound, pilf_threshold],
        # so evaluating one 1-element interval and multiplying by n_pilfs gives
        # identical math with up to 30x+ fewer gamma calls.
        pilf_low = np.array([self._pilf_low_bound], dtype=float)
        pilf_high = np.array([pilf_threshold], dtype=float)
        sum_exact = float(np.sum(x_exact))

        moments = init_moments
        max_rel_diff = np.inf
        for iteration in range(1, _MAX_ITERATIONS + 1):
            mu, sigma, _ = moments
            z1_arr, z2_arr, z3_arr = self._standardized_interval_moments(
                x_low=pilf_low,
                x_high=pilf_high,
                moments=moments,
            )
            z1, z2, z3 = float(z1_arr[0]), float(z2_arr[0]), float(z3_arr[0])
            ex1 = mu + sigma * z1
            ex_mean = (sum_exact + n_pilfs * ex1) / n_total

            dm = mu - ex_mean
            ex2 = (sigma**2) * z2 + 2.0 * sigma * dm * z1 + dm**2
            ex3 = (
                (sigma**3) * z3
                + 3.0 * (sigma**2) * dm * z2
                + 3.0 * sigma * (dm**2) * z1
                + dm**3
            )

            exact_dev = x_exact - ex_mean
            mu2 = float((c2 * np.sum(exact_dev**2) + n_pilfs * ex2) / n_total)
            mu3 = float((c3 * np.sum(exact_dev**3) + n_pilfs * ex3) / n_total)

            min_std = self._min_std_floor(ex_mean)
            std = (
                float(np.sqrt(mu2)) if (np.isfinite(mu2) and mu2 > 0.0) else 0.0
            )
            if not np.isfinite(std) or std <= min_std:
                raise exceptions.DistributionParameterError(
                    'EMA standard deviation collapsed to a degenerate value '
                    f'(std={std:.3e} <= {min_std:.3e}).'
                )

            skew = float(mu3 / (std**3))
            if not np.isfinite(skew):
                raise exceptions.DistributionParameterError(
                    f'EMA produced non-finite skew ({skew}).'
                )

            skew = theoretical_distribution_utilities.adjust_skew(
                skew,
                record_length=int(n_total),
                regional_prior=regional_prior,
                station_skew_mse=station_skew_mse,
                bounds=(_MIN_SKEW, _MAX_SKEW),
            )
            new_moments = (ex_mean, std, skew)
            if not np.all(np.isfinite(new_moments)):
                raise exceptions.DistributionParameterError(
                    f'EMA produced non-finite moments: {new_moments}.'
                )

            max_rel_diff = float(
                np.max(
                    [
                        abs(a - b) / max(1.0, abs(a), abs(b))
                        for a, b in zip(moments, new_moments, strict=True)
                    ]
                )
            )
            moments = new_moments
            if max_rel_diff <= _CONVERGENCE_TOLERANCE:
                return moments, iteration

        raise exceptions.DistributionParameterError(
            f'EMA failed to converge within {_MAX_ITERATIONS} iterations '
            f'(max relative moment change {max_rel_diff:.3e} > '
            f'{_CONVERGENCE_TOLERANCE:.3e}).'
        )

    def _fit_pearson3_moments(self) -> tuple[float, float, float]:
        """Solve the Bulletin 17C EMA moment equations iteratively."""
        in_pop = self._in_population_sample
        mean, std, raw_skew = theoretical_distribution_utilities.sample_moments(
            in_pop
        )
        min_std = self._min_std_floor(mean)
        if not np.isfinite(std) or std <= min_std:
            raise exceptions.DistributionParameterError(
                'Cannot fit Pearson Type III distribution via EMA when the '
                'retained uncensored sample has degenerate variance '
                f'(std={std:.3e} <= {min_std:.3e}).'
            )

        # Fast path: with zero censored PILFs, the EMA fixed point equals
        # sample moments (with optional regional skew weighting) in one step,
        # without imposing the censoring lower skew floor (-1.41), while still
        # enforcing symmetric Bulletin 17B/17C conditioning bounds [-9, +9].
        if self._num_pilfs == 0:
            skew = theoretical_distribution_utilities.adjust_skew(
                raw_skew,
                record_length=len(in_pop),
                regional_prior=self._regional_prior,
                bounds=(-_MAX_SKEW, _MAX_SKEW),
            )
            moments = (mean, std, skew)
            theoretical_distribution_utilities.pearson3_parameters_from_moments(
                moments
            )
            self.iterations = 1
            return moments

        if self._pilf_threshold is None:
            raise exceptions.DistributionParameterError(
                'Internal error: missing PILF threshold for censored EMA fit.'
            )
        init_skew = theoretical_distribution_utilities.adjust_skew(
            raw_skew,
            bounds=(_MIN_SKEW, _MAX_SKEW),
        )
        moments, iterations = self._run_ema_loop(
            (mean, std, init_skew),
            pilf_threshold=self._pilf_threshold,
        )

        if self._regional_prior is not None:
            # Compute at-site station skew MSE once from the converged at-site
            # EMA skew so the |G| = 0.90 jump discontinuity in Bulletin 17B
            # Eq. 6 cannot induce a limit cycle inside the fixed-point map.
            fixed_mse_g = (
                theoretical_distribution_utilities.bulletin17b_station_skew_mse(
                    record_length=len(in_pop) + self._num_pilfs,
                    station_skew=moments[2],
                )
            )
            moments, iterations = self._run_ema_loop(
                moments,
                pilf_threshold=self._pilf_threshold,
                regional_prior=self._regional_prior,
                station_skew_mse=fixed_mse_g,
            )

        self.iterations = iterations
        return moments

    def _standardized_interval_moments(
        self,
        x_low: NDArray[np.float64],
        x_high: NDArray[np.float64],
        moments: Sequence[float] | NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Compute standardized interval moments for truncated Pearson III.

        Evaluates ``E[Z^k | z_low <= Z <= z_high]`` for ``k = 1, 2, 3``, using
        Wilson-Hilferty for ``|skew| <= 0.005``, regularized gamma for
        ``|skew| >= 0.010``, and a smooth ``C^1`` cosine blend in between.
        """
        mu = float(moments[0])
        sigma = float(moments[1])
        skew = float(moments[2])
        if not np.isfinite(skew):
            raise exceptions.DistributionParameterError(
                f'Skew must be finite; got {skew}.'
            )
        z_low = (x_low - mu) / sigma
        z_high = (x_high - mu) / sigma
        abs_g = abs(skew)

        if abs_g <= _SMALL_SKEW_LOWER:
            return _wilson_hilferty_standardized_moments(
                z_low=z_low, z_high=z_high, skew=skew
            )
        if abs_g >= _SMALL_SKEW_UPPER:
            return _gamma_standardized_moments(
                x_low=x_low,
                x_high=x_high,
                z_low=z_low,
                z_high=z_high,
                moments=moments,
            )

        z1_wh, z2_wh, z3_wh = _wilson_hilferty_standardized_moments(
            z_low=z_low, z_high=z_high, skew=skew
        )
        z1_gam, z2_gam, z3_gam = _gamma_standardized_moments(
            x_low=x_low,
            x_high=x_high,
            z_low=z_low,
            z_high=z_high,
            moments=moments,
        )
        t = (abs_g - _SMALL_SKEW_LOWER) / (
            _SMALL_SKEW_UPPER - _SMALL_SKEW_LOWER
        )
        w = 0.5 * (1.0 - float(np.cos(np.pi * t)))
        return (
            w * z1_gam + (1.0 - w) * z1_wh,
            w * z2_gam + (1.0 - w) * z2_wh,
            w * z3_gam + (1.0 - w) * z3_wh,
        )
