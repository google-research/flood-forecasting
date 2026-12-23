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

"""Single and Multiple Grubbs-Beck tests for low-outlier (PILF) screening.

Implements:

1. ``MultipleGrubbsBeckTester``: The official USGS Bulletin 17C Appendix 6
   Multiple Grubbs-Beck Test (MGBT) of Cohn et al. (2013), Water Resources
   Research 49(8), 5047-5058, using orthogonal-t Gaussian quadrature over order
   statistics.
2. ``GrubbsBeckTester``: Sequential screening using the legacy USGS Bulletin
   17B Appendix 4 10% Grubbs-Beck critical-value table.

References:
    - England, J.F., Jr., et al. (2019), Guidelines for determining flood flow
      frequency—Bulletin 17C: U.S. Geological Survey Techniques and Methods,
      book 4, chap. B5, https://pubs.usgs.gov/tm/04/b05/tm4b5.pdf
    - Cohn, T.A., et al. (2013), A generalized Grubbs-Beck test statistic for
      detecting multiple potentially influential low outliers in flood series,
      Water Resources Research, 49(8), 5047-5058.
"""

import csv
import functools
from collections.abc import Mapping
from importlib import resources
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special as scipy_special
from scipy import stats as scipy_stats

from openhydronet.return_periods import exceptions

# Sample size bounds for the Bulletin 17B K_n critical value table.
_MIN_B17B_SAMPLE_SIZE = 10
_MAX_B17B_SAMPLE_SIZE = 149

# Minimum positive sample size for MGBT order-statistic evaluation.
_MIN_MGBT_SAMPLE_SIZE = 5

# Minimum sample size for order-statistic p-value evaluation (`r <= n - 2`).
_MIN_ORDER_STAT_SAMPLE_SIZE = 3

# Degrees-of-freedom threshold above which PeakFQ uses the Abramowitz & Stegun
# Eq. 26.7.10 normal approximation for the noncentral-t survival function.
_NCT_NORMAL_APPROX_DF_THRESHOLD = 20.0

# Minimum orthogonalized variance threshold before evaluating the exact
# degenerate sigma_mp -> 0+ chi-squared limit in MGBT quadrature.
_MIN_ORTHOGONAL_VARIANCE = 1e-12

# Relative std guard preventing 1-ULP noise on constant upper tails from
# triggering spurious MGBT censoring.
_MIN_REL_STD = 1e-12

# Lu / Stedinger closed-form 10% Grubbs-Beck critical-value coefficients used
# by USGS PeakFQ (`emafit.f`) when >= 50% of annual peaks are zero flows.
_GBT_LU_C0 = -0.9043
_GBT_LU_C1 = 3.345
_GBT_LU_C2 = -0.4046

# Number of Gauss-Legendre quadrature nodes and chunk size for bounded-memory
# orthogonal-t p-value evaluation.
_MGBT_QUADRATURE_NODES = 128
_MGBT_BATCH_SIZE = 512
_QUAD_EPS = float(np.sqrt(np.finfo(float).eps))
_GL_NODES, _GL_WEIGHTS = scipy_special.roots_legendre(_MGBT_QUADRATURE_NODES)
_GL_U = 0.5 * (1.0 - 2.0 * _QUAD_EPS) * _GL_NODES + 0.5
_GL_W = 0.5 * (1.0 - 2.0 * _QUAD_EPS) * _GL_WEIGHTS
for _arr in (_GL_NODES, _GL_WEIGHTS, _GL_U, _GL_W):
    _arr.setflags(write=False)

# Largest finite log10 threshold whose 10**x fits in float64.
_MAX_LOG10_VALUE = float(np.log10(np.finfo(float).max))


@functools.cache
def _load_kn_table() -> Mapping[int, float]:
    """Load and cache the bundled Bulletin 17B K_n critical-value table."""
    table_resource = resources.files('openhydronet.return_periods').joinpath(
        'bulletin17b_kn_table.csv'
    )
    table: dict[int, float] = {}
    with table_resource.open('r', encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            table[int(float(row['Sample Size']))] = float(row['KN Value'])
    return MappingProxyType(table)


def _eval_positive_sigma_sf(
    q_stat: NDArray[np.float64],
    df: NDArray[np.float64],
    ncp: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate noncentral-t survival function where ``sigma_sq > 0``.

    Matches USGS PeakFQ's noncentral-t CDF: uses the Abramowitz & Stegun
    (1964, p. 949) Eq. 26.7.10 normal approximation when degrees of freedom
    ``nu = 2 * alpha > 20``, and exact ``scipy.stats.nct.sf`` otherwise.
    """
    res = np.empty_like(q_stat, dtype=float)
    m_gt20 = df > _NCT_NORMAL_APPROX_DF_THRESHOLD
    if np.any(m_gt20):
        q_m = q_stat[m_gt20]
        df_m = df[m_gt20]
        ncp_m = ncp[m_gt20]
        # Scale with hypot(1, q / sqrt(2 * df)) so q**2 cannot overflow for
        # huge |omega| >= 1e155 (where naive q**2 -> inf would yield p = 0.5).
        scale = np.sqrt(2.0 * df_m)
        denom = np.hypot(1.0, q_m / scale)
        finite_denom = np.isfinite(denom)
        safe_denom = np.where(finite_denom, denom, 1.0)
        z_approx = np.where(
            finite_denom,
            (q_m / safe_denom) * (1.0 - 1.0 / (4.0 * df_m))
            - (ncp_m / safe_denom),
            np.sign(q_m) * np.inf,
        )
        res[m_gt20] = scipy_special.ndtr(-z_approx)
    if np.any(~m_gt20):
        m_le20 = ~m_gt20
        res[m_le20] = scipy_stats.nct.sf(
            q_stat[m_le20], df=df[m_le20], nc=ncp[m_le20]
        )
    return res


def _eval_degenerate_sigma_limit(
    lhs: NDArray[np.float64],
    rhs: NDArray[np.float64],
    df: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate exact ``sigma_mp -> 0+`` limit of ``P(T > q_stat)``.

    When the first-order delta-method approximation yields ``sigma_sq <= 0``
    (possible on small samples with ``k = n - r <= 3`` at upper-tail nodes),
    ``M_p = M - lambda * S`` approaches the constant ``mu_mp``, reducing
    ``P((sigma_mp * Z + lhs) / sqrt(chi2(df) / df) > rhs)`` to an exact
    chi-squared probability.
    """
    res = np.full_like(lhs, np.nan, dtype=float)
    zero_zero = (lhs == 0.0) & (rhs == 0.0)
    always_one = ((lhs >= 0.0) & (rhs < 0.0)) | ((lhs > 0.0) & (rhs == 0.0))
    always_zero = ((lhs < 0.0) & (rhs >= 0.0)) | ((lhs == 0.0) & (rhs > 0.0))
    pos_pos = (lhs > 0.0) & (rhs > 0.0)
    neg_neg = (lhs < 0.0) & (rhs < 0.0)

    res[zero_zero] = 0.5
    res[always_one] = 1.0
    res[always_zero] = 0.0
    if np.any(pos_pos):
        x_val = df[pos_pos] * (lhs[pos_pos] / rhs[pos_pos]) ** 2
        res[pos_pos] = scipy_stats.chi2.cdf(x_val, df=df[pos_pos])
    if np.any(neg_neg):
        x_val = df[neg_neg] * (lhs[neg_neg] / rhs[neg_neg]) ** 2
        res[neg_neg] = scipy_stats.chi2.sf(x_val, df=df[neg_neg])
    return res


def _mgbt_pvalues_batch(
    n: int,
    r_batch: NDArray[np.intp],
    omega_batch: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate one bounded-memory batch of MGBT orthogonal-t p-values."""
    r_col = r_batch[:, np.newaxis].astype(float)
    b_col = (n + 1 - r_batch)[:, np.newaxis].astype(float)
    w_col = omega_batch[:, np.newaxis].astype(float)
    k_col = (n - r_batch)[:, np.newaxis].astype(float)

    # Map Gauss-Legendre nodes u in (0, 1) through inverse Beta(r, n+1-r) CDF
    # to standard normal order-statistic thresholds z_r (Cohn et al. 2013).
    br = scipy_special.betaincinv(r_col, b_col, _GL_U[np.newaxis, :])
    zr = scipy_special.ndtri(br)

    # Inverse Mills ratio phi(z_r) / (1 - Phi(z_r)) and raw conditional normal
    # moments E[Z^m | Z > z_r] for m = 1..4 via integration-by-parts recursion.
    inv_mills = np.exp(scipy_stats.norm.logpdf(zr) - scipy_stats.norm.logsf(zr))
    e1 = inv_mills
    e2 = 1.0 + inv_mills * zr
    e3 = 2.0 * e1 + inv_mills * (zr**2)
    e4 = 3.0 * e2 + inv_mills * (zr**3)

    # Central moments of Z | Z > z_r and covariance V of (M, S^2) for k = n - r
    # retained upper observations (Cohn et al. 2013, Eq. 11-15).
    cm2 = e2 - e1**2
    cm3 = e3 - 3.0 * e2 * e1 + 2.0 * (e1**3)
    cm4 = e4 - 4.0 * e3 * e1 + 6.0 * e2 * (e1**2) - 3.0 * (e1**4)

    v11 = cm2 / k_col
    v12 = cm3 / np.sqrt(k_col * (k_col - 1.0))
    v22 = (cm4 - cm2**2) / k_col + (2.0 / (k_col * (k_col - 1.0))) * (cm2**2)

    # Satterthwaite chi-squared approximation for S^2 and expected std E[S].
    alpha = (cm2**2) / v22
    beta = v22 / cm2
    expected_std = np.sqrt(beta) * np.exp(
        scipy_special.gammaln(alpha + 0.5) - scipy_special.gammaln(alpha)
    )

    # Orthogonalize M_p = M - lambda * S so M_p is uncorrelated with S.
    cov12 = v12 / (2.0 * expected_std)
    cov22 = cm2 - expected_std**2
    lamb = cov12 / cov22
    etap = w_col + lamb
    mu_mp = e1 - lamb * expected_std
    sigma_sq = v11 - (cov12**2) / cov22
    df = 2.0 * alpha

    res = np.empty_like(sigma_sq, dtype=float)
    pos_sig = sigma_sq > _MIN_ORTHOGONAL_VARIANCE
    if np.any(pos_sig):
        sigma_mp = np.sqrt(sigma_sq[pos_sig])
        with np.errstate(over='ignore'):
            q_stat = -(np.sqrt(cm2[pos_sig]) / sigma_mp) * etap[pos_sig]
        res[pos_sig] = _eval_positive_sigma_sf(
            q_stat=q_stat,
            df=df[pos_sig],
            ncp=(mu_mp[pos_sig] - zr[pos_sig]) / sigma_mp,
        )
    if np.any(~pos_sig):
        deg = ~pos_sig
        with np.errstate(over='ignore'):
            rhs = -np.sqrt(cm2[deg]) * etap[deg]
        res[deg] = _eval_degenerate_sigma_limit(
            lhs=mu_mp[deg] - zr[deg],
            rhs=rhs,
            df=df[deg],
        )

    p_vals = res @ _GL_W
    if not (np.all(np.isfinite(res)) and np.all(np.isfinite(p_vals))):
        raise exceptions.DistributionParameterError(
            'MGBT Gaussian quadrature produced non-finite values.'
        )
    return np.clip(p_vals, 0.0, 1.0)


def _mgbt_pvalues_vectorized(
    n: int,
    r_indices: NDArray[np.intp],
    omega_values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate MGBT p-values ``p(r; omega_r, n)`` via chunked quadrature.

    Integrates the conditional noncentral Student's t distribution over the
    ``Beta(r, n + 1 - r)`` distribution of the ``r``-th uniform order statistic
    following Cohn et al. (2013) Equations 11-18 in bounded-memory chunks.
    """
    if len(r_indices) == 0:
        return np.empty(0, dtype=float)
    if n < _MIN_ORDER_STAT_SAMPLE_SIZE:
        raise ValueError(
            f'Sample size n must be >= {_MIN_ORDER_STAT_SAMPLE_SIZE}; got {n}.'
        )
    if np.any((r_indices < 1) | (r_indices > n - 2)):
        raise ValueError(
            'Order-statistic indices r must satisfy 1 <= r <= n - 2 '
            f'(1 <= r <= {n - 2}); got {r_indices.tolist()}.'
        )
    if np.any(~np.isfinite(omega_values)):
        raise ValueError(
            'All generalized Grubbs-Beck statistics omega must be finite.'
        )

    out = np.empty(len(r_indices), dtype=float)
    for start in range(0, len(r_indices), _MGBT_BATCH_SIZE):
        stop = start + _MGBT_BATCH_SIZE
        out[start:stop] = _mgbt_pvalues_batch(
            n=n,
            r_batch=r_indices[start:stop],
            omega_batch=omega_values[start:stop],
        )
    return out


def mgbt_order_statistic_pvalue(
    n: int,
    r: int,
    omega: float,
) -> float:
    """Compute the MGBT p-value for a single order statistic ``(r, omega, n)``.

    Args:
        n: Total sample size (``n >= 3``).
        r: 1-based order-statistic index (``1 <= r <= n - 2``).
        omega: Finite generalized Grubbs-Beck test statistic ``omega_r``.

    Returns:
        MGBT p-value in ``[0, 1]``.

    Raises:
        ValueError: If ``n < 3``, ``r`` is outside ``1 <= r <= n - 2``, or
            ``omega`` is non-finite.
        DistributionParameterError: If quadrature yields non-finite values.
    """
    res = _mgbt_pvalues_vectorized(
        n=n,
        r_indices=np.asarray([r], dtype=np.intp),
        omega_values=np.asarray([omega], dtype=float),
    )
    return float(res[0])


def _prepare_outlier_samples(
    data: ArrayLike,
    num_zero_flows: int,
    *,
    is_log_transformed: bool,
    min_positive: int,
    test_name: str,
) -> tuple[NDArray[np.float64], int, int]:
    """Validate and sort positive ``log10`` observations and zero count."""
    if (
        isinstance(num_zero_flows, bool)
        or not isinstance(num_zero_flows, (int, np.integer))
        or num_zero_flows < 0
    ):
        raise ValueError('num_zero_flows must be a non-negative integer.')
    zero_extra = int(num_zero_flows)
    arr = np.asarray(data, dtype=float).ravel()
    if not is_log_transformed:
        if np.any(arr < 0.0) or np.any(~np.isfinite(arr)):
            raise exceptions.InvalidFlowValueError(
                'Raw flow values cannot be negative, NaN, or infinite.'
            )
        zero_count = int(np.sum(arr == 0.0)) + zero_extra
        sorted_positive = np.sort(np.log10(arr[arr > 0.0]))
    else:
        if np.any(~np.isfinite(arr)):
            raise exceptions.InvalidFlowValueError(
                'Log-transformed flow values cannot be NaN or infinite.'
            )
        zero_count = zero_extra
        sorted_positive = np.sort(arr)

    n_total = zero_count + len(sorted_positive)
    if len(sorted_positive) < min_positive:
        raise exceptions.NotEnoughDataError(
            f'{test_name} requires at least {min_positive} positive '
            f'observations; got {len(sorted_positive)}.'
        )
    return sorted_positive, zero_count, n_total


def _pilf_threshold_in_flow_units(log_threshold: float) -> float:
    """Convert a ``log10`` PILF threshold to flow units safely."""
    if not np.isfinite(log_threshold):
        return 0.0
    if log_threshold > _MAX_LOG10_VALUE:
        raise exceptions.DistributionParameterError(
            f'Log10 PILF threshold {log_threshold:.2f} exceeds float64 range '
            f'for 10**x (limit={_MAX_LOG10_VALUE:.2f}).'
        )
    return float(10.0**log_threshold)


def _compute_omega_statistics(
    sorted_positive: NDArray[np.float64],
    zero_count: int,
    n_total: int,
) -> NDArray[np.float64]:
    """Compute generalized Grubbs-Beck statistics for ``r = 1..floor(n/2)``.

    Evaluates the exact analytical limit as the ``Z = zero_count`` zero flows
    approach ``0+`` (``log10(Q) = -M -> -inf``):

    - For ``1 <= r < Z``, ``Z - r`` zeros remain in the upper sample alongside
      ``n - Z`` positive flows, so ``omega_r`` converges to the scale-invariant
      limit ``-sqrt((n - Z) * (n - r - 1) / ((n - r) * (Z - r)))``.
    - For ``r = Z``, the upper sample contains only positive flows while
      ``X_(Z) -> -inf``, so ``omega_Z = -inf`` (``p_Z = 0``).
    - For ``r > Z``, ``omega_r`` is computed in ``O(n)`` via reverse Welford
      suffix moments over ``sorted_positive``.
    """
    n2 = n_total // 2
    omega_stats = np.empty(n2, dtype=float)

    # Regime 1: 1 <= r < zero_count (exact scale-invariant zero-flow limit).
    n_lt = min(n2, max(0, zero_count - 1))
    if n_lt > 0:
        r_lt = np.arange(1, n_lt + 1, dtype=float)
        omega_stats[:n_lt] = -np.sqrt(
            ((n_total - zero_count) * (n_total - r_lt - 1.0))
            / ((n_total - r_lt) * (zero_count - r_lt))
        )

    # Regime 2: r == zero_count -> omega_Z = -inf (p_Z = 0).
    if 1 <= zero_count <= n2:
        omega_stats[zero_count - 1] = -np.inf

    # Regime 3: r > zero_count -> O(n) reverse Welford over sorted_positive.
    if n2 > zero_count:
        n_pos = len(sorted_positive)
        max_pos_idx = n2 - zero_count - 1
        top_val = float(sorted_positive[-1])
        count = 1
        mean_upper = top_val
        m2_upper = 0.0
        for pos_idx in range(n_pos - 2, -1, -1):
            if pos_idx <= max_pos_idx:
                std_upper = float(np.sqrt(m2_upper / (count - 1)))
                # Guard constant upper tails against 1-ULP float64 noise so
                # MGBT never censors into a zero-variance retained sample.
                if top_val <= float(
                    sorted_positive[pos_idx + 1]
                ) or std_upper <= _MIN_REL_STD * max(1.0, abs(mean_upper)):
                    omega_stats[zero_count + pos_idx] = 0.0
                else:
                    omega_stats[zero_count + pos_idx] = (
                        float(sorted_positive[pos_idx]) - mean_upper
                    ) / std_upper
            val = float(sorted_positive[pos_idx])
            count += 1
            delta = val - mean_upper
            mean_upper += delta / count
            m2_upper += delta * (val - mean_upper)

    return omega_stats


class MultipleGrubbsBeckTester:
    """Official USGS Bulletin 17C Multiple Grubbs-Beck Test (MGBT) for PILFs.

    Screens up to the lowest ``floor(n / 2)`` observations of an annual flood
    series for Potentially Influential Low Floods (PILFs) using the outward
    (``alpha_out = 0.005``) and inward (``alpha_in = 0.10``) sweeps defined in
    Cohn et al. (2013) and USGS Bulletin 17C Appendix 6.

    Note:
        ``threshold``, ``in_population_sample``, and
        ``out_of_population_sample`` are always stored in ``log10`` discharge
        space regardless of ``is_log_transformed``. Use ``pilf_threshold`` to
        read the screening threshold directly in flow units.
    """

    def __init__(
        self,
        data: ArrayLike,
        *,
        alpha_out: float = 0.005,
        alpha_in: float = 0.10,
        num_zero_flows: int = 0,
        is_log_transformed: bool = False,
    ):
        """Run the Multiple Grubbs-Beck Test on a flood series.

        Args:
            data: Sequence, array, or ``pd.Series`` of annual peak flows.
                By default (``is_log_transformed=False``), treated as raw
                discharge values (which may include ``0.0``). If
                ``is_log_transformed=True``, treated as already
                ``log10``-transformed positive flows, with ``num_zero_flows``
                specifying any additional zero-flow years in the record.
            alpha_out: Significance level for the outward sweep from the median
                (Bulletin 17C default: ``0.005``).
            alpha_in: Significance level for the inward sweep from the smallest
                observation (Bulletin 17C default: ``0.10``).
            num_zero_flows: Additional zero-flow years in the record.
            is_log_transformed: Whether ``data`` is already ``log10``-scaled.

        Raises:
            InvalidFlowValueError: If ``data`` contains NaN/inf (or negatives
                when ``is_log_transformed=False``).
            NotEnoughDataError: If fewer than 5 positive observations exist.
            ValueError: If ``alpha_out`` / ``alpha_in`` are outside ``(0, 1)``
                or ``num_zero_flows < 0``.
            DistributionParameterError: If MGBT quadrature yields non-finite
                values.
        """
        if not (0.0 < alpha_out < 1.0) or not (0.0 < alpha_in < 1.0):
            raise ValueError(
                'Significance levels alpha_out and alpha_in must be in (0, 1).'
            )

        sorted_positive, zero_count, n_total = _prepare_outlier_samples(
            data=data,
            num_zero_flows=num_zero_flows,
            is_log_transformed=is_log_transformed,
            min_positive=_MIN_MGBT_SAMPLE_SIZE,
            test_name='MGBT',
        )
        self._num_zero_flows = zero_count
        n2 = n_total // 2

        if zero_count >= n2:
            # Per USGS Bulletin 17C / PeakFQ (`emafit.f`), when >= 50% of peaks
            # are zero flows, MGBT reaches its censoring limit and substitutes
            # the single-outlier Grubbs-Beck test (Lu/Stedinger K_n formula) on
            # the positive log10 peaks in O(n_pos) without quadrature.
            self._omega_statistics = np.empty(0, dtype=float)
            self._p_values = np.empty(0, dtype=float)
            n_pos = len(sorted_positive)
            log_n_pos = float(np.log10(n_pos))
            k_lu = (
                _GBT_LU_C0
                + _GBT_LU_C1 * float(np.sqrt(log_n_pos))
                + _GBT_LU_C2 * log_n_pos
            )
            mean_pos = float(np.mean(sorted_positive))
            std_pos = float(np.std(sorted_positive, ddof=1))
            gb_crit = mean_pos - k_lu * std_pos
            pos_low = int(np.sum(sorted_positive < gb_crit))
            klow = zero_count + min(pos_low, n_pos - 1)
        else:
            omega_stats = _compute_omega_statistics(
                sorted_positive=sorted_positive,
                zero_count=zero_count,
                n_total=n_total,
            )
            p_values = np.zeros(n2, dtype=float)
            finite_mask = np.isfinite(omega_stats)
            if np.any(finite_mask):
                r_finite = np.nonzero(finite_mask)[0] + 1
                p_values[finite_mask] = _mgbt_pvalues_vectorized(
                    n=n_total,
                    r_indices=r_finite,
                    omega_values=omega_stats[finite_mask],
                )
            self._omega_statistics = omega_stats
            self._p_values = p_values
            # Bulletin 17C two-stage sweep: outward from median at alpha_out,
            # inward from smallest observation at alpha_in.
            out_hits = np.flatnonzero(p_values < alpha_out)
            outward_klow = int(out_hits[-1]) + 1 if out_hits.size else 0
            in_misses = np.flatnonzero(~(p_values < alpha_in))
            inward_klow = int(in_misses[0]) if in_misses.size else len(p_values)
            klow = max(outward_klow, inward_klow, zero_count)

        positive_outliers = max(0, klow - zero_count)
        candidate_thresh = (
            float(sorted_positive[positive_outliers]) if klow > 0 else -np.inf
        )
        strictly_below = sorted_positive < candidate_thresh
        self._klow = zero_count + int(np.sum(strictly_below))
        self._threshold = candidate_thresh if self._klow > 0 else -np.inf
        self._out_of_pop_sample = sorted_positive[strictly_below]
        self._in_pop_sample = sorted_positive[~strictly_below]

    @property
    def in_population_sample(self) -> NDArray[np.float64]:
        """Return retained ``log10`` observations at or above ``threshold``."""
        return self._in_pop_sample.copy()

    @property
    def out_of_population_sample(self) -> NDArray[np.float64]:
        """Return positive ``log10`` low outliers strictly below threshold."""
        return self._out_of_pop_sample.copy()

    @property
    def threshold(self) -> float:
        """Return the PILF threshold in ``log10`` space (``-inf`` if none)."""
        return self._threshold

    @property
    def pilf_threshold(self) -> float:
        """Return the PILF threshold in flow units (``0.0`` when none)."""
        return _pilf_threshold_in_flow_units(self._threshold)

    @property
    def klow(self) -> int:
        """Return the total number of low outliers (including zero flows)."""
        return self._klow

    @property
    def num_zero_flows(self) -> int:
        """Return the number of zero-flow observations in the MGBT record."""
        return self._num_zero_flows

    @property
    def p_values(self) -> NDArray[np.float64]:
        """Return MGBT p-values for ``r = 1..n//2`` (empty if zeros >= n/2)."""
        return self._p_values.copy()

    @property
    def omega_statistics(self) -> NDArray[np.float64]:
        """Return generalized Grubbs-Beck statistics (empty if zeros >= n/2)."""
        return self._omega_statistics.copy()


class GrubbsBeckTester:
    """Sequential low-outlier test using the Bulletin 17B K_n table.

    Applies sequential iterative screening from the smallest positive
    observation upward using the 10% significance critical value table from
    USGS Bulletin 17B Appendix 4 (``bulletin17b_kn_table.csv``, covering
    ``n = 10..149`` and clamped at ``K_149`` for larger samples), and records
    the smallest retained value as ``threshold``. For full Bulletin 17C
    compliance, prefer ``MultipleGrubbsBeckTester``.

    Note:
        Matches ``MultipleGrubbsBeckTester``: ``data`` defaults to raw flow
        units (``is_log_transformed=False``), while ``threshold``,
        ``in_population_sample``, and ``out_of_population_sample`` are always
        stored in ``log10`` discharge space. Use ``pilf_threshold`` for flow
        units.
    """

    def __init__(
        self,
        data: ArrayLike,
        *,
        num_zero_flows: int = 0,
        is_log_transformed: bool = False,
    ):
        """Run the sequential Bulletin 17B Grubbs-Beck test on a flood series.

        Args:
            data: Sequence, array, or ``pd.Series`` of annual peak flows.
                By default (``is_log_transformed=False``), treated as raw
                discharge values (which may include ``0.0``). If
                ``is_log_transformed=True``, treated as already
                ``log10``-transformed positive flows.
            num_zero_flows: Additional zero-flow years in the record.
            is_log_transformed: Whether ``data`` is already ``log10``-scaled.

        Raises:
            InvalidFlowValueError: If ``data`` contains NaN/inf (or negatives
                when ``is_log_transformed=False``).
            NotEnoughDataError: If fewer than 10 positive observations exist.
            ValueError: If ``num_zero_flows`` is not a non-negative integer.
        """
        sorted_positive, zero_count, _ = _prepare_outlier_samples(
            data=data,
            num_zero_flows=num_zero_flows,
            is_log_transformed=is_log_transformed,
            min_positive=_MIN_B17B_SAMPLE_SIZE,
            test_name='Bulletin 17B Grubbs-Beck test',
        )
        self._num_zero_flows = zero_count

        kn_table = _load_kn_table()
        sample_size = len(sorted_positive)
        max_pos = sample_size - _MIN_B17B_SAMPLE_SIZE

        # Precompute suffix mean/std in O(n) via reverse Welford so adversarial
        # inputs cannot trigger O(n^2) re-scanning.
        suffix_mean = np.empty(max_pos + 1, dtype=float)
        suffix_std = np.empty(max_pos + 1, dtype=float)
        mean_acc = 0.0
        m2_acc = 0.0
        for count, idx in enumerate(range(sample_size - 1, -1, -1), start=1):
            val = float(sorted_positive[idx])
            delta = val - mean_acc
            mean_acc += delta / count
            m2_acc += delta * (val - mean_acc)
            if idx <= max_pos:
                suffix_mean[idx] = mean_acc
                suffix_std[idx] = float(np.sqrt(m2_acc / (count - 1)))

        pilf_index = -1
        for s in range(max_pos + 1):
            kn = kn_table[min(sample_size - s, _MAX_B17B_SAMPLE_SIZE)]
            if sorted_positive[s] < suffix_mean[s] - kn * suffix_std[s]:
                pilf_index = s
            else:
                break

        if pilf_index >= 0:
            candidate_thresh = float(sorted_positive[pilf_index + 1])
        elif zero_count > 0:
            candidate_thresh = float(sorted_positive[0])
        else:
            candidate_thresh = -np.inf

        strictly_below = sorted_positive < candidate_thresh
        self._klow = zero_count + int(np.sum(strictly_below))
        self._threshold = candidate_thresh if self._klow > 0 else -np.inf
        self._out_of_pop_sample = sorted_positive[strictly_below]
        self._in_pop_sample = sorted_positive[~strictly_below]

    @property
    def in_population_sample(self) -> NDArray[np.float64]:
        """Return ``log10`` observations retained in the flood population."""
        return self._in_pop_sample.copy()

    @property
    def out_of_population_sample(self) -> NDArray[np.float64]:
        """Return positive ``log10`` observations flagged as low outliers."""
        return self._out_of_pop_sample.copy()

    @property
    def threshold(self) -> float:
        """Return the low-outlier threshold in ``log10`` space."""
        return self._threshold

    @property
    def pilf_threshold(self) -> float:
        """Return the low-outlier threshold in flow units (``0.0`` if none)."""
        return _pilf_threshold_in_flow_units(self._threshold)

    @property
    def klow(self) -> int:
        """Return total number of low outliers (including zero flows)."""
        return self._klow

    @property
    def num_zero_flows(self) -> int:
        """Return the number of zero-flow observations in the record."""
        return self._num_zero_flows
