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

"""Main entry point for calculating streamflow return periods and quantiles.

Implements flood frequency calculations following USGS Bulletin 17C (England
et al., 2019):
https://pubs.usgs.gov/tm/04/b05/tm4b5.pdf
"""

from __future__ import annotations

import inspect
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from openhydronet.return_periods import (
    base_fitter,
    empirical_distribution_utilities,
    exceptions,
    extract_peaks_utilities,
    generalized_expected_moments_algorithm,
    theoretical_distribution_utilities,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import matplotlib.axes
    import matplotlib.figure
    from numpy.typing import ArrayLike, NDArray

# Supported distribution fitters:
# - 'gema': Bulletin 17C Expected Moments Algorithm with MGBT PILF screening
# - 'simple_lp3': Direct method-of-moments Log-Pearson Type III
# - 'log_linear': Empirical double-log linear regression
_DISTRIBUTION_FITTERS: Mapping[str, type[base_fitter.BaseFitter]] = (
    MappingProxyType(
        {
            'gema': generalized_expected_moments_algorithm.GEMAFitter,
            'simple_lp3': (
                theoretical_distribution_utilities.SimpleLogPearson3Fitter
            ),
            'log_linear': empirical_distribution_utilities.LogLogTrendFitter,
        }
    )
)
_FITTER_NAMES: Mapping[type[base_fitter.BaseFitter], str] = MappingProxyType(
    {cls: name for name, cls in _DISTRIBUTION_FITTERS.items()}
)

# Default return periods (in years) drawn on hydrograph plots.
_DEFAULT_PLOTTING_RETURN_PERIODS: tuple[float, ...] = (
    2.0,
    5.0,
    10.0,
    20.0,
    50.0,
    100.0,
)


def _import_plotting_utilities() -> ModuleType:
    """Lazily import plotting_utilities so non-plot calls skip matplotlib."""
    from openhydronet.return_periods import plotting_utilities  # noqa: PLC0415

    return plotting_utilities


def _resolve_fitter(
    fitter: str | type[base_fitter.BaseFitter],
) -> tuple[type[base_fitter.BaseFitter], str]:
    """Validate and resolve a fitter name or ``BaseFitter`` subclass."""
    if isinstance(fitter, str):
        key = fitter.lower()
        fitter_cls = _DISTRIBUTION_FITTERS.get(key)
        if fitter_cls is None:
            valid = ', '.join(sorted(_DISTRIBUTION_FITTERS))
            raise ValueError(
                f'Unknown fitter {fitter!r}. Expected one of: {valid}, or a '
                'BaseFitter subclass.'
            )
        return fitter_cls, key
    if (
        isinstance(fitter, type)
        and issubclass(fitter, base_fitter.BaseFitter)
        and not inspect.isabstract(fitter)
    ):
        return fitter, _FITTER_NAMES.get(fitter, fitter.__name__)
    raise ValueError(
        'Invalid fitter: must be one of '
        f'{tuple(_DISTRIBUTION_FITTERS)} or a concrete BaseFitter subclass.'
    )


def _validate_peaks_series(peaks_series: pd.Series) -> pd.Series:
    """Validate caller-supplied ``peaks_series`` and return a defensive copy."""
    if not isinstance(peaks_series, pd.Series):
        raise TypeError(
            'peaks_series must be a pandas.Series (got '
            f'{type(peaks_series).__name__}); wrap sequences or arrays with '
            'pd.Series(peaks).'
        )
    peaks_dtype = peaks_series.dtype
    if (
        pd.api.types.is_datetime64_any_dtype(peaks_dtype)
        or pd.api.types.is_timedelta64_dtype(peaks_dtype)
        or pd.api.types.is_complex_dtype(peaks_dtype)
    ):
        raise TypeError(
            'peaks_series values must be real numeric flows; '
            f'got dtype {peaks_dtype}.'
        )
    return peaks_series.copy()


def _build_fitter(  # noqa: PLR0913 - typed fitter construction helper
    fitter_cls: type[base_fitter.BaseFitter],
    fitter_name: str,
    peak_values: NDArray[np.float64],
    *,
    log_transform: bool,
    use_multiple_grubbs_beck: bool,
    regional_skew: float | None,
    regional_skew_mse: float | None,
) -> base_fitter.BaseFitter:
    """Validate fitter-specific options and instantiate ``fitter_cls``."""
    is_gema = issubclass(
        fitter_cls, generalized_expected_moments_algorithm.GEMAFitter
    )
    is_lp3 = issubclass(
        fitter_cls,
        theoretical_distribution_utilities.SimpleLogPearson3Fitter,
    )
    if regional_skew is not None and not (is_gema or is_lp3):
        raise ValueError(
            'regional_skew and regional_skew_mse are only supported for '
            f"'gema' and 'simple_lp3' fitters, not {fitter_name!r}."
        )
    if not use_multiple_grubbs_beck and not is_gema:
        raise ValueError(
            'use_multiple_grubbs_beck=False is only supported for '
            f"'gema', not {fitter_name!r}."
        )
    if is_gema:
        return fitter_cls(
            data=peak_values,
            log_transform=log_transform,
            use_multiple_grubbs_beck=use_multiple_grubbs_beck,
            regional_skew=regional_skew,
            regional_skew_mse=regional_skew_mse,
        )
    if is_lp3:
        return fitter_cls(
            data=peak_values,
            log_transform=log_transform,
            regional_skew=regional_skew,
            regional_skew_mse=regional_skew_mse,
        )
    return fitter_cls(data=peak_values, log_transform=log_transform)


class ReturnPeriodCalculator:
    """Calculates flood return periods, discharge quantiles, and plots.

    Plotting methods lazily import ``matplotlib`` on demand so importing
    ``openhydronet.return_periods`` never pulls in GUI/plotting backends.
    """

    def __init__(  # noqa: PLR0913 - flat user-facing configuration kwargs
        self,
        peaks_series: pd.Series | None = None,
        hydrograph_series: pd.Series | None = None,
        *,
        fitter: str | type[base_fitter.BaseFitter],
        max_missing_days_in_year: int = 100,
        water_year_start_month: int = 1,
        log_transform: bool = True,
        use_multiple_grubbs_beck: bool = True,
        regional_skew: float | None = None,
        regional_skew_mse: float | None = None,
    ):
        """Initialize and fit a flood return period calculator.

        Either ``peaks_series`` or ``hydrograph_series`` must be provided (if
        both are passed, ``peaks_series`` is used for fitting and
        ``hydrograph_series`` is retained for ``plot_hydrograph``). ``fitter``
        is a required keyword argument (``'gema'``, ``'simple_lp3'``,
        ``'log_linear'``, or a concrete ``BaseFitter`` subclass).

        Args:
            peaks_series: Optional ``pd.Series`` of annual peak flows (must not
                contain ``NaN`` entries; unlike ``hydrograph_series``).
            hydrograph_series: Optional ``pd.Series`` of daily streamflow
                indexed by a ``pd.DatetimeIndex``.
            fitter: Required distribution fitter (``'gema'``, ``'simple_lp3'``,
                ``'log_linear'``, or a concrete ``BaseFitter`` subclass).
            max_missing_days_in_year: Maximum missing calendar days allowed per
                year when extracting annual peaks from ``hydrograph_series``.
            water_year_start_month: Starting month (1-12) of the hydrological
                year when extracting peaks from ``hydrograph_series`` (default
                ``1`` for calendar year; use ``10`` for Oct-Sep USGS water
                years).
            log_transform: Whether to apply a base-10 logarithmic transform.
            use_multiple_grubbs_beck: Whether ``GEMAFitter`` uses the Bulletin
                17C Multiple Grubbs-Beck Test (``True``, default, requiring at
                least 5 positive peaks) or sequential Bulletin 17B table
                screening (``False``, requiring at least 10 positive peaks).
            regional_skew: Optional finite regional skew ``G_bar`` (supported
                by ``'gema'`` and ``'simple_lp3'``). Station skew MSE is
                approximated via Bulletin 17B Equation 6.
            regional_skew_mse: Optional finite positive MSE ``MSE_G_bar``.

        Raises:
            TypeError: If ``peaks_series`` or ``hydrograph_series`` is not a
                real numeric ``pd.Series``, or if ``fitter`` is omitted.
            ValueError: If ``fitter`` is invalid, neither input series is
                provided, or incompatible fitter options are supplied.
            DuplicateIndexError: If ``peaks_series`` has duplicate indices.
            InvalidFlowValueError: If flows contain negatives or NaN/inf.
            NotEnoughDataError: If fewer than 5 positive peaks exist (or fewer
                than 10 when ``use_multiple_grubbs_beck=False``).
            DistributionParameterError: If the fitted distribution is
                degenerate.
        """
        fitter_cls, fitter_name = _resolve_fitter(fitter)
        theoretical_distribution_utilities.validate_regional_skew(
            regional_skew, regional_skew_mse
        )

        is_gema = issubclass(
            fitter_cls, generalized_expected_moments_algorithm.GEMAFitter
        )
        is_lp3 = issubclass(
            fitter_cls,
            theoretical_distribution_utilities.SimpleLogPearson3Fitter,
        )
        if regional_skew is not None and not (is_gema or is_lp3):
            raise ValueError(
                'regional_skew and regional_skew_mse are only supported for '
                f"'gema' and 'simple_lp3' fitters, not {fitter_name!r}."
            )
        if not use_multiple_grubbs_beck and not is_gema:
            raise ValueError(
                'use_multiple_grubbs_beck=False is only supported for '
                f"'gema', not {fitter_name!r}."
            )

        if hydrograph_series is not None:
            extract_peaks_utilities.validate_hydrograph_series(
                hydrograph_series
            )
            self._hydrograph_series: pd.Series | None = hydrograph_series.copy()
        else:
            self._hydrograph_series = None

        self._peak_dates: pd.Series | None = None
        if peaks_series is not None:
            self._peaks_series = _validate_peaks_series(peaks_series)
        elif self._hydrograph_series is not None:
            self._peaks_series, self._peak_dates = (
                extract_peaks_utilities.extract_annual_maximums_with_dates(
                    hydrograph_series=self._hydrograph_series,
                    max_missing_days_in_year=max_missing_days_in_year,
                    water_year_start_month=water_year_start_month,
                )
            )
        else:
            raise ValueError(
                'Must supply either peaks_series or hydrograph_series.'
            )

        if self._peaks_series.index.duplicated().any():
            raise exceptions.DuplicateIndexError(
                'peaks_series cannot contain duplicate indices.'
            )

        self._fitter: base_fitter.BaseFitter = _build_fitter(
            fitter_cls,
            fitter_name,
            self._peaks_series.to_numpy(dtype=float),
            log_transform=log_transform,
            use_multiple_grubbs_beck=use_multiple_grubbs_beck,
            regional_skew=regional_skew,
            regional_skew_mse=regional_skew_mse,
        )
        self._fitter_name: str = fitter_name

    @property
    def fitter(self) -> base_fitter.BaseFitter:
        """Return the active distribution fitter instance."""
        return self._fitter

    @property
    def fitter_name(self) -> str:
        """Return the identifier of the active fitter (``'gema'``, etc.)."""
        return self._fitter_name

    @property
    def peaks_series(self) -> pd.Series:
        """Return a copy of the annual peak streamflow series."""
        return self._peaks_series.copy()

    def flow_values_from_exceedance_probabilities(
        self,
        exceedance_probabilities: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate flow quantiles for annual exceedance probabilities ``p``.

        Args:
            exceedance_probabilities: Annual exceedance probabilities in
                ``(0, 1)``.

        Returns:
            NumPy array of discharge quantiles matching the input shape.

        Raises:
            ValueError: If any exceedance probability is outside ``(0, 1)`` or
                too close to ``0.0`` for float64 precision.
            DistributionParameterError: If the untransformed quantile overflows
                float64 range.
        """
        return self._fitter.flow_values_from_exceedance_probabilities(
            exceedance_probabilities=exceedance_probabilities
        )

    def exceedance_probabilities_from_flow_values(
        self,
        flows: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate annual exceedance probabilities ``p`` for given flows.

        Note:
            Fitted probabilities on positive flows are clamped to
            ``[PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON]``
            (``[1e-6, 1 - 1e-6]``).

        Args:
            flows: Discharge values (non-negative and finite).

        Returns:
            NumPy array of annual exceedance probabilities.

        Raises:
            InvalidFlowValueError: If any flow is negative or non-finite.
        """
        return self._fitter.exceedance_probabilities_from_flow_values(
            flows=flows
        )

    def flow_values_from_percentiles(
        self,
        percentiles: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate flow quantiles for cumulative non-exceedance percentiles.

        Args:
            percentiles: Non-exceedance probabilities ``F(Q) = 1 - p`` strictly
                in ``(0, 1)`` (e.g. ``0.90`` for the 90th percentile, not
                ``90``).

        Returns:
            NumPy array of discharge values.

        Raises:
            ValueError: If any percentile is outside ``(0, 1)`` or too close to
                ``0.0``/``1.0`` for float64 precision.
            DistributionParameterError: If the untransformed quantile overflows
                float64 range.
        """
        pcts = np.asarray(percentiles, dtype=float)
        if (
            np.any(~np.isfinite(pcts))
            or np.any(pcts <= 0.0)
            or np.any(pcts >= 1.0)
        ):
            raise ValueError(
                'All percentiles (non-exceedance probabilities) must be '
                'strictly in (0, 1) (e.g. 0.90 instead of 90).'
            )
        exceedance = 1.0 - pcts
        if np.any(exceedance >= 1.0):
            raise ValueError(
                'Percentile is too close to 0.0 for float64 precision '
                '(1 - percentile rounds to 1.0).'
            )
        return self._fitter.flow_values_from_exceedance_probabilities(
            exceedance_probabilities=exceedance
        )

    def percentiles_from_flow_values(
        self,
        flows: ArrayLike,
        *,
        non_exceedance: bool = True,
    ) -> NDArray[np.float64]:
        """Calculate cumulative percentiles associated with given flow values.

        Args:
            flows: Discharge values (non-negative and finite).
            non_exceedance: If ``True`` (default), returns cumulative
                non-exceedance probabilities ``F(Q) = 1 - p`` (the inverse of
                ``flow_values_from_percentiles``). If ``False``, returns annual
                exceedance probabilities ``p``.

        Returns:
            NumPy array of probabilities in ``[0, 1]`` (``(0, 1)`` for positive
            flows).

        Raises:
            InvalidFlowValueError: If any flow is negative or non-finite.
        """
        exceedance = self.exceedance_probabilities_from_flow_values(flows)
        return np.asarray(
            1.0 - exceedance if non_exceedance else exceedance, dtype=float
        )

    def flow_values_from_return_periods(
        self,
        return_periods: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate flood discharge quantiles for return periods in years.

        Args:
            return_periods: Return periods ``T`` in years (finite and strictly
                greater than ``1.0``).

        Returns:
            NumPy array of discharge quantiles.

        Raises:
            ValueError: If any return period is ``<= 1.0``, non-finite, or
                exceeds float64 precision for ``1 - 1 / T < 1``.
            DistributionParameterError: If the untransformed quantile overflows
                float64 range.
        """
        rps = np.asarray(return_periods, dtype=float)
        if np.any(~np.isfinite(rps)) or np.any(rps <= 1.0):
            raise ValueError(
                'All return periods must be finite and strictly greater than '
                '1.0.'
            )
        probs = 1.0 / rps
        if np.any((1.0 - probs) >= 1.0):
            raise ValueError(
                'Return period exceeds float64 precision (1 - 1/T rounds to '
                '1.0); use smaller return periods.'
            )
        return self._fitter.flow_values_from_exceedance_probabilities(
            exceedance_probabilities=probs
        )

    def return_periods_from_flow_values(
        self,
        flows: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate return periods in years ``T = 1 / p`` for given flows.

        Note:
            Because fitted exceedance probabilities are clamped to at least
            ``PROBABILITY_EPSILON`` (``1e-6``), returned values are capped at
            ``1e6`` years.

        Args:
            flows: Discharge values (non-negative and finite).

        Returns:
            NumPy array of return periods in years (``>= 1.0``).

        Raises:
            InvalidFlowValueError: If any flow is negative or non-finite.
        """
        exceedance = self.exceedance_probabilities_from_flow_values(flows)
        return np.asarray(1.0 / exceedance, dtype=float)

    def plot_fitted_distribution(
        self,
        *,
        num_bins: int = 10,
        plotting_position_type: str = 'weibull',
        ax: matplotlib.axes.Axes | None = None,
        show: bool = False,
    ) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
        """Plot the diagnostic fitted distribution chart for the active fitter.

        Args:
            num_bins: Number of histogram bins for Pearson III fitters.
            plotting_position_type: Plotting position formula for empirical
                fitters.
            ax: Optional Matplotlib ``Axes`` to draw on.
            show: Whether to call ``plt.show()``.

        Returns:
            Tuple of ``(fig, ax)``.

        Raises:
            NotImplementedError: If no diagnostic plot exists for the fitter.
            ValueError: If plotting options or ``ax`` are invalid.
        """
        return _import_plotting_utilities().fitted_distribution_plot(
            fitter=self._fitter,
            num_bins=num_bins,
            plotting_position_type=plotting_position_type,
            ax=ax,
            show=show,
        )

    def plot_return_periods(
        self,
        *,
        plotting_position_type: str = 'weibull',
        max_return_period: float | None = None,
        ax: matplotlib.axes.Axes | None = None,
        show: bool = False,
    ) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
        """Plot empirical and fitted discharge against return period (years).

        Args:
            plotting_position_type: Plotting position formula in
                ``PLOTTING_POSITION_TYPES``.
            max_return_period: Optional return period in years (``> 1.0``)
                extending the fitted curve out to at least this value when
                larger than the empirical record.
            ax: Optional Matplotlib ``Axes`` to draw on.
            show: Whether to call ``plt.show()``.

        Returns:
            Tuple of ``(fig, ax)``.

        Raises:
            ValueError: If ``plotting_position_type``, ``max_return_period``,
                or ``ax`` is invalid.
        """
        return _import_plotting_utilities().return_periods_plot(
            fitter=self._fitter,
            plotting_position_type=plotting_position_type,
            max_return_period=max_return_period,
            ax=ax,
            show=show,
        )

    def plot_exceedance_probabilities(
        self,
        *,
        plotting_position_type: str = 'weibull',
        min_exceedance_prob: float | None = None,
        ax: matplotlib.axes.Axes | None = None,
        show: bool = False,
    ) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
        """Plot empirical plotting positions and fitted exceedance curve.

        Args:
            plotting_position_type: Plotting position formula in
                ``PLOTTING_POSITION_TYPES``.
            min_exceedance_prob: Optional lower AEP extending the fitted curve
                into the upper tail when smaller than the empirical minimum.
            ax: Optional Matplotlib ``Axes`` to draw on.
            show: Whether to call ``plt.show()``.

        Returns:
            Tuple of ``(fig, ax)``.

        Raises:
            ValueError: If ``plotting_position_type``, ``min_exceedance_prob``,
                or ``ax`` is invalid.
        """
        return _import_plotting_utilities().exceedance_probability_plot(
            fitter=self._fitter,
            plotting_position_type=plotting_position_type,
            min_exceedance_prob=min_exceedance_prob,
            ax=ax,
            show=show,
        )

    def plot_hydrograph(
        self,
        plot_return_periods: Sequence[float] = _DEFAULT_PLOTTING_RETURN_PERIODS,
        *,
        ax: matplotlib.axes.Axes | None = None,
        show: bool = False,
    ) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
        """Plot the daily hydrograph with horizontal return period thresholds.

        When peaks were extracted from ``hydrograph_series``, peak markers are
        placed on their exact occurrence timestamps rather than mid-year
        placeholders.

        Args:
            plot_return_periods: Return periods in years (``> 1.0``) to draw.
            ax: Optional Matplotlib ``Axes`` to draw on.
            show: Whether to call ``plt.show()``.

        Returns:
            Tuple of ``(fig, ax)``.

        Raises:
            ValueError: If ``hydrograph_series`` was not supplied at init or
                any return period or ``ax`` is invalid.
        """
        if self._hydrograph_series is None:
            raise ValueError(
                'Hydrograph series is not available; initialize '
                'ReturnPeriodCalculator with hydrograph_series.'
            )

        return_period_flows = self.flow_values_from_return_periods(
            plot_return_periods
        )
        return_period_values = {
            float(rp): float(flow)
            for rp, flow in zip(
                plot_return_periods, return_period_flows, strict=True
            )
        }
        peaks_for_plot = (
            pd.Series(
                self._peaks_series.to_numpy(dtype=float),
                index=pd.DatetimeIndex(self._peak_dates),
                dtype=float,
            )
            if self._peak_dates is not None
            else self._peaks_series
        )

        return _import_plotting_utilities().hydrograph_plot(
            hydrograph_series=self._hydrograph_series,
            return_period_values=return_period_values,
            peaks_series=peaks_for_plot,
            ax=ax,
            show=show,
        )
