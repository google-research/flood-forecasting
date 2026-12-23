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

"""Plotting utilities for flood frequency and return period visualization."""

from collections.abc import Mapping, Sequence

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from openhydronet.return_periods import (
    base_fitter,
    empirical_distribution_utilities,
    generalized_expected_moments_algorithm,
    theoretical_distribution_utilities,
)

# Number of points used to render smooth fitted curves.
_NUM_CURVE_POINTS = 100

# Colorblind-friendly palette for hydrograph return-period threshold lines.
_HYDROGRAPH_RP_COLORS: tuple[str, ...] = (
    '#0072B2',
    '#E69F00',
    '#009E73',
    '#D55E00',
    '#CC79A7',
    '#56B4E9',
)

# Plausible calendar-year bounds when converting integer-year AMS indices.
_MIN_CALENDAR_YEAR = 1678
_MAX_CALENDAR_YEAR = 2261


def _resolve_figure_and_axes(
    ax: matplotlib.axes.Axes | None,
    *,
    figsize: tuple[float, float] | None = None,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Return ``(root_figure, axes)``, creating one when ``ax is None``."""
    if ax is None:
        return plt.subplots(figsize=figsize)
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError('Provided Axes is not attached to a Figure.')
    return fig, ax


def _finalize_axes(
    fig: matplotlib.figure.Figure,
    ax: matplotlib.axes.Axes,
    *,
    labels: tuple[str | None, str],
    log_axes: tuple[bool, bool] = (False, False),
    show: bool = False,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Apply common axis scales, labels, grid, legend, and optional show."""
    xlabel, ylabel = labels
    log_x, log_y = log_axes
    if log_x:
        ax.set_xscale('log')
    if log_y:
        ax.set_yscale('log')
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(visible=True, alpha=0.3)
    ax.legend()
    if show:
        plt.show()
    return fig, ax


def _empirical_plotting_data(
    fitter: base_fitter.BaseFitter,
    plotting_position_type: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute positive sorted peaks and their empirical exceedance probs."""
    if fitter.pilf_threshold > 0.0:
        sample, probs = (
            empirical_distribution_utilities.threshold_exceedance_empirical_plotting_position(
                data=fitter.raw_sample,
                thresholds=fitter.pilf_threshold,
                plotting_position_type=plotting_position_type,
            )
        )
    else:
        sample, probs = (
            empirical_distribution_utilities.simple_empirical_plotting_position(
                data=fitter.raw_sample,
                plotting_position_type=plotting_position_type,
            )
        )
    valid = (sample > 0.0) & np.isfinite(probs) & (probs > 0.0) & (probs < 1.0)
    return sample[valid], probs[valid]


def _plot_frequency_curve(  # noqa: PLR0913 - shared curve plotting helper
    fitter: base_fitter.BaseFitter,
    *,
    as_return_period: bool,
    plotting_position_type: str = 'weibull',
    min_exceedance_prob: float | None = None,
    ax: matplotlib.axes.Axes | None = None,
    show: bool = False,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Shared helper for exceedance-probability and return-period plots."""
    obs_flows, obs_probs = _empirical_plotting_data(
        fitter, plotting_position_type
    )
    p_min = float(np.min(obs_probs))
    if min_exceedance_prob is not None:
        min_p = float(min_exceedance_prob)
        if not np.isfinite(min_p) or not (0.0 < min_p < 1.0):
            raise ValueError(
                'min_exceedance_prob must be strictly in (0, 1); '
                f'got {min_exceedance_prob}.'
            )
        if (1.0 - min_p) >= 1.0:
            raise ValueError(
                'min_exceedance_prob is too close to 0.0 for float64 '
                f'precision; got {min_exceedance_prob}.'
            )
        p_min = min(p_min, min_p)
    p_max = float(np.max(obs_probs))

    curve_probs = np.geomspace(p_min, p_max, _NUM_CURVE_POINTS)
    fitted_flows = fitter.flow_values_from_exceedance_probabilities(curve_probs)

    if as_return_period:
        curve_x = 1.0 / curve_probs
        obs_x = 1.0 / obs_probs
        curve_label = 'Fitted Return Curve'
        obs_label = 'Observed Annual Peaks'
        xlabel = 'Return Period (Years)'
    else:
        curve_x = curve_probs
        obs_x = obs_probs
        curve_label = 'Fitted Frequency Curve'
        obs_label = 'Empirical Plotting Positions'
        xlabel = 'Annual Exceedance Probability'

    use_log_y = fitter.log_transform
    curve_mask = (
        (fitted_flows > 0.0) & np.isfinite(fitted_flows)
        if use_log_y
        else np.isfinite(fitted_flows)
    )

    fig, ax = _resolve_figure_and_axes(ax)
    ax.plot(
        curve_x[curve_mask],
        fitted_flows[curve_mask],
        'r-',
        linewidth=2,
        label=curve_label,
    )
    ax.scatter(obs_x, obs_flows, label=obs_label)
    if fitter.pilf_threshold > 0.0:
        ax.axhline(
            fitter.pilf_threshold,
            color='black',
            linestyle='--',
            label='PILF Threshold',
        )

    return _finalize_axes(
        fig,
        ax,
        labels=(xlabel, 'Peak Annual Discharge'),
        log_axes=(True, use_log_y),
        show=show,
    )


def histogram_plot(
    fitter: base_fitter.BaseFitter,
    moments: Sequence[float] | NDArray[np.float64] | None = None,
    *,
    num_bins: int = 10,
    ax: matplotlib.axes.Axes | None = None,
    show: bool = False,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot an empirical histogram of peaks vs. the fitted Pearson III PMF.

    Args:
        fitter: Fitted Pearson Type III distribution object.
        moments: Optional ``(mean, std, skew)`` in fitting space. Defaults to
            ``fitter.moments`` when omitted.
        num_bins: Number of histogram bins (``>= 1``).
        ax: Optional Matplotlib ``Axes`` to draw on (creates a new figure when
            ``None``).
        show: Whether to call ``plt.show()``.

    Returns:
        Tuple of ``(fig, ax)``.

    Raises:
        ValueError: If ``moments`` is missing or invalid, ``num_bins`` is out
            of range, or ``ax`` is detached from any ``Figure``.
    """
    if moments is None:
        fitter_moments = getattr(fitter, 'moments', None)
        if fitter_moments is None:
            raise ValueError(
                'moments must be provided when fitter has no `moments` '
                'attribute.'
            )
        moments = fitter_moments

    sample = fitter.transformed_sample
    empirical_pmf, bin_edges = empirical_distribution_utilities.empirical_pdf(
        data=sample,
        num_bins=num_bins,
    )
    # For GEMAFitter with zero-flow years, scale positive-peak bar heights by
    # N_pos / N_total so empirical mass matches the unconditional EMA density.
    if (
        isinstance(fitter, generalized_expected_moments_algorithm.GEMAFitter)
        and fitter.num_zero_flows > 0
    ):
        empirical_pmf = empirical_pmf * (
            float(fitter.record_length) / float(fitter.total_record_length)
        )

    bin_widths = np.diff(bin_edges)
    bin_centers = bin_edges[:-1] + 0.5 * bin_widths

    pmf_bins = np.linspace(
        float(bin_edges[0]),
        float(bin_edges[-1]),
        _NUM_CURVE_POINTS,
    )
    theoretical_pmf = theoretical_distribution_utilities.pearson3_pmf(
        bin_edges=pmf_bins,
        moments=moments,
    )
    scale_factor = float(np.mean(bin_widths) / np.mean(np.diff(pmf_bins)))
    theoretical_pmf = theoretical_pmf * scale_factor
    pmf_bin_centers = 0.5 * (pmf_bins[:-1] + pmf_bins[1:])

    fig, ax = _resolve_figure_and_axes(ax)
    ax.bar(
        bin_centers,
        empirical_pmf,
        width=bin_widths,
        alpha=0.5,
        label='Empirical Histogram',
    )
    ax.plot(
        pmf_bin_centers,
        theoretical_pmf,
        color='red',
        linewidth=2,
        label='Fitted Pearson III',
    )

    if fitter.pilf_threshold > 0.0:
        pilf_x = (
            np.log10(fitter.pilf_threshold)
            if fitter.log_transform
            else fitter.pilf_threshold
        )
        ax.axvline(
            pilf_x,
            color='black',
            linestyle='--',
            label='PILF Threshold',
        )

    xlabel = (
        r'$\log_{10}(\text{Peak Annual Discharge})$'
        if fitter.log_transform
        else 'Peak Annual Discharge'
    )
    return _finalize_axes(
        fig,
        ax,
        labels=(xlabel, 'Probability Mass'),
        show=show,
    )


def exceedance_probability_plot(
    fitter: base_fitter.BaseFitter,
    plotting_position_type: str = 'weibull',
    *,
    min_exceedance_prob: float | None = None,
    ax: matplotlib.axes.Axes | None = None,
    show: bool = False,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot empirical plotting positions vs. fitted exceedance curve.

    Args:
        fitter: Fitted distribution object.
        plotting_position_type: Name of plotting position formula in
            ``PLOTTING_POSITION_TYPES``.
        min_exceedance_prob: Optional lower AEP extending the fitted curve into
            the upper tail when smaller than the empirical minimum (defaults to
            the smallest empirical plotting position).
        ax: Optional Matplotlib ``Axes`` to draw on (creates a new figure when
            ``None``).
        show: Whether to call ``plt.show()``.

    Returns:
        Tuple of ``(fig, ax)``.

    Raises:
        ValueError: If ``plotting_position_type``, ``min_exceedance_prob``, or
            ``ax`` is invalid.
    """
    return _plot_frequency_curve(
        fitter,
        as_return_period=False,
        plotting_position_type=plotting_position_type,
        min_exceedance_prob=min_exceedance_prob,
        ax=ax,
        show=show,
    )


def return_periods_plot(
    fitter: base_fitter.BaseFitter,
    plotting_position_type: str = 'weibull',
    *,
    max_return_period: float | None = None,
    ax: matplotlib.axes.Axes | None = None,
    show: bool = False,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot empirical and fitted peak discharges against return period (years).

    Args:
        fitter: Fitted distribution object.
        plotting_position_type: Name of plotting position formula in
            ``PLOTTING_POSITION_TYPES``.
        max_return_period: Optional return period in years (``> 1.0``)
            extending the fitted curve out to at least this value when larger
            than the empirical record.
        ax: Optional Matplotlib ``Axes`` to draw on (creates a new figure when
            ``None``).
        show: Whether to call ``plt.show()``.

    Returns:
        Tuple of ``(fig, ax)``.

    Raises:
        ValueError: If ``plotting_position_type``, ``max_return_period``, or
            ``ax`` is invalid or exceeds float64 precision.
    """
    min_aep: float | None = None
    if max_return_period is not None:
        max_rp = float(max_return_period)
        if not np.isfinite(max_rp) or max_rp <= 1.0:
            raise ValueError(
                'max_return_period must be finite and > 1.0; '
                f'got {max_return_period}.'
            )
        min_aep = 1.0 / max_rp
        if (1.0 - min_aep) >= 1.0:
            raise ValueError(
                'max_return_period exceeds float64 precision '
                f'(1 - 1/T rounds to 1.0); got {max_return_period}.'
            )
    return _plot_frequency_curve(
        fitter,
        as_return_period=True,
        plotting_position_type=plotting_position_type,
        min_exceedance_prob=min_aep,
        ax=ax,
        show=show,
    )


def fitted_distribution_plot(
    fitter: base_fitter.BaseFitter,
    *,
    num_bins: int = 10,
    plotting_position_type: str = 'weibull',
    ax: matplotlib.axes.Axes | None = None,
    show: bool = False,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Dispatch to the appropriate diagnostic plot for ``fitter``.

    Plots a histogram + Pearson III density for ``GEMAFitter`` and
    ``SimpleLogPearson3Fitter``, or an exceedance-probability plot for
    ``LogLogTrendFitter``.

    Args:
        fitter: Fitted distribution instance.
        num_bins: Histogram bin count for Pearson III fitters.
        plotting_position_type: Plotting position formula for empirical fitters.
        ax: Optional Matplotlib ``Axes`` to draw on (creates a new figure when
            ``None``).
        show: Whether to call ``plt.show()``.

    Returns:
        Tuple of ``(fig, ax)``.

    Raises:
        NotImplementedError: If no diagnostic plot is implemented for
            ``type(fitter)``.
    """
    if isinstance(
        fitter,
        (
            theoretical_distribution_utilities.SimpleLogPearson3Fitter,
            generalized_expected_moments_algorithm.GEMAFitter,
        ),
    ):
        return histogram_plot(
            fitter=fitter,
            num_bins=num_bins,
            ax=ax,
            show=show,
        )
    if isinstance(fitter, empirical_distribution_utilities.LogLogTrendFitter):
        return exceedance_probability_plot(
            fitter=fitter,
            plotting_position_type=plotting_position_type,
            ax=ax,
            show=show,
        )
    raise NotImplementedError(
        f'No plot implemented for fitter type: {type(fitter).__name__}.'
    )


def _resolve_peak_plot_dates(
    peaks_series: pd.Series,
) -> tuple[pd.DatetimeIndex | list[pd.Timestamp], str]:
    """Convert ``peaks_series.index`` into plottable timestamps."""
    if isinstance(peaks_series.index, pd.DatetimeIndex):
        return peaks_series.index, 'Extracted Peaks'

    peak_dates: list[pd.Timestamp] = []
    for label in peaks_series.index:
        try:
            year_float = float(label)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                'peaks_series index must be a DatetimeIndex or integer '
                f'calendar years; got {label!r}.'
            ) from exc
        if (
            not np.isfinite(year_float)
            or not year_float.is_integer()
            or not (_MIN_CALENDAR_YEAR <= int(year_float) <= _MAX_CALENDAR_YEAR)
        ):
            raise ValueError(
                'Integer-indexed peaks_series must contain valid calendar '
                f'years ({_MIN_CALENDAR_YEAR}..{_MAX_CALENDAR_YEAR}); '
                f'got {label!r}.'
            )
        peak_dates.append(pd.Timestamp(year=int(year_float), month=6, day=15))
    return peak_dates, 'Annual Peaks (year midpoint)'


def hydrograph_plot(
    hydrograph_series: pd.Series,
    return_period_values: Mapping[float, float],
    peaks_series: pd.Series | None = None,
    *,
    ax: matplotlib.axes.Axes | None = None,
    show: bool = False,
) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot a streamflow hydrograph overlaid with return period thresholds.

    Args:
        hydrograph_series: Time-indexed ``pd.Series`` of daily streamflow.
        return_period_values: Mapping from return period (years) to discharge.
        peaks_series: Optional ``pd.Series`` of flood peaks indexed either by
            ``pd.DatetimeIndex`` (exact peak timestamps) or by integer calendar
            years (plotted at June 15 midpoints).
        ax: Optional Matplotlib ``Axes`` to draw on (creates a new figure when
            ``None``).
        show: Whether to call ``plt.show()``.

    Returns:
        Tuple of ``(fig, ax)``.

    Raises:
        TypeError: If ``hydrograph_series`` (or ``peaks_series``) is not a
            ``pd.Series``.
        ValueError: If series values, ``peaks_series`` indices,
            ``return_period_values``, or ``ax`` are invalid.
    """
    # Validate and coerce all inputs before allocating a Figure so invalid
    # inputs never leak an open matplotlib Figure.
    if not isinstance(hydrograph_series, pd.Series):
        raise TypeError(
            'hydrograph_series must be a pandas.Series; got '
            f'{type(hydrograph_series).__name__}.'
        )
    hydro_vals = hydrograph_series.to_numpy(dtype=float)

    peak_vals: NDArray[np.float64] | None = None
    peak_plot_info: tuple[pd.DatetimeIndex | list[pd.Timestamp], str] | None = (
        None
    )
    if peaks_series is not None:
        if not isinstance(peaks_series, pd.Series):
            raise TypeError(
                'peaks_series must be a pandas.Series; got '
                f'{type(peaks_series).__name__}.'
            )
        peak_vals = peaks_series.to_numpy(dtype=float)
        peak_plot_info = _resolve_peak_plot_dates(peaks_series)

    rp_items = [
        (float(rp), float(flow)) for rp, flow in return_period_values.items()
    ]

    created_fig = ax is None
    fig, ax = _resolve_figure_and_axes(ax, figsize=(12, 5))
    try:
        ax.plot(hydrograph_series.index, hydro_vals, label='Streamflow')

        if peak_vals is not None and peak_plot_info is not None:
            peak_dates, peak_label = peak_plot_info
            ax.scatter(
                peak_dates,
                peak_vals,
                color='red',
                zorder=5,
                label=peak_label,
            )

        for idx, (rp, flow) in enumerate(rp_items):
            color = _HYDROGRAPH_RP_COLORS[idx % len(_HYDROGRAPH_RP_COLORS)]
            ax.axhline(
                flow,
                color=color,
                linestyle='--',
                label=f'{rp:g}-yr ({flow:.2f})',
            )

        return _finalize_axes(fig, ax, labels=(None, 'Streamflow'), show=show)
    except Exception:
        if created_fig:
            plt.close(fig)
        raise
