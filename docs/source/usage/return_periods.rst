============================================
Return Period Calculator (USGS Bulletin 17C)
============================================

The ``openhydronet.return_periods`` package calculates flood return periods, flood frequency curves, and causal flood-event forecast evaluation metrics from historical river discharge records following **USGS Bulletin 17C** (*Guidelines for Determining Flood Flow Frequency — Bulletin 17C*, England et al., 2019). All functions are unit-agnostic: pass discharge in any consistent non-negative units (e.g., ``m³/s``, ``ft³/s``, or ``mm/day``) and quantiles are returned in the same units.

.. contents:: On this page
   :local:
   :depth: 2

What Is a Flood Return Period?
------------------------------

A **return period** :math:`T` (measured in years) describes how rare a flood of a given size is:

* A **2-year flood** (:math:`T = 2`) has a :math:`1/2 = 50\%` chance of being equaled or exceeded in any single year.
* A **10-year flood** (:math:`T = 10`) has a :math:`1/10 = 10\%` chance of happening in any given year.
* A **100-year flood** (:math:`T = 100`) has a :math:`1/100 = 1\%` chance of happening in any given year.

In general, a flood with return period :math:`T` years has an **annual exceedance probability** of :math:`p = 1 / T`. Flood forecasting systems use return period thresholds (such as the 2-, 5-, 20-, and 100-year flows) to translate predicted river discharge into clear warning levels.

How the USGS Bulletin 17C Algorithm Works
-----------------------------------------

To estimate flood return periods at a river gauge, ``openhydronet.return_periods`` performs three steps:

1. **Extracts Annual Peak Flows:** From a daily river discharge time series, :py:func:`~openhydronet.return_periods.extract_peaks_utilities.extract_annual_maximums` groups observations into hydrological years—defaulting to calendar years (``water_year_start_month=1``, Jan 1 – Dec 31); pass ``water_year_start_month=10`` for the USGS October 1 – September 30 water year (labeled by ending calendar year)—and finds the highest flow in each year. Years with too many missing calendar days (controlled by ``max_missing_days_in_year``, default ``100``) are skipped so incomplete years are not mistaken for dry years. (Peaks-over-threshold helpers :py:func:`~openhydronet.return_periods.extract_peaks_utilities.extract_peaks_by_separation_and_threshold` and :py:func:`~openhydronet.return_periods.extract_peaks_utilities.extract_n_highest_peaks` are also provided for standalone POT analysis; note that Bulletin 17C fitting expects an Annual Maximum Series, not a POT series.)
2. **Screens Out Dry-Year Low Outliers (MGBT):** In arid or seasonal rivers, dry years with zero or very small peak flows (**Potentially Influential Low Floods, PILFs**) can bend the fitted curve and distort 50-year or 100-year estimates. The **Multiple Grubbs-Beck Test (MGBT)** (:py:class:`~openhydronet.return_periods.grubbs_beck_tester.MultipleGrubbsBeckTester`, Cohn et al., 2013) automatically detects low annual peaks using the official Bulletin 17C two-stage outward (:math:`\alpha_{\text{out}} = 0.005`) and inward (:math:`\alpha_{\text{in}} = 0.10`) significance sweeps.
3. **Fits the Log-Pearson Type III Distribution (EMA):** The **Generalized Expected Moments Algorithm (EMA)** (:py:class:`~openhydronet.return_periods.generalized_expected_moments_algorithm.GEMAFitter`) fits a Log-Pearson Type III (LP-III) distribution to base-10 logarithms (:math:`\log_{10} Q`) of annual peaks. Any PILFs flagged by MGBT (including zero-flow years) are treated as **left-censored observations** rather than discarded, preserving the full record length.

Available Distribution Fitters
------------------------------

:py:class:`~openhydronet.return_periods.return_period_calculator.ReturnPeriodCalculator` supports three built-in fitting methods (or any concrete :py:class:`~openhydronet.return_periods.base_fitter.BaseFitter` subclass). You must pass ``fitter`` explicitly:

* ``fitter='gema'`` (recommended): Full USGS Bulletin 17C Expected Moments Algorithm (:py:class:`~openhydronet.return_periods.generalized_expected_moments_algorithm.GEMAFitter`) with ``MGBT`` low-outlier censoring and optional regional skew weighting.
* ``fitter='simple_lp3'``: Direct Method-of-Moments Log-Pearson Type III fit (:py:class:`~openhydronet.return_periods.theoretical_distribution_utilities.SimpleLogPearson3Fitter`) with Jennings–Benson zero-flow adjustment.
* ``fitter='log_linear'``: Double-log linear regression (:math:`\log_{10}(-\log_{10} p) = a + b \log_{10} Q`) on empirical plotting positions (:py:class:`~openhydronet.return_periods.empirical_distribution_utilities.LogLogTrendFitter`).

Empirical plotting positions from Bulletin 17C Appendix 5 are available via :py:func:`~openhydronet.return_periods.empirical_distribution_utilities.simple_empirical_plotting_position` and :py:func:`~openhydronet.return_periods.empirical_distribution_utilities.threshold_exceedance_empirical_plotting_position`.

Quick Start Examples
--------------------

1. Calculate Return Period Flows from Annual Peaks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you already have a ``pandas.Series`` of annual maximum flows, pass ``peaks_series`` to :py:class:`~openhydronet.return_periods.return_period_calculator.ReturnPeriodCalculator`:

.. code-block:: python

   import pandas as pd
   from openhydronet.return_periods import ReturnPeriodCalculator

   # Annual peak discharge (any consistent flow units) indexed by water year
   peaks = pd.Series(
       [2080, 1670, 1480, 2940, 1560, 2380, 2720, 2860, 2620, 1710],
       index=range(1947, 1957),
   )

   rpc = ReturnPeriodCalculator(peaks_series=peaks, fitter='gema')

   # 1. Compute discharge thresholds for standard return periods (years)
   flows = rpc.flow_values_from_return_periods([2, 5, 10, 25, 50, 100])

   # 2. Invert flows back to return periods (years) or cumulative percentiles
   return_periods = rpc.return_periods_from_flow_values(flows)
   percentiles = rpc.percentiles_from_flow_values(flows)

2. Extract Annual Peaks and Plot Frequency Curves from Daily Streamflow
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass a daily ``pd.Series`` indexed by ``pd.DatetimeIndex`` to ``hydrograph_series`` (or call :py:func:`~openhydronet.return_periods.extract_peaks_utilities.extract_annual_maximums` directly; remember ``water_year_start_month=10`` for October–September water years). All plotting methods return ``(fig, ax)`` with ``show=False`` by default—pass ``show=True`` in interactive sessions or save via ``fig.savefig(...)``:

.. code-block:: python

   import numpy as np
   import pandas as pd
   from openhydronet.return_periods import (
       ReturnPeriodCalculator,
       extract_annual_maximums,
   )

   rng = np.random.default_rng(42)
   dates = pd.date_range('2010-10-01', '2020-09-30', freq='D')
   daily_flow_series = pd.Series(
       rng.lognormal(mean=2.0, sigma=0.8, size=len(dates)),
       index=dates,
   )

   # Standalone AMS extraction (water year Oct 1 - Sep 30)
   ams = extract_annual_maximums(
       daily_flow_series,
       max_missing_days_in_year=30,
       water_year_start_month=10,
   )

   rpc = ReturnPeriodCalculator(
       hydrograph_series=daily_flow_series,
       fitter='gema',
       max_missing_days_in_year=30,
       water_year_start_month=10,
   )

   # Plot hydrograph, return-period curve (extended to 100 yr), and fitted PDF
   fig, ax = rpc.plot_hydrograph(plot_return_periods=[2, 5, 10, 25, 50, 100])
   fig_rp, ax_rp = rpc.plot_return_periods(max_return_period=100)
   fig_fit, ax_fit = rpc.plot_fitted_distribution()

3. Combine Station Skew with a Regional Skew Prior
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Short gauge records (for example, 10 to 30 years) can have noisy sample skewness. Following USGS Bulletin 17C Equation 7-10, pass ``regional_skew`` and ``regional_skew_mse`` (using the Bulletin 17B Equation 6 approximation for the at-site station skew MSE):

.. code-block:: python

   import pandas as pd
   from openhydronet.return_periods import ReturnPeriodCalculator

   peaks = pd.Series(
       [2080, 1670, 1480, 2940, 1560, 2380, 2720, 2860, 2620, 1710],
       index=range(1947, 1957),
   )
   rpc = ReturnPeriodCalculator(
       peaks_series=peaks,
       fitter='gema',
       regional_skew=0.44,
       regional_skew_mse=0.078,
   )

4. Run MGBT Low-Outlier Screening Directly
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:py:class:`~openhydronet.return_periods.grubbs_beck_tester.MultipleGrubbsBeckTester` accepts raw discharge values by default (``is_log_transformed=False``) and exposes the threshold directly in flow units via ``pilf_threshold``:

.. code-block:: python

   from openhydronet.return_periods import MultipleGrubbsBeckTester

   annual_peaks = [0, 5, 1480, 1560, 1670, 1710, 2080, 2380, 2620, 2720, 2860, 2940]
   tester = MultipleGrubbsBeckTester(data=annual_peaks)
   print('Number of low outliers (PILFs) flagged:', tester.klow)
   print('Low-outlier flow threshold:', tester.pilf_threshold)

Forecast Flood-Event Evaluation
-------------------------------

:py:func:`~openhydronet.return_periods.forecast_evaluation.evaluate_forecast_return_periods` evaluates multi-lead flood forecasts against observed discharge using **distribution-matched** return-period thresholds (observed crossings against observed thresholds, simulated crossings against thresholds fitted independently to each simulated lead) across ``RETURN_PERIODS = (1.01, 2.0, 5.0, 10.0, 20.0)`` weighted by ``EXCEEDANCE_WEIGHTS = {1.01: 1.0, 2.0: 0.5, 5.0: 0.2, 10.0: 0.1, 20.0: 0.05}``.

Both ``obs_2d`` and ``sim_2d`` have shape ``(N_dates, N_leads)`` with axis 0 indexed by **valid (target) dates** ``dates``—matching the *shape* of ``tester.py`` evaluation outputs after slicing ``time_step >= 1``, **not** their issue-date coordinate (for issue-date-indexed arrays where row ``D`` and ``time_step = k >= 1`` is valid on ``D + k - 1``, align column ``k`` to valid date ``D + k - 1`` first). Each lead column can have its own ``NaN`` mask, and 0-based column ``lead_idx`` corresponds to 1-based lead day :math:`L = \text{lead\_idx} + 1` (reported under ``*_lead{L}``).

By default (``causal=True``), event matching enforces strict causality (Option A causal onset precision) for lead :math:`L` forecasts, with the allowed late-forecast offset capped at :math:`c = \min(\text{window\_days}, \max(0, L - 1))` so a matched forecast issued on day ``t_sim - L`` must strictly precede the flood onset day:

* **Raw up-crossings only:** Events are raw upward threshold crossings (``get_up_crossing_indices``, where day ``i - 1 < threshold`` and day ``i >= threshold``, or day ``0 >= threshold``; interior ``NaN`` gaps do not split a single exceedance). No mandatory dead-band is applied.
* **Pre-onset precision filtering:** Any simulated up-crossing at ``t_sim`` whose in-bounds forecast issue day ``t_sim - L`` falls while observed flow is already flooding (``obs[t_sim - L] >= obs_thresh``) or non-finite is excluded from precision (counted as neither a hit nor a false alarm). When ``t_sim < L`` (issue day precedes the start of the record), day ``0`` (``obs[0]``) is checked instead: the crossing is excluded if ``obs[0] >= obs_thresh`` or is non-finite, and kept if ``obs[0]`` is finite and below ``obs_thresh``.
* **Onset-to-onset precision matching:** Each remaining pre-onset simulated crossing must match an observed **onset** (up-crossing) within ``[t_sim - c, t_sim + window_days]``.
* **Boundary-predecessor ``NaN`` handling:** If a simulated crossing's precision window left boundary ``lo = max(0, t_sim - c)`` has ``lo > 0``, ``obs[lo] >= obs_thresh``, and a non-finite predecessor ``obs[lo - 1]``, the crossing is marked non-evaluable and excluded from precision unless a confirmed observed onset already occurs inside ``[lo, t_sim + window_days]`` (preserving confirmed hits). Any non-finite day inside ``[lo, t_sim + window_days]`` also excludes the crossing from precision.
* **Recall and F1 remain uncompromised:** Every observed up-crossing at ``t_obs`` is still evaluated for recall against simulated exceedances (``sim >= sim_thresh``) in ``[t_obs - window_days, t_obs + c]``, so missed onsets remain penalized in both recall and F1.

Pass ``causal=False`` for symmetric ``±window_days`` crossing-vs-exceedance matching (as in Nearing et al., 2024), and ``compute_lp3_lead0=True`` (when ``0 in lead_indices``) to also emit ``simple_lp3`` lead-1 recall/F1 keys.

**Returned keys:**

* ``ObsThresh_RP{rp}`` — fitted observed GEMA thresholds for each return period.
* ``RP{rp}_{Precision|Recall|F1}[_w{W}]_lead{L}`` and ``RP_Exp{Recall|RecallNorm|PrecisionNorm|F1Norm}[_w{W}]_lead{L}`` — per-lead, per-window metrics (the primary window ``W = 2`` omits ``_w2``; other windows include ``_w{W}``). Normalized ``*Norm`` summaries divide by the sum of weights over return periods with finite scores.
* Bare lead-1 / window-2 aliases (``RP_ExpF1Norm``, ``RP2_F1``, ...), event counts (``RP{rp}_NObs``, ``RP{rp}_NSim``), and ``SimThresh_RP{rp}`` — emitted when both ``0 in lead_indices`` and ``2 in windows``.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from openhydronet.return_periods import evaluate_forecast_return_periods

   rng = np.random.default_rng(7)
   dates = pd.date_range('2010-01-01', '2021-12-31', freq='D')
   obs_1d = rng.lognormal(mean=1.2, sigma=0.7, size=len(dates))
   # Shift simulated peaks 1 day late to illustrate causal lead-1 vs lead-3 matching
   sim_1d = np.roll(obs_1d, 1) * rng.uniform(0.95, 1.05, size=len(dates))

   metrics = evaluate_forecast_return_periods(
       np.column_stack([obs_1d, obs_1d, obs_1d]),
       np.column_stack([sim_1d, sim_1d, sim_1d]),
       dates,
       lead_indices=[0, 1, 2],
       windows=[0, 2],
   )
   print('Lead-1 causal ExpF1Norm (c=0):', round(metrics['RP_ExpF1Norm_lead1'], 3))
   print('Lead-3 causal ExpF1Norm (c=2):', round(metrics['RP_ExpF1Norm_lead3'], 3))

API reference: :doc:`../api/openhydronet.return_periods`.
