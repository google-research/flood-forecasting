# Return Period Calculator (`openhydronet.return_periods`)

`openhydronet.return_periods` is a standalone, unit-agnostic flood frequency analysis package implementing the USGS Bulletin 17C guidelines (*Guidelines for Determining Flood Flow Frequency — Bulletin 17C*, England et al., 2019; https://pubs.usgs.gov/tm/04/b05/tm4b5.pdf) alongside causal flood-event forecast evaluation utilities.

Discharge values can be supplied in any consistent non-negative units (for example, $\text{m}^3/\text{s}$, $\text{ft}^3/\text{s}$, or $\text{mm/day}$); all quantiles and thresholds are returned in the same units.

## Key Features

* **Expected Moments Algorithm (`GEMAFitter`, `fitter='gema'`):** Iterative Log-Pearson Type III (`LP-III`) parameter estimation ("Generalized Expected Moments Algorithm") handling systematic records, zero-flow years, and left-censored low outliers.
* **Multiple Grubbs-Beck Test (`MultipleGrubbsBeckTester`):** Cohn et al. (2013) orthogonal-$t$ Gaussian quadrature low-outlier test with two-stage outward ($\alpha_{\text{out}} = 0.005$) and inward ($\alpha_{\text{in}} = 0.10$) significance sweeps for Potentially Influential Low Flood (`PILF`) screening.
* **Legacy Bulletin 17B Screening (`GrubbsBeckTester`):** Optional sequential screening using the Bulletin 17B Appendix 4 10% $K_n$ critical-value table (`use_multiple_grubbs_beck=False`).
* **Regional Skew Weighting:** Combines at-site station skew with a regional skew prior (`regional_skew`, `regional_skew_mse`) per Bulletin 17C Equation 7-10, approximating station skew MSE with Bulletin 17B Equation 6 (`bulletin17b_station_skew_mse`).
* **Multiple Distribution Fitters:** Explicit selection via `fitter='gema'` (`GEMAFitter`), `fitter='simple_lp3'` (`SimpleLogPearson3Fitter`), `fitter='log_linear'` (`LogLogTrendFitter`, fitting $\log_{10}(-\log_{10} p) = a + b \log_{10} Q$), or any concrete `BaseFitter` subclass.
* **Hirsch-Stedinger Plotting Positions:** Bulletin 17C Appendix 5 empirical plotting positions (`simple_empirical_plotting_position` and `threshold_exceedance_empirical_plotting_position`).
* **Peak Extraction & Lazy Visualization:** Extract Annual Maximum Series (`extract_annual_maximums`, calendar or water year) or chronological Peaks-Over-Threshold (`extract_peaks_by_separation_and_threshold`, `extract_n_highest_peaks`) from daily hydrographs; plot fitted distributions, exceedance curves, return-period curves, and annotated hydrographs without eagerly importing `matplotlib`.
* **Causal Flood-Event Forecast Evaluation:** Distribution-matched upward-crossing Precision, Recall, F1, and exceedance-weighted expected scores across lead times (`evaluate_forecast_return_periods`, `compute_series_return_period_thresholds`, `compute_precision_recall_f1_single_rp`).

---

## Quick Start

All examples below are self-contained and copy-paste runnable.

### 1. From an Annual Peak Series

```python
import pandas as pd
from openhydronet.return_periods import ReturnPeriodCalculator

peaks = pd.Series(
    [2080, 1670, 1480, 2940, 1560, 2380, 2720, 2860, 2620, 1710],
    index=range(1947, 1957),
)

rpc = ReturnPeriodCalculator(peaks_series=peaks, fitter='gema')

# Compute discharge quantiles for standard return periods (years)
flows = rpc.flow_values_from_return_periods([2, 5, 10, 25, 50, 100])

# Invert discharge values back to return periods (years) and cumulative percentiles
estimated_rps = rpc.return_periods_from_flow_values(flows)
percentiles = rpc.percentiles_from_flow_values(flows)

# Inspect fitted log10-space moments (mean, std, skew) and PILF screening
print('Moments:', rpc.fitter.moments)
print('PILFs:', rpc.fitter.num_pilfs, 'threshold:', rpc.fitter.pilf_threshold)
```

### 2. From a Daily Streamflow Hydrograph

`water_year_start_month` defaults to `1` (calendar year Jan 1 – Dec 31). Set `water_year_start_month=10` for the USGS October 1 – September 30 water year (labeled by ending calendar year, e.g., Oct 2020 – Sep 2021 → `2021`). All plotting methods default to `show=False`—pass `show=True` interactively or save via `fig.savefig(...)`. (For standalone POT analysis, use `extract_peaks_by_separation_and_threshold` or `extract_n_highest_peaks`; Bulletin 17C fitting expects an Annual Maximum Series.)

```python
import numpy as np
import pandas as pd
from openhydronet.return_periods import (
    ReturnPeriodCalculator,
    extract_annual_maximums,
)

rng = np.random.default_rng(42)
dates = pd.date_range('2010-10-01', '2020-09-30', freq='D')
daily_streamflow = pd.Series(
    rng.lognormal(mean=2.0, sigma=0.8, size=len(dates)),
    index=dates,
)

# Standalone AMS extraction (USGS water year Oct 1 - Sep 30)
ams = extract_annual_maximums(
    daily_streamflow,
    max_missing_days_in_year=30,
    water_year_start_month=10,
)

rpc = ReturnPeriodCalculator(
    hydrograph_series=daily_streamflow,
    fitter='gema',
    max_missing_days_in_year=30,
    water_year_start_month=10,
)

fig, ax = rpc.plot_hydrograph(plot_return_periods=[2, 5, 10, 25, 50, 100])
fig_rp, ax_rp = rpc.plot_return_periods(max_return_period=100)
fig_fit, ax_fit = rpc.plot_fitted_distribution()
```

### 3. Direct MGBT Low-Outlier Screening

Both `MultipleGrubbsBeckTester` (Bulletin 17C) and `GrubbsBeckTester` (legacy Bulletin 17B) accept raw discharge values by default (`is_log_transformed=False`). Use `tester.pilf_threshold` for the threshold in discharge units (`tester.threshold`, `tester.in_population_sample`, and `tester.out_of_population_sample` are always in `log10` discharge space).

```python
from openhydronet.return_periods import MultipleGrubbsBeckTester

annual_peaks = [
    0,
    5,
    1480,
    1560,
    1670,
    1710,
    2080,
    2380,
    2620,
    2720,
    2860,
    2940,
]
tester = MultipleGrubbsBeckTester(data=annual_peaks)
print('Number of PILFs (klow):', tester.klow)
print('PILF threshold (flow units):', tester.pilf_threshold)
```

### 4. Causal Flood-Event Forecast Evaluation

`evaluate_forecast_return_periods` detects raw upward threshold crossings (no peak-separation clustering) on daily observed and simulated arrays of shape `(N_dates, N_leads)` indexed by **valid (target) dates** `dates` — matching OpenHydroNet `tester.py` `(date, time_step)` output *shape* after slicing `time_step >= 1`, not its issue-date coordinate `D` (align each 1-based `time_step` column `k`, i.e., 0-based index `k - 1`, to valid date `D + k - 1`). Each lead column may have its own NaN mask. It uses **distribution-matched** return-period thresholds (`obs` against observed thresholds, each simulated lead against its own fitted thresholds) over `RETURN_PERIODS = (1.01, 2.0, 5.0, 10.0, 20.0)` with `EXCEEDANCE_WEIGHTS = {1.01: 1.0, 2.0: 0.5, 5.0: 0.2, 10.0: 0.1, 20.0: 0.05}`.

0-based column `lead_idx` maps to 1-based lead day $L = \text{lead\_idx} + 1$ (`*_lead{L}`). By default (`causal=True`), a lead-$L$ forecast issued on day $t_{\text{sim}} - L$ must strictly precede an observed flood starting on day $t_{\text{obs}}$, bounding the allowed late-forecast offset to $c = \min(\text{window\_days}, \max(0, L - 1))$ while preserving full early-warning tolerance up to $\text{window\_days}$:
* **Recall** checks each observed up-crossing against simulated exceedance on $[t_{\text{obs}} - \text{window\_days},\; t_{\text{obs}} + c]$.
* **Precision** applies pre-onset filtering — excluding simulated up-crossings whose issue day $t_{\text{sim}} - L$ is already at/above the observed threshold or non-finite (and, when $t_{\text{sim}} - L < 0$, excluding them if day 0 is already at/above threshold or non-finite) — and checks each remaining crossing for a confirmed observed **onset** (raw up-crossing) on $[\text{lo},\; \min(N_{\text{dates}} - 1,\; t_{\text{sim}} + \text{window\_days})]$, where $\text{lo} = \max(0,\; t_{\text{sim}} - c)$ and $c$ is the causal late-forecast offset (onset-to-onset matching). Any non-finite observation inside that window excludes the crossing from `n_sim` and precision. Likewise, when $\text{lo} > 0$, if day $\text{lo}$ is an observed exceedance preceded by a non-finite day $\text{lo} - 1$ (making whether onset occurred at or before $\text{lo}$ ambiguous) and no confirmed onset falls in the window, that crossing is excluded from `n_sim` and precision; precision itself is `NaN` only when `n_sim == 0`.

Pass `causal=False` for symmetric $\pm\text{window\_days}$ matching (as in Nearing et al., 2024).

**Key naming:** Per-lead/per-window metrics follow `RP{rp}_{Precision|Recall|F1}[_w{W}]_lead{L}` and `RP_Exp{Recall|RecallNorm|PrecisionNorm|F1Norm}[_w{W}]_lead{L}` (omitting `_w2` for the primary window `W = 2`; `*Norm` divides by the sum of weights over return periods with finite scores). Bare aliases (`RP_ExpF1Norm`, `RP2_F1`, ...), counts (`RP{rp}_NObs`, `RP{rp}_NSim`), and `SimThresh_RP{rp}` are emitted when both `0 in lead_indices` and `2 in windows`; `ObsThresh_RP{rp}` is always included.

```python
import numpy as np
import pandas as pd
from openhydronet.return_periods import evaluate_forecast_return_periods

rng = np.random.default_rng(7)
dates = pd.date_range('2010-01-01', '2021-12-31', freq='D')
obs_1d = rng.lognormal(mean=1.2, sigma=0.7, size=len(dates))
# Shift simulated series 1 day late so causal lead-1 (c=0) differs from lead-3 (c=2)
sim_1d = np.roll(obs_1d, 1) * rng.uniform(0.95, 1.05, size=len(dates))
obs_2d = np.column_stack([obs_1d, obs_1d, obs_1d])
sim_2d = np.column_stack([sim_1d, sim_1d, sim_1d])

metrics = evaluate_forecast_return_periods(
    obs_2d,
    sim_2d,
    dates,
    lead_indices=[0, 1, 2],
    windows=[0, 2],
)
print('Lead-1 causal ExpF1Norm (c=0):', round(metrics['RP_ExpF1Norm'], 3))
print('Lead-3 causal ExpF1Norm (c=2):', round(metrics['RP_ExpF1Norm_lead3'], 3))
```

---

## Validation Against USGS Bulletin 17C & Official USGS Implementations

The test suite verifies published USGS Bulletin 17C Appendix 10 benchmarks directly (`pytest openhydronet/return_periods/tests`) — including **Moose River at Victory, VT** (USGS `01134500`, Tables 10-2 & 10-5) and **Orestimba Creek near Newman, CA** (USGS `11274500`, Table 10-9: 30 PILFs, $T_{\text{PILF}} = 782\text{ ft}^3/\text{s}$, $Q_{100} = 13{,}820\text{ ft}^3/\text{s}$).

In an offline cross-check across 11,213 Caravan river basins (342,950 water years) against compiled USGS Fortran `peakfqr` v8.0 and CRAN `MGBT` v1.1.6:

| Check | Result | Notes |
|---|---|---|
| **MGBT PILF count vs. USGS Fortran (`peakfqr` v8.0)** | **100.00% match** (`11,171 / 11,171` completed basins) | Identical in $\text{ft}^3/\text{s}$ and $\text{mm/day}$; Python completed all `11,213` basins (Fortran exited early on 42). |
| **MGBT PILF count vs. USGS R (`MGBT` v1.1.6)** | **98.80% match** (`11,078 / 11,213` basins) | Differences stem from R's noncentral-$t$ evaluation and zero-flow handling (on Orestimba Creek, Python and Fortran match the published 30 PILFs; R flags 38). |
| **EMA $Q_{100}$ vs. USGS Fortran (`peakfqr` v8.0)** | **97.35%** within 10 digits (`10,875 / 11,171` basins) | Median relative difference `7.1e-9%` across those `10,875` basins (100% within 0.1%). On the remaining 296 basins, Fortran's fixed $10^{-6}$ PILF floor (`gbtmin = -6.0`) breaks unit-conversion invariance, whereas Python's exact `0` lower bound is unit-invariant. |

---

## Data Provenance & References

Bundled reference tables (`bulletin17b_kn_table.csv`) and test-suite example records (`moose_river_example_data.csv`, USGS `01134500`; `orestimba_creek_example_data.csv`, USGS `11274500`) are derived from U.S. Geological Survey publications and NWIS records (U.S. Government Public Domain, 17 U.S.C. § 105; USGS `peakfqr` and CRAN `MGBT` are released under CC0-1.0).

* England, J.F., Jr., Cohn, T.A., Faber, B.A., Stedinger, J.R., Thomas, W.O., Jr., Veilleux, A.G., Kiang, J.E., and Mason, R.R., Jr. (2019). *Guidelines for determining flood flow frequency — Bulletin 17C*. U.S. Geological Survey Techniques and Methods, book 4, chap. B5, 148 p. https://doi.org/10.3133/tm4B5
* Cohn, T.A., England, J.F., Jr., Berenbrock, C.E., Mason, R.R., Stedinger, J.R., and Lamontagne, J.R. (2013). *A generalized Grubbs-Beck test statistic for detecting multiple potentially influential low outliers in flood series*. Water Resources Research, 49(8), 5047–5058. https://doi.org/10.1002/wrcr.20392
* Cohn, T.A., Lane, W.L., and Baier, W.G. (1997). *An algorithm for computing moments-based flood quantile estimates when historical flood information is available*. Water Resources Research, 33(9), 2089–2096.
* Hirsch, R.M., and Stedinger, J.R. (1987). *Plotting positions for historical floods and their precision*. Water Resources Research, 23(4), 715–727.
* Nearing, G., et al. (2024). *Global prediction of extreme floods in ungauged watersheds*. Nature, 627, 559–563. https://doi.org/10.1038/s41586-024-07145-1
