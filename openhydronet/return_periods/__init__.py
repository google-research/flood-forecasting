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

"""USGS Bulletin 17C flood frequency and return period calculator package.

Provides:

- ``ReturnPeriodCalculator``: High-level flood return period and quantile
  calculator with lazy Matplotlib visualization support.
- ``GEMAFitter``: Generalized Expected Moments Algorithm (EMA) Log-Pearson Type
  III fitter with Multiple Grubbs-Beck Test (MGBT) low-outlier screening.
- ``SimpleLogPearson3Fitter``: Direct method-of-moments Log-Pearson Type III
  fitter.
- ``LogLogTrendFitter``: Empirical double-log linear regression fitter.
- ``MultipleGrubbsBeckTester`` & ``GrubbsBeckTester``: Bulletin 17C MGBT and
  legacy Bulletin 17B K_n low-outlier testers.
- Peak extraction utilities (``extract_annual_maximums``,
  ``extract_peaks_by_separation_and_threshold``, ``extract_n_highest_peaks``).
- Forecast flood-event evaluation utilities
  (``evaluate_forecast_return_periods``,
  ``compute_series_return_period_thresholds``,
  ``compute_precision_recall_f1_single_rp``, ``get_up_crossing_indices``).
"""

import importlib
from typing import TYPE_CHECKING

from openhydronet.return_periods.base_fitter import BaseFitter
from openhydronet.return_periods.empirical_distribution_utilities import (
    PLOTTING_POSITION_TYPES,
    LogLogTrendFitter,
    empirical_pdf,
    simple_empirical_plotting_position,
    threshold_exceedance_empirical_plotting_position,
)
from openhydronet.return_periods.exceptions import (
    DistributionParameterError,
    DuplicateIndexError,
    InvalidFlowValueError,
    NotEnoughDataError,
    ReturnPeriodError,
)
from openhydronet.return_periods.extract_peaks_utilities import (
    extract_annual_maximums,
    extract_n_highest_peaks,
    extract_peaks_by_separation_and_threshold,
)
from openhydronet.return_periods.forecast_evaluation import (
    EXCEEDANCE_WEIGHTS,
    PRIMARY_WINDOW_DAYS,
    RETURN_PERIODS,
    compute_precision_recall_f1_single_rp,
    compute_series_return_period_thresholds,
    evaluate_forecast_return_periods,
    get_up_crossing_indices,
)
from openhydronet.return_periods.generalized_expected_moments_algorithm import (
    GEMAFitter,
)
from openhydronet.return_periods.grubbs_beck_tester import (
    GrubbsBeckTester,
    MultipleGrubbsBeckTester,
    mgbt_order_statistic_pvalue,
)
from openhydronet.return_periods.return_period_calculator import (
    ReturnPeriodCalculator,
)
from openhydronet.return_periods.theoretical_distribution_utilities import (
    SimpleLogPearson3Fitter,
    bulletin17b_station_skew_mse,
    pearson3_cdf,
    pearson3_invcdf,
    pearson3_parameters_from_moments,
    pearson3_pmf,
    sample_moments,
    weighted_skew,
)

if TYPE_CHECKING:
    from openhydronet.return_periods import plotting_utilities
    from openhydronet.return_periods.plotting_utilities import (
        exceedance_probability_plot,
        fitted_distribution_plot,
        histogram_plot,
        hydrograph_plot,
        return_periods_plot,
    )

_PLOTTING_EXPORTS: frozenset[str] = frozenset(
    {
        'plotting_utilities',
        'exceedance_probability_plot',
        'fitted_distribution_plot',
        'histogram_plot',
        'hydrograph_plot',
        'return_periods_plot',
    }
)


if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        """Lazy-load visualization symbols to avoid eager matplotlib imports."""
        if name not in _PLOTTING_EXPORTS:
            raise AttributeError(
                f'module {__name__!r} has no attribute {name!r}'
            )
        module = importlib.import_module(f'{__name__}.plotting_utilities')
        value = (
            module if name == 'plotting_utilities' else getattr(module, name)
        )
        globals()[name] = value
        return value


def __dir__() -> list[str]:
    """Return public module attributes including lazy visualization exports."""
    return sorted(__all__)


__all__ = [
    'EXCEEDANCE_WEIGHTS',
    'PLOTTING_POSITION_TYPES',
    'PRIMARY_WINDOW_DAYS',
    'RETURN_PERIODS',
    'BaseFitter',
    'DistributionParameterError',
    'DuplicateIndexError',
    'GEMAFitter',
    'GrubbsBeckTester',
    'InvalidFlowValueError',
    'LogLogTrendFitter',
    'MultipleGrubbsBeckTester',
    'NotEnoughDataError',
    'ReturnPeriodCalculator',
    'ReturnPeriodError',
    'SimpleLogPearson3Fitter',
    'bulletin17b_station_skew_mse',
    'compute_precision_recall_f1_single_rp',
    'compute_series_return_period_thresholds',
    'empirical_pdf',
    'evaluate_forecast_return_periods',
    'exceedance_probability_plot',
    'extract_annual_maximums',
    'extract_n_highest_peaks',
    'extract_peaks_by_separation_and_threshold',
    'fitted_distribution_plot',
    'get_up_crossing_indices',
    'histogram_plot',
    'hydrograph_plot',
    'mgbt_order_statistic_pvalue',
    'pearson3_cdf',
    'pearson3_invcdf',
    'pearson3_parameters_from_moments',
    'pearson3_pmf',
    'plotting_utilities',
    'return_periods_plot',
    'sample_moments',
    'simple_empirical_plotting_position',
    'threshold_exceedance_empirical_plotting_position',
    'weighted_skew',
]
