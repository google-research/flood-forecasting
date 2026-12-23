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

"""Integration tests coupling ``openhydronet.model`` and ``return_periods``."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openhydronet.model.evaluation.metrics import calculate_metrics
from openhydronet.return_periods import (
    PRIMARY_WINDOW_DAYS,
    RETURN_PERIODS,
    compute_series_return_period_thresholds,
    evaluate_forecast_return_periods,
)


@pytest.mark.integration
def test_evaluate_forecast_return_periods_with_xarray_dataset() -> None:
    """Verify return-period evaluation integrates cleanly with model xarrays."""
    rng = np.random.default_rng(7)
    dates = pd.date_range('2000-01-01', '2011-12-31', freq='1D')
    obs_1d = rng.lognormal(mean=1.2, sigma=0.7, size=len(dates))
    sim_lead1 = obs_1d * rng.uniform(0.95, 1.05, size=len(dates))
    sim_lead2 = obs_1d * rng.uniform(0.90, 1.10, size=len(dates))
    # Include a realistic interior NaN gap on lead 2.
    obs_lead2 = obs_1d.copy()
    obs_lead2[200:205] = np.nan

    # Forecast leads are 1-indexed valid-date arrays (`time_step >= 1`).
    # If a dataset includes a `time_step == 0` nowcast, slice `time_step >= 1`
    # before passing to evaluate_forecast_return_periods (column 0 -> lead 1).
    ds = xr.Dataset(
        data_vars={
            'q_obs': (
                ('date', 'time_step'),
                np.column_stack([obs_1d, obs_lead2]),
            ),
            'q_sim': (
                ('date', 'time_step'),
                np.column_stack([sim_lead1, sim_lead2]),
            ),
        },
        coords={'date': dates, 'time_step': [1, 2]},
    )
    ds_leads = ds.sel(time_step=ds['time_step'] >= 1)

    model_metrics = calculate_metrics(
        ds_leads['q_obs'].sel(time_step=1),
        ds_leads['q_sim'].sel(time_step=1),
        metrics=['NSE'],
    )
    assert model_metrics['NSE'] > 0.9

    date_index = pd.DatetimeIndex(ds_leads['date'].to_numpy())
    obs_thresholds = compute_series_return_period_thresholds(
        ds_leads['q_obs'].sel(time_step=1).to_numpy(),
        date_index,
        fitter='gema',
    )
    assert set(obs_thresholds.keys()) == set(RETURN_PERIODS)
    assert all(np.isfinite(val) for val in obs_thresholds.values())

    rp_metrics = evaluate_forecast_return_periods(
        ds_leads['q_obs'].to_numpy(),
        ds_leads['q_sim'].to_numpy(),
        date_index,
        obs_thresholds_gema=obs_thresholds,
        lead_indices=[0, 1],
        windows=[0, PRIMARY_WINDOW_DAYS],
        compute_lp3_lead0=True,
    )
    assert 0.0 <= float(rp_metrics['RP_ExpRecallNorm']) <= 1.0
    assert 0.0 <= float(rp_metrics['RP_ExpF1Norm_lead1']) <= 1.0
    assert 0.0 <= float(rp_metrics['RP_ExpF1Norm_w0_lead2']) <= 1.0
    assert 'RP_ExpF1Norm_lp3' in rp_metrics
