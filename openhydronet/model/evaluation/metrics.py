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

import logging
from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import signal, stats
from xarray.core.dataarray import DataArray

from openhydronet.model.datautils import utils
from openhydronet.model.utils.errors import AllNaNError

LOGGER = logging.getLogger(__name__)


def get_available_metrics() -> list[str]:
    """Get list of available metrics.

    Returns
    -------
    list[str]
        List of implemented metric names.
    """
    return list(_METRIC_FUNCTIONS)


def _validate_inputs(obs: DataArray, sim: DataArray):
    if obs.shape != sim.shape:
        raise RuntimeError('Shapes of observations and simulations must match')

    if (len(obs.shape) > 1) and (obs.shape[1] > 1):
        raise RuntimeError(
            'Metrics only defined for time series (1d or 2d with second dimension 1)'
        )


def _mask_valid(obs: DataArray, sim: DataArray) -> tuple[DataArray, DataArray]:
    # mask of invalid entries. NaNs in simulations can happen during validation/testing
    idx = (~sim.isnull()) & (~obs.isnull())

    obs = obs[idx]
    sim = sim[idx]

    return obs, sim


def _get_fdc(da: DataArray) -> np.ndarray:
    vals = np.asarray(da.values)
    nan_mask = np.isnan(vals)
    if nan_mask.any():
        valid = np.sort(vals[~nan_mask])[::-1]
        nans = np.full(int(nan_mask.sum()), np.nan, dtype=vals.dtype)
        return np.concatenate([valid, nans])
    return np.sort(vals)[::-1]


def nse(obs: DataArray, sim: DataArray) -> float:
    r"""Calculate Nash-Sutcliffe Efficiency [#]_

    Nash-Sutcliffe Efficiency is the R-square between observed and simulated discharge.

    .. math:: \text{NSE} = 1 - \frac{\sum_{t=1}^{T}(Q_m^t - Q_o^t)^2}{\sum_{t=1}^T(Q_o^t - \overline{Q}_o)^2},

    where :math:`Q_m` are the simulations (here, `sim`) and :math:`Q_o` are observations (here, `obs`).

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.

    Returns
    -------
    float
        Nash-Sutcliffe Efficiency

    References
    ----------
    .. [#] Nash, J. E.; Sutcliffe, J. V. (1970). "River flow forecasting through conceptual models part I - A
        discussion of principles". Journal of Hydrology. 10 (3): 282-290. doi:10.1016/0022-1694(70)90255-6.

    """

    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    denominator = ((obs - obs.mean()) ** 2).sum()
    numerator = ((sim - obs) ** 2).sum()

    value = 1 - numerator / denominator

    return float(value)


def mse(obs: DataArray, sim: DataArray) -> float:
    r"""Calculate mean squared error.

    .. math:: \text{MSE} = \frac{1}{T}\sum_{t=1}^T (\widehat{y}_t - y_t)^2,

    where :math:`\widehat{y}` are the simulations (here, `sim`) and :math:`y` are observations
    (here, `obs`).

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.

    Returns
    -------
    float
        Mean squared error.

    """

    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    return float(((sim - obs) ** 2).mean())


def rmse(obs: DataArray, sim: DataArray) -> float:
    r"""Calculate root mean squared error.

    .. math:: \text{RMSE} = \sqrt{\frac{1}{T}\sum_{t=1}^T (\widehat{y}_t - y_t)^2},

    where :math:`\widehat{y}` are the simulations (here, `sim`) and :math:`y` are observations
    (here, `obs`).

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.

    Returns
    -------
    float
        Root mean sqaured error.

    """

    return np.sqrt(mse(obs, sim))


def alpha_nse(obs: DataArray, sim: DataArray) -> float:
    r"""Calculate the alpha NSE decomposition [#]_

    The alpha NSE decomposition is the fraction of the standard deviations of simulations and observations.

    .. math:: \alpha = \frac{\sigma_s}{\sigma_o},

    where :math:`\sigma_s` is the standard deviation of the simulations (here, `sim`) and :math:`\sigma_o` is the
    standard deviation of the observations (here, `obs`).

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.

    Returns
    -------
    float
        Alpha NSE decomposition.

    References
    ----------
    .. [#] Gupta, H. V., Kling, H., Yilmaz, K. K., & Martinez, G. F. (2009). Decomposition of the mean squared error
        and NSE performance criteria: Implications for improving hydrological modelling. Journal of hydrology, 377(1-2),
        80-91.

    """

    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    return float(sim.std() / obs.std())


def beta_nse(obs: DataArray, sim: DataArray) -> float:
    r"""Calculate the beta NSE decomposition [#]_

    The beta NSE decomposition is the difference of the mean simulation and mean observation divided by the standard
    deviation of the observations.

    .. math:: \beta = \frac{\mu_s - \mu_o}{\sigma_o},

    where :math:`\mu_s` is the mean of the simulations (here, `sim`), :math:`\mu_o` is the mean of the observations
    (here, `obs`) and :math:`\sigma_o` the standard deviation of the observations.

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.

    Returns
    -------
    float
        Beta NSE decomposition.

    References
    ----------
    .. [#] Gupta, H. V., Kling, H., Yilmaz, K. K., & Martinez, G. F. (2009). Decomposition of the mean squared error
        and NSE performance criteria: Implications for improving hydrological modelling. Journal of hydrology, 377(1-2),
        80-91.

    """
    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    return float((sim.mean() - obs.mean()) / obs.std())


def beta_kge(obs: DataArray, sim: DataArray) -> float:
    r"""Calculate the beta KGE term [#]_

    The beta term of the Kling-Gupta Efficiency is defined as the fraction of the means.

    .. math:: \beta_{\text{KGE}} = \frac{\mu_s}{\mu_o},

    where :math:`\mu_s` is the mean of the simulations (here, `sim`) and :math:`\mu_o` is the mean of the observations
    (here, `obs`).

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.

    Returns
    -------
    float
        Beta NSE decomposition.

    References
    ----------
    .. [#] Gupta, H. V., Kling, H., Yilmaz, K. K., & Martinez, G. F. (2009). Decomposition of the mean squared error
        and NSE performance criteria: Implications for improving hydrological modelling. Journal of hydrology, 377(1-2),
        80-91.

    """
    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    return float(sim.mean() / obs.mean())


def kge(
    obs: DataArray,
    sim: DataArray,
    weights: list[float] | None = None,
) -> float:
    r"""Calculate the Kling-Gupta Efficiency [#]_.

    .. math::
        \text{KGE} = 1 - \sqrt{[ s_r (r - 1)]^2 + [s_\alpha ( \alpha - 1)]^2 +
            [s_\beta(\beta_{\text{KGE}} - 1)]^2},

    where :math:`r` is the correlation coefficient, :math:`\alpha` the :math:`\alpha`-NSE decomposition,
    :math:`\beta_{\text{KGE}}` the fraction of the means and :math:`s_r, s_\alpha, s_\beta` the corresponding weights
    (here the three float values in the `weights` parameter).

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.
    weights : list[float] | None, optional
        Weighting factors of the 3 KGE parts, by default each part has a weight of 1.

    Returns
    -------
    float
        Kling-Gupta Efficiency

    References
    ----------
    .. [#] Gupta, H. V., Kling, H., Yilmaz, K. K., & Martinez, G. F. (2009). Decomposition of the mean squared error
        and NSE performance criteria: Implications for improving hydrological modelling. Journal of hydrology, 377(1-2),
        80-91.

    """
    if weights is None:
        weights = [1.0, 1.0, 1.0]
    if len(weights) != 3:
        raise ValueError('Weights of the KGE must be a list of three values')

    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    if len(obs) < 2:
        return np.nan

    r, _ = stats.pearsonr(obs.values, sim.values)

    alpha = sim.std() / obs.std()
    beta = sim.mean() / obs.mean()

    value = (
        weights[0] * (r - 1) ** 2
        + weights[1] * (alpha - 1) ** 2
        + weights[2] * (beta - 1) ** 2
    )

    return 1 - np.sqrt(float(value))


def pearsonr(obs: DataArray, sim: DataArray) -> float:
    """Calculate pearson correlation coefficient (using scipy.stats.pearsonr)

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.

    Returns
    -------
    float
        Pearson correlation coefficient

    """

    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    if len(obs) < 2:
        return np.nan

    r, _ = stats.pearsonr(obs.values, sim.values)

    return float(r)


def fdc_fms(
    obs: DataArray, sim: DataArray, lower: float = 0.2, upper: float = 0.7
) -> float:
    r"""Calculate the slope of the middle section of the flow duration curve [#]_

    .. math::
        \%\text{BiasFMS} = \frac{\left | \log(Q_{s,\text{lower}}) - \log(Q_{s,\text{upper}}) \right | -
            \left | \log(Q_{o,\text{lower}}) - \log(Q_{o,\text{upper}}) \right |}{\left |
            \log(Q_{s,\text{lower}}) - \log(Q_{s,\text{upper}}) \right |} \times 100,

    where :math:`Q_{s,\text{lower/upper}}` corresponds to the FDC of the simulations (here, `sim`) at the `lower` and
    `upper` bound of the middle section and :math:`Q_{o,\text{lower/upper}}` similarly for the observations (here,
    `obs`).

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.
    lower : float, optional
        Lower bound of the middle section in range ]0,1[, by default 0.2
    upper : float, optional
        Upper bound of the middle section in range ]0,1[, by default 0.7

    Returns
    -------
    float
        Slope of the middle section of the flow duration curve. Returns NaN
        if the rounded bounds do not select two distinct, valid ranks.

    References
    ----------
    .. [#] Yilmaz, K. K., Gupta, H. V., and Wagener, T. ( 2008), A process-based diagnostic approach to model
        evaluation: Application to the NWS distributed hydrologic model, Water Resour. Res., 44, W09417,
        doi:10.1029/2007WR006716.
    """
    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    if len(obs) < 1:
        return np.nan

    if any([(x <= 0) or (x >= 1) for x in [upper, lower]]):
        raise ValueError('upper and lower have to be in range ]0,1[')

    if lower >= upper:
        raise ValueError(
            'The lower threshold has to be smaller than the upper.'
        )

    lower_index = int(np.round(lower * len(obs)))
    upper_index = int(np.round(upper * len(obs)))
    if lower_index == upper_index or upper_index >= len(obs):
        return np.nan

    # get arrays of sorted (descending) discharges
    obs = _get_fdc(obs)
    sim = _get_fdc(sim)

    # for numerical reasons change 0s to 1e-6. Simulations can still contain negatives, so also reset those.
    sim[sim <= 0] = 1e-6
    obs[obs == 0] = 1e-6

    # calculate fms part by part
    qsm_lower = np.log(sim[lower_index])
    qsm_upper = np.log(sim[upper_index])
    qom_lower = np.log(obs[lower_index])
    qom_upper = np.log(obs[upper_index])

    fms = ((qsm_lower - qsm_upper) - (qom_lower - qom_upper)) / (
        qom_lower - qom_upper + 1e-6
    )

    return fms * 100


def fdc_fhv(obs: DataArray, sim: DataArray, h: float = 0.02) -> float:
    r"""Calculate the peak flow bias of the flow duration curve [#]_

    .. math:: \%\text{BiasFHV} = \frac{\sum_{h=1}^{H}(Q_{s,h} - Q_{o,h})}{\sum_{h=1}^{H}Q_{o,h}} \times 100,

    where :math:`Q_s` are the simulations (here, `sim`), :math:`Q_o` the observations (here, `obs`) and `H` is the upper
    fraction of flows of the FDC (here, `h`).

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.
    h : float, optional
        Fraction of upper flows to consider as peak flows of range ]0,1[, be default 0.02.

    Returns
    -------
    float
        Peak flow bias. Returns NaN if the selected high-flow tail is empty.

    References
    ----------
    .. [#] Yilmaz, K. K., Gupta, H. V., and Wagener, T. ( 2008), A process-based diagnostic approach to model
        evaluation: Application to the NWS distributed hydrologic model, Water Resour. Res., 44, W09417,
        doi:10.1029/2007WR006716.
    """
    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    if len(obs) < 1:
        return np.nan

    if (h <= 0) or (h >= 1):
        raise ValueError(
            'h has to be in range ]0,1[. Consider small values, e.g. 0.02 for 2% peak flows'
        )

    n_high = int(np.round(h * len(obs)))
    if n_high == 0:
        return np.nan

    # get arrays of sorted (descending) discharges
    obs = _get_fdc(obs)
    sim = _get_fdc(sim)

    # subset data to only top h flow values
    obs = obs[:n_high]
    sim = sim[:n_high]

    fhv = np.sum(sim - obs) / np.sum(obs)

    return fhv * 100


def fdc_flv(obs: DataArray, sim: DataArray, l: float = 0.3) -> float:
    r"""Calculate the low flow bias of the flow duration curve [#]_

    .. math::
        \%\text{BiasFLV} = -1 \times \frac{\sum_{l=1}^{L}[\log(Q_{s,l}) - \log(Q_{s,L})] - \sum_{l=1}^{L}[\log(Q_{o,l})
            - \log(Q_{o,L})]}{\sum_{l=1}^{L}[\log(Q_{o,l}) - \log(Q_{o,L})]} \times 100,

    where :math:`Q_s` are the simulations (here, `sim`), :math:`Q_o` the observations (here, `obs`) and `L` is the lower
    fraction of flows of the FDC (here, `l`).

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.
    l : float, optional
        Fraction of lower flows to consider as low flows of range ]0,1[, be default 0.3.

    Returns
    -------
    float
        Low flow bias. Returns NaN if fewer than two valid samples fall in
        the selected low-flow tail.

    References
    ----------
    .. [#] Yilmaz, K. K., Gupta, H. V., and Wagener, T. ( 2008), A process-based diagnostic approach to model
        evaluation: Application to the NWS distributed hydrologic model, Water Resour. Res., 44, W09417,
        doi:10.1029/2007WR006716.
    """
    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    if len(obs) < 1:
        return np.nan

    if (l <= 0) or (l >= 1):
        raise ValueError(
            'l has to be in range ]0,1[. Consider small values, e.g. 0.3 for 30% low flows'
        )

    n_low = int(np.round(l * len(obs)))
    if n_low < 2:
        return np.nan

    # get arrays of sorted (descending) discharges
    obs = _get_fdc(obs)
    sim = _get_fdc(sim)

    # for numerical reasons change 0s to 1e-6. Simulations can still contain negatives, so also reset those.
    sim[sim <= 0] = 1e-6
    obs[obs == 0] = 1e-6

    obs = obs[-n_low:]
    sim = sim[-n_low:]

    # transform values to log scale
    obs = np.log(obs)
    sim = np.log(sim)

    # calculate flv part by part
    qsl = np.sum(sim - sim.min())
    qol = np.sum(obs - obs.min())

    flv = -1 * (qsl - qol) / (qol + 1e-6)

    return flv * 100


def _parse_positive_resolution(resolution: str) -> pd.Timedelta:
    """Parse ``resolution`` as a strictly positive ``pd.Timedelta``."""
    td = pd.to_timedelta(resolution)
    if td <= pd.Timedelta(0):
        raise ValueError(
            f'Resolution must be a positive duration, got {resolution!r}.'
        )
    return td


def _apply_by_multiindex_group(
    obs: DataArray,
    sim: DataArray,
    fn: Callable[..., float],
    *,
    datetime_coord: str | None = None,
    **kwargs,
) -> float:
    """Unstack a MultiIndex pair by its non-datetime group dim and average ``fn``."""
    dim = obs.dims[0]
    levels = list(obs.indexes[dim].names)
    obs_unstacked, sim_unstacked = obs.unstack(dim), sim.unstack(dim)
    dt_dim = datetime_coord or utils.infer_datetime_coord(obs_unstacked)
    group_dims = [lvl for lvl in levels if lvl != dt_dim]
    if len(group_dims) != 1:
        raise ValueError(
            f'Expected a single non-datetime group dimension after '
            f'unstacking {dim!r}, got {group_dims!r}.'
        )
    group_dim = group_dims[0]
    values = []
    for i in range(obs_unstacked.sizes[group_dim]):
        val = fn(
            obs_unstacked.isel({group_dim: i}),
            sim_unstacked.isel({group_dim: i}),
            datetime_coord=datetime_coord,
            **kwargs,
        )
        if np.isfinite(val):
            values.append(val)
    return float(np.mean(values)) if values else np.nan


def mean_peak_timing(
    obs: DataArray,
    sim: DataArray,
    window: int | None = None,
    resolution: str = '1D',
    datetime_coord: str | None = None,
) -> float:
    """Mean difference in peak flow timing.

    Uses scipy.find_peaks to find peaks in the observed time series. Starting with all observed peaks, those with a
    prominence of less than the standard deviation of the observed time series are discarded. Next, the lowest peaks
    are subsequently discarded until all remaining peaks have a distance of at least 100 steps. Finally, the
    corresponding peaks in the simulated time series are searched in a window of size `window` on either side of the
    observed peaks and the absolute time differences between observed and simulated peaks is calculated.
    The final metric is the mean absolute time difference across all peaks. For more details, see Appendix of [#]_

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.
    window : int, optional
        Size of window to consider on each side of the observed peak for finding the simulated peak. That is, the total
        window length to find the peak in the simulations is :math:`2 * \\text{window} + 1` centered at the observed
        peak. The default depends on the temporal resolution, e.g. for a resolution of '1D', a window of 3 is used and
        for a resolution of '1h' the the window size is 12.
    resolution : str, optional
        Temporal resolution of the time series in pandas format, e.g. '1D' for daily and '1h' for hourly.
    datetime_coord : str, optional
        Name of datetime coordinate. Tried to infer automatically if not specified.


    Returns
    -------
    float
        Mean peak time difference.

    References
    ----------
    .. [#] Kratzert, F., Klotz, D., Hochreiter, S., and Nearing, G. S.: A note on leveraging synergy in multiple
        meteorological datasets with deep learning for rainfall-runoff modeling, Hydrol. Earth Syst. Sci. Discuss.,
        https://doi.org/10.5194/hess-2020-221, in review, 2020.
    """
    # verify inputs
    _validate_inputs(obs, sim)

    # Handle pooled MultiIndex arrays (e.g. across lead times) cleanly
    if obs.dims and isinstance(obs.indexes.get(obs.dims[0]), pd.MultiIndex):
        return _apply_by_multiindex_group(
            obs,
            sim,
            mean_peak_timing,
            datetime_coord=datetime_coord,
            window=window,
            resolution=resolution,
        )

    # get time series with only valid observations (scipy's find_peaks doesn't guarantee correctness with NaNs)
    obs, sim = _mask_valid(obs, sim)
    if obs.size == 0:
        return np.nan

    res_td = _parse_positive_resolution(resolution)

    # heuristic to get indices of peaks and their corresponding height.
    peaks, _ = signal.find_peaks(
        obs.values, distance=100, prominence=np.std(obs.values)
    )

    # infer name of datetime index
    if datetime_coord is None:
        datetime_coord = utils.infer_datetime_coord(obs)

    if window is None:
        # infer a reasonable window size
        window = max(int(pd.Timedelta('12h') / res_td), 3)

    # evaluate timing
    timing_errors = []
    for idx in peaks:
        # skip peaks at the start and end of the sequence and peaks around missing observations
        # (NaNs that were removed in obs & sim would result in windows that span too much time).
        if (
            (idx - window < 0)
            or (idx + window >= len(obs))
            or (
                pd.date_range(
                    obs[idx - window][datetime_coord].values,
                    obs[idx + window][datetime_coord].values,
                    freq=resolution,
                ).size
                != 2 * window + 1
            )
        ):
            continue

        # check if the value at idx is a peak (both neighbors must be smaller)
        if (sim[idx] > sim[idx - 1]) and (sim[idx] > sim[idx + 1]):
            peak_sim = sim[idx]
        else:
            # define peak around idx as the max value inside of the window
            values = sim[idx - window : idx + window + 1]
            peak_sim = values[int(np.argmax(values.to_numpy()))]

        # get xarray object of qobs peak, for getting the date and calculating the datetime offset
        peak_obs = obs[idx]

        # calculate the time difference between the peaks
        delta = (
            peak_obs.coords[datetime_coord] - peak_sim.coords[datetime_coord]
        )

        timing_error = np.abs(delta.to_numpy() / res_td)

        timing_errors.append(timing_error)

    return float(np.mean(timing_errors)) if len(timing_errors) > 0 else np.nan


def missed_peaks(
    obs: DataArray,
    sim: DataArray,
    window: int | None = None,
    resolution: str = '1D',
    percentile: float = 80,
    datetime_coord: str | None = None,
) -> float:
    """Fraction of missed peaks.

    Uses scipy.find_peaks to find peaks in the observed and simulated time series above a certain percentile. Counts
    the number of peaks in obs that do not exist in sim within the specified window.

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.
    window : int, optional
        Size of window to consider on each side of the observed peak for finding the simulated peak. That is, the total
        window length to find the peak in the simulations is :math:`2 * \\text{window} + 1` centered at the observed
        peak. The default depends on the temporal resolution, e.g. for a resolution of '1D', a window of 1 is used and
        for a resolution of '1h' the the window size is 12. Note that this is a different default window size than is
        used in the peak-timing metric for '1D'.
    resolution : str, optional
        Temporal resolution of the time series in pandas format, e.g. '1D' for daily and '1h' for hourly.
    percentile: float, optional
        Only consider peaks above this flow percentile (0, 100).
    datetime_coord : str, optional
        Name of datetime coordinate. Tried to infer automatically if not specified.

    Returns
    -------
    float
        Fraction of missed peaks, or NaN if no paired values remain.
    """
    # verify inputs
    _validate_inputs(obs, sim)

    # Handle pooled MultiIndex arrays (e.g. across lead times) cleanly
    if obs.dims and isinstance(obs.indexes.get(obs.dims[0]), pd.MultiIndex):
        return _apply_by_multiindex_group(
            obs,
            sim,
            missed_peaks,
            datetime_coord=datetime_coord,
            window=window,
            resolution=resolution,
            percentile=percentile,
        )

    # get time series with only valid observations (scipy's find_peaks doesn't guarantee correctness with NaNs)
    obs, sim = _mask_valid(obs, sim)

    if obs.size == 0:
        return np.nan

    res_td = _parse_positive_resolution(resolution)

    # minimum height of a peak, as defined by percentile, which can be passed
    min_obs_height = np.percentile(obs.values, percentile)
    min_sim_height = np.percentile(sim.values, percentile)

    # get time indices of peaks in obs and sim.
    peaks_obs_times, _ = signal.find_peaks(
        obs, distance=30, height=min_obs_height
    )
    peaks_sim_times, _ = signal.find_peaks(
        sim, distance=30, height=min_sim_height
    )

    if len(peaks_obs_times) == 0:
        return 0.0

    # infer name of datetime index
    if datetime_coord is None:
        datetime_coord = utils.infer_datetime_coord(obs)

    # infer a reasonable window size
    if window is None:
        window = max(int(pd.Timedelta('12h') / res_td), 1)

    # count missed peaks
    missed_events = 0
    valid_peaks = 0

    for idx in peaks_obs_times:
        # skip peaks at the start and end of the sequence and peaks around missing observations
        # (NaNs that were removed in obs & sim would result in windows that span too much time).
        if (
            (idx - window < 0)
            or (idx + window >= len(obs))
            or (
                pd.date_range(
                    obs[idx - window][datetime_coord].values,
                    obs[idx + window][datetime_coord].values,
                    freq=resolution,
                ).size
                != 2 * window + 1
            )
        ):
            continue

        valid_peaks += 1
        nearby_peak_sim_index = np.where(
            np.abs(peaks_sim_times - idx) <= window
        )[0]
        if len(nearby_peak_sim_index) == 0:
            missed_events += 1

    return missed_events / valid_peaks if valid_peaks > 0 else np.nan


def mean_absolute_percentage_peak_error(
    obs: DataArray,
    sim: DataArray,
    datetime_coord: str | None = None,
) -> float:
    r"""Calculate the mean absolute percentage error (MAPE) for peaks.

    .. math:: \text{MAPE}_\text{peak} = \frac{1}{P}\sum_{p=1}^{P} \left |\frac{Q_{s,p} - Q_{o,p}}{Q_{o,p}} \right | \times 100,

    where :math:`Q_{s,p}` are the simulated peaks (here, `sim`), :math:`Q_{o,p}` the observed peaks (here, `obs`) and
    `P` is the number of peaks.

    Uses scipy.find_peaks to find peaks in the observed time series. The observed peaks indices are used to subset
    observed and simulated flows. Finally, the MAPE metric is calculated as the mean absolute percentage error
    of observed peak flows and corresponding simulated flows.

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.
    datetime_coord : str, optional
        Name of datetime coordinate when unstacking pooled MultiIndex arrays.

    Returns
    -------
    float
        Mean absolute percentage error (MAPE) for peaks.
    """
    # verify inputs
    _validate_inputs(obs, sim)

    # Handle pooled MultiIndex arrays (e.g. across lead times) cleanly so peaks
    # are not detected across lead-time splice boundaries.
    if obs.dims and isinstance(obs.indexes.get(obs.dims[0]), pd.MultiIndex):
        return _apply_by_multiindex_group(
            obs,
            sim,
            mean_absolute_percentage_peak_error,
            datetime_coord=datetime_coord,
        )

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    # return np.nan if there are no valid observed or simulated values
    if obs.size == 0 or sim.size == 0:
        return np.nan

    # heuristic to get indices of peaks and their corresponding height.
    peaks, _ = signal.find_peaks(
        obs.values, distance=100, prominence=np.std(obs.values)
    )

    # check if any peaks exist, otherwise return np.nan
    if peaks.size == 0:
        return np.nan

    # subset data to only non-zero peak values (avoid division by zero)
    obs_peaks = obs[peaks].values
    sim_peaks = sim[peaks].values
    nonzero = obs_peaks != 0
    if not np.any(nonzero):
        return np.nan

    # calculate the mean absolute percentage peak error
    peak_mape = (
        np.sum(np.abs((sim_peaks[nonzero] - obs_peaks[nonzero]) / obs_peaks[nonzero]))
        / np.count_nonzero(nonzero)
        * 100
    )

    return float(peak_mape)


# Keep discovery, explicit selection, and the all-metrics path in sync.
_METRIC_FUNCTIONS: dict[str, Callable[..., float]] = {
    'NSE': nse,
    'MSE': mse,
    'RMSE': rmse,
    'KGE': kge,
    'Alpha-NSE': alpha_nse,
    'Pearson-r': pearsonr,
    'Beta-KGE': beta_kge,
    'Beta-NSE': beta_nse,
    'FHV': fdc_fhv,
    'FMS': fdc_fms,
    'FLV': fdc_flv,
    'Peak-Timing': mean_peak_timing,
    'Missed-Peaks': missed_peaks,
    'Peak-MAPE': mean_absolute_percentage_peak_error,
}
_CANONICAL_METRIC_NAMES: dict[str, str] = {
    name.lower(): name for name in _METRIC_FUNCTIONS
}


def calculate_all_metrics(
    obs: DataArray,
    sim: DataArray,
    resolution: str = '1D',
    datetime_coord: str = None,
) -> dict[str, float]:
    """Calculate all metrics with default values.

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.
    resolution : str, optional
        Temporal resolution of the time series in pandas format, e.g. '1D' for daily and '1h' for hourly.
    datetime_coord : str, optional
        Datetime coordinate in the passed DataArray. Tried to infer automatically if not specified.

    Returns
    -------
    dict[str, float]
        Dictionary with keys corresponding to metric name and values corresponding to metric values.

    Raises
    ------
    AllNaNError
        If all observations or all simulations are NaN.
    """
    return calculate_metrics(
        obs,
        sim,
        get_available_metrics(),
        resolution=resolution,
        datetime_coord=datetime_coord,
    )


def resolve_metric_names(metrics: str | Iterable[str]) -> list[str]:
    """Validate and canonicalize requested metric names in order.

    Parameters
    ----------
    metrics : str | Iterable[str]
        A single metric name (e.g. ``'NSE'`` or ``'all'``) or an iterable of
        metric names. Registered metric names are matched case-insensitively
        and returned in their canonical spelling; the ``'all'`` sentinel is
        case-sensitive.

    Returns
    -------
    list[str]
        Ordered, deduplicated list of canonical metric names.

    Raises
    ------
    TypeError
        If ``metrics`` is not a metric name string or non-mapping iterable of
        strings (excluding ``bytes`` and ``bytearray``).
    RuntimeError
        If any requested metric name is unknown.
    """
    if isinstance(metrics, str):
        requested_list = [metrics]
    elif isinstance(metrics, bytes | bytearray | Mapping) or not isinstance(
        metrics, Iterable
    ):
        raise TypeError(
            'metrics must be a metric name string or an iterable of metric '
            f'names, got {type(metrics).__name__}.'
        )
    else:
        requested_list = list(metrics)

    for item in requested_list:
        if not isinstance(item, str):
            raise TypeError(
                f'Metric names must be strings, got {type(item).__name__}.'
            )

    has_all = False
    resolved: list[str] = []
    seen: set[str] = set()
    for metric in requested_list:
        if metric == 'all':
            has_all = True
            continue
        canonical = _CANONICAL_METRIC_NAMES.get(metric.lower())
        if canonical is None:
            raise RuntimeError(
                f'Unknown metric {metric}. Available metrics: '
                f"{get_available_metrics()} (or 'all')."
            )
        if canonical not in seen:
            seen.add(canonical)
            resolved.append(canonical)

    if has_all:
        return get_available_metrics()
    return resolved


def calculate_metrics(
    obs: DataArray,
    sim: DataArray,
    metrics: str | Iterable[str],
    resolution: str = '1D',
    datetime_coord: str = None,
) -> dict[str, float]:
    """Calculate specific metrics with default values.

    Parameters
    ----------
    obs : DataArray
        Observed time series.
    sim : DataArray
        Simulated time series.
    metrics : str | Iterable[str]
        Metric name (e.g. ``'NSE'`` or ``'all'``) or iterable of metric names.
    resolution : str, optional
        Temporal resolution of the time series in pandas format, e.g. '1D' for daily and '1h' for hourly.
    datetime_coord : str, optional
        Datetime coordinate in the passed DataArray. Tried to infer automatically if not specified.

    Returns
    -------
    dict[str, float]
        Dictionary with keys corresponding to metric name and values corresponding to metric values.

    Raises
    ------
    TypeError
        If ``metrics`` is not a metric name string or iterable of metric names.
    RuntimeError
        If any requested metric name is unknown.
    AllNaNError
        If all observations or all simulations are NaN.
    """
    resolved_metrics = resolve_metric_names(metrics)
    _check_all_nan(obs, sim)

    values = {}
    for name in resolved_metrics:
        function = _METRIC_FUNCTIONS[name]
        if function in (mean_peak_timing, missed_peaks):
            values[name] = function(
                obs, sim, resolution=resolution, datetime_coord=datetime_coord
            )
        elif function is mean_absolute_percentage_peak_error:
            values[name] = function(obs, sim, datetime_coord=datetime_coord)
        else:
            values[name] = function(obs, sim)

    return values


def _check_all_nan(obs: DataArray, sim: DataArray) -> None:
    """Check if all observations or simulations are NaN and raise an exception if this is the case.

    Raises
    ------
    AllNaNError
        If all observations or all simulations are NaN.
    """
    if bool(np.isnan(obs.values).all()):
        raise AllNaNError(
            'All observed values are NaN, thus metrics will be NaN, too.'
        )
    if bool(np.isnan(sim.values).all()):
        raise AllNaNError(
            'All simulated values are NaN, thus metrics will be NaN, too.'
        )
