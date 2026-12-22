# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared meteorological and hydrological climate utility functions.

Implements:
- FAO-56 Penman-Monteith potential evapotranspiration (Allen et al., 1998)
- Knoben et al. (2018) annual moisture index and seasonality index
- Addor et al. (2017) Caravan climate indices and precipitation extremes
- Meteorological depth, pressure, and temperature unit normalizers
"""

from __future__ import annotations

import logging
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)

_MONTHS_PER_YEAR = 12
_HIGH_PREC_FACTOR = 5.0
_LOW_PREC_THRESH_MM = 1.0
_KELVIN_OFFSET = 273.15
_KELVIN_AUTO_THRESHOLD = 150.0
_PA_AUTO_THRESHOLD = 2000.0
_HPA_AUTO_THRESHOLD = 200.0
_PA_TO_KPA_DIVISOR = 1000.0
_HPA_TO_KPA_DIVISOR = 10.0

_CARAVAN_CLIMATE_KEYS: tuple[str, ...] = (
    'p_mean', 'pet_mean', 'pet_mean_FAO_PM', 'aridity', 'aridity_FAO_PM',
    'moisture_index', 'moisture_index_FAO_PM', 'seasonality',
    'seasonality_FAO_PM', 'pet_mean_ERA5_LAND', 'aridity_ERA5_LAND',
    'moisture_index_ERA5_LAND', 'seasonality_ERA5_LAND', 'frac_snow',
    'high_prec_freq', 'high_prec_dur', 'low_prec_freq', 'low_prec_dur'
)  # fmt: skip

_RADIATION_UNIT_SCALES: MappingProxyType[str, float] = MappingProxyType(
    {
        **dict.fromkeys(
            ('w/m^2', 'w m-2', 'w m**-2', 'w/m2', 'w m^-2'), 86400.0 / 1e6
        ),
        **dict.fromkeys(
            ('j/m^2', 'j m-2', 'j m**-2', 'j/m2', 'j/m^2/day', 'j/m2/day',
             'j m-2 d-1', 'j m**-2 d**-1'), 1.0 / 1e6
        ),
        **dict.fromkeys(
            ('j/m^2/h', 'j/m^2/hr', 'j/m2/h', 'j/m2/hr',
             'j m-2 h-1', 'j m**-2 h**-1'), 24.0 / 1e6
        ),
        **dict.fromkeys(
            ('mj/m^2/day', 'mj/m2/day', 'mj/m^2/d', 'mj/m2/d', 'mj/m^2',
             'mj/m2', 'mj m-2 d-1', 'mj m**-2 d**-1'), 1.0
        ),
    }
)  # fmt: skip

_DEPTH_UNIT_SCALES: MappingProxyType[str, float] = MappingProxyType(
    {
        **dict.fromkeys(
            ('m', 'meter', 'meters', 'metre', 'metres',
             'm of water equivalent', 'm/day', 'm d-1', 'm d**-1'), 1000.0
        ),
        **dict.fromkeys(
            ('mm', 'mm/day', 'mm d-1', 'mm d**-1', 'millimeter', 'millimeters',
             'millimetre', 'millimetres', 'kg m-2', 'kg m**-2', 'kg/m2/day'),
            1.0,
        ),
    }
)  # fmt: skip

_TEMP_UNIT_OFFSETS: MappingProxyType[str, float] = MappingProxyType(
    {
        **dict.fromkeys(
            ('k', 'kelvin', 'kelvins', 'degk', 'degrees_kelvin'),
            -_KELVIN_OFFSET,
        ),
        **dict.fromkeys(
            ('c', 'degc', '°c', 'celsius', 'degrees_celsius',
             'degree_celsius'), 0.0
        ),
    }
)  # fmt: skip

_PRESSURE_UNIT_DIVISORS: MappingProxyType[str, float] = MappingProxyType(
    {
        **dict.fromkeys(
            ('pa', 'pascal', 'pascals', 'n m-2', 'n m**-2', 'n/m^2', 'n/m2'),
            _PA_TO_KPA_DIVISOR,
        ),
        **dict.fromkeys(
            ('hpa', 'hectopascal', 'hectopascals', 'mbar', 'millibar',
             'millibars'), _HPA_TO_KPA_DIVISOR
        ),
        **dict.fromkeys(('kpa', 'kilopascal', 'kilopascals'), 1.0),
    }
)  # fmt: skip


def _lookup_unit_factor(
    units: str,
    table: Mapping[str, float],
    *,
    label: str,
    expected: str,
) -> float:
    """Validate and look up a unit conversion factor in ``table``."""
    if not isinstance(units, str):
        raise TypeError(
            f'units for {label} must be a str, got {type(units).__name__}.'
        )
    if (factor := table.get(units.strip().lower())) is None:
        raise ValueError(
            f'Unsupported units {units!r} for {label}; expected {expected}.'
        )
    return factor


def calculate_fao_pm_pet(  # noqa: PLR0913, PLR0917 - FAO-56 Penman-Monteith inputs
    surface_pressure_kpa: pd.Series | np.ndarray,
    temperature_2m_c: pd.Series | np.ndarray,
    dewpoint_temperature_2m_c: pd.Series | np.ndarray,
    u_component_of_wind_10m: pd.Series | np.ndarray,
    v_component_of_wind_10m: pd.Series | np.ndarray,
    surface_net_solar_radiation_mean: pd.Series | np.ndarray,
    surface_net_thermal_radiation_mean: pd.Series | np.ndarray,
    radiation_units: str = 'W/m^2',
) -> pd.Series | np.ndarray:
    """Calculate daily FAO-56 Penman-Monteith potential evapotranspiration.

    Matches ``get_fao_pm_pet`` in ``kratzert/Caravan`` (``code/pet.py``),
    derived from Singer et al. (2021) and Allen et al. (1998).

    Args:
      surface_pressure_kpa: Daily mean surface pressure in kPa.
      temperature_2m_c: Daily mean 2m air temperature in degrees Celsius.
      dewpoint_temperature_2m_c: Daily mean 2m dewpoint temperature in degC.
      u_component_of_wind_10m: Daily mean 10m eastward wind in m/s.
      v_component_of_wind_10m: Daily mean 10m northward wind in m/s.
      surface_net_solar_radiation_mean: Daily mean surface net solar radiation
        (downward positive; default W/m^2).
      surface_net_thermal_radiation_mean: Daily mean surface net thermal
        radiation using the ECMWF downward-positive sign convention (typically
        negative for net longwave cooling, summed directly with net solar
        radiation; default W/m^2).
      radiation_units: Input radiation units ('W/m^2', 'J/m^2/day', 'J/m^2/hr',
        or 'MJ/m^2/day').

    Returns:
      Daily PET in mm/day (``pd.Series`` if ``temperature_2m_c`` is a
      ``pd.Series``, otherwise ``np.ndarray``).
    """
    rad_scale = _lookup_unit_factor(
        radiation_units,
        _RADIATION_UNIT_SCALES,
        label='radiation_units',
        expected="'W/m^2', 'J/m^2/day', 'J/m^2/hr', or 'MJ/m^2/day'",
    )

    wind2m = (
        np.sqrt(u_component_of_wind_10m**2 + v_component_of_wind_10m**2)
        * 4.87
        / np.log(67.8 * 10.0 - 5.42)
    )
    net_rad_mj = (
        surface_net_solar_radiation_mean + surface_net_thermal_radiation_mean
    ) * rad_scale

    psychometric = 1.013e-3 * surface_pressure_kpa / (0.622 * 2.45)
    svp = 0.6108 * np.exp(
        (17.27 * temperature_2m_c) / (temperature_2m_c + 237.3)
    )
    delta = 4098.0 * svp / (temperature_2m_c + 237.3) ** 2
    avp = 0.6108 * np.exp(
        (17.27 * dewpoint_temperature_2m_c)
        / (dewpoint_temperature_2m_c + 237.3)
    )
    numer = 0.408 * delta * net_rad_mj + psychometric * (
        900.0 / (temperature_2m_c + 273.0)
    ) * wind2m * (svp - avp)
    denom = delta + psychometric * (1.0 + 0.34 * wind2m)
    et0 = np.clip(numer / denom, 0.0, None)
    if isinstance(temperature_2m_c, pd.Series):
        return pd.Series(et0, index=temperature_2m_c.index)
    return np.asarray(et0)


def _knoben_monthly_mi(m_p: np.ndarray, m_e: np.ndarray) -> np.ndarray:
    """Compute monthly Knoben moisture index in [-1, 1] from monthly means."""
    valid = np.isfinite(m_p) & np.isfinite(m_e)
    p_pos = np.where(valid, np.maximum(m_p, 0.0), np.nan)
    e_pos = np.where(valid, np.maximum(m_e, 0.0), np.nan)
    mi = np.full(m_p.shape, np.nan, dtype=np.float64)
    p_gt_e = valid & (p_pos > e_pos)
    p_lt_e = valid & (p_pos < e_pos)
    ratio_ep = np.zeros_like(e_pos)
    np.divide(e_pos, p_pos, out=ratio_ep, where=p_gt_e)
    ratio_pe = np.zeros_like(p_pos)
    np.divide(p_pos, e_pos, out=ratio_pe, where=p_lt_e)
    mi = np.where(p_gt_e, 1.0 - ratio_ep, mi)
    mi = np.where(p_lt_e, ratio_pe - 1.0, mi)
    return np.where(valid & (p_pos == e_pos), 0.0, mi)


def calculate_knoben_moisture_and_seasonality(
    precipitation: pd.Series,
    pet: pd.Series,
) -> tuple[float, float]:
    """Compute Knoben et al. (2018) annual moisture and seasonality indices."""
    if precipitation.empty or pet.empty:
        return float('nan'), float('nan')
    aligned_p, aligned_pet = (
        precipitation.groupby(precipitation.index.month)
        .mean()
        .align(pet.groupby(pet.index.month).mean(), join='outer')
    )
    m_p = aligned_p.to_numpy(dtype=np.float64)
    m_e = aligned_pet.to_numpy(dtype=np.float64)
    if m_p.size == 0 or not np.all(np.isfinite(m_p) & np.isfinite(m_e)):
        return float('nan'), float('nan')
    monthly_mi = _knoben_monthly_mi(m_p, m_e)
    if not np.all(np.isfinite(monthly_mi)):
        return float('nan'), float('nan')
    return float(np.mean(monthly_mi)), float(
        np.max(monthly_mi) - np.min(monthly_mi)
    )


def _safe_nanmean_axis0(arr: np.ndarray) -> np.ndarray:
    """Compute column-wise mean over finite entries without RuntimeWarnings."""
    finite = np.isfinite(arr)
    counts = np.sum(finite, axis=0)
    totals = np.sum(np.where(finite, arr, 0.0), axis=0)
    out = np.full(arr.shape[1], np.nan, dtype=np.float64)
    np.divide(totals, counts, out=out, where=counts > 0)
    return out


def _safe_divide_positive_denom(
    numer: np.ndarray, denom: np.ndarray
) -> np.ndarray:
    """Divide ``numer / denom`` where both are finite and ``denom > 0``."""
    valid = np.isfinite(numer) & np.isfinite(denom) & (denom > 0.0)
    out = np.full(numer.shape, np.nan, dtype=np.float64)
    np.divide(numer, denom, out=out, where=valid)
    return out


def _spell_stats(
    mask_2d: np.ndarray, n_valid_1d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute event frequency and mean consecutive spell duration per basin."""
    n_cols = mask_2d.shape[1]
    has_valid = n_valid_1d > 0
    total_true = np.sum(mask_2d, axis=0, dtype=np.float64)
    freq = np.full(n_cols, np.nan, dtype=np.float64)
    np.divide(total_true, n_valid_1d, out=freq, where=has_valid)
    starts = mask_2d.copy()
    starts[1:] &= ~mask_2d[:-1]
    n_runs = np.sum(starts, axis=0, dtype=np.float64)
    dur = np.where(has_valid, 0.0, np.nan)
    np.divide(total_true, n_runs, out=dur, where=has_valid & (n_runs > 0))
    return freq, dur


def _knoben_2d(
    m_p: np.ndarray, m_e: np.ndarray, present_months: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized Knoben moisture index and seasonality."""
    n_basins = m_p.shape[1]
    mi_m = _knoben_monthly_mi(m_p, m_e)
    mi_finite = np.isfinite(mi_m)
    all_valid = np.any(mi_finite, axis=0) & np.all(
        mi_finite | ~present_months[:, None], axis=0
    )
    mi = np.full(n_basins, np.nan, dtype=np.float64)
    seas = np.full(n_basins, np.nan, dtype=np.float64)
    if np.any(all_valid):
        sub = mi_m[present_months][:, all_valid]
        mi[all_valid] = np.mean(sub, axis=0)
        seas[all_valid] = np.max(sub, axis=0) - np.min(sub, axis=0)
    return mi, seas


def _monthly_means_2d(
    arr: np.ndarray, months: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (12, N) monthly means and boolean mask of present months."""
    out = np.full((_MONTHS_PER_YEAR, arr.shape[1]), np.nan, dtype=np.float64)
    present = np.zeros(_MONTHS_PER_YEAR, dtype=bool)
    for month in range(1, _MONTHS_PER_YEAR + 1):
        if np.any(idx := months == month):
            present[month - 1] = True
            out[month - 1] = _safe_nanmean_axis0(arr[idx])
    return out, present


def _pet_group_metrics_2d(
    pet_b: np.ndarray | None,
    months: np.ndarray,
    p_mean: np.ndarray,
    m_prcp: np.ndarray,
    present_months: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (pet_mean, aridity, moisture_index, seasonality) for one PET."""
    if pet_b is None:
        nan_1d = np.full(p_mean.shape[0], np.nan, dtype=np.float64)
        return nan_1d, nan_1d.copy(), nan_1d.copy(), nan_1d.copy()
    pet_mean = _safe_nanmean_axis0(pet_b)
    aridity = _safe_divide_positive_denom(pet_mean, p_mean)
    m_pet, _ = _monthly_means_2d(pet_b, months)
    mi, seas = _knoben_2d(m_prcp, m_pet, present_months)
    return pet_mean, aridity, mi, seas


def compute_caravan_climate_metrics_2d(  # noqa: PLR0913  # Vectorized multi-variable climate API
    dates: pd.DatetimeIndex,
    precip: np.ndarray,
    temp: np.ndarray,
    pet_era5: np.ndarray | None = None,
    pet_fao: np.ndarray | None = None,
    *,
    baseline_years: tuple[int, int] | None = None,
    round_decimals: int = 4,
) -> dict[str, np.ndarray]:
    """Compute all 18 Caravan climate indices vectorized over ``(T, N)`` arrays.

    Uses independent validity masks per variable group and propagates ``NaN``
    for missing required inputs. Keeps raw unclipped ``pet_era5`` for
    ``pet_mean_ERA5_LAND`` and ``aridity_ERA5_LAND`` while clamping monthly
    precipitation and PET to >= 0 for Knoben indices.
    """
    prcp_arr = np.asarray(precip, dtype=np.float64)
    temp_arr = np.asarray(temp, dtype=np.float64)
    n_basins = prcp_arr.shape[1]
    mask_yr = (
        (dates.year >= baseline_years[0]) & (dates.year <= baseline_years[1])
        if baseline_years is not None
        else np.ones(len(dates), dtype=bool)
    )
    if not np.any(mask_yr):
        return {
            k: np.full(n_basins, np.nan, dtype=np.float64)
            for k in _CARAVAN_CLIMATE_KEYS
        }

    prcp_b, temp_b = prcp_arr[mask_yr], temp_arr[mask_yr]
    months = dates[mask_yr].month.to_numpy()
    p_mean = _safe_nanmean_axis0(prcp_b)
    m_prcp, present_months = _monthly_means_2d(prcp_b, months)
    m_temp, _ = _monthly_means_2d(temp_b, months)

    pet_e5_b = (
        np.asarray(pet_era5, dtype=np.float64)[mask_yr]
        if pet_era5 is not None
        else None
    )
    pet_fao_b = (
        np.asarray(pet_fao, dtype=np.float64)[mask_yr]
        if pet_fao is not None
        else None
    )
    pet_mean_era5, aridity_era5, mi_era5, seas_era5 = _pet_group_metrics_2d(
        pet_e5_b, months, p_mean, m_prcp, present_months
    )
    pet_mean_fao, aridity_fao, mi_fao, seas_fao = _pet_group_metrics_2d(
        pet_fao_b, months, p_mean, m_prcp, present_months
    )

    snow_valid = np.isfinite(m_prcp) & np.isfinite(m_temp)
    snow_all_valid = np.any(snow_valid, axis=0) & np.all(
        snow_valid | ~present_months[:, None], axis=0
    )
    present_snow = present_months[:, None] & snow_valid
    tot_mp = np.sum(np.where(present_snow, m_prcp, 0.0), axis=0)
    snow_mp = np.sum(
        np.where(present_snow & (m_temp < 0.0), m_prcp, 0.0), axis=0
    )
    frac_snow = np.where(
        snow_all_valid, _safe_divide_positive_denom(snow_mp, tot_mp), np.nan
    )

    p_finite = np.isfinite(prcp_b)
    n_valid_p = np.sum(p_finite, axis=0)
    high_cond = (
        p_finite
        & (p_mean[None, :] > 0.0)
        & (prcp_b >= _HIGH_PREC_FACTOR * p_mean[None, :])
    )
    high_freq, high_dur = _spell_stats(high_cond, n_valid_p)
    low_freq, low_dur = _spell_stats(
        p_finite & (prcp_b < _LOW_PREC_THRESH_MM), n_valid_p
    )

    raw_metrics: dict[str, np.ndarray] = {
        'p_mean': p_mean,
        'pet_mean': pet_mean_fao,
        'pet_mean_FAO_PM': pet_mean_fao,
        'aridity': aridity_fao,
        'aridity_FAO_PM': aridity_fao,
        'moisture_index': mi_fao,
        'moisture_index_FAO_PM': mi_fao,
        'seasonality': seas_fao,
        'seasonality_FAO_PM': seas_fao,
        'pet_mean_ERA5_LAND': pet_mean_era5,
        'aridity_ERA5_LAND': aridity_era5,
        'moisture_index_ERA5_LAND': mi_era5,
        'seasonality_ERA5_LAND': seas_era5,
        'frac_snow': frac_snow,
        'high_prec_freq': high_freq,
        'high_prec_dur': high_dur,
        'low_prec_freq': low_freq,
        'low_prec_dur': low_dur,
    }
    return {
        k: np.where(np.isfinite(arr), np.round(arr, round_decimals), np.nan)
        for k, arr in raw_metrics.items()
    }


def compute_caravan_climate_metrics(
    precipitation: pd.Series,
    temperature: pd.Series,
    pet_era5: pd.Series | None = None,
    pet_fao: pd.Series | None = None,
) -> dict[str, float]:
    """Compute Caravan climate indices for a single basin's daily series."""
    if pet_era5 is None:
        logger.warning(
            'ERA5-Land potential evaporation series is missing; '
            'setting *_ERA5_LAND climate attributes to NaN.'
        )
    if pet_fao is None:
        logger.warning(
            'FAO-56 Penman-Monteith PET series is missing; '
            'setting unsuffixed and *_FAO_PM climate attributes to NaN.'
        )

    present = [
        s
        for s in (precipitation, temperature, pet_era5, pet_fao)
        if s is not None
    ]
    base_idx = precipitation.index
    same_idx = all(s.index.equals(base_idx) for s in present[1:])
    if same_idx:
        aligned_idx = pd.DatetimeIndex(base_idx)
    else:
        union_idx = base_idx
        for s in present[1:]:
            union_idx = union_idx.union(s.index)
        aligned_idx = pd.DatetimeIndex(union_idx)

    def _to_col(series: pd.Series) -> np.ndarray:
        aligned = series if same_idx else series.reindex(aligned_idx)
        return aligned.to_numpy(dtype=np.float64)[:, None]

    metrics_2d = compute_caravan_climate_metrics_2d(
        aligned_idx,
        _to_col(precipitation),
        _to_col(temperature),
        pet_era5=_to_col(pet_era5) if pet_era5 is not None else None,
        pet_fao=_to_col(pet_fao) if pet_fao is not None else None,
    )
    return {k: float(v[0]) for k, v in metrics_2d.items()}


def depth_to_mm(
    series: np.ndarray, units: str | None, var_name: str
) -> np.ndarray:
    """Convert a precipitation or PET series to mm/day using declared units."""
    if units is None:
        return series
    scale = _lookup_unit_factor(
        units,
        _DEPTH_UNIT_SCALES,
        label=f'climate variable {var_name!r}',
        expected='mm or m',
    )
    return series if scale == 1.0 else series * scale


def temp_to_celsius(
    series: np.ndarray, units: str | None, var_name: str
) -> np.ndarray:
    """Convert a temperature series to degrees Celsius using declared units."""
    if units is None:
        arr = np.asarray(series, dtype=float)
        valid = arr[np.isfinite(arr)]
        if valid.size > 0 and float(np.mean(valid)) > _KELVIN_AUTO_THRESHOLD:
            return series - _KELVIN_OFFSET
        return series
    offset = _lookup_unit_factor(
        units,
        _TEMP_UNIT_OFFSETS,
        label=f'temperature variable {var_name!r}',
        expected='K or degC',
    )
    return series if offset == 0.0 else series + offset


def pressure_to_kpa(
    series: np.ndarray, units: str | None, var_name: str
) -> np.ndarray:
    """Convert a surface pressure series to kilopascals (kPa)."""
    if units is None:
        arr = np.asarray(series, dtype=float)
        valid = arr[np.isfinite(arr)]
        if valid.size > 0:
            mean_val = float(np.mean(valid))
            if mean_val > _PA_AUTO_THRESHOLD:
                return series / _PA_TO_KPA_DIVISOR
            if mean_val > _HPA_AUTO_THRESHOLD:
                return series / _HPA_TO_KPA_DIVISOR
        return series
    divisor = _lookup_unit_factor(
        units,
        _PRESSURE_UNIT_DIVISORS,
        label=f'pressure variable {var_name!r}',
        expected='Pa, hPa, or kPa',
    )
    return series if divisor == 1.0 else series / divisor


def normalize_era5_pet_sign(
    series: pd.Series | np.ndarray,
) -> pd.Series | np.ndarray:
    """Normalize ERA5-Land PET sign to upward-positive following Caravan.

    In raw ECMWF ERA5-Land, upward evaporative flux has negative mean, which
    Caravan converts to upward-positive by negating the series without taking
    element-wise ``abs()`` (preserving small negative winter condensation).
    """
    arr = np.asarray(series, dtype=float)
    valid = arr[np.isfinite(arr)]
    if valid.size > 0 and float(np.mean(valid)) < 0.0:
        return -series
    return series
