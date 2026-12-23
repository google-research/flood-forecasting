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

"""Utilities for extracting flood peaks from daily streamflow hydrographs."""

import bisect
import datetime

import numpy as np
import pandas as pd

from openhydronet.return_periods import exceptions

_DAYS_PER_STANDARD_YEAR = 365
_DAYS_PER_LEAP_YEAR = 366
_MONTHS_PER_YEAR = 12
_FEBRUARY_MONTH = 2
_DEFAULT_PEAK_SEPARATION = pd.Timedelta('90D')
_NS_PER_SECOND = 1_000_000_000
_NS_PER_MICROSECOND = 1_000
_SECONDS_PER_DAY = 86_400
_UNIT_TO_NS: dict[str, int] = {
    's': 1_000_000_000,
    'ms': 1_000_000,
    'us': 1_000,
    'ns': 1,
}


def _require_int(value: object, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f'{name} must be an integer, got {value!r}.')
    return int(value)


def validate_hydrograph_series(
    hydrograph_series: pd.Series,
) -> pd.Series:
    """Validate a hydrograph Series and return non-NaN float observations.

    Args:
        hydrograph_series: Time-indexed ``pd.Series`` of non-negative finite
            streamflow values (``NaN`` entries are permitted and dropped in the
            returned Series).

    Returns:
        A float64 ``pd.Series`` containing the non-NaN entries of
        ``hydrograph_series`` with its original ``DatetimeIndex`` preserved.

    Raises:
        TypeError: If ``hydrograph_series`` is not a ``pd.Series``, is not
            indexed by a ``pd.DatetimeIndex``, or holds datetime/timedelta/
            complex values.
        ValueError: If the index contains ``NaT`` timestamps.
        InvalidFlowValueError: If any non-NaN flow value is negative or
            infinite.
    """
    if not isinstance(hydrograph_series, pd.Series):
        raise TypeError(
            'hydrograph_series must be a pandas.Series indexed by a '
            f'pandas.DatetimeIndex; got {type(hydrograph_series).__name__}.'
        )
    if not isinstance(hydrograph_series.index, pd.DatetimeIndex):
        raise TypeError(
            'hydrograph_series must be indexed by a pandas.DatetimeIndex.'
        )
    if hydrograph_series.index.isna().any():
        raise ValueError(
            'hydrograph_series index cannot contain NaT timestamps.'
        )
    dtype = hydrograph_series.dtype
    if (
        pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
    ):
        raise TypeError(
            'hydrograph_series values must be real numeric flows; '
            f'got dtype {dtype}.'
        )
    valid = hydrograph_series.dropna().astype(float)
    valid_vals = valid.to_numpy(dtype=float)
    if np.any(~np.isfinite(valid_vals)) or np.any(valid_vals < 0.0):
        raise exceptions.InvalidFlowValueError(
            'hydrograph_series cannot contain negative or infinite flow values.'
        )
    return valid


def _days_in_hydro_year(year: int, water_year_start_month: int) -> int:
    """Return the exact number of calendar days (365 or 366) in ``year``."""
    feb_year = year - 1 if water_year_start_month == _FEBRUARY_MONTH else year
    is_leap = (feb_year % 4 == 0) and (
        feb_year % 100 != 0 or feb_year % 400 == 0
    )
    return _DAYS_PER_LEAP_YEAR if is_leap else _DAYS_PER_STANDARD_YEAR


def extract_annual_maximums_with_dates(
    hydrograph_series: pd.Series,
    max_missing_days_in_year: int = 100,
    water_year_start_month: int = 1,
) -> tuple[pd.Series, pd.Series]:
    """Extract annual peak flows indexed by year and their peak timestamps.

    Args:
        hydrograph_series: Time-indexed ``pd.Series`` of streamflow values.
        max_missing_days_in_year: Maximum missing/NaN calendar days allowed in
            a year before exclusion (``0..364``).
        water_year_start_month: Starting month (``1..12``) of the hydrological
            year (``1`` for Jan-Dec calendar year; ``10`` for Oct-Sep USGS
            water year labeled by ending calendar year).

    Returns:
        Tuple ``(peaks, peak_dates)`` of two ``pd.Series`` indexed by integer
        year, holding the annual maximum discharge and its timestamp.

    Raises:
        TypeError: If ``hydrograph_series`` is not a real numeric ``pd.Series``
            indexed by a ``pd.DatetimeIndex``.
        ValueError: If ``max_missing_days_in_year`` or
            ``water_year_start_month`` is out of range or non-integer, or the
            index contains ``NaT``.
        InvalidFlowValueError: If ``hydrograph_series`` contains negative or
            infinite values.
    """
    valid = validate_hydrograph_series(hydrograph_series)
    max_missing = _require_int(
        max_missing_days_in_year, 'max_missing_days_in_year'
    )
    start_month = _require_int(water_year_start_month, 'water_year_start_month')
    if not (0 <= max_missing < _DAYS_PER_STANDARD_YEAR):
        raise ValueError(
            'max_missing_days_in_year must be in '
            f'0..{_DAYS_PER_STANDARD_YEAR - 1}, got {max_missing}.'
        )
    if not (1 <= start_month <= _MONTHS_PER_YEAR):
        raise ValueError(
            f'water_year_start_month must be in 1..{_MONTHS_PER_YEAR}, got '
            f'{start_month}.'
        )

    dt_index = pd.DatetimeIndex(valid.index)
    if start_month == 1:
        year_labels = dt_index.year
    else:
        year_labels = np.where(
            dt_index.month >= start_month,
            dt_index.year + 1,
            dt_index.year,
        )

    years: list[int] = []
    peaks: list[float] = []
    peak_dates: list[pd.Timestamp] = []
    for year_key, group in valid.groupby(year_labels):
        year = int(year_key)
        days_in_year = _days_in_hydro_year(year, start_month)
        # Strip timezone before normalize() so timezones with midnight DST
        # transitions (e.g. America/Sao_Paulo, America/Santiago) never raise
        # NonExistentTimeError or AmbiguousTimeError.
        group_index = pd.DatetimeIndex(group.index)
        n_valid_days = int(group_index.tz_localize(None).normalize().nunique())
        if days_in_year - n_valid_days <= max_missing:
            pos = int(np.argmax(group.to_numpy()))
            years.append(year)
            peaks.append(float(group.iloc[pos]))
            peak_dates.append(pd.Timestamp(group_index[pos]))

    year_index = pd.Index(years, dtype=int)
    return (
        pd.Series(peaks, index=year_index, dtype=float),
        pd.Series(
            peak_dates, index=year_index, dtype=hydrograph_series.index.dtype
        ),
    )


def extract_annual_maximums(
    hydrograph_series: pd.Series,
    max_missing_days_in_year: int = 100,
    water_year_start_month: int = 1,
) -> pd.Series:
    """Extract the Annual Maximum Series (AMS) from a daily hydrograph.

    Args:
        hydrograph_series: Time-indexed ``pd.Series`` of streamflow values.
        max_missing_days_in_year: Maximum number of missing (or NaN) calendar
            days permitted in a year before that year is excluded. Evaluated
            against the exact year length (365 or 366 days) using distinct
            valid calendar days.
        water_year_start_month: Starting month (1-12) of the hydrological year.
            Defaults to ``1`` (calendar year Jan 1 - Dec 31). Set to ``10`` for
            the standard USGS water year (Oct 1 - Sep 30, labeled by ending
            calendar year).

    Returns:
        A ``pd.Series`` of annual maximum peak flows indexed by integer year.

    Raises:
        TypeError: If ``hydrograph_series`` is not a ``pd.Series`` indexed by a
            ``pd.DatetimeIndex``.
        ValueError: If ``water_year_start_month`` is not in ``1..12``,
            ``max_missing_days_in_year`` is not in ``0..364``, or the index
            contains ``NaT``.
        InvalidFlowValueError: If ``hydrograph_series`` contains negative or
            infinite values.
    """
    peaks, _ = extract_annual_maximums_with_dates(
        hydrograph_series=hydrograph_series,
        max_missing_days_in_year=max_missing_days_in_year,
        water_year_start_month=water_year_start_month,
    )
    return peaks


def _validate_peak_separation(
    min_peak_separation: pd.Timedelta | datetime.timedelta,
) -> int:
    """Validate positive finite separation and return exact integer ns."""
    if pd.isna(min_peak_separation):
        raise ValueError(
            'min_peak_separation must be a finite Timedelta > 0, got '
            f'{min_peak_separation}.'
        )
    if not isinstance(
        min_peak_separation,
        (pd.Timedelta, datetime.timedelta, np.timedelta64, str),
    ):
        raise TypeError(
            'min_peak_separation must be a pandas.Timedelta or '
            'datetime.timedelta (not a bare number); got '
            f'{type(min_peak_separation).__name__}.'
        )
    if isinstance(min_peak_separation, datetime.timedelta) and not isinstance(
        min_peak_separation, pd.Timedelta
    ):
        sep_ns = (
            (
                min_peak_separation.days * _SECONDS_PER_DAY
                + min_peak_separation.seconds
            )
            * _NS_PER_SECOND
            + min_peak_separation.microseconds * _NS_PER_MICROSECOND
        )
    else:
        sep = pd.Timedelta(min_peak_separation)
        if pd.isna(sep):
            raise ValueError(
                'min_peak_separation must be a finite Timedelta > 0, got '
                f'{min_peak_separation}.'
            )
        sep_ns = (
            (int(sep.days) * _SECONDS_PER_DAY + int(sep.seconds))
            * _NS_PER_SECOND
            + int(sep.microseconds) * _NS_PER_MICROSECOND
            + int(sep.nanoseconds)
        )
    if sep_ns <= 0:
        raise ValueError(
            'min_peak_separation must be a finite Timedelta > 0, got '
            f'{min_peak_separation}.'
        )
    return sep_ns


def _extract_separated_peaks(
    valid: pd.Series,
    sep_ns: int,
    *,
    threshold: float = -np.inf,
    max_peaks: int | None = None,
) -> pd.Series:
    """Select independent peaks in chronological order separated by gap."""
    dt_index = pd.DatetimeIndex(valid.index)
    if valid.empty:
        return pd.Series([], index=dt_index[:0], dtype=float)

    vals = valid.to_numpy(dtype=float)
    # Use native-unit int64 ticks scaled to exact Python-int nanoseconds so
    # non-ns indices outside 1677-2262 and huge timedeltas never overflow.
    unit_scale = _UNIT_TO_NS.get(dt_index.unit)
    if unit_scale is None:
        raw_ticks = dt_index.as_unit('ns').asi8
        unit_scale = 1
    else:
        raw_ticks = dt_index.asi8
    order = np.lexsort((raw_ticks, -vals))

    accepted_ns: list[int] = []
    peak_indices: list[int] = []
    for idx in order:
        val = float(vals[idx])
        if val <= threshold:
            break
        t_ns = int(raw_ticks[idx]) * unit_scale
        pos = bisect.bisect_left(accepted_ns, t_ns)
        if pos > 0 and (t_ns - accepted_ns[pos - 1]) < sep_ns:
            continue
        if pos < len(accepted_ns) and (accepted_ns[pos] - t_ns) < sep_ns:
            continue
        accepted_ns.insert(pos, t_ns)
        peak_indices.append(int(idx))
        if max_peaks is not None and len(peak_indices) >= max_peaks:
            break

    peak_indices.sort()
    peak_idx = np.asarray(peak_indices, dtype=np.intp)
    return pd.Series(
        vals[peak_idx],
        index=dt_index[peak_idx],
        dtype=float,
    )


def extract_peaks_by_separation_and_threshold(
    hydrograph_series: pd.Series,
    min_peak_separation: pd.Timedelta
    | datetime.timedelta = _DEFAULT_PEAK_SEPARATION,
    min_peak_quantile: float = 0.9,
) -> pd.Series:
    """Extract Peaks-Over-Threshold (POT) separated by a minimum time window.

    Note:
        ``ReturnPeriodCalculator`` expects an Annual Maximum Series (one peak
        per year from ``extract_annual_maximums``), not a POT series.

    Args:
        hydrograph_series: Time-indexed ``pd.Series`` of streamflow values.
        min_peak_separation: Minimum time separation required between any two
            extracted peaks (peaks separated by at least ``min_peak_separation``
            are both retained). Must be a ``pd.Timedelta`` or
            ``datetime.timedelta`` (not a bare integer).
        min_peak_quantile: Quantile in ``(0, 1)`` used to set the minimum peak
            discharge threshold.

    Returns:
        A chronologically sorted ``pd.Series`` of independent flood peaks
        indexed by timestamp.

    Raises:
        TypeError: If ``hydrograph_series`` is not a real numeric ``pd.Series``
            indexed by a ``pd.DatetimeIndex``, or ``min_peak_separation`` is
            not a timedelta.
        ValueError: If ``min_peak_separation`` is non-positive or ``NaT``, or
            ``min_peak_quantile`` is not in ``(0, 1)``.
        InvalidFlowValueError: If ``hydrograph_series`` contains negative or
            infinite values.
    """
    valid = validate_hydrograph_series(hydrograph_series)
    sep_ns = _validate_peak_separation(min_peak_separation)
    if not np.isfinite(min_peak_quantile) or not (
        0.0 < min_peak_quantile < 1.0
    ):
        raise ValueError(
            f'min_peak_quantile must be in (0, 1), got {min_peak_quantile}.'
        )
    threshold = (
        float(valid.quantile(min_peak_quantile)) if not valid.empty else np.inf
    )
    return _extract_separated_peaks(
        valid,
        sep_ns=sep_ns,
        threshold=threshold,
    )


def extract_n_highest_peaks(
    hydrograph_series: pd.Series,
    num_peaks: int,
    min_peak_separation: pd.Timedelta
    | datetime.timedelta = _DEFAULT_PEAK_SEPARATION,
) -> pd.Series:
    """Extract the ``num_peaks`` largest independent flood peaks.

    Note:
        ``ReturnPeriodCalculator`` expects an Annual Maximum Series (one peak
        per year from ``extract_annual_maximums``), not a POT/top-N series.

    Args:
        hydrograph_series: Time-indexed ``pd.Series`` of streamflow values.
        num_peaks: Maximum number of independent peaks to extract (``>= 1``).
        min_peak_separation: Minimum time separation required between any two
            extracted peaks. Must be a ``pd.Timedelta`` or
            ``datetime.timedelta`` (not a bare integer).

    Returns:
        A chronologically sorted ``pd.Series`` of up to ``num_peaks``
        independent flood peaks indexed by timestamp.

    Raises:
        TypeError: If ``hydrograph_series`` is not a real numeric ``pd.Series``
            indexed by a ``pd.DatetimeIndex``, or ``min_peak_separation`` is
            not a timedelta.
        ValueError: If ``num_peaks`` is not an integer ``>= 1`` or
            ``min_peak_separation`` is non-positive or ``NaT``.
        InvalidFlowValueError: If ``hydrograph_series`` contains negative or
            infinite values.
    """
    valid = validate_hydrograph_series(hydrograph_series)
    n_peaks = _require_int(num_peaks, 'num_peaks')
    if n_peaks < 1:
        raise ValueError(f'num_peaks must be >= 1, got {n_peaks}.')
    sep_ns = _validate_peak_separation(min_peak_separation)
    return _extract_separated_peaks(
        valid,
        sep_ns=sep_ns,
        max_peaks=n_peaks,
    )
