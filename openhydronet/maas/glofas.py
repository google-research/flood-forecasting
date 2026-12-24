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

"""Copernicus GloFAS v4 Open-Meteo/CDS/Zarr extractor and grid snapper."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from openhydronet.maas._io import (
    open_archive_dataset,
    records_from_archive_arrays,
    select_archive_axis,
)
from openhydronet.maas.config import (
    CANONICAL_RETURN_PERIODS,
    DEFAULT_HTTP_TIMEOUT_S,
    DEFAULT_RETURN_PERIOD_METHOD,
    GLOFAS_BASE_URL,
    GLOFAS_RES_DEG,
    parse_finite_float,
    rounded_at,
)
from openhydronet.maas.networks import glofas_cell_center
from openhydronet.maas.thresholds import summarize_reanalysis_return_periods
from openhydronet.utils.http import (
    ThreadLocalSessionMixin,
    close_response,
    read_bounded_json,
    validate_https_url,
    validate_response_urls,
    validate_timeout,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    import requests

_MIN_REANALYSIS_YEARS: int = 8
_HALF_CIRCLE_DEG: float = 180.0
_FULL_CIRCLE_DEG: float = 360.0
_ISO_DATE_LEN: int = 10
_ISO_YEAR_LEN: int = 4

_GLOFAS_DAILY_FIELDS: tuple[tuple[str, str], ...] = (
    ('discharge_deterministic', 'river_discharge'),
    ('discharge_mean', 'river_discharge_mean'),
    ('discharge_median', 'river_discharge_median'),
    ('discharge_max', 'river_discharge_max'),
    ('discharge_min', 'river_discharge_min'),
    ('discharge_p25', 'river_discharge_p25'),
    ('discharge_p75', 'river_discharge_p75'),
)
_GLOFAS_VALUE_FIELDS: tuple[str, ...] = tuple(
    out_key for out_key, _ in _GLOFAS_DAILY_FIELDS
)

GLOFAS_DAILY_VARIABLES = ','.join(
    api_key for _, api_key in _GLOFAS_DAILY_FIELDS
)

# Native GloFAS v4 summary series supplied by Open-Meteo `/v1/flood`, keyed by
# the short reference name used in `glofas_reference` API/query parameters.
# Each maps to the per-record field name written by
# `parse_glofas_forecast_response`.
GLOFAS_REFERENCE_FIELDS: dict[str, str] = {
    'control': 'discharge_deterministic',
    'median': 'discharge_median',
    'mean': 'discharge_mean',
}
GLOFAS_REFERENCE_LABELS: dict[str, str] = {
    'control': 'Control (Unperturbed)',
    'median': 'Ensemble Median',
    'mean': 'Ensemble Mean',
}
DEFAULT_GLOFAS_REFERENCE: str = 'control'


def normalize_glofas_reference(reference: str | None) -> str:
    """Validate a GloFAS reference-series name.

    Accepted names are `'control'`, `'median'`, and `'mean'`.

    Args:
        reference: Requested reference name (case-insensitive). `None` selects
            `DEFAULT_GLOFAS_REFERENCE`.

    Returns:
        The canonical lower-case reference key.

    Raises:
        TypeError: If `reference` is not a string.
        ValueError: If `reference` is not one of `GLOFAS_REFERENCE_FIELDS`.
    """
    if reference is None:
        return DEFAULT_GLOFAS_REFERENCE
    if not isinstance(reference, str):
        raise TypeError(
            f'`glofas_reference` must be a string, got {type(reference)!r}'
        )
    key = reference.strip().lower()
    if key not in GLOFAS_REFERENCE_FIELDS:
        raise ValueError(
            f'Unsupported GloFAS reference series {reference!r}; expected one '
            f'of {sorted(GLOFAS_REFERENCE_FIELDS)}.'
        )
    return key


def glofas_reference_field(reference: str | None) -> str:
    """Return the per-record field name for a GloFAS reference series."""
    return GLOFAS_REFERENCE_FIELDS[normalize_glofas_reference(reference)]


def describe_glofas_reference(reference: str | None) -> dict[str, Any]:
    """Describe the selected GloFAS reference series for API payloads.

    Returns:
        Dictionary with the canonical `key`, the per-record `field`, a short
        human-readable `label`, and the list of all available `options`.
    """
    key = normalize_glofas_reference(reference)
    return {
        'key': key,
        'field': GLOFAS_REFERENCE_FIELDS[key],
        'label': GLOFAS_REFERENCE_LABELS[key],
        'options': [
            {
                'key': opt,
                'field': GLOFAS_REFERENCE_FIELDS[opt],
                'label': GLOFAS_REFERENCE_LABELS[opt],
            }
            for opt in GLOFAS_REFERENCE_FIELDS
        ],
    }


def _validate_daily_sequence(
    daily: Mapping[str, Any],
    key: str,
    expected_len: int | None = None,
) -> Sequence[Any]:
    """Validate `daily[key]` exists, is a sequence, and has `expected_len`."""
    if key not in daily:
        raise KeyError(
            f'Missing required key {key!r} in GloFAS daily forecast payload'
        )
    seq = daily[key]
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        raise TypeError(
            f'Expected sequence for {key!r} in GloFAS daily forecast payload'
        )
    if expected_len is not None and len(seq) != expected_len:
        raise ValueError(
            f'Length mismatch for {key!r}: '
            f'expected {expected_len}, got {len(seq)}'
        )
    return seq


def parse_glofas_forecast_response(
    payload: Mapping[str, Any] | None,
    lat: float,
    lon: float,
) -> dict[str, Any]:
    """Parse an Open-Meteo `/v1/flood` JSON payload into GloFAS records.

    Missing values are preserved as `None` (never replaced with `0.0`),
    snapped Open-Meteo coordinates are retained as `grid_lat` / `grid_lon`,
    and ocean/masked cells whose daily series are all `None` return
    `available=False, status='unavailable'`.
    """
    records: list[dict[str, Any]] = []
    ensemble_members: dict[str, list[float | None]] = {}
    grid_lat = (
        parse_finite_float(payload.get('latitude'))
        if isinstance(payload, Mapping)
        else None
    )
    grid_lon = (
        parse_finite_float(payload.get('longitude'))
        if isinstance(payload, Mapping)
        else None
    )
    if isinstance(payload, Mapping) and isinstance(
        payload.get('daily'), Mapping
    ):
        daily = payload['daily']
        times = _validate_daily_sequence(daily, 'time')
        n_steps = len(times)
        series_by_field = {
            out_key: _validate_daily_sequence(daily, api_key, n_steps)
            for out_key, api_key in _GLOFAS_DAILY_FIELDS
        }
        for i, raw_t in enumerate(times):
            rec: dict[str, Any] = {'time': str(raw_t)}
            for out_key, seq in series_by_field.items():
                rec[out_key] = rounded_at(seq, i)
            records.append(rec)
        member_keys = sorted(
            k for k in daily if str(k).startswith('river_discharge_member')
        )
        for mk in member_keys:
            seq = _validate_daily_sequence(daily, str(mk), n_steps)
            short_key = str(mk).replace('river_discharge_', '')
            ensemble_members[short_key] = [
                rounded_at(seq, i) for i in range(n_steps)
            ]

    has_live = any(
        rec[k] is not None for rec in records for k in _GLOFAS_VALUE_FIELDS
    )
    return {
        'model': 'copernicus_glofas',
        'available': has_live,
        'status': 'live' if has_live else 'unavailable',
        'lat': lat,
        'lon': lon,
        'grid_lat': grid_lat,
        'grid_lon': grid_lon,
        'unit': 'CUBIC_METERS_PER_SECOND',
        'data': records,
        'ensemble_members': ensemble_members,
    }


def _parse_iso_date(raw_t: object) -> str | None:
    """Return canonical UTC `YYYY-MM-DD` for a date/timestamp, or `None`."""
    if isinstance(raw_t, np.datetime64):
        return (
            None
            if np.isnat(raw_t)
            else str(np.datetime_as_string(raw_t, unit='D'))
        )
    if isinstance(raw_t, date) and not isinstance(raw_t, datetime):
        return raw_t.isoformat()
    try:
        dt = (
            datetime.fromisoformat(raw_t.strip())
            if isinstance(raw_t, str)
            else raw_t
        )
        if not isinstance(dt, datetime):
            return None
        if dt.tzinfo is not None:
            dt = dt.astimezone(UTC)
        return f'{int(dt.year):04d}-{int(dt.month):02d}-{int(dt.day):02d}'
    except (OverflowError, TypeError, ValueError):
        return None


def _valid_reanalysis_date_span(
    times: Iterable[object],
    values: Iterable[object],
) -> tuple[str, str] | None:
    """Return `(first_date, last_date)` across finite non-negative values."""
    first_date: str | None = None
    last_date: str | None = None
    for raw_t, raw_v in zip(times, values, strict=False):
        fv = parse_finite_float(raw_v)
        if fv is None or fv < 0.0:
            continue
        iso_day = _parse_iso_date(raw_t)
        if iso_day is None:
            continue
        if first_date is None or iso_day < first_date:
            first_date = iso_day
        if last_date is None or iso_day > last_date:
            last_date = iso_day
    if first_date is None or last_date is None:
        return None
    return first_date, last_date


def _reanalysis_period_label(
    start_date: str,
    end_year: int,
    *,
    end_date: str | None = None,
) -> str:
    """Format a human-readable period label from actual or requested bounds."""
    cleaned_start = start_date.strip()
    cleaned_end = (
        end_date.strip()
        if end_date is not None and end_date.strip()
        else f'{end_year}-12-31'
    )
    if (
        len(cleaned_start) == _ISO_DATE_LEN
        and cleaned_start[:_ISO_YEAR_LEN].isascii()
        and cleaned_start[:_ISO_YEAR_LEN].isdigit()
        and cleaned_start.endswith('-01-01')
        and len(cleaned_end) == _ISO_DATE_LEN
        and cleaned_end[:_ISO_YEAR_LEN].isascii()
        and cleaned_end[:_ISO_YEAR_LEN].isdigit()
        and cleaned_end.endswith('-12-31')
    ):
        return f'{cleaned_start[:_ISO_YEAR_LEN]}-{cleaned_end[:_ISO_YEAR_LEN]}'
    if cleaned_start:
        return f'{cleaned_start} to {cleaned_end}'
    end_yr = (
        cleaned_end[:_ISO_YEAR_LEN]
        if len(cleaned_end) >= _ISO_YEAR_LEN
        and cleaned_end[:_ISO_YEAR_LEN].isascii()
        and cleaned_end[:_ISO_YEAR_LEN].isdigit()
        else str(end_year)
    )
    return f'1984-{end_yr}'


def compute_glofas_reanalysis_return_periods(
    payload: Mapping[str, Any] | None,
    end_year: int,
    method: str = DEFAULT_RETURN_PERIOD_METHOD,
    *,
    start_date: str = '1984-01-01',
    return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
) -> dict[str, Any] | None:
    """Compute GloFAS v4 return periods from a daily reanalysis JSON payload."""
    if not isinstance(payload, Mapping) or not isinstance(
        payload.get('daily'), Mapping
    ):
        return None
    daily = payload['daily']
    raw_times = daily.get('time') or ()
    raw_values = daily.get('river_discharge') or ()
    times = (
        raw_times
        if isinstance(raw_times, (list, tuple, np.ndarray))
        else list(raw_times)
    )
    values = (
        raw_values
        if isinstance(raw_values, (list, tuple, np.ndarray))
        else list(raw_values)
    )
    date_span = _valid_reanalysis_date_span(times, values)
    if date_span is not None:
        first_date, last_date = date_span
        period_label = _reanalysis_period_label(
            first_date, end_year, end_date=last_date
        )
    else:
        period_label = _reanalysis_period_label(start_date, end_year)
    summary = summarize_reanalysis_return_periods(
        times,
        values,
        method=method,
        return_periods=return_periods,
        min_years=_MIN_REANALYSIS_YEARS,
        source_label=(
            f'Copernicus GloFAS v4 reanalysis (Open-Meteo, {period_label})'
        ),
        period_label=period_label,
    )
    if summary is None:
        return None
    return {
        'provider': 'glofas',
        'status': 'live',
        'grid_lat': parse_finite_float(payload.get('latitude')),
        'grid_lon': parse_finite_float(payload.get('longitude')),
        **summary,
    }


def extract_glofas_zarr_series(  # noqa: PLR0913
    zarr_path: Path,
    lat: float,
    lon: float,
    var_name: str = 'dis24',
    *,
    step_index: int | None = None,
    member_index: int | None = None,
) -> list[dict[str, Any]]:
    """Extract a point discharge series from a local GloFAS Zarr/NetCDF archive.

    Snaps `(lat, lon)` to the 0.05° LISFLOOD cell center, supports both
    `[-180, 180]` and `[0, 360)` longitude coordinates as well as `time` or
    `valid_time` axes, skips `NaT` timestamps, and preserves `NaN` for missing
    discharge timesteps.
    """
    cell_lat, cell_lon = glofas_cell_center(lat, lon, GLOFAS_RES_DEG)
    with open_archive_dataset(zarr_path) as ds:
        if var_name not in ds:
            raise KeyError(
                f'Variable {var_name!r} not found in {zarr_path}; '
                f'available: {list(ds.data_vars)}'
            )
        lat_coord = 'latitude' if 'latitude' in ds.coords else 'lat'
        lon_coord = 'longitude' if 'longitude' in ds.coords else 'lon'
        if lat_coord not in ds.coords or lon_coord not in ds.coords:
            raise KeyError(
                f'Missing latitude/longitude coordinates in {zarr_path}: '
                f'{list(ds.coords)}'
            )
        lats = np.asarray(ds[lat_coord].to_numpy(), dtype=float)
        lons = np.asarray(ds[lon_coord].to_numpy(), dtype=float)
        if lats.size == 0 or lons.size == 0:
            raise ValueError(
                f'GloFAS archive {zarr_path} has empty latitude/longitude '
                'coordinates.'
            )
        lat_diffs = np.abs(lats - cell_lat)
        lon_diffs = np.abs(
            ((lons - cell_lon + _HALF_CIRCLE_DEG) % _FULL_CIRCLE_DEG)
            - _HALF_CIRCLE_DEG
        )
        if not np.any(np.isfinite(lat_diffs)) or not np.any(
            np.isfinite(lon_diffs)
        ):
            raise ValueError(
                f'GloFAS archive {zarr_path} has no finite latitude/longitude '
                'coordinates.'
            )
        lat_idx = int(np.nanargmin(lat_diffs))
        lon_idx = int(np.nanargmin(lon_diffs))
        if (
            float(lat_diffs[lat_idx]) > GLOFAS_RES_DEG
            or float(lon_diffs[lon_idx]) > GLOFAS_RES_DEG
        ):
            raise ValueError(
                f'Cell ({cell_lat}, {cell_lon}) is outside archive domain '
                f'in {zarr_path}.'
            )
        sub = ds[var_name].isel({lat_coord: lat_idx, lon_coord: lon_idx})
        dims = tuple(str(d) for d in sub.dims)
        time_dim = (
            'time'
            if 'time' in dims
            else ('valid_time' if 'valid_time' in dims else None)
        )
        if time_dim is None:
            raise ValueError(
                f'GloFAS archive {zarr_path} has no `time` or `valid_time` '
                f'dimension on the point series; found dims {dims}.'
            )
        sub = select_archive_axis(
            sub, 'step', step_index, param_name='step_index'
        )
        sub = select_archive_axis(
            sub, 'number', member_index, param_name='member_index'
        )
        remaining = tuple(str(d) for d in sub.dims)
        if remaining != (time_dim,):
            raise ValueError(
                f'Unexpected dimensions {remaining} on GloFAS point series in '
                f'{zarr_path}; expected exactly ({time_dim!r},).'
            )
        times = sub[time_dim].to_numpy()
        vals = np.asarray(sub.to_numpy(), dtype=float)

    return records_from_archive_arrays(times, vals, include_time=False)


class GloFASClient(ThreadLocalSessionMixin):
    """Client for Copernicus GloFAS v4 forecasts and reanalysis."""

    def __init__(
        self,
        base_url: str = GLOFAS_BASE_URL,
        timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
        session: requests.Session | None = None,
    ) -> None:
        """Initialize the GloFAS HTTP client."""
        self.base_url = validate_https_url(
            base_url, require_https=False, label='glofas_base_url'
        )
        self.timeout_s = validate_timeout(timeout_s)
        super().__init__(
            session=session,
            mount_http=not self.base_url.lower().startswith('https://'),
        )

    def _get_json(
        self,
        params: Mapping[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Fetch and validate a bounded JSON payload from Open-Meteo."""
        eff_timeout = (
            self.timeout_s if timeout_s is None else validate_timeout(timeout_s)
        )
        resp = self.session.get(
            self.base_url,
            params=params,
            timeout=eff_timeout,
            stream=True,
        )
        try:
            validate_response_urls(
                resp,
                require_https=self.base_url.lower().startswith('https://'),
            )
            resp.raise_for_status()
            payload = read_bounded_json(resp)
        finally:
            close_response(resp)
        return dict(payload) if isinstance(payload, Mapping) else {}

    def fetch_forecast(
        self,
        lat: float,
        lon: float,
        forecast_days: int = 15,
    ) -> dict[str, Any]:
        """Fetch 15-day GloFAS deterministic and 50-member ensemble forecast."""
        params = {
            'latitude': lat,
            'longitude': lon,
            'daily': GLOFAS_DAILY_VARIABLES,
            'ensemble': 'true',
            'forecast_days': forecast_days,
        }
        payload = self._get_json(params)
        return parse_glofas_forecast_response(payload, lat=lat, lon=lon)

    def fetch_reanalysis_payload(
        self,
        lat: float,
        lon: float,
        *,
        start_date: str = '1984-01-01',
        end_date: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Fetch raw GloFAS v4 daily historical reanalysis JSON payload."""
        eff_end_date = (
            end_date
            if end_date is not None
            else f'{datetime.now(UTC).year - 1}-12-31'
        )
        params = {
            'latitude': lat,
            'longitude': lon,
            'daily': 'river_discharge',
            'start_date': start_date,
            'end_date': eff_end_date,
        }
        return self._get_json(params, timeout_s=timeout_s)

    def fetch_reanalysis_return_periods(  # noqa: PLR0913
        self,
        lat: float,
        lon: float,
        start_date: str = '1984-01-01',
        end_year: int | None = None,
        method: str = DEFAULT_RETURN_PERIOD_METHOD,
        *,
        return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
        timeout_s: float | None = None,
    ) -> dict[str, Any] | None:
        """Fetch GloFAS v4 historical reanalysis and compute return periods."""
        eff_end_year = (
            end_year if end_year is not None else datetime.now(UTC).year - 1
        )
        payload = self.fetch_reanalysis_payload(
            lat,
            lon,
            start_date=start_date,
            end_date=f'{eff_end_year}-12-31',
            timeout_s=timeout_s,
        )
        return compute_glofas_reanalysis_return_periods(
            payload,
            end_year=eff_end_year,
            method=method,
            start_date=start_date,
            return_periods=return_periods,
        )


__all__ = [
    'DEFAULT_GLOFAS_REFERENCE',
    'GLOFAS_DAILY_VARIABLES',
    'GLOFAS_REFERENCE_FIELDS',
    'GLOFAS_REFERENCE_LABELS',
    'GloFASClient',
    'compute_glofas_reanalysis_return_periods',
    'describe_glofas_reference',
    'extract_glofas_zarr_series',
    'glofas_reference_field',
    'normalize_glofas_reference',
    'parse_glofas_forecast_response',
]
