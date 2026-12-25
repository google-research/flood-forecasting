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
"""Real-time weather forecast extractor for OpenHydroNet ML inference."""

from __future__ import annotations

import contextlib
import dataclasses
import html
import importlib
import importlib.util
import math
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely.geometry
import xarray as xr

from frontend._zarr_common import (
    DEPTH_M_UNITS,
    DEPTH_MM_UNITS,
    RATE_M_S_UNITS,
    RATE_MM_S_UNITS,
    atomic_write_zarr_v2,
    clamp_nonnegative_finite,
    convert_variable_units,
    decode_coord,
    dir_size_bytes,
    extract_grid_axes,
    extract_outlet_coords,
    normalize_basin_coords,
    normalize_unit_str,
    parse_polygon_input,
    sanitize_preview_list,
    to_naive_utc_index,
    validate_and_open_zarr,
    validate_http_server_url,
    validate_output_dir,
    validate_positive_area_km2,
    zarr_path_lock,
)
from frontend.config import (
    DEFAULT_LOCAL_SERVER_URL,
    FORECAST_DIR,
    FORECAST_LATEST_ZARR_NAME,
    GITHUB_FLOODHUB_CONFIG_URL,
    GITHUB_REPO_URL,
)
from frontend.jobs import check_current_job_cancelled
from frontend.notifier import send_email
from openhydronet.multimet.utils.spatial import slice_coordinates_by_bounds
from openhydronet.multimet.utils.zonal import (
    MIN_VALID_COVERAGE_FRACTION,
    ZonalWeightMatrix,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from shapely.geometry.base import BaseGeometry

HAS_DYNAMICAL_CATALOG = (
    importlib.util.find_spec('dynamical_catalog') is not None
)

_HOURS_PER_DAY: float = 24.0
_SECONDS_PER_HOUR: float = 3600.0
_MINUTES_PER_HOUR: float = 60.0
_MAX_HORIZON_DAYS: int = 15
_STEP_COMPLETENESS_TOL_H: float = 1e-3
_MAX_CLUSTER_SPAN_DEG: float = 10.0

# Feature definitions matching floodhub-settings-config.yml (forecast_inputs).
FORECAST_FEATURE_SPECS: dict[str, dict[str, Any]] = {
    'hres_surface_net_solar_radiation': {
        'model': 'hres',
        'units': 'W/m^2',
        'standard_name': 'surface_net_downward_shortwave_flux',
        'long_name': 'ECMWF HRES Daily Mean Surface Net Solar Radiation',
        'description': (
            'Daily mean surface net solar radiation flux from ECMWF HRES'
        ),
        'candidates': (
            'hres_surface_net_solar_radiation',
            'surface_net_solar_radiation',
            'ssr',
        ),
    },
    'hres_surface_net_thermal_radiation': {
        'model': 'hres',
        'units': 'W/m^2',
        'standard_name': 'surface_net_thermal_radiation_flux',
        'long_name': 'ECMWF HRES Daily Mean Surface Net Thermal Radiation',
        'description': (
            'Daily mean surface net thermal radiation flux from ECMWF HRES'
        ),
        'candidates': (
            'hres_surface_net_thermal_radiation',
            'surface_net_thermal_radiation',
            'str',
        ),
    },
    'hres_surface_pressure': {
        'model': 'hres',
        'units': 'kPa',
        'standard_name': 'surface_air_pressure',
        'long_name': 'ECMWF HRES Daily Mean Surface Pressure',
        'description': (
            'Daily mean surface atmospheric pressure in kPa from ECMWF HRES'
        ),
        'candidates': (
            'hres_surface_pressure',
            'surface_pressure',
            'pressure_surface',
            'sp',
        ),
    },
    'hres_temperature_2m': {
        'model': 'hres',
        'units': 'degC',
        'standard_name': 'air_temperature',
        'long_name': 'ECMWF HRES Daily Mean 2m Temperature',
        'description': 'Daily mean 2m air temperature from ECMWF HRES',
        'candidates': (
            'hres_temperature_2m',
            'temperature_2m',
            '2m_temperature',
            't2m',
        ),
    },
    'hres_total_precipitation': {
        'model': 'hres',
        'units': 'mm/day',
        'standard_name': 'precipitation_flux',
        'long_name': 'ECMWF HRES Daily Total Precipitation',
        'description': 'Daily accumulated total precipitation from ECMWF HRES',
        'candidates': (
            'hres_total_precipitation',
            'total_precipitation',
            'precipitation_surface',
            'tp',
        ),
    },
    'graphcast_temperature_2m': {
        'model': 'graphcast',
        'units': 'degC',
        'standard_name': 'air_temperature',
        'long_name': 'GraphCast Daily Mean 2m Temperature',
        'description': 'Daily mean 2m air temperature from GraphCast',
        'candidates': (
            'graphcast_temperature_2m',
            'temperature_2m',
            '2m_temperature',
            't2m',
        ),
    },
    'graphcast_total_precipitation': {
        'model': 'graphcast',
        'units': 'mm/day',
        'standard_name': 'precipitation_flux',
        'long_name': 'GraphCast Daily Total Precipitation',
        'description': 'Daily accumulated total precipitation from GraphCast',
        'candidates': (
            'graphcast_total_precipitation',
            'total_precipitation',
            'precipitation_surface',
            'tp',
        ),
    },
}

# Operational dynamical.org stand-ins for HRES (IFS ENS control member 0) and
# GraphCast (deterministic AIFS).
DYNAMICAL_HRES_DATASET_ID = 'ecmwf-ifs-ens-forecast-15-day-0-25-degree'
DYNAMICAL_GRAPHCAST_DATASET_ID = 'ecmwf-aifs-single-forecast'
DYNAMICAL_DATASET_IDS: dict[str, str] = {
    'hres': DYNAMICAL_HRES_DATASET_ID,
    'graphcast': DYNAMICAL_GRAPHCAST_DATASET_ID,
}


@dataclasses.dataclass
class _DynamicalCacheEntry:
    """Refcounted holder for cached dynamical.org datasets."""

    ds_hres: xr.Dataset
    ds_graphcast: xr.Dataset
    created_at: float
    active_readers: int = 0
    retired: bool = False
    closed: bool = False

    def close_datasets(self) -> None:
        """Close both cached datasets at most once."""
        if self.closed:
            return
        self.closed = True
        for ds in (self.ds_hres, self.ds_graphcast):
            with contextlib.suppress(Exception):
                ds.close()


_DYNAMICAL_CACHE_LOCK = threading.Lock()
_DYNAMICAL_CACHE_ENTRY: _DynamicalCacheEntry | None = None
_CACHE_TTL_SECONDS: float = 600.0

ForecastSource = xr.Dataset | str | Path

_RAW_PRESSURE_PA_VARS: frozenset[str] = frozenset(
    {'pressure_surface', 'surface_pressure', 'sp'}
)
_INIT_TIME_CANDIDATES: tuple[str, ...] = (
    'init_time',
    'date',
    'time',
    'issue_time',
)
_LEAD_UNIT_TO_HOURS: tuple[
    tuple[frozenset[str], tuple[str, ...], float], ...
] = (
    (
        frozenset({'ns', 'nsec', 'nsecs'}),
        ('nanosec',),
        1.0 / (_SECONDS_PER_HOUR * 1e9),
    ),
    (
        frozenset({'us', 'usec', 'usecs', 'µs', 'μs'}),
        ('microsec',),
        1.0 / (_SECONDS_PER_HOUR * 1e6),
    ),
    (
        frozenset({'ms', 'msec', 'msecs'}),
        ('millisec',),
        1.0 / (_SECONDS_PER_HOUR * 1e3),
    ),
    (frozenset({'s'}), ('sec',), 1.0 / _SECONDS_PER_HOUR),
    (frozenset(), ('min',), 1.0 / _MINUTES_PER_HOUR),
    (frozenset({'h', 'hr', 'hrs'}), ('hour',), 1.0),
    (frozenset({'d'}), ('day',), _HOURS_PER_DAY),
)


def reset_dynamical_cache() -> None:
    """Retire cached dynamical.org datasets and close them when idle."""
    global _DYNAMICAL_CACHE_ENTRY  # noqa: PLW0603
    to_close: _DynamicalCacheEntry | None = None
    with _DYNAMICAL_CACHE_LOCK:
        entry = _DYNAMICAL_CACHE_ENTRY
        _DYNAMICAL_CACHE_ENTRY = None
        if entry is not None:
            entry.retired = True
            if entry.active_readers == 0:
                to_close = entry
    if to_close is not None:
        to_close.close_datasets()


def _describe_forecast_source(source: ForecastSource) -> str:
    """Return a human-readable label for an explicit forecast source."""
    return (
        'in-memory xarray.Dataset'
        if isinstance(source, xr.Dataset)
        else str(source)
    )


def _open_fresh_dynamical_datasets() -> tuple[xr.Dataset, xr.Dataset]:
    """Open fresh HRES and GraphCast stand-in datasets from dynamical.org."""
    if not HAS_DYNAMICAL_CATALOG:
        raise ImportError(
            'dynamical_catalog is not installed and no explicit forecast'
            ' datasets were provided. Install optional dynamical extras'
            ' via `pip install -e ".[dynamical]"` or pass'
            ' hres_zarr_uri= and graphcast_zarr_uri= explicitly.'
        )

    dynamical_catalog = importlib.import_module('dynamical_catalog')
    available_ids = set(dynamical_catalog.list())
    missing_ids = [
        dataset_id
        for dataset_id in DYNAMICAL_DATASET_IDS.values()
        if dataset_id not in available_ids
    ]
    if missing_ids:
        raise RuntimeError(
            f'dynamical.org catalog does not publish {missing_ids};'
            f' available datasets: {sorted(available_ids)}.'
        )

    ds_hres = dynamical_catalog.open(DYNAMICAL_HRES_DATASET_ID, chunks=None)
    try:
        ds_graphcast = dynamical_catalog.open(
            DYNAMICAL_GRAPHCAST_DATASET_ID, chunks=None
        )
    except BaseException:
        with contextlib.suppress(Exception):
            ds_hres.close()
        raise
    return ds_hres, ds_graphcast


@contextlib.contextmanager
def _checkout_dynamical_datasets() -> Iterator[tuple[xr.Dataset, xr.Dataset]]:
    """Check out refcounted dynamical.org datasets without use-after-close."""
    global _DYNAMICAL_CACHE_ENTRY  # noqa: PLW0603
    retired_to_close: _DynamicalCacheEntry | None = None
    with _DYNAMICAL_CACHE_LOCK:
        now = time.monotonic()
        entry = _DYNAMICAL_CACHE_ENTRY
        if (
            entry is not None
            and not entry.retired
            and (now - entry.created_at) < _CACHE_TTL_SECONDS
        ):
            entry.active_readers += 1
        else:
            ds_hres, ds_graphcast = _open_fresh_dynamical_datasets()
            if entry is not None:
                entry.retired = True
                if entry.active_readers == 0:
                    retired_to_close = entry
            entry = _DynamicalCacheEntry(
                ds_hres=ds_hres,
                ds_graphcast=ds_graphcast,
                created_at=time.monotonic(),
                active_readers=1,
            )
            _DYNAMICAL_CACHE_ENTRY = entry

    if retired_to_close is not None:
        retired_to_close.close_datasets()

    try:
        yield entry.ds_hres, entry.ds_graphcast
    finally:
        should_close = False
        with _DYNAMICAL_CACHE_LOCK:
            entry.active_readers -= 1
            if entry.retired and entry.active_readers == 0:
                should_close = True
        if should_close:
            entry.close_datasets()


def _extract_init_times(ds: xr.Dataset) -> tuple[str | None, pd.DatetimeIndex]:
    """Return ``(init_dim_or_none, naive_utc_times)`` from ``ds``."""
    for init_dim in _INIT_TIME_CANDIDATES:
        if init_dim in ds.dims:
            if ds.sizes[init_dim] == 0:
                raise ValueError(
                    f'Forecast dataset has empty {init_dim!r} dimension.'
                )
            if init_dim not in ds.coords:
                raise ValueError(
                    f'Forecast dataset dimension {init_dim!r} is missing'
                    ' coordinate values.'
                )
            return init_dim, to_naive_utc_index(ds[init_dim].to_numpy())

    for init_coord_name in _INIT_TIME_CANDIDATES:
        if init_coord_name in ds.coords:
            coord = ds.coords[init_coord_name]
            if coord.ndim == 0 or coord.size == 1:
                coord_vals = np.atleast_1d(coord.to_numpy()).reshape(-1)
                if len(coord_vals) > 0:
                    return None, to_naive_utc_index(coord_vals)

    raise ValueError(
        'Forecast dataset is missing an initialization time coordinate'
        f' (expected init_time, date, or time; found {list(ds.coords)}).'
    )


def _resolve_common_init_time(
    ds_hres: xr.Dataset, ds_graphcast: xr.Dataset
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Resolve the latest shared ``init_time``, preferring complete 00z runs."""
    _, hres_times = _extract_init_times(ds_hres)
    _, gc_times = _extract_init_times(ds_graphcast)

    shared = sorted(set(hres_times) & set(gc_times))
    if not shared:
        raise ValueError(
            'HRES and GraphCast forecast datasets have no common'
            f' initialization time (HRES: {hres_times.min().isoformat()}..'
            f'{hres_times.max().isoformat()}, GraphCast:'
            f' {gc_times.min().isoformat()}..{gc_times.max().isoformat()}).'
        )

    shared_00z = [
        ts
        for ts in shared
        if ts.hour == 0 and ts.minute == 0 and ts.second == 0
    ]
    latest_shared = shared[-1]
    if shared_00z and (latest_shared - shared_00z[-1]) < pd.Timedelta(hours=24):
        common_init = shared_00z[-1]
    else:
        common_init = latest_shared

    return common_init, hres_times.max(), gc_times.max()


def _is_control_member_label(member: Any) -> bool:  # noqa: ANN401
    """Return True if ``member`` represents ensemble control member ``0``."""
    if isinstance(member, (bool, np.bool_)):
        return False
    if isinstance(member, (int, float, np.number)):
        return bool(math.isfinite(float(member)) and member == 0)
    if isinstance(member, (bytes, bytearray, np.bytes_, str)):
        return decode_coord(member).strip() == '0'
    return False


def _select_control_member(ds: xr.Dataset) -> xr.Dataset:
    """Select ensemble control member ``0`` by label, failing if absent."""
    if 'ensemble_member' not in ds.dims:
        return ds
    if 'ensemble_member' not in ds.coords:
        raise KeyError(
            "Forecast dataset has 'ensemble_member' dimension without"
            ' coordinate labels; cannot verify control member 0.'
        )
    member_vals = ds.coords['ensemble_member'].to_numpy()
    matched = [m for m in member_vals if _is_control_member_label(m)]
    if not matched:
        raise KeyError(
            'Control member ensemble_member=0 not found in forecast dataset;'
            f' available members: {member_vals.tolist()}.'
        )
    if len(matched) > 1:
        raise ValueError(
            'Forecast dataset contains duplicate ensemble_member=0 entries.'
        )
    selected = ds.sel(ensemble_member=matched[0])
    if 'ensemble_member' in selected.dims:
        raise ValueError(
            'Forecast dataset contains duplicate ensemble_member=0 entries.'
        )
    return selected


def _slice_dataset_at_init_time(
    ds: xr.Dataset, target_init: pd.Timestamp
) -> xr.Dataset:
    """Slice ``ds`` at ``target_init`` and select control member if ensemble."""
    init_dim, times = _extract_init_times(ds)
    matches = np.where(times == target_init)[0]
    if len(matches) == 0:
        raise ValueError(
            f'Target initialization time {target_init.isoformat()} not found'
            ' in forecast dataset.'
        )
    sliced = ds.isel({init_dim: int(matches[-1])}) if init_dim else ds
    return _select_control_member(sliced)


def _resolve_lead_hours(ds_latest: xr.Dataset) -> np.ndarray:
    """Extract forecast lead times in hours from ``lead_time`` coordinate."""
    if 'lead_time' not in ds_latest.dims:
        raise ValueError(
            'Forecast dataset is missing required lead_time dimension;'
            f' found dims {list(ds_latest.dims)}.'
        )

    lead_coord = ds_latest['lead_time']
    lead_vals = lead_coord.to_numpy()
    if len(lead_vals) == 0:
        raise ValueError('Forecast dataset has an empty lead_time axis.')

    if np.issubdtype(lead_vals.dtype, np.timedelta64):
        return np.asarray(
            pd.to_timedelta(lead_vals).total_seconds() / _SECONDS_PER_HOUR,
            dtype=np.float64,
        )

    units = normalize_unit_str(lead_coord.attrs.get('units', ''))
    numeric_vals = np.asarray(lead_vals, dtype=np.float64)
    for exact_units, prefixes, factor in _LEAD_UNIT_TO_HOURS:
        if units in exact_units or any(units.startswith(p) for p in prefixes):
            return numeric_vals * factor

    # Without explicit units, only interpret strictly consecutive 1-indexed
    # unit-step sequences (1..K, K <= 15) as lead days; hour grids such as
    # [0, 3, ..., 24] or [0, 6, 12, 18, 24] remain in hours.
    is_unit_step_days = (
        len(numeric_vals) >= 1
        and float(numeric_vals[0]) == 1.0
        and float(np.nanmax(numeric_vals)) <= _MAX_HORIZON_DAYS
        and (
            len(numeric_vals) == 1
            or bool(np.allclose(np.diff(numeric_vals), 1.0))
        )
    )
    return numeric_vals * _HOURS_PER_DAY if is_unit_step_days else numeric_vals


def _compute_step_durations_hours(lead_hours: np.ndarray) -> np.ndarray:
    """Compute per-step interval widths in hours without inflating gaps."""
    n_steps = len(lead_hours)
    if n_steps == 0:
        return np.array([], dtype=np.float64)
    if n_steps == 1:
        return np.array([max(float(lead_hours[0]), 0.0)], dtype=np.float64)

    diffs = np.diff(lead_hours)
    dt_hours = np.empty(n_steps, dtype=np.float64)
    dt_hours[1:] = np.maximum(diffs, 0.0)
    if lead_hours[0] <= 0.0:
        dt_hours[0] = 0.0
    elif diffs[0] > 0.0:
        dt_hours[0] = min(float(lead_hours[0]), float(diffs[0]))
    else:
        dt_hours[0] = float(lead_hours[0])
    return dt_hours


def _select_variable_dataarray(
    ds_sub: xr.Dataset, feature_name: str
) -> tuple[xr.DataArray, str]:
    """Resolve a canonical forecast variable DataArray from ``ds_sub``.

    Never maps downward radiation alone into ``surface_net_*_radiation``.
    """
    spec = FORECAST_FEATURE_SPECS.get(feature_name)
    candidates: tuple[str, ...] = (
        tuple(spec['candidates']) if spec else (feature_name,)
    )
    for cand in candidates:
        if cand in ds_sub.data_vars:
            return ds_sub[cand], cand

    rad_pairs = {
        'hres_surface_net_solar_radiation': (
            'downward_short_wave_radiation_flux_surface',
            'upward_short_wave_radiation_flux_surface',
            'computed_net_solar_radiation',
        ),
        'hres_surface_net_thermal_radiation': (
            'downward_long_wave_radiation_flux_surface',
            'upward_long_wave_radiation_flux_surface',
            'computed_net_thermal_radiation',
        ),
    }
    if feature_name in rad_pairs:
        down_var, up_var, label = rad_pairs[feature_name]
        if down_var in ds_sub.data_vars and up_var in ds_sub.data_vars:
            down_da = ds_sub[down_var]
            up_da = ds_sub[up_var]
            down_units = normalize_unit_str(down_da.attrs.get('units', ''))
            up_units = normalize_unit_str(up_da.attrs.get('units', ''))
            if down_units and up_units and down_units != up_units:
                raise ValueError(
                    f'Cannot compute {feature_name!r} from mismatched flux'
                    f' units: {down_var}={down_da.attrs.get("units")!r} vs'
                    f' {up_var}={up_da.attrs.get("units")!r}.'
                )
            net_da = down_da - up_da
            preserved_units = (
                down_da.attrs.get('units') or up_da.attrs.get('units') or ''
            )
            if preserved_units:
                net_da.attrs['units'] = preserved_units
            return net_da, label

    raise KeyError(
        f'Required forecast variable for {feature_name!r} (candidates'
        f' {candidates}) not found in dataset; available variables:'
        f' {sorted(ds_sub.data_vars)}.'
    )


def _convert_step_units(
    step_means: np.ndarray,
    *,
    feat_name: str,
    matched_var: str,
    raw_units: Any,  # noqa: ANN401
    dt_sec: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Convert step-level values to canonical units and return agg mode."""
    unit = normalize_unit_str(raw_units)
    period_sec = dt_sec[np.newaxis, :]

    if 'precipitation' in feat_name:
        effective_units = (
            'kg m**-2 s**-1'
            if unit == '' and matched_var == 'precipitation_surface'
            else raw_units
        )
        converted = convert_variable_units(
            step_means,
            'precipitation',
            effective_units,
            period_sec=period_sec,
        )
        norm_eff = normalize_unit_str(effective_units)
        agg_mode = (
            'precip_sum'
            if (
                norm_eff in RATE_MM_S_UNITS
                or norm_eff in RATE_M_S_UNITS
                or norm_eff in DEPTH_M_UNITS
                or norm_eff in DEPTH_MM_UNITS
            )
            else 'precip_daily_mean'
        )
        return converted, agg_mode

    if 'pressure' in feat_name:
        effective_units = (
            'Pa'
            if unit == '' and matched_var in _RAW_PRESSURE_PA_VARS
            else raw_units
        )
        return (
            convert_variable_units(
                step_means,
                'pressure',
                effective_units,
                period_sec=period_sec,
            ),
            'mean',
        )

    if 'temperature' in feat_name:
        return (
            convert_variable_units(
                step_means, 'temperature', raw_units, period_sec=period_sec
            ),
            'mean',
        )

    if 'radiation' in feat_name:
        return (
            convert_variable_units(
                step_means, 'radiation', raw_units, period_sec=period_sec
            ),
            'mean',
        )

    return np.asarray(step_means, dtype=np.float64), 'mean'


def _aggregate_steps_to_daily(
    step_values: np.ndarray,
    *,
    lead_hours: np.ndarray,
    dt_hours: np.ndarray,
    lead_time_days: np.ndarray,
    agg_mode: str,
) -> np.ndarray:
    """Aggregate step-level basin arrays into daily lead windows."""
    n_basins = step_values.shape[0]
    n_days = len(lead_time_days)
    daily_out = np.full((n_basins, n_days), np.nan, dtype=np.float32)
    is_precip = agg_mode.startswith('precip_')

    for day_idx, lead_day in enumerate(lead_time_days):
        h_start = _HOURS_PER_DAY * (int(lead_day) - 1)
        h_end = _HOURS_PER_DAY * int(lead_day)
        step_idx = [i for i, h in enumerate(lead_hours) if h_start < h <= h_end]
        if not step_idx:
            continue

        step_w = dt_hours[step_idx]
        covered_h = float(np.sum(step_w))
        if is_precip:
            # Never undercount partial 24h precipitation windows.
            is_complete = (
                abs(covered_h - _HOURS_PER_DAY) <= _STEP_COMPLETENESS_TOL_H
                and abs(float(lead_hours[step_idx[-1]]) - h_end)
                <= _STEP_COMPLETENESS_TOL_H
            )
            if not is_complete:
                continue

        sub_steps = step_values[:, step_idx]
        if agg_mode == 'precip_sum':
            day_vals = clamp_nonnegative_finite(np.sum(sub_steps, axis=1))
        else:
            day_vals = (
                (sub_steps @ step_w) / covered_h
                if covered_h > 0.0
                else np.mean(sub_steps, axis=1)
            )
            if is_precip:
                day_vals = clamp_nonnegative_finite(day_vals)
        daily_out[:, day_idx] = day_vals.astype(np.float32)

    return daily_out


def _cluster_basin_indices(
    geoms: Sequence[BaseGeometry],
    *,
    buffer_deg: float,
    max_span_deg: float = _MAX_CLUSTER_SPAN_DEG,
) -> list[list[int]]:
    """Group spatially nearby basins so distant basins avoid union-bbox OOM."""
    clusters: list[tuple[list[int], list[float]]] = []
    for idx, geom in enumerate(geoms):
        minx, miny, maxx, maxy = geom.bounds
        b_minx, b_miny = minx - buffer_deg, miny - buffer_deg
        b_maxx, b_maxy = maxx + buffer_deg, maxy + buffer_deg

        placed = False
        for indices, bbox in clusters:
            c_minx, c_miny = min(bbox[0], b_minx), min(bbox[1], b_miny)
            c_maxx, c_maxy = max(bbox[2], b_maxx), max(bbox[3], b_maxy)
            if (c_maxx - c_minx) <= max_span_deg and (
                c_maxy - c_miny
            ) <= max_span_deg:
                indices.append(idx)
                bbox[:] = [c_minx, c_miny, c_maxx, c_maxy]
                placed = True
                break
        if not placed:
            clusters.append(([idx], [b_minx, b_miny, b_maxx, b_maxy]))
    return [indices for indices, _ in clusters]


def _extract_model_features_for_basins(
    ds: xr.Dataset,
    *,
    target_init: pd.Timestamp,
    basin_geoms: Sequence[tuple[str, BaseGeometry]],
    feature_names: Sequence[str],
    lead_time_days: np.ndarray,
) -> dict[str, np.ndarray]:
    """Reduce gridded forecast fields for all basins using ZonalWeightMatrix."""
    ds_latest = _slice_dataset_at_init_time(ds, target_init)
    lat_dim, lon_dim, full_lats, full_lons, dlat, dlon = extract_grid_axes(
        ds_latest, default_step=0.25
    )

    lead_hours = _resolve_lead_hours(ds_latest)
    dt_hours = _compute_step_durations_hours(lead_hours)
    dt_sec = dt_hours * _SECONDS_PER_HOUR

    geoms = [g for _, g in basin_geoms]
    basin_ids = [cid for cid, _ in basin_geoms]
    results: dict[str, np.ndarray] = {
        feat: np.full(
            (len(geoms), len(lead_time_days)), np.nan, dtype=np.float32
        )
        for feat in feature_names
    }

    buffer_deg = max(dlat, dlon) * 2.0
    for cluster_indices in _cluster_basin_indices(geoms, buffer_deg=buffer_deg):
        check_current_job_cancelled()
        cluster_geoms = [geoms[i] for i in cluster_indices]
        cluster_ids = [basin_ids[i] for i in cluster_indices]
        cluster_bounds = (
            min(g.bounds[0] for g in cluster_geoms),
            min(g.bounds[1] for g in cluster_geoms),
            max(g.bounds[2] for g in cluster_geoms),
            max(g.bounds[3] for g in cluster_geoms),
        )
        sub_lats, sub_lons, lat_slice, lon_slice = slice_coordinates_by_bounds(
            full_lats, full_lons, cluster_bounds, buffer_degrees=buffer_deg
        )
        ds_sub = ds_latest.isel({lat_dim: lat_slice, lon_dim: lon_slice})

        zonal_matrix: ZonalWeightMatrix | None = None
        if len(sub_lats) > 0 and len(sub_lons) > 0:
            cluster_gdf = gpd.GeoDataFrame(
                {'geometry': cluster_geoms},
                index=pd.Index(cluster_ids, name='basin_id'),
                crs='EPSG:4326',
            )
            zonal_matrix = ZonalWeightMatrix.from_geodataframe(
                basins_gdf=cluster_gdf,
                lats=sub_lats,
                lons=sub_lons,
                cell_res_lat=dlat,
                cell_res_lon=dlon,
            )

        for feat_name in feature_names:
            da, matched_var = _select_variable_dataarray(ds_sub, feat_name)
            if zonal_matrix is None:
                continue
            grid_3d = np.asarray(
                da.transpose('lead_time', lat_dim, lon_dim).to_numpy(),
                dtype=np.float64,
            )
            step_means, _ = zonal_matrix.reduce_3d_with_coverage(grid_3d)
            converted, agg_mode = _convert_step_units(
                step_means,
                feat_name=feat_name,
                matched_var=matched_var,
                raw_units=da.attrs.get('units', ''),
                dt_sec=dt_sec,
            )
            daily_cluster = _aggregate_steps_to_daily(
                converted,
                lead_hours=lead_hours,
                dt_hours=dt_hours,
                lead_time_days=lead_time_days,
                agg_mode=agg_mode,
            )
            for local_i, global_i in enumerate(cluster_indices):
                results[feat_name][global_i, :] = daily_cluster[local_i, :]

    return results


def _build_meteogram(
    *,
    lead_time_days: np.ndarray,
    valid_dates: Sequence[str],
    basin_values: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Build a strict RFC 8259 JSON-safe meteogram dictionary for one basin."""
    hres_tp = basin_values['hres_total_precipitation']
    hres_t2m = basin_values['hres_temperature_2m']
    gc_tp = basin_values['graphcast_total_precipitation']
    return {
        'lead_steps_days': [int(d) for d in lead_time_days],
        'valid_times': list(valid_dates),
        'hres': {
            'precipitation_mm': sanitize_preview_list(hres_tp, decimals=2),
            'accumulated_precipitation_mm': sanitize_preview_list(
                np.cumsum(hres_tp), decimals=2
            ),
            'temperature_c': sanitize_preview_list(hres_t2m, decimals=2),
            'surface_pressure_kpa': sanitize_preview_list(
                basin_values['hres_surface_pressure'], decimals=2
            ),
            'net_solar_radiation_wm2': sanitize_preview_list(
                basin_values['hres_surface_net_solar_radiation'], decimals=1
            ),
            'net_thermal_radiation_wm2': sanitize_preview_list(
                basin_values['hres_surface_net_thermal_radiation'], decimals=1
            ),
        },
        'graphcast': {
            'precipitation_mm': sanitize_preview_list(gc_tp, decimals=2),
            'accumulated_precipitation_mm': sanitize_preview_list(
                np.cumsum(gc_tp), decimals=2
            ),
            'temperature_c': sanitize_preview_list(
                basin_values['graphcast_temperature_2m'], decimals=2
            ),
        },
        'step_precipitation_mm': sanitize_preview_list(hres_tp, decimals=2),
        'temperature_c': sanitize_preview_list(hres_t2m, decimals=2),
    }


def _build_basin_forecast_dataset(  # noqa: PLR0913
    *,
    cid: str,
    area_km2: float,
    centroid_lat: float,
    centroid_lon: float,
    init_date: pd.Timestamp,
    init_time_iso: str,
    lead_time_days: np.ndarray,
    basin_values: Mapping[str, np.ndarray],
    provenance: Mapping[str, Any],
) -> xr.Dataset:
    """Build a single-basin forecast ``xarray.Dataset`` from feature specs."""
    dims_3d = ['basin', 'date', 'lead_time']
    src_datasets = provenance['source_datasets']
    is_dynamical = provenance['source'] == 'dynamical.org'
    data_vars: dict[str, Any] = {}
    for feat_name, spec in FORECAST_FEATURE_SPECS.items():
        src_dataset = src_datasets[spec['model']]
        source_note = (
            f'sourced from dynamical.org stand-in {src_dataset}'
            if is_dynamical
            else f'sourced from {src_dataset}'
        )
        data_vars[feat_name] = (
            dims_3d,
            basin_values[feat_name].astype(np.float32)[None, None, :],
            {
                'units': spec['units'],
                'standard_name': spec['standard_name'],
                'long_name': spec['long_name'],
                'description': f'{spec["description"]} ({source_note})',
                'source_dataset': src_dataset,
            },
        )
    data_vars['area_km2'] = (
        ['basin'],
        np.array([area_km2], dtype=np.float32),
        {'units': 'km2', 'long_name': 'Contributing Drainage Area'},
    )
    data_vars['latitude'] = (
        ['basin'],
        np.array([centroid_lat], dtype=np.float32),
        {'units': 'degrees_north', 'long_name': 'Catchment Outlet Latitude'},
    )
    data_vars['longitude'] = (
        ['basin'],
        np.array([centroid_lon], dtype=np.float32),
        {'units': 'degrees_east', 'long_name': 'Catchment Outlet Longitude'},
    )

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            'basin': [cid],
            'basin_id': ('basin', [cid]),
            'date': pd.DatetimeIndex([init_date]),
            'issue_time': ('date', pd.DatetimeIndex([init_date])),
            'lead_time': lead_time_days,
        },
        attrs={
            'title': f'Real-Time Weather Forecast Inference Store - {cid}',
            'source_platform': provenance['source_platform'],
            'models': provenance['models_label'],
            'hres_source_dataset': src_datasets['hres'],
            'graphcast_source_dataset': src_datasets['graphcast'],
            'initialization_time': init_time_iso,
            'issue_date': init_date.strftime('%Y-%m-%d'),
            'catchment_id': cid,
            'temporal_resolution': '1D',
            'horizon_days': len(lead_time_days),
            'min_valid_coverage_fraction': MIN_VALID_COVERAGE_FRACTION,
            'purpose': 'OpenHydroNet Real-Time Flood Inference',
            'repository': GITHUB_REPO_URL,
            'config_reference': GITHUB_FLOODHUB_CONFIG_URL,
        },
    )
    ds['lead_time'].attrs['units'] = 'days'
    ds['lead_time'].attrs['long_name'] = 'Forecast Lead Time'
    ds['date'].attrs['long_name'] = 'Forecast Issue Time'
    return ds


def _parse_and_dedupe_batch(
    features: Sequence[Mapping[str, Any] | BaseGeometry],
) -> list[tuple[BaseGeometry, dict[str, Any], str, float]]:
    """Parse, validate, and deduplicate batch features by basin ID."""
    by_id: dict[str, tuple[BaseGeometry, dict[str, Any], str, float]] = {}
    for feat in features:
        geom, props, cid = parse_polygon_input(feat)
        area_km2 = validate_positive_area_km2(props, geom, basin_id=cid)
        props['catchment_id'] = cid
        by_id[cid] = (geom, props, cid, area_km2)
    return list(by_id.values())


def _validate_horizon_days(horizon_days: int) -> int:
    """Validate that ``horizon_days`` is an integer in ``[1, 15]``."""
    if (
        isinstance(horizon_days, bool)
        or not isinstance(horizon_days, int)
        or horizon_days <= 0
        or horizon_days > _MAX_HORIZON_DAYS
    ):
        raise ValueError(
            f'horizon_days must be an integer between 1 and'
            f' {_MAX_HORIZON_DAYS}, got {horizon_days!r}.'
        )
    return horizon_days


class ForecastZarrExtractor:
    """Extracts ECMWF HRES and GraphCast forecasts into Zarr v2 stores.

    When explicit ``datasets`` / ``hres_zarr_uri`` / ``graphcast_zarr_uri``
    stores are not supplied, this extractor defaults to dynamical.org
    operational stand-ins: ECMWF IFS ENS control member 0
    (``ecmwf-ifs-ens-forecast-15-day-0-25-degree``) for HRES inputs and
    deterministic ECMWF AIFS (``ecmwf-aifs-single-forecast``) for GraphCast
    inputs.

    Attributes:
        output_dir: Validated local directory where ``forecast_latest.zarr`` is
            written.
    """

    def __init__(
        self,
        output_dir: Path | str | None = None,
        datasets: Mapping[str, xr.Dataset | str | Path] | None = None,
        hres_zarr_uri: str | Path | None = None,
        graphcast_zarr_uri: str | Path | None = None,
    ) -> None:
        """Initialize the forecast Zarr extractor."""
        raw_dir = output_dir if output_dir is not None else FORECAST_DIR
        self.output_dir = validate_output_dir(raw_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._datasets: dict[str, xr.Dataset | str | Path] = dict(
            datasets or {}
        )
        if hres_zarr_uri is not None:
            self._datasets['hres'] = hres_zarr_uri
        if graphcast_zarr_uri is not None:
            self._datasets['graphcast'] = graphcast_zarr_uri

    def _explicit_sources(
        self,
    ) -> tuple[ForecastSource, ForecastSource] | None:
        """Return explicit ``(hres, graphcast)`` sources, or ``None``."""
        hres_src = self._datasets.get('hres', self._datasets.get('ifs'))
        gc_src = self._datasets.get('graphcast')
        if hres_src is None and gc_src is None:
            return None
        if hres_src is None or gc_src is None:
            raise ValueError(
                'Provide both the hres and graphcast forecast sources, or'
                ' neither to use the dynamical.org catalog; got hres='
                f'{hres_src!r}, graphcast={gc_src!r}.'
            )
        return hres_src, gc_src

    def _describe_provenance(self) -> dict[str, Any]:
        """Return accurate provenance labels for the active forecast stores."""
        explicit = self._explicit_sources()
        if explicit is None:
            return {
                'source': 'dynamical.org',
                'source_platform': 'dynamical.org cloud-optimized Zarr',
                'provider': (
                    'ECMWF (IFS ENS control member & AIFS) via dynamical.org'
                ),
                'source_datasets': dict(DYNAMICAL_DATASET_IDS),
                'models': [
                    DYNAMICAL_HRES_DATASET_ID,
                    DYNAMICAL_GRAPHCAST_DATASET_ID,
                ],
                'models_label': (
                    f'{DYNAMICAL_HRES_DATASET_ID} (HRES stand-in) &'
                    f' {DYNAMICAL_GRAPHCAST_DATASET_ID} (GraphCast stand-in)'
                ),
            }

        hres_label = _describe_forecast_source(explicit[0])
        gc_label = _describe_forecast_source(explicit[1])
        return {
            'source': 'explicit',
            'source_platform': 'explicit forecast store',
            'provider': 'user-supplied forecast stores',
            'source_datasets': {'hres': hres_label, 'graphcast': gc_label},
            'models': [hres_label, gc_label],
            'models_label': f'HRES={hres_label}; GraphCast={gc_label}',
        }

    @contextlib.contextmanager
    def _open_forecast_datasets(
        self,
    ) -> Iterator[tuple[xr.Dataset, xr.Dataset]]:
        """Yield opened ``(ds_hres, ds_graphcast)``, closing explicit stores."""
        explicit = self._explicit_sources()
        if explicit is None:
            with _checkout_dynamical_datasets() as datasets:
                yield datasets
            return
        hres_src, gc_src = explicit
        with contextlib.ExitStack() as stack:
            ds_hres = (
                hres_src
                if isinstance(hres_src, xr.Dataset)
                else stack.enter_context(validate_and_open_zarr(hres_src))
            )
            ds_gc = (
                gc_src
                if isinstance(gc_src, xr.Dataset)
                else stack.enter_context(validate_and_open_zarr(gc_src))
            )
            yield ds_hres, ds_gc

    def get_latest_issue_info(self) -> dict[str, Any]:
        """Query the forecast datasets for the latest common init time."""
        provenance = self._describe_provenance()
        with self._open_forecast_datasets() as (ds_hres, ds_graphcast):
            common_dt, latest_hres_time, latest_gc_time = (
                _resolve_common_init_time(ds_hres, ds_graphcast)
            )
        return {
            'status': 'online',
            'source': provenance['source'],
            'source_datasets': provenance['source_datasets'],
            'provider': provenance['provider'],
            'hres_latest_init_time': latest_hres_time.isoformat(),
            'graphcast_latest_init_time': latest_gc_time.isoformat(),
            'latest_issue_date': common_dt.strftime('%Y-%m-%d'),
            'latest_issue_time': common_dt.isoformat(),
            'models': provenance['models'],
            'features': list(FORECAST_FEATURE_SPECS.keys()),
            'max_horizon_days': _MAX_HORIZON_DAYS,
            'temporal_resolution': 'Daily (1D)',
        }

    def fetch_and_archive(  # noqa: PLR0913, PLR0917
        self,
        catchment_feature: Mapping[str, Any] | BaseGeometry,
        basin_id: str | None = None,
        properties: Mapping[str, Any] | None = None,
        horizon_days: int = 10,
        horizon_hours: float | None = None,
        step_interval_hours: int | None = None,
        model: str = 'all',
    ) -> dict[str, Any]:
        """Fetch daily HRES and GraphCast forecasts for a single catchment.

        Uses explicit forecast stores when configured, otherwise defaults to
        dynamical.org stand-ins (IFS ENS control member 0 and AIFS). Supports
        horizons from 1 to 15 days (up to 360 hours).
        """
        if not isinstance(model, str) or model.strip().lower() != 'all':
            raise ValueError(
                f'Unsupported model={model!r}; ForecastZarrExtractor requires'
                " both HRES and GraphCast inference inputs (use model='all')."
            )
        if step_interval_hours is not None and (
            isinstance(step_interval_hours, bool)
            or step_interval_hours != int(_HOURS_PER_DAY)
        ):
            raise ValueError(
                f'Unsupported step_interval_hours={step_interval_hours!r};'
                ' ForecastZarrExtractor only produces daily (24h) aggregates.'
            )

        geom, props, resolved_basin_id = parse_polygon_input(
            catchment_feature, basin_id=basin_id, properties=properties
        )
        max_hours = _MAX_HORIZON_DAYS * _HOURS_PER_DAY
        if horizon_hours is not None:
            if (
                isinstance(horizon_hours, bool)
                or not isinstance(horizon_hours, (int, float))
                or not math.isfinite(horizon_hours)
                or horizon_hours <= 0
                or horizon_hours > max_hours
            ):
                raise ValueError(
                    'horizon_hours must be a finite positive number <='
                    f' {int(max_hours)}, got {horizon_hours!r}.'
                )
            horizon_days = max(1, int(horizon_hours) // int(_HOURS_PER_DAY))
        horizon_days = _validate_horizon_days(horizon_days)

        batch_res = self.fetch_and_archive_batch(
            features=[
                {
                    'type': 'Feature',
                    'id': resolved_basin_id,
                    'geometry': shapely.geometry.mapping(geom),
                    'properties': {
                        **props,
                        'basin_id': resolved_basin_id,
                        'catchment_id': resolved_basin_id,
                    },
                }
            ],
            horizon_days=horizon_days,
        )
        if not batch_res.get('results'):
            raise RuntimeError('Failed to extract real-time forecast data.')

        single_result = dict(batch_res['results'][0])
        single_result.update(
            {
                'master_zarr_path': batch_res['master_zarr_path'],
                'master_zarr_rel_path': batch_res['master_zarr_rel_path'],
                'total_basins_in_master': batch_res['total_basins_in_master'],
            }
        )
        return single_result

    def fetch_and_archive_batch(
        self,
        features: Sequence[Mapping[str, Any] | BaseGeometry],
        horizon_days: int = 10,
        notify_email: str = '',
        server_url: str = DEFAULT_LOCAL_SERVER_URL,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Fetch daily HRES and GraphCast forecasts for multiple catchments.

        Uses explicit forecast stores when configured, otherwise defaults to
        dynamical.org stand-ins (IFS ENS control member 0 and AIFS). Enforces
        the 1-to-15-day horizon cap.
        """
        if not features:
            raise ValueError(
                'No catchment features provided for forecast batch.'
            )
        horizon_days = _validate_horizon_days(horizon_days)
        lead_time_days = np.arange(1, horizon_days + 1, dtype=np.int64)
        parsed_basins = _parse_and_dedupe_batch(features)
        basin_geoms = [(cid, g) for g, _, cid, _ in parsed_basins]

        hres_features = [
            k for k, v in FORECAST_FEATURE_SPECS.items() if v['model'] == 'hres'
        ]
        gc_features = [
            k
            for k, v in FORECAST_FEATURE_SPECS.items()
            if v['model'] == 'graphcast'
        ]

        provenance = self._describe_provenance()
        with self._open_forecast_datasets() as (ds_hres, ds_graphcast):
            init_ts, _, _ = _resolve_common_init_time(ds_hres, ds_graphcast)
            all_extracted = {
                **_extract_model_features_for_basins(
                    ds_hres,
                    target_init=init_ts,
                    basin_geoms=basin_geoms,
                    feature_names=hres_features,
                    lead_time_days=lead_time_days,
                ),
                **_extract_model_features_for_basins(
                    ds_graphcast,
                    target_init=init_ts,
                    basin_geoms=basin_geoms,
                    feature_names=gc_features,
                    lead_time_days=lead_time_days,
                ),
            }

        init_date = pd.Timestamp(init_ts.strftime('%Y-%m-%d'))
        init_time_iso = init_ts.isoformat()
        # Lead k (1 <= k <= K) corresponds to valid date D + (k - 1).
        valid_dates = [
            (init_date + pd.Timedelta(days=int(d) - 1)).strftime('%Y-%m-%d')
            for d in lead_time_days
        ]

        individual_results: list[dict[str, Any]] = []
        combined_datasets: list[xr.Dataset] = []
        for idx, (geom, props, cid, area_km2) in enumerate(parsed_basins):
            check_current_job_cancelled()
            if progress_callback is not None:
                progress_callback(
                    idx + 1,
                    len(parsed_basins),
                    (
                        f'Extracting forecast for {cid}'
                        f' ({idx + 1}/{len(parsed_basins)})'
                    ),
                )
            centroid_lat, centroid_lon = extract_outlet_coords(props, geom)
            basin_vals = {feat: arr[idx] for feat, arr in all_extracted.items()}
            combined_datasets.append(
                _build_basin_forecast_dataset(
                    cid=cid,
                    area_km2=area_km2,
                    centroid_lat=centroid_lat,
                    centroid_lon=centroid_lon,
                    init_date=init_date,
                    init_time_iso=init_time_iso,
                    lead_time_days=lead_time_days,
                    basin_values=basin_vals,
                    provenance=provenance,
                )
            )
            individual_results.append(
                {
                    'status': 'success',
                    'source': provenance['source'],
                    'source_datasets': dict(provenance['source_datasets']),
                    'catchment_id': cid,
                    'name': str(props.get('name') or cid),
                    'area_km2': area_km2,
                    'init_time': init_time_iso,
                    'issue_date': init_date.strftime('%Y-%m-%d'),
                    'horizon_days': horizon_days,
                    'dimensions': ['basin', 'date', 'lead_time'],
                    'features_extracted': list(FORECAST_FEATURE_SPECS.keys()),
                    'meteogram': _build_meteogram(
                        lead_time_days=lead_time_days,
                        valid_dates=valid_dates,
                        basin_values=basin_vals,
                    ),
                }
            )

        unified_path = self.output_dir / FORECAST_LATEST_ZARR_NAME
        master_ds = self._merge_to_master_forecast(
            combined_datasets, unified_path
        )
        size_bytes = dir_size_bytes(unified_path)
        size_mb = round(size_bytes / (1024 * 1024), 3)
        size_kb = round(size_bytes / 1024, 2)
        total_basins = len(master_ds.basin.to_numpy())
        try:
            rel_path = str(unified_path.relative_to(self.output_dir.parent))
        except ValueError:
            rel_path = str(unified_path)

        for res in individual_results:
            res['zarr_path'] = str(unified_path)
            res['zarr_rel_path'] = rel_path
            res['size_kb'] = size_kb

        if notify_email:
            self._send_notification_email(
                notify_email=notify_email,
                server_url=server_url,
                basins_count=len(individual_results),
                init_time=init_time_iso,
                master_path=str(unified_path),
                master_size_mb=size_mb,
                provenance=provenance,
            )

        return {
            'status': 'success',
            'source': provenance['source'],
            'source_datasets': dict(provenance['source_datasets']),
            'batch': len(individual_results) > 1,
            'count': len(individual_results),
            'init_time': init_time_iso,
            'issue_date': init_date.strftime('%Y-%m-%d'),
            'horizon_days': horizon_days,
            'zarr_path': str(unified_path),
            'zarr_rel_path': rel_path,
            'master_zarr_path': str(unified_path),
            'master_zarr_rel_path': rel_path,
            'size_kb': size_kb,
            'master_size_mb': size_mb,
            'total_basins_in_master': total_basins,
            'features': list(FORECAST_FEATURE_SPECS.keys()),
            'results': individual_results,
        }

    def _merge_to_master_forecast(
        self, new_datasets: Sequence[xr.Dataset], master_path: Path
    ) -> xr.Dataset:
        """Merge multi-catchment datasets into the unified forecast store."""
        if not new_datasets:
            raise ValueError('No datasets to merge into forecast store.')

        incoming_batch = (
            new_datasets[0]
            if len(new_datasets) == 1
            else xr.concat(list(new_datasets), dim='basin')
        )
        incoming_batch = normalize_basin_coords(incoming_batch)

        with zarr_path_lock(master_path):
            if master_path.exists():
                with validate_and_open_zarr(master_path) as existing_raw:
                    existing_ds = normalize_basin_coords(existing_raw.load())
                same_dates = np.array_equal(
                    existing_ds.date.to_numpy(), incoming_batch.date.to_numpy()
                )
                same_leads = np.array_equal(
                    existing_ds.lead_time.to_numpy(),
                    incoming_batch.lead_time.to_numpy(),
                )
                ex_init = existing_ds.attrs.get('initialization_time')
                in_init = incoming_batch.attrs.get('initialization_time')
                same_cycle = (
                    ex_init == in_init
                    if (ex_init is not None and in_init is not None)
                    else True
                )
                incoming_basins = {
                    decode_coord(b) for b in incoming_batch.basin.to_numpy()
                }
                existing_basins = [
                    decode_coord(b)
                    for b in existing_ds.basin.to_numpy()
                    if decode_coord(b) not in incoming_basins
                ]
                if same_dates and same_leads and same_cycle and existing_basins:
                    combined = xr.concat(
                        [
                            existing_ds.sel(basin=existing_basins),
                            incoming_batch,
                        ],
                        dim='basin',
                    )
                else:
                    combined = incoming_batch
            else:
                combined = incoming_batch

            combined_attrs = dict(incoming_batch.attrs)
            if combined.sizes.get('basin', 0) > 1:
                combined_attrs['title'] = (
                    'Real-Time Weather Forecast Inference Store (Multi-Basin)'
                )
                combined_attrs.pop('catchment_id', None)
            combined = combined.copy(deep=False)
            combined.attrs = combined_attrs

            chunk_spec: dict[str, int] = {'basin': 1}
            if 'date' in combined.dims:
                chunk_spec['date'] = 1
            if 'lead_time' in combined.dims:
                chunk_spec['lead_time'] = combined.sizes['lead_time']

            atomic_write_zarr_v2(combined, master_path, chunk_spec=chunk_spec)
            return combined

    def _send_notification_email(  # noqa: PLR0913
        self,
        *,
        notify_email: str,
        server_url: str,
        basins_count: int,
        init_time: str,
        master_path: str,
        master_size_mb: float,
        provenance: Mapping[str, Any],
    ) -> None:
        """Send sanitized email notification upon forecast completion."""
        subject = (
            f'[OpenHydroNet] Real-Time Forecast Extracted'
            f' ({basins_count} Basins - {init_time[:10]})'
        )
        src_datasets = provenance['source_datasets']
        features_lines = '\n'.join(
            f'  - {feat}' for feat in FORECAST_FEATURE_SPECS
        )
        safe_url = validate_http_server_url(server_url)
        url_block = (
            f'Web Dashboard:\n--------------\n{safe_url}\n\n'
            if safe_url
            else ''
        )
        text_body = (
            'OpenHydroNet - Real-Time Forecast Extraction Complete\n'
            '============================================================\n\n'
            f'Forecast source: {provenance["provider"]}\n'
            f'  - HRES dataset: {src_datasets["hres"]}\n'
            f'  - GraphCast dataset: {src_datasets["graphcast"]}\n\n'
            'Details:\n'
            '--------\n'
            f'Issue Time: {init_time}\n'
            f'Basins Extracted: {basins_count}\n'
            'Features Included:\n'
            f'{features_lines}\n\n'
            'Storage Location:\n'
            '-----------------\n'
            f'Master Forecast Zarr: {master_path} ({master_size_mb} MB)\n\n'
            f'{url_block}'
            'Best regards,\n'
            'OpenHydroNet Team\n'
        )
        send_email(
            to_email=notify_email,
            subject=subject,
            text_body=text_body,
            html_body=f'<pre>{html.escape(text_body, quote=True)}</pre>',
        )
