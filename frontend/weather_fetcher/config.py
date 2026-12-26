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

"""Model and variable physical metadata and unit conversions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from openhydronet.multimet.timeseries_extractors.hres import (
    ECMWF_OPEN_DATA_BUCKET,
)
from openhydronet.multimet.utils.zonal import MIN_VALID_COVERAGE_FRACTION

if TYPE_CHECKING:
    from collections.abc import Sequence

# Grid and timeline specifications (0.25 deg global grid, +90.0 to -90.0 lat)
N_LAT: int = 721
N_LON: int = 1440
GRID_DEG: float = 0.25
NUM_STEPS: int = 81  # 10 days at 3-hour steps (0, 3, ..., 240 h)
STEP_HOURS: int = 3
MAX_LEAD_HOURS: int = (NUM_STEPS - 1) * STEP_HOURS

# Read-only grid cell centres of the stored 0.25 deg global planes.
GRID_LATS: np.ndarray = np.linspace(90.0, -90.0, N_LAT, dtype=np.float64)
GRID_LATS.setflags(write=False)
GRID_LONS: np.ndarray = np.linspace(
    -180.0, 180.0, N_LON, endpoint=False, dtype=np.float64
)
GRID_LONS.setflags(write=False)

# Metadata and synchronization constants
STAC_CATALOG_URL: str = 'https://stac.dynamical.org/catalog.json'
RUN_METADATA_FILE: str = 'latest_dynamical_meta.json'
SYNC_STATUS_FILE: str = 'sync_status.json'
KEEP_PREVIOUS_RUNS: int = 1
MIN_VALID_RESAMPLE_FRACTION: float = MIN_VALID_COVERAGE_FRACTION
MSLP_OFFSET_HPA: float = 1000.0

_KELVIN_AUTODETECT_THRESHOLD: float = 150.0
_KELVIN_OFFSET_C: float = 273.15
_PA_PER_HPA: float = 100.0
_FLOAT16_MAX: float = float(np.finfo(np.float16).max)  # 65504.0

# Lag threshold (days) beyond which a stale NOAA PSL CPC publication logs a
# warning, and maximum age (hours) before refreshing a cached annual NetCDF.
CPC_MAX_PUBLICATION_LAG_DAYS: int = 7
CPC_CACHE_REFRESH_HOURS: float = 6.0

SUPPORTED_MODELS: dict[str, dict[str, str]] = {
    'ecmwf_hres': {
        'id': 'ecmwf_hres',
        'name': 'ECMWF IFS HRES Operational',
        'type': 'physics',
        'resolution': '0.25° Global (9km native)',
        'organization': 'ECMWF',
    },
    'ecmwf_ifs': {
        'id': 'ecmwf_ifs',
        'name': 'ECMWF IFS (ensemble control run)',
        'type': 'physics',
        'resolution': '0.25° Global (9km native)',
        'organization': 'ECMWF',
    },
    'ecmwf_aifs': {
        'id': 'ecmwf_aifs',
        'name': 'ECMWF AIFS',
        'type': 'ai',
        'resolution': '0.25° Global',
        'organization': 'ECMWF',
    },
    'noaa_gfs': {
        'id': 'noaa_gfs',
        'name': 'NOAA GFS',
        'type': 'physics',
        'resolution': '0.25° Global',
        'organization': 'NOAA / NWS',
    },
    'noaa_gefs': {
        'id': 'noaa_gefs',
        'name': 'NOAA GEFS (ensemble control run)',
        'type': 'physics',
        'resolution': '0.25° Global',
        'organization': 'NOAA / NWS',
    },
    'noaa_hrrr': {
        'id': 'noaa_hrrr',
        'name': 'NOAA HRRR (CONUS 3km)',
        'type': 'physics',
        'resolution': '3 km CONUS',
        'organization': 'NOAA / NWS',
    },
    'nasa_imerg': {
        'id': 'nasa_imerg',
        'name': 'NASA IMERG Early',
        'type': 'observation',
        'resolution': '0.1° Global',
        'organization': 'NASA',
    },
    'noaa_cpc': {
        'id': 'noaa_cpc',
        'name': 'NOAA CPC Global Unified Gauge',
        'type': 'observation',
        'resolution': '0.5° Global',
        'organization': 'NOAA',
    },
}

SUPPORTED_VARIABLES: dict[str, dict[str, Any]] = {
    'precipitation': {
        'id': 'precipitation',
        'name': 'Total Precipitation Rate',
        'unit': 'mm/h',
        'min': 0.0,
        'max': 25.0,
    },
    'accumulated_precip': {
        'id': 'accumulated_precip',
        'name': 'Precipitation Accumulated Since Forecast Start',
        'unit': 'mm',
        'min': 0.0,
        'max': 250.0,
    },
    'temperature': {
        'id': 'temperature',
        'name': '2m Ambient Temperature',
        'unit': '°C',
        'min': -40.0,
        'max': 45.0,
    },
    'wind': {
        'id': 'wind',
        'name': '10m Surface Wind Velocity',
        'unit': 'm/s',
        'min': 0.0,
        'max': 40.0,
    },
    'pressure': {
        'id': 'pressure',
        'name': 'Mean Sea Level Pressure',
        'unit': 'hPa',
        'min': 960.0,
        'max': 1040.0,
    },
}

# Stream suffix -> dynamical.org variable name
STREAM_VARIABLES: dict[str, str] = {
    'precip': 'precipitation_surface',
    'temp': 'temperature_2m',
    'mslp': 'pressure_reduced_to_mean_sea_level',
    'u10': 'wind_u_10m',
    'v10': 'wind_v_10m',
}

# Physical variable -> suffix of the binary stream that holds it
STREAM_SUFFIX: dict[str, str] = {
    'precipitation': 'precip',
    'accumulated_precip': 'precip',
    'temperature': 'temp',
    'pressure': 'mslp',
}

# Human-readable upstream source per ``DYNAMICAL_MODELS[...]["source"]``.
SOURCE_LABELS: dict[str, str] = {
    'dynamical': 'dynamical.org',
    'dynamical_analysis': 'dynamical.org',
    'ecmwf_open_data': f'gs://{ECMWF_OPEN_DATA_BUCKET}',
    'noaa_psl_cpc': 'NOAA PSL (downloads.psl.noaa.gov)',
}

DYNAMICAL_MODELS: dict[str, dict[str, Any]] = {
    'ecmwf_hres': {
        'dataset': 'ecmwf-ifs-hres-0-25-degree',
        'title': 'ECMWF IFS HRES Operational (0.25°)',
        'source': 'ecmwf_open_data',
        'streams': ('precip', 'temp', 'mslp', 'u10', 'v10'),
    },
    'ecmwf_ifs': {
        'dataset': 'ecmwf-ifs-ens-forecast-15-day-0-25-degree',
        'title': 'ECMWF IFS ENS control member (0.25°)',
        'source': 'dynamical',
        'ensemble_member': 0,
        'streams': ('precip', 'temp', 'mslp', 'u10', 'v10'),
    },
    'ecmwf_aifs': {
        'dataset': 'ecmwf-aifs-single-forecast',
        'title': 'ECMWF AIFS Single (0.25°)',
        'source': 'dynamical',
        'streams': ('precip', 'temp', 'mslp', 'u10', 'v10'),
    },
    'noaa_gfs': {
        'dataset': 'noaa-gfs-forecast',
        'title': 'NOAA GFS (0.25°)',
        'source': 'dynamical',
        'streams': ('precip', 'temp', 'mslp', 'u10', 'v10'),
    },
    'noaa_gefs': {
        'dataset': 'noaa-gefs-forecast-35-day',
        'title': 'NOAA GEFS ENS control member (0.25°)',
        'source': 'dynamical',
        'ensemble_member': 0,
        'streams': ('precip', 'temp', 'mslp', 'u10', 'v10'),
    },
    'noaa_hrrr': {
        'dataset': 'noaa-hrrr-forecast-48-hour',
        'title': 'NOAA HRRR CONUS (3 km)',
        'source': 'dynamical',
        'streams': ('precip', 'temp', 'mslp', 'u10', 'v10'),
    },
    'nasa_imerg': {
        'dataset': 'nasa-imerg-analysis-early',
        'title': 'NASA GPM IMERG Early Analysis (0.10°)',
        'source': 'dynamical_analysis',
        'streams': ('precip',),
    },
    'noaa_cpc': {
        'dataset': 'noaa-cpc-unified-gauge-precip',
        'title': 'NOAA CPC Unified Global Gauge Precip (0.50°)',
        'source': 'noaa_psl_cpc',
        'streams': ('precip',),
    },
}

# Derived tables anchored on DYNAMICAL_MODELS (single source of truth).
DEFAULT_SYNC_MODELS: tuple[str, ...] = tuple(DYNAMICAL_MODELS)

RUN_DATASET_TO_MODEL: dict[str, str] = {
    cfg['dataset'].replace('-', '_'): model_key
    for model_key, cfg in DYNAMICAL_MODELS.items()
}


def _build_stream_files() -> tuple[tuple[str, str, bool], ...]:
    """Build ``(stream_id, file_name, is_precip)`` entries for all models."""
    entries: list[tuple[str, str, bool]] = []
    for model_key, cfg in DYNAMICAL_MODELS.items():
        entries.extend(
            (
                f'{model_key}_{stream}',
                f'{model_key}_{stream}.bin',
                stream == 'precip',
            )
            for stream in cfg['streams']
        )
    return tuple(entries)


# (stream id, file name, is precipitation)
STREAM_FILES: tuple[tuple[str, str, bool], ...] = _build_stream_files()

MODEL_NATIVE_LEAD_HOURS: dict[str, tuple[int, ...]] = {
    'ecmwf_hres': tuple(list(range(0, 145, 3)) + list(range(150, 241, 6))),
    'ecmwf_ifs': tuple(list(range(0, 145, 3)) + list(range(150, 241, 6))),
    'ecmwf_aifs': tuple(range(0, 241, 6)),
    'noaa_gfs': tuple(list(range(121)) + list(range(123, 241, 3))),
    'noaa_gefs': tuple(range(0, 241, 3)),
    'noaa_hrrr': tuple(range(49)),
    'nasa_imerg': tuple(range(0, 241, 3)),
    'noaa_cpc': tuple(range(0, 241, 24)),
}


def output_lead_hours(
    in_leads: Sequence[int],
    max_lead: int = MAX_LEAD_HOURS,
    step: int = STEP_HOURS,
) -> list[int]:
    """Return stored lead hours: unique model leads on 3-hourly steps."""
    return sorted(
        {
            int(h)
            for h in in_leads
            if 0 <= int(h) <= max_lead and int(h) % step == 0
        }
    )


def run_lead_hours(model_key: str, n_steps: int) -> list[int]:
    """Return the lead hours of the first ``n_steps`` stored planes of a model.

    Args:
      model_key: Supported model key (see ``SUPPORTED_MODELS``).
      n_steps: Number of planes stored in the archived binary stream.

    Returns:
      Lead hours (one per plane) derived from the model's native step list.

    Raises:
      KeyError: If ``model_key`` is not a supported model.
      ValueError: If ``n_steps`` exceeds the number of storable planes.
    """
    if model_key not in MODEL_NATIVE_LEAD_HOURS:
        raise KeyError(
            f'Unknown weather model {model_key!r}. Supported:'
            f' {list(MODEL_NATIVE_LEAD_HOURS)}'
        )
    leads = output_lead_hours(MODEL_NATIVE_LEAD_HOURS[model_key])
    if n_steps < 1 or n_steps > len(leads):
        raise ValueError(
            f'{model_key}: cannot label {n_steps} stored planes; the model'
            f' stores between 1 and {len(leads)} planes'
            f' ({leads[0]}..{leads[-1]} h).'
        )
    return leads[:n_steps]


_PRECIP_UNIT_TO_MM_PER_H: dict[str, float] = {
    'kg m-2 s-1': 3600.0,
    'kg m**-2 s**-1': 3600.0,
    'mm/s': 3600.0,
    'mm s-1': 3600.0,
    'mm/h': 1.0,
    'mm/hr': 1.0,
    'mm h-1': 1.0,
    'mm/day': 1.0 / 24.0,
    'mm/d': 1.0 / 24.0,
    'mm day-1': 1.0 / 24.0,
}
_KELVIN_UNITS: frozenset[str] = frozenset({'k', 'kelvin', 'degk', 'deg_k'})
_CELSIUS_UNITS: frozenset[str] = frozenset(
    {
        '°c',
        'degc',
        'deg_c',
        'c',
        'celsius',
        'degree_celsius',
        'degrees_celsius',
    }
)
_PASCAL_UNITS: frozenset[str] = frozenset({'pa', 'pascal'})
_HECTOPASCAL_UNITS: frozenset[str] = frozenset({'hpa', 'mbar', 'millibar'})
_WIND_UNITS: frozenset[str] = frozenset({'m/s', 'm s-1', 'm s**-1', 'm/sec'})


def _normalize_unit(units: str) -> str:
    """Normalize a physical unit string for case-insensitive lookup."""
    return units.strip().lower()


def _convert_precip_to_stored(
    arr: np.ndarray, source_units: str | None
) -> np.ndarray:
    """Convert precipitation rate array to mm/h float32."""
    raw_units = source_units if source_units is not None else 'kg m-2 s-1'
    units_key = _normalize_unit(raw_units)
    if units_key not in _PRECIP_UNIT_TO_MM_PER_H:
        raise ValueError(
            f'Unsupported precipitation units {raw_units!r}; expected one of'
            f' {sorted(_PRECIP_UNIT_TO_MM_PER_H)}'
        )
    scale = _PRECIP_UNIT_TO_MM_PER_H[units_key]
    max_pre_scale = np.float32(_FLOAT16_MAX / scale)
    valid = np.isfinite(arr) & (arr < max_pre_scale)
    clamped = np.where(
        valid, np.maximum(arr, np.float32(0.0)), np.float32(np.nan)
    )
    return clamped * np.float32(scale)


def _convert_mslp_to_stored(
    arr: np.ndarray, source_units: str | None
) -> np.ndarray:
    """Convert mean sea level pressure array to hPa minus offset."""
    raw_units = source_units if source_units is not None else 'Pa'
    units_key = _normalize_unit(raw_units)
    if units_key in _PASCAL_UNITS:
        return arr / np.float32(_PA_PER_HPA) - np.float32(MSLP_OFFSET_HPA)
    if units_key in _HECTOPASCAL_UNITS:
        return arr - np.float32(MSLP_OFFSET_HPA)
    raise ValueError(
        f'Unsupported pressure units {raw_units!r}; expected Pa or hPa.'
    )


def _convert_temp_to_stored(
    arr: np.ndarray, source_units: str | None
) -> np.ndarray:
    """Convert 2 m temperature array to degrees Celsius."""
    if source_units is None:
        finite = arr[np.isfinite(arr)]
        is_kelvin = (
            finite.size > 0
            and float(np.mean(finite)) > _KELVIN_AUTODETECT_THRESHOLD
        )
    else:
        units_key = _normalize_unit(source_units)
        if units_key in _KELVIN_UNITS:
            is_kelvin = True
        elif units_key in _CELSIUS_UNITS:
            is_kelvin = False
        else:
            raise ValueError(
                f'Unsupported temperature units {source_units!r}; expected K or'
                ' degC.'
            )
    return arr - np.float32(_KELVIN_OFFSET_C) if is_kelvin else arr


def to_stored_units(
    stream: str,
    values: object,
    source_units: str | None = None,
) -> np.ndarray:
    """Convert upstream physical units to stored float16 planes.

    Missing or non-finite values (``NaN``, ``±inf``) and values that would
    overflow ``float16`` (``|x| >= 65504.0``) are stored as ``NaN``; finite
    negative precipitation rates (GRIB packing noise) are clamped to ``0.0``.

    Args:
      stream: Stream suffix ('precip', 'temp', 'mslp', 'u10', 'v10').
      values: Input array-like in ``source_units``.
      source_units: Units of ``values`` (matched case-insensitively).
        Precipitation accepts ``kg m-2 s-1`` / ``mm/s`` (default when omitted),
        ``mm/h`` and ``mm/day``; temperature accepts ``K``, ``degC``, and
        ``°C``; pressure accepts ``Pa`` (default) and ``hPa``; wind accepts
        ``m/s``. When omitted for temperature, Kelvin is assumed if the finite
        mean exceeds 150 (no physical 2 m temperature in degC can reach that
        value).

    Returns:
      Float16 NumPy array in stored units (precip in mm/h, temp in degC,
      MSLP in hPa - ``MSLP_OFFSET_HPA``, wind in m/s).

    Raises:
      ValueError: If ``stream`` or ``source_units`` is not recognised.
    """
    arr = np.asarray(values, dtype=np.float32)
    if stream == 'precip':
        arr = _convert_precip_to_stored(arr, source_units)
    elif stream == 'mslp':
        arr = _convert_mslp_to_stored(arr, source_units)
    elif stream == 'temp':
        arr = _convert_temp_to_stored(arr, source_units)
    elif stream in ('u10', 'v10'):
        if (
            source_units is not None
            and _normalize_unit(source_units) not in _WIND_UNITS
        ):
            raise ValueError(
                f'Unsupported wind units {source_units!r}; expected m/s.'
            )
    else:
        raise ValueError(
            f'Unknown stream {stream!r}; expected one of'
            f' {list(STREAM_VARIABLES)}'
        )
    safe = np.where(
        np.isfinite(arr) & (np.abs(arr) < np.float32(_FLOAT16_MAX)),
        arr,
        np.float32(np.nan),
    )
    return safe.astype(np.float16)


def from_stored_units(
    stream: str,
    values: object,
    mslp_offset_hpa: float = MSLP_OFFSET_HPA,
) -> np.ndarray:
    """Restore physical units from stored float16 planes."""
    arr = np.asarray(values, dtype=np.float32)
    if stream == 'mslp':
        return arr + float(mslp_offset_hpa)
    return arr
