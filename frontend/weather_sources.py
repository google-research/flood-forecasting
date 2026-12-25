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
"""Registry of historical weather datasets served by the OpenHydroNet UI.

This module is frontend-only: it describes the archival datasets that
``frontend.historical_zarr`` can extract from (ERA5, CPC, IMERG, ...), where
they live on cloud storage, and which date range they cover. It is independent
of ``frontend.weather_fetcher``, which only deals with real-time forecast feeds.

Temporal coverage is resolved in two ways:

* Stores with a local ``zarr_path`` are probed via reading their consolidated
  ``.zmetadata`` (cached with a bounded thread-safe LRU) and parsed with
  :func:`parse_zarr_metadata_time_extent` (setting ``is_dynamic=True``).
* Otherwise the statically declared ``available_start`` / ``fixed_end`` /
  ``latency_days`` values are used with ``is_dynamic=False``.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
import json
import os
import stat
import threading
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

from frontend._safety import (
    assert_no_symlink_components,
    open_nofollow_regular_fd,
)
from frontend.config import format_gcs_uri_config_hint

if TYPE_CHECKING:
    from collections.abc import Mapping

_DAYS_PER_YEAR: float = 365.25
_DATE_PREFIX_LEN: int = 10
_MAX_ZMETADATA_BYTES: int = 4 << 20
_ZARR_EXTENT_CACHE_SIZE: int = 64

# Environment variables checked live when resolving configured archive URIs.
_URI_ENV_VARS: dict[str, str] = {
    'CPC': 'OPENHYDRONET_CPC_ARCHIVE_URI',
    'IMERG': 'OPENHYDRONET_IMERG_ARCHIVE_URI',
    'ERA5_LAND': 'OPENHYDRONET_ERA5_ARCHIVE_URI',
    'HRES': 'OPENHYDRONET_HRES_ARCHIVE_URI',
}

# Bounded thread-safe cache of successful local .zmetadata lookups keyed on
# (resolved_store, mtime_ns, size, inode).
_ZarrExtentKey = tuple[str, int, int, int]
_ZARR_EXTENT_CACHE: collections.OrderedDict[_ZarrExtentKey, dict[str, Any]] = (
    collections.OrderedDict()
)
_ZARR_EXTENT_LOCK = threading.Lock()


def clear_zarr_extent_cache() -> None:
    """Clear the cached local Zarr time-extent lookups."""
    with _ZARR_EXTENT_LOCK:
        _ZARR_EXTENT_CACHE.clear()


def _env_archive_uri(uri_hint_key: str | None) -> str | None:
    """Resolve the live environment archive URI for ``uri_hint_key``."""
    if not uri_hint_key:
        return None
    env_var = _URI_ENV_VARS.get(uri_hint_key)
    if not env_var:
        return None
    return os.environ.get(env_var, '').strip() or None


def _extract_daily_time_spec(parsed: Any) -> tuple[int, dt.date] | None:  # noqa: ANN401
    """Extract ``(n_timesteps, base_date)`` from parsed ``.zmetadata``."""
    meta = parsed.get('metadata') if isinstance(parsed, dict) else None
    if not isinstance(meta, dict):
        return None
    time_arr = meta.get('time/.zarray')
    time_attrs = meta.get('time/.zattrs')
    if not isinstance(time_arr, dict) or not isinstance(time_attrs, dict):
        return None
    shape = time_arr.get('shape')
    raw_steps = shape[0] if isinstance(shape, list) and shape else None
    raw_units = time_attrs.get('units')
    if (
        isinstance(raw_steps, bool)
        or not isinstance(raw_steps, int)
        or raw_steps <= 0
        or not isinstance(raw_units, str)
    ):
        return None
    normalized = raw_units.strip().lower()
    if not normalized.startswith('days since '):
        return None
    remainder = normalized.removeprefix('days since ').strip()
    if not remainder:
        return None
    base_str = remainder.split(maxsplit=1)[0]
    return raw_steps, dt.date.fromisoformat(base_str[:_DATE_PREFIX_LEN])


def parse_zarr_metadata_time_extent(
    zmetadata_json: str,
) -> dict[str, Any] | None:
    """Parse the daily time extent from consolidated Zarr ``.zmetadata``.

    Consolidated metadata only exposes the ``time`` array shape and its CF
    ``units`` attribute, not the coordinate values. The extent is therefore
    derived under the convention used by xarray-written daily archives: the
    epoch of ``"days since <YYYY-MM-DD>"`` is the first timestamp and the axis
    is contiguous daily, so the last timestamp is ``epoch + (n - 1)`` days.

    Args:
        zmetadata_json: Raw JSON text of the ``.zmetadata`` document.

    Returns:
        ``{"start_date", "end_date", "n_timesteps", "total_years",
        "is_dynamic"}`` or ``None`` when the store has no valid daily CF time
        axis (empty document, missing ``time`` array, out-of-range timestep
        count, or units that are not ``days since``).

    Raises:
        json.JSONDecodeError: If ``zmetadata_json`` is not valid JSON.
        ValueError: If the epoch date in the units attribute is malformed.
    """
    if not zmetadata_json:
        return None
    spec = _extract_daily_time_spec(json.loads(zmetadata_json))
    if spec is None:
        return None
    raw_steps, base_date = spec
    max_steps = (dt.date.max - base_date).days + 1
    if raw_steps > max_steps:
        return None
    end_date = base_date + dt.timedelta(days=raw_steps - 1)
    return {
        'start_date': base_date.isoformat(),
        'end_date': end_date.isoformat(),
        'n_timesteps': raw_steps,
        'total_years': round(raw_steps / _DAYS_PER_YEAR, 1),
        'is_dynamic': True,
    }


def _read_regular_zmetadata(
    store_path: Path,
) -> tuple[str, os.stat_result] | None:
    """Read a bounded regular ``.zmetadata`` file without following symlinks."""
    resolved_store = assert_no_symlink_components(
        store_path, label='zarr store'
    )
    meta_file = resolved_store / '.zmetadata'
    assert_no_symlink_components(meta_file, label='.zmetadata')
    fd = open_nofollow_regular_fd(meta_file)
    try:
        st = os.fstat(fd)
        if st.st_size > _MAX_ZMETADATA_BYTES:
            return None
        with os.fdopen(fd, 'rb') as handle:
            fd = -1
            raw = handle.read(_MAX_ZMETADATA_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_ZMETADATA_BYTES:
        return None
    return raw.decode('utf-8'), st


def query_zarr_extent(zarr_path: str | Path | None) -> dict[str, Any] | None:
    """Read the time extent of a local Zarr store from its ``.zmetadata``.

    Successful lookups are stored in a bounded thread-safe LRU cache keyed on
    ``(resolved_store, mtime_ns, size, inode)``, validating path safety and
    file stat on every call so updates, deletions, or symlink swaps are never
    hidden by stale cache entries. Symlinks, oversized metadata files, remote
    URIs, and corrupt metadata return ``None`` rather than raising.

    Args:
        zarr_path: Path or URI of the Zarr store.

    Returns:
        The parsed extent (see :func:`parse_zarr_metadata_time_extent`) or
        ``None`` when it cannot be determined.
    """
    path_str = os.fspath(zarr_path).strip() if zarr_path is not None else ''
    if not path_str or '://' in path_str:
        return None

    try:
        store_path = Path(path_str)
        resolved_store = assert_no_symlink_components(
            store_path, label='zarr store'
        )
        meta_file = resolved_store / '.zmetadata'
        assert_no_symlink_components(meta_file, label='.zmetadata')
        st = os.lstat(meta_file)
        if not stat.S_ISREG(st.st_mode):
            return None
        cache_key: _ZarrExtentKey = (
            str(resolved_store),
            st.st_mtime_ns,
            st.st_size,
            st.st_ino,
        )
        with _ZARR_EXTENT_LOCK:
            cached = _ZARR_EXTENT_CACHE.get(cache_key)
            if cached is not None:
                _ZARR_EXTENT_CACHE.move_to_end(cache_key)
                return dict(cached)

        read_result = _read_regular_zmetadata(store_path)
        if read_result is None:
            return None
        text, read_st = read_result
        extent = parse_zarr_metadata_time_extent(text)
    except (OSError, ValueError, TypeError, OverflowError):
        return None

    if extent is not None:
        insert_key: _ZarrExtentKey = (
            str(resolved_store),
            read_st.st_mtime_ns,
            read_st.st_size,
            read_st.st_ino,
        )
        with _ZARR_EXTENT_LOCK:
            _ZARR_EXTENT_CACHE[insert_key] = dict(extent)
            _ZARR_EXTENT_CACHE.move_to_end(insert_key)
            while len(_ZARR_EXTENT_CACHE) > _ZARR_EXTENT_CACHE_SIZE:
                _ZARR_EXTENT_CACHE.popitem(last=False)
    return extent


@dataclasses.dataclass(frozen=True)
class WeatherSource:
    """Metadata and temporal coverage of one archival weather dataset.

    Attributes:
        id: Stable identifier used by the API (``/api/weather/sources``).
        name: Human-readable dataset name.
        provider: Producing institution.
        description: One-sentence summary shown in the UI.
        resolution: Native horizontal resolution as displayed text.
        temporal_resolution: Native/derived temporal resolution as displayed
          text.
        available_start: First available date (``YYYY-MM-DD``).
        latency_days: Publication delay used to estimate the last available
          date when no live extent is known.
        fixed_end: Last date of a closed archive (``YYYY-MM-DD``), if any.
        zarr_path: Explicit Zarr store path/URI override, if any. When omitted,
          :meth:`resolved_zarr_path` checks the live environment variable for
          ``uri_hint_key``.
        default_variables: Variables extracted when the caller does not pick
          any.
        citation: Reference to cite for the dataset.
        uri_hint_key: Dataset key passed to
          :func:`frontend.config.format_gcs_uri_config_hint` and used for live
          environment URI resolution (e.g. ``'CPC'``, ``'IMERG'``,
          ``'ERA5_LAND'``, ``'HRES'``).
    """

    id: str
    name: str
    provider: str
    description: str
    resolution: str
    temporal_resolution: str
    available_start: str
    latency_days: int = 5
    fixed_end: str | None = None
    zarr_path: str | None = None
    default_variables: tuple[str, ...] = ()
    citation: str = ''
    uri_hint_key: str | None = None

    def resolved_zarr_path(self) -> str | None:
        """Return explicit ``zarr_path`` or the live env-configured URI."""
        if self.zarr_path:
            cleaned = self.zarr_path.strip()
            if cleaned:
                return cleaned
        return _env_archive_uri(self.uri_hint_key)

    def config_hint(self) -> str:
        """Return setup guidance when no archive URI is configured."""
        if self.resolved_zarr_path() or not self.uri_hint_key:
            return ''
        return format_gcs_uri_config_hint(self.uri_hint_key)

    def get_time_range(
        self, zarr_extent: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return the available date range of this dataset.

        Args:
            zarr_extent: Pre-fetched extent (as returned by
              :func:`query_zarr_extent`). When omitted and a Zarr path is
              configured, the store is queried; if that returns ``None`` the
              declared static coverage is returned with ``is_dynamic=False``.

        Returns:
            ``{"start_date", "end_date", "latency_days", "total_years",
            "is_dynamic"}``. ``is_dynamic`` is ``True`` only when verified
            directly from store ``.zmetadata``.
        """
        resolved_path = self.resolved_zarr_path()
        if zarr_extent is None and resolved_path:
            zarr_extent = query_zarr_extent(resolved_path)
        if zarr_extent is not None:
            return {
                'start_date': zarr_extent['start_date'],
                'end_date': zarr_extent['end_date'],
                'latency_days': 0,
                'total_years': zarr_extent['total_years'],
                'is_dynamic': True,
            }

        if self.fixed_end:
            end_date = self.fixed_end
        else:
            latest = dt.datetime.now(dt.UTC).date() - dt.timedelta(
                days=self.latency_days
            )
            end_date = latest.isoformat()
        start_d = dt.date.fromisoformat(self.available_start)
        end_d = dt.date.fromisoformat(end_date)
        return {
            'start_date': self.available_start,
            'end_date': end_date,
            'latency_days': self.latency_days,
            'total_years': round((end_d - start_d).days / _DAYS_PER_YEAR, 1),
            'is_dynamic': False,
        }

    def to_dict(
        self, zarr_extent: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Serialise the source metadata together with its time range."""
        resolved_path = self.resolved_zarr_path()
        time_range = self.get_time_range(zarr_extent=zarr_extent)
        return {
            'id': self.id,
            'name': self.name,
            'provider': self.provider,
            'description': self.description,
            'resolution': self.resolution,
            'temporal_resolution': self.temporal_resolution,
            'start_date': time_range['start_date'],
            'end_date': time_range['end_date'],
            'latency_days': time_range['latency_days'],
            'total_years': time_range['total_years'],
            'is_dynamic': time_range['is_dynamic'],
            'zarr_path': resolved_path or '',
            'configured': bool(resolved_path),
            'config_hint': self.config_hint(),
            'default_variables': list(self.default_variables),
            'citation': self.citation,
        }


_WEATHER_SOURCES_DICT: dict[str, WeatherSource] = {
    'cpc': WeatherSource(
        id='cpc',
        name='NOAA CPC Global Precipitation',
        provider='NOAA Climate Prediction Center',
        description=(
            'Global daily gauge-based precipitation analysis spanning 1979 to'
            ' present at 0.5° resolution.'
        ),
        resolution='0.50° (~55 km)',
        temporal_resolution='Daily (1D)',
        available_start='1979-01-01',
        default_variables=('cpc_precipitation',),
        citation='Xie et al. (2007), J. Hydrometeorology',
        uri_hint_key='CPC',
    ),
    'imerg': WeatherSource(
        id='imerg',
        name='NASA GPM IMERG Final Run',
        provider='NASA Goddard Space Flight Center',
        description=(
            'Integrated Multi-satellitE Retrievals for GPM precipitation'
            ' spanning 2000 to present at 0.1° resolution.'
        ),
        resolution='0.10° (~10 km)',
        temporal_resolution='Daily (1D) / Half-Hourly',
        available_start='2000-06-01',
        default_variables=('imerg_precipitation',),
        citation='Huffman et al. (2020), NASA GSFC',
        uri_hint_key='IMERG',
    ),
    'era5': WeatherSource(
        id='era5',
        name='ECMWF ERA5 Reanalysis',
        provider='ECMWF / Copernicus Climate Change Service (C3S)',
        description=(
            'Fifth generation ECMWF global atmospheric reanalysis spanning 1950'
            ' to present; default era5land_* extractions read from the'
            ' configured OPENHYDRONET_ERA5_ARCHIVE_URI store.'
        ),
        resolution='0.25° (~28 km)',
        temporal_resolution='Daily (1D) / Hourly',
        available_start='1950-01-01',
        default_variables=(
            'era5land_total_precipitation',
            'era5land_temperature_2m',
            'era5land_surface_pressure',
            'era5land_surface_net_solar_radiation',
            'era5land_surface_net_thermal_radiation',
            'era5land_dewpoint_temperature_2m',
        ),
        citation='Hersbach et al. (2020), QJRMS',
        uri_hint_key='ERA5_LAND',
    ),
    'ifs': WeatherSource(
        id='ifs',
        name='ECMWF IFS HRES (High Resolution)',
        provider='ECMWF Operational Meteorological Archive',
        description=(
            'High-resolution operational deterministic model providing'
            ' surface radiation, temperature, pressure, and precipitation.'
        ),
        resolution='0.10° (~9 km)',
        temporal_resolution='Daily (1D) / 6-Hourly',
        available_start='2016-01-01',
        latency_days=2,
        default_variables=(
            'hres_total_precipitation',
            'hres_temperature_2m',
            'hres_surface_pressure',
            'hres_surface_net_solar_radiation',
            'hres_surface_net_thermal_radiation',
        ),
        citation='ECMWF IFS Documentation (2024)',
        uri_hint_key='HRES',
    ),
    'graphcast': WeatherSource(
        id='graphcast',
        name='GraphCast (DeepMind AI Weather Model)',
        provider='Google DeepMind / ECMWF',
        description=(
            'AI weather forecast model providing archived temperature and'
            ' precipitation forecasts.'
        ),
        resolution='0.25° (~28 km)',
        temporal_resolution='Daily (1D) / 6-Hourly',
        available_start='2019-01-01',
        latency_days=2,
        default_variables=(
            'graphcast_total_precipitation',
            'graphcast_temperature_2m',
        ),
        citation='Lam et al. (2023), Science',
    ),
    'era5-land': WeatherSource(
        id='era5-land',
        name='ECMWF ERA5-Land',
        provider='ECMWF / Copernicus Climate Change Service (C3S)',
        description=(
            'Enhanced land-surface replay of ECMWF ERA5 at 0.10° (~9 km)'
            ' resolution spanning 1950 to present (configured via'
            ' OPENHYDRONET_ERA5_ARCHIVE_URI).'
        ),
        resolution='0.10° (~9 km)',
        temporal_resolution='Daily (1D) / Hourly',
        available_start='1950-01-01',
        latency_days=5,
        default_variables=(
            'era5land_total_precipitation',
            'era5land_temperature_2m',
            'era5land_surface_net_solar_radiation',
            'era5land_dewpoint_temperature_2m',
        ),
        citation='Muñoz-Sabater et al. (2021), Earth System Science Data',
        uri_hint_key='ERA5_LAND',
    ),
    'cerra': WeatherSource(
        id='cerra',
        name='Copernicus CERRA Regional',
        provider='Copernicus Climate Change Service (C3S)',
        description=(
            'High-resolution regional reanalysis for the European domain at'
            ' 5.5 km resolution (1984 to 2021).'
        ),
        resolution='5.5 km',
        temporal_resolution='Daily (1D) / 3-hourly',
        available_start='1984-01-01',
        fixed_end='2021-06-30',
        latency_days=0,
        default_variables=(
            'cerra_total_precipitation',
            'cerra_temperature_2m',
        ),
        citation='Schimanke et al. (2024), QJRMS',
    ),
}
WEATHER_SOURCES: Mapping[str, WeatherSource] = types.MappingProxyType(
    _WEATHER_SOURCES_DICT
)


def get_weather_source(source_id: str = 'era5') -> WeatherSource:
    """Return the registered source for ``source_id`` with live URI resolution.

    Args:
        source_id: Registry key (see :data:`WEATHER_SOURCES`).

    Returns:
        The registered :class:`WeatherSource` metadata object with
        ``zarr_path`` populated from the current environment if configured.

    Raises:
        KeyError: If ``source_id`` is not registered. Unknown identifiers are
          never silently remapped to another dataset.
    """
    if source_id not in WEATHER_SOURCES:
        msg = (
            f'Unknown weather source {source_id!r}; registered sources:'
            f' {sorted(WEATHER_SOURCES)}'
        )
        raise KeyError(msg)
    source = WEATHER_SOURCES[source_id]
    resolved = source.resolved_zarr_path()
    if resolved != source.zarr_path:
        return dataclasses.replace(source, zarr_path=resolved)
    return source


def list_weather_sources() -> list[dict[str, Any]]:
    """Serialise every registered source with its resolved time range."""
    return [source.to_dict() for source in WEATHER_SOURCES.values()]
