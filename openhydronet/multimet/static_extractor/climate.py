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

"""Climate metrics and ERA5 indices computation following Caravan methodology.

Implements pre-extracted basin ERA5-Land Zarr timeseries loading, area-weighted
Level 12 continental ERA5 precomputed climate index loading, and gridded
ERA5-Land Zarr extraction on top of the shared meteorological equations in
:mod:`openhydronet.multimet.utils.climate`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import threading
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Self

import dask
import numpy as np
import pandas as pd
import shapely.geometry
import zarr

from openhydronet.multimet.static_extractor.config import (
    CARAVAN_CLIMATE_ALIASES,
    CARAVAN_CLIMATE_COLUMNS,
    CONTINENT_MAP,
)
from openhydronet.multimet.utils.climate import (
    calculate_fao_pm_pet,
    calculate_knoben_moisture_and_seasonality,
    compute_caravan_climate_metrics,
    depth_to_mm,
    normalize_era5_pet_sign,
    pressure_to_kpa,
    temp_to_celsius,
)
from openhydronet.multimet.utils.gcs import (
    configure_gcp_project,
    download_file_from_gcs,
    is_gcs_path,
    read_bytes_from_gcs,
    validate_gcs_uri,
)
from openhydronet.multimet.utils.storage import (
    open_zarr_store,
    parse_cf_time_coordinate,
    remove_created_cache_files,
)
from openhydronet.multimet.utils.zonal import (
    MIN_VALID_COVERAGE_FRACTION,
    ZonalWeightCalculator,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence
    from types import TracebackType

    import xarray as xr
    from shapely.geometry.base import BaseGeometry

    type _PolygonLike = BaseGeometry | Mapping[str, Any]

__all__ = [
    'CARAVAN_CLIMATE_ALIASES',
    'CARAVAN_CLIMATE_STORED_KEYS',
    'NAN_CLIMATE_METRICS',
    'ERA5ClimateLoader',
    'ERA5GriddedExtractor',
    'ERA5TimeseriesZarrLoader',
    'calculate_fao_pm_pet',
    'calculate_knoben_moisture_and_seasonality',
    'compute_caravan_climate_metrics',
    'compute_climate_metrics_from_dataframe',
    'depth_to_mm',
    'expand_caravan_climate_aliases',
    'is_complete_climate_indices_file',
    'normalize_era5_pet_sign',
    'normalize_zarr_uris',
    'pressure_to_kpa',
    'temp_to_celsius',
]

logger = logging.getLogger(__name__)

_VALID_CONTINENTS: Final[frozenset[str]] = frozenset(CONTINENT_MAP.values())
_CANONICAL_TO_FAO_ALIAS: Final[Mapping[str, str]] = MappingProxyType(
    {canonical: alias for alias, canonical in CARAVAN_CLIMATE_ALIASES.items()}
)
_FAO_AUX_ROLES: Final[tuple[str, ...]] = (
    'd2m',
    'sp',
    'ssr',
    'str',
    'u10',
    'v10',
)
_WEIGHT_EPS: Final[float] = 1e-12
_COVERAGE_TOL: Final[float] = 1e-6

# Keys physically stored in Level 12 continental ``*_climate_indices.txt``.
CARAVAN_CLIMATE_STORED_KEYS: Final[tuple[str, ...]] = tuple(
    k for k in CARAVAN_CLIMATE_COLUMNS if k not in CARAVAN_CLIMATE_ALIASES
)

NAN_CLIMATE_METRICS: Final[Mapping[str, float]] = MappingProxyType(
    {k: float('nan') for k in CARAVAN_CLIMATE_COLUMNS}
)

_VAR_CANDIDATES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType({
    'precip': (
        'era5land_total_precipitation', 'total_precipitation_sum',
        'total_precipitation_24hr', 'total_precipitation', 'prcp', 'precip',
        'tp',
    ),
    'temp': (
        'era5land_temperature_2m', 'temperature_2m_mean', '2m_temperature',
        'temperature_2m', 'temperature', 'temp', 't2m',
    ),
    'pet_era5': (
        'era5land_potential_evaporation_DEPRECATED',
        'potential_evaporation_sum_ERA5_LAND', 'potential_evaporation_sum',
        'potential_evaporation', 'pet_era5', 'pev', 'pet',
    ),
    'pet_fao': (
        'era5land_potential_evaporation_FAO_PENMAN_MONTEITH',
        'potential_evaporation_sum_FAO_PENMAN_MONTEITH', 'pet_fao', 'fao_pet',
    ),
    'd2m': (
        'era5land_dewpoint_temperature_2m', 'dewpoint_temperature_2m_mean',
        'dewpoint_temperature_2m', '2m_dewpoint_temperature', 'd2m',
    ),
    'sp': (
        'era5land_surface_pressure', 'surface_pressure_mean',
        'surface_pressure', 'sp',
    ),
    'ssr': (
        'era5land_surface_net_solar_radiation',
        'surface_net_solar_radiation_mean', 'surface_net_solar_radiation',
        'ssr',
    ),
    'str': (
        'era5land_surface_net_thermal_radiation',
        'surface_net_thermal_radiation_mean', 'surface_net_thermal_radiation',
        'str',
    ),
    'u10': (
        'era5land_u_component_of_wind_10m', 'u_component_of_wind_10m_mean',
        'u_component_of_wind_10m', '10m_u_component_of_wind', 'u10',
    ),
    'v10': (
        'era5land_v_component_of_wind_10m', 'v_component_of_wind_10m_mean',
        'v_component_of_wind_10m', '10m_v_component_of_wind', 'v10',
    ),
})  # fmt: skip


def normalize_zarr_uris(
    zarr_uris: str | Path | Sequence[str | Path] | None,
) -> tuple[str, ...] | None:
    """Normalize a Zarr URI/path, comma-separated string, or sequence."""
    if zarr_uris is None:
        return None
    if isinstance(zarr_uris, Path):
        cleaned = str(zarr_uris).strip()
        return (cleaned,) if cleaned else None
    if isinstance(zarr_uris, str):
        raw = zarr_uris.strip()
        if not raw:
            return None
        if (
            not raw.startswith(('gs://', 'gcs://', 's3://'))
            and Path(raw).expanduser().exists()
        ):
            return (raw,)
        parts = tuple(s.strip() for s in raw.split(',') if s.strip())
        return parts or None
    parts = tuple(str(u).strip() for u in zarr_uris if str(u).strip())
    return parts or None


def _validate_continent_code(continent_code: str) -> str:
    """Ensure ``continent_code`` is one of the 9 HydroBASINS continent codes."""
    if continent_code not in _VALID_CONTINENTS:
        raise ValueError(
            f'Invalid HydroBASINS continent code {continent_code!r}; '
            f'expected one of {sorted(_VALID_CONTINENTS)}.'
        )
    return continent_code


def _is_finite_scalar(val: object) -> bool:
    """Return True if ``val`` is a finite non-boolean numeric value."""
    if isinstance(val, (bool, np.complexfloating)) or not isinstance(
        val, (int, float, np.number, str)
    ):
        return False
    try:
        return bool(np.isfinite(float(val)))
    except (TypeError, ValueError):
        return False


def _get_climate_value(values: Mapping[str, Any], key: str) -> float:
    """Return finite value for ``key``, falling back across FAO-PM aliases."""
    partner = CARAVAN_CLIMATE_ALIASES.get(key, _CANONICAL_TO_FAO_ALIAS.get(key))
    candidates = (key, partner) if partner is not None else (key,)
    for candidate in candidates:
        val = values.get(candidate)
        if _is_finite_scalar(val):
            return float(val)
    return float('nan')


def _resolve_climate_vars(
    available: Collection[str],
    *,
    include_fao_pm: bool = True,
) -> dict[str, str | None]:
    """Map logical meteorological roles to matching column/variable names."""
    resolved: dict[str, str | None] = {}
    for role, candidates in _VAR_CANDIDATES.items():
        if not include_fao_pm and (role == 'pet_fao' or role in _FAO_AUX_ROLES):
            resolved[role] = None
            continue
        resolved[role] = next((c for c in candidates if c in available), None)
    return resolved


def _slice_baseline_window(
    full_dates: pd.DatetimeIndex,
    baseline_years: tuple[int, int] | None,
) -> tuple[int, int, np.ndarray, pd.DatetimeIndex] | None:
    """Compute ``(t_start, t_end, rel_t_indices, date_index)`` for baseline."""
    if baseline_years is None:
        n_dates = len(full_dates)
        return 0, n_dates, np.arange(n_dates, dtype=int), full_dates
    start_y, end_y = baseline_years
    t_indices = np.where(
        (full_dates.year >= start_y) & (full_dates.year <= end_y)
    )[0]
    if len(t_indices) == 0:
        return None
    t_start = int(t_indices[0])
    t_end = int(t_indices[-1]) + 1
    return t_start, t_end, t_indices - t_start, full_dates[t_indices]


def is_complete_climate_indices_file(txt_path: Path) -> bool:
    """Return True if ``txt_path`` is a non-empty JSONL with all stored keys."""
    if not txt_path.is_file() or txt_path.stat().st_size == 0:
        return False
    try:
        with txt_path.open(encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                first_record = json.loads(line)
                if not isinstance(first_record, dict):
                    return False
                return all(
                    k in first_record
                    or (
                        (alias := _CANONICAL_TO_FAO_ALIAS.get(k)) is not None
                        and alias in first_record
                    )
                    for k in CARAVAN_CLIMATE_STORED_KEYS
                )
    except json.JSONDecodeError:
        return False
    return False


def expand_caravan_climate_aliases(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return all 18 Caravan climate columns, filling aliases and NaNs."""
    return {
        key: _get_climate_value(values, key) for key in CARAVAN_CLIMATE_COLUMNS
    }


def _compute_fao_pm_from_df(
    ts_df: pd.DataFrame,
    t_series: pd.Series,
    resolved: Mapping[str, str | None],
    units_map: Mapping[str, str | None],
) -> pd.Series | None:
    """Resolve or compute daily FAO-56 Penman-Monteith PET from a DataFrame."""
    pet_fao_col = resolved['pet_fao']
    if pet_fao_col and not ts_df[pet_fao_col].isna().all():
        fao_mm = depth_to_mm(
            ts_df[pet_fao_col].to_numpy(dtype=float),
            units_map.get(pet_fao_col),
            pet_fao_col,
        )
        clipped = np.where(np.isfinite(fao_mm), np.maximum(fao_mm, 0.0), np.nan)
        return pd.Series(clipped, index=ts_df.index)

    ssr_col, str_col, sp_col, d2m_col, u10_col, v10_col = (
        resolved[role] for role in ('ssr', 'str', 'sp', 'd2m', 'u10', 'v10')
    )
    if (
        ssr_col is None
        or str_col is None
        or sp_col is None
        or d2m_col is None
        or u10_col is None
        or v10_col is None
    ):
        return None
    if any(
        ts_df[c].isna().all()
        for c in (ssr_col, str_col, sp_col, d2m_col, u10_col, v10_col)
    ):
        return None
    ssr_u = units_map.get(ssr_col)
    str_u = units_map.get(str_col)
    if (
        ssr_u is not None
        and str_u is not None
        and str(ssr_u).strip().lower() != str(str_u).strip().lower()
    ):
        raise ValueError(
            f'Mismatched radiation units between {ssr_col!r} ({ssr_u!r}) '
            f'and {str_col!r} ({str_u!r}).'
        )
    rad_units = ssr_u or str_u or 'W/m^2'
    pet = calculate_fao_pm_pet(
        surface_pressure_kpa=pd.Series(
            pressure_to_kpa(
                ts_df[sp_col].to_numpy(dtype=float),
                units_map.get(sp_col),
                sp_col,
            ),
            index=ts_df.index,
        ),
        temperature_2m_c=t_series,
        dewpoint_temperature_2m_c=pd.Series(
            temp_to_celsius(
                ts_df[d2m_col].to_numpy(dtype=float),
                units_map.get(d2m_col),
                d2m_col,
            ),
            index=ts_df.index,
        ),
        u_component_of_wind_10m=ts_df[u10_col],
        v_component_of_wind_10m=ts_df[v10_col],
        surface_net_solar_radiation_mean=ts_df[ssr_col],
        surface_net_thermal_radiation_mean=ts_df[str_col],
        radiation_units=rad_units,
    )
    return pet if isinstance(pet, pd.Series) else pd.Series(pet, ts_df.index)


def compute_climate_metrics_from_dataframe(
    timeseries_df: pd.DataFrame,
    baseline_years: tuple[int, int] | None = (1981, 2020),
    units_map: Mapping[str, str | None] | None = None,
    *,
    include_fao_pm: bool = True,
) -> dict[str, float]:
    """Compute the 18 Caravan climate indices from a daily basin DataFrame."""
    if timeseries_df is None or timeseries_df.empty:
        raise ValueError('timeseries_df must be a non-empty DataFrame.')

    resolved = _resolve_climate_vars(
        timeseries_df.columns, include_fao_pm=include_fao_pm
    )
    p_col, t_col = resolved['precip'], resolved['temp']
    if not p_col or not t_col:
        raise ValueError(
            'timeseries_df is missing required precipitation/temperature '
            f'columns (found {list(timeseries_df.columns)}).'
        )

    ts_df = timeseries_df
    if not isinstance(ts_df.index, pd.DatetimeIndex):
        ts_df = ts_df.copy()
        ts_df.index = pd.to_datetime(ts_df.index)

    if baseline_years is not None:
        sliced = ts_df.loc[
            (ts_df.index.year >= baseline_years[0])
            & (ts_df.index.year <= baseline_years[1])
        ]
        if sliced.empty:
            return dict(NAN_CLIMATE_METRICS)
        ts_df = sliced

    if ts_df[p_col].isna().all():
        return dict(NAN_CLIMATE_METRICS)

    u_map = units_map or {}
    p_series = pd.Series(
        depth_to_mm(
            ts_df[p_col].to_numpy(dtype=float), u_map.get(p_col), p_col
        ),
        index=ts_df.index,
    )
    t_series = pd.Series(
        temp_to_celsius(
            ts_df[t_col].to_numpy(dtype=float), u_map.get(t_col), t_col
        ),
        index=ts_df.index,
    )

    pet_era5_col = resolved['pet_era5']
    pet_era5_series: pd.Series | None = None
    if pet_era5_col and not ts_df[pet_era5_col].isna().all():
        era5_mm = depth_to_mm(
            ts_df[pet_era5_col].to_numpy(dtype=float),
            u_map.get(pet_era5_col),
            pet_era5_col,
        )
        pet_era5_series = pd.Series(
            normalize_era5_pet_sign(era5_mm), index=ts_df.index
        )

    pet_fao_series = (
        _compute_fao_pm_from_df(ts_df, t_series, resolved, u_map)
        if include_fao_pm
        else None
    )
    return compute_caravan_climate_metrics(
        precipitation=p_series,
        temperature=t_series,
        pet_era5=pet_era5_series,
        pet_fao=pet_fao_series,
    )


def _decode_basin_id(raw: object) -> str:
    """Decode byte-string or scalar basin identifiers into UTF-8 strings."""
    if isinstance(raw, (bytes, np.bytes_)):
        return raw.decode('utf-8')
    return str(raw)


class ERA5TimeseriesZarrLoader:
    """Load pre-extracted basin-level ERA5-Land daily series from Zarr."""

    def __init__(self, zarr_uris: str | Path | Sequence[str | Path]) -> None:
        """Open configured ERA5 timeseries Zarr store(s) and index basins."""
        normalized = normalize_zarr_uris(zarr_uris)
        if not normalized:
            raise ValueError(
                'At least one ERA5 timeseries Zarr URI or path must be '
                'provided.'
            )

        self.zarr_uris: list[str] = list(normalized)
        self._stores: list[xr.Dataset] = []
        self._store_basin_dims: list[str] = []
        self._store_time_dims: list[str] = []
        self._store_dates: list[pd.DatetimeIndex] = []
        self._basin_lookup: dict[str, tuple[int, int]] = {}
        self._metrics_cache: dict[
            tuple[str, tuple[int, int] | None], dict[str, float]
        ] = {}

        try:
            for store_idx, uri in enumerate(self.zarr_uris):
                self._open_and_index_store(store_idx, uri)
        except Exception:
            self.close()
            raise

    def _open_and_index_store(self, store_idx: int, uri: str) -> None:
        """Open one timeseries Zarr store and index its basin coordinate."""
        ds = open_zarr_store(uri)
        self._stores.append(ds)
        basin_dim = next(
            (
                d
                for d in ('basin', 'gauge_id', 'catchment_id')
                if d in ds.coords or d in ds.dims
            ),
            None,
        )
        time_dim = next(
            (d for d in ('date', 'time') if d in ds.coords or d in ds.dims),
            None,
        )
        if basin_dim is None or time_dim is None:
            raise ValueError(
                f'ERA5 timeseries Zarr store at {uri!r} must contain a basin '
                "coordinate ('basin' or 'gauge_id') and a time coordinate "
                f"('date' or 'time'); found dims={list(ds.dims)}, "
                f'coords={list(ds.coords)}.'
            )
        basin_vals = [_decode_basin_id(b) for b in ds[basin_dim].to_numpy()]
        dates = pd.DatetimeIndex(
            pd.to_datetime(ds[time_dim].to_numpy()).floor('D')
        )
        self._store_basin_dims.append(basin_dim)
        self._store_time_dims.append(time_dim)
        self._store_dates.append(dates)
        for row_idx, b_id in enumerate(basin_vals):
            if b_id in self._basin_lookup:
                prev_idx, _ = self._basin_lookup[b_id]
                raise ValueError(
                    f'Duplicate basin ID {b_id!r} found across ERA5 '
                    f'timeseries Zarr stores ({self.zarr_uris[prev_idx]!r} '
                    f'and {uri!r}).'
                )
            self._basin_lookup[b_id] = (store_idx, row_idx)

    def close(self) -> None:
        """Close all opened xarray Zarr dataset handles."""
        for ds in self._stores:
            with contextlib.suppress(Exception):
                ds.close()
        self._stores.clear()

    def __enter__(self) -> Self:
        """Enter context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Exit context manager and close open dataset handles."""
        self.close()

    def has_basin(self, basin_id: str) -> bool:
        """Return True if ``basin_id`` exists in any configured Zarr store."""
        return str(basin_id) in self._basin_lookup

    def get_metrics_for_basin(
        self,
        basin_id: str,
        baseline_years: tuple[int, int] | None = (1981, 2020),
    ) -> dict[str, float]:
        """Compute the 18 Caravan climate metrics for a single basin."""
        b_str = str(basin_id)
        cache_key = (b_str, baseline_years)
        if cache_key in self._metrics_cache:
            return dict(self._metrics_cache[cache_key])
        batch = self.get_metrics_for_basins_batch(
            [b_str], baseline_years=baseline_years
        )
        return dict(batch[b_str])

    @staticmethod
    def _load_vars(
        ds_time: xr.Dataset,
        var_list: list[str],
        row_indices: list[int],
        dims: tuple[str, str],
        rel_t: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Materialize a batch of basin x time arrays from ``ds_time``."""
        basin_dim, time_dim = dims
        with dask.config.set(scheduler='threads'):
            computed = (
                ds_time[var_list].isel({basin_dim: row_indices}).compute()
            )
        return {
            c: np.asarray(
                computed[c].transpose(basin_dim, time_dim).to_numpy(),
                dtype=np.float64,
            )[:, rel_t]
            for c in var_list
        }

    def _process_store_batch(
        self,
        store_idx: int,
        items: list[tuple[str, int]],
        baseline_years: tuple[int, int] | None,
        chunk_basins: int,
        results: dict[str, dict[str, float]],
    ) -> None:
        """Compute climate metrics for basins belonging to one store."""
        ds = self._stores[store_idx]
        basin_dim = self._store_basin_dims[store_idx]
        time_dim = self._store_time_dims[store_idx]
        uri = self.zarr_uris[store_idx]

        window = _slice_baseline_window(
            self._store_dates[store_idx], baseline_years
        )
        if window is None:
            logger.warning(
                'ERA5 timeseries Zarr at %s has no dates in '
                'baseline_years=%s; returning NaN.',
                uri,
                baseline_years,
            )
            for b_id, _ in items:
                results[b_id] = dict(NAN_CLIMATE_METRICS)
                self._metrics_cache[(b_id, baseline_years)] = dict(
                    NAN_CLIMATE_METRICS
                )
            return

        t_start, t_end, rel_t, date_index = window
        ds_time = (
            ds
            if baseline_years is None
            else ds.isel({time_dim: slice(t_start, t_end)})
        )
        var_names = list(ds_time.data_vars)
        resolved = _resolve_climate_vars(var_names, include_fao_pm=True)
        p_col, t_col = resolved['precip'], resolved['temp']
        if not p_col or not t_col:
            raise ValueError(
                f'Required ERA5 climate variables (precip/temp) not found in '
                f'{uri}. Available variables: {var_names}'
            )

        pet_fao_col = resolved['pet_fao']
        cols_to_load = [
            c
            for c in (p_col, t_col, resolved['pet_era5'], pet_fao_col)
            if c is not None
        ]
        aux_cols = [resolved[r] for r in _FAO_AUX_ROLES]
        has_all_aux = all(c is not None for c in aux_cols)
        if pet_fao_col is None and has_all_aux:
            cols_to_load.extend(c for c in aux_cols if c is not None)

        units_map = {
            c: dict(ds_time[c].attrs).get('units') for c in cols_to_load
        }
        items_sorted = sorted(items, key=lambda x: x[1])
        step = max(1, int(chunk_basins))
        dims = (basin_dim, time_dim)
        for offset in range(0, len(items_sorted), step):
            batch_items = items_sorted[offset : offset + step]
            row_indices = [r_idx for _, r_idx in batch_items]
            loaded = self._load_vars(
                ds_time, cols_to_load, row_indices, dims, rel_t
            )

            if (
                pet_fao_col is not None
                and has_all_aux
                and np.any(np.all(np.isnan(loaded[pet_fao_col]), axis=1))
            ):
                aux_only = [
                    c for c in aux_cols if c is not None and c not in loaded
                ]
                if aux_only:
                    for c in aux_only:
                        units_map[c] = dict(ds_time[c].attrs).get('units')
                    loaded.update(
                        self._load_vars(
                            ds_time, aux_only, row_indices, dims, rel_t
                        )
                    )

            for i, (b_id, _) in enumerate(batch_items):
                df_basin = pd.DataFrame(
                    {c: loaded[c][i] for c in loaded}, index=date_index
                )
                metrics = compute_climate_metrics_from_dataframe(
                    df_basin,
                    baseline_years=None,
                    units_map=units_map,
                    include_fao_pm=True,
                )
                results[b_id] = metrics
                self._metrics_cache[(b_id, baseline_years)] = dict(metrics)

    def get_metrics_for_basins_batch(
        self,
        basin_ids: Sequence[str],
        baseline_years: tuple[int, int] | None = (1981, 2020),
        chunk_basins: int = 512,
    ) -> dict[str, dict[str, float]]:
        """Compute the 18 Caravan climate metrics for a batch of basins."""
        results: dict[str, dict[str, float]] = {}
        by_store: dict[int, list[tuple[str, int]]] = {}

        for raw_id in basin_ids:
            b_id = str(raw_id)
            cache_key = (b_id, baseline_years)
            if cache_key in self._metrics_cache:
                results[b_id] = dict(self._metrics_cache[cache_key])
                continue
            if b_id not in self._basin_lookup:
                raise KeyError(
                    f'Basin {b_id!r} not found in any configured ERA5 '
                    f'timeseries Zarr store ({self.zarr_uris}).'
                )
            s_idx, r_idx = self._basin_lookup[b_id]
            by_store.setdefault(s_idx, []).append((b_id, r_idx))

        for s_idx, items in by_store.items():
            self._process_store_batch(
                s_idx, items, baseline_years, chunk_basins, results
            )
        return results


class ERA5ClimateLoader:
    """Load and aggregate Level 12 precomputed ERA5 climate index tables."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        gcs_source_uri: str | None = None,
        *,
        no_download: bool = False,
    ) -> None:
        """Initialize local cache or in-memory GCS climate table loader."""
        self.no_download = bool(no_download)
        if cache_dir is not None and is_gcs_path(cache_dir):
            if not gcs_source_uri:
                gcs_source_uri = str(cache_dir)
            cache_dir = None

        self.gcs_source_uri = (
            gcs_source_uri.rstrip('/') if gcs_source_uri else None
        )
        self._created_cache_dir: bool = False
        self.created_cache_files: set[Path] = set()

        if self.no_download or (
            cache_dir is None and self.gcs_source_uri is not None
        ):
            self.no_download = True
            self.cache_dir = Path(cache_dir) if cache_dir else None
            if self.gcs_source_uri is None and (
                self.cache_dir is None or not self.cache_dir.exists()
            ):
                raise ValueError(
                    'gcs_source_uri (or an existing cache_dir) must be '
                    'explicitly provided when no_download=True.'
                )
        else:
            if not cache_dir:
                raise ValueError('cache_dir must be explicitly provided.')
            self.cache_dir = Path(cache_dir)
            self._created_cache_dir = not self.cache_dir.exists()
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.loaded_continents: set[str] = set()
        self.records: dict[int, dict[str, Any]] = {}
        self._load_lock = threading.RLock()

    def clean_created_cache(self) -> None:
        """Delete only files downloaded by this loader (never user files)."""
        with self._load_lock:
            remove_created_cache_files(
                self.created_cache_files,
                self.cache_dir,
                created_cache_dir=self._created_cache_dir,
            )

    def _is_usable_local_table(self, txt_path: Path) -> bool:
        """Return True if ``txt_path`` exists, is non-empty, and complete."""
        return (
            txt_path.exists()
            and txt_path.stat().st_size > 0
            and (
                not self.gcs_source_uri
                or is_complete_climate_indices_file(txt_path)
            )
        )

    def _download_from_gcs(
        self, continent_code: str, target_file: Path
    ) -> None:
        """Download a continental climate indices file from GCS."""
        _validate_continent_code(continent_code)
        if not self.gcs_source_uri:
            raise FileNotFoundError(
                f'Climate indices file not found at {target_file} and no '
                'gcs_source_uri was provided.'
            )
        gcs_src = f'{self.gcs_source_uri}/{continent_code}_climate_indices.txt'
        download_file_from_gcs(
            source_uri=gcs_src, dest_path=target_file, timeout=120
        )

    def _ensure_file_on_disk(self, continent_code: str) -> Path:
        _validate_continent_code(continent_code)
        if self.cache_dir is None:
            raise ValueError(
                'cache_dir is not configured for local disk storage.'
            )
        txt_path = self.cache_dir / f'{continent_code}_climate_indices.txt'
        existed_before = txt_path.exists()
        if self._is_usable_local_table(txt_path):
            return txt_path
        if existed_before and txt_path.stat().st_size > 0:
            logger.info(
                'Refreshing incomplete local ERA5 climate indices at %s '
                'from %s...',
                txt_path,
                self.gcs_source_uri,
            )

        if not self.gcs_source_uri:
            raise FileNotFoundError(
                f'Continental climate indices file not found at {txt_path}. '
                'Provide a directory containing the climate index files or '
                'specify --gcs-era5-climate-uri.'
            )

        logger.info(
            "Downloading ERA5 climate indices for '%s' from %s...",
            continent_code,
            self.gcs_source_uri,
        )
        self._download_from_gcs(continent_code, txt_path)
        if not existed_before:
            self.created_cache_files.add(txt_path)
        return txt_path

    def _parse_climate_lines(
        self, lines: Iterable[str], continent_code: str
    ) -> None:
        count = 0
        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            gid = str(item.get('gauge_id', ''))
            if gid.startswith('hybas_'):
                self.records[int(gid.split('_')[1])] = item
                count += 1
            elif item.get('HYBAS_ID') is not None:
                self.records[int(item['HYBAS_ID'])] = item
                count += 1
        self.loaded_continents.add(continent_code)
        logger.debug(
            "Loaded %d Level 12 climate records for continent '%s'",
            count,
            continent_code,
        )

    def _stream_continent_from_gcs(self, continent_code: str) -> None:
        """Stream a continental climate indices file from GCS into memory."""
        _validate_continent_code(continent_code)
        if not self.gcs_source_uri:
            raise FileNotFoundError(
                f"Cannot stream climate indices for '{continent_code}': no "
                'gcs_source_uri was provided.'
            )
        gcs_src = f'{self.gcs_source_uri}/{continent_code}_climate_indices.txt'
        logger.info(
            "Streaming ERA5 climate indices for '%s' in memory from %s...",
            continent_code,
            gcs_src,
        )
        raw_text = read_bytes_from_gcs(gcs_src).decode('utf-8')
        self._parse_climate_lines(raw_text.splitlines(), continent_code)

    def ensure_continent(self, continent_code: str) -> None:
        """Ensure continental climate records are loaded in memory."""
        _validate_continent_code(continent_code)
        if continent_code in self.loaded_continents:
            return

        with self._load_lock:
            if continent_code in self.loaded_continents:
                return
            if self.no_download:
                if self.cache_dir is not None:
                    local_txt = (
                        self.cache_dir / f'{continent_code}_climate_indices.txt'
                    )
                    if self._is_usable_local_table(local_txt):
                        with local_txt.open(encoding='utf-8') as f:
                            self._parse_climate_lines(f, continent_code)
                        return
                self._stream_continent_from_gcs(continent_code)
                return

            txt_path = self._ensure_file_on_disk(continent_code)
            with txt_path.open(encoding='utf-8') as f:
                self._parse_climate_lines(f, continent_code)

    @staticmethod
    def _continents_for(hybas_ids: Sequence[int]) -> set[str]:
        """Map HYBAS_IDs to continent codes via their leading digit."""
        needed: set[str] = set()
        for hid in hybas_ids:
            first_digit = int(str(int(hid))[0])
            if first_digit not in CONTINENT_MAP:
                raise ValueError(
                    f'Unrecognized continent prefix {first_digit} in '
                    f'HYBAS_ID {hid}.'
                )
            needed.add(CONTINENT_MAP[first_digit])
        return needed

    def get_indices_table(self, hybas_ids: Sequence[int]) -> pd.DataFrame:
        """Return Level 12 Caravan climate indices for sub-basins as a table."""
        ids = [int(h) for h in hybas_ids]
        for continent in sorted(self._continents_for(ids)):
            self.ensure_continent(continent)

        rows = [
            expand_caravan_climate_aliases(self.records.get(hid, {}))
            for hid in ids
        ]
        table = pd.DataFrame(
            rows, columns=list(CARAVAN_CLIMATE_COLUMNS), dtype=float
        )
        table.index = pd.Index(ids, name='HYBAS_ID', dtype='int64')
        return table

    def get_indices_for_subbasins(
        self, hybas_ids: Sequence[int], weights: Sequence[float]
    ) -> dict[str, float]:
        """Compute area-weighted ERA5 climate indices for Level 12 units."""
        for continent in sorted(self._continents_for(hybas_ids)):
            self.ensure_continent(continent)

        total_requested_w = sum(float(w) for w in weights)
        valid_weights: list[float] = []
        valid_records: list[dict[str, Any]] = []
        for hid, w in zip(hybas_ids, weights, strict=True):
            if hid in self.records:
                valid_records.append(self.records[hid])
                valid_weights.append(float(w))

        if (
            not valid_records
            or total_requested_w <= 0
            or sum(valid_weights) == 0
        ):
            return expand_caravan_climate_aliases({})

        norm_w = np.asarray(valid_weights, dtype=float) / total_requested_w
        raw_res: dict[str, float] = {}
        for k in CARAVAN_CLIMATE_STORED_KEYS:
            vals = np.array(
                [_get_climate_value(r, k) for r in valid_records], dtype=float
            )
            finite = np.isfinite(vals)
            valid_cov = float(np.sum(norm_w[finite])) if np.any(finite) else 0.0
            if valid_cov >= (MIN_VALID_COVERAGE_FRACTION - _COVERAGE_TOL):
                raw_res[k] = float(
                    np.sum(vals[finite] * norm_w[finite]) / valid_cov
                )
            else:
                raw_res[k] = float('nan')

        return expand_caravan_climate_aliases(raw_res)


def _weighted_nanmean(cells: np.ndarray, w_matrix: np.ndarray) -> np.ndarray:
    """Compute area-weighted spatial mean honoring coverage threshold."""
    out = np.full((cells.shape[0],), np.nan, dtype=np.float64)
    if float(np.sum(w_matrix)) <= _WEIGHT_EPS:
        return out
    finite = np.isfinite(cells)
    w_sum = np.sum(np.where(finite, w_matrix, 0.0), axis=1)
    num = np.sum(np.where(finite, cells * w_matrix, 0.0), axis=1)
    valid = (w_sum > _WEIGHT_EPS) & (
        w_sum >= (MIN_VALID_COVERAGE_FRACTION - _COVERAGE_TOL)
    )
    return np.divide(num, w_sum, out=out, where=valid)


class ERA5GriddedExtractor:
    """Recalculate Caravan climate metrics from a gridded ERA5 Zarr store."""

    def __init__(self, zarr_uri: str | Path) -> None:
        """Configure gridded ERA5 Zarr location."""
        if not zarr_uri:
            raise ValueError('zarr_uri must be explicitly provided.')
        self.zarr_uri = str(zarr_uri)
        self._ds: zarr.Group | None = None
        self._lats: np.ndarray | None = None
        self._lons: np.ndarray | None = None
        self._dlat: float = 0.1
        self._dlon: float = 0.1

    def _open_dataset(self) -> zarr.Group:
        if self._ds is not None:
            return self._ds

        if is_gcs_path(self.zarr_uri):
            self.zarr_uri = validate_gcs_uri(self.zarr_uri)
            configure_gcp_project()
        logger.info('Opening gridded ERA5 Zarr store at: %s', self.zarr_uri)
        self._ds = zarr.open_group(self.zarr_uri, mode='r')
        lat_key = next((k for k in ('latitude', 'lat') if k in self._ds), None)
        lon_key = next((k for k in ('longitude', 'lon') if k in self._ds), None)
        if lat_key is None or lon_key is None:
            raise KeyError(
                f'Latitude/Longitude coordinates not found in {self.zarr_uri}'
            )

        self._lats = np.asarray(self._ds[lat_key][:], dtype=np.float64)
        self._lons = np.asarray(self._ds[lon_key][:], dtype=np.float64)
        self._dlat = (
            abs(float(self._lats[1] - self._lats[0]))
            if len(self._lats) > 1
            else 0.1
        )
        self._dlon = (
            abs(float(self._lons[1] - self._lons[0]))
            if len(self._lons) > 1
            else 0.1
        )
        return self._ds

    def compute_zonal_weights(
        self,
        polygon: _PolygonLike,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute full-basin-normalized area-intersection grid weights."""
        self._open_dataset()
        geom = (
            polygon
            if hasattr(polygon, 'bounds')
            else shapely.geometry.shape(polygon)
        )
        if self._lats is None or self._lons is None:
            raise RuntimeError('Gridded ERA5 coordinates were not initialized.')
        calc = ZonalWeightCalculator(
            self._lats,
            self._lons,
            cell_res_lat=self._dlat,
            cell_res_lon=self._dlon,
        )
        lat_idx, lon_idx, weights = calc.compute_weights('_poly', geom)
        return (
            lat_idx.astype(int),
            lon_idx.astype(int),
            weights.astype(np.float64),
        )

    def extract_climate_metrics_for_polygon(
        self,
        polygon: _PolygonLike,
        baseline_years: tuple[int, int] | None = (1981, 2020),
        *,
        include_fao_pm: bool = True,
    ) -> dict[str, float]:
        """Extract daily gridded series and compute Caravan climate metrics."""
        batch_res = self.extract_climate_metrics_for_polygons_batch(
            [(polygon, '_single_catchment')],
            baseline_years=baseline_years,
            include_fao_pm=include_fao_pm,
        )
        return batch_res['_single_catchment']

    def _reduce_gridded_chunks(  # noqa: PLR0913 - internal chunked reducer
        self,
        ds: zarr.Group,
        resolved: Mapping[str, str | None],
        rel_specs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
        bounds: tuple[int, int, int, int, int, int],
        chunk_days: int,
        *,
        can_compute_fao_pet: bool,
    ) -> dict[str, np.ndarray]:
        """Stream one 3D variable chunk at a time to bound peak memory."""
        t_start, t_end, min_lat, max_lat, min_lon, max_lon = bounds
        total_span = t_end - t_start
        num_valid = len(rel_specs)

        active_roles = [
            role
            for role in ('precip', 'temp', 'pet_fao', 'pet_era5')
            if resolved[role] is not None
        ]
        if can_compute_fao_pet:
            active_roles.extend(_FAO_AUX_ROLES)

        daily_raw: dict[str, np.ndarray] = {
            role: np.full((num_valid, total_span), np.nan, dtype=np.float64)
            for role in active_roles
        }

        def _reduce_one(
            role: str, b_start: int, b_end: int, rel_slice: slice
        ) -> None:
            var_name = resolved[role]
            if var_name is None:
                return
            block = np.asarray(
                ds[var_name][b_start:b_end, min_lat:max_lat, min_lon:max_lon]
            )
            target = daily_raw[role]
            for i, (_, r_lat, r_lon, w_matrix) in enumerate(rel_specs):
                target[i, rel_slice] = _weighted_nanmean(
                    block[:, r_lat, r_lon], w_matrix
                )

        step = max(1, int(chunk_days))
        primary_rest = [
            r for r in ('precip', 'temp', 'pet_era5') if resolved[r] is not None
        ]
        for offset in range(0, total_span, step):
            b_start = t_start + offset
            b_end = min(t_end, b_start + step)
            rel_slice = slice(offset, offset + (b_end - b_start))

            # Reduce precomputed FAO-PM PET first so any basin with all-NaN
            # reduced coverage (including <80% partial coverage) triggers aux.
            if 'pet_fao' in daily_raw:
                _reduce_one('pet_fao', b_start, b_end, rel_slice)

            need_fao_aux = can_compute_fao_pet and (
                'pet_fao' not in daily_raw
                or bool(
                    np.any(
                        np.all(
                            np.isnan(daily_raw['pet_fao'][:, rel_slice]), axis=1
                        )
                    )
                )
            )
            for role in primary_rest:
                _reduce_one(role, b_start, b_end, rel_slice)
            if need_fao_aux:
                for role in _FAO_AUX_ROLES:
                    _reduce_one(role, b_start, b_end, rel_slice)

        return daily_raw

    def _warn_missing_pet_bands(
        self,
        resolved: Mapping[str, str | None],
        *,
        include_fao_pm: bool,
        can_compute_fao_pet: bool,
    ) -> None:
        """Log warnings when FAO-PM or native ERA5-Land PET bands are absent."""
        if (
            include_fao_pm
            and resolved['pet_fao'] is None
            and not can_compute_fao_pet
        ):
            logger.warning(
                'No FAO-56 Penman-Monteith PET variable or full meteorological '
                'bands found in %s; unsuffixed and *_FAO_PM PET attributes '
                'will be NaN.',
                self.zarr_uri,
            )
        if resolved['pet_era5'] is None:
            logger.warning(
                'No native ERA5-Land potential evaporation variable found in '
                '%s; *_ERA5_LAND PET attributes will be NaN.',
                self.zarr_uri,
            )

    def _collect_polygon_specs(
        self, polygons: list[tuple[_PolygonLike, str]]
    ) -> tuple[
        dict[str, dict[str, float]],
        list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    ]:
        """Compute zonal weights for each polygon, setting empty ones to NaN."""
        results: dict[str, dict[str, float]] = {}
        valid_specs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        for poly, cid in polygons:
            lat_idx, lon_idx, weights = self.compute_zonal_weights(poly)
            if len(weights) == 0:
                logger.warning(
                    "Catchment polygon '%s' does not intersect gridded ERA5 "
                    'coordinate domain at %s; returning NaN.',
                    cid,
                    self.zarr_uri,
                )
                results[cid] = dict(NAN_CLIMATE_METRICS)
            else:
                valid_specs.append(
                    (cid, lat_idx, lon_idx, weights.reshape(1, -1))
                )
        return results, valid_specs

    def extract_climate_metrics_for_polygons_batch(
        self,
        polygons: list[tuple[_PolygonLike, str]],
        baseline_years: tuple[int, int] | None = (1981, 2020),
        chunk_days: int = 365,
        *,
        include_fao_pm: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Extract Caravan climate metrics for a batch of polygons."""
        if not polygons:
            return {}

        ds = self._open_dataset()
        resolved = _resolve_climate_vars(
            set(ds.keys()), include_fao_pm=include_fao_pm
        )
        if not resolved['precip'] or not resolved['temp']:
            raise ValueError(
                'Required climate variables (precip/temp) not found in '
                f'{self.zarr_uri}. Available keys: {list(ds.keys())[:10]}'
            )
        can_compute_fao_pet = include_fao_pm and all(
            resolved[r] is not None for r in _FAO_AUX_ROLES
        )

        time_key = next((k for k in ('time', 'date') if k in ds), None)
        if time_key is None:
            raise KeyError(
                "Time coordinate ('time' or 'date') not found in "
                f'{self.zarr_uri}'
            )
        full_dates = parse_cf_time_coordinate(
            np.asarray(ds[time_key][:]),
            dict(ds[time_key].attrs),
            store_label=self.zarr_uri,
        )
        window = _slice_baseline_window(full_dates, baseline_years)
        if window is None:
            logger.warning(
                'Gridded ERA5 archive at %s contains no records in '
                'baseline_years=%s; returning NaN.',
                self.zarr_uri,
                baseline_years,
            )
            return {cid: dict(NAN_CLIMATE_METRICS) for _, cid in polygons}
        t_start, t_end, rel_t_indices, date_index = window

        results, valid_specs = self._collect_polygon_specs(polygons)
        if not valid_specs:
            return results

        min_lat = min(int(np.min(lat)) for _, lat, _, _ in valid_specs)
        max_lat = max(int(np.max(lat)) for _, lat, _, _ in valid_specs) + 1
        min_lon = min(int(np.min(lon)) for _, _, lon, _ in valid_specs)
        max_lon = max(int(np.max(lon)) for _, _, lon, _ in valid_specs) + 1
        rel_specs = [
            (cid, lat - min_lat, lon - min_lon, w)
            for cid, lat, lon, w in valid_specs
        ]

        daily_raw = self._reduce_gridded_chunks(
            ds,
            resolved,
            rel_specs,
            (t_start, t_end, min_lat, max_lat, min_lon, max_lon),
            chunk_days,
            can_compute_fao_pet=can_compute_fao_pet,
        )
        units_map = {
            v: dict(ds[v].attrs).get('units')
            for v in resolved.values()
            if v is not None
        }
        self._warn_missing_pet_bands(
            resolved,
            include_fao_pm=include_fao_pm,
            can_compute_fao_pet=can_compute_fao_pet,
        )

        for i, (cid, _, _, _) in enumerate(valid_specs):
            if np.all(np.isnan(daily_raw['precip'][i, rel_t_indices])):
                logger.warning(
                    'Gridded ERA5 archive at %s returned all NaNs for '
                    "catchment '%s'.",
                    self.zarr_uri,
                    cid,
                )
                results[cid] = dict(NAN_CLIMATE_METRICS)
                continue

            cols_dict = {
                resolved[role]: arr[i, rel_t_indices]
                for role, arr in daily_raw.items()
                if resolved[role] is not None
            }
            results[cid] = compute_climate_metrics_from_dataframe(
                pd.DataFrame(cols_dict, index=date_index),
                baseline_years=None,
                units_map=units_map,
                include_fao_pm=include_fao_pm,
            )
        return results
