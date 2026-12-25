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
"""Historical weather data extractor and multi-basin Zarr archive generator."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from frontend._zarr_common import (
    SECONDS_PER_DAY,
    atomic_write_zarr_v2,
    convert_variable_units,
    decode_coord,
    dir_size_mb,
    extract_grid_axes,
    extract_outlet_coords,
    normalize_basin_coords,
    parse_polygon_input,
    sanitize_preview_list,
    to_naive_utc_index,
    to_naive_utc_timestamp,
    validate_and_open_zarr,
    validate_output_dir,
    validate_positive_area_km2,
    zarr_path_lock,
)
from frontend.config import (
    GITHUB_REPO_URL,
    HISTORICAL_DIR,
    HISTORICAL_MASTER_ZARR_NAME,
)
from frontend.jobs import check_current_job_cancelled
from frontend.weather_sources import WeatherSource, get_weather_source
from openhydronet.multimet.utils.spatial import slice_coordinates_by_bounds
from openhydronet.multimet.utils.zonal import (
    MIN_VALID_COVERAGE_FRACTION,
    ZonalWeightMatrix,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

_FORECAST_ARRAY_NDIM: int = 2
_PREVIEW_STEPS_LIMIT: int = 60
_SUPPORTED_DAILY_FREQS: frozenset[str] = frozenset({'1d', 'd', 'daily'})

_CANONICAL_VARIABLE_SPECS: dict[str, dict[str, tuple[str, ...]]] = {
    'cpc': {'cpc_precipitation': ('precip', 'total_precipitation')},
    'imerg': {'imerg_precipitation': ('precip', 'total_precipitation')},
    'era5': {
        'era5land_total_precipitation': ('total_precipitation', 'tp'),
        'era5land_temperature_2m': ('temperature_2m', '2m_temperature', 't2m'),
        'era5land_dewpoint_temperature_2m': (
            'dewpoint_temperature_2m',
            'dewpoint_temperature',
            'd2m',
        ),
        'era5land_surface_pressure': ('surface_pressure', 'sp'),
        'era5land_surface_net_solar_radiation': (
            'surface_net_solar_radiation',
            'surface_solar_radiation',
            'ssr',
        ),
        'era5land_surface_net_thermal_radiation': (
            'surface_net_thermal_radiation',
            'str',
        ),
        'era5land_potential_evaporation': ('potential_evaporation', 'pev'),
    },
    'ifs': {
        'hres_total_precipitation': ('total_precipitation', 'tp'),
        'hres_temperature_2m': ('temperature_2m', '2m_temperature', 't2m'),
        'hres_surface_pressure': ('surface_pressure', 'sp'),
        'hres_surface_net_solar_radiation': (
            'surface_net_solar_radiation',
            'ssr',
        ),
        'hres_surface_net_thermal_radiation': (
            'surface_net_thermal_radiation',
            'str',
        ),
    },
    'graphcast': {
        'graphcast_total_precipitation': ('total_precipitation', 'tp'),
        'graphcast_temperature_2m': ('temperature_2m', '2m_temperature', 't2m'),
    },
}


def _expand_source_variable_aliases() -> dict[
    str, dict[str, tuple[str, tuple[str, ...]]]
]:
    """Expand canonical variable specs into lookup maps per weather source."""
    expanded: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = {}
    for source, canonical_map in _CANONICAL_VARIABLE_SPECS.items():
        source_aliases: dict[str, tuple[str, tuple[str, ...]]] = {}
        for canonical, aliases in canonical_map.items():
            candidates = (canonical, *aliases)
            for alias in candidates:
                source_aliases[alias] = (canonical, candidates)
        expanded[source] = source_aliases
    expanded['era5-land'] = expanded['era5']
    return expanded


_SOURCE_VARIABLE_ALIASES = _expand_source_variable_aliases()

_KIND_TO_CANONICAL_UNITS: dict[str, str] = {
    'precipitation': 'mm/day',
    'evaporation': 'mm/day',
    'temperature': 'degC',
    'pressure': 'kPa',
    'radiation': 'W/m^2',
    'dimensionless': 'dimensionless',
}


def _validate_daily_freq(freq: str) -> str:
    """Validate that ``freq`` is a supported daily frequency."""
    if (
        not isinstance(freq, str)
        or freq.strip().lower() not in _SUPPORTED_DAILY_FREQS
    ):
        raise ValueError(
            f'Unsupported freq={freq!r}; HistoricalZarrExtractor only'
            " supports daily frequency ('1D', 'D', or 'daily')."
        )
    return '1D'


def _variable_kind_for_name(var_name: str) -> str:
    """Classify a weather variable name into a physical unit category."""
    lower = var_name.lower()
    if 'precip' in lower or lower == 'tp':
        return 'precipitation'
    if 'evap' in lower or lower == 'pev':
        return 'evaporation'
    if 'temp' in lower or lower in {'t2m', 'd2m', '2t'}:
        return 'temperature'
    if 'pressure' in lower or lower == 'sp':
        return 'pressure'
    if (
        'radiation' in lower
        or 'solar' in lower
        or 'thermal' in lower
        or lower in {'ssr', 'str'}
    ):
        return 'radiation'
    return 'dimensionless'


def _canonical_units_for_variable(var_name: str) -> str:
    """Return canonical units string for a weather variable name."""
    return _KIND_TO_CANONICAL_UNITS[_variable_kind_for_name(var_name)]


def _convert_to_canonical_units(
    values: np.ndarray,
    *,
    var_name: str,
    raw_units: Any,  # noqa: ANN401
) -> np.ndarray:
    """Convert extracted historical array into canonical physical units."""
    return convert_variable_units(
        values,
        _variable_kind_for_name(var_name),
        raw_units,
        period_sec=SECONDS_PER_DAY,
    ).astype(np.float32)


def _format_lead_steps(lead_coord: xr.DataArray | None) -> list[int | str]:
    """Serialize ``lead_time`` coordinates into JSON-safe values."""
    if lead_coord is None:
        return []
    vals = lead_coord.to_numpy()
    if np.issubdtype(vals.dtype, np.timedelta64):
        return [str(pd.Timedelta(v)) for v in vals]
    if np.issubdtype(vals.dtype, np.integer):
        return [int(v) for v in vals]
    return [int(v) if float(v).is_integer() else str(v) for v in vals]


def _build_preview(
    extracted_arrays: Mapping[str, np.ndarray],
    time_index: pd.DatetimeIndex,
    canonical_vars: Sequence[str],
) -> dict[str, Any]:
    """Build a strict JSON-safe preview payload for the UI."""
    preview_steps = min(_PREVIEW_STEPS_LIMIT, len(time_index))
    first_var = canonical_vars[0]
    sec_var = canonical_vars[1] if len(canonical_vars) > 1 else first_var

    def _slice(arr: np.ndarray) -> list[float | None]:
        flat_1d = arr[:, 0] if arr.ndim == _FORECAST_ARRAY_NDIM else arr
        return sanitize_preview_list(flat_1d[:preview_steps], decimals=3)

    return {
        'timestamps': [
            t.strftime('%Y-%m-%d') for t in time_index[:preview_steps]
        ],
        'primary_var_name': first_var,
        'primary_var_values': _slice(extracted_arrays[first_var]),
        'secondary_var_name': sec_var,
        'secondary_var_values': _slice(extracted_arrays[sec_var]),
    }


def _align_lead_time_coords(
    ex_re: xr.Dataset, in_re: xr.Dataset
) -> tuple[xr.Dataset, xr.Dataset, xr.DataArray | None]:
    """Align ``lead_time`` coordinates across existing and incoming datasets."""
    if 'lead_time' in ex_re.coords and 'lead_time' in in_re.coords:
        ex_leads = ex_re['lead_time'].to_numpy()
        in_leads = in_re['lead_time'].to_numpy()
        if not np.array_equal(ex_leads, in_leads):
            all_leads = np.union1d(ex_leads, in_leads)
            ex_re = ex_re.reindex(lead_time=all_leads)
            in_re = in_re.reindex(lead_time=all_leads)
        lead_coord = in_re['lead_time'].assign_attrs(
            dict(in_re['lead_time'].attrs or ex_re['lead_time'].attrs)
        )
        return ex_re, in_re, lead_coord
    if 'lead_time' in in_re.coords:
        return ex_re, in_re, in_re['lead_time']
    if 'lead_time' in ex_re.coords:
        return ex_re, in_re, ex_re['lead_time']
    return ex_re, in_re, None


def _merge_data_vars(
    ex_re: xr.Dataset,
    in_re: xr.Dataset,
    axis_masks: Mapping[str, xr.DataArray],
) -> dict[str, xr.DataArray]:
    """Merge data variables, updating only cells covered by ``incoming_ds``."""
    merged: dict[str, xr.DataArray] = {}
    for var_name in dict.fromkeys([*ex_re.data_vars, *in_re.data_vars]):
        in_ex = var_name in ex_re.data_vars
        in_in = var_name in in_re.data_vars
        if in_ex and not in_in:
            merged[var_name] = ex_re[var_name]
        elif in_in and not in_ex:
            merged[var_name] = in_re[var_name]
        else:
            ex_da, in_da = ex_re[var_name], in_re[var_name]
            if ex_da.dims != in_da.dims:
                raise ValueError(
                    f'Cannot merge variable {var_name!r} with mismatched'
                    f' dimensions {ex_da.dims} vs {in_da.dims}.'
                )
            matched_masks = [
                axis_masks[dim] for dim in in_da.dims if dim in axis_masks
            ]
            if matched_masks:
                var_mask = matched_masks[0]
                for extra_mask in matched_masks[1:]:
                    var_mask = var_mask & extra_mask
                combined_da = (
                    xr.where(var_mask, in_da, ex_da)
                    .transpose(*in_da.dims)
                    .astype(in_da.dtype)
                )
            else:
                combined_da = in_da
            combined_da.attrs = dict(in_da.attrs or ex_da.attrs)
            merged[var_name] = combined_da
    return merged


def _merge_historical_datasets(
    existing_ds: xr.Dataset, incoming_ds: xr.Dataset
) -> xr.Dataset:
    """Merge ``incoming_ds`` into ``existing_ds`` with 1-D ``issue_time``."""
    if 'time' in existing_ds.dims and 'date' not in existing_ds.dims:
        existing_ds = existing_ds.rename({'time': 'date'})
    existing_ds = normalize_basin_coords(existing_ds)
    incoming_ds = normalize_basin_coords(incoming_ds)

    ex_dates = to_naive_utc_index(existing_ds.date.to_numpy())
    in_dates = to_naive_utc_index(incoming_ds.date.to_numpy())
    existing_ds = existing_ds.assign_coords(date=ex_dates)
    incoming_ds = incoming_ds.assign_coords(date=in_dates)

    all_dates = pd.DatetimeIndex(sorted(set(ex_dates).union(set(in_dates))))
    ex_basins = [decode_coord(b) for b in existing_ds.basin.to_numpy()]
    in_basins = [decode_coord(b) for b in incoming_ds.basin.to_numpy()]
    in_basin_set = set(in_basins)
    in_date_set = set(in_dates)
    all_basins = ex_basins + [b for b in in_basins if b not in set(ex_basins)]

    ex_re = existing_ds.reindex(basin=all_basins, date=all_dates)
    in_re = incoming_ds.reindex(basin=all_basins, date=all_dates)
    ex_re, in_re, lead_coord = _align_lead_time_coords(ex_re, in_re)

    axis_masks: dict[str, xr.DataArray] = {
        'basin': xr.DataArray(
            [b in in_basin_set for b in all_basins],
            dims=['basin'],
            coords={'basin': all_basins},
        ),
        'date': xr.DataArray(
            [d in in_date_set for d in all_dates],
            dims=['date'],
            coords={'date': all_dates},
        ),
    }
    if lead_coord is not None and 'lead_time' in incoming_ds.coords:
        all_leads = lead_coord.to_numpy()
        in_leads = incoming_ds['lead_time'].to_numpy()
        axis_masks['lead_time'] = xr.DataArray(
            np.isin(all_leads, in_leads),
            dims=['lead_time'],
            coords={'lead_time': all_leads},
        )
    merged_vars = _merge_data_vars(ex_re, in_re, axis_masks)

    coords: dict[str, Any] = {
        'basin': all_basins,
        'basin_id': ('basin', all_basins),
        'date': all_dates,
        'issue_time': ('date', all_dates),
    }
    if lead_coord is not None:
        coords['lead_time'] = (
            'lead_time',
            lead_coord.to_numpy(),
            dict(lead_coord.attrs),
        )

    merged_attrs = {
        **dict(existing_ds.attrs),
        **dict(incoming_ds.attrs),
        'last_updated': datetime.now(UTC).isoformat(),
    }
    combined = xr.Dataset(
        data_vars=merged_vars, coords=coords, attrs=merged_attrs
    )
    combined['date'].attrs['long_name'] = 'Date'
    return combined


def _build_basin_dataset(  # noqa: PLR0913
    *,
    basin_id: str,
    area_km2: float,
    centroid_lat: float,
    centroid_lon: float,
    extracted_arrays: Mapping[str, np.ndarray],
    time_index: pd.DatetimeIndex,
    lead_coords: tuple[np.ndarray, dict[str, Any]] | None,
    source_obj: WeatherSource,
    weather_source: str,
    freq: str,
) -> xr.Dataset:
    """Build a single-basin historical ``xarray.Dataset`` ready for merge."""
    data_vars: dict[str, Any] = {}
    for var_name, values_arr in extracted_arrays.items():
        dims = (
            ['basin', 'date', 'lead_time']
            if values_arr.ndim == _FORECAST_ARRAY_NDIM
            else ['basin', 'date']
        )
        data_vars[var_name] = (
            dims,
            np.expand_dims(values_arr.astype(np.float32), axis=0),
            {
                'units': _canonical_units_for_variable(var_name),
                'long_name': var_name.replace('_', ' ').title(),
                'description': (
                    f'Daily catchment-averaged {var_name} from'
                    f' {source_obj.name}'
                ),
            },
        )

    area_arr = np.array([area_km2], dtype=np.float32)
    area_attrs = {
        'units': 'km2',
        'long_name': 'Catchment Contributing Drainage Area',
    }
    data_vars['basin_area'] = (['basin'], area_arr, dict(area_attrs))
    data_vars['area_km2'] = (['basin'], area_arr.copy(), dict(area_attrs))
    data_vars['latitude'] = (
        ['basin'],
        np.array([round(centroid_lat, 4)], dtype=np.float32),
        {
            'units': 'degrees_north',
            'long_name': 'Catchment Outlet / Centroid Latitude',
        },
    )
    data_vars['longitude'] = (
        ['basin'],
        np.array([round(centroid_lon, 4)], dtype=np.float32),
        {
            'units': 'degrees_east',
            'long_name': 'Catchment Outlet / Centroid Longitude',
        },
    )

    coords: dict[str, Any] = {
        'basin': [basin_id],
        'basin_id': ('basin', [basin_id]),
        'date': time_index,
        'issue_time': ('date', time_index),
    }
    if lead_coords is not None:
        coords['lead_time'] = (
            'lead_time',
            lead_coords[0],
            dict(lead_coords[1]),
        )

    ds = xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs={
            'title': 'OpenHydroNet Historical Weather Archive',
            'institution': 'Google Research',
            'repository': GITHUB_REPO_URL,
            'source_dataset': source_obj.name,
            'source_id': weather_source,
            'temporal_resolution': freq,
            'spatial_aggregation': 'area_weighted_catchment_mean',
            'min_valid_coverage_fraction': MIN_VALID_COVERAGE_FRACTION,
            'frozen_archive': True,
            'last_updated': datetime.now(UTC).isoformat(),
        },
    )
    ds['date'].attrs['long_name'] = 'Date'
    return ds


class HistoricalZarrExtractor:
    """Extracts historical weather records for catchments from Zarr stores.

    Uses ``xarray.open_zarr`` and
    :class:`openhydronet.multimet.utils.zonal.ZonalWeightMatrix` to perform
    exact cosine-latitude-weighted spatial reductions with the >= 80% valid
    spatial coverage rule, and merges the extracted basin datasets into a
    unified multi-basin Zarr v2 archive.

    Attributes:
        output_dir: Validated local directory where the master historical Zarr
            archive is stored.
        master_zarr_path: Full path to the unified multi-basin Zarr v2 archive
            inside ``output_dir``.
        archive_uris: Mapping from weather source identifier (e.g. ``'era5'``,
            ``'cpc'``) to explicit local or remote Zarr archive URI overrides.
    """

    def __init__(
        self,
        output_dir: Path | str | None = None,
        archive_uris: Mapping[str, str | Path] | None = None,
    ) -> None:
        """Initialize the historical Zarr extractor."""
        raw_dir = output_dir if output_dir is not None else HISTORICAL_DIR
        self.output_dir = validate_output_dir(raw_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.master_zarr_path = self.output_dir / HISTORICAL_MASTER_ZARR_NAME
        self.archive_uris: dict[str, str] = {
            str(k): str(v) for k, v in (archive_uris or {}).items()
        }

    def _resolve_archive_uri(
        self,
        weather_source: str,
        source_obj: WeatherSource,
        archive_uri: str | Path | None,
    ) -> str:
        """Resolve archive URI or raise an actionable ``FileNotFoundError``."""
        resolved = str(
            archive_uri
            or self.archive_uris.get(weather_source)
            or source_obj.resolved_zarr_path()
            or ''
        ).strip()
        if resolved:
            return resolved

        config_hint = source_obj.config_hint()
        if config_hint:
            raise FileNotFoundError(
                f'No Zarr archive URI configured for weather source'
                f' {weather_source!r}. {config_hint} Or pass archive_uri='
                ' explicitly.'
            )
        raise FileNotFoundError(
            f'No Zarr archive URI configured for weather source'
            f' {weather_source!r}. Pass archive_uri= (or archive_uris)'
            ' explicitly.'
        )

    def _slice_time_axis(
        self,
        ds: xr.Dataset,
        archive_uri: str,
        start_date: str | None,
        end_date: str | None,
    ) -> tuple[xr.Dataset, str, pd.DatetimeIndex]:
        """Slice ``ds`` to inclusive ``[start_date, end_date]`` in UTC."""
        time_dim = 'time' if 'time' in ds.dims else 'date'
        if time_dim not in ds.dims:
            raise ValueError(
                f'Zarr store {archive_uri!r} is missing a time/date dimension;'
                f' found dims {list(ds.dims)}.'
            )

        time_vals_all = to_naive_utc_index(ds[time_dim].to_numpy())
        if len(time_vals_all) == 0:
            raise ValueError(
                f'Zarr store {archive_uri!r} has an empty {time_dim!r} axis.'
            )

        resolved_start = start_date or time_vals_all[0].strftime('%Y-%m-%d')
        resolved_end = end_date or time_vals_all[-1].strftime('%Y-%m-%d')
        start_ts = to_naive_utc_timestamp(resolved_start)
        end_ts = to_naive_utc_timestamp(resolved_end)
        if end_ts < start_ts:
            raise ValueError(
                f'end_date ({resolved_end}) precedes start_date'
                f' ({resolved_start}).'
            )

        if end_ts == end_ts.normalize():
            end_bound = end_ts + pd.Timedelta(days=1)
            time_mask = (time_vals_all >= start_ts) & (
                time_vals_all < end_bound
            )
        else:
            time_mask = (time_vals_all >= start_ts) & (time_vals_all <= end_ts)

        if not np.any(time_mask):
            raise ValueError(
                f'No timesteps in {archive_uri!r} fall within'
                f' [{resolved_start}, {resolved_end}].'
            )

        indices = np.where(time_mask)[0]
        return ds.isel({time_dim: indices}), time_dim, time_vals_all[indices]

    def _extract_polygon_from_dataset(  # noqa: PLR0913
        self,
        *,
        ds_time: xr.Dataset,
        time_dim: str,
        time_index: pd.DatetimeIndex,
        axes: tuple[str, str, np.ndarray, np.ndarray, float, float],
        geom: BaseGeometry,
        basin_id: str,
        weather_source: str,
        archive_uri: str,
        requested_vars: Sequence[str],
    ) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, dict[str, Any]] | None]:
        """Perform exact spherical zonal reduction on an open sliced Dataset."""
        lat_dim, lon_dim, full_lats, full_lons, dlat, dlon = axes
        sub_lats, sub_lons, lat_slice, lon_slice = slice_coordinates_by_bounds(
            full_lats,
            full_lons,
            geom.bounds,
            buffer_degrees=max(dlat, dlon) * 2.0,
        )
        ds_sub = ds_time.isel({lat_dim: lat_slice, lon_dim: lon_slice})

        zonal_matrix: ZonalWeightMatrix | None = None
        if len(sub_lats) > 0 and len(sub_lons) > 0:
            basins_gdf = gpd.GeoDataFrame(
                {'geometry': [geom]},
                index=pd.Index([basin_id], name='basin_id'),
                crs='EPSG:4326',
            )
            zonal_matrix = ZonalWeightMatrix.from_geodataframe(
                basins_gdf=basins_gdf,
                lats=sub_lats,
                lons=sub_lons,
                cell_res_lat=dlat,
                cell_res_lon=dlon,
            )

        alias_map = _SOURCE_VARIABLE_ALIASES.get(weather_source, {})
        extracted: dict[str, np.ndarray] = {}
        lead_coords: tuple[np.ndarray, dict[str, Any]] | None = None

        for req_var in requested_vars:
            canonical_name, candidates = alias_map.get(
                req_var, (req_var, (req_var,))
            )
            matched_var = next(
                (c for c in candidates if c in ds_sub.data_vars), None
            )
            if matched_var is None:
                raise KeyError(
                    f'Variable {req_var!r} (candidates {candidates}) not found'
                    f' in Zarr archive {archive_uri!r}; available variables:'
                    f' {sorted(ds_sub.data_vars)}.'
                )

            da = ds_sub[matched_var]
            if 'lead_time' in da.dims:
                da_ordered = da.transpose(
                    time_dim, 'lead_time', lat_dim, lon_dim
                )
                n_leads = da_ordered.sizes['lead_time']
                if 'lead_time' in ds_sub.coords:
                    lead_attrs = dict(ds_sub['lead_time'].attrs)
                    lead_attrs.setdefault('long_name', 'Forecast Lead Time')
                    lead_coords = (
                        ds_sub['lead_time'].to_numpy().copy(),
                        lead_attrs,
                    )
                else:
                    lead_coords = (
                        np.arange(1, n_leads + 1, dtype=np.int64),
                        {'units': 'days', 'long_name': 'Forecast Lead Time'},
                    )
                raw_out = (
                    np.full(
                        (len(time_index), n_leads), np.nan, dtype=np.float32
                    )
                    if zonal_matrix is None
                    else zonal_matrix.reduce_4d_with_coverage(
                        np.asarray(da_ordered.to_numpy(), dtype=np.float64)
                    )[0][0]
                )
            else:
                da_ordered = da.transpose(time_dim, lat_dim, lon_dim)
                raw_out = (
                    np.full((len(time_index),), np.nan, dtype=np.float32)
                    if zonal_matrix is None
                    else zonal_matrix.reduce_3d_with_coverage(
                        np.asarray(da_ordered.to_numpy(), dtype=np.float64)
                    )[0][0]
                )

            extracted[canonical_name] = _convert_to_canonical_units(
                raw_out,
                var_name=canonical_name,
                raw_units=da.attrs.get('units', ''),
            )

        return extracted, lead_coords

    def _merge_and_write_master(
        self, incoming_datasets: Sequence[xr.Dataset]
    ) -> xr.Dataset:
        """Merge ``incoming_datasets`` into master Zarr atomically once."""
        incoming_batch = (
            incoming_datasets[0]
            if len(incoming_datasets) == 1
            else xr.concat(list(incoming_datasets), dim='basin', join='outer')
        )
        if 'date' in incoming_batch.coords:
            norm_dates = to_naive_utc_index(incoming_batch.date.to_numpy())
            incoming_batch = incoming_batch.assign_coords(
                date=norm_dates, issue_time=('date', norm_dates)
            )

        with zarr_path_lock(self.master_zarr_path):
            if self.master_zarr_path.exists():
                with validate_and_open_zarr(
                    self.master_zarr_path
                ) as existing_raw:
                    existing_ds = existing_raw.load()
                combined = _merge_historical_datasets(
                    existing_ds, incoming_batch
                )
            else:
                combined = normalize_basin_coords(incoming_batch)

            chunk_spec: dict[str, int] = {'basin': 1}
            if 'date' in combined.dims:
                chunk_spec['date'] = combined.sizes['date']
            if 'lead_time' in combined.dims:
                chunk_spec['lead_time'] = combined.sizes['lead_time']

            atomic_write_zarr_v2(
                combined, self.master_zarr_path, chunk_spec=chunk_spec
            )
            return combined

    def _relative_master_path(self) -> str:
        """Return master Zarr path relative to ``output_dir.parent``."""
        try:
            return str(
                self.master_zarr_path.relative_to(self.output_dir.parent)
            )
        except ValueError:
            return str(self.master_zarr_path)

    def _extract_and_merge_basins(  # noqa: PLR0913
        self,
        parsed_basins: Sequence[
            tuple[BaseGeometry, dict[str, Any], str, float]
        ],
        *,
        start_date: str | None,
        end_date: str | None,
        weather_source: str,
        freq: str,
        variables: Sequence[str] | None,
        archive_uri: str | Path | None,
    ) -> tuple[
        xr.Dataset,
        WeatherSource,
        pd.DatetimeIndex,
        list[str],
        list[str],
        dict[str, Any],
    ]:
        """Open source store once, extract all basins, and write master once."""
        source_obj = get_weather_source(weather_source)
        resolved_uri = self._resolve_archive_uri(
            weather_source, source_obj, archive_uri
        )
        requested_vars = list(variables or source_obj.default_variables)
        if not requested_vars:
            raise ValueError(
                f'No variables specified for weather source {weather_source!r}.'
            )

        basin_datasets: list[xr.Dataset] = []
        extracted_ids: list[str] = []
        last_vars: list[str] = []
        last_preview: dict[str, Any] = {}

        with validate_and_open_zarr(resolved_uri) as ds:
            ds_time, time_dim, time_index = self._slice_time_axis(
                ds, resolved_uri, start_date, end_date
            )
            axes = extract_grid_axes(ds_time, default_step=0.1)

            for geom, props, cid, area_km2 in parsed_basins:
                check_current_job_cancelled()
                centroid_lat, centroid_lon = extract_outlet_coords(props, geom)
                extracted_arrays, lead_coords = (
                    self._extract_polygon_from_dataset(
                        ds_time=ds_time,
                        time_dim=time_dim,
                        time_index=time_index,
                        axes=axes,
                        geom=geom,
                        basin_id=cid,
                        weather_source=weather_source,
                        archive_uri=resolved_uri,
                        requested_vars=requested_vars,
                    )
                )
                basin_datasets.append(
                    _build_basin_dataset(
                        basin_id=cid,
                        area_km2=area_km2,
                        centroid_lat=centroid_lat,
                        centroid_lon=centroid_lon,
                        extracted_arrays=extracted_arrays,
                        time_index=time_index,
                        lead_coords=lead_coords,
                        source_obj=source_obj,
                        weather_source=weather_source,
                        freq=freq,
                    )
                )
                extracted_ids.append(cid)
                last_vars = list(extracted_arrays)
                last_preview = _build_preview(
                    extracted_arrays, time_index, last_vars
                )

        combined_ds = self._merge_and_write_master(basin_datasets)
        return (
            combined_ds,
            source_obj,
            time_index,
            extracted_ids,
            last_vars,
            last_preview,
        )

    def extract_and_archive(  # noqa: PLR0913, PLR0917
        self,
        polygon_input: Mapping[str, Any] | BaseGeometry,
        basin_id: str | None = None,
        properties: Mapping[str, Any] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        weather_source: str = 'era5',
        freq: str = '1D',
        variables: Sequence[str] | None = None,
        archive_uri: str | Path | None = None,
    ) -> dict[str, Any]:
        """Extract historical weather data for a polygon and merge into Zarr."""
        canonical_freq = _validate_daily_freq(freq)
        geom, props, resolved_basin_id = parse_polygon_input(
            polygon_input, basin_id=basin_id, properties=properties
        )
        area_km2 = validate_positive_area_km2(
            props, geom, basin_id=resolved_basin_id
        )
        combined_ds, source_obj, time_index, _, canonical_vars, preview = (
            self._extract_and_merge_basins(
                [(geom, props, resolved_basin_id, area_km2)],
                start_date=start_date,
                end_date=end_date,
                weather_source=weather_source,
                freq=canonical_freq,
                variables=variables,
                archive_uri=archive_uri,
            )
        )
        master_size_mb = dir_size_mb(self.master_zarr_path, decimals=2)
        all_basins = [decode_coord(b) for b in combined_ds.basin.to_numpy()]
        lead_steps = _format_lead_steps(
            combined_ds['lead_time']
            if 'lead_time' in combined_ds.coords
            else None
        )
        rel_path = self._relative_master_path()
        return {
            'status': 'success',
            'basin_id': resolved_basin_id,
            'catchment_id': resolved_basin_id,
            'weather_source': weather_source,
            'weather_source_name': source_obj.name,
            'start_date': time_index[0].strftime('%Y-%m-%d'),
            'end_date': time_index[-1].strftime('%Y-%m-%d'),
            'master_zarr_path': str(self.master_zarr_path),
            'master_zarr_rel_path': rel_path,
            'single_zarr_path': str(self.master_zarr_path),
            'zarr_path': str(self.master_zarr_path),
            'zarr_rel_path': rel_path,
            'master_size_mb': master_size_mb,
            'size_mb': master_size_mb,
            'total_basins_in_master': len(all_basins),
            'all_basins': all_basins,
            'n_timesteps': len(time_index),
            'dimensions': list(combined_ds.dims),
            'dims': list(combined_ds.dims),
            'lead_time_steps': lead_steps,
            'variables': canonical_vars,
            'preview': preview,
        }

    def extract_and_archive_batch(  # noqa: PLR0913, PLR0917
        self,
        features: Sequence[Mapping[str, Any] | BaseGeometry],
        start_date: str | None = None,
        end_date: str | None = None,
        weather_source: str = 'era5',
        freq: str = '1D',
        variables: Sequence[str] | None = None,
        archive_uri: str | Path | None = None,
    ) -> dict[str, Any]:
        """Extract historical weather for a batch of basins and merge once."""
        canonical_freq = _validate_daily_freq(freq)
        if not features:
            raise ValueError(
                'No catchment features provided for historical batch.'
            )

        parsed_by_id: dict[
            str, tuple[BaseGeometry, dict[str, Any], str, float]
        ] = {}
        for feat in features:
            geom, props, cid = parse_polygon_input(feat)
            area_km2 = validate_positive_area_km2(props, geom, basin_id=cid)
            parsed_by_id[cid] = (geom, props, cid, area_km2)

        (
            combined_ds,
            source_obj,
            time_index,
            extracted_ids,
            last_vars,
            preview,
        ) = self._extract_and_merge_basins(
            list(parsed_by_id.values()),
            start_date=start_date,
            end_date=end_date,
            weather_source=weather_source,
            freq=canonical_freq,
            variables=variables,
            archive_uri=archive_uri,
        )
        master_size_mb = dir_size_mb(self.master_zarr_path, decimals=2)
        all_basins = [decode_coord(b) for b in combined_ds.basin.to_numpy()]
        rel_path = self._relative_master_path()
        return {
            'status': 'success',
            'batch': True,
            'basins_extracted_count': len(extracted_ids),
            'extracted_basins': extracted_ids,
            'weather_source': weather_source,
            'weather_source_name': source_obj.name,
            'start_date': time_index[0].strftime('%Y-%m-%d'),
            'end_date': time_index[-1].strftime('%Y-%m-%d'),
            'master_zarr_path': str(self.master_zarr_path),
            'master_zarr_rel_path': rel_path,
            'zarr_path': str(self.master_zarr_path),
            'zarr_rel_path': rel_path,
            'master_size_mb': master_size_mb,
            'size_mb': master_size_mb,
            'total_basins_in_master': len(all_basins),
            'all_basins': all_basins,
            'n_timesteps': len(time_index),
            'dimensions': list(combined_ds.dims),
            'dims': list(combined_ds.dims),
            'variables': last_vars,
            'preview': preview,
        }
