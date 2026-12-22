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

"""Extractor for NOAA CPC Global Unified Daily Precipitation."""

from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import netCDF4
import numpy as np
import pandas as pd
import requests
import tqdm
import xarray as xr

from openhydronet.multimet.timeseries_extractors._common import (
    DEFAULT_BBOX_BUFFER_DEGREES,
    _has_missing_geometries,
    align_or_build_weights,
    ensure_private_cache_dir,
    normalize_source_mode,
    normalize_utc_date,
)
from openhydronet.multimet.timeseries_extractors.base import BaseExtractor
from openhydronet.multimet.timeseries_extractors.config import (
    DEFAULT_STORAGE_PATHS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    extract_nowcast_from_archive,
)
from openhydronet.multimet.utils.cpc import (
    NOAA_PSL_URL_TEMPLATE,
    ensure_psl_cpc_netcdf,
    is_cached_cpc_netcdf_usable,
)
from openhydronet.multimet.utils.earthdata import NETCDF_LOCK
from openhydronet.multimet.utils.spatial import slice_coordinates_by_bounds
from openhydronet.multimet.utils.zonal import (
    ZonalWeightCalculator,
    ZonalWeightMatrix,
)
from openhydronet.multimet.utils.zonal import (
    weighted_mean_valid_with_coverage as _weighted_mean_valid_with_coverage,
)
from openhydronet.utils.file_paths import get_cache_root

if TYPE_CHECKING:
    import geopandas as gpd

logger = logging.getLogger(__name__)

# Expected uncompressed CPC binary size is 2 * 360 * 720 * 4 = 2,073,600 bytes.
# Cap decompression to guard against malicious/corrupted gzip bombs.
MAX_CPC_DECOMPRESSED_BYTES: int = 8 * 1024 * 1024

_CPC_LAT_COUNT = 360
_CPC_LON_COUNT = 720
_CPC_CELL_COUNT = _CPC_LAT_COUNT * _CPC_LON_COUNT
_CPC_LON_HALF = 360
_CPC_RES_DEG = 0.5
_MAX_PUBLICATION_LAG_DAYS = 7
_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
_COORD_MATCH_ATOL = 1e-3
_FULL_CIRCLE_DEG = 360.0
_HALF_CIRCLE_DEG = 180.0
_WARNED_PSL_MISSING_STATIONS: set[str] = set()


def _warn_psl_missing_stations_once(source_label: str) -> None:
    """Log once that NOAA PSL yearly NetCDF omits ``cpc_num_stations``."""
    if source_label in _WARNED_PSL_MISSING_STATIONS:
        return
    _WARNED_PSL_MISSING_STATIONS.add(source_label)
    logger.warning(
        'NOAA PSL CPC NetCDF source %s does not provide cpc_num_stations; '
        'leaving cpc_num_stations as NaN (missing data in -> missing data '
        'out).',
        source_label,
    )


def _match_coord_mask(
    coords: np.ndarray,
    target_coords: np.ndarray,
    *,
    circular: bool = False,
) -> np.ndarray:
    """Return boolean mask of ``coords`` present in ``target_coords``."""
    if circular:
        diff = (
            coords[:, None] - target_coords[None, :] + _HALF_CIRCLE_DEG
        ) % _FULL_CIRCLE_DEG - _HALF_CIRCLE_DEG
        return np.any(np.abs(diff) <= _COORD_MATCH_ATOL, axis=1)
    return np.any(
        np.abs(coords[:, None] - target_coords[None, :]) <= _COORD_MATCH_ATOL,
        axis=1,
    )


def _resolve_cpc_grid_subset(
    full_lats: np.ndarray,
    full_lons: np.ndarray,
    basins_gdf: gpd.GeoDataFrame,
    *,
    weights_matrix: ZonalWeightMatrix | None,
    use_bounding_box: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Resolve CPC coordinate subset and index arrays for zonal reduction."""
    lat_idx: np.ndarray | None = None
    lon_idx: np.ndarray | None = None
    if use_bounding_box and not _has_missing_geometries(basins_gdf):
        sub_lats, sub_lons, lat_idx, lon_idx = slice_coordinates_by_bounds(
            full_lats,
            full_lons,
            bounds=basins_gdf,
            buffer_degrees=DEFAULT_BBOX_BUFFER_DEGREES,
        )
    else:
        sub_lats, sub_lons = full_lats, full_lons

    if weights_matrix is not None:
        wm_lats = np.asarray(weights_matrix.lats, dtype=np.float64)
        wm_lons = np.asarray(weights_matrix.lons, dtype=np.float64)
        lat_mask = _match_coord_mask(sub_lats, wm_lats, circular=False)
        lon_mask = _match_coord_mask(sub_lons, wm_lons, circular=True)
        if (
            np.any(lat_mask)
            and np.any(lon_mask)
            and (not np.all(lat_mask) or not np.all(lon_mask))
        ):
            rel_lat = np.where(lat_mask)[0]
            rel_lon = np.where(lon_mask)[0]
            sub_lats = sub_lats[rel_lat]
            sub_lons = sub_lons[rel_lon]
            lat_idx = lat_idx[rel_lat] if lat_idx is not None else rel_lat
            lon_idx = lon_idx[rel_lon] if lon_idx is not None else rel_lon

    return sub_lats, sub_lons, lat_idx, lon_idx


def resolve_date_to_cpc_file(
    storage_dir: str, dt: str | pd.Timestamp
) -> str | None:
    """Resolve a date to its corresponding CPC binary file path."""
    dt_norm = normalize_utc_date(dt)
    yr_dir = Path(storage_dir) / str(dt_norm.year)
    dt_str = dt_norm.strftime('%Y%m%d')
    # Format: PRCP_CU_GAUGE_V1.0GLB_0.50deg.lnx.YYYYMMDD[.RT][.gz]
    prefix = f'PRCP_CU_GAUGE_V1.0GLB_0.50deg.lnx.{dt_str}'
    for suffix in ('.gz', '', '.RT', '.RT.gz'):
        candidate = yr_dir / f'{prefix}{suffix}'
        if candidate.exists():
            return str(candidate)
    return None


def _read_psl_day_slice(precip_var: Any, t_idx: int) -> np.ndarray:  # noqa: ANN401 - netCDF4 Variable lacks stubs
    """Read one PSL daily slice and standardize to ``[-90..90, -180..180]``."""
    day_slice = precip_var[t_idx, :, :]
    day_lat_inv = np.ma.filled(day_slice[::-1, :], np.nan).astype(np.float32)
    day_shifted = np.concatenate(
        [day_lat_inv[:, _CPC_LON_HALF:], day_lat_inv[:, :_CPC_LON_HALF]],
        axis=1,
    )
    return np.where(
        (day_shifted < 0) | ~np.isfinite(day_shifted),
        np.nan,
        day_shifted,
    )


def _build_psl_date_map(t_var: Any) -> dict[pd.Timestamp, int]:  # noqa: ANN401 - netCDF4 Variable lacks stubs
    """Build a normalized UTC midnight date-to-index map from a PSL time var."""
    calendar = getattr(t_var, 'calendar', 'standard')
    dates = netCDF4.num2date(t_var[:], units=t_var.units, calendar=calendar)
    return {normalize_utc_date(str(d)[:10]): idx for idx, d in enumerate(dates)}


def _subset_cpc_grid_to_matrix(
    day_shifted: np.ndarray,
    full_lats: np.ndarray,
    full_lons: np.ndarray,
    matrix: ZonalWeightMatrix,
) -> np.ndarray:
    """Slice a global ``(360, 720)`` CPC grid to match a pre-cropped matrix."""
    if matrix.grid_shape == day_shifted.shape:
        return day_shifted
    lat_idx = np.searchsorted(full_lats, matrix.lats - _COORD_MATCH_ATOL)
    lon_idx = np.searchsorted(full_lons, matrix.lons - _COORD_MATCH_ATOL)
    if (
        np.any(lat_idx >= len(full_lats))
        or np.any(lon_idx >= len(full_lons))
        or not np.allclose(
            full_lats[lat_idx], matrix.lats, atol=_COORD_MATCH_ATOL
        )
        or not np.allclose(
            full_lons[lon_idx], matrix.lons, atol=_COORD_MATCH_ATOL
        )
    ):
        raise ValueError(
            'Precomputed CPC ZonalWeightMatrix coordinates do not align with '
            'the standard 0.5-degree CPC grid.'
        )
    return day_shifted[np.ix_(lat_idx, lon_idx)]


def _is_transient_request_error(err: requests.RequestException) -> bool:
    """Return True for transient network or 429/5xx HTTP errors."""
    if isinstance(err, requests.HTTPError):
        resp = getattr(err, 'response', None)
        status = getattr(resp, 'status_code', None)
        return status in _TRANSIENT_HTTP_STATUSES
    return True


def _is_rollover_year_404(year: int, max_lag_days: int) -> bool:
    """Return True if ``year`` is an unpublished New Year rollover file."""
    today_utc = normalize_utc_date(pd.Timestamp.now('UTC'))
    year_start = pd.Timestamp(year=year, month=1, day=1)
    earliest = today_utc - pd.Timedelta(days=max_lag_days)
    latest = today_utc + pd.Timedelta(days=1)
    return earliest <= year_start <= latest


class CPCExtractor(BaseExtractor):
    """Extractor for NOAA CPC Global Unified Daily Precipitation."""

    def __init__(
        self,
        data_dir: str | None = None,
        source: str = 'auto',
        cache_dir: str | None = None,
    ):
        """Initialize the CPC extractor for archive, PSL, or binary sources."""
        super().__init__(Product.CPC, data_dir)
        if cache_dir is not None and str(cache_dir).strip():
            self.cache_dir = str(cache_dir)
        else:
            self.cache_dir = str(
                ensure_private_cache_dir(get_cache_root() / 'cpc')
            )

        self.source = normalize_source_mode(
            Product.CPC, source, data_dir=data_dir
        )
        if self.source == 'archive':
            if data_dir is None or not str(data_dir).strip():
                raise ValueError(
                    "CPCExtractor with source='archive' requires an explicit "
                    'Zarr store URI or path via data_dir.'
                )
            self.data_dir = str(data_dir)
        elif self.source == 'binary':
            if data_dir is None or not str(data_dir).strip():
                raise ValueError(
                    "CPCExtractor with source='binary' requires an explicit "
                    'local directory via data_dir.'
                )
            self.data_dir = str(data_dir)
        else:
            self.data_dir = (
                str(data_dir)
                if data_dir is not None
                else DEFAULT_STORAGE_PATHS[Product.CPC]['psl_netcdf']
            )

        # Standard CPC 0.5 deg grid coordinates
        self.lats = np.linspace(-89.75, 89.75, _CPC_LAT_COUNT, dtype=np.float64)
        self.lons = np.linspace(
            -179.75, 179.75, _CPC_LON_COUNT, dtype=np.float64
        )
        self.zonal_calc = ZonalWeightCalculator(
            self.lats,
            self.lons,
            cell_res_lat=_CPC_RES_DEG,
            cell_res_lon=_CPC_RES_DEG,
        )

    def _psl_url_template(self) -> str:
        """Resolve the NOAA PSL yearly NetCDF URL template."""
        raw = str(self.data_dir or '').strip()
        if not raw:
            return NOAA_PSL_URL_TEMPLATE
        if '{year}' in raw:
            return raw
        if raw.startswith(('https://', 'http://')):
            return f'{raw.rstrip("/")}/precip.{{year}}.nc'
        return NOAA_PSL_URL_TEMPLATE

    def _resolve_psl_netcdf_for_year(
        self,
        year: int,
        required_end_date: pd.Timestamp | None,
        *,
        max_lag_days: int = _MAX_PUBLICATION_LAG_DAYS,
    ) -> str | None:
        """Ensure the yearly PSL NetCDF is cached, handling rollover & 5xx."""
        try:
            return ensure_psl_cpc_netcdf(
                year,
                cache_dir=self.cache_dir,
                url_template=self._psl_url_template(),
                required_end_date=required_end_date,
            )
        except FileNotFoundError:
            if _is_rollover_year_404(year, max_lag_days):
                logger.warning(
                    'NOAA PSL CPC file precip.%d.nc is not yet published '
                    '(within %d-day New Year rollover window); leaving '
                    'requested %d days as NaN.',
                    year,
                    max_lag_days,
                    year,
                )
                return None
            raise
        except requests.RequestException as err:
            cached_path = Path(self.cache_dir) / f'precip.{year}.nc'
            if _is_transient_request_error(err) and is_cached_cpc_netcdf_usable(
                cached_path
            ):
                logger.warning(
                    'Transient NOAA PSL error fetching precip.%d.nc (%s); '
                    'falling back to cached file %s (uncovered trailing days '
                    'will remain NaN).',
                    year,
                    err,
                    cached_path,
                )
                return str(cached_path)
            raise

    @staticmethod
    def parse_cpc_file_fields(
        file_path: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read a daily CPC binary file and return ``(precip_mm, stations)``.

        Both arrays have shape ``(360, 720)`` on
        ``(-89.75..89.75, -179.75..179.75)``.
        """
        if file_path.endswith('.gz'):
            with gzip.GzipFile(filename=file_path, mode='rb') as gz:
                content = gz.read(MAX_CPC_DECOMPRESSED_BYTES + 1)
            if len(content) > MAX_CPC_DECOMPRESSED_BYTES:
                raise ValueError(
                    f'Decompressed CPC file {file_path} exceeds maximum '
                    f'allowed size ({MAX_CPC_DECOMPRESSED_BYTES} bytes).'
                )
        else:
            with Path(file_path).open('rb') as f:
                content = f.read(MAX_CPC_DECOMPRESSED_BYTES + 1)
            if len(content) > MAX_CPC_DECOMPRESSED_BYTES:
                raise ValueError(
                    f'CPC binary file {file_path} exceeds maximum allowed '
                    f'size ({MAX_CPC_DECOMPRESSED_BYTES} bytes).'
                )

        raw_array = np.frombuffer(content, dtype='<f4')
        # Shape is (2, 360, 720): field 0 is precip (0.1 mm), field 1 is count
        if len(raw_array) >= _CPC_CELL_COUNT * 2:
            precip_field = raw_array[:_CPC_CELL_COUNT].reshape(
                (_CPC_LAT_COUNT, _CPC_LON_COUNT)
            )
            stations_field = raw_array[
                _CPC_CELL_COUNT : _CPC_CELL_COUNT * 2
            ].reshape((_CPC_LAT_COUNT, _CPC_LON_COUNT))
            stations_clean = np.where(
                stations_field < 0, np.nan, stations_field
            )
            stations_shifted = np.concatenate(
                [
                    stations_clean[:, _CPC_LON_HALF:],
                    stations_clean[:, :_CPC_LON_HALF],
                ],
                axis=1,
            ).astype(np.float32)
        elif len(raw_array) == _CPC_CELL_COUNT:
            precip_field = raw_array.reshape((_CPC_LAT_COUNT, _CPC_LON_COUNT))
            stations_shifted = np.full(
                (_CPC_LAT_COUNT, _CPC_LON_COUNT), np.nan, dtype=np.float32
            )
        else:
            raise ValueError(
                f'Unexpected binary size {len(raw_array)} for CPC file '
                f'{file_path}'
            )

        precip_mm = np.where(precip_field < 0, np.nan, precip_field * 0.1)
        precip_shifted = np.concatenate(
            [precip_mm[:, _CPC_LON_HALF:], precip_mm[:, :_CPC_LON_HALF]],
            axis=1,
        ).astype(np.float32)

        return precip_shifted, stations_shifted

    def extract_day_from_cpc_file(
        self,
        cpc_file: str,
        basin_ids: list[str],
        weights_dict: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        """Extract 1 day of CPC precipitation and gauge counts for basins."""
        num_basins = len(basin_ids)
        res_precip = np.full(num_basins, np.nan, dtype=np.float32)
        res_stations = np.full(num_basins, np.nan, dtype=np.float32)
        res_missing = np.ones(num_basins, dtype=np.float32)
        precip_2d, stations_2d = self.parse_cpc_file_fields(cpc_file)
        for b_idx, b_id in enumerate(basin_ids):
            if b_id not in weights_dict:
                continue
            lat_idx, lon_idx, w = weights_dict[b_id]
            if len(w) == 0:
                continue
            p_val, miss_frac = _weighted_mean_valid_with_coverage(
                precip_2d[lat_idx, lon_idx], w
            )
            s_val, _ = _weighted_mean_valid_with_coverage(
                stations_2d[lat_idx, lon_idx], w
            )
            res_precip[b_idx] = p_val
            res_stations[b_idx] = s_val
            res_missing[b_idx] = miss_frac
        return {
            'cpc_precipitation': res_precip,
            'cpc_num_stations': res_stations,
            'cpc_missing_fraction': res_missing,
        }

    def extract_for_basins_psl(
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_dt: str | pd.Timestamp,
        end_dt: str | pd.Timestamp,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002 - positional flag
    ) -> xr.Dataset:
        """Extract CPC daily precipitation from NOAA PSL yearly NetCDF."""
        start_norm = normalize_utc_date(start_dt)
        end_norm = normalize_utc_date(end_dt)
        basin_ids = list(basins_gdf.index)
        date_idx = pd.date_range(start_norm, end_norm, freq='D')
        date_to_idx = {d: idx for idx, d in enumerate(date_idx)}

        sub_lats, sub_lons, lat_idx, lon_idx = _resolve_cpc_grid_subset(
            self.lats,
            self.lons,
            basins_gdf,
            weights_matrix=weights_matrix,
            use_bounding_box=use_bounding_box,
        )

        matrix = align_or_build_weights(
            basins_gdf,
            sub_lats,
            sub_lons,
            weights_matrix=weights_matrix,
            strict_weights=weights_matrix is not None,
            default_res=_CPC_RES_DEG,
        )

        precip_matrix = np.full(
            (len(basin_ids), len(date_idx)), np.nan, dtype=np.float32
        )
        stations_matrix = np.full(
            (len(basin_ids), len(date_idx)), np.nan, dtype=np.float32
        )
        missing_matrix = np.ones(
            (len(basin_ids), len(date_idx)), dtype=np.float32
        )
        _warn_psl_missing_stations_once(self.data_dir)

        years = sorted({d.year for d in date_idx})
        for yr in years:
            days_in_year = [d for d in date_idx if d.year == yr]
            nc_path = self._resolve_psl_netcdf_for_year(
                yr,
                required_end_date=max(days_in_year) if days_in_year else None,
            )
            if nc_path is None:
                continue

            with NETCDF_LOCK, netCDF4.Dataset(nc_path, 'r') as nc:
                precip_var = nc.variables['precip']
                date_map = _build_psl_date_map(nc.variables['time'])

                for dt in tqdm.tqdm(
                    days_in_year,
                    desc=f'CPC PSL {yr} [{len(days_in_year)} days]',
                    unit='day',
                ):
                    if dt not in date_map:
                        continue
                    d_idx = date_to_idx[dt]
                    day_shifted = _read_psl_day_slice(precip_var, date_map[dt])
                    if lat_idx is not None and lon_idx is not None:
                        day_shifted = day_shifted[lat_idx, :][:, lon_idx]

                    vals, miss = matrix.reduce_2d_with_coverage(day_shifted)
                    precip_matrix[:, d_idx] = vals
                    missing_matrix[:, d_idx] = miss

        return xr.Dataset(
            data_vars={
                'cpc_precipitation': (['basin', 'date'], precip_matrix),
                'cpc_num_stations': (['basin', 'date'], stations_matrix),
                'cpc_missing_fraction': (['basin', 'date'], missing_matrix),
            },
            coords={
                'basin': basin_ids,
                'date': date_idx.to_numpy(),
            },
        )

    def extract_day_from_psl(
        self,
        dt: str | pd.Timestamp,
        matrix: ZonalWeightMatrix,
    ) -> dict[str, np.ndarray]:
        """Extract 1 day of CPC precipitation from a PSL NetCDF file."""
        dt_norm = normalize_utc_date(dt)
        num_basins = matrix.matrix.shape[0]
        res = np.full(num_basins, np.nan, dtype=np.float32)
        stations = np.full(num_basins, np.nan, dtype=np.float32)
        missing = np.ones(num_basins, dtype=np.float32)
        _warn_psl_missing_stations_once(self.data_dir)

        nc_path = self._resolve_psl_netcdf_for_year(
            dt_norm.year, required_end_date=dt_norm
        )
        if nc_path is None:
            return {
                'cpc_precipitation': res,
                'cpc_num_stations': stations,
                'cpc_missing_fraction': missing,
            }

        with NETCDF_LOCK, netCDF4.Dataset(nc_path, 'r') as nc:
            precip_var = nc.variables['precip']
            date_map = _build_psl_date_map(nc.variables['time'])
            if dt_norm not in date_map:
                return {
                    'cpc_precipitation': res,
                    'cpc_num_stations': stations,
                    'cpc_missing_fraction': missing,
                }
            day_shifted = _read_psl_day_slice(precip_var, date_map[dt_norm])
            day_subset = _subset_cpc_grid_to_matrix(
                day_shifted, self.lats, self.lons, matrix
            )
            res, missing = matrix.reduce_2d_with_coverage(day_subset)

        return {
            'cpc_precipitation': res,
            'cpc_num_stations': stations,
            'cpc_missing_fraction': missing,
        }

    def extract_day(
        self,
        dt: str | pd.Timestamp,
        basins_gdf: gpd.GeoDataFrame,
        matrix: ZonalWeightMatrix | None = None,
        weights_dict: (
            dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None
        ) = None,
    ) -> dict[str, np.ndarray]:
        """Extract 1 day of CPC precipitation across basins."""
        dt_norm = normalize_utc_date(dt)
        if self.source == 'archive':
            ds_day = extract_nowcast_from_archive(
                Product.CPC,
                self.data_dir,
                basins_gdf,
                start_date=dt_norm,
                end_date=dt_norm,
                weights_matrix=matrix,
                use_bounding_box=True,
            )
            return {
                var: ds_day[var].to_numpy()[:, 0].astype(np.float32)
                for var in ds_day.data_vars
            }
        if self.source == 'binary':
            cpc_file = resolve_date_to_cpc_file(self.data_dir, dt_norm)
            if cpc_file and weights_dict is not None:
                return self.extract_day_from_cpc_file(
                    cpc_file, list(basins_gdf.index), weights_dict
                )
            num_basins = len(basins_gdf)
            return {
                'cpc_precipitation': np.full(
                    num_basins, np.nan, dtype=np.float32
                ),
                'cpc_num_stations': np.full(
                    num_basins, np.nan, dtype=np.float32
                ),
                'cpc_missing_fraction': np.ones(num_basins, dtype=np.float32),
            }
        if matrix is None:
            matrix = ZonalWeightMatrix.from_geodataframe(
                basins_gdf,
                self.lats,
                self.lons,
                cell_res_lat=_CPC_RES_DEG,
                cell_res_lon=_CPC_RES_DEG,
            )
        return self.extract_day_from_psl(dt_norm, matrix)

    @override
    def extract_for_basins(
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,
        **kwargs: object,
    ) -> xr.Dataset:
        """Extract CPC daily precipitation and station count for basins."""
        del kwargs
        if start_date is None or end_date is None:
            raise ValueError(
                'CPCExtractor.extract_for_basins requires both start_date and '
                'end_date to be explicitly provided.'
            )
        start_dt = normalize_utc_date(start_date)
        end_dt = normalize_utc_date(end_date)
        if end_dt < start_dt:
            raise ValueError(
                f'end_date ({end_dt}) must be >= start_date ({start_dt}).'
            )

        if self.source == 'archive':
            return extract_nowcast_from_archive(
                Product.CPC,
                self.data_dir,
                basins_gdf,
                start_date=start_dt,
                end_date=end_dt,
                weights_matrix=weights_matrix,
                use_bounding_box=use_bounding_box,
            )

        if self.source == 'psl':
            return self.extract_for_basins_psl(
                basins_gdf,
                start_dt,
                end_dt,
                weights_matrix=weights_matrix,
                use_bounding_box=use_bounding_box,
            )

        if not Path(self.data_dir).is_dir():
            raise FileNotFoundError(
                f'CPC local data directory does not exist: {self.data_dir!r}'
            )

        basin_ids = list(basins_gdf.index)
        date_idx = pd.date_range(start_dt, end_dt, freq='D')

        sub_lats, sub_lons, lat_idx, lon_idx = _resolve_cpc_grid_subset(
            self.lats,
            self.lons,
            basins_gdf,
            weights_matrix=weights_matrix,
            use_bounding_box=use_bounding_box,
        )
        matrix = align_or_build_weights(
            basins_gdf,
            sub_lats,
            sub_lons,
            weights_matrix=weights_matrix,
            strict_weights=weights_matrix is not None,
            default_res=_CPC_RES_DEG,
        )

        precip_matrix = np.full(
            (len(basin_ids), len(date_idx)), np.nan, dtype=np.float32
        )
        stations_matrix = np.full(
            (len(basin_ids), len(date_idx)), np.nan, dtype=np.float32
        )
        missing_matrix = np.ones(
            (len(basin_ids), len(date_idx)), dtype=np.float32
        )

        files_found = 0
        for d_idx, dt in enumerate(
            tqdm.tqdm(
                date_idx,
                desc=(
                    f'CPC [{start_dt.strftime("%Y-%m-%d")} to '
                    f'{end_dt.strftime("%Y-%m-%d")}]'
                ),
                unit='day',
                leave=True,
            )
        ):
            fpath = resolve_date_to_cpc_file(self.data_dir, dt)
            if fpath:
                files_found += 1
                precip_2d, stations_2d = self.parse_cpc_file_fields(fpath)
                if lat_idx is not None and lon_idx is not None:
                    precip_2d = precip_2d[lat_idx, :][:, lon_idx]
                    stations_2d = stations_2d[lat_idx, :][:, lon_idx]
                p_vals, miss = matrix.reduce_2d_with_coverage(precip_2d)
                s_vals, _ = matrix.reduce_2d_with_coverage(stations_2d)
                precip_matrix[:, d_idx] = p_vals
                stations_matrix[:, d_idx] = s_vals
                missing_matrix[:, d_idx] = miss

        if files_found == 0:
            raise FileNotFoundError(
                f'No CPC binary files found in {self.data_dir!r} for date '
                f'range [{start_dt.strftime("%Y-%m-%d")}, '
                f'{end_dt.strftime("%Y-%m-%d")}].'
            )

        return xr.Dataset(
            data_vars={
                'cpc_precipitation': (['basin', 'date'], precip_matrix),
                'cpc_num_stations': (['basin', 'date'], stations_matrix),
                'cpc_missing_fraction': (['basin', 'date'], missing_matrix),
            },
            coords={
                'basin': basin_ids,
                'date': date_idx.to_numpy(),
            },
        )
