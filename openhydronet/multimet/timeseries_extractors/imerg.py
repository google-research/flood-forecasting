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

"""Extractor for NASA GPM IMERG Early Precipitation."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, override

import numpy as np
import pandas as pd
import tqdm
import xarray as xr

from openhydronet.multimet.timeseries_extractors._common import (
    DEFAULT_BBOX_BUFFER_DEGREES,
    align_or_build_weights,
    ensure_private_cache_dir,
    extract_archive_day,
    has_missing_geometries,
    narrow_dataset_to_weights,
    normalize_source_mode,
    normalize_utc_date,
    resolve_grid_subset_for_weights,
    validate_date_bounds,
)
from openhydronet.multimet.timeseries_extractors.base import BaseExtractor
from openhydronet.multimet.timeseries_extractors.config import (
    DEFAULT_STORAGE_PATHS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    extract_nowcast_from_archive,
    format_archive_uri_hint,
)
from openhydronet.multimet.utils.earthdata import (
    DEFAULT_GESDISC_URL,
    LAT_COUNT,
    LON_COUNT,
    MIN_IMERG_BYTES,
    NETCDF_LOCK,
    EarthdataSession,
    accumulate_imerg_h5_day,
    download_daily_imerg,
    has_valid_imerg_header,
)
from openhydronet.multimet.utils.spatial import slice_dataset_by_bounds
from openhydronet.multimet.utils.zonal import (
    ZonalWeightCalculator,
    ZonalWeightMatrix,
)
from openhydronet.multimet.utils.zonal import (
    weighted_mean_valid_with_coverage as _weighted_mean_valid_with_coverage,
)
from openhydronet.utils.file_paths import get_cache_root
from openhydronet.utils.http import ThreadLocalSessionMixin

if TYPE_CHECKING:
    import geopandas as gpd

logger = logging.getLogger(__name__)

# NASA GPM IMERG Early V07 transitioned from V07B to V07C on 2026-03-04
# (see NASA GES DISC GPM_3IMERGDE.07 production release schedule).
IMERG_V07C_CUTOVER_DATE = '20260304'

# Maximum trailing publication lag (in days) allowed for real-time IMERG Early
# daily files on NASA GES DISC before raising FileNotFoundError.
MAX_PUBLICATION_LAG_DAYS = 7

_IMERG_RES_DEG = 0.1
_LOCAL_DAILY_SUFFIXES = ('.nc4', '.nc', '.HDF5', '.h5')
_CACHE_DAILY_SUFFIXES = ('.nc4', '.nc')
_H5_SUFFIXES = ('.RT-H5', '.HDF5', '.h5')


def _matches_date_token(filename: str, date_str: str) -> bool:
    """Return True if ``filename`` contains ``date_str`` as a whole token."""
    pattern = re.compile(rf'(?:^|[._-]){re.escape(date_str)}(?:[._-]|$)')
    return pattern.search(filename) is not None


def _resolve_imerg_cache_dir() -> Path:
    """Resolve the IMERG staging cache directory (user-private ``0o700``)."""
    env_cache = os.environ.get('MULTIMET_IMERG_CACHE', '').strip()
    if env_cache:
        return ensure_private_cache_dir(Path(env_cache))
    return ensure_private_cache_dir(get_cache_root() / 'imerg')


def resolve_date_to_imerg_files(
    storage_dir: str, dt: str | pd.Timestamp
) -> list[str]:
    """Resolve a date to its corresponding local IMERG HDF5 file(s)."""
    dt_norm = normalize_utc_date(dt)
    month_dir = Path(storage_dir) / dt_norm.strftime('%Y%m')
    day_str = dt_norm.strftime('%Y%m%d')

    if not month_dir.is_dir():
        return []

    return [
        str(entry)
        for entry in sorted(month_dir.iterdir(), key=lambda p: p.name)
        if entry.is_file()
        and _matches_date_token(entry.name, day_str)
        and entry.name.endswith(_H5_SUFFIXES)
    ]


class IMERGExtractor(ThreadLocalSessionMixin, BaseExtractor):
    """Extractor for NASA GPM IMERG Early Precipitation (0.1 deg global)."""

    def __init__(  # noqa: PLR0913, PLR0917 - flat explicit constructor kwargs
        self,
        data_dir: str | None = None,
        source: str = 'auto',
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
        netrc_path: str | None = None,
        imerg_version: str | None = None,
    ):
        """Initialize the IMERG extractor for archive, GES DISC, or HDF5."""
        BaseExtractor.__init__(self, Product.IMERG, data_dir)
        ThreadLocalSessionMixin.__init__(self)
        self.imerg_version = (
            str(imerg_version).strip() if imerg_version is not None else None
        )
        default_url = DEFAULT_STORAGE_PATHS[Product.IMERG].get(
            'gesdisc_url',
            f'{DEFAULT_GESDISC_URL}/',
        )

        self.source = normalize_source_mode(
            Product.IMERG, source, data_dir=data_dir
        )
        if self.source == 'archive':
            if data_dir is None or not str(data_dir).strip():
                hint = format_archive_uri_hint('IMERG')
                raise ValueError(
                    "IMERGExtractor with source='archive' requires an "
                    f'explicit Zarr store URI or path via data_dir{hint}.'
                )
            self.data_dir = str(data_dir)
        elif self.source == 'h5':
            if data_dir is None or not str(data_dir).strip():
                raise ValueError(
                    "IMERGExtractor with source='h5' requires an explicit "
                    'local directory via data_dir.'
                )
            self.data_dir = str(data_dir)
        else:
            self.data_dir = (
                str(data_dir) if data_dir is not None else default_url
            )

        if self.source == 'gesdisc' and self.data_dir.lower().startswith(
            'http://'
        ):
            raise ValueError(
                "Insecure 'http://' URLs are not permitted for IMERG GES DISC "
                f"downloads; use 'https://' (got {self.data_dir!r})."
            )

        self._session_kwargs = {
            'username': username,
            'password': password,
            'token': token,
            'netrc_path': netrc_path,
        }

        # Standard IMERG grid: 1800 lats x 3600 lons (0.1 deg)
        self.lats = np.linspace(-89.95, 89.95, LAT_COUNT, dtype=np.float64)
        self.lons = np.linspace(-179.95, 179.95, LON_COUNT, dtype=np.float64)
        self.zonal_calc = ZonalWeightCalculator(
            self.lats,
            self.lons,
            cell_res_lat=_IMERG_RES_DEG,
            cell_res_lon=_IMERG_RES_DEG,
        )
        self._cached_nc4_matrix: (
            tuple[tuple[str, ...], ZonalWeightMatrix] | None
        ) = None

    def _create_session(self) -> EarthdataSession:
        """Create a new thread-local ``EarthdataSession``."""
        return EarthdataSession(**self._session_kwargs)

    def _resolve_gesdisc_base_url(self) -> str:
        """Return the validated HTTPS base URL for NASA GES DISC downloads."""
        if self.data_dir.lower().startswith('http://'):
            raise ValueError(
                "Insecure 'http://' URLs are not permitted for IMERG GES DISC "
                f"downloads; use 'https://' (got {self.data_dir!r})."
            )
        if self.data_dir.lower().startswith('https://'):
            return self.data_dir
        return DEFAULT_GESDISC_URL

    def _resolve_imerg_version_for_date(self, date_str: str) -> str:
        """Return the expected IMERG V07 version suffix for ``YYYYMMDD``."""
        if self.imerg_version:
            return self.imerg_version
        return 'V07C' if date_str >= IMERG_V07C_CUTOVER_DATE else 'V07B'

    @staticmethod
    def _scan_dir_for_date(
        directory: Path,
        date_str: str,
        suffixes: tuple[str, ...],
        *,
        require_valid_header: bool = True,
    ) -> str | None:
        """Return first sorted file in ``directory`` matching ``date_str``."""
        if not directory.is_dir():
            return None
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            if (
                entry.is_file()
                and _matches_date_token(entry.name, date_str)
                and entry.name.endswith(suffixes)
                and entry.stat().st_size >= MIN_IMERG_BYTES
                and (not require_valid_header or has_valid_imerg_header(entry))
            ):
                return str(entry)
        return None

    def _daily_filename(self, date_str: str) -> str:
        """Return the canonical daily IMERG NetCDF-4 filename."""
        ver = self._resolve_imerg_version_for_date(date_str)
        return f'3B-DAY-E.MS.MRG.3IMERG.{date_str}-S000000-E235959.{ver}.nc4'

    def _find_local_daily_file(self, dt: str | pd.Timestamp) -> str | None:
        """Return a locally cached or stored daily IMERG file if present."""
        dt_norm = normalize_utc_date(dt)
        date_str = dt_norm.strftime('%Y%m%d')

        data_path = Path(self.data_dir)
        if data_path.is_dir():
            for search_dir in (
                data_path,
                data_path / str(dt_norm.year) / f'{dt_norm.month:02d}',
            ):
                hit = self._scan_dir_for_date(
                    search_dir, date_str, _LOCAL_DAILY_SUFFIXES
                )
                if hit is not None:
                    return hit

        cache_dir = _resolve_imerg_cache_dir()
        cached_path = cache_dir / self._daily_filename(date_str)
        if (
            cached_path.is_file()
            and cached_path.stat().st_size >= MIN_IMERG_BYTES
            and has_valid_imerg_header(cached_path)
        ):
            return str(cached_path)

        return self._scan_dir_for_date(
            cache_dir, date_str, _CACHE_DAILY_SUFFIXES
        )

    def get_daily_file(self, dt: str | pd.Timestamp) -> str:
        """Find or download the daily IMERG NetCDF-4 file for a given date."""
        dt_norm = normalize_utc_date(dt)
        local_hit = self._find_local_daily_file(dt_norm)
        if local_hit is not None:
            return local_hit

        date_str = dt_norm.strftime('%Y%m%d')
        cache_dir = _resolve_imerg_cache_dir()
        base_url = self._resolve_gesdisc_base_url()
        filename = self._daily_filename(date_str)
        url = (
            f'{base_url.rstrip("/")}/{dt_norm.year}/'
            f'{dt_norm.month:02d}/{filename}'
        )
        return download_daily_imerg(
            url, str(cache_dir / filename), session=self.session
        )

    def _get_or_build_nc4_matrix(
        self,
        basins_gdf: gpd.GeoDataFrame,
        sub_lats: np.ndarray,
        sub_lons: np.ndarray,
        weights_matrix: ZonalWeightMatrix | None,
    ) -> ZonalWeightMatrix:
        """Return a matching ``ZonalWeightMatrix``, caching across days."""
        if weights_matrix is not None:
            return align_or_build_weights(
                basins_gdf,
                sub_lats,
                sub_lons,
                weights_matrix=weights_matrix,
                strict_weights=True,
                default_res=_IMERG_RES_DEG,
            )

        basin_keys = tuple(str(b) for b in basins_gdf.index)
        target_shape = (len(sub_lats), len(sub_lons))
        if self._cached_nc4_matrix is not None:
            cached_keys, cached_mat = self._cached_nc4_matrix
            if (
                cached_keys == basin_keys
                and cached_mat.grid_shape == target_shape
                and np.allclose(cached_mat.lats, sub_lats)
                and np.allclose(cached_mat.lons, sub_lons)
            ):
                return cached_mat

        matrix = align_or_build_weights(
            basins_gdf,
            sub_lats,
            sub_lons,
            default_res=_IMERG_RES_DEG,
        )
        self._cached_nc4_matrix = (basin_keys, matrix)
        return matrix

    def extract_day_from_nc4(
        self,
        nc_path: str,
        basins_gdf: gpd.GeoDataFrame,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002 - positional flag
    ) -> dict[str, np.ndarray]:
        """Extract 1 day of IMERG precipitation from a daily NetCDF-4 file."""
        with (
            NETCDF_LOCK,
            xr.open_dataset(nc_path, decode_timedelta=False) as ds,
        ):
            if 'precipitation' not in ds:
                raise KeyError(
                    f"IMERG V07 variable 'precipitation' not found in "
                    f'{nc_path}. Variables: {list(ds.data_vars.keys())}'
                )
            da = ds['precipitation']
            if 'time' in da.dims:
                da = da.squeeze('time')
            if da.dims == ('lon', 'lat'):
                da = da.transpose('lat', 'lon')

            if use_bounding_box and not has_missing_geometries(basins_gdf):
                sub_da = slice_dataset_by_bounds(
                    da,
                    bounds=basins_gdf,
                    buffer_degrees=DEFAULT_BBOX_BUFFER_DEGREES,
                    lat_dim='lat',
                    lon_dim='lon',
                    target_lon_range='minus180_180',
                )
            else:
                sub_da = da

            sub_da = narrow_dataset_to_weights(
                sub_da, weights_matrix, lat_dim='lat', lon_dim='lon'
            ).load()
            sub_lats = np.asarray(sub_da['lat'].to_numpy(), dtype=np.float64)
            sub_lons = np.asarray(sub_da['lon'].to_numpy(), dtype=np.float64)
            raw_vals = np.asarray(sub_da.to_numpy(), dtype=np.float32)

        raw_vals = np.where(
            (raw_vals < 0) | ~np.isfinite(raw_vals), np.nan, raw_vals
        )
        matrix = self._get_or_build_nc4_matrix(
            basins_gdf, sub_lats, sub_lons, weights_matrix
        )
        res, missing = matrix.reduce_2d_with_coverage(raw_vals)
        return {
            'imerg_precipitation': res,
            'imerg_missing_fraction': missing,
        }

    def extract_day_from_imerg_files(
        self,
        imerg_files: list[str],
        basin_ids: list[str],
        weights_dict: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        """Extract 1 day of IMERG precipitation across 48 half-hourly HDF5s."""
        num_basins = len(basin_ids)
        res = np.full(num_basins, np.nan, dtype=np.float32)
        missing_out = np.ones(num_basins, dtype=np.float32)

        try:
            daily_grid = accumulate_imerg_h5_day(imerg_files)
        except (ValueError, KeyError, OSError) as err:
            logger.warning(
                'Skipping incomplete or invalid IMERG HDF5 day: %s', err
            )
            return {
                'imerg_precipitation': res,
                'imerg_missing_fraction': missing_out,
            }

        for b_idx, b_id in enumerate(basin_ids):
            if b_id not in weights_dict:
                continue
            lat_idx, lon_idx, w = weights_dict[b_id]
            if len(w) == 0:
                continue
            vals = daily_grid[lat_idx, lon_idx]
            val_mean, m_frac = _weighted_mean_valid_with_coverage(vals, w)
            res[b_idx] = val_mean
            missing_out[b_idx] = m_frac

        return {
            'imerg_precipitation': res,
            'imerg_missing_fraction': missing_out,
        }

    def extract_day(
        self,
        dt: str | pd.Timestamp,
        basins_gdf: gpd.GeoDataFrame,
        matrix: ZonalWeightMatrix | None = None,
        weights_dict: (
            dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None
        ) = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002 - positional flag
    ) -> dict[str, np.ndarray]:
        """Extract 1 day of IMERG precipitation across basins."""
        dt_norm = normalize_utc_date(dt)
        if self.source == 'archive':
            return extract_archive_day(
                Product.IMERG,
                self.data_dir,
                dt_norm,
                basins_gdf,
                matrix=matrix,
                use_bounding_box=use_bounding_box,
            )
        if self.source == 'gesdisc':
            preexisting_path = self._find_local_daily_file(dt_norm)
            nc_path = self.get_daily_file(dt_norm)
            real_nc_path = Path(nc_path).resolve()
            newly_downloaded = preexisting_path is None or (
                real_nc_path != Path(preexisting_path).resolve()
            )
            try:
                return self.extract_day_from_nc4(
                    nc_path,
                    basins_gdf,
                    weights_matrix=matrix,
                    use_bounding_box=use_bounding_box,
                )
            finally:
                cache_dir = _resolve_imerg_cache_dir().resolve()
                if (
                    newly_downloaded
                    and real_nc_path.is_relative_to(cache_dir)
                    and real_nc_path != cache_dir
                    and real_nc_path.exists()
                ):
                    real_nc_path.unlink(missing_ok=True)

        imerg_files = resolve_date_to_imerg_files(self.data_dir, dt_norm)
        basin_ids = list(basins_gdf.index)
        if weights_dict is None:
            weights_dict = {}
            for b_id in basin_ids:
                geom = basins_gdf.loc[b_id].geometry
                w = self.zonal_calc.compute_weights(b_id, geom)
                if w is not None:
                    weights_dict[b_id] = w
        return self.extract_day_from_imerg_files(
            imerg_files, basin_ids, weights_dict
        )

    def _extract_for_basins_gesdisc(
        self,
        basins_gdf: gpd.GeoDataFrame,
        date_idx: pd.DatetimeIndex,
        *,
        weights_matrix: ZonalWeightMatrix | None,
        use_bounding_box: bool,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Extract daily IMERG precipitation from GES DISC NetCDF-4 files."""
        n_basins = len(basins_gdf)
        n_dates = len(date_idx)
        precip_matrix = np.full((n_basins, n_dates), np.nan, dtype=np.float32)
        missing_matrix = np.ones((n_basins, n_dates), dtype=np.float32)
        versions_used: list[str] = []

        lag_cutoff_dt = normalize_utc_date(
            pd.Timestamp.now('UTC')
        ) - pd.Timedelta(days=MAX_PUBLICATION_LAG_DAYS)
        desc = (
            f'IMERG GES-DISC [{date_idx[0].strftime("%Y-%m-%d")} to '
            f'{date_idx[-1].strftime("%Y-%m-%d")}]'
        )
        for d_idx, dt in enumerate(
            tqdm.tqdm(date_idx, desc=desc, unit='day', leave=True)
        ):
            try:
                day_res = self.extract_day(
                    dt,
                    basins_gdf,
                    matrix=weights_matrix,
                    use_bounding_box=use_bounding_box,
                )
            except FileNotFoundError as exc:
                if dt > lag_cutoff_dt:
                    logger.warning(
                        'IMERG daily file within %d-day publication lag '
                        'not available for %s; leaving as NaN.',
                        MAX_PUBLICATION_LAG_DAYS,
                        dt.strftime('%Y-%m-%d'),
                    )
                    continue
                raise FileNotFoundError(
                    f'Missing IMERG daily file for '
                    f'{dt.strftime("%Y-%m-%d")} (outside '
                    f'{MAX_PUBLICATION_LAG_DAYS}-day publication lag).'
                ) from exc
            ver = self._resolve_imerg_version_for_date(dt.strftime('%Y%m%d'))
            if ver not in versions_used:
                versions_used.append(ver)
            precip_matrix[:, d_idx] = day_res['imerg_precipitation']
            if 'imerg_missing_fraction' in day_res:
                missing_matrix[:, d_idx] = day_res['imerg_missing_fraction']
        return precip_matrix, missing_matrix, versions_used

    def _extract_for_basins_h5(
        self,
        basins_gdf: gpd.GeoDataFrame,
        date_idx: pd.DatetimeIndex,
        *,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract daily IMERG precipitation from local half-hourly HDF5s."""
        if not Path(self.data_dir).is_dir():
            raise FileNotFoundError(
                f'IMERG local data directory does not exist: {self.data_dir!r}'
            )

        basin_ids = list(basins_gdf.index)
        n_basins = len(basin_ids)
        n_dates = len(date_idx)
        precip_matrix = np.full((n_basins, n_dates), np.nan, dtype=np.float32)
        missing_matrix = np.ones((n_basins, n_dates), dtype=np.float32)

        sub_lats, sub_lons, lat_idx, lon_idx = resolve_grid_subset_for_weights(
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
            default_res=_IMERG_RES_DEG,
        )

        desc = (
            f'IMERG [{date_idx[0].strftime("%Y-%m-%d")} to '
            f'{date_idx[-1].strftime("%Y-%m-%d")}]'
        )
        files_found = 0
        for d_idx, dt in enumerate(
            tqdm.tqdm(date_idx, desc=desc, unit='day', leave=True)
        ):
            sub_files = resolve_date_to_imerg_files(self.data_dir, dt)
            if sub_files:
                files_found += len(sub_files)
                try:
                    daily_grid = accumulate_imerg_h5_day(sub_files)
                except (ValueError, KeyError, OSError) as err:
                    logger.warning(
                        'Skipping incomplete or invalid IMERG HDF5 day: %s',
                        err,
                    )
                    continue
                if lat_idx is not None and lon_idx is not None:
                    daily_grid = daily_grid[lat_idx, :][:, lon_idx]
                vals, miss = matrix.reduce_2d_with_coverage(daily_grid)
                precip_matrix[:, d_idx] = vals
                missing_matrix[:, d_idx] = miss

        if files_found == 0:
            raise FileNotFoundError(
                f'No IMERG HDF5 files found in {self.data_dir!r} for date '
                f'range [{date_idx[0].strftime("%Y-%m-%d")}, '
                f'{date_idx[-1].strftime("%Y-%m-%d")}].'
            )
        return precip_matrix, missing_matrix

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
        """Extract daily accumulated IMERG precipitation for given basins."""
        del kwargs
        start_dt, end_dt, date_idx = validate_date_bounds(
            start_date,
            end_date,
            caller_name='IMERGExtractor.extract_for_basins',
            return_index=True,
        )

        if self.source == 'archive':
            return extract_nowcast_from_archive(
                Product.IMERG,
                self.data_dir,
                basins_gdf,
                start_date=start_dt,
                end_date=end_dt,
                weights_matrix=weights_matrix,
                use_bounding_box=use_bounding_box,
            )

        basin_ids = list(basins_gdf.index)
        versions_used: list[str] = []
        if self.source == 'gesdisc':
            precip_matrix, missing_matrix, versions_used = (
                self._extract_for_basins_gesdisc(
                    basins_gdf,
                    date_idx,
                    weights_matrix=weights_matrix,
                    use_bounding_box=use_bounding_box,
                )
            )
        else:
            precip_matrix, missing_matrix = self._extract_for_basins_h5(
                basins_gdf,
                date_idx,
                weights_matrix=weights_matrix,
                use_bounding_box=use_bounding_box,
            )

        ds = xr.Dataset(
            data_vars={
                'imerg_precipitation': (['basin', 'date'], precip_matrix),
                'imerg_missing_fraction': (['basin', 'date'], missing_matrix),
            },
            coords={
                'basin': basin_ids,
                'date': date_idx.to_numpy(),
            },
        )
        if versions_used:
            ds.attrs['imerg_versions_used'] = ','.join(versions_used)
        return ds
