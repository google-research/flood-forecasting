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

"""Unified reader and catchment extractor for OpenHydroNet gridded archives.

Supports extracting basin-averaged meteorological time series from
user-supplied gridded Zarr archives (local paths or ``gs://`` URIs) for:

- **CPC** (0.5 deg daily nowcast: ``cpc_precipitation``, ``cpc_num_stations``)
- **IMERG** (0.1 deg daily nowcast: ``imerg_precipitation``)
- **ERA5_LAND** (0.1 deg daily nowcast: 39 ``era5land_*`` surface bands)
- **HRES** (0.1 deg gridded archives, or 0.25 deg WeatherBench 2 / Open Data
  10-day daily forecast: 5 ``hres_*`` surface bands)

Design invariants:

1. **No hardcoded paths or fallback locations:** callers must supply an
   explicit ``store_uri``. Missing or empty URIs raise
   :class:`GriddedArchiveError`.
2. **Missing data in = missing data out:** absent variables or dates within a
   valid archive window remain ``NaN`` and are never substituted from another
   dataset. Missing variables emit at most one warning per
   ``(store_uri, product)`` session so progress bars are never spammed.
3. **Coverage auditing:** every extracted dataset includes the product's
   companion ``<prefix>_missing_fraction`` variable recording the area-weighted
   fraction ``[0.0, 1.0]`` of missing (``NaN``) pixels per basin and timestep.
4. **Transient GCS error resilience:** opening and reading from ``gs://``
   stores retries the *same* URI with exponential backoff before raising.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import time
from typing import TYPE_CHECKING

import dask
import numpy as np
import pandas as pd
import xarray as xr

from openhydronet.multimet.timeseries_extractors._common import (
    align_or_build_weights,
    normalize_utc_date,
)
from openhydronet.multimet.timeseries_extractors.config import (
    FORECAST_LEAD_DAYS,
    MISSING_FRACTION_VAR,
    PRODUCT_BANDS,
    PRODUCT_METADATA_ATTRS,
    Product,
    ProductType,
)
from openhydronet.multimet.utils.spatial import slice_dataset_by_bounds
from openhydronet.multimet.utils.storage import (
    is_remote_target,
    open_zarr_store,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import geopandas as gpd

    from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

logger = logging.getLogger(__name__)

# Deduplication set so missing-variable warnings are emitted at most once per
# (store_uri, product, missing_vars) tuple across an entire process.
_WARNED_MISSING_VARS: set[tuple[str, str, tuple[str, ...]]] = set()

_MAX_LON = 180.0
_FULL_CIRCLE_DEG = 360.0
_COORD_BOUNDS_PAD = 1e-3
_NEG_180_ATOL = 1e-6
_MAX_RETRY_DELAY_S = 16.0


class GriddedArchiveError(ValueError):
    """Raised when a gridded archive cannot be opened or violates schema."""


@dataclasses.dataclass(frozen=True)
class ArchiveBandSpec:
    """Mapping and unit-conversion rule from an archive var to a MultiMet band.

    Attributes:
        target_band: Canonical MultiMet output band name (e.g.
            ``hres_temperature_2m``).
        source_candidates: Ordered candidate variable names in the gridded
            archive that represent this exact physical band (e.g.
            ``('temperature_2m', 'hres_temperature_2m')``).
        scale: Multiplicative scale factor applied when reading native units.
        offset: Additive offset applied after scaling
            (``val * scale + offset``).
        clip_min: Optional minimum physical floor (e.g. ``0.0`` for precip).
        already_converted_names: Source variable names that are already in
            Caravan units (skipping ``scale`` / ``offset`` if matched).
    """

    target_band: str
    source_candidates: tuple[str, ...]
    scale: float = 1.0
    offset: float = 0.0
    clip_min: float | None = None
    already_converted_names: tuple[str, ...] = ()

    def transform(
        self, values: np.ndarray, matched_source_name: str
    ) -> np.ndarray:
        """Apply unit conversion while preserving NaNs."""
        out = np.asarray(values, dtype=np.float32)
        if matched_source_name not in self.already_converted_names and (
            self.scale != 1.0 or self.offset != 0.0
        ):
            out = out * np.float32(self.scale) + np.float32(self.offset)
        if self.clip_min is not None:
            out = np.where(
                np.isfinite(out),
                np.maximum(np.float32(self.clip_min), out),
                out,
            )
        return out.astype(np.float32)


@dataclasses.dataclass(frozen=True)
class GriddedArchiveSpec:
    """Schema specification for a product's gridded Zarr archive."""

    product: Product
    product_type: ProductType
    cell_res_lat: float
    cell_res_lon: float
    bands: tuple[ArchiveBandSpec, ...]
    lead_days: int | None = None


@dataclasses.dataclass(frozen=True)
class _AlignedArchive:
    """Spatially and temporally aligned archive slice with weight matrix."""

    sub: xr.Dataset
    matrix: ZonalWeightMatrix
    resolved_bands: dict[str, tuple[ArchiveBandSpec, str]]
    valid_sub_indices: list[int]
    valid_target_indices: list[int]


ARCHIVE_SPECS: Mapping[Product, GriddedArchiveSpec] = {
    Product.CPC: GriddedArchiveSpec(
        product=Product.CPC,
        product_type=ProductType.NOWCAST,
        cell_res_lat=0.5,
        cell_res_lon=0.5,
        bands=(
            ArchiveBandSpec(
                target_band='cpc_precipitation',
                source_candidates=('cpc_precipitation', 'precip'),
                scale=1.0,
                offset=0.0,
                clip_min=0.0,
                already_converted_names=('cpc_precipitation', 'precip'),
            ),
            ArchiveBandSpec(
                target_band='cpc_num_stations',
                source_candidates=(
                    'cpc_num_stations',
                    'num_stations',
                    'gcount',
                ),
                scale=1.0,
                offset=0.0,
                clip_min=0.0,
                already_converted_names=(
                    'cpc_num_stations',
                    'num_stations',
                    'gcount',
                ),
            ),
        ),
    ),
    Product.IMERG: GriddedArchiveSpec(
        product=Product.IMERG,
        product_type=ProductType.NOWCAST,
        cell_res_lat=0.1,
        cell_res_lon=0.1,
        bands=(
            ArchiveBandSpec(
                target_band='imerg_precipitation',
                source_candidates=('imerg_precipitation', 'precipitation'),
                scale=1.0,
                offset=0.0,
                clip_min=0.0,
                already_converted_names=(
                    'imerg_precipitation',
                    'precipitation',
                ),
            ),
        ),
    ),
    Product.ERA5_LAND: GriddedArchiveSpec(
        product=Product.ERA5_LAND,
        product_type=ProductType.NOWCAST,
        cell_res_lat=0.1,
        cell_res_lon=0.1,
        bands=tuple(
            ArchiveBandSpec(
                target_band=band,
                source_candidates=(band,),
                scale=1.0,
                offset=0.0,
                clip_min=0.0
                if band
                in (
                    'era5land_total_precipitation',
                    'era5land_snow_depth_water_equivalent',
                    'era5land_potential_evaporation_FAO_PENMAN_MONTEITH',
                )
                else None,
                already_converted_names=(band,),
            )
            for band in PRODUCT_BANDS[Product.ERA5_LAND]
        ),
    ),
    Product.HRES: GriddedArchiveSpec(
        product=Product.HRES,
        product_type=ProductType.FORECAST,
        cell_res_lat=0.1,
        cell_res_lon=0.1,
        lead_days=FORECAST_LEAD_DAYS[Product.HRES],
        bands=(
            ArchiveBandSpec(
                target_band='hres_surface_net_solar_radiation',
                source_candidates=(
                    'surface_net_solar_radiation',
                    'hres_surface_net_solar_radiation',
                ),
                scale=1.0 / 86400.0,
                offset=0.0,
                already_converted_names=('hres_surface_net_solar_radiation',),
            ),
            ArchiveBandSpec(
                target_band='hres_surface_net_thermal_radiation',
                source_candidates=(
                    'surface_net_thermal_radiation',
                    'hres_surface_net_thermal_radiation',
                ),
                scale=1.0 / 86400.0,
                offset=0.0,
                already_converted_names=('hres_surface_net_thermal_radiation',),
            ),
            ArchiveBandSpec(
                target_band='hres_surface_pressure',
                source_candidates=(
                    'surface_pressure',
                    'hres_surface_pressure',
                ),
                scale=1e-3,
                offset=0.0,
                already_converted_names=('hres_surface_pressure',),
            ),
            ArchiveBandSpec(
                target_band='hres_temperature_2m',
                source_candidates=(
                    'temperature_2m',
                    'hres_temperature_2m',
                ),
                scale=1.0,
                offset=-273.15,
                already_converted_names=('hres_temperature_2m',),
            ),
            ArchiveBandSpec(
                target_band='hres_total_precipitation',
                source_candidates=(
                    'total_precipitation',
                    'hres_total_precipitation',
                ),
                scale=1000.0,
                offset=0.0,
                clip_min=0.0,
                already_converted_names=('hres_total_precipitation',),
            ),
        ),
    ),
}


def get_archive_spec(product: Product | str) -> GriddedArchiveSpec:
    """Return the :class:`GriddedArchiveSpec` for a MultiMet product."""
    if isinstance(product, str):
        key = product.strip().upper()
        if key not in Product.__members__:
            raise GriddedArchiveError(
                f'Unknown MultiMet product {product!r}. Supported archive '
                f'products: {[p.name for p in ARCHIVE_SPECS]}'
            )
        product = Product[key]
    if product not in ARCHIVE_SPECS:
        raise GriddedArchiveError(
            f'Product {product.value} does not have a gridded archive '
            'specification. Supported archive products: '
            f'{[p.name for p in ARCHIVE_SPECS]}'
        )
    return ARCHIVE_SPECS[product]


def _validate_store_uri(store_uri: str | os.PathLike[str] | None) -> str:
    """Validate that a store URI was explicitly provided by the caller."""
    if store_uri is None:
        raise GriddedArchiveError(
            'A gridded archive URI or path must be explicitly provided by the '
            'user (via data_dir, archive_stores, or --archive-store). '
            'Hardcoded or default archive paths are not permitted.'
        )
    uri_str = str(store_uri).strip()
    if not uri_str:
        raise GriddedArchiveError(
            'Gridded archive store_uri cannot be an empty string.'
        )
    return uri_str


def warn_missing_variables_once(
    store_uri: str, product: Product, missing_bands: Sequence[str]
) -> None:
    """Log a single warning per ``(store_uri, product, missing_bands)``."""
    if not missing_bands or os.environ.get('MULTIMET_DASK_WORKER') == '1':
        return
    key = (
        str(store_uri).rstrip('/'),
        product.value,
        tuple(sorted(missing_bands)),
    )
    if key in _WARNED_MISSING_VARS:
        return
    _WARNED_MISSING_VARS.add(key)
    logger.warning(
        'Gridded archive %s for product %s is missing expected variable(s) '
        '%s. Those band(s) will be populated with NaN (missing data in -> '
        'missing data out).',
        store_uri,
        product.value,
        list(missing_bands),
    )


def open_gridded_archive(
    store_uri: str | os.PathLike[str],
    *,
    consolidated: bool | None = None,
    max_retries: int = 6,
) -> xr.Dataset:
    """Open a Zarr v2 or Zarr v3 gridded archive from local disk or GCS.

    Args:
        store_uri: Explicit path or ``gs://`` URI to the Zarr store.
        consolidated: Optional override for consolidated metadata. If ``None``,
            determined by inspecting ``.zmetadata`` (Zarr v2) or inline
            ``consolidated_metadata`` inside ``zarr.json`` (Zarr v3).
        max_retries: Maximum open attempts for remote stores when transient
            I/O errors (``OSError`` other than ``FileNotFoundError`` /
            ``PermissionError``) occur. Ignored for local paths.

    Returns:
        Lazily opened :class:`xarray.Dataset`.

    Raises:
        GriddedArchiveError: If ``store_uri`` is missing or does not exist.
    """
    uri = _validate_store_uri(store_uri)
    is_remote = is_remote_target(uri)
    attempts = max(1, int(max_retries)) if is_remote else 1
    last_exc: Exception | None = None

    for attempt in range(attempts):
        try:
            return open_zarr_store(uri, consolidated=consolidated)
        except FileNotFoundError as exc:
            raise GriddedArchiveError(
                f'Gridded archive does not exist at {uri!r}: {exc}'
            ) from exc
        except (GriddedArchiveError, PermissionError):
            raise
        except OSError as exc:
            last_exc = exc
            if attempt + 1 >= attempts:
                raise
            delay = min(0.5 * (2**attempt), _MAX_RETRY_DELAY_S)
            logger.warning(
                'Transient error opening gridded archive %s (attempt %d/%d): '
                '%s; retrying in %.1fs',
                uri,
                attempt + 1,
                attempts,
                exc,
                delay,
            )
            time.sleep(delay)

    raise RuntimeError(f'Failed to open gridded archive {uri!r}') from last_exc


def _parse_required_date_range(
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DatetimeIndex]:
    """Validate that ``start_date`` and ``end_date`` were explicitly given."""
    if start_date is None or end_date is None:
        raise ValueError(
            'Both start_date and end_date must be explicitly provided; '
            'default placeholder dates are not permitted.'
        )
    start_dt = normalize_utc_date(start_date)
    end_dt = normalize_utc_date(end_date)
    if end_dt < start_dt:
        raise ValueError(
            f'end_date ({end_dt.strftime("%Y-%m-%d")}) must be >= '
            f'start_date ({start_dt.strftime("%Y-%m-%d")}).'
        )
    date_idx = pd.date_range(start_dt, end_dt, freq='D')
    return start_dt, end_dt, date_idx


def _normalize_archive_longitudes(sub: xr.Dataset) -> xr.Dataset:
    """Wrap ``[0, 360)`` longitudes to ``[-180, 180)`` without duplicating."""
    lon_vals = np.asarray(sub['longitude'].to_numpy(), dtype=np.float64)
    if not np.any(lon_vals > _MAX_LON):
        return sub
    has_neg_180 = bool(
        np.any(np.isclose(lon_vals, -_MAX_LON, atol=_NEG_180_ATOL))
    )
    wrap_mask = lon_vals > _MAX_LON if has_neg_180 else lon_vals >= _MAX_LON
    converted_lons = np.where(
        wrap_mask, lon_vals - _FULL_CIRCLE_DEG, lon_vals
    ).astype(sub['longitude'].dtype)
    return sub.assign_coords(longitude=converted_lons).sortby('longitude')


def _prepare_spatial_subset_and_weights(
    ds_sub: xr.Dataset,
    basins_gdf: gpd.GeoDataFrame,
    spec: GriddedArchiveSpec,
    weights_matrix: ZonalWeightMatrix | None,
    *,
    use_bounding_box: bool,
) -> tuple[xr.Dataset, ZonalWeightMatrix]:
    """Slice ``ds_sub`` spatially to ``[-180, 180)`` and align weights."""
    full_lats = np.asarray(ds_sub['latitude'].to_numpy(), dtype=np.float64)
    full_lons = np.asarray(ds_sub['longitude'].to_numpy(), dtype=np.float64)
    res_lat = (
        abs(float(full_lats[1] - full_lats[0]))
        if len(full_lats) > 1
        else spec.cell_res_lat
    )
    res_lon = (
        abs(float(full_lons[1] - full_lons[0]))
        if len(full_lons) > 1
        else spec.cell_res_lon
    )

    if use_bounding_box:
        sub = slice_dataset_by_bounds(
            ds_sub,
            bounds=basins_gdf,
            buffer_degrees=max(0.5, res_lat * 2.0, res_lon * 2.0),
            lat_dim='latitude',
            lon_dim='longitude',
            target_lon_range='minus180_180',
        )
    else:
        sub = ds_sub

    sub = _normalize_archive_longitudes(sub)
    sub_lats = np.asarray(sub['latitude'].to_numpy(), dtype=np.float64)
    sub_lons = np.asarray(sub['longitude'].to_numpy(), dtype=np.float64)

    if weights_matrix is not None:
        wm_lats = np.asarray(weights_matrix.lats, dtype=np.float64)
        wm_lons = np.asarray(weights_matrix.lons, dtype=np.float64)
        wm_lat_min = float(np.min(wm_lats)) - _COORD_BOUNDS_PAD
        wm_lat_max = float(np.max(wm_lats)) + _COORD_BOUNDS_PAD
        lat_mask = (sub_lats >= wm_lat_min) & (sub_lats <= wm_lat_max)
        lon_diffs = (
            sub_lons[:, None] - wm_lons[None, :] + _MAX_LON
        ) % _FULL_CIRCLE_DEG - _MAX_LON
        lon_mask = np.any(np.abs(lon_diffs) <= _COORD_BOUNDS_PAD, axis=1)
        if not np.any(lat_mask) or not np.any(lon_mask):
            raise ValueError(
                'Precomputed ZonalWeightMatrix cannot be aligned: no spatial '
                'overlap with archive grid coordinates.'
            )
        if not np.all(lat_mask) or not np.all(lon_mask):
            sub = sub.isel(
                latitude=np.where(lat_mask)[0],
                longitude=np.where(lon_mask)[0],
            )
            sub_lats = np.asarray(sub['latitude'].to_numpy(), dtype=np.float64)
            sub_lons = np.asarray(sub['longitude'].to_numpy(), dtype=np.float64)

    default_res = res_lat if np.isclose(res_lat, res_lon) else None
    matrix = align_or_build_weights(
        basins_gdf,
        sub_lats,
        sub_lons,
        weights_matrix=weights_matrix,
        strict_weights=weights_matrix is not None,
        default_res=default_res,
    )
    return sub, matrix


def resolve_band_sources(
    ds: xr.Dataset,
    spec: GriddedArchiveSpec,
    store_uri: str,
) -> tuple[dict[str, tuple[ArchiveBandSpec, str]], tuple[str, ...]]:
    """Resolve available archive variables and warn once for absent bands."""
    resolved: dict[str, tuple[ArchiveBandSpec, str]] = {}
    missing_bands: list[str] = []
    for band_spec in spec.bands:
        matched = next(
            (
                cand
                for cand in band_spec.source_candidates
                if cand in ds.data_vars
            ),
            None,
        )
        if matched is not None:
            resolved[band_spec.target_band] = (band_spec, matched)
        else:
            missing_bands.append(band_spec.target_band)

    if not resolved:
        raise GriddedArchiveError(
            f'Gridded archive at {store_uri!r} contains none of the expected '
            f'variables for {spec.product.value}. Expected one of '
            f'{[b.source_candidates for b in spec.bands]}; found '
            f'{list(ds.data_vars)}.'
        )

    if missing_bands:
        warn_missing_variables_once(store_uri, spec.product, missing_bands)

    return resolved, tuple(missing_bands)


@contextlib.contextmanager
def _open_and_align_archive(  # noqa: PLR0913 - shared internal alignment helper
    uri: str,
    spec: GriddedArchiveSpec,
    basins_gdf: gpd.GeoDataFrame,
    *,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    date_idx: pd.DatetimeIndex,
    required_dims: Sequence[str] = (),
    weights_matrix: ZonalWeightMatrix | None = None,
    use_bounding_box: bool = True,
    max_retries: int = 6,
) -> Iterator[_AlignedArchive]:
    """Open, validate, slice, and align a gridded archive inside a context."""
    with open_gridded_archive(uri, max_retries=max_retries) as ds_raw:
        if 'time' not in ds_raw.coords and 'time' not in ds_raw.dims:
            raise GriddedArchiveError(
                f"Gridded archive at {uri!r} is missing 'time' coordinate."
            )
        for dim_name in required_dims:
            if dim_name not in ds_raw.coords and dim_name not in ds_raw.dims:
                raise GriddedArchiveError(
                    f'{spec.product_type.value.capitalize()} archive at '
                    f"{uri!r} is missing '{dim_name}' coordinate."
                )

        archive_times = pd.DatetimeIndex(
            pd.to_datetime(ds_raw['time'].to_numpy()).floor('D')
        )
        if len(archive_times) == 0:
            raise GriddedArchiveError(
                f'Gridded archive at {uri!r} has an empty time axis.'
            )

        if end_dt < archive_times.min() or start_dt > archive_times.max():
            raise GriddedArchiveError(
                f'Requested date range [{start_dt.strftime("%Y-%m-%d")}, '
                f'{end_dt.strftime("%Y-%m-%d")}] has no overlap with '
                f'{spec.product.value} archive at {uri!r} (available range: '
                f'[{archive_times.min().strftime("%Y-%m-%d")}, '
                f'{archive_times.max().strftime("%Y-%m-%d")}]).'
            )

        resolved_bands, _ = resolve_band_sources(ds_raw, spec, uri)

        time_slice = slice(
            start_dt.strftime('%Y-%m-%d'), end_dt.strftime('%Y-%m-%d')
        )
        ds_time = ds_raw.sel(time=time_slice)
        if len(ds_time['time']) == 0:
            raise GriddedArchiveError(
                f'No timestamps found in {spec.product.value} archive at '
                f'{uri!r} within [{start_dt.strftime("%Y-%m-%d")}, '
                f'{end_dt.strftime("%Y-%m-%d")}].'
            )

        sub, matrix = _prepare_spatial_subset_and_weights(
            ds_time,
            basins_gdf,
            spec,
            weights_matrix,
            use_bounding_box=use_bounding_box,
        )

        sub_dates = pd.DatetimeIndex(
            pd.to_datetime(sub['time'].to_numpy()).floor('D')
        )
        date_to_target = {d: idx for idx, d in enumerate(date_idx)}
        valid_sub_indices: list[int] = []
        valid_target_indices: list[int] = []
        for s_idx, d in enumerate(sub_dates):
            if d in date_to_target:
                valid_sub_indices.append(s_idx)
                valid_target_indices.append(date_to_target[d])

        yield _AlignedArchive(
            sub=sub,
            matrix=matrix,
            resolved_bands=resolved_bands,
            valid_sub_indices=valid_sub_indices,
            valid_target_indices=valid_target_indices,
        )


def extract_nowcast_from_archive(  # noqa: PLR0913 - flat explicit public API
    product: Product | str,
    store_uri: str | os.PathLike[str],
    basins_gdf: gpd.GeoDataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    *,
    weights_matrix: ZonalWeightMatrix | None = None,
    use_bounding_box: bool = True,
    max_retries: int = 6,
) -> xr.Dataset:
    """Extract basin-averaged daily nowcast time series from a Zarr archive."""
    spec = get_archive_spec(product)
    if spec.product_type != ProductType.NOWCAST:
        raise GriddedArchiveError(
            f'Product {spec.product.value} is a {spec.product_type.value}, '
            'not a nowcast.'
        )
    uri = _validate_store_uri(store_uri)
    start_dt, end_dt, date_idx = _parse_required_date_range(
        start_date, end_date
    )
    basin_ids = [str(b) for b in basins_gdf.index]
    n_basins = len(basin_ids)
    n_dates = len(date_idx)

    data_vars: dict[str, tuple[Sequence[str], np.ndarray]] = {
        band_spec.target_band: (
            ['basin', 'date'],
            np.full((n_basins, n_dates), np.nan, dtype=np.float32),
        )
        for band_spec in spec.bands
    }
    missing_fraction_out = np.ones((n_basins, n_dates), dtype=np.float32)

    with _open_and_align_archive(
        uri,
        spec,
        basins_gdf,
        start_dt=start_dt,
        end_dt=end_dt,
        date_idx=date_idx,
        weights_matrix=weights_matrix,
        use_bounding_box=use_bounding_box,
        max_retries=max_retries,
    ) as aligned:
        combined_missing = np.zeros(
            (n_basins, len(aligned.valid_target_indices)), dtype=np.float32
        )

        for target_band, (
            band_spec,
            src_name,
        ) in aligned.resolved_bands.items():
            with dask.config.set(scheduler='threads'):
                da = aligned.sub[src_name].transpose(
                    'time', 'latitude', 'longitude'
                )
                raw_vals = np.asarray(da.compute().to_numpy(), dtype=np.float32)

            converted_3d = band_spec.transform(raw_vals, src_name)
            del raw_vals
            reduced_vals, reduced_missing = (
                aligned.matrix.reduce_3d_with_coverage(converted_3d)
            )
            del converted_3d
            if aligned.valid_target_indices:
                data_vars[target_band][1][:, aligned.valid_target_indices] = (
                    reduced_vals[:, aligned.valid_sub_indices]
                )
                combined_missing = np.maximum(
                    combined_missing,
                    reduced_missing[:, aligned.valid_sub_indices],
                )

        if aligned.valid_target_indices and aligned.resolved_bands:
            missing_fraction_out[:, aligned.valid_target_indices] = (
                combined_missing
            )

    missing_var_name = MISSING_FRACTION_VAR[spec.product]
    data_vars[missing_var_name] = (['basin', 'date'], missing_fraction_out)

    attrs = dict(PRODUCT_METADATA_ATTRS.get(spec.product, {}))
    attrs['archive_source_uri'] = uri

    return xr.Dataset(
        data_vars=data_vars,
        coords={'basin': basin_ids, 'date': date_idx.to_numpy()},
        attrs=attrs,
    )


def _align_forecast_leads(
    sub: xr.Dataset, lead_days: int
) -> tuple[list[int], list[int]]:
    """Map archive ``lead_time`` indices onto 0-based ``[0, lead_days)``."""
    raw_leads = sub['lead_time'].to_numpy()
    if np.issubdtype(raw_leads.dtype, np.timedelta64):
        lead_days_arr = (
            pd.to_timedelta(raw_leads) / pd.Timedelta(days=1)
        ).astype(int)
    else:
        lead_days_arr = np.asarray(raw_leads, dtype=int)

    valid_sub_leads: list[int] = []
    valid_target_leads: list[int] = []
    for l_idx, l_day in enumerate(lead_days_arr):
        if 1 <= int(l_day) <= lead_days:
            valid_sub_leads.append(l_idx)
            valid_target_leads.append(int(l_day) - 1)
    return valid_sub_leads, valid_target_leads


def extract_forecast_from_archive(  # noqa: PLR0913 - flat explicit public API
    product: Product | str,
    store_uri: str | os.PathLike[str],
    basins_gdf: gpd.GeoDataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    *,
    weights_matrix: ZonalWeightMatrix | None = None,
    use_bounding_box: bool = True,
    max_retries: int = 6,
) -> xr.Dataset:
    """Extract basin-averaged daily forecast time series from a archive."""
    spec = get_archive_spec(product)
    if spec.product_type != ProductType.FORECAST:
        raise GriddedArchiveError(
            f'Product {spec.product.value} is a {spec.product_type.value}, '
            'not a forecast.'
        )
    uri = _validate_store_uri(store_uri)
    start_dt, end_dt, date_idx = _parse_required_date_range(
        start_date, end_date
    )
    basin_ids = [str(b) for b in basins_gdf.index]
    n_basins = len(basin_ids)
    n_dates = len(date_idx)
    lead_days = spec.lead_days or FORECAST_LEAD_DAYS[spec.product]
    leads_td = pd.to_timedelta(np.arange(1, lead_days + 1), unit='D')

    data_vars: dict[str, tuple[Sequence[str], np.ndarray]] = {
        band_spec.target_band: (
            ['basin', 'date', 'lead_time'],
            np.full((n_basins, n_dates, lead_days), np.nan, dtype=np.float32),
        )
        for band_spec in spec.bands
    }
    missing_fraction_out = np.ones(
        (n_basins, n_dates, lead_days), dtype=np.float32
    )

    with _open_and_align_archive(
        uri,
        spec,
        basins_gdf,
        start_dt=start_dt,
        end_dt=end_dt,
        date_idx=date_idx,
        required_dims=('lead_time',),
        weights_matrix=weights_matrix,
        use_bounding_box=use_bounding_box,
        max_retries=max_retries,
    ) as aligned:
        valid_sub_leads, valid_target_leads = _align_forecast_leads(
            aligned.sub, lead_days
        )
        combined_missing = np.zeros(
            (
                n_basins,
                len(aligned.valid_target_indices),
                len(valid_target_leads),
            ),
            dtype=np.float32,
        )
        any_active_band = np.zeros(
            (len(aligned.valid_target_indices), len(valid_target_leads)),
            dtype=bool,
        )

        for target_band, (
            band_spec,
            src_name,
        ) in aligned.resolved_bands.items():
            with dask.config.set(scheduler='threads'):
                da = aligned.sub[src_name].transpose(
                    'time', 'lead_time', 'latitude', 'longitude'
                )
                raw_vals = np.asarray(da.compute().to_numpy(), dtype=np.float32)

            converted_4d = band_spec.transform(raw_vals, src_name)
            del raw_vals
            band_has_data = np.isfinite(converted_4d).any(axis=(2, 3))
            reduced_vals, reduced_missing = (
                aligned.matrix.reduce_4d_with_coverage(converted_4d)
            )
            del converted_4d
            if aligned.valid_target_indices and valid_target_leads:
                idx_t = np.asarray(aligned.valid_target_indices)[:, None]
                idx_l = np.asarray(valid_target_leads)[None, :]
                sub_slice = reduced_vals[:, aligned.valid_sub_indices, :][
                    :, :, valid_sub_leads
                ]
                data_vars[target_band][1][:, idx_t, idx_l] = sub_slice
                miss_slice = reduced_missing[:, aligned.valid_sub_indices, :][
                    :, :, valid_sub_leads
                ]
                band_active = band_has_data[
                    np.asarray(aligned.valid_sub_indices)[:, None],
                    np.asarray(valid_sub_leads)[None, :],
                ]
                combined_missing = np.where(
                    band_active[None, :, :],
                    np.maximum(combined_missing, miss_slice),
                    combined_missing,
                )
                any_active_band = any_active_band | band_active

        if (
            aligned.valid_target_indices
            and valid_target_leads
            and aligned.resolved_bands
        ):
            effective_missing = np.where(
                any_active_band[None, :, :],
                combined_missing,
                np.float32(1.0),
            )
            idx_t = np.asarray(aligned.valid_target_indices)[:, None]
            idx_l = np.asarray(valid_target_leads)[None, :]
            missing_fraction_out[:, idx_t, idx_l] = effective_missing

    missing_var_name = MISSING_FRACTION_VAR[spec.product]
    data_vars[missing_var_name] = (
        ['basin', 'date', 'lead_time'],
        missing_fraction_out,
    )

    attrs = dict(PRODUCT_METADATA_ATTRS.get(spec.product, {}))
    attrs['archive_source_uri'] = uri

    return xr.Dataset(
        data_vars=data_vars,
        coords={
            'basin': basin_ids,
            'date': date_idx.to_numpy(),
            'lead_time': leads_td.to_numpy(),
        },
        attrs=attrs,
    )


def extract_from_archive(  # noqa: PLR0913 - flat explicit public API
    product: Product | str,
    store_uri: str | os.PathLike[str],
    basins_gdf: gpd.GeoDataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    *,
    weights_matrix: ZonalWeightMatrix | None = None,
    use_bounding_box: bool = True,
    max_retries: int = 6,
) -> xr.Dataset:
    """Dispatch to nowcast or forecast gridded archive extraction."""
    spec = get_archive_spec(product)
    if spec.product_type == ProductType.NOWCAST:
        return extract_nowcast_from_archive(
            spec.product,
            store_uri,
            basins_gdf,
            start_date,
            end_date,
            weights_matrix=weights_matrix,
            use_bounding_box=use_bounding_box,
            max_retries=max_retries,
        )
    return extract_forecast_from_archive(
        spec.product,
        store_uri,
        basins_gdf,
        start_date,
        end_date,
        weights_matrix=weights_matrix,
        use_bounding_box=use_bounding_box,
        max_retries=max_retries,
    )
