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

"""Direct catchment timeseries extractors for dynamical.org Icechunk datasets.

Supports historical and real-time extraction directly from dynamical.org
Icechunk stores without requiring an intermediate global gridded Zarr archive:
- ``GFSExtractor`` (``noaa-gfs-forecast``, deterministic 0.25-deg, 9 vars)
- ``GEFSExtractor`` (``noaa-gefs-forecast-35-day``, 31-member 0.25-deg)
- ``IFSEnsExtractor`` (``ecmwf-ifs-ens-forecast-15-day-0-25-degree``)
- ``AIFSExtractor`` (``ecmwf-aifs-single-forecast``, deterministic 0.25-deg)
- ``AIFSEnsExtractor`` (``ecmwf-aifs-ens-forecast``, 51-member 0.25-deg)
- ``DynamicalIMERGExtractor`` (``nasa-imerg-analysis-early``, 0.1-deg)
"""

from __future__ import annotations

import dataclasses
import datetime
import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import dask
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely.geometry
import xarray as xr
from scipy import sparse

from openhydronet.multimet.timeseries_extractors._common import (
    align_or_build_weights,
    normalize_source_mode,
    normalize_utc_date,
)
from openhydronet.multimet.timeseries_extractors.base import BaseExtractor
from openhydronet.multimet.timeseries_extractors.config import (
    ENSEMBLE_MISSING_FRACTION_VAR,
    FORECAST_LEAD_DAYS,
    MISSING_FRACTION_VAR,
    PRODUCT_BANDS,
    PRODUCT_METADATA_ATTRS,
    Product,
)
from openhydronet.multimet.utils.geometry import load_basin_geometries
from openhydronet.multimet.utils.spatial import (
    BoundingBox,
    slice_coordinates_by_bounds,
)
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if importlib.util.find_spec('dynamical_catalog') is not None:
    import dynamical_catalog
else:
    dynamical_catalog = None

_FULL_CIRCLE_DEG = 360.0
_SECONDS_PER_DAY = 86400.0
_SECONDS_PER_6H = 21600.0
_SECONDS_PER_30MIN = 1800.0
_HALF_HOURS_PER_DAY = 48
_IMERG_CHUNK_DAYS = 30
_DEFAULT_ENSEMBLE_BATCH_DAYS = 10
_DEFAULT_DETERMINISTIC_BATCH_DAYS = 30
_BOUNDS_TUPLE_LEN = 4
_DATE_ONLY_STR_MAX_LEN = 10
_MIN_ENSEMBLE_STD_COUNT = 2
_NDIM_2D = 2
_NDIM_3D = 3
_NDIM_4D = 4
_RESET_STEPS_PER_DAY = 4
_COORD_MATCH_ATOL = 1e-3
_NON_NEGATIVE_VARS: frozenset[str] = frozenset(
    {
        'precipitation_surface',
        'downward_short_wave_radiation_flux_surface',
        'downward_long_wave_radiation_flux_surface',
        'pressure_surface',
    }
)


def list_catalog_datasets() -> list[str]:
    """Return all dataset identifiers available in dynamical.org catalog."""
    if dynamical_catalog is None:
        raise ImportError(
            'dynamical_catalog is required to list catalog datasets. '
            'Install it via: pip install dynamical-catalog icechunk'
        )
    return list(dynamical_catalog.list())


@dataclasses.dataclass(frozen=True)
class DynamicalBandSpec:
    """Specification for converting and aggregating a dynamical.org variable."""

    base_name: str
    source_var: str
    agg_mode: str
    scale: float = 1.0
    clip_min: float | None = None


@dataclasses.dataclass(frozen=True)
class DynamicalForecastSpec:
    """Metadata table entry for a dynamical.org forecast product."""

    product: Product
    dataset_id: str
    band_prefix: str
    is_ensemble: bool
    band_specs: tuple[DynamicalBandSpec, ...]


@dataclasses.dataclass(frozen=True)
class _DayStepWeights:
    """Sub-daily lead-time indices and integration weights for 1 lead day."""

    step_idx: np.ndarray
    w_sec: np.ndarray
    w_norm: np.ndarray
    trapz_idx: np.ndarray
    w_trapz: np.ndarray
    reset_idx: np.ndarray


ECMWF_DYNAMICAL_BAND_SPECS: tuple[DynamicalBandSpec, ...] = (
    DynamicalBandSpec(
        base_name='dewpoint_temperature_2m',
        source_var='dew_point_temperature_2m',
        agg_mode='trapz',
    ),
    DynamicalBandSpec(
        base_name='downward_long_wave_radiation',
        source_var='downward_long_wave_radiation_flux_surface',
        agg_mode='mean',
        clip_min=0.0,
    ),
    DynamicalBandSpec(
        base_name='downward_short_wave_radiation',
        source_var='downward_short_wave_radiation_flux_surface',
        agg_mode='mean',
        clip_min=0.0,
    ),
    DynamicalBandSpec(
        base_name='surface_pressure',
        source_var='pressure_surface',
        agg_mode='trapz',
        scale=1e-3,
        clip_min=0.0,
    ),
    DynamicalBandSpec(
        base_name='temperature_2m',
        source_var='temperature_2m',
        agg_mode='trapz',
    ),
    DynamicalBandSpec(
        base_name='total_precipitation',
        source_var='precipitation_surface',
        agg_mode='rate_sum',
        clip_min=0.0,
    ),
    DynamicalBandSpec(
        base_name='u_component_of_wind_10m',
        source_var='wind_u_10m',
        agg_mode='trapz',
    ),
    DynamicalBandSpec(
        base_name='v_component_of_wind_10m',
        source_var='wind_v_10m',
        agg_mode='trapz',
    ),
)

NOAA_DYNAMICAL_BAND_SPECS: tuple[DynamicalBandSpec, ...] = (
    DynamicalBandSpec(
        base_name='downward_long_wave_radiation',
        source_var='downward_long_wave_radiation_flux_surface',
        agg_mode='mean_6h_reset',
        clip_min=0.0,
    ),
    DynamicalBandSpec(
        base_name='downward_short_wave_radiation',
        source_var='downward_short_wave_radiation_flux_surface',
        agg_mode='mean_6h_reset',
        clip_min=0.0,
    ),
    DynamicalBandSpec(
        base_name='surface_pressure',
        source_var='pressure_surface',
        agg_mode='trapz',
        scale=1e-3,
        clip_min=0.0,
    ),
    DynamicalBandSpec(
        base_name='temperature_2m',
        source_var='temperature_2m',
        agg_mode='trapz',
    ),
    DynamicalBandSpec(
        base_name='temperature_2m_max',
        source_var='maximum_temperature_2m',
        agg_mode='max',
    ),
    DynamicalBandSpec(
        base_name='temperature_2m_min',
        source_var='minimum_temperature_2m',
        agg_mode='min',
    ),
    DynamicalBandSpec(
        base_name='total_precipitation',
        source_var='precipitation_surface',
        agg_mode='rate_sum',
        clip_min=0.0,
    ),
    DynamicalBandSpec(
        base_name='u_component_of_wind_10m',
        source_var='wind_u_10m',
        agg_mode='trapz',
    ),
    DynamicalBandSpec(
        base_name='v_component_of_wind_10m',
        source_var='wind_v_10m',
        agg_mode='trapz',
    ),
)

DYNAMICAL_FORECAST_SPECS: dict[Product, DynamicalForecastSpec] = {
    Product.AIFS: DynamicalForecastSpec(
        product=Product.AIFS,
        dataset_id='ecmwf-aifs-single-forecast',
        band_prefix='aifs',
        is_ensemble=False,
        band_specs=ECMWF_DYNAMICAL_BAND_SPECS,
    ),
    Product.AIFS_ENS: DynamicalForecastSpec(
        product=Product.AIFS_ENS,
        dataset_id='ecmwf-aifs-ens-forecast',
        band_prefix='aifs_ens',
        is_ensemble=True,
        band_specs=ECMWF_DYNAMICAL_BAND_SPECS,
    ),
    Product.GFS: DynamicalForecastSpec(
        product=Product.GFS,
        dataset_id='noaa-gfs-forecast',
        band_prefix='gfs',
        is_ensemble=False,
        band_specs=NOAA_DYNAMICAL_BAND_SPECS,
    ),
    Product.GEFS: DynamicalForecastSpec(
        product=Product.GEFS,
        dataset_id='noaa-gefs-forecast-35-day',
        band_prefix='gefs',
        is_ensemble=True,
        band_specs=NOAA_DYNAMICAL_BAND_SPECS,
    ),
    Product.IFS_ENS: DynamicalForecastSpec(
        product=Product.IFS_ENS,
        dataset_id='ecmwf-ifs-ens-forecast-15-day-0-25-degree',
        band_prefix='ifs_ens',
        is_ensemble=True,
        band_specs=ECMWF_DYNAMICAL_BAND_SPECS,
    ),
}


def _infer_lat_step(lats: np.ndarray, default: float) -> float:
    """Infer positive latitude grid spacing from a 1D coordinate array."""
    if len(lats) < _NDIM_2D:
        return default
    diffs = np.abs(np.diff(lats))
    positive = diffs[diffs > 0.0]
    return float(np.min(positive)) if len(positive) > 0 else default


def _infer_lon_step(lons: np.ndarray, default: float) -> float:
    """Infer positive longitude grid spacing, safe across the antimeridian."""
    if len(lons) < _NDIM_2D:
        return default
    raw = np.abs(np.diff(lons))
    circ = np.minimum(raw, _FULL_CIRCLE_DEG - raw)
    positive = circ[circ > 0.0]
    return float(np.min(positive)) if len(positive) > 0 else default


def _build_compressed_weight_matrix(
    matrix: ZonalWeightMatrix,
) -> tuple[np.ndarray, ZonalWeightMatrix]:
    """Compress a ZonalWeightMatrix to columns with non-zero basin weights."""
    active_cols = np.unique(matrix.matrix.indices)
    k_active = len(active_cols)
    if k_active == 0:
        empty_csr = sparse.csr_matrix((matrix.num_basins, 0), dtype=np.float64)
        comp_wm = ZonalWeightMatrix(
            matrix.basin_ids,
            np.array([], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            empty_csr,
        )
        comp_wm.total_weights = matrix.total_weights
        comp_wm.has_weights = matrix.has_weights
        return active_cols, comp_wm

    comp_indices = np.searchsorted(active_cols, matrix.matrix.indices).astype(
        np.int32
    )
    comp_csr = sparse.csr_matrix(
        (matrix.matrix.data, comp_indices, matrix.matrix.indptr),
        shape=(matrix.num_basins, k_active),
        dtype=np.float64,
    )
    comp_wm = ZonalWeightMatrix(
        matrix.basin_ids,
        np.arange(k_active, dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        comp_csr,
    )
    comp_wm.total_weights = matrix.total_weights
    comp_wm.has_weights = matrix.has_weights
    return active_cols, comp_wm


def _align_or_build_weights_matrix(  # noqa: PLR0913, PLR0917
    sub_ds: xr.Dataset,
    basins_gdf: gpd.GeoDataFrame,
    weights_matrix: ZonalWeightMatrix | None,
    lat_coord: str = 'latitude',
    lon_coord: str = 'longitude',
    default_res: float = 0.25,
) -> tuple[xr.Dataset, ZonalWeightMatrix]:
    """Align ``sub_ds`` and ``weights_matrix`` on identical ``(lat, lon)``."""
    sub_lats = np.asarray(sub_ds[lat_coord].values, dtype=np.float64)
    sub_lons = np.asarray(sub_ds[lon_coord].values, dtype=np.float64)
    dlat = _infer_lat_step(sub_lats, default_res)
    dlon = _infer_lon_step(sub_lons, default_res)

    if (
        weights_matrix is not None
        and len(weights_matrix.lats) > 0
        and len(weights_matrix.lons) > 0
    ):
        wm_dlat = _infer_lat_step(weights_matrix.lats, dlat)
        wm_dlon = _infer_lon_step(weights_matrix.lons, dlon)
        if np.isclose(wm_dlat, dlat, atol=_COORD_MATCH_ATOL) and np.isclose(
            wm_dlon, dlon, atol=_COORD_MATCH_ATOL
        ):
            lat_min = float(np.min(weights_matrix.lats)) - _COORD_MATCH_ATOL
            lat_max = float(np.max(weights_matrix.lats)) + _COORD_MATCH_ATOL
            lat_mask = (sub_lats >= lat_min) & (sub_lats <= lat_max)

            wm_lons_360 = np.asarray(weights_matrix.lons, dtype=np.float64) % (
                _FULL_CIRCLE_DEG
            )
            sub_lons_360 = sub_lons % _FULL_CIRCLE_DEG
            lon_diffs = np.abs(sub_lons_360[:, None] - wm_lons_360[None, :])
            circ_diffs = np.minimum(lon_diffs, _FULL_CIRCLE_DEG - lon_diffs)
            lon_mask = np.min(circ_diffs, axis=1) <= _COORD_MATCH_ATOL

            if (
                np.any(lat_mask)
                and np.any(lon_mask)
                and (not np.all(lat_mask) or not np.all(lon_mask))
            ):
                sub_ds = sub_ds.isel(
                    {
                        lat_coord: np.where(lat_mask)[0],
                        lon_coord: np.where(lon_mask)[0],
                    }
                )
                sub_lats = np.asarray(
                    sub_ds[lat_coord].to_numpy(), dtype=np.float64
                )
                sub_lons = np.asarray(
                    sub_ds[lon_coord].to_numpy(), dtype=np.float64
                )

    matrix = align_or_build_weights(
        basins_gdf,
        sub_lats,
        sub_lons,
        weights_matrix=weights_matrix,
        strict_weights=weights_matrix is not None,
        default_res=min(dlat, dlon),
    )
    return sub_ds, matrix


def _ensure_trailing_spatial_dims(
    da: xr.DataArray, lat_coord: str, lon_coord: str
) -> xr.DataArray:
    """Transpose ``da`` so ``(lat_coord, lon_coord)`` are the last two dims."""
    if len(da.dims) >= _NDIM_2D and da.dims[-2:] == (lat_coord, lon_coord):
        return da
    leading = [d for d in da.dims if d not in {lat_coord, lon_coord}]
    return da.transpose(*leading, lat_coord, lon_coord)


def _gather_active_cells(  # noqa: PLR0913, PLR0917
    sub_ds: xr.Dataset,
    variables: Sequence[str],
    active_cols: np.ndarray,
    n_lons: int,
    lat_coord: str = 'latitude',
    lon_coord: str = 'longitude',
) -> dict[str, np.ndarray]:
    """Load only spatial chunks intersecting ``active_cols`` and gather."""
    k_active = len(active_cols)
    active_r = active_cols // n_lons
    active_c = active_cols % n_lons

    aligned_ds = xr.Dataset(
        {
            var_name: _ensure_trailing_spatial_dims(
                sub_ds[var_name], lat_coord, lon_coord
            )
            for var_name in variables
        },
        coords=sub_ds.coords,
        attrs=sub_ds.attrs,
    )

    first_da = aligned_ds[variables[0]]
    chunks = first_da.chunks
    if (
        chunks is not None
        and lat_coord in first_da.dims
        and lon_coord in first_da.dims
        and k_active > 0
    ):
        lat_axis = first_da.dims.index(lat_coord)
        lon_axis = first_da.dims.index(lon_coord)
        lat_chunks = chunks[lat_axis]
        lon_chunks = chunks[lon_axis]
        total_blocks = len(lat_chunks) * len(lon_chunks)

        lat_edges = np.concatenate([[0], np.cumsum(lat_chunks)])
        lon_edges = np.concatenate([[0], np.cumsum(lon_chunks)])
        b_r = np.searchsorted(lat_edges[1:], active_r, side='right')
        b_c = np.searchsorted(lon_edges[1:], active_c, side='right')
        unique_blocks = sorted(
            set(zip(b_r.tolist(), b_c.tolist(), strict=True))
        )

        if len(unique_blocks) < total_blocks:
            merged_runs: list[tuple[int, int, int]] = []
            for br, bc in unique_blocks:
                if (
                    merged_runs
                    and merged_runs[-1][0] == br
                    and merged_runs[-1][2] == bc
                ):
                    prev_br, prev_c0, _ = merged_runs[-1]
                    merged_runs[-1] = (prev_br, prev_c0, bc + 1)
                else:
                    merged_runs.append((br, bc, bc + 1))

            run_slices: list[xr.Dataset] = []
            run_masks: list[tuple[np.ndarray, int, int]] = []
            for br, bc_start, bc_end in merged_runs:
                r0 = int(lat_edges[br])
                r1 = int(lat_edges[br + 1])
                c0 = int(lon_edges[bc_start])
                c1 = int(lon_edges[bc_end])
                mask = (b_r == br) & (b_c >= bc_start) & (b_c < bc_end)
                run_slices.append(
                    aligned_ds.isel(
                        {lat_coord: slice(r0, r1), lon_coord: slice(c0, c1)}
                    )
                )
                run_masks.append((mask, r0, c0))

            with dask.config.set(scheduler='threads'):
                computed_runs = dask.compute(*run_slices)

            out: dict[str, np.ndarray] = {}
            for var_name in variables:
                leading_shape = aligned_ds[var_name].shape[:-2]
                gathered = np.empty(
                    (*leading_shape, k_active), dtype=np.float32
                )
                for comp_ds, (mask, r0, c0) in zip(
                    computed_runs, run_masks, strict=True
                ):
                    block_vals = np.asarray(
                        comp_ds[var_name].values, dtype=np.float32
                    )
                    gathered[..., mask] = block_vals[
                        ..., active_r[mask] - r0, active_c[mask] - c0
                    ]
                out[var_name] = gathered
            return out

    with dask.config.set(scheduler='threads'):
        computed_ds = aligned_ds.compute()

    return {
        var_name: np.asarray(computed_ds[var_name].values, dtype=np.float32)[
            ..., active_r, active_c
        ]
        for var_name in variables
    }


def _to_index_slice(indices: np.ndarray) -> slice | np.ndarray:
    """Convert contiguous index array into a slice for Icechunk fusion."""
    if len(indices) == 0:
        return slice(0, 0)
    if len(indices) == 1 or bool(np.all(np.diff(indices) == 1)):
        return slice(int(indices[0]), int(indices[-1]) + 1)
    return indices


def _normalize_utc_timestamp(
    value: str | datetime.date | pd.Timestamp,
) -> pd.Timestamp:
    """Convert a timestamp-like value to timezone-naive UTC without flooring."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts


class DynamicalDataLoader:
    """Data loader for 1D geographic dynamical.org Icechunk catalog datasets."""

    def __init__(
        self,
        dataset_id: str,
        *,
        auto_open: bool = True,
        ds: xr.Dataset | None = None,
    ):
        """Initialize loader for ``dataset_id`` or an injected Dataset."""
        if ds is None and dynamical_catalog is None:
            raise ImportError(
                'dynamical_catalog is required. Install via: '
                'pip install dynamical-catalog icechunk'
            )

        self.dataset_id = dataset_id
        self._ds: xr.Dataset | None = ds
        self._owns_ds: bool = ds is None

        self.spatial_dims: tuple[str, str] = ('latitude', 'longitude')
        self.lat_coord: str = 'latitude'
        self.lon_coord: str = 'longitude'

        self.time_dim: str = 'time'
        self.has_lead_time: bool = False
        self.has_ensemble: bool = False

        if self._ds is not None:
            self._analyze_schema()
        elif auto_open:
            self.open()

    @property
    def ds(self) -> xr.Dataset:
        """Return the opened ``xarray.Dataset``."""
        if self._ds is None:
            self.open()
        if self._ds is None:
            raise RuntimeError(f'Dataset {self.dataset_id!r} failed to open.')
        return self._ds

    def open(self) -> xr.Dataset:
        """Open the dataset via ``dynamical_catalog`` and inspect schema."""
        if self._ds is None:
            if dynamical_catalog is None:
                raise ImportError(
                    'dynamical_catalog is required. Install via: '
                    'pip install dynamical-catalog icechunk'
                )
            self._ds = dynamical_catalog.open(self.dataset_id)
            self._owns_ds = True
        self._analyze_schema()
        return self._ds

    def close(self) -> None:
        """Close the underlying ``xarray.Dataset`` if owned by this loader."""
        if self._ds is not None and self._owns_ds:
            self._ds.close()
            self._ds = None

    def _analyze_schema(self) -> None:
        """Inspect coordinate dimensions and temporal/spatial topologies."""
        ds = self._ds
        if ds is None:
            raise RuntimeError(
                f'Dataset {self.dataset_id!r} was not loaded before inspection.'
            )

        if 'init_time' in ds.coords:
            self.time_dim = 'init_time'
        elif 'time' in ds.coords:
            self.time_dim = 'time'
        else:
            for coord in ds.coords:
                if np.issubdtype(ds[coord].dtype, np.datetime64):
                    self.time_dim = str(coord)
                    break

        self.has_lead_time = 'lead_time' in ds.coords or 'lead_time' in ds.dims
        self.has_ensemble = (
            'ensemble_member' in ds.coords or 'ensemble_member' in ds.dims
        )

        coords = set(ds.coords.keys())
        if 'latitude' in coords:
            self.lat_coord = 'latitude'
        elif 'lat' in coords:
            self.lat_coord = 'lat'
        else:
            raise ValueError(
                f'Could not find latitude coordinate in {list(coords)}'
            )

        if 'longitude' in coords:
            self.lon_coord = 'longitude'
        elif 'lon' in coords:
            self.lon_coord = 'lon'
        else:
            raise ValueError(
                f'Could not find longitude coordinate in {list(coords)}'
            )

        self.spatial_dims = (self.lat_coord, self.lon_coord)

    def compute_spatial_slices(
        self,
        watersheds: (
            gpd.GeoDataFrame
            | shapely.geometry.base.BaseGeometry
            | Sequence[float]
            | tuple[float, float, float, float]
            | str
            | Path
        ),
        buffer: float | None = None,
    ) -> dict[str, slice | np.ndarray]:
        """Compute coordinate index slices bounding ``watersheds``."""
        ds = self.ds
        if isinstance(watersheds, (str, Path)):
            gdf = load_basin_geometries(str(watersheds))
            bbox = BoundingBox.from_geodataframe(gdf, buffer_degrees=0.0)
        elif isinstance(watersheds, gpd.GeoDataFrame):
            bbox = BoundingBox.from_geodataframe(watersheds, buffer_degrees=0.0)
        elif isinstance(watersheds, shapely.geometry.base.BaseGeometry):
            bbox = BoundingBox.from_geometry(watersheds, buffer_degrees=0.0)
        elif (
            isinstance(watersheds, Sequence)
            and len(watersheds) == _BOUNDS_TUPLE_LEN
        ):
            bbox = BoundingBox.from_tuple(watersheds, buffer_degrees=0.0)
        else:
            raise TypeError(f'Unsupported watersheds type: {type(watersheds)}')

        lat_vals = ds[self.lat_coord].to_numpy()
        lon_vals = ds[self.lon_coord].to_numpy()
        dlat = _infer_lat_step(lat_vals, 0.25)
        dlon = _infer_lon_step(lon_vals, 0.25)
        buf = buffer if buffer is not None else max(dlat, dlon) * 1.5
        _, _, lat_idx, lon_idx = slice_coordinates_by_bounds(
            lat_vals, lon_vals, bbox, buffer_degrees=buf
        )
        return {
            self.lat_coord: _to_index_slice(lat_idx),
            self.lon_coord: _to_index_slice(lon_idx),
        }

    def load_spatial_subset(  # noqa: PLR0913, PLR0917
        self,
        watersheds: (
            gpd.GeoDataFrame
            | shapely.geometry.base.BaseGeometry
            | Sequence[float]
            | tuple[float, float, float, float]
            | str
            | Path
        ),
        variables: str | Sequence[str] | None = None,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        lead_time_slice: slice | Sequence[int] | None = None,
        ensemble_members: int | Sequence[int] | slice | None = None,
        buffer: float | None = None,
        compute: bool = True,  # noqa: FBT001, FBT002
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002
    ) -> xr.Dataset:
        """Load a spatially and temporally sliced ``xarray.Dataset``."""
        ds = self.ds

        if variables is not None:
            var_list = (
                [variables] if isinstance(variables, str) else list(variables)
            )
            missing = [v for v in var_list if v not in ds.data_vars]
            if missing:
                raise KeyError(
                    f'Variables {missing} not found in {self.dataset_id}. '
                    f'Available: {list(ds.data_vars.keys())}'
                )
            sub_ds = ds[var_list]
        else:
            sub_ds = ds

        if use_bounding_box:
            spatial_slices = self.compute_spatial_slices(
                watersheds, buffer=buffer
            )
            sub_ds = sub_ds.isel(spatial_slices)

        if start_date is not None or end_date is not None:
            s_dt = (
                _normalize_utc_timestamp(start_date)
                if start_date is not None
                else None
            )
            e_dt = (
                _normalize_utc_timestamp(end_date)
                if end_date is not None
                else None
            )
            if e_dt is not None:
                is_date_only = (
                    isinstance(end_date, str)
                    and len(end_date.strip()) <= _DATE_ONLY_STR_MAX_LEN
                ) or (
                    isinstance(end_date, datetime.date)
                    and not isinstance(end_date, datetime.datetime)
                )
                is_midnight = isinstance(end_date, pd.Timestamp) and (
                    e_dt.hour == 0
                    and e_dt.minute == 0
                    and e_dt.second == 0
                    and e_dt.nanosecond == 0
                )
                if is_date_only or is_midnight:
                    e_dt = e_dt + pd.Timedelta(hours=23, minutes=59, seconds=59)
            sub_ds = sub_ds.sel({self.time_dim: slice(s_dt, e_dt)})

        if self.has_lead_time and lead_time_slice is not None:
            sub_ds = sub_ds.isel(lead_time=lead_time_slice)

        if self.has_ensemble and ensemble_members is not None:
            sub_ds = sub_ds.isel(ensemble_member=ensemble_members)

        if compute:
            with dask.config.set(scheduler='threads'):
                sub_ds = sub_ds.compute()

        return sub_ds

    def _build_timeseries_vars(  # noqa: PLR0913, PLR0917
        self,
        sub_ds: xr.Dataset,
        target_vars: list[str],
        gathered_vars: dict[str, np.ndarray],
        comp_wm: ZonalWeightMatrix,
        n_basins: int,
        k_active: int,
    ) -> dict[str, Any]:
        """Reduce gathered active cells into ``(dims, array)`` mapping."""
        out_vars: dict[str, Any] = {}
        for var_name in target_vars:
            da = _ensure_trailing_spatial_dims(
                sub_ds[var_name], self.lat_coord, self.lon_coord
            )
            arr = gathered_vars[var_name]
            leading_shape = arr.shape[:-1]
            n_leading = int(np.prod(leading_shape)) if leading_shape else 1
            if k_active == 0 or n_leading == 0:
                red = np.full(
                    (n_basins, *leading_shape), np.nan, dtype=np.float32
                )
            else:
                red_flat, _ = comp_wm.reduce_3d_with_coverage(
                    arr.reshape(n_leading, k_active, 1)
                )
                red = red_flat.reshape(n_basins, *leading_shape)
                if var_name in _NON_NEGATIVE_VARS:
                    red = np.where(
                        np.isnan(red), np.nan, np.maximum(np.float32(0.0), red)
                    ).astype(np.float32)

            if red.ndim == _NDIM_2D:
                out_vars[var_name] = (['basin', 'date'], red)
            elif red.ndim == _NDIM_3D:
                out_vars[var_name] = (['basin', 'date', 'lead_time'], red)
            elif red.ndim == _NDIM_4D:
                non_spatial = [
                    'date' if d == self.time_dim else str(d)
                    for d in da.dims[:-2]
                ]
                out_vars[var_name] = (['basin', *non_spatial], red)
        return out_vars

    def extract_basin_timeseries(  # noqa: PLR0913, PLR0917
        self,
        watersheds: gpd.GeoDataFrame | str | Path,
        variables: str | Sequence[str] | None = None,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        lead_time_slice: slice | Sequence[int] | None = None,
        ensemble_members: int | Sequence[int] | slice | None = None,
        buffer: float | None = None,
        id_column: str | None = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002
    ) -> xr.Dataset:
        """Extract area-weighted catchment timeseries for any catalog store."""
        if isinstance(watersheds, (str, Path)):
            basins_gdf = load_basin_geometries(
                str(watersheds), id_column=id_column
            )
        elif isinstance(watersheds, gpd.GeoDataFrame):
            basins_gdf = watersheds
        else:
            raise TypeError(
                'watersheds must be a GeoDataFrame or path to '
                f'shapefile/geojson, got {type(watersheds)}'
            )

        basin_ids = [str(b) for b in basins_gdf.index]
        sub_ds = self.load_spatial_subset(
            watersheds=basins_gdf,
            variables=variables,
            start_date=start_date,
            end_date=end_date,
            lead_time_slice=lead_time_slice,
            ensemble_members=ensemble_members,
            buffer=buffer,
            compute=False,
            use_bounding_box=use_bounding_box,
        )

        sub_ds, matrix = _align_or_build_weights_matrix(
            sub_ds,
            basins_gdf,
            weights_matrix=None,
            lat_coord=self.lat_coord,
            lon_coord=self.lon_coord,
        )
        active_cols, comp_wm = _build_compressed_weight_matrix(matrix)
        target_vars = list(sub_ds.data_vars.keys())
        gathered_vars = _gather_active_cells(
            sub_ds,
            target_vars,
            active_cols,
            n_lons=len(matrix.lons),
            lat_coord=self.lat_coord,
            lon_coord=self.lon_coord,
        )

        out_coords: dict[str, Any] = {
            'basin': basin_ids,
            'date': sub_ds[self.time_dim].to_numpy(),
        }
        if self.has_lead_time and 'lead_time' in sub_ds.coords:
            out_coords['lead_time'] = sub_ds['lead_time'].to_numpy()
        if self.has_ensemble and 'ensemble_member' in sub_ds.coords:
            out_coords['ensemble_member'] = sub_ds['ensemble_member'].to_numpy()

        out_vars = self._build_timeseries_vars(
            sub_ds,
            target_vars,
            gathered_vars,
            comp_wm,
            len(basin_ids),
            len(active_cols),
        )
        result_ds = xr.Dataset(data_vars=out_vars, coords=out_coords)
        result_ds.attrs.update(sub_ds.attrs)
        result_ds.attrs['dynamical_dataset_id'] = self.dataset_id
        return result_ds


class _DynamicalBaseExtractor(BaseExtractor):
    """Shared base class for all dynamical.org Icechunk extractors."""

    def __init__(
        self,
        product: Product,
        dataset_id: str,
        *,
        source: str = 'dynamical',
        loader: DynamicalDataLoader | None = None,
    ):
        """Validate source mode and initialize the dynamical.org loader."""
        super().__init__(product)
        resolved = normalize_source_mode(product, source or 'dynamical')
        if resolved != 'dynamical':
            raise ValueError(
                f'{self.__class__.__name__} ({product.value}) reads from the '
                'dynamical.org Icechunk catalog and does not support '
                f'source={source!r}.'
            )
        self.source = resolved
        self.dataset_id = dataset_id
        self.loader: DynamicalDataLoader = (
            loader
            if loader is not None
            else DynamicalDataLoader(self.dataset_id)
        )
        self.lats: np.ndarray | None = None
        self.lons: np.ndarray | None = None
        self._init_coords()

    def _init_coords(self) -> None:
        """Populate cached 1D lat/lon coordinate arrays from the loader."""
        ds = self.loader.ds
        if self.loader.lat_coord in ds.coords:
            self.lats = ds[self.loader.lat_coord].to_numpy()
        if self.loader.lon_coord in ds.coords:
            self.lons = ds[self.loader.lon_coord].to_numpy()

    def close(self) -> None:
        """Close the underlying dynamical.org loader dataset if owned."""
        self.loader.close()

    def extract_day(
        self,
        dt: str | pd.Timestamp,
        basins_gdf: gpd.GeoDataFrame,
        weights_matrix: ZonalWeightMatrix | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, np.ndarray]:
        """Extract 1 date across basins."""
        ds = self.extract_for_basins(
            basins_gdf,
            start_date=dt,
            end_date=dt,
            weights_matrix=weights_matrix,
            **kwargs,
        )
        return {band: ds[band].to_numpy()[:, 0, ...] for band in ds.data_vars}


class DynamicalIMERGExtractor(_DynamicalBaseExtractor):
    """Extractor for NASA GPM IMERG Early via dynamical.org Icechunk."""

    DEFAULT_DATASET_ID: str = 'nasa-imerg-analysis-early'
    DEFAULT_BATCH_DAYS: int = _IMERG_CHUNK_DAYS
    ICECHUNK_EPOCH = pd.Timestamp('1998-01-01')

    def __init__(
        self,
        product: Product | None = None,
        source: str = 'dynamical',
        dataset_id: str = DEFAULT_DATASET_ID,
        loader: DynamicalDataLoader | None = None,
        batch_days: int = DEFAULT_BATCH_DAYS,
        **kwargs: Any,  # noqa: ANN401
    ):
        """Initialize the dynamical.org IMERG extractor."""
        del kwargs
        prod = product if product is not None else Product.DYNAMICAL_IMERG
        super().__init__(prod, dataset_id, source=source, loader=loader)
        self.batch_days = max(1, int(batch_days))

    def chunk_anchor(self) -> pd.Timestamp:
        """Return the 30-day Icechunk time-chunk epoch anchor date."""
        ds = self.loader.ds
        time_dim = self.loader.time_dim
        if time_dim in ds.coords and len(ds[time_dim]) > 0:
            return normalize_utc_date(ds[time_dim].to_numpy()[0])
        return self.ICECHUNK_EPOCH

    def _iter_chunk_aligned_windows(
        self, start_dt: pd.Timestamp, end_dt: pd.Timestamp
    ) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Split ``[start_dt, end_dt]`` into 30-day Icechunk-aligned windows."""
        windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        anchor = self.chunk_anchor()
        cur = start_dt
        step_days = self.batch_days
        while cur <= end_dt:
            days_since_anchor = int((cur - anchor).days)
            if days_since_anchor >= 0 and step_days > 1:
                rem_step = days_since_anchor % step_days
                days_in_win = step_days - 1 - rem_step
                if step_days < _IMERG_CHUNK_DAYS:
                    rem_chunk = days_since_anchor % _IMERG_CHUNK_DAYS
                    days_in_win = min(
                        days_in_win, _IMERG_CHUNK_DAYS - 1 - rem_chunk
                    )
                win_end = min(end_dt, cur + pd.Timedelta(days=days_in_win))
            else:
                win_end = min(end_dt, cur + pd.Timedelta(days=step_days - 1))
            windows.append((cur, win_end))
            cur = win_end + pd.Timedelta(days=1)
        return windows

    @staticmethod
    def _aggregate_imerg_days(  # noqa: PLR0913, PLR0917
        gathered: np.ndarray,
        raw_times: pd.DatetimeIndex,
        date_idx: pd.DatetimeIndex,
        comp_wm: ZonalWeightMatrix,
        precip_matrix: np.ndarray,
        missing_matrix: np.ndarray,
    ) -> None:
        """Sum complete 48-step half-hourly days and reduce over basins."""
        floored_days = raw_times.floor('D')
        valid_days: list[pd.Timestamp] = []
        daily_active_list: list[np.ndarray] = []
        for dt_day in floored_days.unique():
            if dt_day not in date_idx:
                continue
            day_mask = floored_days == dt_day
            if int(np.sum(day_mask)) < _HALF_HOURS_PER_DAY:
                continue
            day_sum = np.sum(gathered[day_mask, :], axis=0) * np.float32(
                _SECONDS_PER_30MIN
            )
            day_sum = np.where(
                np.isnan(day_sum), np.nan, np.maximum(np.float32(0.0), day_sum)
            )
            valid_days.append(dt_day)
            daily_active_list.append(day_sum)
        if not valid_days:
            return

        daily_active = np.stack(daily_active_list, axis=0)
        reduced, reduced_miss = comp_wm.reduce_3d_with_coverage(
            daily_active[:, :, np.newaxis]
        )
        for idx_in_batch, dt_day in enumerate(valid_days):
            d_pos = int(date_idx.get_loc(dt_day))
            precip_matrix[:, d_pos] = reduced[:, idx_in_batch]
            missing_matrix[:, d_pos] = reduced_miss[:, idx_in_batch]

    def extract_for_basins(
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002
        **kwargs: Any,  # noqa: ANN401
    ) -> xr.Dataset:
        """Extract daily accumulated dynamical.org IMERG precipitation."""
        del kwargs
        if start_date is None or end_date is None:
            raise ValueError(
                'DynamicalIMERGExtractor.extract_for_basins requires both '
                'start_date and end_date to be explicitly provided.'
            )
        basin_ids = [str(b) for b in basins_gdf.index]
        start_dt = normalize_utc_date(start_date)
        end_dt = normalize_utc_date(end_date)
        if end_dt < start_dt:
            raise ValueError(
                f'end_date ({end_dt}) must be >= start_date ({start_dt}).'
            )
        date_idx = pd.date_range(start_dt, end_dt, freq='D')

        precip_matrix = np.full(
            (len(basin_ids), len(date_idx)), np.nan, dtype=np.float32
        )
        missing_matrix = np.ones(
            (len(basin_ids), len(date_idx)), dtype=np.float32
        )

        active_matrix = weights_matrix
        active_cols: np.ndarray | None = None
        comp_wm: ZonalWeightMatrix | None = None
        time_dim = self.loader.time_dim

        for w_start, w_end in self._iter_chunk_aligned_windows(
            start_dt, end_dt
        ):
            sub_ds = self.loader.load_spatial_subset(
                watersheds=basins_gdf,
                variables=['precipitation_surface'],
                start_date=w_start.strftime('%Y-%m-%d'),
                end_date=w_end.strftime('%Y-%m-%d'),
                buffer=None,
                compute=False,
                use_bounding_box=use_bounding_box,
            )
            if time_dim not in sub_ds.dims or len(sub_ds[time_dim]) == 0:
                continue

            sub_ds, active_matrix = _align_or_build_weights_matrix(
                sub_ds,
                basins_gdf,
                weights_matrix=active_matrix,
                lat_coord=self.loader.lat_coord,
                lon_coord=self.loader.lon_coord,
                default_res=0.1,
            )
            if active_cols is None or comp_wm is None:
                active_cols, comp_wm = _build_compressed_weight_matrix(
                    active_matrix
                )
            if len(active_cols) == 0:
                continue

            gathered = _gather_active_cells(
                sub_ds,
                ['precipitation_surface'],
                active_cols,
                n_lons=len(active_matrix.lons),
                lat_coord=self.loader.lat_coord,
                lon_coord=self.loader.lon_coord,
            )['precipitation_surface']
            raw_times = pd.DatetimeIndex(
                pd.to_datetime(sub_ds[time_dim].to_numpy()).tz_localize(None)
            )
            self._aggregate_imerg_days(
                gathered,
                raw_times,
                date_idx,
                comp_wm,
                precip_matrix,
                missing_matrix,
            )

        ds = xr.Dataset(
            data_vars={
                'dynamical_imerg_precipitation': (
                    ['basin', 'date'],
                    precip_matrix.astype(np.float32),
                ),
                'dynamical_imerg_missing_fraction': (
                    ['basin', 'date'],
                    missing_matrix.astype(np.float32),
                ),
            },
            coords={'basin': basin_ids, 'date': date_idx.to_numpy()},
        )
        if self.product in PRODUCT_METADATA_ATTRS:
            ds.attrs.update(PRODUCT_METADATA_ATTRS[self.product])
        ds.attrs['dynamical_dataset_id'] = self.dataset_id
        return ds


def _lead_times_to_seconds(
    lead_coord: xr.DataArray | np.ndarray,
) -> np.ndarray:
    """Convert a ``lead_time`` coordinate array into elapsed seconds."""
    vals = (
        lead_coord.to_numpy()
        if isinstance(lead_coord, xr.DataArray)
        else np.asarray(lead_coord)
    )
    if np.issubdtype(vals.dtype, np.timedelta64):
        return (vals / np.timedelta64(1, 's')).astype(np.float64)
    return np.asarray(vals, dtype=np.float64) * 3600.0


def _mid_lat_probe_indices(n_size: int) -> list[int]:
    """Return deduplicated interior spatial indices avoiding polar masks."""
    if n_size <= 0:
        return []
    candidates = [n_size // 4, n_size // 2, (3 * n_size) // 4]
    return sorted({min(max(0, idx), n_size - 1) for idx in candidates})


def _resolve_probe_lead_indices(
    ds: xr.Dataset,
    dataset_id: str,
    *,
    require_full_10d: bool,
    lead_days: int,
) -> list[int]:
    """Return lead_time indices for 24h and optional terminal lead_days."""
    lead_sec = _lead_times_to_seconds(ds['lead_time'])
    idx_24h = int(np.argmin(np.abs(lead_sec - _SECONDS_PER_DAY)))
    if not np.isclose(lead_sec[idx_24h], _SECONDS_PER_DAY, atol=1.0):
        raise FileNotFoundError(
            '24-hour lead step (86400s) not found in dynamical.org dataset '
            f'{dataset_id!r}.'
        )
    indices = [idx_24h]
    if require_full_10d:
        target_sec = float(lead_days) * _SECONDS_PER_DAY
        idx_end = int(np.argmin(np.abs(lead_sec - target_sec)))
        if not np.isclose(lead_sec[idx_end], target_sec, atol=1.0):
            raise FileNotFoundError(
                f'Terminal {lead_days}-day lead step ({target_sec:.0f}s) not '
                f'found in dynamical.org dataset {dataset_id!r} '
                f'(max lead={lead_sec.max():.0f}s).'
            )
        if idx_end not in indices:
            indices.append(idx_end)
    return indices


def _probe_run_populated(probed_ds: xr.Dataset, probe_vars: list[str]) -> bool:
    """Return True if every probed variable has >=1 finite value per lead."""
    for var_name in probe_vars:
        da_p = probed_ds[var_name]
        lead_axis = da_p.dims.index('lead_time')
        vals = np.asarray(da_p.to_numpy(), dtype=np.float32)
        non_lead_axes = tuple(ax for ax in range(vals.ndim) if ax != lead_axis)
        if vals.size == 0 or not bool(
            np.all(np.any(np.isfinite(vals), axis=non_lead_axes))
        ):
            return False
    return True


def find_latest_dynamical_forecast_date(  # noqa: PLR0913, PLR0917
    dataset_id: str = 'ecmwf-aifs-single-forecast',
    reference_date: str | pd.Timestamp | None = None,
    max_lookback_days: int = 7,
    require_full_10d: bool = True,  # noqa: FBT001, FBT002
    lead_days: int = 10,
    loader: DynamicalDataLoader | None = None,
) -> pd.Timestamp:
    """Find the newest published 00z forecast init date in a dynamical store.

    Defaults ``reference_date=None/'latest'`` to UTC today and probes multiple
    mid-latitude spatial points with ``np.any(np.isfinite(...))`` across
    spatial points and ensemble members at each probed lead step so a polar
    mask or a single missing ensemble member never rejects a valid run.
    """
    owns_loader = loader is None
    active_loader = (
        loader if loader is not None else DynamicalDataLoader(dataset_id)
    )
    try:
        ds = active_loader.ds
        time_dim = active_loader.time_dim
        if time_dim not in ds.coords or 'lead_time' not in ds.coords:
            raise FileNotFoundError(
                f'Missing {time_dim!r} or lead_time coordinate in '
                f'{dataset_id!r}.'
            )

        core_vars = (
            'temperature_2m',
            'precipitation_surface',
            'wind_u_10m',
            'wind_v_10m',
        )
        missing_vars = [v for v in core_vars if v not in ds.data_vars]
        if missing_vars:
            raise FileNotFoundError(
                f'Required forecast variable(s) {missing_vars} not found in '
                f'dynamical dataset {dataset_id!r}.'
            )
        all_source_vars = tuple(
            dict.fromkeys(
                s.source_var
                for s in (
                    *ECMWF_DYNAMICAL_BAND_SPECS,
                    *NOAA_DYNAMICAL_BAND_SPECS,
                )
            )
        )
        probe_vars = [v for v in all_source_vars if v in ds.data_vars]

        raw_times = pd.DatetimeIndex(
            pd.to_datetime(ds[time_dim].to_numpy()).tz_localize(None)
        )
        if len(raw_times) == 0:
            raise FileNotFoundError(
                f'No timestamps found in {time_dim!r} of {dataset_id!r}.'
            )

        ref_dt = (
            normalize_utc_date(datetime.datetime.now(datetime.UTC))
            if (
                reference_date is None
                or str(reference_date).strip().lower() == 'latest'
            )
            else normalize_utc_date(reference_date)
        )
        earliest_dt = ref_dt - pd.Timedelta(days=max(0, int(max_lookback_days)))
        is_00z = (raw_times.hour == 0) & (raw_times.minute == 0)
        in_window = (raw_times >= earliest_dt) & (
            raw_times <= ref_dt + pd.Timedelta(hours=23, minutes=59)
        )
        candidate_indices = np.where(is_00z & in_window)[0][::-1]
        if len(candidate_indices) == 0:
            raise FileNotFoundError(
                'No 00z forecast initialization found in dynamical.org dataset '
                f'{dataset_id!r} within {max_lookback_days} days of '
                f'{ref_dt.strftime("%Y-%m-%d")}.'
            )

        probe_lead_indices = _resolve_probe_lead_indices(
            ds,
            dataset_id,
            require_full_10d=require_full_10d,
            lead_days=lead_days,
        )
        lat_dim, lon_dim = active_loader.spatial_dims
        lat_probes = _mid_lat_probe_indices(int(ds.sizes[lat_dim]))
        lon_probes = _mid_lat_probe_indices(int(ds.sizes[lon_dim]))

        for t_idx in candidate_indices:
            isel_kwargs: dict[str, Any] = {
                time_dim: int(t_idx),
                'lead_time': probe_lead_indices,
                lat_dim: lat_probes,
                lon_dim: lon_probes,
            }
            with dask.config.set(scheduler='threads'):
                probed_ds = ds[probe_vars].isel(**isel_kwargs).compute()
            if _probe_run_populated(probed_ds, probe_vars):
                return pd.Timestamp(raw_times[t_idx]).floor('D')

        raise FileNotFoundError(
            'No populated 00z forecast run found in dynamical.org dataset '
            f'{dataset_id!r} within {max_lookback_days} days of '
            f'{ref_dt.strftime("%Y-%m-%d")} '
            f'(require_full_10d={require_full_10d}).'
        )
    finally:
        if owns_loader:
            active_loader.close()


def _compute_daily_step_weights(  # noqa: PLR0913
    lead_sec: np.ndarray,
    prev_sec: np.ndarray,
    dt_sec: np.ndarray,
    lt_day: int,
    *,
    needs_trapz: bool,
    needs_6h_reset: bool,
) -> _DayStepWeights | None:
    """Compute sub-daily index masks and weights for lead day ``lt_day``."""
    t_start = float(lt_day - 1) * _SECONDS_PER_DAY
    t_end = float(lt_day) * _SECONDS_PER_DAY
    step_idx = np.where((lead_sec > t_start + 1.0) & (lead_sec <= t_end + 1.0))[
        0
    ]
    if (
        len(step_idx) == 0
        or not np.isclose(prev_sec[step_idx[0]], t_start, atol=1.0)
        or not np.isclose(lead_sec[step_idx[-1]], t_end, atol=1.0)
    ):
        return None

    w_sec = dt_sec[step_idx].astype(np.float32)
    if not bool(np.all(w_sec > 0.0)):
        return None
    total_dt = float(np.sum(w_sec))
    if not np.isclose(total_dt, _SECONDS_PER_DAY, atol=1.0):
        return None
    w_norm = (w_sec / total_dt).astype(np.float32)

    trapz_idx = np.where(
        (lead_sec >= t_start - 1.0) & (lead_sec <= t_end + 1.0)
    )[0]
    if needs_trapz:
        if (
            len(trapz_idx) < _NDIM_2D
            or not np.isclose(lead_sec[trapz_idx[0]], t_start, atol=1.0)
            or not np.isclose(lead_sec[trapz_idx[-1]], t_end, atol=1.0)
        ):
            return None
        t_sub = lead_sec[trapz_idx]
        w_trapz_64 = np.empty(len(t_sub), dtype=np.float64)
        w_trapz_64[0] = 0.5 * (t_sub[1] - t_sub[0]) / _SECONDS_PER_DAY
        w_trapz_64[1:-1] = 0.5 * (t_sub[2:] - t_sub[:-2]) / _SECONDS_PER_DAY
        w_trapz_64[-1] = 0.5 * (t_sub[-1] - t_sub[-2]) / _SECONDS_PER_DAY
        w_trapz = w_trapz_64.astype(np.float32)
    else:
        w_trapz = np.array([], dtype=np.float32)

    reset_idx = step_idx[
        np.isclose(lead_sec[step_idx] % _SECONDS_PER_6H, 0.0, atol=1.0)
    ]
    if needs_6h_reset and len(reset_idx) != _RESET_STEPS_PER_DAY:
        return None

    return _DayStepWeights(
        step_idx=step_idx,
        w_sec=w_sec,
        w_norm=w_norm,
        trapz_idx=trapz_idx,
        w_trapz=w_trapz,
        reset_idx=reset_idx,
    )


def _chunk_date_windows(
    windows: Sequence[tuple[pd.Timestamp, pd.Timestamp, int]],
    batch_days: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Split each ``(start, end, max_leads)`` window into chunks."""
    chunked: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
    step = max(1, int(batch_days))
    for w_start, w_end, max_leads in windows:
        cur = w_start
        while cur <= w_end:
            sub_end = min(w_end, cur + pd.Timedelta(days=step - 1))
            chunked.append((cur, sub_end, max_leads))
            cur = sub_end + pd.Timedelta(days=1)
    return chunked


class DynamicalForecastExtractor(_DynamicalBaseExtractor):
    """BaseExtractor for dynamical.org deterministic and ensemble forecasts."""

    DEFAULT_PRODUCT: Product = Product.AIFS
    DEFAULT_DATASET_ID: str = DYNAMICAL_FORECAST_SPECS[Product.AIFS].dataset_id
    DEFAULT_IS_ENSEMBLE: bool = DYNAMICAL_FORECAST_SPECS[
        Product.AIFS
    ].is_ensemble

    def __init_subclass__(cls, **kwargs: Any) -> None:  # noqa: ANN401
        """Bind class defaults automatically from ``DEFAULT_PRODUCT``."""
        super().__init_subclass__(**kwargs)
        spec = DYNAMICAL_FORECAST_SPECS.get(cls.DEFAULT_PRODUCT)
        if spec is not None:
            cls.DEFAULT_DATASET_ID = spec.dataset_id
            cls.DEFAULT_IS_ENSEMBLE = spec.is_ensemble

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        product: Product | str | None = None,
        source: str = 'dynamical',
        dataset_id: str | None = None,
        band_prefix: str | None = None,
        lead_days: int | None = None,
        include_ensemble_members: bool = False,  # noqa: FBT001, FBT002
        loader: DynamicalDataLoader | None = None,
        batch_days: int | None = None,
        **kwargs: Any,  # noqa: ANN401
    ):
        """Initialize the dynamical.org forecast extractor."""
        del kwargs
        if product is None:
            prod_enum = self.DEFAULT_PRODUCT
        elif isinstance(product, Product):
            prod_enum = product
        else:
            prod_enum = Product[str(product).strip().upper()]

        if prod_enum not in DYNAMICAL_FORECAST_SPECS:
            valid = [p.value for p in DYNAMICAL_FORECAST_SPECS]
            raise ValueError(
                f'Unsupported dynamical forecast product: {prod_enum!r}. '
                f'Expected one of {valid}.'
            )
        spec = DYNAMICAL_FORECAST_SPECS[prod_enum]
        resolved_dataset_id = (
            dataset_id if dataset_id is not None else spec.dataset_id
        )
        super().__init__(
            prod_enum, resolved_dataset_id, source=source, loader=loader
        )
        self.band_prefix = (
            band_prefix if band_prefix is not None else spec.band_prefix
        )
        self.is_ensemble = spec.is_ensemble
        self.band_specs: tuple[DynamicalBandSpec, ...] = spec.band_specs
        self.lead_days = int(
            lead_days
            if lead_days is not None
            else FORECAST_LEAD_DAYS[prod_enum]
        )
        self.include_ensemble_members = bool(include_ensemble_members)
        default_batch = (
            _DEFAULT_ENSEMBLE_BATCH_DAYS
            if self.is_ensemble
            else _DEFAULT_DETERMINISTIC_BATCH_DAYS
        )
        self.batch_days = max(
            1, int(batch_days if batch_days is not None else default_batch)
        )

    def _lead_slice_for_days(self, max_lead_days: int) -> slice:
        """Return ``lead_time`` slice covering ``0h .. max_lead_days``."""
        target_sec = float(max_lead_days) * _SECONDS_PER_DAY
        ds = self.loader.ds
        if 'lead_time' not in ds.coords:
            raise ValueError(
                "Coordinate 'lead_time' not found in dynamical dataset "
                f'{self.dataset_id!r}.'
            )
        lead_sec = _lead_times_to_seconds(ds['lead_time'])
        stop_idx = int(np.searchsorted(lead_sec, target_sec, side='right'))
        if stop_idx <= 0:
            raise ValueError(
                f'No lead_time steps <= {target_sec:.0f}s found in dynamical '
                f'dataset {self.dataset_id!r}.'
            )
        return slice(0, stop_idx)

    @staticmethod
    def _aggregate_daily_step(
        red_arr: np.ndarray,
        weights: _DayStepWeights,
        spec: DynamicalBandSpec,
    ) -> np.ndarray:
        """Aggregate sub-daily basin values along ``lead_time`` for 1 day."""
        scale = np.float32(spec.scale)
        if spec.agg_mode == 'rate_sum':
            day_val = (
                np.sum(red_arr[..., weights.step_idx] * weights.w_sec, axis=-1)
                * scale
            )
        elif spec.agg_mode == 'mean':
            day_val = (
                np.sum(red_arr[..., weights.step_idx] * weights.w_norm, axis=-1)
                * scale
            )
        elif spec.agg_mode == 'mean_6h_reset':
            day_val = np.mean(red_arr[..., weights.reset_idx], axis=-1) * scale
        elif spec.agg_mode == 'trapz':
            day_val = (
                np.sum(
                    red_arr[..., weights.trapz_idx] * weights.w_trapz, axis=-1
                )
                * scale
            )
        elif spec.agg_mode == 'min':
            day_val = np.min(red_arr[..., weights.step_idx], axis=-1) * scale
        elif spec.agg_mode == 'max':
            day_val = np.max(red_arr[..., weights.step_idx], axis=-1) * scale
        else:
            raise ValueError(f'Unsupported agg_mode {spec.agg_mode!r}')

        if spec.clip_min is not None:
            c_min = np.float32(spec.clip_min)
            day_val = np.where(
                np.isnan(day_val), np.nan, np.maximum(c_min, day_val)
            )
        return day_val.astype(np.float32)

    @staticmethod
    def _compute_ensemble_stats(
        member_vals: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute the 7 ensemble summary statistics across ``axis=-1``."""
        leading_shape = member_vals.shape[:-1]
        n_members = member_vals.shape[-1]
        flat = member_vals.reshape(-1, n_members).astype(np.float64)
        n_rows = flat.shape[0]

        valid_counts = np.sum(np.isfinite(flat), axis=1)
        has_one = valid_counts >= 1
        has_two = valid_counts >= _MIN_ENSEMBLE_STD_COUNT

        out_mean = np.full(n_rows, np.nan, dtype=np.float32)
        out_std = np.full(n_rows, np.nan, dtype=np.float32)
        out_min = np.full(n_rows, np.nan, dtype=np.float32)
        out_max = np.full(n_rows, np.nan, dtype=np.float32)
        out_p10 = np.full(n_rows, np.nan, dtype=np.float32)
        out_p50 = np.full(n_rows, np.nan, dtype=np.float32)
        out_p90 = np.full(n_rows, np.nan, dtype=np.float32)

        if np.any(has_one):
            sub1 = flat[has_one]
            out_mean[has_one] = np.nanmean(sub1, axis=1).astype(np.float32)
            out_min[has_one] = np.nanmin(sub1, axis=1).astype(np.float32)
            out_max[has_one] = np.nanmax(sub1, axis=1).astype(np.float32)
            p10, p50, p90 = np.nanpercentile(sub1, [10.0, 50.0, 90.0], axis=1)
            out_p10[has_one] = np.asarray(p10, dtype=np.float32)
            out_p50[has_one] = np.asarray(p50, dtype=np.float32)
            out_p90[has_one] = np.asarray(p90, dtype=np.float32)

        if np.any(has_two):
            out_std[has_two] = np.nanstd(flat[has_two], axis=1, ddof=1).astype(
                np.float32
            )

        return {
            'mean': out_mean.reshape(leading_shape),
            'std': out_std.reshape(leading_shape),
            'min': out_min.reshape(leading_shape),
            'max': out_max.reshape(leading_shape),
            'p10': out_p10.reshape(leading_shape),
            'p50': out_p50.reshape(leading_shape),
            'p90': out_p90.reshape(leading_shape),
        }

    def _reduce_window_vars(  # noqa: PLR0913, PLR0917
        self,
        sub_ds: xr.Dataset,
        present_specs: Sequence[DynamicalBandSpec],
        gathered_vars: dict[str, np.ndarray],
        comp_wm: ZonalWeightMatrix,
        n_basins: int,
        k_active: int,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
        """Apply compressed CSR zonal reduction to all variables in a window."""
        time_dim = self.loader.time_dim
        n_time = len(sub_ds[time_dim])
        n_lead = len(sub_ds['lead_time'])
        has_ens = 'ensemble_member' in sub_ds.dims
        n_ens = int(sub_ds.sizes['ensemble_member']) if has_ens else 1

        reduced_vars: dict[str, np.ndarray] = {}
        reduced_miss: dict[str, np.ndarray] = {}
        for spec in present_specs:
            da = _ensure_trailing_spatial_dims(
                sub_ds[spec.source_var],
                self.loader.lat_coord,
                self.loader.lon_coord,
            )
            arr = gathered_vars[spec.source_var]
            non_sp_dims = list(da.dims[:-2])
            if has_ens:
                target_order = [time_dim, 'ensemble_member', 'lead_time']
                if non_sp_dims != target_order:
                    perm = [
                        *[non_sp_dims.index(d) for d in target_order],
                        len(non_sp_dims),
                    ]
                    arr = np.transpose(arr, perm)
                flat_3d = arr.reshape(n_time * n_ens * n_lead, k_active, 1)
                red_flat, miss_flat = comp_wm.reduce_3d_with_coverage(flat_3d)
                red = red_flat.reshape(n_basins, n_time, n_ens, n_lead)
                miss = miss_flat.reshape(n_basins, n_time, n_ens, n_lead)
            else:
                target_order = [time_dim, 'lead_time']
                if non_sp_dims != target_order:
                    perm = [
                        *[non_sp_dims.index(d) for d in target_order],
                        len(non_sp_dims),
                    ]
                    arr = np.transpose(arr, perm)
                flat_3d = arr.reshape(n_time * n_lead, k_active, 1)
                red_flat, miss_flat = comp_wm.reduce_3d_with_coverage(flat_3d)
                red = red_flat.reshape(n_basins, n_time, n_lead)
                miss = miss_flat.reshape(n_basins, n_time, n_lead)
            reduced_vars[spec.base_name] = red
            reduced_miss[spec.base_name] = miss

        return reduced_vars, reduced_miss, n_ens

    def _record_ensemble_spec(  # noqa: PLR0913, PLR0917
        self,
        spec: DynamicalBandSpec,
        day_val: np.ndarray,
        spec_miss: np.ndarray,
        lt_pos: int,
        d_sel: np.ndarray,
        data_dict: dict[str, np.ndarray],
        ensemble_dict: dict[str, np.ndarray],
        day_miss_ens: np.ndarray,
        any_nan: np.ndarray,
    ) -> np.ndarray:
        """Record one ensemble spec's stats & optional 4D member slice."""
        if day_val.ndim == _NDIM_2D:
            day_val = day_val[:, :, np.newaxis]
        if spec_miss.ndim == _NDIM_2D:
            spec_miss = spec_miss[:, :, np.newaxis]
        spec_miss = np.where(
            np.isnan(day_val), np.float32(1.0), spec_miss
        ).astype(np.float32)
        updated_miss = np.maximum(day_miss_ens, spec_miss)

        stats = self._compute_ensemble_stats(day_val)
        for stat_name, stat_arr in stats.items():
            band = f'{self.band_prefix}_{spec.base_name}_{stat_name}'
            if band in data_dict:
                data_dict[band][:, d_sel, lt_pos] = stat_arr
        any_nan |= np.isnan(stats['mean'])
        if self.include_ensemble_members:
            ens_band = f'{self.band_prefix}_{spec.base_name}_ensemble'
            if ens_band in ensemble_dict:
                ensemble_dict[ens_band][:, d_sel, :, lt_pos : lt_pos + 1] = (
                    day_val[..., np.newaxis]
                )
        return updated_miss

    def _record_deterministic_spec(  # noqa: PLR0913, PLR0917
        self,
        spec: DynamicalBandSpec,
        day_val: np.ndarray,
        spec_miss: np.ndarray,
        lt_pos: int,
        d_sel: np.ndarray,
        data_dict: dict[str, np.ndarray],
        day_miss_det: np.ndarray,
        any_nan: np.ndarray,
    ) -> np.ndarray:
        """Record one deterministic spec's daily slice and missing fraction."""
        if day_val.ndim == _NDIM_3D:
            day_val = np.mean(day_val, axis=-1).astype(np.float32)
        if spec_miss.ndim == _NDIM_3D:
            spec_miss = np.mean(spec_miss, axis=-1).astype(np.float32)
        spec_miss = np.where(
            np.isnan(day_val), np.float32(1.0), spec_miss
        ).astype(np.float32)
        band = f'{self.band_prefix}_{spec.base_name}'
        if band in data_dict:
            data_dict[band][:, d_sel, lt_pos] = day_val
        any_nan |= np.isnan(day_val)
        return np.maximum(day_miss_det, spec_miss)

    def _populate_lead_day(  # noqa: PLR0913, PLR0917
        self,
        lt_pos: int,
        weights: _DayStepWeights,
        present_specs: Sequence[DynamicalBandSpec],
        reduced_vars: dict[str, np.ndarray],
        reduced_miss: dict[str, np.ndarray],
        t_sel: np.ndarray,
        d_sel: np.ndarray,
        n_basins: int,
        n_ens: int,
        data_dict: dict[str, np.ndarray],
        ensemble_dict: dict[str, np.ndarray],
        missing_fraction: np.ndarray,
    ) -> None:
        """Aggregate one lead day across specs into output buffers."""
        any_nan = np.zeros((n_basins, len(t_sel)), dtype=bool)
        day_miss_ens = np.zeros((n_basins, len(t_sel), n_ens), dtype=np.float32)
        day_miss_det = np.zeros((n_basins, len(t_sel)), dtype=np.float32)

        for spec in present_specs:
            red = reduced_vars[spec.base_name][:, t_sel, ...]
            miss_arr = reduced_miss[spec.base_name][:, t_sel, ...]
            idx_used = (
                weights.trapz_idx
                if spec.agg_mode == 'trapz'
                else (
                    weights.reset_idx
                    if spec.agg_mode == 'mean_6h_reset'
                    else weights.step_idx
                )
            )
            spec_miss = np.max(miss_arr[..., idx_used], axis=-1)
            day_val = self._aggregate_daily_step(red, weights, spec)
            if self.is_ensemble:
                day_miss_ens = self._record_ensemble_spec(
                    spec,
                    day_val,
                    spec_miss,
                    lt_pos,
                    d_sel,
                    data_dict,
                    ensemble_dict,
                    day_miss_ens,
                    any_nan,
                )
            else:
                day_miss_det = self._record_deterministic_spec(
                    spec,
                    day_val,
                    spec_miss,
                    lt_pos,
                    d_sel,
                    data_dict,
                    day_miss_det,
                    any_nan,
                )

        if self.is_ensemble:
            ens_missing_var = ENSEMBLE_MISSING_FRACTION_VAR[self.product]
            if (
                self.include_ensemble_members
                and ens_missing_var in ensemble_dict
            ):
                ensemble_dict[ens_missing_var][
                    :, d_sel, :, lt_pos : lt_pos + 1
                ] = day_miss_ens[..., np.newaxis]
            day_miss = np.where(
                any_nan, 1.0, np.mean(day_miss_ens, axis=-1)
            ).astype(np.float32)
        else:
            day_miss = np.where(any_nan, 1.0, day_miss_det).astype(np.float32)
        missing_fraction[:, d_sel, lt_pos] = day_miss

    def _load_00z_window_subset(  # noqa: PLR0913
        self,
        basins_gdf: gpd.GeoDataFrame,
        source_vars: list[str],
        w_start: pd.Timestamp,
        w_end: pd.Timestamp,
        max_lead_days: int,
        *,
        use_bounding_box: bool,
    ) -> xr.Dataset | None:
        """Load lazy spatial/temporal subset filtered to 00z initializations."""
        time_dim = self.loader.time_dim
        sub_ds = self.loader.load_spatial_subset(
            watersheds=basins_gdf,
            variables=source_vars,
            start_date=w_start.strftime('%Y-%m-%d'),
            end_date=w_end.strftime('%Y-%m-%d'),
            lead_time_slice=self._lead_slice_for_days(max_lead_days),
            buffer=None,
            compute=False,
            use_bounding_box=use_bounding_box,
        )
        if time_dim in sub_ds.dims and len(sub_ds[time_dim]) > 0:
            init_times = pd.to_datetime(sub_ds[time_dim].to_numpy())
            is_00z = (init_times.hour == 0) & (init_times.minute == 0)
            sub_ds = sub_ds.isel({time_dim: is_00z})
        if (
            time_dim not in sub_ds.dims
            or len(sub_ds[time_dim]) == 0
            or len(sub_ds['lead_time']) < _NDIM_2D
        ):
            return None
        return sub_ds

    def _extract_window(  # noqa: PLR0913, PLR0917
        self,
        basins_gdf: gpd.GeoDataFrame,
        w_start: pd.Timestamp,
        w_end: pd.Timestamp,
        max_lead_days: int,
        date_idx: pd.DatetimeIndex,
        data_dict: dict[str, np.ndarray],
        ensemble_dict: dict[str, np.ndarray],
        missing_fraction: np.ndarray,
        weights_matrix: ZonalWeightMatrix | None,
        *,
        use_bounding_box: bool,
    ) -> ZonalWeightMatrix | None:
        """Load and reduce one temporal/lead window into output buffers."""
        ds_full = self.loader.ds
        missing_vars = [
            spec.source_var
            for spec in self.band_specs
            if spec.source_var not in ds_full.data_vars
        ]
        if missing_vars:
            raise KeyError(
                f'Required variables {missing_vars} not found in '
                f'{self.dataset_id}. Available: {list(ds_full.data_vars)}'
            )
        present_specs = list(self.band_specs)
        source_vars = [spec.source_var for spec in present_specs]
        sub_ds = self._load_00z_window_subset(
            basins_gdf,
            source_vars,
            w_start,
            w_end,
            max_lead_days,
            use_bounding_box=use_bounding_box,
        )
        if sub_ds is None:
            return weights_matrix

        lead_sec = _lead_times_to_seconds(sub_ds['lead_time'])
        pos_lead_mask = lead_sec > 0.0
        if not np.any(pos_lead_mask):
            return weights_matrix

        prev_sec = np.zeros_like(lead_sec)
        prev_sec[pos_lead_mask] = np.concatenate(
            [[0.0], lead_sec[pos_lead_mask][:-1]]
        )
        dt_sec = lead_sec - prev_sec

        sub_ds, matrix = _align_or_build_weights_matrix(
            sub_ds,
            basins_gdf,
            weights_matrix=weights_matrix,
            lat_coord=self.loader.lat_coord,
            lon_coord=self.loader.lon_coord,
            default_res=0.25,
        )
        active_cols, comp_wm = _build_compressed_weight_matrix(matrix)
        if len(active_cols) == 0:
            return matrix

        gathered_vars = _gather_active_cells(
            sub_ds,
            source_vars,
            active_cols,
            n_lons=len(matrix.lons),
            lat_coord=self.loader.lat_coord,
            lon_coord=self.loader.lon_coord,
        )
        n_basins = len(basins_gdf)
        reduced_vars, reduced_miss, n_ens = self._reduce_window_vars(
            sub_ds,
            present_specs,
            gathered_vars,
            comp_wm,
            n_basins,
            len(active_cols),
        )

        sub_init_times = pd.to_datetime(
            sub_ds[self.loader.time_dim].to_numpy()
        ).tz_localize(None)
        pairs = [
            (t_idx, int(date_idx.get_loc(normalize_utc_date(t_val))))
            for t_idx, t_val in enumerate(sub_init_times)
            if normalize_utc_date(t_val) in date_idx
        ]
        if not pairs:
            return matrix

        t_sel = np.asarray([p[0] for p in pairs], dtype=np.int64)
        d_sel = np.asarray([p[1] for p in pairs], dtype=np.int64)
        needs_trapz = any(s.agg_mode == 'trapz' for s in present_specs)
        needs_6h_reset = any(
            s.agg_mode == 'mean_6h_reset' for s in present_specs
        )

        for lt_day in range(1, max_lead_days + 1):
            step_weights = _compute_daily_step_weights(
                lead_sec,
                prev_sec,
                dt_sec,
                lt_day,
                needs_trapz=needs_trapz,
                needs_6h_reset=needs_6h_reset,
            )
            if step_weights is None:
                continue
            self._populate_lead_day(
                lt_pos=lt_day - 1,
                weights=step_weights,
                present_specs=present_specs,
                reduced_vars=reduced_vars,
                reduced_miss=reduced_miss,
                t_sel=t_sel,
                d_sel=d_sel,
                n_basins=n_basins,
                n_ens=n_ens,
                data_dict=data_dict,
                ensemble_dict=ensemble_dict,
                missing_fraction=missing_fraction,
            )
        return matrix

    def _init_ensemble_buffers(
        self, n_basins: int, n_dates: int, lead_steps: int
    ) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        """Allocate optional 4D per-member ensemble output buffers."""
        if not (self.is_ensemble and self.include_ensemble_members):
            return {}, None
        ds_full = self.loader.ds
        if 'ensemble_member' in ds_full.coords:
            ens_coords = np.asarray(ds_full['ensemble_member'].to_numpy())
        elif 'ensemble_member' in ds_full.dims:
            ens_coords = np.arange(int(ds_full.sizes['ensemble_member']))
        else:
            ens_coords = np.arange(1)
        ens_shape = (n_basins, n_dates, len(ens_coords), lead_steps)
        ensemble_dict: dict[str, np.ndarray] = {
            f'{self.band_prefix}_{spec.base_name}_ensemble': np.full(
                ens_shape, np.nan, dtype=np.float32
            )
            for spec in self.band_specs
        }
        ens_missing_var = ENSEMBLE_MISSING_FRACTION_VAR[self.product]
        ensemble_dict[ens_missing_var] = np.ones(ens_shape, dtype=np.float32)
        return ensemble_dict, ens_coords

    def _plan_windows(
        self,
        start_dt: pd.Timestamp,
        end_dt: pd.Timestamp,
        lead_steps: int,
        spinup_only_before: str | pd.Timestamp | None,
        batch_days: int | None,
    ) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
        """Plan spinup-split and batch-chunked ``(start, end, leads)``."""
        raw_windows: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
        if spinup_only_before is not None:
            cutoff_dt = normalize_utc_date(spinup_only_before)
            if start_dt < cutoff_dt:
                spinup_end = min(end_dt, cutoff_dt - pd.Timedelta(days=1))
                raw_windows.append((start_dt, spinup_end, 1))
            if end_dt >= cutoff_dt:
                raw_windows.append(
                    (max(start_dt, cutoff_dt), end_dt, lead_steps)
                )
        else:
            raw_windows.append((start_dt, end_dt, lead_steps))
        effective_batch = (
            self.batch_days if batch_days is None else max(1, int(batch_days))
        )
        return _chunk_date_windows(raw_windows, effective_batch)

    def extract_for_basins(  # noqa: PLR0913, PLR0917
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002
        spinup_only_before: str | pd.Timestamp | None = None,
        batch_days: int | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> xr.Dataset:
        """Extract daily forecasts (lead days 1..D) for given basins."""
        del kwargs
        if start_date is None or end_date is None:
            raise ValueError(
                f'{self.__class__.__name__}.extract_for_basins requires both '
                'start_date and end_date to be explicitly provided.'
            )
        basin_ids = [str(b) for b in basins_gdf.index]
        start_dt = normalize_utc_date(start_date)
        end_dt = normalize_utc_date(end_date)
        if end_dt < start_dt:
            raise ValueError(
                f'end_date ({end_dt}) must be >= start_date ({start_dt}).'
            )
        date_idx = pd.date_range(start_dt, end_dt, freq='D')
        lead_steps = self.lead_days
        lead_time_idx = pd.to_timedelta(range(1, lead_steps + 1), unit='D')

        shape = (len(basin_ids), len(date_idx), lead_steps)
        expected_bands = PRODUCT_BANDS[self.product]
        data_dict: dict[str, np.ndarray] = {
            band: np.full(shape, np.nan, dtype=np.float32)
            for band in expected_bands
        }
        missing_fraction = np.ones(shape, dtype=np.float32)
        ensemble_dict, ens_coords = self._init_ensemble_buffers(
            len(basin_ids), len(date_idx), lead_steps
        )

        active_matrix = weights_matrix
        for w_start, w_end, w_max_leads in self._plan_windows(
            start_dt, end_dt, lead_steps, spinup_only_before, batch_days
        ):
            active_matrix = self._extract_window(
                basins_gdf=basins_gdf,
                w_start=w_start,
                w_end=w_end,
                max_lead_days=w_max_leads,
                date_idx=date_idx,
                data_dict=data_dict,
                ensemble_dict=ensemble_dict,
                missing_fraction=missing_fraction,
                weights_matrix=active_matrix,
                use_bounding_box=use_bounding_box,
            )

        data_vars: dict[str, Any] = {
            band: (
                ['basin', 'date', 'lead_time'],
                data_dict[band].astype(np.float32),
            )
            for band in expected_bands
        }
        for ens_band, ens_arr in ensemble_dict.items():
            data_vars[ens_band] = (
                ['basin', 'date', 'ensemble_member', 'lead_time'],
                ens_arr.astype(np.float32),
            )
        data_vars[MISSING_FRACTION_VAR[self.product]] = (
            ['basin', 'date', 'lead_time'],
            missing_fraction.astype(np.float32),
        )

        coords: dict[str, Any] = {
            'basin': basin_ids,
            'date': date_idx.to_numpy(),
            'lead_time': lead_time_idx.to_numpy(),
        }
        if ens_coords is not None:
            coords['ensemble_member'] = ens_coords

        ds = xr.Dataset(data_vars=data_vars, coords=coords)
        if self.product in PRODUCT_METADATA_ATTRS:
            ds.attrs.update(PRODUCT_METADATA_ATTRS[self.product])
        ds.attrs['dynamical_dataset_id'] = self.dataset_id
        return ds


class AIFSExtractor(DynamicalForecastExtractor):
    """Extractor for ECMWF AIFS single-forecast via dynamical.org."""

    DEFAULT_PRODUCT = Product.AIFS


class AIFSEnsExtractor(DynamicalForecastExtractor):
    """Extractor for ECMWF AIFS 51-member ensemble via dynamical.org."""

    DEFAULT_PRODUCT = Product.AIFS_ENS


class GFSExtractor(DynamicalForecastExtractor):
    """Extractor for NOAA GFS operational forecasts via dynamical.org."""

    DEFAULT_PRODUCT = Product.GFS


class GEFSExtractor(DynamicalForecastExtractor):
    """Extractor for NOAA GEFS 31-member ensemble via dynamical.org."""

    DEFAULT_PRODUCT = Product.GEFS


class IFSEnsExtractor(DynamicalForecastExtractor):
    """Extractor for ECMWF IFS 51-member ensemble via dynamical.org."""

    DEFAULT_PRODUCT = Product.IFS_ENS
