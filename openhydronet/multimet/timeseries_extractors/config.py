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

"""Configuration and schema definitions for MultiMet forcing extractors."""

from __future__ import annotations

import enum
import importlib.resources
import json
from typing import TYPE_CHECKING, Any

from openhydronet.multimet.utils.cpc import (
    NOAA_PSL_URL_TEMPLATE as DEFAULT_CPC_PSL_URL_TEMPLATE,
)
from openhydronet.multimet.utils.earthdata import DEFAULT_GESDISC_URL
from openhydronet.multimet.utils.http import DEFAULT_CMR_GRANULES_URL

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    'DEFAULT_CHUNKS_FORECAST',
    'DEFAULT_CHUNKS_NOWCAST',
    'DEFAULT_CMR_GRANULES_URL',
    'DEFAULT_CPC_PSL_BASE_URL',
    'DEFAULT_CPC_PSL_URL_TEMPLATE',
    'DEFAULT_GESDISC_SLASH_URL',
    'DEFAULT_GESDISC_URL',
    'DEFAULT_STORAGE_PATHS',
    'DYNAMICAL_PRODUCTS',
    'ENSEMBLE_MEMBER_BANDS',
    'ENSEMBLE_MEMBER_COUNTS',
    'ENSEMBLE_MISSING_FRACTION_VAR',
    'ENSEMBLE_STAT_SUFFIXES',
    'FORECAST_LEAD_DAYS',
    'GITHUB_MULTIMET_PACKAGE_URL',
    'GITHUB_REPO_URL',
    'MISSING_FRACTION_VAR',
    'PRODUCT_BANDS',
    'PRODUCT_METADATA_ATTRS',
    'PRODUCT_TYPES',
    'WEATHERBENCH2_HRES_ZARR_URI',
    'Product',
    'ProductType',
]

GITHUB_REPO_URL = 'https://github.com/google-research/flood-forecasting'
GITHUB_MULTIMET_PACKAGE_URL = (
    f'{GITHUB_REPO_URL}/tree/main/openhydronet/multimet'
)
WEATHERBENCH2_HRES_ZARR_URI = (
    'gs://weatherbench2/datasets/hres/2016-2022-0012-1440x721.zarr'
)
DEFAULT_GESDISC_SLASH_URL = f'{DEFAULT_GESDISC_URL}/'
DEFAULT_CPC_PSL_BASE_URL = (
    'https://downloads.psl.noaa.gov/Datasets/cpc_global_precip/'
)


class ProductType(enum.Enum):
    """Temporal structure of a meteorological forcing product."""

    NOWCAST = 'nowcast'
    FORECAST = 'forecast'


class Product(enum.Enum):
    """Supported MultiMet meteorological forcing products."""

    ERA5_LAND = 'ERA5_LAND'
    CPC = 'CPC'
    IMERG = 'IMERG'
    HRES = 'HRES'
    AIFS = 'AIFS'
    AIFS_ENS = 'AIFS_ENS'
    GFS = 'GFS'
    GEFS = 'GEFS'
    IFS_ENS = 'IFS_ENS'
    DYNAMICAL_IMERG = 'DYNAMICAL_IMERG'


PRODUCT_TYPES: Mapping[Product, ProductType] = {
    Product.ERA5_LAND: ProductType.NOWCAST,
    Product.CPC: ProductType.NOWCAST,
    Product.IMERG: ProductType.NOWCAST,
    Product.HRES: ProductType.FORECAST,
    Product.AIFS: ProductType.FORECAST,
    Product.AIFS_ENS: ProductType.FORECAST,
    Product.GFS: ProductType.FORECAST,
    Product.GEFS: ProductType.FORECAST,
    Product.IFS_ENS: ProductType.FORECAST,
    Product.DYNAMICAL_IMERG: ProductType.NOWCAST,
}

FORECAST_LEAD_DAYS: Mapping[Product, int] = {
    Product.HRES: 10,
    Product.AIFS: 10,
    Product.AIFS_ENS: 10,
    Product.GFS: 10,
    Product.GEFS: 10,
    Product.IFS_ENS: 10,
}

ENSEMBLE_STAT_SUFFIXES: tuple[str, ...] = (
    'mean',
    'std',
    'min',
    'max',
    'p10',
    'p50',
    'p90',
)

_ECMWF_DYNAMICAL_BASE_VARS: tuple[str, ...] = (
    'dewpoint_temperature_2m',
    'downward_long_wave_radiation',
    'downward_short_wave_radiation',
    'surface_pressure',
    'temperature_2m',
    'total_precipitation',
    'u_component_of_wind_10m',
    'v_component_of_wind_10m',
)

_NOAA_DYNAMICAL_BASE_VARS: tuple[str, ...] = (
    'downward_long_wave_radiation',
    'downward_short_wave_radiation',
    'surface_pressure',
    'temperature_2m',
    'temperature_2m_max',
    'temperature_2m_min',
    'total_precipitation',
    'u_component_of_wind_10m',
    'v_component_of_wind_10m',
)


def _build_ensemble_stat_bands(
    prefix: str, base_vars: tuple[str, ...]
) -> tuple[str, ...]:
    """Return 3D ensemble summary band names for ``prefix``."""
    return tuple(
        f'{prefix}_{var}_{stat}'
        for var in base_vars
        for stat in ENSEMBLE_STAT_SUFFIXES
    )


def _build_ensemble_member_bands(
    prefix: str, base_vars: tuple[str, ...]
) -> tuple[str, ...]:
    """Return 4D per-member ensemble band names for ``prefix``."""
    return tuple(f'{prefix}_{var}_ensemble' for var in base_vars)


DYNAMICAL_PRODUCTS: frozenset[str] = frozenset(
    {
        'AIFS',
        'AIFS_ENS',
        'GFS',
        'GEFS',
        'IFS_ENS',
        'DYNAMICAL_IMERG',
    }
)

ENSEMBLE_MEMBER_COUNTS: Mapping[Product, int] = {
    Product.AIFS_ENS: 51,
    Product.GEFS: 31,
    Product.IFS_ENS: 51,
}

ENSEMBLE_MEMBER_BANDS: Mapping[Product, tuple[str, ...]] = {
    Product.AIFS_ENS: _build_ensemble_member_bands(
        'aifs_ens', _ECMWF_DYNAMICAL_BASE_VARS
    ),
    Product.GEFS: _build_ensemble_member_bands(
        'gefs', _NOAA_DYNAMICAL_BASE_VARS
    ),
    Product.IFS_ENS: _build_ensemble_member_bands(
        'ifs_ens', _ECMWF_DYNAMICAL_BASE_VARS
    ),
}

ENSEMBLE_MISSING_FRACTION_VAR: Mapping[Product, str] = {
    Product.AIFS_ENS: 'aifs_ens_missing_fraction_ensemble',
    Product.GEFS: 'gefs_missing_fraction_ensemble',
    Product.IFS_ENS: 'ifs_ens_missing_fraction_ensemble',
}

# Target data variable names per product in OpenHydroNet MultiMet.
PRODUCT_BANDS: Mapping[Product, tuple[str, ...]] = {
    Product.ERA5_LAND: (
        'era5land_dewpoint_temperature_2m',
        'era5land_dewpoint_temperature_2m_min',
        'era5land_dewpoint_temperature_2m_max',
        'era5land_potential_evaporation_DEPRECATED',
        'era5land_potential_evaporation_FAO_PENMAN_MONTEITH',
        'era5land_snow_depth_water_equivalent',
        'era5land_snow_depth_water_equivalent_min',
        'era5land_snow_depth_water_equivalent_max',
        'era5land_surface_net_solar_radiation',
        'era5land_surface_net_solar_radiation_min',
        'era5land_surface_net_solar_radiation_max',
        'era5land_surface_net_thermal_radiation',
        'era5land_surface_net_thermal_radiation_min',
        'era5land_surface_net_thermal_radiation_max',
        'era5land_surface_pressure',
        'era5land_surface_pressure_min',
        'era5land_surface_pressure_max',
        'era5land_temperature_2m',
        'era5land_temperature_2m_min',
        'era5land_temperature_2m_max',
        'era5land_total_precipitation',
        'era5land_u_component_of_wind_10m',
        'era5land_u_component_of_wind_10m_min',
        'era5land_u_component_of_wind_10m_max',
        'era5land_v_component_of_wind_10m',
        'era5land_v_component_of_wind_10m_min',
        'era5land_v_component_of_wind_10m_max',
        'era5land_volumetric_soil_water_layer_1',
        'era5land_volumetric_soil_water_layer_1_min',
        'era5land_volumetric_soil_water_layer_1_max',
        'era5land_volumetric_soil_water_layer_2',
        'era5land_volumetric_soil_water_layer_2_min',
        'era5land_volumetric_soil_water_layer_2_max',
        'era5land_volumetric_soil_water_layer_3',
        'era5land_volumetric_soil_water_layer_3_min',
        'era5land_volumetric_soil_water_layer_3_max',
        'era5land_volumetric_soil_water_layer_4',
        'era5land_volumetric_soil_water_layer_4_min',
        'era5land_volumetric_soil_water_layer_4_max',
    ),
    Product.CPC: (
        'cpc_precipitation',
        'cpc_num_stations',
    ),
    Product.IMERG: ('imerg_precipitation',),
    Product.HRES: (
        'hres_surface_net_solar_radiation',
        'hres_surface_net_thermal_radiation',
        'hres_surface_pressure',
        'hres_temperature_2m',
        'hres_total_precipitation',
    ),
    Product.AIFS: tuple(f'aifs_{v}' for v in _ECMWF_DYNAMICAL_BASE_VARS),
    Product.AIFS_ENS: _build_ensemble_stat_bands(
        'aifs_ens', _ECMWF_DYNAMICAL_BASE_VARS
    ),
    Product.GFS: tuple(f'gfs_{v}' for v in _NOAA_DYNAMICAL_BASE_VARS),
    Product.GEFS: _build_ensemble_stat_bands('gefs', _NOAA_DYNAMICAL_BASE_VARS),
    Product.IFS_ENS: _build_ensemble_stat_bands(
        'ifs_ens', _ECMWF_DYNAMICAL_BASE_VARS
    ),
    Product.DYNAMICAL_IMERG: ('dynamical_imerg_precipitation',),
}

# Companion audit variable recording the area-weighted fraction [0.0, 1.0] of
# missing (NaN) pixels within each catchment polygon at each timestep.
MISSING_FRACTION_VAR: Mapping[Product, str] = {
    Product.ERA5_LAND: 'era5land_missing_fraction',
    Product.CPC: 'cpc_missing_fraction',
    Product.IMERG: 'imerg_missing_fraction',
    Product.HRES: 'hres_missing_fraction',
    Product.AIFS: 'aifs_missing_fraction',
    Product.AIFS_ENS: 'aifs_ens_missing_fraction',
    Product.GFS: 'gfs_missing_fraction',
    Product.GEFS: 'gefs_missing_fraction',
    Product.IFS_ENS: 'ifs_ens_missing_fraction',
    Product.DYNAMICAL_IMERG: 'dynamical_imerg_missing_fraction',
}


def _load_product_metadata_attrs() -> dict[Product, dict[str, Any]]:
    """Load global metadata attributes from ``product_metadata.json``."""
    raw_text = (
        importlib.resources.files('openhydronet.multimet.timeseries_extractors')
        .joinpath('product_metadata.json')
        .read_text(encoding='utf-8')
    )
    raw_meta: dict[str, dict[str, Any]] = json.loads(raw_text)
    return {Product[key]: value for key, value in raw_meta.items()}


PRODUCT_METADATA_ATTRS: Mapping[Product, Mapping[str, Any]] = (
    _load_product_metadata_attrs()
)

# Upstream agency HTTP endpoints and catalog IDs. No gs:// bucket paths are
# hardcoded here; any Zarr or gridded archive URI must be user-supplied.
DEFAULT_STORAGE_PATHS: Mapping[Product, Mapping[str, str]] = {
    Product.ERA5_LAND: {},
    Product.CPC: {
        'psl_netcdf': DEFAULT_CPC_PSL_BASE_URL,
    },
    Product.IMERG: {
        'gesdisc_url': DEFAULT_GESDISC_SLASH_URL,
    },
    Product.HRES: {},
    Product.AIFS: {
        'dynamical_dataset_id': 'ecmwf-aifs-single-forecast',
    },
    Product.AIFS_ENS: {
        'dynamical_dataset_id': 'ecmwf-aifs-ens-forecast',
    },
    Product.GFS: {
        'dynamical_dataset_id': 'noaa-gfs-forecast',
    },
    Product.GEFS: {
        'dynamical_dataset_id': 'noaa-gefs-forecast-35-day',
    },
    Product.IFS_ENS: {
        'dynamical_dataset_id': 'ecmwf-ifs-ens-forecast-15-day-0-25-degree',
    },
    Product.DYNAMICAL_IMERG: {
        'dynamical_dataset_id': 'nasa-imerg-analysis-early',
    },
}

# Zarr default chunking for map-only direct chunk writing:
# 1 chunk along date dimension allows independent lock-free worker writes.
DEFAULT_CHUNKS_NOWCAST: dict[str, int] = {'basin': -1, 'date': 1}
DEFAULT_CHUNKS_FORECAST: dict[str, int] = {
    'basin': -1,
    'date': 1,
    'lead_time': -1,
}
