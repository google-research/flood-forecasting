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

"""OpenHydroNet catchment timeseries extractors.

Reduces gridded meteorology to per-basin daily timeseries in the Caravan
MultiMet schema. Every extractor reads either from a gridded Zarr archive
(:mod:`openhydronet.multimet.timeseries_extractors.gridded_archive`) or from an
upstream agency feed.
"""

from __future__ import annotations

import importlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openhydronet.multimet.timeseries_extractors import (
        base,
        config,
        cpc,
        dask_runner,
        dynamical,
        era5_land,
        gridded_archive,
        hres,
        imerg,
        realtime,
        runner,
        zarr_writer,
    )
    from openhydronet.multimet.timeseries_extractors.base import BaseExtractor
    from openhydronet.multimet.timeseries_extractors.config import (
        DYNAMICAL_PRODUCTS,
        ENSEMBLE_MEMBER_BANDS,
        ENSEMBLE_MEMBER_COUNTS,
        ENSEMBLE_MISSING_FRACTION_VAR,
        ENSEMBLE_STAT_SUFFIXES,
        Product,
        ProductType,
    )
    from openhydronet.multimet.timeseries_extractors.cpc import CPCExtractor
    from openhydronet.multimet.timeseries_extractors.dask_runner import (
        extract_multimet_dask,
        extract_product_dask,
    )
    from openhydronet.multimet.timeseries_extractors.dynamical import (
        AIFSEnsExtractor,
        AIFSExtractor,
        DynamicalBandSpec,
        DynamicalDataLoader,
        DynamicalForecastExtractor,
        DynamicalIMERGExtractor,
        GEFSExtractor,
        GFSExtractor,
        IFSEnsExtractor,
        find_latest_dynamical_forecast_date,
        list_catalog_datasets,
    )
    from openhydronet.multimet.timeseries_extractors.era5_land import (
        ERA5LandExtractor,
    )
    from openhydronet.multimet.timeseries_extractors.gridded_archive import (
        ArchiveBandSpec,
        GriddedArchiveError,
        GriddedArchiveSpec,
        extract_forecast_from_archive,
        extract_from_archive,
        extract_nowcast_from_archive,
        get_archive_spec,
        open_gridded_archive,
    )
    from openhydronet.multimet.timeseries_extractors.hres import (
        DEFAULT_MAX_INDEX_BYTES,
        HRESExtractor,
        find_latest_hres_open_data_date,
        hres_open_data_prefix,
        read_ecmwf_index_bytes,
    )
    from openhydronet.multimet.timeseries_extractors.imerg import (
        IMERGExtractor,
    )
    from openhydronet.multimet.timeseries_extractors.realtime import (
        RealtimeFetchResult,
        RealtimeForcingFetcher,
        fetch_realtime_multimet,
        inspect_store_last_valid_date,
        read_hot_start_state_date,
    )
    from openhydronet.multimet.timeseries_extractors.runner import (
        extract_multimet_serial,
    )
    from openhydronet.multimet.timeseries_extractors.zarr_writer import (
        MultiMetZarrWriter,
    )
    from openhydronet.multimet.utils.climate import calculate_fao_pm_pet
    from openhydronet.multimet.utils.geometry import (
        get_bounding_box,
        load_basin_geometries,
    )
    from openhydronet.multimet.utils.spatial import (
        BoundingBox,
        find_lat_lon_dims,
        slice_coordinates_by_bounds,
        slice_dataset_by_bounds,
    )
    from openhydronet.multimet.utils.zonal import (
        ZonalWeightCalculator,
        ZonalWeightMatrix,
    )

# Submodules reachable as
# ``openhydronet.multimet.timeseries_extractors.<name>``.
_SUBMODULES: frozenset[str] = frozenset(
    {
        'base',
        'config',
        'cpc',
        'dask_runner',
        'dynamical',
        'era5_land',
        'gridded_archive',
        'hres',
        'imerg',
        'realtime',
        'runner',
        'zarr_writer',
    }
)

# Public symbols grouped by defining module suffix.
_LAZY_SYMBOL_GROUPS: MappingProxyType[str, tuple[str, ...]] = MappingProxyType(
    {
        'timeseries_extractors.base': ('BaseExtractor',),
        'timeseries_extractors.config': (
            'DYNAMICAL_PRODUCTS',
            'ENSEMBLE_MEMBER_BANDS',
            'ENSEMBLE_MEMBER_COUNTS',
            'ENSEMBLE_MISSING_FRACTION_VAR',
            'ENSEMBLE_STAT_SUFFIXES',
            'Product',
            'ProductType',
        ),
        'timeseries_extractors.cpc': ('CPCExtractor',),
        'timeseries_extractors.dask_runner': (
            'extract_multimet_dask',
            'extract_product_dask',
        ),
        'timeseries_extractors.dynamical': (
            'AIFSEnsExtractor',
            'AIFSExtractor',
            'DynamicalBandSpec',
            'DynamicalDataLoader',
            'DynamicalForecastExtractor',
            'DynamicalIMERGExtractor',
            'GEFSExtractor',
            'GFSExtractor',
            'IFSEnsExtractor',
            'find_latest_dynamical_forecast_date',
            'list_catalog_datasets',
        ),
        'timeseries_extractors.era5_land': ('ERA5LandExtractor',),
        'timeseries_extractors.gridded_archive': (
            'ArchiveBandSpec',
            'GriddedArchiveError',
            'GriddedArchiveSpec',
            'extract_forecast_from_archive',
            'extract_from_archive',
            'extract_nowcast_from_archive',
            'get_archive_spec',
            'open_gridded_archive',
        ),
        'timeseries_extractors.hres': (
            'DEFAULT_MAX_INDEX_BYTES',
            'HRESExtractor',
            'find_latest_hres_open_data_date',
            'hres_open_data_prefix',
            'read_ecmwf_index_bytes',
        ),
        'timeseries_extractors.imerg': ('IMERGExtractor',),
        'timeseries_extractors.realtime': (
            'RealtimeFetchResult',
            'RealtimeForcingFetcher',
            'fetch_realtime_multimet',
            'inspect_store_last_valid_date',
            'read_hot_start_state_date',
        ),
        'timeseries_extractors.runner': ('extract_multimet_serial',),
        'timeseries_extractors.zarr_writer': ('MultiMetZarrWriter',),
        'utils.climate': ('calculate_fao_pm_pet',),
        'utils.geometry': ('get_bounding_box', 'load_basin_geometries'),
        'utils.spatial': (
            'BoundingBox',
            'find_lat_lon_dims',
            'slice_coordinates_by_bounds',
            'slice_dataset_by_bounds',
        ),
        'utils.zonal': ('ZonalWeightCalculator', 'ZonalWeightMatrix'),
    }
)
_LAZY_SYMBOLS: MappingProxyType[str, str] = MappingProxyType(
    {
        symbol: f'openhydronet.multimet.{mod_suffix}'
        for mod_suffix, symbols in _LAZY_SYMBOL_GROUPS.items()
        for symbol in symbols
    }
)

__all__ = [
    'DEFAULT_MAX_INDEX_BYTES',
    'DYNAMICAL_PRODUCTS',
    'ENSEMBLE_MEMBER_BANDS',
    'ENSEMBLE_MEMBER_COUNTS',
    'ENSEMBLE_MISSING_FRACTION_VAR',
    'ENSEMBLE_STAT_SUFFIXES',
    'AIFSEnsExtractor',
    'AIFSExtractor',
    'ArchiveBandSpec',
    'BaseExtractor',
    'BoundingBox',
    'CPCExtractor',
    'DynamicalBandSpec',
    'DynamicalDataLoader',
    'DynamicalForecastExtractor',
    'DynamicalIMERGExtractor',
    'ERA5LandExtractor',
    'GEFSExtractor',
    'GFSExtractor',
    'GriddedArchiveError',
    'GriddedArchiveSpec',
    'HRESExtractor',
    'IFSEnsExtractor',
    'IMERGExtractor',
    'MultiMetZarrWriter',
    'Product',
    'ProductType',
    'RealtimeFetchResult',
    'RealtimeForcingFetcher',
    'ZonalWeightCalculator',
    'ZonalWeightMatrix',
    'base',
    'calculate_fao_pm_pet',
    'config',
    'cpc',
    'dask_runner',
    'dynamical',
    'era5_land',
    'extract_forecast_from_archive',
    'extract_from_archive',
    'extract_multimet_dask',
    'extract_multimet_serial',
    'extract_nowcast_from_archive',
    'extract_product_dask',
    'fetch_realtime_multimet',
    'find_lat_lon_dims',
    'find_latest_dynamical_forecast_date',
    'find_latest_hres_open_data_date',
    'get_archive_spec',
    'get_bounding_box',
    'gridded_archive',
    'hres',
    'hres_open_data_prefix',
    'imerg',
    'inspect_store_last_valid_date',
    'list_catalog_datasets',
    'load_basin_geometries',
    'open_gridded_archive',
    'read_ecmwf_index_bytes',
    'read_hot_start_state_date',
    'realtime',
    'runner',
    'slice_coordinates_by_bounds',
    'slice_dataset_by_bounds',
    'zarr_writer',
]


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:  # noqa: ANN401 - lazy exports
        """Lazily resolve extractor exports and submodules on first access."""
        if name in _SUBMODULES:
            module = importlib.import_module(f'{__name__}.{name}')
            globals()[name] = module
            return module
        module_path = _LAZY_SYMBOLS.get(name)
        if module_path is not None:
            module = importlib.import_module(module_path)
            value = getattr(module, name)
            globals()[name] = value
            return value
        msg = f'module {__name__!r} has no attribute {name!r}'
        raise AttributeError(msg)


def __dir__() -> list[str]:
    """Return lazily available exports alongside module attributes."""
    return sorted({*globals(), *__all__})
