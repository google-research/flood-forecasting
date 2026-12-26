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

"""Caravan static catchment attributes extractor package.

Computes Caravan-compatible static watershed attributes from HydroATLAS Level
12 and ERA5-Land datasets for user-supplied watershed polygons. Exports are
resolved lazily via PEP 562 ``__getattr__`` so lightweight metadata lookups do
not eagerly import geospatial or array backends.
"""

from __future__ import annotations

import importlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openhydronet.multimet.static_extractor.batch_runner import (
        discover_datasets,
        run_batch_extraction,
    )
    from openhydronet.multimet.static_extractor.climate import (
        NAN_CLIMATE_METRICS,
        ERA5ClimateLoader,
        ERA5GriddedExtractor,
        ERA5TimeseriesZarrLoader,
        calculate_fao_pm_pet,
        calculate_knoben_moisture_and_seasonality,
        compute_caravan_climate_metrics,
        compute_climate_metrics_from_dataframe,
        expand_caravan_climate_aliases,
    )
    from openhydronet.multimet.static_extractor.config import (
        ADDITIONAL_PROPERTIES,
        CARAVAN_CLIMATE_ALIASES,
        CARAVAN_CLIMATE_COLUMNS,
        CARAVAN_CLIMATE_INDICES,
        CONTINENT_BBOXES,
        CONTINENT_MAP,
        IGNORE_PROPERTIES,
        MAJORITY_PROPERTIES,
        POUR_POINT_PROPERTIES,
        UPSTREAM_PROPERTIES,
    )
    from openhydronet.multimet.static_extractor.extractor import (
        StaticAttributesExtractor,
        UnsupportedHydroATLASLevelError,
        compute_pour_point_properties,
    )
    from openhydronet.multimet.static_extractor.schema import (
        ATTRIBUTE_CATEGORIES,
        ATTRIBUTE_DEFINITIONS,
        ATTRIBUTE_REGISTRY,
        AttributeDefinition,
        CatchmentAttributes,
        UnknownAttributeWarning,
        get_attribute_definition,
        to_physical_units,
        unknown_attribute_keys,
    )
    from openhydronet.multimet.utils.gcs import download_hydroatlas_from_gcs

_LAZY_EXPORTS = MappingProxyType(
    {
        'ADDITIONAL_PROPERTIES': (
            'openhydronet.multimet.static_extractor.config'
        ),
        'CARAVAN_CLIMATE_ALIASES': (
            'openhydronet.multimet.static_extractor.config'
        ),
        'CARAVAN_CLIMATE_COLUMNS': (
            'openhydronet.multimet.static_extractor.config'
        ),
        'CARAVAN_CLIMATE_INDICES': (
            'openhydronet.multimet.static_extractor.config'
        ),
        'CONTINENT_BBOXES': 'openhydronet.multimet.static_extractor.config',
        'CONTINENT_MAP': 'openhydronet.multimet.static_extractor.config',
        'IGNORE_PROPERTIES': 'openhydronet.multimet.static_extractor.config',
        'MAJORITY_PROPERTIES': 'openhydronet.multimet.static_extractor.config',
        'POUR_POINT_PROPERTIES': (
            'openhydronet.multimet.static_extractor.config'
        ),
        'UPSTREAM_PROPERTIES': 'openhydronet.multimet.static_extractor.config',
        'NAN_CLIMATE_METRICS': 'openhydronet.multimet.static_extractor.climate',
        'ERA5ClimateLoader': 'openhydronet.multimet.static_extractor.climate',
        'ERA5GriddedExtractor': (
            'openhydronet.multimet.static_extractor.climate'
        ),
        'ERA5TimeseriesZarrLoader': (
            'openhydronet.multimet.static_extractor.climate'
        ),
        'calculate_fao_pm_pet': (
            'openhydronet.multimet.static_extractor.climate'
        ),
        'calculate_knoben_moisture_and_seasonality': (
            'openhydronet.multimet.static_extractor.climate'
        ),
        'compute_caravan_climate_metrics': (
            'openhydronet.multimet.static_extractor.climate'
        ),
        'compute_climate_metrics_from_dataframe': (
            'openhydronet.multimet.static_extractor.climate'
        ),
        'expand_caravan_climate_aliases': (
            'openhydronet.multimet.static_extractor.climate'
        ),
        'StaticAttributesExtractor': (
            'openhydronet.multimet.static_extractor.extractor'
        ),
        'UnsupportedHydroATLASLevelError': (
            'openhydronet.multimet.static_extractor.extractor'
        ),
        'compute_pour_point_properties': (
            'openhydronet.multimet.static_extractor.extractor'
        ),
        'ATTRIBUTE_CATEGORIES': 'openhydronet.multimet.static_extractor.schema',
        'ATTRIBUTE_DEFINITIONS': (
            'openhydronet.multimet.static_extractor.schema'
        ),
        'ATTRIBUTE_REGISTRY': 'openhydronet.multimet.static_extractor.schema',
        'AttributeDefinition': 'openhydronet.multimet.static_extractor.schema',
        'CatchmentAttributes': 'openhydronet.multimet.static_extractor.schema',
        'UnknownAttributeWarning': (
            'openhydronet.multimet.static_extractor.schema'
        ),
        'get_attribute_definition': (
            'openhydronet.multimet.static_extractor.schema'
        ),
        'to_physical_units': 'openhydronet.multimet.static_extractor.schema',
        'unknown_attribute_keys': (
            'openhydronet.multimet.static_extractor.schema'
        ),
        'discover_datasets': (
            'openhydronet.multimet.static_extractor.batch_runner'
        ),
        'run_batch_extraction': (
            'openhydronet.multimet.static_extractor.batch_runner'
        ),
        'download_hydroatlas_from_gcs': 'openhydronet.multimet.utils.gcs',
    }
)

__all__ = [
    'ADDITIONAL_PROPERTIES',
    'ATTRIBUTE_CATEGORIES',
    'ATTRIBUTE_DEFINITIONS',
    'ATTRIBUTE_REGISTRY',
    'CARAVAN_CLIMATE_ALIASES',
    'CARAVAN_CLIMATE_COLUMNS',
    'CARAVAN_CLIMATE_INDICES',
    'CONTINENT_BBOXES',
    'CONTINENT_MAP',
    'IGNORE_PROPERTIES',
    'MAJORITY_PROPERTIES',
    'NAN_CLIMATE_METRICS',
    'POUR_POINT_PROPERTIES',
    'UPSTREAM_PROPERTIES',
    'AttributeDefinition',
    'CatchmentAttributes',
    'ERA5ClimateLoader',
    'ERA5GriddedExtractor',
    'ERA5TimeseriesZarrLoader',
    'StaticAttributesExtractor',
    'UnknownAttributeWarning',
    'UnsupportedHydroATLASLevelError',
    'calculate_fao_pm_pet',
    'calculate_knoben_moisture_and_seasonality',
    'compute_caravan_climate_metrics',
    'compute_climate_metrics_from_dataframe',
    'compute_pour_point_properties',
    'discover_datasets',
    'download_hydroatlas_from_gcs',
    'expand_caravan_climate_aliases',
    'get_attribute_definition',
    'run_batch_extraction',
    'to_physical_units',
    'unknown_attribute_keys',
]


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:  # noqa: ANN401 - PEP 562 lazy hook
        """Resolve exported package attributes lazily on first access."""
        if (module_name := _LAZY_EXPORTS.get(name)) is not None:
            module = importlib.import_module(module_name)
            value = getattr(module, name)
            globals()[name] = value
            return value
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__() -> list[str]:
    """Return sorted list of module and lazy-exported attributes."""
    return sorted({*globals(), *__all__})
