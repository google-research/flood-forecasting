# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Models-as-a-Service (`openhydronet.maas`): multi-model flood data fetching.

Provides unified clients, spatial river-network indexing, upstream-area reach
snapping, return-period threshold calculators, and multi-model forecast
data fetching across Google FloodHub, Copernicus GloFAS v4, and GEOGLOWS v2.
"""

from __future__ import annotations

import importlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openhydronet.maas.config import (
        CANONICAL_RETURN_PERIODS,
        DEFAULT_RETURN_PERIOD_METHOD,
        PROVIDERS,
        MaaSConfig,
    )
    from openhydronet.maas.fetcher import (
        MaaSDataFetcher,
        SQLiteCache,
        fetch_forecasts,
        fetch_gauges,
        fetch_historical,
        fetch_return_periods,
        resolve_reaches,
    )
    from openhydronet.maas.floodhub import FloodHubClient
    from openhydronet.maas.geoglows import (
        GeoGLOWSClient,
        extract_geoglows_zarr_series,
    )
    from openhydronet.maas.glofas import (
        DEFAULT_GLOFAS_REFERENCE,
        GloFASClient,
        extract_glofas_zarr_series,
    )
    from openhydronet.maas.networks import (
        glofas_cell_center,
        load_snap_index,
    )
    from openhydronet.maas.thresholds import (
        classify_exceedance,
        compute_empirical_weibull_return_periods,
        compute_gumbel_return_periods,
        compute_return_periods,
        estimate_return_period_years,
        fit_return_periods,
        thresholds_from_return_periods,
    )

_MODULE_EXPORTS: MappingProxyType[str, tuple[str, ...]] = MappingProxyType(
    {
        'config': (
            'CANONICAL_RETURN_PERIODS',
            'DEFAULT_RETURN_PERIOD_METHOD',
            'PROVIDERS',
            'MaaSConfig',
        ),
        'fetcher': (
            'MaaSDataFetcher',
            'SQLiteCache',
            'fetch_forecasts',
            'fetch_gauges',
            'fetch_historical',
            'fetch_return_periods',
            'resolve_reaches',
        ),
        'floodhub': ('FloodHubClient',),
        'geoglows': ('GeoGLOWSClient', 'extract_geoglows_zarr_series'),
        'glofas': (
            'DEFAULT_GLOFAS_REFERENCE',
            'GloFASClient',
            'extract_glofas_zarr_series',
        ),
        'networks': ('glofas_cell_center', 'load_snap_index'),
        'thresholds': (
            'classify_exceedance',
            'compute_empirical_weibull_return_periods',
            'compute_gumbel_return_periods',
            'compute_return_periods',
            'estimate_return_period_years',
            'fit_return_periods',
            'thresholds_from_return_periods',
        ),
    }
)

_SYMBOL_TO_MODULE: MappingProxyType[str, str] = MappingProxyType(
    {
        symbol: module_name
        for module_name, symbols in _MODULE_EXPORTS.items()
        for symbol in symbols
    }
)

__all__ = [
    'CANONICAL_RETURN_PERIODS',
    'DEFAULT_GLOFAS_REFERENCE',
    'DEFAULT_RETURN_PERIOD_METHOD',
    'PROVIDERS',
    'FloodHubClient',
    'GeoGLOWSClient',
    'GloFASClient',
    'MaaSConfig',
    'MaaSDataFetcher',
    'SQLiteCache',
    'classify_exceedance',
    'compute_empirical_weibull_return_periods',
    'compute_gumbel_return_periods',
    'compute_return_periods',
    'estimate_return_period_years',
    'extract_geoglows_zarr_series',
    'extract_glofas_zarr_series',
    'fetch_forecasts',
    'fetch_gauges',
    'fetch_historical',
    'fetch_return_periods',
    'fit_return_periods',
    'glofas_cell_center',
    'load_snap_index',
    'resolve_reaches',
    'thresholds_from_return_periods',
]

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:  # noqa: ANN401 - PEP 562 lazy hook
        """Lazily resolve public MaaS exports on first attribute access."""
        module_name = _SYMBOL_TO_MODULE.get(name)
        if module_name is None:
            raise AttributeError(
                f'module {__name__!r} has no attribute {name!r}'
            )
        module = importlib.import_module(f'{__name__}.{module_name}')
        value = getattr(module, name)
        globals()[name] = value
        return value


def __dir__() -> list[str]:
    """Return lazily available exports alongside module attributes."""
    return sorted({*globals(), *__all__})
