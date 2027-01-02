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

"""OpenHydroNet gridded precipitation archive builders.

Contains the ETL pipelines that assemble the unified, analysis-ready daily
gridded precipitation archives for OpenHydroNet MultiMet:

* :mod:`openhydronet.multimet.gridded_archive_builders.build_cpc_archive` -
  NOAA CPC Global Unified daily gauge-based precipitation (0.5 degree, 1979 to
  present).
* :mod:`openhydronet.multimet.gridded_archive_builders.build_imerg_archive` -
  NASA GPM IMERG Early V07 daily precipitation (0.1 degree, 2000 to present).
"""

from __future__ import annotations

import importlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openhydronet.multimet.gridded_archive_builders import (
        build_cpc_archive,
        build_imerg_archive,
    )

_SUBMODULES: MappingProxyType[str, str] = MappingProxyType(
    {
        'build_cpc_archive': 'build_cpc_archive',
        'build_imerg_archive': 'build_imerg_archive',
    }
)

__all__ = [
    'build_cpc_archive',
    'build_imerg_archive',
]


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:  # noqa: ANN401 - untyped modules
        """Lazily import archive builder submodules on first access."""
        module_name = _SUBMODULES.get(name)
        if module_name is None:
            msg = f'module {__name__!r} has no attribute {name!r}'
            raise AttributeError(msg)
        value = importlib.import_module(f'{__name__}.{module_name}')
        globals()[name] = value
        return value


def __dir__() -> list[str]:
    """Return lazily available submodules alongside module attributes."""
    return sorted({*globals(), *__all__})
