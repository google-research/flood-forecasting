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

"""MultiMet data workflows for static and dynamic watershed data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openhydronet.multimet.static_extractor import (
        ERA5ClimateLoader,
        ERA5GriddedExtractor,
        StaticAttributesExtractor,
        compute_caravan_climate_metrics,
    )

_STATIC_EXTRACTOR_EXPORTS = frozenset(
    {
        'ERA5ClimateLoader',
        'ERA5GriddedExtractor',
        'StaticAttributesExtractor',
        'compute_caravan_climate_metrics',
    }
)

__all__ = [
    'ERA5ClimateLoader',
    'ERA5GriddedExtractor',
    'StaticAttributesExtractor',
    'compute_caravan_climate_metrics',
]


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:  # noqa: ANN401 - PEP 562 lazy hook
        """Lazily resolve static_extractor exports on first attribute access."""
        if name in _STATIC_EXTRACTOR_EXPORTS:
            from openhydronet.multimet import static_extractor  # noqa: PLC0415

            value = getattr(static_extractor, name)
            globals()[name] = value
            return value
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__() -> list[str]:
    """Return sorted list of module and lazy-exported attributes."""
    return sorted({*globals(), *__all__})
