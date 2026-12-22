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

"""Shared fixtures for the openhydronet.multimet test suite."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from openhydronet.multimet.utils.geometry import load_basin_geometries

if TYPE_CHECKING:
    import geopandas as gpd

_CANARY_FLAG = '--run-canary'


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the opt-in flag for live upstream canaries."""
    parser.addoption(
        _CANARY_FLAG,
        action='store_true',
        default=False,
        help='Run canaries against live third-party feeds. Requires network.',
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip canary tests unless they were explicitly requested."""
    if config.getoption(_CANARY_FLAG):
        return

    skip_canary = pytest.mark.skip(
        reason=f'live upstream canary; pass {_CANARY_FLAG} to run'
    )
    for item in items:
        if 'canary' in item.keywords:
            item.add_marker(skip_canary)


@pytest.fixture
def us_basins_geojson_path() -> Path:
    """Return path to the bundled 5-basin US GeoJSON test fixture."""
    path = (
        Path(__file__).parent
        / 'test_data'
        / 'shapefiles'
        / 'us'
        / 'us_basin_shapes.geojson'
    )
    assert path.exists(), f'Missing test geojson at {path}'
    return path


@pytest.fixture
def us_basins_gdf(us_basins_geojson_path: Path) -> gpd.GeoDataFrame:
    """Return the loaded 5-basin US GeoDataFrame fixture."""
    return load_basin_geometries(us_basins_geojson_path)
