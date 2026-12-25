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
"""OpenHydroNet Interactive Web Platform local backend package.

This package powers the repository-only local web platform backend and is
intentionally excluded from PyPI wheels and source distributions. Install it
from a source checkout via ``pip install -e ".[frontend]"``.

Core modules:
    config: Workspace directory layout, dataset registries, and explicit
        opt-in GCS archive URI hints.
    delineator: Interactive catchment delineation workflows.
    dem_tile_server: Local DEM tile rendering and serving helpers.
    jobs: Bounded background thread-pool job queue and cooperative
        cancellation.
    notifier: Sanitized SMTP email notification formatting and delivery.
    profile_manager: User profile persistence and local Zarr/GeoJSON metadata
        management.
    river_indexer: Spatial river network indexing and pour-point snapping.
    static_attributes: Basin static attribute extraction workflows.
"""
