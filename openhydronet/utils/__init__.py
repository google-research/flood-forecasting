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
"""Shared utility helpers for OpenHydroNet."""

from __future__ import annotations

from openhydronet.utils.file_paths import (
    ATTRIBUTES_ZARR_NAME,
    SCALER_ZARR_NAME,
    STREAMFLOW_ZARR_NAME,
    TIMESERIES_ZARR_NAME,
    WINDOWS_RESERVED_NAMES,
    atomic_replace_file,
    atomic_write_json,
    atomic_write_path,
    dumps_strict_json,
    ensure_private_cache_dir,
    get_cache_root,
    is_dangerous_root,
    is_gcs_uri,
    is_link_or_junction,
    is_zarr_dir,
    normalize_gcs_uri,
    sanitize_json_value,
    validate_safe_path_segment,
)

__all__ = [
    'ATTRIBUTES_ZARR_NAME',
    'SCALER_ZARR_NAME',
    'STREAMFLOW_ZARR_NAME',
    'TIMESERIES_ZARR_NAME',
    'WINDOWS_RESERVED_NAMES',
    'atomic_replace_file',
    'atomic_write_json',
    'atomic_write_path',
    'dumps_strict_json',
    'ensure_private_cache_dir',
    'get_cache_root',
    'is_dangerous_root',
    'is_gcs_uri',
    'is_link_or_junction',
    'is_zarr_dir',
    'normalize_gcs_uri',
    'sanitize_json_value',
    'validate_safe_path_segment',
]
