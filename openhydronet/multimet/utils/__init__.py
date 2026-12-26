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

"""Shared utilities for MultiMet extraction and archive building."""

from __future__ import annotations

import importlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openhydronet.multimet.utils.climate import (
        calculate_fao_pm_pet,
        calculate_knoben_moisture_and_seasonality,
        compute_caravan_climate_metrics,
        compute_caravan_climate_metrics_2d,
        depth_to_mm,
        normalize_era5_pet_sign,
        pressure_to_kpa,
        temp_to_celsius,
    )
    from openhydronet.multimet.utils.cpc import (
        CPC_LATS,
        CPC_LONS,
        CPC_VARIABLE,
        EXPECTED_PSL_LATS,
        EXPECTED_PSL_LONS,
        NOAA_PSL_URL_TEMPLATE,
        ensure_psl_cpc_netcdf,
        is_cached_cpc_netcdf_usable,
        process_cpc_netcdf_to_dataset,
        validate_psl_cpc_dataset,
    )
    from openhydronet.multimet.utils.earthdata import (
        DEFAULT_GESDISC_URL,
        EXPECTED_HHR_START_TOKENS,
        IMERG_DAILY_SHORT_NAME,
        IMERG_HHR_SHORT_NAME,
        IMERG_LATS,
        IMERG_LONS,
        IMERG_VARIABLE,
        LAT_COUNT,
        LON_COUNT,
        MIN_IMERG_BYTES,
        NETCDF_LOCK,
        NETCDF_MAGIC_HEADERS,
        accumulate_imerg_h5_day,
        download_daily_imerg,
        has_valid_imerg_header,
        has_valid_netcdf_header,
        parse_imerg_netcdf_to_grid,
    )
    from openhydronet.multimet.utils.gcs import (
        auto_detect_gcp_project,
        configure_gcp_project,
        download_directory_from_gcs,
        download_file_from_gcs,
        download_hydroatlas_from_gcs,
        gcs_path_exists,
        is_gcs_path,
        make_gcs_filesystem,
        normalize_gcs_path,
        read_bytes_from_gcs,
        split_local_or_gcs,
        strip_gcs_prefix,
        sync_gcs_directory,
        upload_file_to_gcs,
        upload_to_gcs,
        validate_gcs_uri,
    )
    from openhydronet.multimet.utils.geometry import (
        SUPPORTED_GEOMETRY_EXTENSIONS,
        extract_polygonal,
        find_all_dataset_dirs,
        find_vector_file_in_dir,
        geodesic_area_km2,
        get_bounding_box,
        load_basin_geometries,
    )
    from openhydronet.multimet.utils.http import (
        DEFAULT_CMR_GRANULES_URL,
        DEFAULT_MAX_CMR_RESPONSE_BYTES,
        EarthdataSession,
        check_http_url_exists,
        download_http_file,
        get_earthdata_credentials_from_netrc,
        query_cmr_granules,
    )
    from openhydronet.multimet.utils.spatial import (
        BoundingBox,
        bboxes_intersect,
        coerce_bounding_box,
        find_lat_lon_dims,
        slice_coordinates_by_bounds,
        slice_dataset_by_bounds,
    )
    from openhydronet.multimet.utils.storage import (
        cleanup_created_paths,
        decode_basin_id,
        decode_zarr_time_index,
        get_zarr_mapper,
        inspect_zarr_store,
        is_dangerous_root,
        is_remote_target,
        managed_cache_dir,
        normalize_utc_date,
        open_zarr_store,
        parse_cf_time_coordinate,
        plan_archive_resume,
        positive_int,
        remove_created_cache_files,
        resolve_zarr_target,
        write_dataset_batch_in_place,
        write_dataset_batch_to_zarr,
    )
    from openhydronet.multimet.utils.zonal import (
        MIN_VALID_COVERAGE_FRACTION,
        ZonalWeightCalculator,
        ZonalWeightMatrix,
        weighted_mean_valid,
        weighted_mean_valid_with_coverage,
    )

_MODULE_EXPORTS: MappingProxyType[str, tuple[str, ...]] = MappingProxyType(
    {
        'climate': (
            'calculate_fao_pm_pet',
            'calculate_knoben_moisture_and_seasonality',
            'compute_caravan_climate_metrics',
            'compute_caravan_climate_metrics_2d',
            'depth_to_mm',
            'normalize_era5_pet_sign',
            'pressure_to_kpa',
            'temp_to_celsius',
        ),
        'cpc': (
            'CPC_LATS',
            'CPC_LONS',
            'CPC_VARIABLE',
            'EXPECTED_PSL_LATS',
            'EXPECTED_PSL_LONS',
            'NOAA_PSL_URL_TEMPLATE',
            'ensure_psl_cpc_netcdf',
            'is_cached_cpc_netcdf_usable',
            'process_cpc_netcdf_to_dataset',
            'validate_psl_cpc_dataset',
        ),
        'earthdata': (
            'DEFAULT_GESDISC_URL',
            'EXPECTED_HHR_START_TOKENS',
            'IMERG_DAILY_SHORT_NAME',
            'IMERG_HHR_SHORT_NAME',
            'IMERG_LATS',
            'IMERG_LONS',
            'IMERG_VARIABLE',
            'LAT_COUNT',
            'LON_COUNT',
            'MIN_IMERG_BYTES',
            'NETCDF_LOCK',
            'NETCDF_MAGIC_HEADERS',
            'accumulate_imerg_h5_day',
            'download_daily_imerg',
            'has_valid_imerg_header',
            'has_valid_netcdf_header',
            'parse_imerg_netcdf_to_grid',
        ),
        'gcs': (
            'auto_detect_gcp_project',
            'configure_gcp_project',
            'download_directory_from_gcs',
            'download_file_from_gcs',
            'download_hydroatlas_from_gcs',
            'gcs_path_exists',
            'is_gcs_path',
            'make_gcs_filesystem',
            'normalize_gcs_path',
            'read_bytes_from_gcs',
            'split_local_or_gcs',
            'strip_gcs_prefix',
            'sync_gcs_directory',
            'upload_file_to_gcs',
            'upload_to_gcs',
            'validate_gcs_uri',
        ),
        'geometry': (
            'SUPPORTED_GEOMETRY_EXTENSIONS',
            'extract_polygonal',
            'find_all_dataset_dirs',
            'find_vector_file_in_dir',
            'geodesic_area_km2',
            'get_bounding_box',
            'load_basin_geometries',
        ),
        'http': (
            'DEFAULT_CMR_GRANULES_URL',
            'DEFAULT_MAX_CMR_RESPONSE_BYTES',
            'EarthdataSession',
            'check_http_url_exists',
            'download_http_file',
            'get_earthdata_credentials_from_netrc',
            'query_cmr_granules',
        ),
        'spatial': (
            'BoundingBox',
            'bboxes_intersect',
            'coerce_bounding_box',
            'find_lat_lon_dims',
            'slice_coordinates_by_bounds',
            'slice_dataset_by_bounds',
        ),
        'storage': (
            'cleanup_created_paths',
            'decode_basin_id',
            'decode_zarr_time_index',
            'get_zarr_mapper',
            'inspect_zarr_store',
            'is_dangerous_root',
            'is_remote_target',
            'managed_cache_dir',
            'normalize_utc_date',
            'open_zarr_store',
            'parse_cf_time_coordinate',
            'plan_archive_resume',
            'positive_int',
            'remove_created_cache_files',
            'resolve_zarr_target',
            'write_dataset_batch_in_place',
            'write_dataset_batch_to_zarr',
        ),
        'zonal': (
            'MIN_VALID_COVERAGE_FRACTION',
            'ZonalWeightCalculator',
            'ZonalWeightMatrix',
            'weighted_mean_valid',
            'weighted_mean_valid_with_coverage',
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
    'CPC_LATS',
    'CPC_LONS',
    'CPC_VARIABLE',
    'DEFAULT_CMR_GRANULES_URL',
    'DEFAULT_GESDISC_URL',
    'DEFAULT_MAX_CMR_RESPONSE_BYTES',
    'EXPECTED_HHR_START_TOKENS',
    'EXPECTED_PSL_LATS',
    'EXPECTED_PSL_LONS',
    'IMERG_DAILY_SHORT_NAME',
    'IMERG_HHR_SHORT_NAME',
    'IMERG_LATS',
    'IMERG_LONS',
    'IMERG_VARIABLE',
    'LAT_COUNT',
    'LON_COUNT',
    'MIN_IMERG_BYTES',
    'MIN_VALID_COVERAGE_FRACTION',
    'NETCDF_LOCK',
    'NETCDF_MAGIC_HEADERS',
    'NOAA_PSL_URL_TEMPLATE',
    'SUPPORTED_GEOMETRY_EXTENSIONS',
    'BoundingBox',
    'EarthdataSession',
    'ZonalWeightCalculator',
    'ZonalWeightMatrix',
    'accumulate_imerg_h5_day',
    'auto_detect_gcp_project',
    'bboxes_intersect',
    'calculate_fao_pm_pet',
    'calculate_knoben_moisture_and_seasonality',
    'check_http_url_exists',
    'cleanup_created_paths',
    'coerce_bounding_box',
    'compute_caravan_climate_metrics',
    'compute_caravan_climate_metrics_2d',
    'configure_gcp_project',
    'decode_basin_id',
    'decode_zarr_time_index',
    'depth_to_mm',
    'download_daily_imerg',
    'download_directory_from_gcs',
    'download_file_from_gcs',
    'download_http_file',
    'download_hydroatlas_from_gcs',
    'ensure_psl_cpc_netcdf',
    'extract_polygonal',
    'find_all_dataset_dirs',
    'find_lat_lon_dims',
    'find_vector_file_in_dir',
    'gcs_path_exists',
    'geodesic_area_km2',
    'get_bounding_box',
    'get_earthdata_credentials_from_netrc',
    'get_zarr_mapper',
    'has_valid_imerg_header',
    'has_valid_netcdf_header',
    'inspect_zarr_store',
    'is_cached_cpc_netcdf_usable',
    'is_dangerous_root',
    'is_gcs_path',
    'is_remote_target',
    'load_basin_geometries',
    'make_gcs_filesystem',
    'managed_cache_dir',
    'normalize_era5_pet_sign',
    'normalize_gcs_path',
    'normalize_utc_date',
    'open_zarr_store',
    'parse_cf_time_coordinate',
    'parse_imerg_netcdf_to_grid',
    'plan_archive_resume',
    'positive_int',
    'pressure_to_kpa',
    'process_cpc_netcdf_to_dataset',
    'query_cmr_granules',
    'read_bytes_from_gcs',
    'remove_created_cache_files',
    'resolve_zarr_target',
    'slice_coordinates_by_bounds',
    'slice_dataset_by_bounds',
    'split_local_or_gcs',
    'strip_gcs_prefix',
    'sync_gcs_directory',
    'temp_to_celsius',
    'upload_file_to_gcs',
    'upload_to_gcs',
    'validate_gcs_uri',
    'validate_psl_cpc_dataset',
    'weighted_mean_valid',
    'weighted_mean_valid_with_coverage',
    'write_dataset_batch_in_place',
    'write_dataset_batch_to_zarr',
]


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:  # noqa: ANN401
        """Lazily resolve utility exports on first attribute access."""
        module_name = _SYMBOL_TO_MODULE.get(name)
        if module_name is None:
            msg = f'module {__name__!r} has no attribute {name!r}'
            raise AttributeError(msg)
        module = importlib.import_module(f'{__name__}.{module_name}')
        value = getattr(module, name)
        globals()[name] = value
        return value


def __dir__() -> list[str]:
    """Return lazily available exports alongside module attributes."""
    return sorted({*globals(), *__all__})
