# Copyright 2025 Google LLC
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

"""Catchment Delineation Package.

Scientific watershed delineation and hydrography package supporting:

- Multi-DEM 90m D8 flow-direction rasters (HydroSHEDS 90m and MERIT-Hydro 90m
  up to 90°N) with seamless cross-tile boundary routing.
- Vector river network querying and pour-point snapping (RiverATLAS v1.0
  CC-BY-4.0, HydroRIVERS v1.0, and MERIT-Basins).
- Official unit-catchment ridgeline and exact pour-point delineation
  (HydroBASINS Level 12 and MERIT-Basins).
- Hybrid vector-guided + 90m D8 raster delineation.
- 3-arc-second and global overview elevation sampling.
"""

from __future__ import annotations

import importlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openhydronet.multimet.catchment_delineation.config import (
        DEM_MAX_LAT,
        DEM_MAX_LON,
        DEM_MIN_LAT,
        DEM_MIN_LON,
        INFLOW_MAP,
        RES_DEG,
        TILE_CELLS,
        TILE_DEG,
    )
    from openhydronet.multimet.catchment_delineation.datasets import (
        DEM_ALIASES,
        DEM_DATASETS,
        HYDROSHEDS_90M,
        MERIT_HYDRO_90M,
        DemDataset,
        resolve_dem_dataset,
    )
    from openhydronet.multimet.catchment_delineation.delineator import (
        CatchmentAreaMismatchError,
        CatchmentCoverageError,
        DemDelineator,
        build_missing_feature,
        get_c_bfs_lib,
    )
    from openhydronet.multimet.catchment_delineation.elevation import (
        ElevationTiles,
        GlobalElevationGrid,
    )
    from openhydronet.multimet.catchment_delineation.gcs import (
        download_tile_from_gcs,
        precache_tiles_for_coords,
    )
    from openhydronet.multimet.catchment_delineation.hybrid import (
        delineate_hybrid,
    )
    from openhydronet.multimet.catchment_delineation.hydrography import (
        HYDRORIVERS_FILENAME,
        PARQUET_VECTOR_SUFFIXES,
        RIVERATLAS_FILENAMES,
        RIVERATLAS_NESTED_GLOBS,
        RIVERATLAS_PREFERRED_NAMES,
        RIVERATLAS_REGIONAL_GLOBS,
        SUPPORTED_VECTOR_FILE_SUFFIXES,
        BaseUnitCatchmentLayer,
        HydroBasinsLayer,
        MeritBasinsLayer,
        Partition,
        Reach,
        ReachSnap,
        RiverNetwork,
        RiverSnapError,
        UnitCatchment,
        UnitCatchmentLayer,
        extract_parquet_geom_col,
        is_readable_vector_source,
        list_river_layers,
    )
    from openhydronet.multimet.catchment_delineation.merit import (
        MERIT_HYDRO_EE_ASSET,
        CredentialsProtocol,
        download_merit_d8_tile,
        fetch_merit_d8_half_tile,
    )
    from openhydronet.multimet.catchment_delineation.tiles import (
        filename_to_tile_key,
        get_required_tiles_for_bbox,
        is_coord_in_coverage,
        is_tile_available,
        is_tile_in_coverage,
        latlon_to_tile_key,
        list_available_tiles,
        tile_key_to_filename,
    )
    from openhydronet.multimet.catchment_delineation.vector_delineator import (
        UnitCatchmentDelineator,
        VectorCatchment,
        clip_unit_catchment_to_pour_point,
    )

_MODULE_EXPORTS: MappingProxyType[str, tuple[str, ...]] = MappingProxyType(
    {
        'config': (
            'DEM_MAX_LAT',
            'DEM_MAX_LON',
            'DEM_MIN_LAT',
            'DEM_MIN_LON',
            'INFLOW_MAP',
            'RES_DEG',
            'TILE_CELLS',
            'TILE_DEG',
        ),
        'datasets': (
            'DEM_ALIASES',
            'DEM_DATASETS',
            'HYDROSHEDS_90M',
            'MERIT_HYDRO_90M',
            'DemDataset',
            'resolve_dem_dataset',
        ),
        'delineator': (
            'CatchmentAreaMismatchError',
            'CatchmentCoverageError',
            'DemDelineator',
            'build_missing_feature',
            'get_c_bfs_lib',
        ),
        'elevation': (
            'ElevationTiles',
            'GlobalElevationGrid',
        ),
        'gcs': (
            'download_tile_from_gcs',
            'precache_tiles_for_coords',
        ),
        'hybrid': ('delineate_hybrid',),
        'hydrography': (
            'HYDRORIVERS_FILENAME',
            'PARQUET_VECTOR_SUFFIXES',
            'RIVERATLAS_FILENAMES',
            'RIVERATLAS_NESTED_GLOBS',
            'RIVERATLAS_PREFERRED_NAMES',
            'RIVERATLAS_REGIONAL_GLOBS',
            'SUPPORTED_VECTOR_FILE_SUFFIXES',
            'BaseUnitCatchmentLayer',
            'HydroBasinsLayer',
            'MeritBasinsLayer',
            'Partition',
            'Reach',
            'ReachSnap',
            'RiverNetwork',
            'RiverSnapError',
            'UnitCatchment',
            'UnitCatchmentLayer',
            'extract_parquet_geom_col',
            'is_readable_vector_source',
            'list_river_layers',
        ),
        'merit': (
            'MERIT_HYDRO_EE_ASSET',
            'CredentialsProtocol',
            'download_merit_d8_tile',
            'fetch_merit_d8_half_tile',
        ),
        'tiles': (
            'filename_to_tile_key',
            'get_required_tiles_for_bbox',
            'is_coord_in_coverage',
            'is_tile_available',
            'is_tile_in_coverage',
            'latlon_to_tile_key',
            'list_available_tiles',
            'tile_key_to_filename',
        ),
        'vector_delineator': (
            'UnitCatchmentDelineator',
            'VectorCatchment',
            'clip_unit_catchment_to_pour_point',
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
    'DEM_ALIASES',
    'DEM_DATASETS',
    'DEM_MAX_LAT',
    'DEM_MAX_LON',
    'DEM_MIN_LAT',
    'DEM_MIN_LON',
    'HYDRORIVERS_FILENAME',
    'HYDROSHEDS_90M',
    'INFLOW_MAP',
    'MERIT_HYDRO_90M',
    'MERIT_HYDRO_EE_ASSET',
    'PARQUET_VECTOR_SUFFIXES',
    'RES_DEG',
    'RIVERATLAS_FILENAMES',
    'RIVERATLAS_NESTED_GLOBS',
    'RIVERATLAS_PREFERRED_NAMES',
    'RIVERATLAS_REGIONAL_GLOBS',
    'SUPPORTED_VECTOR_FILE_SUFFIXES',
    'TILE_CELLS',
    'TILE_DEG',
    'BaseUnitCatchmentLayer',
    'CatchmentAreaMismatchError',
    'CatchmentCoverageError',
    'CredentialsProtocol',
    'DemDataset',
    'DemDelineator',
    'ElevationTiles',
    'GlobalElevationGrid',
    'HydroBasinsLayer',
    'MeritBasinsLayer',
    'Partition',
    'Reach',
    'ReachSnap',
    'RiverNetwork',
    'RiverSnapError',
    'UnitCatchment',
    'UnitCatchmentDelineator',
    'UnitCatchmentLayer',
    'VectorCatchment',
    'build_missing_feature',
    'clip_unit_catchment_to_pour_point',
    'delineate_hybrid',
    'download_merit_d8_tile',
    'download_tile_from_gcs',
    'extract_parquet_geom_col',
    'fetch_merit_d8_half_tile',
    'filename_to_tile_key',
    'get_c_bfs_lib',
    'get_required_tiles_for_bbox',
    'is_coord_in_coverage',
    'is_readable_vector_source',
    'is_tile_available',
    'is_tile_in_coverage',
    'latlon_to_tile_key',
    'list_available_tiles',
    'list_river_layers',
    'precache_tiles_for_coords',
    'resolve_dem_dataset',
    'tile_key_to_filename',
]


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:  # noqa: ANN401
        """Lazily resolve package exports on first attribute access."""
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
