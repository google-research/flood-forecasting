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
"""Configuration module for the OpenHydroNet Interactive Web Platform."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyproj.datadir

from openhydronet.multimet.catchment_delineation import (
    HYDRORIVERS_FILENAME,
    RIVERATLAS_FILENAMES,
    RIVERATLAS_NESTED_GLOBS,
    RIVERATLAS_REGIONAL_GLOBS,
    is_readable_vector_source,
)
from openhydronet.multimet.catchment_delineation.datasets import (
    resolve_dem_dataset,
)
from openhydronet.multimet.utils.public_uri_hints import (
    PUBLIC_ARCHIVE_URI_HINTS,
    PUBLIC_ERA5_CLIMATE_URI,
    PUBLIC_ERA5_LAND_ZARR_URI,
    PUBLIC_HYDROATLAS_URI,
)
from openhydronet.utils.file_paths import get_cache_root
from openhydronet.utils.safety import validate_safe_directory

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence


def _env_uri(env_var: str) -> str | None:
    """Return a stripped non-empty URI from ``env_var``, or ``None``."""
    return os.environ.get(env_var, '').strip() or None


# ---------------------------------------------------------------------------
# Repository, External API & Explicit Opt-In Archive Constants
# ---------------------------------------------------------------------------
GITHUB_REPO_URL = 'https://github.com/google-research/flood-forecasting'
GITHUB_FLOODHUB_CONFIG_URL = (
    f'{GITHUB_REPO_URL}/blob/main/example-configs/floodhub-settings-config.yml'
)
FLOODHUB_BASE_URL = 'https://floodforecasting.googleapis.com/v1'
GLOFAS_BASE_URL = 'https://flood-api.open-meteo.com/v1/flood'
GLOFAS_OWS_URL = 'https://globalfloods-ows.ecmwf.int/glofas-ows/ows.py'
GEOGLOWS_ARCGIS_LIVEFEEDS_URL = (
    'https://livefeeds3.arcgis.com/arcgis/rest/services/'
    'GEOGLOWS/GlobalWaterModel_Medium/MapServer/0/query'
)
RAINVIEWER_MAPS_URL = 'https://api.rainviewer.com/public/weather-maps.json'

# Explicit opt-in GCS URIs (default None; never fall back silently to public
# buckets). Use ``format_gcs_uri_config_hint()`` or
# ``openhydronet.multimet.utils.public_uri_hints`` for hosted archive examples.
_GCS_URI_HINT_SPECS: dict[str, tuple[str, str | None]] = {
    'HYDROATLAS': ('OPENHYDRONET_HYDROATLAS_GCS_URI', PUBLIC_HYDROATLAS_URI),
    'ERA5_CLIMATE': (
        'OPENHYDRONET_ERA5_CLIMATE_GCS_URI',
        PUBLIC_ERA5_CLIMATE_URI,
    ),
    'ERA5_LAND': ('OPENHYDRONET_ERA5_ARCHIVE_URI', PUBLIC_ERA5_LAND_ZARR_URI),
    'CPC': ('OPENHYDRONET_CPC_ARCHIVE_URI', PUBLIC_ARCHIVE_URI_HINTS['CPC']),
    'IMERG': (
        'OPENHYDRONET_IMERG_ARCHIVE_URI',
        PUBLIC_ARCHIVE_URI_HINTS['IMERG'],
    ),
    # Staged pending ECMWF redistribution clearance; 0.25-deg CC-BY-4.0
    # available via open_data/wb2.
    'HRES': (
        'OPENHYDRONET_HRES_ARCHIVE_URI',
        PUBLIC_ARCHIVE_URI_HINTS['HRES'],
    ),
}

DEFAULT_GCS_HYDROATLAS_URI = _env_uri(_GCS_URI_HINT_SPECS['HYDROATLAS'][0])
DEFAULT_GCS_ERA5_CLIMATE_URI = _env_uri(_GCS_URI_HINT_SPECS['ERA5_CLIMATE'][0])
DEFAULT_GCS_CPC_ARCHIVE_URI = _env_uri(_GCS_URI_HINT_SPECS['CPC'][0])
DEFAULT_GCS_IMERG_ARCHIVE_URI = _env_uri(_GCS_URI_HINT_SPECS['IMERG'][0])
DEFAULT_GCS_HRES_ARCHIVE_URI = _env_uri(_GCS_URI_HINT_SPECS['HRES'][0])
DEFAULT_GCS_GRIDDED_ERA5_URI = _env_uri(_GCS_URI_HINT_SPECS['ERA5_LAND'][0])


def format_gcs_uri_config_hint(dataset_key: str) -> str:
    """Return missing-config guidance referencing public URI hints."""
    normalized = dataset_key.strip().upper().replace('-', '_')
    spec = _GCS_URI_HINT_SPECS.get(normalized)
    if spec is None:
        return 'Set the corresponding OPENHYDRONET_*_URI env var explicitly.'
    env_var, example_uri = spec
    if example_uri:
        if normalized == 'HRES':
            return (
                f'Set {env_var} explicitly (e.g. {example_uri}; '
                'staged pending ECMWF redistribution clearance; '
                '0.25-deg CC-BY-4.0 available via open_data/wb2).'
            )
        return f'Set {env_var} explicitly (e.g. {example_uri}).'
    return f'Set {env_var} explicitly to your archive URI.'


BASIN_ATLAS_GDB_NAME = 'BasinATLAS_v10.gdb'
HYDRO_ATLAS_LEV12_PARQUET_NAME = 'hydro_atlas_lev12.parquet'
HYDRORIVERS_SHP_NAME = HYDRORIVERS_FILENAME
HISTORICAL_MASTER_ZARR_NAME = 'historical_training_master.zarr'
FORECAST_LATEST_ZARR_NAME = 'forecast_latest.zarr'
STREAMFLOW_REALTIME_ZARR_NAME = 'streamflow_realtime.zarr'

FLOOD_FORECASTING_REPO_DIR_ENV = 'FLOOD_FORECASTING_REPO_DIR'
OPENHYDRONET_DATA_DIR_ENV = 'OPENHYDRONET_DATA_DIR'
OPENHYDRONET_PROFILES_DIR_ENV = 'OPENHYDRONET_PROFILES_DIR'
OPENHYDRONET_WEATHER_DATA_DIR_ENV = 'OPENHYDRONET_WEATHER_DATA_DIR'
OPENHYDRONET_WEATHER_PREWARM_FRAMES_ENV = 'OPENHYDRONET_WEATHER_PREWARM_FRAMES'

# ---------------------------------------------------------------------------
# Cache & Workspace Directories
# ---------------------------------------------------------------------------
OPENHYDRONET_CACHE_ROOT = get_cache_root()
OPENHYDRONET_DATA_CACHE_DIR = OPENHYDRONET_CACHE_ROOT / 'data'
OPENHYDRONET_WEATHER_CACHE_DIR = OPENHYDRONET_CACHE_ROOT / 'weather'
OPENHYDRONET_HYDROATLAS_CACHE_DIR = OPENHYDRONET_DATA_CACHE_DIR / 'hydroatlas'
OPENHYDRONET_ERA5_CLIMATE_CACHE_DIR = (
    OPENHYDRONET_DATA_CACHE_DIR / 'era5_climate'
)
OPENHYDRONET_HYDROSHEDS_DEM_CACHE_DIR = (
    OPENHYDRONET_DATA_CACHE_DIR / 'hydrosheds_dem' / 'tiles_5deg'
)
OPENHYDRONET_HYDROSHEDS_DIR_CACHE_DIR = (
    OPENHYDRONET_DATA_CACHE_DIR / 'hydrosheds_dir' / 'tiles_5deg'
)
OPENHYDRONET_MERIT_DEM_CACHE_DIR = (
    OPENHYDRONET_DATA_CACHE_DIR / 'merit_dem' / 'tiles_5deg'
)
OPENHYDRONET_MERIT_DIR_CACHE_DIR = (
    OPENHYDRONET_DATA_CACHE_DIR / 'merit_hydro_dir' / 'tiles_5deg'
)
OPENHYDRONET_RIVERATLAS_CACHE_DIR = OPENHYDRONET_DATA_CACHE_DIR / 'riveratlas'
OPENHYDRONET_HYDRORIVERS_SHP_CACHE_PATH = (
    OPENHYDRONET_DATA_CACHE_DIR / 'HydroRIVERS_v10_shp' / HYDRORIVERS_SHP_NAME
)
OPENHYDRONET_HYDROBASINS_CACHE_DIR = OPENHYDRONET_DATA_CACHE_DIR / 'hydrobasins'
OPENHYDRONET_MERIT_BASINS_CACHE_DIR = (
    OPENHYDRONET_DATA_CACHE_DIR / 'merit_basins'
)
FLOODHUB_API_KEY_FILE = OPENHYDRONET_CACHE_ROOT / 'floodhub_api_key'

BASE_DIR = Path(__file__).resolve().parent
_env_repo_dir = os.environ.get(FLOOD_FORECASTING_REPO_DIR_ENV, '').strip()
FLOOD_FORECASTING_REPO_DIR = (
    Path(_env_repo_dir) if _env_repo_dir else BASE_DIR.parent
)

_env_data_dir = os.environ.get(OPENHYDRONET_DATA_DIR_ENV, '').strip()
_env_test_tmpdir = os.environ.get('TEST_TMPDIR', '').strip()
if _env_data_dir:
    DATA_DIR = Path(_env_data_dir)
elif _env_test_tmpdir:
    DATA_DIR = Path(_env_test_tmpdir) / 'data'
else:
    DATA_DIR = BASE_DIR / 'data'

SHARED_DIR = DATA_DIR / 'shared'
SHARED_DEMS_DIR = SHARED_DIR / 'dems'
SHARED_HYDROATLAS_DIR = SHARED_DIR / 'hydroatlas'
SHARED_HYDRORIVERS_DIR = SHARED_DIR / 'hydrorivers'
SHARED_HYDROFABRICS_DIR = SHARED_DIR / 'hydrofabrics'
SHARED_GRIDDED_ARCHIVES_DIR = SHARED_DIR / 'gridded_archives'
SHARED_WEATHER_TILES_CACHE_DIR = SHARED_DIR / 'weather_tiles_cache'
SHARED_MODELS_DIR = SHARED_DIR / 'models'
SHARED_MAAS_CACHE_DIR = SHARED_DIR / 'maas_cache'

USERS_DIR = DATA_DIR / 'users'
PROFILES_DIR = DATA_DIR / 'profiles'
POLYGONS_DIR = DATA_DIR / 'polygons'
ATTRIBUTES_DIR = DATA_DIR / 'attributes'
HISTORICAL_DIR = DATA_DIR / 'historical'
FORECAST_DIR = DATA_DIR / 'forecast'
REALTIME_DIR = FORECAST_DIR
ARCHIVES_DIR = DATA_DIR / 'archives'

BASE_LAYERS_DIR = DATA_DIR / 'base_layers'
DEM_DIR = BASE_LAYERS_DIR / 'dem'
RIVER_NETWORKS_DIR = BASE_LAYERS_DIR / 'river_networks'
HYDRO_BASINS_DIR = BASE_LAYERS_DIR / 'hydro_basins'
CLIMATOLOGY_DIR = BASE_LAYERS_DIR / 'climatology'

CACHE_DIR = OPENHYDRONET_DATA_CACHE_DIR
STATIC_DIR = BASE_DIR / 'static'

DATA_DIRECTORIES: tuple[Path, ...] = (
    DATA_DIR,
    SHARED_DIR,
    SHARED_DEMS_DIR,
    SHARED_HYDROATLAS_DIR,
    SHARED_HYDRORIVERS_DIR,
    SHARED_HYDROFABRICS_DIR,
    SHARED_GRIDDED_ARCHIVES_DIR,
    SHARED_WEATHER_TILES_CACHE_DIR,
    SHARED_MODELS_DIR,
    SHARED_MAAS_CACHE_DIR,
    USERS_DIR,
    PROFILES_DIR,
    POLYGONS_DIR,
    ATTRIBUTES_DIR,
    HISTORICAL_DIR,
    FORECAST_DIR,
    ARCHIVES_DIR,
    BASE_LAYERS_DIR,
    DEM_DIR,
    RIVER_NETWORKS_DIR,
    HYDRO_BASINS_DIR,
    CLIMATOLOGY_DIR,
    STATIC_DIR,
)

_proj_dir = pyproj.datadir.get_data_dir()
if _proj_dir and Path(_proj_dir).is_dir():
    os.environ.setdefault('PROJ_DATA', _proj_dir)
    os.environ.setdefault('PROJ_LIB', _proj_dir)


def _validate_safe_directory(path: Path) -> None:
    """Reject filesystem roots, temp root, symlinks, and system paths."""
    try:
        validate_safe_directory(path, label='data directory')
    except ValueError as exc:
        msg = str(exc)
        if 'system directory' in msg:
            raise ValueError(
                f'Refusing to create data directory under system path: {path}'
            ) from exc
        if 'dangerous root' in msg or 'protected directory' in msg:
            raise ValueError(
                f'Refusing to create data directory at unsafe root: {path}'
            ) from exc
        raise


def ensure_data_dirs(directories: Iterable[Path] | None = None) -> None:
    """Create local workspace and reference data directories if absent."""
    targets = DATA_DIRECTORIES if directories is None else directories
    for target in targets:
        _validate_safe_directory(target)
        target.mkdir(parents=True, exist_ok=True)


ensure_directories = ensure_data_dirs


def ensure_flood_forecasting_on_sys_path(
    repo_dir: Path | None = None,
) -> bool:
    """Ensure the repository root (and ``src/``) is on ``sys.path``."""
    target_repo = Path(repo_dir or FLOOD_FORECASTING_REPO_DIR)
    if not target_repo.is_dir():
        return False
    for candidate in (target_repo / 'src', target_repo):
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    return True


def extend_multimet_package_path(repo_dir: Path | None = None) -> bool:
    """Ensure the repo root containing ``openhydronet.multimet`` is ready."""
    target_repo = Path(repo_dir or FLOOD_FORECASTING_REPO_DIR)
    if not ensure_flood_forecasting_on_sys_path(repo_dir=target_repo):
        return False
    return any(
        (root / 'openhydronet' / 'multimet').is_dir()
        for root in (target_repo, target_repo / 'src')
    )


# ---------------------------------------------------------------------------
# Hydrography & DEM Dataset Registry
# ---------------------------------------------------------------------------
DEFAULT_HYDRO_DATASET = 'hydroatlas'
DEFAULT_DEM_ID = 'hydrosheds_90m'

HYDRO_DATASETS: dict[str, dict[str, Any]] = {
    'hydroatlas': {
        'id': 'hydroatlas',
        'name': 'HydroATLAS / HydroSHEDS',
        'resolution': '15 arc-second (~500m) / 30 arc-second',
        'dem_id': 'hydrosheds_90m',
        'dem_name': 'HydroSHEDS 90m Conditioned DEM (3 arc-sec)',
        'dem_resolution': '3 arc-second (~90m)',
        'dem_tiles_dir': str(DEM_DIR / 'hydrosheds_90m' / 'tiles_5deg'),
        'river_network_id': 'hydroatlas',
        'river_network_name': 'HydroRIVERS',
        'description': (
            'Global comprehensive hydro-environmental database linking river '
            'networks, sub-basins, and hydro-ecological attributes.'
        ),
        'default_snap_radius_km': 5.0,
        'citation': 'Linke et al. (2019), Scientific Data',
    },
    'merit-hydro': {
        'id': 'merit-hydro',
        'name': 'MERIT Hydro',
        'resolution': '3 arc-second (~90m)',
        'dem_id': 'merit_hydro_90m',
        'dem_name': 'MERIT-Hydro 90m DEM (3 arc-sec)',
        'dem_resolution': '3 arc-second (~90m)',
        'dem_tiles_dir': str(DEM_DIR / 'merit_hydro_90m' / 'tiles_5deg'),
        'river_network_id': 'merit-hydro',
        'river_network_name': 'MERIT-Basins',
        'description': (
            'Multi-Error-Removed Improved-Terrain Hydrography dataset with '
            'high-precision flow direction and river networks.'
        ),
        'default_snap_radius_km': 2.0,
        'citation': 'Yamazaki et al. (2019), Water Resources Research',
    },
}

HYDRO_DATASET_ALIASES: dict[str, str] = {
    'hydroatlas': 'hydroatlas',
    'hydrosheds': 'hydroatlas',
    'hydrosheds_90m': 'hydroatlas',
    'hydrorivers': 'hydroatlas',
    'merit-hydro': 'merit-hydro',
    'merit_hydro': 'merit-hydro',
    'merit_hydro_90m': 'merit-hydro',
    'merit-basins': 'merit-hydro',
    'merit_basins': 'merit-hydro',
}


def resolve_hydro_dataset_id(dataset_or_dem_id: str | None) -> str:
    """Resolve a dataset or DEM alias to a canonical ``HYDRO_DATASETS`` key."""
    if not dataset_or_dem_id:
        return DEFAULT_HYDRO_DATASET
    key = str(dataset_or_dem_id).strip().lower()
    return key if key in HYDRO_DATASETS else HYDRO_DATASET_ALIASES.get(key, key)


DEM_TILE_LOCATIONS: dict[str, tuple[Path, ...]] = {
    'hydrosheds_90m': (
        DEM_DIR / 'hydrosheds_90m' / 'tiles_5deg',
        OPENHYDRONET_HYDROSHEDS_DEM_CACHE_DIR,
        OPENHYDRONET_HYDROSHEDS_DIR_CACHE_DIR,
    ),
    'merit_hydro_90m': (
        DEM_DIR / 'merit_hydro_90m' / 'tiles_5deg',
        OPENHYDRONET_MERIT_DEM_CACHE_DIR,
        OPENHYDRONET_MERIT_DIR_CACHE_DIR,
    ),
}


def _has_shapefiles(directory: Path) -> bool:
    """Return True if ``directory`` holds shapefiles (flat or nested)."""
    if not directory.is_dir():
        return False
    for subdir_name in ('pfaf_level_02', 'pfaf_level_01'):
        subdir = directory / subdir_name
        if subdir.is_dir() and any(subdir.glob('*.shp')):
            return True
    return any(directory.rglob('*.shp'))


def _resolve_path(
    candidates: Sequence[Path],
    *,
    predicate: Callable[[Path], bool],
    default: Path | None = None,
    fallback_to_existing: bool = True,
) -> Path:
    """Return first candidate matching ``predicate``, else optional fallback."""
    for candidate in candidates:
        if predicate(candidate):
            return candidate
    if fallback_to_existing:
        for candidate in candidates:
            if candidate.exists():
                return candidate
    return default if default is not None else candidates[0]


def resolve_dem_tiles_dir(dem_id: str = DEFAULT_DEM_ID) -> Path:
    """Resolve the local directory containing 5x5 degree D8 ``.npy`` tiles."""
    dataset = resolve_dem_dataset(dem_id)
    candidates = DEM_TILE_LOCATIONS.get(dataset.id) or (
        DEM_DIR / dataset.id / 'tiles_5deg',
    )
    return _resolve_path(
        candidates,
        predicate=lambda path: path.is_dir() and any(path.glob('*.npy')),
    )


_RIVERATLAS_ONLY_GLOBS: tuple[str, ...] = (
    *RIVERATLAS_NESTED_GLOBS,
    RIVERATLAS_REGIONAL_GLOBS[0],
)
_HYDRORIVERS_ONLY_GLOBS: tuple[str, ...] = (RIVERATLAS_REGIONAL_GLOBS[1],)


def _is_riveratlas_source(
    path: Path,
    *,
    globs: Sequence[str] = _RIVERATLAS_ONLY_GLOBS,
) -> bool:
    """Return True if `path` is a readable RiverATLAS/HydroRIVERS vector."""
    if is_readable_vector_source(path):
        return True
    if not path.is_dir() or path.suffix.lower() == '.gdb':
        return False
    return any(
        is_readable_vector_source(match)
        for pat in globs
        for match in path.rglob(pat)
    )


def resolve_hydrography_paths() -> dict[str, Path]:
    """Resolve local/cache paths for RiverATLAS, HydroRIVERS, and MERIT."""
    riveratlas_candidates: list[Path] = []
    for root in (
        RIVER_NETWORKS_DIR / 'riveratlas',
        OPENHYDRONET_RIVERATLAS_CACHE_DIR,
        OPENHYDRONET_HYDROATLAS_CACHE_DIR / 'riveratlas',
        OPENHYDRONET_DATA_CACHE_DIR / 'RiverATLAS_v10_shp',
    ):
        riveratlas_candidates.extend(
            root / name for name in RIVERATLAS_FILENAMES
        )
        riveratlas_candidates.append(root)
    hydrorivers_candidates = (
        RIVER_NETWORKS_DIR / 'hydrorivers' / HYDRORIVERS_SHP_NAME,
        OPENHYDRONET_HYDRORIVERS_SHP_CACHE_PATH,
        RIVER_NETWORKS_DIR / 'hydrorivers',
        OPENHYDRONET_HYDRORIVERS_SHP_CACHE_PATH.parent,
    )
    hydrorivers_shp = next(
        (cand for cand in riveratlas_candidates if _is_riveratlas_source(cand)),
        None,
    )
    if hydrorivers_shp is None:
        hydrorivers_shp = _resolve_path(
            hydrorivers_candidates,
            predicate=lambda p: _is_riveratlas_source(
                p, globs=_HYDRORIVERS_ONLY_GLOBS
            ),
            default=OPENHYDRONET_HYDRORIVERS_SHP_CACHE_PATH,
            fallback_to_existing=False,
        )
    hydrobasins_dir = _resolve_path(
        (
            HYDRO_BASINS_DIR / 'hydrobasins_units',
            OPENHYDRONET_HYDROBASINS_CACHE_DIR,
        ),
        predicate=_has_shapefiles,
        default=OPENHYDRONET_HYDROBASINS_CACHE_DIR,
    )
    merit_dir = _resolve_path(
        (
            RIVER_NETWORKS_DIR / 'merit_rivers',
            OPENHYDRONET_MERIT_BASINS_CACHE_DIR,
        ),
        predicate=_has_shapefiles,
        default=OPENHYDRONET_MERIT_BASINS_CACHE_DIR,
    )
    return {
        'hydrorivers_shp': hydrorivers_shp,
        'riveratlas_path': hydrorivers_shp,
        'hydrobasins_dir': hydrobasins_dir,
        'merit_rivers_dir': merit_dir,
        'merit_catchments_dir': merit_dir,
    }


WEATHER_CONFIG: dict[str, dict[str, Any]] = {
    'historical': {
        'source': 'openhydronet',
        'default_variables': ['total_precipitation', '2m_temperature'],
        'default_chunking': {'time': 365, 'lat': 20, 'lon': 20},
    },
    'forecast': {
        'source': 'ecmwf-open-data',
        'model': 'ifs',
        'stream': 'oper',
        'default_variables': ['tp', '2t'],
        'forecast_horizon_hours': 240,
    },
}

__all__ = [
    'ARCHIVES_DIR',
    'ATTRIBUTES_DIR',
    'BASE_DIR',
    'BASE_LAYERS_DIR',
    'BASIN_ATLAS_GDB_NAME',
    'CACHE_DIR',
    'CLIMATOLOGY_DIR',
    'DATA_DIR',
    'DATA_DIRECTORIES',
    'DEFAULT_DEM_ID',
    'DEFAULT_GCS_CPC_ARCHIVE_URI',
    'DEFAULT_GCS_ERA5_CLIMATE_URI',
    'DEFAULT_GCS_GRIDDED_ERA5_URI',
    'DEFAULT_GCS_HRES_ARCHIVE_URI',
    'DEFAULT_GCS_HYDROATLAS_URI',
    'DEFAULT_GCS_IMERG_ARCHIVE_URI',
    'DEFAULT_HYDRO_DATASET',
    'DEM_DIR',
    'DEM_TILE_LOCATIONS',
    'FLOODHUB_API_KEY_FILE',
    'FLOODHUB_BASE_URL',
    'FLOOD_FORECASTING_REPO_DIR',
    'FLOOD_FORECASTING_REPO_DIR_ENV',
    'FORECAST_DIR',
    'FORECAST_LATEST_ZARR_NAME',
    'GEOGLOWS_ARCGIS_LIVEFEEDS_URL',
    'GITHUB_FLOODHUB_CONFIG_URL',
    'GITHUB_REPO_URL',
    'GLOFAS_BASE_URL',
    'GLOFAS_OWS_URL',
    'HISTORICAL_DIR',
    'HISTORICAL_MASTER_ZARR_NAME',
    'HYDRORIVERS_SHP_NAME',
    'HYDRO_ATLAS_LEV12_PARQUET_NAME',
    'HYDRO_BASINS_DIR',
    'HYDRO_DATASETS',
    'HYDRO_DATASET_ALIASES',
    'OPENHYDRONET_CACHE_ROOT',
    'OPENHYDRONET_DATA_CACHE_DIR',
    'OPENHYDRONET_DATA_DIR_ENV',
    'OPENHYDRONET_ERA5_CLIMATE_CACHE_DIR',
    'OPENHYDRONET_HYDROATLAS_CACHE_DIR',
    'OPENHYDRONET_HYDROBASINS_CACHE_DIR',
    'OPENHYDRONET_HYDRORIVERS_SHP_CACHE_PATH',
    'OPENHYDRONET_HYDROSHEDS_DEM_CACHE_DIR',
    'OPENHYDRONET_HYDROSHEDS_DIR_CACHE_DIR',
    'OPENHYDRONET_MERIT_BASINS_CACHE_DIR',
    'OPENHYDRONET_MERIT_DEM_CACHE_DIR',
    'OPENHYDRONET_MERIT_DIR_CACHE_DIR',
    'OPENHYDRONET_PROFILES_DIR_ENV',
    'OPENHYDRONET_RIVERATLAS_CACHE_DIR',
    'OPENHYDRONET_WEATHER_CACHE_DIR',
    'OPENHYDRONET_WEATHER_DATA_DIR_ENV',
    'OPENHYDRONET_WEATHER_PREWARM_FRAMES_ENV',
    'POLYGONS_DIR',
    'PROFILES_DIR',
    'RAINVIEWER_MAPS_URL',
    'REALTIME_DIR',
    'RIVER_NETWORKS_DIR',
    'SHARED_DEMS_DIR',
    'SHARED_DIR',
    'SHARED_GRIDDED_ARCHIVES_DIR',
    'SHARED_HYDROATLAS_DIR',
    'SHARED_HYDROFABRICS_DIR',
    'SHARED_HYDRORIVERS_DIR',
    'SHARED_MAAS_CACHE_DIR',
    'SHARED_MODELS_DIR',
    'SHARED_WEATHER_TILES_CACHE_DIR',
    'STATIC_DIR',
    'STREAMFLOW_REALTIME_ZARR_NAME',
    'USERS_DIR',
    'WEATHER_CONFIG',
    'ensure_data_dirs',
    'ensure_directories',
    'ensure_flood_forecasting_on_sys_path',
    'extend_multimet_package_path',
    'format_gcs_uri_config_hint',
    'resolve_dem_tiles_dir',
    'resolve_hydro_dataset_id',
    'resolve_hydrography_paths',
]
