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

"""Static catchment attribute extraction engine for Caravan & HydroATLAS.

Interfaces with global BasinATLAS (HydroATLAS v1.0 Level 12) geodatabases,
shapefiles, or GeoParquet archives to compute area-weighted physiographic,
hydro-environmental, soil, land-cover, climatology, and anthropogenic
attributes for user-supplied watershed polygons following the Caravan
aggregation methodology.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import logging
import math
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import shapely.geometry
import zarr
from tqdm.auto import tqdm

from openhydronet.multimet.static_extractor._hydroatlas_store import (
    MAX_LEVEL,
    HydroATLASStore,
)
from openhydronet.multimet.static_extractor.climate import (
    ERA5ClimateLoader,
    ERA5GriddedExtractor,
    ERA5TimeseriesZarrLoader,
    compute_climate_metrics_from_dataframe,
    normalize_zarr_uris,
)
from openhydronet.multimet.static_extractor.config import (
    ADDITIONAL_PROPERTIES,
    IGNORE_PROPERTIES,
    MAJORITY_PROPERTIES,
    POUR_POINT_PROPERTIES,
    UPSTREAM_PROPERTIES,
    validate_era5_source_spec,
)
from openhydronet.multimet.static_extractor.schema import CatchmentAttributes
from openhydronet.multimet.utils.gcs import (
    download_hydroatlas_from_gcs,
    is_gcs_path,
    split_local_or_gcs,
)
from openhydronet.multimet.utils.geometry import (
    extract_polygonal,
    geodesic_area_km2,
)
from openhydronet.multimet.utils.public_uri_hints import (
    PUBLIC_ERA5_CLIMATE_URI,
    PUBLIC_ERA5_LAND_ZARR_URI,
    PUBLIC_HYDROATLAS_GDB_URI,
    PUBLIC_HYDROATLAS_URI,
)
from openhydronet.multimet.utils.storage import (
    decode_basin_id,
    remove_created_cache_files,
)
from openhydronet.utils.file_paths import atomic_write_path

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import TracebackType
    from typing import Self

    from shapely.geometry.base import BaseGeometry

shape = shapely.geometry.shape
Polygon = shapely.geometry.Polygon
MultiPolygon = shapely.geometry.MultiPolygon

logger = logging.getLogger(__name__)

_EPSG_WGS84: Final[int] = 4326
_BBOX_LEN: Final[int] = 4
_MAX_LON: Final[float] = 180.0
_MAX_LAT: Final[float] = 90.0
_NODATA_SENTINEL: Final[float] = -900.0
_OVERLAP_HALF: Final[float] = 0.5
_WETLAND_NO_CLASS: Final[int] = 13
_ZARR_V2: Final[int] = 2
_ZARR_V3: Final[int] = 3

_EXCLUDED_GDB_FIELDS: Final[frozenset[str]] = frozenset(
    IGNORE_PROPERTIES
) | frozenset(UPSTREAM_PROPERTIES)
_SKIP_AGG_PROPS: Final[frozenset[str]] = frozenset(
    {
        'weights',
        'UP_AREA',
        'area_fragments',
        'HYBAS_ID',
        'NEXT_DOWN',
        'SUB_AREA',
        'geometry',
        'geom',
        'Shape',
    }
)

_WORKER_EXTRACTOR: StaticAttributesExtractor | None = None
_WORKER_SPEC: ExtractorSpec | None = None


class UnsupportedHydroATLASLevelError(ValueError):
    """Raised when a caller requests an unavailable HydroATLAS level."""


@dataclasses.dataclass(frozen=True)
class ExtractorSpec:
    """Frozen extractor configuration shared across worker and batch helpers."""

    gdb_path: str | None = None
    era5_cache_dir: str | None = None
    gridded_era5_uri: str | None = None
    gcs_gdb_uri: str | None = None
    gcs_era5_climate_uri: str | None = None
    no_download: bool = False
    era5_timeseries_zarr: tuple[str, ...] | None = None
    prefer_gridded_over_hybas: bool = False


class _WorkerExtractTask(NamedTuple):
    geom: BaseGeometry | dict[str, Any]
    gid: str
    min_overlap_threshold: float
    era5_source: str
    spec: ExtractorSpec
    skip_climate: bool


def get_worker_extractor(spec: ExtractorSpec) -> StaticAttributesExtractor:
    """Return a cached per-process ``StaticAttributesExtractor`` instance."""
    global _WORKER_EXTRACTOR, _WORKER_SPEC  # noqa: PLW0603
    if _WORKER_EXTRACTOR is None or spec != _WORKER_SPEC:
        _WORKER_EXTRACTOR = StaticAttributesExtractor(
            gdb_path=spec.gdb_path,
            era5_cache_dir=spec.era5_cache_dir,
            gridded_era5_uri=spec.gridded_era5_uri,
            era5_timeseries_zarr=spec.era5_timeseries_zarr,
            prefer_gridded_over_hybas=spec.prefer_gridded_over_hybas,
            gcs_gdb_uri=spec.gcs_gdb_uri,
            gcs_era5_climate_uri=spec.gcs_era5_climate_uri,
            no_download=spec.no_download,
        )
        _WORKER_SPEC = spec
    return _WORKER_EXTRACTOR


def _worker_extract_polygon(task: _WorkerExtractTask) -> CatchmentAttributes:
    """Execute single-polygon extraction inside a worker process."""
    # Never open gridded/timeseries Zarr stores in worker processes when the
    # task skips climate or only needs hybas, avoiding cache thrashing on
    # mixed-source batches.
    omit_zarr = task.skip_climate or task.era5_source == 'hybas'
    worker_spec = (
        dataclasses.replace(
            task.spec,
            gridded_era5_uri=None,
            era5_timeseries_zarr=None,
            prefer_gridded_over_hybas=False,
        )
        if omit_zarr
        else task.spec
    )
    ext = get_worker_extractor(worker_spec)
    return ext._extract_attributes_for_polygon(  # noqa: SLF001 - worker helper
        task.geom,
        catchment_id=task.gid,
        min_overlap_threshold=task.min_overlap_threshold,
        era5_source=task.era5_source,
        prefer_gridded_over_hybas=worker_spec.prefer_gridded_over_hybas,
        skip_climate=task.skip_climate,
    )


def _find_terminal_outlet(
    hybas_ids: Sequence[Any],
    next_downs: Sequence[Any],
    percentage_overlap: np.ndarray,
) -> tuple[int, Any]:
    """Trace NEXT_DOWN links to find ``(terminal_pos, terminal_next_down)``."""
    id_to_pos = {hid: idx for idx, hid in enumerate(hybas_ids)}
    current_pos = int(np.argmax(percentage_overlap))
    visited: set[Any] = {hybas_ids[current_pos]}
    next_down_id = next_downs[current_pos]

    while True:
        if next_down_id == 0 or next_down_id in visited:
            break
        next_pos = id_to_pos.get(next_down_id)
        if next_pos is None or percentage_overlap[next_pos] < _OVERLAP_HALF:
            break
        visited.add(next_down_id)
        current_pos = next_pos
        next_down_id = next_downs[next_pos]
    return current_pos, next_down_id


def compute_pour_point_properties(
    basin_data: Mapping[str, Sequence[Any]],
    min_overlap_threshold: float = 0.0,
    pour_point_properties: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute Caravan pour-point metrics by tracing NEXT_DOWN to outlets.

    Guards against topological cycles in ``NEXT_DOWN`` and filters HydroATLAS
    nodata sentinels (``-999``, ``-9999``, ``<= -900``, and non-finite values),
    returning ``NaN`` when all outlet sub-basins contain nodata for a property.
    """
    props_to_compute = pour_point_properties or POUR_POINT_PROPERTIES
    if not props_to_compute:
        return {}

    weights = np.asarray(basin_data.get('weights', ()), dtype=float)
    sub_areas = np.asarray(basin_data.get('SUB_AREA', ()), dtype=float)
    if len(weights) == 0 or len(sub_areas) == 0:
        return {p: float('nan') for p in props_to_compute}

    percentage_overlap = np.where(sub_areas > 0, weights / sub_areas, 0.0)
    next_downs = basin_data['NEXT_DOWN']
    terminal_pos, next_down_id = _find_terminal_outlet(
        basin_data['HYBAS_ID'], next_downs, percentage_overlap
    )
    direct_upstream = [
        i
        for i, next_down in enumerate(next_downs)
        if next_down == next_down_id
        and (
            basin_data['weights'][i] > min_overlap_threshold
            or percentage_overlap[i] >= _OVERLAP_HALF
        )
    ] or [terminal_pos]

    aggregated: dict[str, float] = {}
    for prop in props_to_compute:
        if prop not in basin_data:
            aggregated[prop] = float('nan')
            continue
        valid_vals = [
            float(v)
            for i in direct_upstream
            if (v := basin_data[prop][i]) is not None
            and not pd.isna(v)
            and np.isfinite(float(v))
            and float(v) > _NODATA_SENTINEL
        ]
        aggregated[prop] = (
            float(sum(valid_vals)) if valid_vals else float('nan')
        )
    return aggregated


def _to_wgs84[T: (gpd.GeoDataFrame, gpd.GeoSeries)](geoframe: T) -> T:
    """Reproject a GeoDataFrame or GeoSeries to EPSG:4326 if needed."""
    if geoframe.crs is not None and geoframe.crs.to_epsg() != _EPSG_WGS84:
        return geoframe.to_crs(epsg=_EPSG_WGS84)
    return geoframe


def _feature_id(props: Mapping[str, Any]) -> str | None:
    """Return ``gauge_id`` or ``catchment_id`` from a property mapping."""
    raw = props.get('gauge_id') or props.get('catchment_id')
    return str(raw) if raw else None


def _unpack_geojson_geom(obj: dict[str, Any]) -> BaseGeometry:
    """Convert a GeoJSON Feature or Geometry dict to a Shapely geometry."""
    return shape(obj['geometry'] if obj.get('type') == 'Feature' else obj)


def _extract_geoframe_geom_and_id(
    geoframe: gpd.GeoDataFrame | gpd.GeoSeries,
    catchment_id: str | None,
) -> tuple[BaseGeometry, str | None]:
    """Reproject a single-row GeoDataFrame/GeoSeries to WGS84 and unpack it."""
    if len(geoframe) != 1:
        raise ValueError(
            'Expected a single-row GeoDataFrame or GeoSeries, got '
            f'{len(geoframe)} rows.'
        )
    geoframe = _to_wgs84(geoframe)
    if isinstance(geoframe, gpd.GeoDataFrame):
        geom = geoframe.geometry.iloc[0]
        if catchment_id is None:
            id_col = next(
                (c for c in ('gauge_id', 'catchment_id') if c in geoframe),
                None,
            )
            if id_col is not None:
                catchment_id = str(geoframe[id_col].iloc[0])
    else:
        geom = geoframe.iloc[0]
    return geom, catchment_id


def _parse_polygon_input(
    polygon_geojson: (
        dict[str, Any] | BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame
    ),
    catchment_id: str | None,
) -> tuple[BaseGeometry, str]:
    """Parse geometry and catchment ID, reprojecting GeoDataFrame/Series."""
    if isinstance(polygon_geojson, (gpd.GeoDataFrame, gpd.GeoSeries)):
        geom, catchment_id = _extract_geoframe_geom_and_id(
            polygon_geojson, catchment_id
        )
    elif isinstance(polygon_geojson, dict):
        geom = _unpack_geojson_geom(polygon_geojson)
        if polygon_geojson.get('type') == 'Feature':
            catchment_id = catchment_id or _feature_id(
                polygon_geojson.get('properties') or {}
            )
    else:
        geom = polygon_geojson

    if not catchment_id:
        raise ValueError(
            'catchment_id must be provided explicitly or present as '
            "'gauge_id' / 'catchment_id' in the input feature."
        )
    cid = str(catchment_id)
    if geom is None or geom.is_empty:
        raise ValueError(
            f'Target polygon geometry for catchment {cid!r} is empty.'
        )
    if not geom.is_valid:
        logger.debug(
            'Repairing invalid input polygon geometry for catchment %r.', cid
        )
        geom = extract_polygonal(shapely.make_valid(geom))
    if geom is None or geom.is_empty or not geom.is_valid:
        raise ValueError(
            f'Target polygon geometry for catchment {cid!r} is empty or '
            'topologically invalid.'
        )
    if geom.area <= 0:
        raise ValueError('Target polygon area must be greater than 0.')
    return geom, cid


def _refresh_v3_inline_metadata(
    master_path: Path, created_vars: Sequence[str]
) -> None:
    """Sync inline Zarr v3 ``consolidated_metadata`` if already present."""
    zarr_json = master_path / 'zarr.json'
    if not created_vars or not zarr_json.is_file():
        return
    meta = json.loads(zarr_json.read_text(encoding='utf-8'))
    cm = meta.get('consolidated_metadata')
    if not isinstance(cm, dict) or not isinstance(cm.get('metadata'), dict):
        return
    for var_name in created_vars:
        var_json = master_path / var_name / 'zarr.json'
        if var_json.is_file():
            cm['metadata'][var_name] = json.loads(
                var_json.read_text(encoding='utf-8')
            )
    with atomic_write_path(zarr_json) as tmp_path:
        tmp_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')


class StaticAttributesExtractor:
    """Extract and compute Caravan & HydroATLAS static catchment attributes."""

    def __init__(  # noqa: PLR0913 - public configuration parameters
        self,
        gdb_path: str | Path | None = None,
        era5_source: str | None = 'auto',
        era5_cache_dir: str | Path | None = None,
        gridded_era5_uri: str | Path | None = None,
        era5_timeseries_zarr: str | Path | Sequence[str | Path] | None = None,
        *,
        prefer_gridded_over_hybas: bool = False,
        gcs_gdb_uri: str | None = None,
        gcs_era5_climate_uri: str | None = None,
        no_download: bool = False,
    ) -> None:
        """Initialize HydroATLAS and ERA5 climate backends."""
        self.era5_source = validate_era5_source_spec(era5_source)
        self.prefer_gridded_over_hybas = bool(prefer_gridded_over_hybas)
        self.no_download = bool(no_download)
        self.gcs_gdb_uri = gcs_gdb_uri

        self._store: HydroATLASStore | None = None
        self.all_gdb_fields: list[str] = []
        self._downloaded_gdb_path: Path | None = None

        active_source = self._resolve_hydroatlas_path(gdb_path, gcs_gdb_uri)
        self._init_hydroatlas_source(active_source)

        self.use_properties = [
            p for p in self.all_gdb_fields if p not in _EXCLUDED_GDB_FIELDS
        ]
        self.caravan_feature_names = [
            p for p in self.use_properties if p not in ADDITIONAL_PROPERTIES
        ]

        self.era5_cache_dir, self.gcs_era5_climate_uri = split_local_or_gcs(
            era5_cache_dir, gcs_era5_climate_uri
        )
        self.era5_loader = (
            ERA5ClimateLoader(
                cache_dir=self.era5_cache_dir,
                gcs_source_uri=self.gcs_era5_climate_uri,
                no_download=self.no_download,
            )
            if (
                self.era5_cache_dir is not None
                or self.gcs_era5_climate_uri is not None
            )
            else None
        )

        self.gridded_era5_uri = (
            str(gridded_era5_uri) if gridded_era5_uri else None
        )
        self.gridded_extractor = (
            ERA5GriddedExtractor(zarr_uri=self.gridded_era5_uri)
            if self.gridded_era5_uri is not None
            else None
        )

        self.era5_timeseries_zarr = normalize_zarr_uris(era5_timeseries_zarr)
        self.timeseries_loader: ERA5TimeseriesZarrLoader | None = None
        if self.prefer_gridded_over_hybas and self.gridded_extractor is None:
            raise ValueError(
                'gridded_era5_uri must be provided when '
                'prefer_gridded_over_hybas=True '
                f'(e.g. {PUBLIC_ERA5_LAND_ZARR_URI!r}).'
            )
        if self.era5_timeseries_zarr is not None:
            self.timeseries_loader = ERA5TimeseriesZarrLoader(
                self.era5_timeseries_zarr
            )
        try:
            if self.era5_source and self.era5_source != 'auto':
                self._validate_configured_sources(
                    tuple(self.era5_source.split(',')), self.era5_source
                )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close any opened climate-backend dataset handles."""
        loader = self.timeseries_loader
        self.timeseries_loader = None
        if loader is not None:
            loader.close()

    def __enter__(self) -> Self:
        """Enter context manager and return ``self``."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close opened climate-backend handles on context exit."""
        self.close()

    def _init_hydroatlas_source(self, active_source: str) -> None:
        """Initialize the HydroATLAS store from a local path or GCS URI."""
        self._store = HydroATLASStore(active_source)
        self.all_gdb_fields = list(self._store.all_gdb_fields)

    def _resolve_hydroatlas_path(
        self, gdb_path: str | Path | None, gcs_gdb_uri: str | None
    ) -> str:
        """Resolve local or GCS HydroATLAS source path and fetch if needed."""
        local_gdb, resolved_gcs = split_local_or_gcs(gdb_path, gcs_gdb_uri)
        if gdb_path is not None and is_gcs_path(gdb_path):
            self.no_download = True
        if resolved_gcs and self.gcs_gdb_uri is None:
            self.gcs_gdb_uri = resolved_gcs
        self.gdb_path = local_gdb

        if self.no_download:
            active = resolved_gcs or (str(local_gdb) if local_gdb else None)
            if not active:
                raise ValueError(
                    'Either gdb_path or gcs_gdb_uri must be explicitly '
                    f'provided (e.g. gcs_gdb_uri={PUBLIC_HYDROATLAS_URI!r}).'
                )
            return active

        if self.gdb_path is None:
            raise ValueError(
                'gdb_path must be explicitly provided (or set '
                f'no_download=True with gcs_gdb_uri={PUBLIC_HYDROATLAS_URI!r}).'
            )
        if not self.gdb_path.exists() or (
            self.gdb_path.is_dir() and not any(self.gdb_path.iterdir())
        ):
            if not gcs_gdb_uri:
                raise FileNotFoundError(
                    f'BasinATLAS dataset not found at {self.gdb_path}. '
                    f'Provide gcs_gdb_uri={PUBLIC_HYDROATLAS_GDB_URI!r} to '
                    'download locally, or set no_download=True with '
                    f'gcs_gdb_uri={PUBLIC_HYDROATLAS_URI!r} to stream Parquet.'
                )
            logger.info(
                'BasinATLAS GDB not found at %s. Downloading from %s...',
                self.gdb_path,
                gcs_gdb_uri,
            )
            self.gdb_path = download_hydroatlas_from_gcs(
                target_dir=self.gdb_path, source_uri=gcs_gdb_uri
            )
            self._downloaded_gdb_path = Path(self.gdb_path)
        return str(self.gdb_path)

    def clean_created_cache(self) -> None:
        """Delete only HydroATLAS and ERA5 cache artifacts downloaded here."""
        if self._downloaded_gdb_path is not None:
            remove_created_cache_files(
                set(), extra_dirs=(self._downloaded_gdb_path,)
            )
            self._downloaded_gdb_path = None
        if self.era5_loader is not None:
            self.era5_loader.clean_created_cache()

    @property
    def available_levels(self) -> tuple[int, ...]:
        """Return the HydroATLAS levels available in this extractor."""
        if self._store is None:
            return (MAX_LEVEL,)
        return self._store.available_levels

    @staticmethod
    def _validate_subbasin_bbox(
        bbox: tuple[float, float, float, float],
    ) -> None:
        """Validate a geographic bounding box ``(minx, miny, maxx, maxy)``."""
        if len(bbox) != _BBOX_LEN:
            raise ValueError('bbox must be a tuple of 4 floats')
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in bbox
        ):
            raise TypeError('bbox values must be numbers')
        if not all(math.isfinite(v) for v in bbox):
            raise ValueError('bbox values must be finite')
        minx, miny, maxx, maxy = bbox
        if minx >= maxx or miny >= maxy:
            raise ValueError(
                'bbox must be (minx, miny, maxx, maxy) and have non-zero area'
            )
        if (
            minx < -_MAX_LON
            or maxx > _MAX_LON
            or miny < -_MAX_LAT
            or maxy > _MAX_LAT
        ):
            raise ValueError('bbox values out of range')

    @staticmethod
    def _subset_subbasin_columns(
        gdf: gpd.GeoDataFrame, columns: list[str] | None
    ) -> gpd.GeoDataFrame:
        """Normalize and subset a sub-basin GeoDataFrame to requested cols."""
        if not columns:
            return gdf
        ordered_cols = list(dict.fromkeys(columns))
        if 'HYBAS_ID' not in ordered_cols:
            ordered_cols.insert(0, 'HYBAS_ID')
        if 'geometry' not in ordered_cols:
            ordered_cols.append('geometry')
        if gdf.empty:
            return gpd.GeoDataFrame(
                columns=ordered_cols, crs=f'EPSG:{_EPSG_WGS84}'
            )
        missing_in_gdf = [c for c in ordered_cols if c not in gdf.columns]
        if missing_in_gdf:
            raise KeyError(
                f'Requested column {missing_in_gdf[0]!r} missing from '
                'sub-basin layer'
            )
        return gdf[ordered_cols]

    def _require_store(self) -> HydroATLASStore:
        if self._store is None:
            raise RuntimeError('HydroATLAS store was not initialized.')
        return self._store

    def read_subbasins(
        self,
        bbox: tuple[float, float, float, float],
        level: int = MAX_LEVEL,
        columns: list[str] | None = None,
    ) -> gpd.GeoDataFrame:
        """Read sub-basins within a geographic bounding box."""
        if (
            isinstance(level, bool)
            or not isinstance(level, int)
            or level not in self.available_levels
        ):
            raise UnsupportedHydroATLASLevelError(
                f'level {level} is not available'
            )
        self._validate_subbasin_bbox(bbox)

        if columns:
            missing = [
                c
                for c in columns
                if c not in self.all_gdb_fields
                and c not in ('geometry', 'HYBAS_ID')
            ]
            if missing:
                raise ValueError(
                    f'Unknown HydroATLAS level {level} column: {missing[0]}'
                )

        store = self._require_store()
        extra_cols = (
            list(dict.fromkeys(c for c in columns if c != 'geometry'))
            if columns
            else list(self.all_gdb_fields)
        )
        gdf = store.read_in_bbox(
            bbox,
            self.use_properties,
            level=level,
            columns=columns if not store.is_shapefile else None,
            extra_columns=extra_cols,
        )
        return self._subset_subbasin_columns(gdf, columns)

    def read_subbasin_climate_indices(
        self, hybas_ids: Sequence[int]
    ) -> pd.DataFrame:
        """Read precomputed ERA5 climate indices for a sequence of HYBAS_IDs."""
        if self.era5_loader is None:
            raise ValueError(
                'StaticAttributesExtractor has no precomputed HydroATLAS '
                'climate table configured (provide era5_cache_dir or '
                f'gcs_era5_climate_uri={PUBLIC_ERA5_CLIMATE_URI!r}).'
            )
        return self.era5_loader.get_indices_table(hybas_ids)

    def _era5_source_backends(self) -> dict[str, tuple[object | None, str]]:
        return {
            'timeseries': (self.timeseries_loader, 'era5_timeseries_zarr'),
            'hybas': (
                self.era5_loader,
                (
                    'era5_cache_dir (or gcs_era5_climate_uri='
                    f'{PUBLIC_ERA5_CLIMATE_URI!r} with no_download=True)'
                ),
            ),
            'gridded': (self.gridded_extractor, 'gridded_era5_uri'),
        }

    def _validate_configured_sources(
        self, sources: Sequence[str], spec: str
    ) -> None:
        """Verify every explicitly requested ERA5 source is configured."""
        backends = self._era5_source_backends()
        for src in sources:
            backend, label = backends[src]
            if backend is None:
                hint = (
                    f' (e.g. {PUBLIC_ERA5_LAND_ZARR_URI!r})'
                    if src == 'gridded'
                    else ''
                )
                raise ValueError(
                    f'{label} must be provided when era5_source={spec!r}{hint}.'
                )

    def _resolve_prefer_gridded(
        self, *, prefer_gridded_over_hybas: bool | None
    ) -> bool:
        return (
            self.prefer_gridded_over_hybas
            if prefer_gridded_over_hybas is None
            else bool(prefer_gridded_over_hybas)
        )

    def _resolve_era5_priority(
        self,
        era5_source: str | None = None,
        *,
        prefer_gridded_over_hybas: bool | None = None,
    ) -> tuple[str, ...]:
        """Resolve the ordered tuple of ERA5 climate sources to consult."""
        spec = (
            validate_era5_source_spec(era5_source) or self.era5_source or 'auto'
        )
        prefer_gridded = self._resolve_prefer_gridded(
            prefer_gridded_over_hybas=prefer_gridded_over_hybas
        )
        if prefer_gridded and self.gridded_extractor is None:
            raise ValueError(
                'gridded_era5_uri must be provided when '
                'prefer_gridded_over_hybas=True '
                f'(e.g. {PUBLIC_ERA5_LAND_ZARR_URI!r}).'
            )
        if spec == 'auto':
            order = (
                ('timeseries', 'gridded', 'hybas')
                if prefer_gridded
                else ('timeseries', 'hybas', 'gridded')
            )
            backends = self._era5_source_backends()
            active = tuple(s for s in order if backends[s][0] is not None)
            if not active:
                raise ValueError(
                    'At least one ERA5 climate source must be configured '
                    '(era5_timeseries_zarr, era5_cache_dir/'
                    f'gcs_era5_climate_uri={PUBLIC_ERA5_CLIMATE_URI!r}, or '
                    f'gridded_era5_uri={PUBLIC_ERA5_LAND_ZARR_URI!r}).'
                )
            return active

        sources = tuple(t.strip() for t in spec.split(',') if t.strip())
        self._validate_configured_sources(sources, spec)
        return sources

    def _select_basin_era5_source(
        self, basin_id: str, priority: tuple[str, ...]
    ) -> str:
        """Select the first available ERA5 source serving ``basin_id``."""
        backends = self._era5_source_backends()
        for src in priority:
            if src == 'timeseries':
                if (
                    self.timeseries_loader is not None
                    and self.timeseries_loader.has_basin(basin_id)
                ):
                    return 'timeseries'
            elif backends[src][0] is not None:
                return src
        raise KeyError(
            f'Catchment {basin_id!r} was not found in era5_timeseries_zarr '
            "and no fallback ERA5 source ('hybas' or 'gridded') is available "
            f'in priority={priority}.'
        )

    def _aggregate_hydroatlas_properties(
        self,
        basin_data: Mapping[str, list[Any]],
        weights: np.ndarray,
        min_overlap_threshold: float,
    ) -> dict[str, Any]:
        """Aggregate continuous, categorical, and pour-point attributes."""
        attrs: dict[str, Any] = {}
        for key in self.use_properties:
            if key in _SKIP_AGG_PROPS or key in POUR_POINT_PROPERTIES:
                continue
            if key not in basin_data or len(weights) == 0:
                attrs[key] = float('nan')
                continue

            val = np.asarray(basin_data[key], dtype=float)
            if key == 'wet_cl_smj':
                val = np.where(val < 0, _WETLAND_NO_CLASS, val)

            if key in MAJORITY_PROPERTIES:
                valid = np.isfinite(val) & (val >= 0)
            else:
                valid = np.isfinite(val) & (val > _NODATA_SENTINEL)

            if not np.any(valid):
                attrs[key] = float('nan')
            elif key in MAJORITY_PROPERTIES:
                uniq, inv = np.unique(
                    val[valid].astype(int), return_inverse=True
                )
                attrs[key] = int(
                    uniq[np.bincount(inv, weights=weights[valid]).argmax()]
                )
            else:
                attrs[key] = float(
                    np.average(val[valid], weights=weights[valid])
                )

        attrs.update(
            compute_pour_point_properties(
                basin_data,
                min_overlap_threshold=min_overlap_threshold,
                pour_point_properties=POUR_POINT_PROPERTIES,
            )
        )
        return attrs

    def _collect_subbasin_data(
        self,
        gdf_matched: gpd.GeoDataFrame,
        catchment_id: str,
        bbox: tuple[float, float, float, float],
        min_overlap_threshold: float,
    ) -> dict[str, list[Any]]:
        """Apply Caravan overlap rules to intersecting sub-basins."""
        basin_data: dict[str, list[Any]] = defaultdict(list)
        if len(gdf_matched) == 0:
            logger.warning(
                "No BasinATLAS Level 12 units intersect catchment '%s' "
                '(bounds=%s); setting HydroATLAS attributes to NaN.',
                catchment_id,
                bbox,
            )
            return basin_data

        for _, row in gdf_matched.iterrows():
            int_area = float(row['intersect_area_km2'])
            if (
                'SUB_AREA' not in row
                or pd.isna(row['SUB_AREA'])
                or float(row['SUB_AREA']) <= 0
            ):
                raise ValueError(
                    'HydroATLAS sub-basin is missing a valid positive '
                    "'SUB_AREA' attribute."
                )
            sub_area = float(row['SUB_AREA'])
            if (int_area > min_overlap_threshold) or (
                (int_area / sub_area) > _OVERLAP_HALF
            ):
                for prop in self.use_properties:
                    if prop in row:
                        basin_data[prop].append(row[prop])
                basin_data['weights'].append(int_area)
            basin_data['area_fragments'].append(int_area)

        if not basin_data['weights']:
            logger.warning(
                "All intersecting sub-basins for catchment '%s' fell below "
                'min_overlap_threshold=%.3f km²; setting HydroATLAS attributes '
                'to NaN.',
                catchment_id,
                min_overlap_threshold,
            )
        return basin_data

    def _compute_polygon_climate(  # noqa: PLR0913 - internal dispatcher
        self,
        *,
        cid: str,
        geom: BaseGeometry,
        chosen_era5_source: str | None,
        timeseries_df: pd.DataFrame | None,
        baseline_years: tuple[int, int],
        subbasin_ids: tuple[int, ...],
        subbasin_weights: tuple[float, ...],
    ) -> dict[str, float]:
        """Compute ERA5 climate attributes for a single catchment polygon."""
        if timeseries_df is not None and not timeseries_df.empty:
            return compute_climate_metrics_from_dataframe(
                timeseries_df,
                baseline_years=baseline_years,
                include_fao_pm=True,
            )
        if chosen_era5_source == 'timeseries':
            if self.timeseries_loader is None:
                raise RuntimeError('ERA5 timeseries loader is not configured.')
            return self.timeseries_loader.get_metrics_for_basin(
                cid, baseline_years=baseline_years
            )
        if chosen_era5_source == 'gridded':
            if self.gridded_extractor is None:
                raise RuntimeError('ERA5 gridded extractor is not configured.')
            return self.gridded_extractor.extract_climate_metrics_for_polygon(
                geom, baseline_years=baseline_years
            )
        if self.era5_loader is None:
            raise RuntimeError('ERA5 hybas climate loader is not configured.')
        return self.era5_loader.get_indices_for_subbasins(
            subbasin_ids, subbasin_weights
        )

    def extract_attributes_for_polygon(  # noqa: PLR0913 - public API kwargs
        self,
        polygon_geojson: (
            dict[str, Any] | BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame
        ),
        catchment_id: str | None = None,
        min_overlap_threshold: float = 0.0,
        baseline_years: tuple[int, int] = (1981, 2020),
        *,
        timeseries_df: pd.DataFrame | None = None,
        era5_source: str | None = None,
        prefer_gridded_over_hybas: bool | None = None,
    ) -> CatchmentAttributes:
        """Calculate Caravan HydroATLAS static attributes for one polygon."""
        return self._extract_attributes_for_polygon(
            polygon_geojson,
            catchment_id=catchment_id,
            min_overlap_threshold=min_overlap_threshold,
            baseline_years=baseline_years,
            timeseries_df=timeseries_df,
            era5_source=era5_source,
            prefer_gridded_over_hybas=prefer_gridded_over_hybas,
            skip_climate=False,
        )

    def _extract_attributes_for_polygon(  # noqa: PLR0913 - internal helper
        self,
        polygon_geojson: (
            dict[str, Any] | BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame
        ),
        catchment_id: str | None = None,
        min_overlap_threshold: float = 0.0,
        baseline_years: tuple[int, int] = (1981, 2020),
        *,
        timeseries_df: pd.DataFrame | None = None,
        era5_source: str | None = None,
        prefer_gridded_over_hybas: bool | None = None,
        skip_climate: bool = False,
    ) -> CatchmentAttributes:
        """Calculate Caravan HydroATLAS static attributes for one polygon."""
        priority_sources: tuple[str, ...] = ()
        actual_era5_source = ''
        if timeseries_df is not None and not timeseries_df.empty:
            actual_era5_source = 'timeseries'
        elif not skip_climate:
            priority_sources = self._resolve_era5_priority(
                era5_source, prefer_gridded_over_hybas=prefer_gridded_over_hybas
            )
        elif era5_source:
            actual_era5_source = str(era5_source)

        geom, cid = _parse_polygon_input(polygon_geojson, catchment_id)

        chosen_era5_source: str | None = None
        if (timeseries_df is None or timeseries_df.empty) and not skip_climate:
            chosen_era5_source = self._select_basin_era5_source(
                cid, priority_sources
            )
            actual_era5_source = chosen_era5_source

        minx, miny, maxx, maxy = geom.bounds
        bbox = (minx - 0.02, miny - 0.02, maxx + 0.02, maxy + 0.02)
        gdf_subbasins = self._require_store().read_in_bbox(
            bbox, self.use_properties
        )

        if len(gdf_subbasins) > 0:
            intersections = gdf_subbasins.geometry.intersection(geom)
            valid_mask = ~intersections.is_empty
            gdf_matched = gdf_subbasins[valid_mask].copy()
            gdf_matched['intersect_geom'] = intersections[valid_mask]
            gdf_matched['intersect_area_km2'] = [
                geodesic_area_km2(g) for g in gdf_matched['intersect_geom']
            ]
            gdf_matched = gdf_matched[gdf_matched['intersect_area_km2'] > 0.0]
        else:
            gdf_matched = gpd.GeoDataFrame()

        subbasin_ids = (
            tuple(int(h) for h in gdf_matched['HYBAS_ID'].to_numpy())
            if len(gdf_matched) > 0
            else ()
        )
        subbasin_weights = (
            tuple(
                float(w) for w in gdf_matched['intersect_area_km2'].to_numpy()
            )
            if len(gdf_matched) > 0
            else ()
        )

        basin_data = self._collect_subbasin_data(
            gdf_matched, cid, bbox, min_overlap_threshold
        )
        weights = np.asarray(basin_data['weights'], dtype=float)
        caravan_attributes = self._aggregate_hydroatlas_properties(
            basin_data, weights, min_overlap_threshold
        )

        if not skip_climate:
            caravan_attributes.update(
                self._compute_polygon_climate(
                    cid=cid,
                    geom=geom,
                    chosen_era5_source=chosen_era5_source,
                    timeseries_df=timeseries_df,
                    baseline_years=baseline_years,
                    subbasin_ids=subbasin_ids,
                    subbasin_weights=subbasin_weights,
                )
            )

        total_frag_area = (
            float(sum(basin_data['area_fragments']))
            if basin_data['area_fragments']
            else geodesic_area_km2(geom)
        )
        agg_frac = (
            float(np.sum(weights) / total_frag_area)
            if total_frag_area > 0 and len(weights) > 0
            else 0.0
        )
        caravan_attributes['area'] = total_frag_area
        caravan_attributes['basin_area'] = total_frag_area
        caravan_attributes['area_fraction_used_for_aggregation'] = agg_frac

        return CatchmentAttributes(
            catchment_id=cid,
            attributes=caravan_attributes,
            area_km2=round(float(total_frag_area), 2),
            area_fraction_used_for_aggregation=agg_frac,
            subbasin_ids=subbasin_ids,
            subbasin_weights_km2=subbasin_weights,
            min_overlap_threshold_km2=min_overlap_threshold,
            baseline_years=baseline_years,
            era5_source=actual_era5_source,
        )

    def _populate_climate_batches(
        self,
        results: list[CatchmentAttributes],
        ts_basin_ids: list[str],
        gridded_tasks: list[tuple[Any, str]],
        baseline_years: tuple[int, int] = (1981, 2020),
    ) -> None:
        """Populate bulk timeseries and gridded ERA5 climate attributes."""
        climate_map: dict[str, dict[str, float]] = {}
        if ts_basin_ids:
            if self.timeseries_loader is None:
                raise ValueError(
                    'era5_timeseries_zarr must be provided when using '
                    "'timeseries' ERA5 source."
                )
            climate_map.update(
                self.timeseries_loader.get_metrics_for_basins_batch(
                    ts_basin_ids, baseline_years=baseline_years
                )
            )
        if gridded_tasks:
            if self.gridded_extractor is None:
                raise ValueError(
                    'gridded_era5_uri must be provided when using '
                    f"'gridded' ERA5 source "
                    f'(e.g. {PUBLIC_ERA5_LAND_ZARR_URI!r}).'
                )
            climate_map.update(
                self.gridded_extractor.extract_climate_metrics_for_polygons_batch(
                    gridded_tasks, baseline_years=baseline_years
                )
            )
        if climate_map:
            for i, rec in enumerate(results):
                if rec.catchment_id in climate_map:
                    results[i] = rec.with_attributes(
                        climate_map[rec.catchment_id]
                    )

    def _build_worker_spec(self, *, prefer_gridded: bool) -> ExtractorSpec:
        return ExtractorSpec(
            gdb_path=str(self.gdb_path) if self.gdb_path else None,
            era5_cache_dir=(
                str(self.era5_cache_dir) if self.era5_cache_dir else None
            ),
            gridded_era5_uri=self.gridded_era5_uri,
            gcs_gdb_uri=self.gcs_gdb_uri,
            gcs_era5_climate_uri=self.gcs_era5_climate_uri,
            no_download=self.no_download,
            era5_timeseries_zarr=self.era5_timeseries_zarr,
            prefer_gridded_over_hybas=prefer_gridded,
        )

    def _extract_routed_tasks(  # noqa: PLR0913 - shared batch/file runner
        self,
        items: Sequence[tuple[Any, str]],
        priority: tuple[str, ...],
        *,
        min_overlap_threshold: float,
        prefer_gridded: bool,
        workers: int = 1,
        show_progress: bool = False,
        progress_label: str = '',
    ) -> list[CatchmentAttributes]:
        """Route basins to ERA5 sources, run extraction, and fill batches."""
        tasks: list[tuple[Any, str, str, bool]] = []
        gridded_tasks: list[tuple[Any, str]] = []
        ts_basin_ids: list[str] = []

        for geom_or_feat, gid in items:
            chosen_src = self._select_basin_era5_source(gid, priority)
            skip_climate = chosen_src in ('timeseries', 'gridded')
            if chosen_src == 'gridded':
                geom = (
                    _unpack_geojson_geom(geom_or_feat)
                    if isinstance(geom_or_feat, dict)
                    else geom_or_feat
                )
                gridded_tasks.append((geom, gid))
            elif chosen_src == 'timeseries':
                ts_basin_ids.append(gid)
            tasks.append((geom_or_feat, gid, chosen_src, skip_climate))

        pbar_kw = {
            'desc': f'  ↳ {progress_label}',
            'unit': 'basin',
            'leave': False,
            'dynamic_ncols': True,
            'disable': not show_progress,
        }
        if workers > 1 and len(tasks) > 1:
            spec = self._build_worker_spec(prefer_gridded=prefer_gridded)
            worker_args = [
                _WorkerExtractTask(
                    geom=geom,
                    gid=gid,
                    min_overlap_threshold=min_overlap_threshold,
                    era5_source=chosen_src,
                    spec=spec,
                    skip_climate=skip_climate,
                )
                for geom, gid, chosen_src, skip_climate in tasks
            ]
            logger.debug(
                'Processing %d catchments in parallel with %d workers...',
                len(tasks),
                workers,
            )
            results_by_idx: dict[int, CatchmentAttributes] = {}
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context('spawn')
            ) as executor:
                future_to_idx = {
                    executor.submit(_worker_extract_polygon, arg): i
                    for i, arg in enumerate(worker_args)
                }
                for future in tqdm(
                    concurrent.futures.as_completed(future_to_idx),
                    total=len(tasks),
                    **pbar_kw,
                ):
                    results_by_idx[future_to_idx[future]] = future.result()
            results = [results_by_idx[i] for i in range(len(tasks))]
        else:
            results = [
                self._extract_attributes_for_polygon(
                    geom,
                    catchment_id=gid,
                    min_overlap_threshold=min_overlap_threshold,
                    era5_source=chosen_src,
                    prefer_gridded_over_hybas=prefer_gridded,
                    skip_climate=skip_climate,
                )
                for geom, gid, chosen_src, skip_climate in tqdm(
                    tasks, **pbar_kw
                )
            ]

        self._populate_climate_batches(results, ts_basin_ids, gridded_tasks)
        return results

    def extract_attributes_batch(
        self,
        features: Sequence[dict[str, Any]],
        min_overlap_threshold: float = 0.0,
        era5_source: str | None = None,
        *,
        prefer_gridded_over_hybas: bool | None = None,
    ) -> list[CatchmentAttributes]:
        """Extract Caravan attributes for a sequence of GeoJSON Features."""
        priority = self._resolve_era5_priority(
            era5_source, prefer_gridded_over_hybas=prefer_gridded_over_hybas
        )
        prefer_gridded = self._resolve_prefer_gridded(
            prefer_gridded_over_hybas=prefer_gridded_over_hybas
        )
        items: list[tuple[dict[str, Any], str]] = []
        for feat in features:
            if not isinstance(feat, dict):
                raise TypeError(
                    'Each item in features must be a GeoJSON Feature '
                    "dictionary containing 'properties' with 'gauge_id' or "
                    "'catchment_id'."
                )
            c_id = _feature_id(feat.get('properties') or {})
            if not c_id:
                raise ValueError(
                    'Each feature in extract_attributes_batch must specify '
                    "'gauge_id' or 'catchment_id' in its 'properties'."
                )
            items.append((feat, c_id))

        return self._extract_routed_tasks(
            items,
            priority,
            min_overlap_threshold=min_overlap_threshold,
            prefer_gridded=prefer_gridded,
        )

    def extract_attributes_from_file(  # noqa: PLR0913 - public file API
        self,
        input_path: str | Path,
        output_csv_path: str | Path | None = None,
        id_column: str | None = None,
        min_overlap_threshold: float = 0.0,
        era5_source: str | None = None,
        *,
        prefer_gridded_over_hybas: bool | None = None,
        workers: int = 1,
        show_progress: bool = True,
        dataset_name: str | None = None,
    ) -> pd.DataFrame:
        """Extract Caravan attributes for all features in a vector file."""
        priority = self._resolve_era5_priority(
            era5_source, prefer_gridded_over_hybas=prefer_gridded_over_hybas
        )
        prefer_gridded = self._resolve_prefer_gridded(
            prefer_gridded_over_hybas=prefer_gridded_over_hybas
        )

        in_path = Path(input_path)
        if not in_path.exists():
            raise FileNotFoundError(
                f'Input vector file does not exist: {in_path}'
            )
        gdf = (
            gpd.read_parquet(in_path)
            if str(in_path).endswith(('.parquet', '.geoparquet'))
            else gpd.read_file(in_path)
        )
        if gdf.crs is None:
            raise ValueError(
                f'Input file {in_path} has no coordinate reference system '
                '(CRS) defined.'
            )
        gdf = _to_wgs84(gdf)

        target_id_col = id_column if id_column is not None else 'gauge_id'
        if target_id_col not in gdf.columns:
            raise ValueError(
                f'ID column {target_id_col!r} not found in {in_path} '
                f'(available columns: {list(gdf.columns)}). Pass id_column '
                'explicitly.'
            )
        if gdf[target_id_col].isna().any():
            raise ValueError(
                f'ID column {target_id_col!r} in {in_path} contains null '
                'values.'
            )
        id_series = gdf[target_id_col].astype(str)
        if id_series.duplicated().any():
            dup_ids = id_series[id_series.duplicated()].unique().tolist()
            raise ValueError(
                f'ID column {target_id_col!r} in {in_path} contains duplicate '
                f'IDs: {dup_ids[:5]}'
            )

        items = [
            (row.geometry, str(row[target_id_col])) for _, row in gdf.iterrows()
        ]
        ds_label = dataset_name or in_path.stem.replace(
            '_basin_shapes', ''
        ).replace('_basins', '')
        results = self._extract_routed_tasks(
            items,
            priority,
            min_overlap_threshold=min_overlap_threshold,
            prefer_gridded=prefer_gridded,
            workers=workers,
            show_progress=show_progress,
            progress_label=ds_label,
        )
        return self.export_caravan_csv(
            results, output_csv_path=output_csv_path or None
        )

    def export_caravan_csv(
        self,
        results: Sequence[CatchmentAttributes | Mapping[str, Any]]
        | pd.DataFrame,
        output_csv_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """Format and atomically export Caravan attributes to CSV."""
        if isinstance(results, pd.DataFrame):
            df = results
        else:
            pairs = [
                (r.catchment_id, dict(r.attributes))
                if isinstance(r, CatchmentAttributes)
                else (r['catchment_id'], dict(r['attributes']))
                for r in results
            ]
            df = pd.DataFrame(
                [row for _, row in pairs],
                index=pd.Index([gid for gid, _ in pairs], name='gauge_id'),
            )

        sorted_cols = sorted(df.columns, key=lambda c: (c != 'basin_area', c))
        df = df[sorted_cols].sort_index(axis=0)

        if output_csv_path:
            out_path = Path(output_csv_path)
            with atomic_write_path(out_path) as tmp_path:
                df.to_csv(tmp_path)
            logger.debug(
                'Saved Caravan static attributes to %s (shape: %s)',
                out_path,
                df.shape,
            )
        return df

    @staticmethod
    def _unpack_zarr_payload(
        attributes_dict: Mapping[str, Any] | CatchmentAttributes | None,
        attributes: Mapping[str, Any] | CatchmentAttributes | None,
    ) -> Mapping[str, Any]:
        """Extract the attribute mapping from a flat dict or container."""
        payload = attributes if attributes is not None else attributes_dict
        if not payload:
            raise ValueError(
                'No attributes dictionary provided to '
                'append_attributes_to_zarr.'
            )
        caravan_attrs = (
            payload.attributes
            if isinstance(payload, CatchmentAttributes)
            else payload.get('attributes', payload)
        )
        if not caravan_attrs:
            raise ValueError('Provided attributes dictionary is empty.')
        return caravan_attrs

    @staticmethod
    def _upsert_zarr_attr_array(
        root: zarr.Group,
        var_name: str,
        shape_and_idx: tuple[int, int],
        value: float,
        *,
        zarr_format: int,
    ) -> bool:
        """Create or update one 1D static attribute array in-place."""
        n_basins, basin_idx = shape_and_idx
        created = var_name not in root
        if created:
            kwargs: dict[str, Any] = {
                'shape': (n_basins,),
                'dtype': np.float64,
                'fill_value': np.nan,
            }
            if zarr_format == _ZARR_V3:
                kwargs['dimension_names'] = ('basin',)
            arr = root.create_array(var_name, **kwargs)
            if zarr_format != _ZARR_V3:
                arr.attrs['_ARRAY_DIMENSIONS'] = ['basin']
        else:
            arr = root[var_name]
        arr[basin_idx] = value
        return created

    @staticmethod
    def _prepare_numeric_zarr_items(
        root: zarr.Group,
        caravan_attrs: Mapping[str, Any],
        n_basins: int,
    ) -> list[tuple[str, float]]:
        """Filter numeric attributes and pre-validate existing Zarr shapes."""
        numeric_items = [
            (f'caravan_{key}', float(val))
            for key, val in caravan_attrs.items()
            if isinstance(val, (int, float, np.number))
            and not isinstance(val, (bool, np.complexfloating))
        ]
        for var_name, _ in numeric_items:
            if var_name in root and tuple(root[var_name].shape) != (n_basins,):
                raise ValueError(
                    f'Existing variable {var_name!r} has shape '
                    f'{root[var_name].shape}, expected ({n_basins},).'
                )
        return numeric_items

    def append_attributes_to_zarr(
        self,
        master_zarr_path: str | Path,
        basin_id: str,
        attributes_dict: Mapping[str, Any] | CatchmentAttributes | None = None,
        *,
        attributes: Mapping[str, Any] | CatchmentAttributes | None = None,
    ) -> None:
        """Update 1D static ``caravan_*`` arrays in-place in a Zarr store."""
        master_path = Path(master_zarr_path)
        if not master_path.exists():
            raise FileNotFoundError(
                f'Zarr store does not exist at {master_path}.'
            )
        caravan_attrs = self._unpack_zarr_payload(attributes_dict, attributes)

        root = zarr.open_group(str(master_path), mode='r+')
        if 'basin' not in root:
            raise KeyError(
                f"Dimension 'basin' not found in Zarr store {master_path}."
            )
        basin_list = [decode_basin_id(b) for b in np.asarray(root['basin'][:])]
        target_id = str(basin_id)
        if target_id not in basin_list:
            raise KeyError(
                f"Basin ID {basin_id!r} not found in 'basin' coordinate of "
                f'{master_path}.'
            )
        basin_idx = basin_list.index(target_id)
        n_basins = len(basin_list)
        numeric_items = self._prepare_numeric_zarr_items(
            root, caravan_attrs, n_basins
        )

        zarr_format = int(
            getattr(
                root.metadata,
                'zarr_format',
                _ZARR_V3 if (master_path / 'zarr.json').exists() else _ZARR_V2,
            )
        )
        created_vars: list[str] = []
        try:
            for var_name, fval in numeric_items:
                if self._upsert_zarr_attr_array(
                    root,
                    var_name,
                    (n_basins, basin_idx),
                    fval,
                    zarr_format=zarr_format,
                ):
                    created_vars.append(var_name)
        finally:
            if created_vars:
                if zarr_format == _ZARR_V2:
                    zarr.consolidate_metadata(str(master_path))
                elif zarr_format == _ZARR_V3:
                    _refresh_v3_inline_metadata(master_path, created_vars)

        logger.info(
            'Appended Caravan static attributes for %s to %s',
            basin_id,
            master_path,
        )
