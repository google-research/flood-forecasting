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

"""HydroATLAS Level 12 backend readers (GDB, Shapefile, local/GCS Parquet)."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Final

import gcsfs
import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import pyogrio

from openhydronet.multimet.static_extractor.config import CONTINENT_BBOXES
from openhydronet.multimet.utils.gcs import (
    is_gcs_path,
    read_bytes_from_gcs,
    strip_gcs_prefix,
    validate_gcs_uri,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

MIN_LEVEL: Final[int] = 1
MAX_LEVEL: Final[int] = 12


def normalize_hybas_id_series(s: pd.Series) -> pd.Series:
    """Normalize HYBAS_ID values (e.g. 'hybas_7120000010' or int) to int64."""
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        return (
            s.astype(str).str.replace('hybas_', '', regex=False).astype('int64')
        )
    return s.astype('int64')


def bboxes_intersect(
    b1: tuple[float, float, float, float],
    b2: tuple[float, float, float, float],
) -> bool:
    """Return True if two (minx, miny, maxx, maxy) bounding boxes intersect."""
    return not (
        b1[2] < b2[0] or b1[0] > b2[2] or b1[3] < b2[1] or b1[1] > b2[3]
    )


class HydroATLASStore:
    """Unified reader for local GDB/Shapefile and local/GCS Parquet stores."""

    def __init__(self, active_source: str) -> None:
        """Inspect and register HydroATLAS metadata from a local or GCS path."""
        self.mode: str = 'pyogrio'
        self.available_levels: tuple[int, ...] = (MAX_LEVEL,)
        self.level_layers: dict[int, str] = {}
        self.all_gdb_fields: list[str] = []
        self.is_shapefile: bool = False
        self.layer_name: str | None = None
        self.local_path: Path | None = None

        self._in_memory_gdf: gpd.GeoDataFrame | None = None
        self._subpolygon_files: dict[str, str] = {}
        self._attr_pq_path: str | None = None
        self._attr_parquet_bytes: bytes | None = None
        self._continent_gdfs: dict[str, gpd.GeoDataFrame] = {}

        if is_gcs_path(active_source):
            self._init_gcs(active_source)
        else:
            self._init_local(Path(active_source))

    def _load_in_memory_parquet(self, source: Path | bytes) -> None:
        """Load a single GeoParquet file or buffer into an indexed GDF."""
        gdf = gpd.read_parquet(
            io.BytesIO(source) if isinstance(source, bytes) else source
        )
        gdf['HYBAS_ID'] = normalize_hybas_id_series(gdf['HYBAS_ID'])
        _ = gdf.sindex
        self._in_memory_gdf = gdf
        self.mode = 'in_memory_gdf'
        self.all_gdb_fields = [c for c in gdf.columns if c != 'geometry']

    def _init_partitioned(
        self,
        *,
        is_gcs: bool,
        attr_pq: str,
        subpoly_paths: Sequence[str],
        source_label: str,
        fs: gcsfs.GCSFileSystem | None = None,
    ) -> None:
        """Register partitioned continental GeoParquet files and schema."""
        for fpath in sorted(subpoly_paths):
            fname = PurePosixPath(fpath).name if is_gcs else Path(fpath).name
            if fname.startswith('hybas_') and fname.endswith(
                '_lev12_v1c.geoparquet'
            ):
                self._subpolygon_files[fname.split('_')[1]] = fpath
        if not self._subpolygon_files:
            raise FileNotFoundError(
                f'No hybas_*_lev12_v1c.geoparquet files found in '
                f'{source_label}.'
            )
        if is_gcs:
            if fs is None:
                raise RuntimeError(
                    'GCS filesystem must be provided for GCS mode.'
                )
            with fs.open(attr_pq, 'rb') as fp:
                schema = pq.read_schema(fp)
        else:
            schema = pq.read_schema(attr_pq)
        self.all_gdb_fields = list(schema.names)
        self._attr_pq_path = attr_pq
        self.mode = 'gcs_partitioned' if is_gcs else 'local_partitioned'

    def _init_gcs(self, active_source: str) -> None:
        """Initialize HydroATLAS metadata from a GCS URI."""
        normalized_uri = validate_gcs_uri(active_source)
        fs = gcsfs.GCSFileSystem()
        clean_src = strip_gcs_prefix(normalized_uri).rstrip('/')
        if clean_src.endswith(('.parquet', '.geoparquet')):
            if not fs.exists(clean_src):
                raise FileNotFoundError(
                    f'Cloud HydroATLAS parquet file not found at '
                    f'{active_source}.'
                )
            self._load_in_memory_parquet(
                read_bytes_from_gcs(f'gs://{clean_src}')
            )
            return

        clean_base = (
            clean_src.rsplit('/', 1)[0]
            if clean_src.endswith('.gdb')
            else clean_src
        )
        attr_pq = f'{clean_base}/hydro_atlas_lev12.parquet'
        subpoly_dir = f'{clean_base}/subpolygons'
        if not fs.exists(attr_pq) or not fs.exists(subpoly_dir):
            raise FileNotFoundError(
                f'Cloud HydroATLAS parquet files not found under '
                f'gs://{clean_base} (expected hydro_atlas_lev12.parquet and '
                'subpolygons/).'
            )
        self._init_partitioned(
            is_gcs=True,
            attr_pq=attr_pq,
            subpoly_paths=fs.ls(subpoly_dir),
            source_label=f'gs://{subpoly_dir}',
            fs=fs,
        )

    def _init_local(self, local_src: Path) -> None:
        """Initialize HydroATLAS metadata from a local path."""
        if not local_src.exists():
            raise FileNotFoundError(
                f'BasinATLAS dataset not found at {local_src}.'
            )
        self.local_path = local_src
        if str(local_src).endswith(('.parquet', '.geoparquet')):
            self._load_in_memory_parquet(local_src)
            return

        if (
            local_src.is_dir()
            and (local_src / 'hydro_atlas_lev12.parquet').exists()
            and (local_src / 'subpolygons').is_dir()
        ):
            subpoly_paths = [
                str(p)
                for p in (local_src / 'subpolygons').glob(
                    'hybas_*_lev12_v1c.geoparquet'
                )
            ]
            self._init_partitioned(
                is_gcs=False,
                attr_pq=str(local_src / 'hydro_atlas_lev12.parquet'),
                subpoly_paths=subpoly_paths,
                source_label=str(local_src / 'subpolygons'),
            )
            return

        self.mode = 'pyogrio'
        self.is_shapefile = str(local_src).endswith('.shp')
        self.layer_name = None if self.is_shapefile else 'BasinATLAS_v10_lev12'
        if self.is_shapefile:
            info = pyogrio.read_info(local_src)
        else:
            level_layers: dict[int, str] = {}
            for layer_info in pyogrio.list_layers(local_src):
                layer_name = str(layer_info[0])
                match = re.match(r'^BasinATLAS_v10_lev(\d{2})$', layer_name)
                if (
                    match
                    and MIN_LEVEL <= (lvl := int(match.group(1))) <= MAX_LEVEL
                ):
                    level_layers[lvl] = layer_name
            if MAX_LEVEL not in level_layers:
                raise ValueError(
                    "Required HydroATLAS layer 'BasinATLAS_v10_lev12' not "
                    f'found in {local_src}.'
                )
            self.level_layers = level_layers
            self.available_levels = tuple(sorted(level_layers))
            self.layer_name = level_layers[MAX_LEVEL]
            info = pyogrio.read_info(local_src, layer=self.layer_name)
        self.all_gdb_fields = list(info['fields'])

    def _read_partitioned_attrs(self, columns: Sequence[str]) -> pd.DataFrame:
        """Read requested columns from the partitioned HydroATLAS parquet."""
        if self._attr_pq_path is None:
            raise RuntimeError(
                'Partitioned HydroATLAS attribute parquet path is not set.'
            )
        dedup_cols = list(dict.fromkeys(columns))
        if self.mode == 'gcs_partitioned':
            if self._attr_parquet_bytes is None:
                logger.info(
                    'Streaming HydroATLAS attributes in memory from gs://%s...',
                    self._attr_pq_path,
                )
                self._attr_parquet_bytes = read_bytes_from_gcs(
                    f'gs://{self._attr_pq_path}'
                )
            attr_df = pq.read_table(
                io.BytesIO(self._attr_parquet_bytes),
                columns=dedup_cols,
            ).to_pandas()
        else:
            attr_df = pq.read_table(
                self._attr_pq_path, columns=dedup_cols
            ).to_pandas()
        attr_df['HYBAS_ID'] = normalize_hybas_id_series(attr_df['HYBAS_ID'])
        return attr_df

    def _get_partitioned_continent_gdf(
        self,
        cont: str,
        use_properties: Sequence[str],
        extra_columns: Sequence[str] | None = None,
    ) -> gpd.GeoDataFrame:
        """Load and merge a continental GeoParquet with HydroATLAS columns."""
        if cont not in self._continent_gdfs:
            cols_to_read = [
                'HYBAS_ID',
                *(c for c in use_properties if c != 'HYBAS_ID'),
            ]
            attr_df = self._read_partitioned_attrs(cols_to_read)
            subpoly_path = self._subpolygon_files[cont]
            if self.mode == 'gcs_partitioned':
                logger.info(
                    "Streaming HydroATLAS '%s' sub-basin geometries in memory "
                    'from gs://%s...',
                    cont,
                    subpoly_path,
                )
                gdf_sub = gpd.read_parquet(
                    io.BytesIO(read_bytes_from_gcs(f'gs://{subpoly_path}'))
                )
            else:
                gdf_sub = gpd.read_parquet(subpoly_path)

            gdf_sub['HYBAS_ID'] = normalize_hybas_id_series(gdf_sub['HYBAS_ID'])
            merged = gdf_sub[['HYBAS_ID', 'geometry']].merge(
                attr_df, on='HYBAS_ID', how='inner'
            )
            gdf_merged = gpd.GeoDataFrame(
                merged, geometry='geometry', crs=gdf_sub.crs
            )
            _ = gdf_merged.sindex
            self._continent_gdfs[cont] = gdf_merged

        base_gdf = self._continent_gdfs[cont]
        if not extra_columns:
            return base_gdf
        missing_cols = list(
            dict.fromkeys(
                c
                for c in extra_columns
                if c not in base_gdf.columns and c in self.all_gdb_fields
            )
        )
        if not missing_cols:
            return base_gdf
        extra_df = self._read_partitioned_attrs(['HYBAS_ID', *missing_cols])
        enriched = base_gdf.merge(extra_df, on='HYBAS_ID', how='left')
        return gpd.GeoDataFrame(enriched, geometry='geometry', crs=base_gdf.crs)

    def _read_partitioned_in_bbox(
        self,
        bbox: tuple[float, float, float, float],
        use_properties: Sequence[str],
        extra_columns: Sequence[str] | None,
    ) -> gpd.GeoDataFrame:
        """Read partitioned continental GeoParquet sub-basins within bbox."""
        matched_gdfs: list[gpd.GeoDataFrame] = []
        for cont in sorted(self._subpolygon_files):
            if cont in CONTINENT_BBOXES and not bboxes_intersect(
                bbox, CONTINENT_BBOXES[cont]
            ):
                continue
            gdf_cont = self._get_partitioned_continent_gdf(
                cont, use_properties, extra_columns=extra_columns
            )
            sub = gdf_cont.cx[bbox[0] : bbox[2], bbox[1] : bbox[3]].copy()
            if len(sub) > 0:
                matched_gdfs.append(sub)
        if not matched_gdfs:
            return gpd.GeoDataFrame()
        if len(matched_gdfs) == 1:
            return matched_gdfs[0]
        return gpd.GeoDataFrame(
            pd.concat(matched_gdfs, ignore_index=True),
            crs=matched_gdfs[0].crs,
        )

    def read_in_bbox(
        self,
        bbox: tuple[float, float, float, float],
        use_properties: Sequence[str],
        *,
        level: int = MAX_LEVEL,
        columns: Sequence[str] | None = None,
        extra_columns: Sequence[str] | None = None,
    ) -> gpd.GeoDataFrame:
        """Read HydroATLAS sub-basins intersecting ``bbox``."""
        if self.mode == 'in_memory_gdf':
            if self._in_memory_gdf is None:
                raise RuntimeError(
                    'In-memory HydroATLAS GeoDataFrame was not initialized.'
                )
            return self._in_memory_gdf.cx[
                bbox[0] : bbox[2], bbox[1] : bbox[3]
            ].copy()

        if self.mode in ('gcs_partitioned', 'local_partitioned'):
            return self._read_partitioned_in_bbox(
                bbox, use_properties, extra_columns
            )

        if self.local_path is None or not self.local_path.exists():
            raise FileNotFoundError(
                f'BasinATLAS dataset not found at {self.local_path}.'
            )
        read_kwargs: dict[str, Any] = {'bbox': bbox}
        if not self.is_shapefile:
            read_kwargs['layer'] = self.level_layers.get(
                level, self.layer_name or f'BasinATLAS_v10_lev{level:02d}'
            )
        if columns:
            cols_to_read = list(
                dict.fromkeys(c for c in columns if c != 'geometry')
            )
            if 'HYBAS_ID' not in cols_to_read:
                cols_to_read.insert(0, 'HYBAS_ID')
            read_kwargs['columns'] = cols_to_read
        return pyogrio.read_dataframe(self.local_path, **read_kwargs)
