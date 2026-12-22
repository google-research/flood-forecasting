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

"""Extractor for ECMWF ERA5-Land Daily Surface Reanalysis (0.1 deg, 39 bands).

By design, ``ERA5LandExtractor`` reads **exclusively** from a user-supplied
ERA5-Land gridded Zarr archive (e.g.
``gs://<your-bucket>/gridded-data-archives/ERA5_LAND/daily_surface.zarr``).
Direct extraction from third-party/upstream sources (such as WeatherBench 2's
0.25 deg atmospheric ERA5 store) is intentionally disabled to prevent silent
model/resolution substitution.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, override

import numpy as np

from openhydronet.multimet.timeseries_extractors._common import (
    normalize_source_mode,
    normalize_utc_date,
)
from openhydronet.multimet.timeseries_extractors.base import BaseExtractor
from openhydronet.multimet.timeseries_extractors.config import Product
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    extract_nowcast_from_archive,
)

if TYPE_CHECKING:
    import geopandas as gpd
    import pandas as pd
    import xarray as xr

    from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

logger = logging.getLogger(__name__)

# Standard ERA5-Land 0.1 deg grid: 1801 lats (-90..90) x 3600 lons (-180..179.9)
ERA5_LAND_LATS = np.linspace(-90.0, 90.0, 1801, dtype=np.float64)
ERA5_LAND_LATS.setflags(write=False)
ERA5_LAND_LONS = np.linspace(-180.0, 179.9, 3600, dtype=np.float64)
ERA5_LAND_LONS.setflags(write=False)


class ERA5LandExtractor(BaseExtractor):
    """Extractor for ECMWF ERA5-Land Reanalysis (0.1 deg, 39 bands).

    Reads exclusively from a user-supplied ERA5-Land gridded Zarr archive.
    """

    def __init__(
        self,
        data_dir: str | None = None,
        source: str = 'archive',
    ):
        """Initialize the archive-only ERA5-Land extractor."""
        super().__init__(Product.ERA5_LAND, data_dir)
        self.source = normalize_source_mode(
            Product.ERA5_LAND, source, data_dir=data_dir
        )
        self.data_dir = str(data_dir).strip() if data_dir is not None else ''

    @property
    def lats(self) -> np.ndarray:
        """Return the canonical 0.1-degree ERA5-Land latitude coordinates."""
        return ERA5_LAND_LATS

    @property
    def lons(self) -> np.ndarray:
        """Return the canonical 0.1-degree ERA5-Land longitude coordinates."""
        return ERA5_LAND_LONS

    def _require_archive_uri(self) -> str:
        """Return the explicit archive URI or raise ``ValueError``."""
        if not self.data_dir:
            raise ValueError(
                'ERA5LandExtractor requires an explicit gridded archive Zarr '
                'URI or path via data_dir (or --archive-store '
                'ERA5_LAND=<URI>). Default or fallback paths are not '
                'permitted.'
            )
        return self.data_dir

    def extract_day(
        self,
        dt: str | pd.Timestamp,
        basins_gdf: gpd.GeoDataFrame,
        matrix: ZonalWeightMatrix | None = None,
        weights_dict: (
            dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None
        ) = None,
    ) -> dict[str, np.ndarray]:
        """Extract 1 day of ERA5-Land across basins from the archive."""
        del weights_dict
        uri = self._require_archive_uri()
        dt_ts = normalize_utc_date(dt)
        ds_day = extract_nowcast_from_archive(
            Product.ERA5_LAND,
            uri,
            basins_gdf,
            start_date=dt_ts,
            end_date=dt_ts,
            weights_matrix=matrix,
            use_bounding_box=True,
        )
        return {
            var: ds_day[var].to_numpy()[:, 0].astype(np.float32)
            for var in ds_day.data_vars
        }

    @override
    def extract_for_basins(
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,
        **kwargs: object,
    ) -> xr.Dataset:
        """Extract ERA5-Land daily surface variables from the archive."""
        del kwargs
        uri = self._require_archive_uri()
        if start_date is None or end_date is None:
            raise ValueError(
                'ERA5LandExtractor.extract_for_basins requires both '
                'start_date and end_date to be explicitly provided.'
            )
        return extract_nowcast_from_archive(
            Product.ERA5_LAND,
            uri,
            basins_gdf,
            start_date=start_date,
            end_date=end_date,
            weights_matrix=weights_matrix,
            use_bounding_box=use_bounding_box,
        )
