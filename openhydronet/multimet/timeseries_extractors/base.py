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

"""Abstract base class for MultiMet forcing extractors."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any

from openhydronet.multimet.timeseries_extractors.config import (
    PRODUCT_BANDS,
    PRODUCT_TYPES,
    Product,
)

if TYPE_CHECKING:
    from typing import Self

    import geopandas as gpd
    import pandas as pd
    import xarray as xr

    from openhydronet.multimet.utils.zonal import ZonalWeightMatrix


class BaseExtractor(abc.ABC):
    """Abstract base class for all MultiMet forcing extractors."""

    def __init__(self, product: Product, data_dir: str | None = None):
        """Initialize the extractor for a given product and optional source."""
        self.product = product
        self.product_type = PRODUCT_TYPES[product]
        self.expected_bands = PRODUCT_BANDS[product]
        self.data_dir = data_dir

    def close(self) -> None:  # noqa: B027 - optional hook for subclasses
        """Release any resources held by the extractor."""

    def __enter__(self) -> Self:
        """Enter context manager and return ``self``."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close extractor resources on context-manager exit."""
        self.close()

    @abc.abstractmethod
    def extract_for_basins(
        self,
        basins_gdf: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        weights_matrix: ZonalWeightMatrix | None = None,
        use_bounding_box: bool = True,  # noqa: FBT001, FBT002 - positional flag
        **kwargs: Any,  # noqa: ANN401 - extractor-specific passthrough options
    ) -> xr.Dataset:
        """Extract forcing data for all basins in ``basins_gdf``.

        Args:
            basins_gdf: GeoDataFrame indexed by basin ID with geometry in
                EPSG:4326.
            start_date: Optional inclusive start date filter.
            end_date: Optional inclusive end date filter.
            weights_matrix: Optional precomputed ``ZonalWeightMatrix``.
            use_bounding_box: Whether to slice raster grids to basin bounds.
            **kwargs: Additional extractor-specific keyword arguments.

        Returns:
            An ``xr.Dataset`` conforming to the MultiMet schema for
            ``self.product``.
        """
