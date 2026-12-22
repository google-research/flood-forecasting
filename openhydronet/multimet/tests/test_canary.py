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

"""Canaries for the upstream feeds the gridded archive builders depend on."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import requests

from openhydronet.multimet.gridded_archive_builders import (
    build_cpc_archive as cpc_module,
)
from openhydronet.multimet.gridded_archive_builders import (
    build_imerg_archive as imerg_module,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.canary

MIN_FINITE_FRACTION = 0.05


def _assert_cpc_field_is_live(values: np.ndarray) -> None:
    """Assert an extracted CPC precipitation field contains plausible data."""
    finite = float(np.isfinite(values).mean())
    assert finite >= MIN_FINITE_FRACTION, (
        f'cpc_precipitation: only {finite:.1%} of cells are finite. '
        'The upstream source is probably returning nothing.'
    )
    finite_values = values[np.isfinite(values)]
    observed_low = float(finite_values.min())
    observed_high = float(finite_values.max())
    assert observed_low >= 0.0, (
        f'cpc_precipitation: observed min {observed_low:.4g} < 0 mm/day.'
    )
    assert observed_high <= 2000.0, (
        f'cpc_precipitation: observed max {observed_high:.4g} > 2000 mm/day.'
    )


class TestNoaaPslCpc:
    """Canaries for the NOAA PSL CPC precipitation feed."""

    def test_yearly_file_is_published(self) -> None:
        """Verify previous year's NOAA PSL CPC NetCDF is published."""
        year = datetime.datetime.now(datetime.UTC).date().year - 1
        url = cpc_module.NOAA_PSL_URL_TEMPLATE.format(year=year)
        response = requests.head(
            url,
            headers={'User-Agent': 'OpenHydroNet/2.0 (Google Research)'},
            timeout=120,
        )
        assert response.status_code == 200
        size = int(response.headers.get('Content-Length', 0))

        assert size > 1024 * 1024, f'{url} is only {size} bytes.'

    def test_yearly_netcdf_still_matches_expected_layout(
        self, tmp_path: Path
    ) -> None:
        """Verify live NOAA PSL NetCDF still matches standardized schema."""
        year = datetime.datetime.now(datetime.UTC).date().year - 1
        path = cpc_module.ensure_psl_cpc_netcdf(year, cache_dir=str(tmp_path))

        dataset = cpc_module.process_cpc_netcdf_to_dataset(
            path,
            target_start_date=pd.Timestamp(f'{year}-06-01'),
            target_end_date=pd.Timestamp(f'{year}-06-03'),
        )
        assert dataset is not None, 'no dates survived the filter'

        assert cpc_module.CPC_VARIABLE in dataset
        assert dataset.sizes['latitude'] == len(cpc_module.CPC_LATS)
        assert dataset.sizes['longitude'] == len(cpc_module.CPC_LONS)

        latitudes = dataset['latitude'].to_numpy()
        longitudes = dataset['longitude'].to_numpy()
        assert np.all(np.diff(latitudes) > 0), 'latitude is no longer ascending'
        assert longitudes.min() >= -180.0
        assert longitudes.max() < 180.0

        _assert_cpc_field_is_live(dataset[cpc_module.CPC_VARIABLE].to_numpy())


class TestNasaCmrImerg:
    """Canaries for the NASA Earthdata CMR IMERG V07 granule discovery feed."""

    def test_half_hourly_cmr_returns_48_granules(self) -> None:
        """Verify CMR returns 48 half-hourly IMERG V07 granules for a day."""
        urls = imerg_module.query_cmr_granules(
            imerg_module.IMERG_HHR_SHORT_NAME, pd.Timestamp('2024-06-01')
        )
        assert len(urls) == 48
        assert all(url.endswith(('.RT-H5', '.HDF5')) for url in urls)

    def test_daily_cmr_returns_granule(self) -> None:
        """Verify CMR returns a single daily IMERG V07 NetCDF-4 granule."""
        urls = imerg_module.query_cmr_granules(
            imerg_module.IMERG_DAILY_SHORT_NAME, pd.Timestamp('2024-06-01')
        )
        assert len(urls) == 1
        assert urls[0].endswith('.nc4')


class TestDynamicalCatalog:
    """Canaries for the dynamical.org Icechunk catalog feeds."""

    def test_catalog_contains_all_supported_datasets(self) -> None:
        """Verify dynamical.org catalog advertises all supported datasets."""
        from openhydronet.multimet.timeseries_extractors.dynamical import (  # noqa: PLC0415
            DYNAMICAL_FORECAST_DATASETS,
            DynamicalIMERGExtractor,
            list_catalog_datasets,
        )

        available = set(list_catalog_datasets())
        for _, dataset_id, _, _, _ in DYNAMICAL_FORECAST_DATASETS.values():
            assert dataset_id in available
        assert DynamicalIMERGExtractor.DEFAULT_DATASET_ID in available

    def test_live_gfs_and_dynamical_imerg_extraction(self) -> None:
        """Verify live extraction from dynamical.org GFS/AIFS/GEFS/IMERG."""
        import geopandas as gpd  # noqa: PLC0415
        from shapely.geometry import box  # noqa: PLC0415

        from openhydronet.multimet.timeseries_extractors.dynamical import (  # noqa: PLC0415
            AIFSExtractor,
            DynamicalIMERGExtractor,
            GEFSExtractor,
            GFSExtractor,
        )

        gdf = gpd.GeoDataFrame(
            {
                'basin_id': ['canary_basin'],
                'geometry': [box(-120.5, 38.5, -120.0, 39.0)],
            },
            crs='EPSG:4326',
        ).set_index('basin_id')

        gfs = GFSExtractor(lead_days=2)
        gfs_ds = gfs.extract_for_basins(
            gdf, start_date='2025-06-01', end_date='2025-06-01'
        )
        assert np.all(np.isfinite(gfs_ds['gfs_total_precipitation'].to_numpy()))
        assert np.all(np.isfinite(gfs_ds['gfs_temperature_2m_max'].to_numpy()))
        assert np.all(np.isfinite(gfs_ds['gfs_temperature_2m_min'].to_numpy()))

        aifs = AIFSExtractor(lead_days=2)
        aifs_ds = aifs.extract_for_basins(
            gdf, start_date='2025-06-01', end_date='2025-06-01'
        )
        assert np.all(
            np.isfinite(aifs_ds['aifs_total_precipitation'].to_numpy())
        )

        gefs = GEFSExtractor(lead_days=2, include_ensemble_members=True)
        gefs_ds = gefs.extract_for_basins(
            gdf, start_date='2025-06-01', end_date='2025-06-01'
        )
        assert np.all(
            np.isfinite(gefs_ds['gefs_total_precipitation_mean'].to_numpy())
        )
        assert np.all(
            np.isfinite(gefs_ds['gefs_total_precipitation_ensemble'].to_numpy())
        )

        imerg = DynamicalIMERGExtractor(batch_days=1)
        imerg_ds = imerg.extract_for_basins(
            gdf, start_date='2025-06-01', end_date='2025-06-01'
        )
        assert np.all(
            np.isfinite(imerg_ds['dynamical_imerg_precipitation'].to_numpy())
        )
