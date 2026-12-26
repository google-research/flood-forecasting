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

"""Verify missing-argument errors stay explicit and include public URI hints."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

import geopandas as gpd
import pytest

from openhydronet.multimet.static_extractor import batch_runner, cli
from openhydronet.multimet.static_extractor.climate import (
    ERA5ClimateLoader,
    ERA5GriddedExtractor,
)
from openhydronet.multimet.static_extractor.extractor import (
    StaticAttributesExtractor,
)
from openhydronet.multimet.timeseries_extractors import dask_runner, runner
from openhydronet.multimet.timeseries_extractors.config import (
    DEFAULT_STORAGE_PATHS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.cpc import CPCExtractor
from openhydronet.multimet.timeseries_extractors.era5_land import (
    ERA5LandExtractor,
)
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    GriddedArchiveError,
    extract_forecast_from_archive,
    extract_nowcast_from_archive,
    format_archive_uri_hint,
)
from openhydronet.multimet.timeseries_extractors.hres import HRESExtractor
from openhydronet.multimet.timeseries_extractors.imerg import IMERGExtractor
from openhydronet.multimet.utils.public_uri_hints import (
    PUBLIC_ARCHIVE_URI_HINTS,
    PUBLIC_ERA5_CLIMATE_URI,
    PUBLIC_ERA5_LAND_ZARR_URI,
    PUBLIC_HRES_ZARR_URI,
    PUBLIC_HYDROATLAS_GDB_URI,
    PUBLIC_HYDROATLAS_URI,
)

if TYPE_CHECKING:
    from pathlib import Path

_PUBLIC_PREFIX = 'gs://open-multimet-public/'


@pytest.mark.unit
def test_public_archive_hints_registry_is_immutable() -> None:
    """Public URI hint map is immutable and lists all four hosted archives."""
    assert isinstance(PUBLIC_ARCHIVE_URI_HINTS, MappingProxyType)
    assert set(PUBLIC_ARCHIVE_URI_HINTS) == {
        'CPC',
        'ERA5_LAND',
        'HRES',
        'IMERG',
    }
    assert PUBLIC_ARCHIVE_URI_HINTS['HRES'] == PUBLIC_HRES_ZARR_URI
    with pytest.raises(TypeError):
        PUBLIC_ARCHIVE_URI_HINTS['GFS'] = 'gs://should-fail'  # type: ignore[index]


@pytest.mark.unit
@pytest.mark.parametrize(
    'product',
    [
        'CPC',
        'ERA5_LAND',
        'HRES',
        'IMERG',
        'cpc',
        'hres',
        ' imerg ',
        Product.CPC,
        Product.ERA5_LAND,
        Product.HRES,
        Product.IMERG,
    ],
)
def test_format_archive_uri_hint_hosted_products(
    product: str | Product,
) -> None:
    """Hosted gridded products receive a copy-paste example URI hint."""
    hint = format_archive_uri_hint(product)
    name = (
        product.name
        if isinstance(product, Product)
        else product.strip().upper()
    )
    expected = (
        f'{_PUBLIC_PREFIX}gridded-data-archives/{name}/daily_surface.zarr'
    )
    assert expected in hint
    if name == 'HRES':
        assert 'staged pending ECMWF redistribution clearance' in hint
        assert '0.25°' in hint
        assert 'CC-BY-4.0' in hint
        assert '--source open_data' in hint
        assert '--source wb2' in hint


@pytest.mark.unit
@pytest.mark.parametrize(
    'product',
    ['GFS', 'UNKNOWN', '', '   ', None, 123],
)
def test_format_archive_uri_hint_excludes_unlisted_products(
    product: object,
) -> None:
    """Unlisted products and non-strings must not emit a public hint."""
    assert format_archive_uri_hint(product) == ''


@pytest.mark.unit
def test_no_silent_public_bucket_defaults() -> None:
    """No runtime default storage path may point to the public bucket."""
    for paths in DEFAULT_STORAGE_PATHS.values():
        for uri in paths.values():
            assert 'open-multimet-public' not in str(uri)


@pytest.mark.unit
def test_extractors_still_require_explicit_uri_with_hint() -> None:
    """Extractors raise ValueError with example URI hints (no defaults)."""
    with pytest.raises(
        ValueError,
        match=r'gs://open-multimet-public/gridded-data-archives/CPC/daily_surface\.zarr',
    ):
        CPCExtractor(source='archive')

    with pytest.raises(
        ValueError,
        match=r'gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface\.zarr',
    ):
        IMERGExtractor(source='archive')

    era5 = ERA5LandExtractor(source='archive')
    assert era5.data_dir == ''
    with pytest.raises(
        ValueError,
        match=r'gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface\.zarr',
    ) as era5_exc:
        era5.extract_for_basins(
            gpd.GeoDataFrame(),
            start_date='2024-01-01',
            end_date='2024-01-02',
        )
    assert '))' not in str(era5_exc.value)

    with pytest.raises(
        ValueError,
        match=r'gs://open-multimet-public/gridded-data-archives/HRES/daily_surface\.zarr',
    ):
        HRESExtractor(source='archive')


@pytest.mark.unit
def test_gridded_archive_direct_extractors_emit_hints() -> None:
    """Direct archive extraction helpers emit hosted URI hints."""
    empty_gdf = gpd.GeoDataFrame(geometry=[])
    for prod in (Product.CPC, Product.IMERG, Product.ERA5_LAND):
        with pytest.raises(
            GriddedArchiveError,
            match=rf'gs://open-multimet-public/gridded-data-archives/{prod.name}/daily_surface\.zarr',
        ):
            extract_nowcast_from_archive(
                prod,
                store_uri=None,  # type: ignore[arg-type]
                basins_gdf=empty_gdf,
                start_date='2024-01-01',
                end_date='2024-01-02',
            )

    with pytest.raises(
        GriddedArchiveError,
        match=r'gs://open-multimet-public/gridded-data-archives/HRES/daily_surface\.zarr',
    ):
        extract_forecast_from_archive(
            Product.HRES,
            store_uri=None,  # type: ignore[arg-type]
            basins_gdf=empty_gdf,
            start_date='2024-01-01',
            end_date='2024-01-02',
        )


@pytest.mark.unit
def test_serial_and_dask_runners_emit_hints() -> None:
    """Shared archive resolution emits hosted URI hints for all archives."""
    for prod in ('CPC', 'IMERG', 'ERA5_LAND', 'HRES'):
        with pytest.raises(
            ValueError,
            match=rf'gs://open-multimet-public/gridded-data-archives/{prod}/daily_surface\.zarr',
        ):
            runner.resolve_product_source_and_uri(
                prod, 'archive', archive_stores={}, data_dirs={}
            )

        with pytest.raises(
            ValueError,
            match=rf'gs://open-multimet-public/gridded-data-archives/{prod}/daily_surface\.zarr',
        ):
            dask_runner.extract_product_dask(
                prod,
                basins=[],
                output_dir='unused',
                start_date='2024-01-01',
                end_date='2024-01-02',
                source='archive',
            )


@pytest.mark.unit
@pytest.mark.parametrize(
    ('extra_args', 'expected_hint'),
    [
        (['--no-download'], PUBLIC_HYDROATLAS_URI),
        ([], PUBLIC_HYDROATLAS_URI),
        (
            ['--no-download', '--gcs-gdb-uri', PUBLIC_HYDROATLAS_URI],
            PUBLIC_ERA5_CLIMATE_URI,
        ),
        (
            ['--no-download', '--gcs-gdb-uri', PUBLIC_HYDROATLAS_URI],
            PUBLIC_ERA5_LAND_ZARR_URI,
        ),
        (
            [
                '--no-download',
                '--gcs-gdb-uri',
                PUBLIC_HYDROATLAS_URI,
                '--era5-source',
                'hybas',
            ],
            PUBLIC_ERA5_CLIMATE_URI,
        ),
        (
            ['--gdb-path', 'fake.gdb', '--era5-source', 'hybas'],
            PUBLIC_ERA5_CLIMATE_URI,
        ),
        (
            [
                '--no-download',
                '--gcs-gdb-uri',
                PUBLIC_HYDROATLAS_URI,
                '--era5-source',
                'gridded',
            ],
            PUBLIC_ERA5_LAND_ZARR_URI,
        ),
        (
            [
                '--no-download',
                '--gcs-gdb-uri',
                PUBLIC_HYDROATLAS_URI,
                '--prefer-gridded-over-hybas',
            ],
            PUBLIC_ERA5_LAND_ZARR_URI,
        ),
    ],
)
def test_static_extractor_cli_missing_uris_include_hints(
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_hint: str,
) -> None:
    """Static extractor CLI validation errors remain explicit with hints."""
    argv = ['--input', 'b.geojson', '--output', 'o.csv', *extra_args]
    with pytest.raises(SystemExit):
        cli.parse_args(argv)
    assert expected_hint in capsys.readouterr().err


@pytest.mark.unit
def test_static_extractor_python_and_batch_errors_include_hints(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Static extractor Python classes and batch CLI include Tier A hints."""
    with pytest.raises(ValueError, match=PUBLIC_HYDROATLAS_URI):
        StaticAttributesExtractor(no_download=True)

    with pytest.raises(ValueError, match=PUBLIC_HYDROATLAS_URI):
        StaticAttributesExtractor(no_download=False)

    missing_gdb = tmp_path / 'missing.gdb'
    with pytest.raises(FileNotFoundError, match=PUBLIC_HYDROATLAS_GDB_URI):
        StaticAttributesExtractor(gdb_path=missing_gdb)

    with pytest.raises(ValueError, match=PUBLIC_ERA5_CLIMATE_URI):
        ERA5ClimateLoader(no_download=True)

    with pytest.raises(ValueError, match=PUBLIC_ERA5_CLIMATE_URI):
        ERA5ClimateLoader(no_download=False)

    with pytest.raises(ValueError, match=PUBLIC_ERA5_LAND_ZARR_URI):
        ERA5GriddedExtractor('')

    with pytest.raises(SystemExit):
        batch_runner.parse_args(
            [
                '--input-files',
                'b.geojson',
                '--output-dir',
                'out',
                '--no-download',
            ]
        )
    assert PUBLIC_HYDROATLAS_URI in capsys.readouterr().err
