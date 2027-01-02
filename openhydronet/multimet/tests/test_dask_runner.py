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

"""Unit and integration tests for MultiMet Dask and serial runners."""

from __future__ import annotations

import os
import pathlib
import tempfile
from typing import TYPE_CHECKING

import distributed
import fsspec
import fsspec.config
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely.geometry
import xarray as xr
import zarr

from openhydronet.multimet.tests.conftest import write_psl_netcdf
from openhydronet.multimet.timeseries_extractors.config import (
    PRODUCT_BANDS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.dask_runner import (
    _build_parser as build_dask_parser,
)
from openhydronet.multimet.timeseries_extractors.dask_runner import (
    extract_multimet_dask,
    extract_product_dask,
)
from openhydronet.multimet.timeseries_extractors.dask_runner import (
    main as dask_main,
)
from openhydronet.multimet.timeseries_extractors.runner import (
    _build_parser as build_serial_parser,
)
from openhydronet.multimet.timeseries_extractors.runner import (
    extract_multimet_serial,
)
from openhydronet.multimet.timeseries_extractors.runner import (
    main as serial_main,
)
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
    check_zarr_store_exists,
    remove_store_path,
)
from openhydronet.multimet.utils.gcs import (
    auto_detect_gcp_project,
    configure_gcp_project,
)
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Self

pytestmark = pytest.mark.unit


@pytest.fixture(scope='module', autouse=True)
def seeded_cpc_cache() -> Iterator[pathlib.Path]:
    """Seed a synthetic CPC 2020 NetCDF under XDG_CACHE_HOME for tests."""
    prev_xdg = os.environ.get('XDG_CACHE_HOME')
    with tempfile.TemporaryDirectory() as tmp_xdg:
        cpc_cache = pathlib.Path(tmp_xdg) / 'openhydronet' / 'cpc'
        cpc_cache.mkdir(parents=True, exist_ok=True)
        write_psl_netcdf(
            cpc_cache,
            2020,
            pd.date_range('2020-01-01', '2020-01-10', freq='D'),
        )
        os.environ['XDG_CACHE_HOME'] = tmp_xdg
        try:
            yield cpc_cache
        finally:
            if prev_xdg is None:
                os.environ.pop('XDG_CACHE_HOME', None)
            else:
                os.environ['XDG_CACHE_HOME'] = prev_xdg


@pytest.fixture(scope='module')
def dask_client(
    seeded_cpc_cache: pathlib.Path,
) -> Iterator[distributed.Client]:
    """Create a 2-worker local Dask cluster inheriting the seeded CPC cache."""
    del seeded_cpc_cache
    with tempfile.TemporaryDirectory(prefix='test_dask_scratch_') as scratch:
        cluster = distributed.LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=True,
            dashboard_address=None,
            local_directory=scratch,
            env={'XDG_CACHE_HOME': os.environ['XDG_CACHE_HOME']},
        )
        client = distributed.Client(cluster)
        try:
            yield client
        finally:
            client.close()
            cluster.close()


def test_dask_concurrent_direct_writes_nowcast(
    dask_client: distributed.Client,
    tmp_path: pathlib.Path,
) -> None:
    """Verify multiple Dask workers concurrently write nowcast days to Zarr."""
    writer = MultiMetZarrWriter(tmp_path)
    basins = [f'basin_{i}' for i in range(25)]
    dates = pd.date_range('2020-01-01', periods=10, freq='D')
    store_path = writer.initialize_zarr_store(Product.CPC, basins, list(dates))

    def _write_day(day_idx: int) -> int:
        z = zarr.open_group(store_path, mode='r+')
        vals = np.full(len(basins), float(day_idx * 10 + 1), dtype=np.float32)
        z['cpc_precipitation'][:, day_idx] = vals
        return day_idx

    futures = [dask_client.submit(_write_day, i) for i in range(10)]
    results = [f.result() for f in futures]
    assert len(results) == 10

    writer.consolidate_metadata(Product.CPC)

    with xr.open_zarr(store_path) as ds:
        for day_idx in range(10):
            expected = float(day_idx * 10 + 1)
            actual = ds['cpc_precipitation'].to_numpy()[:, day_idx]
            assert np.all(actual == expected), f'Mismatch at day {day_idx}'


def test_dask_concurrent_direct_writes_forecast(
    dask_client: distributed.Client,
    tmp_path: pathlib.Path,
) -> None:
    """Verify multiple Dask workers concurrently write 3D forecast days."""
    writer = MultiMetZarrWriter(tmp_path)
    basins = [f'gauge_{i}' for i in range(15)]
    dates = pd.date_range('2021-06-01', periods=6, freq='D')
    store_path = writer.initialize_zarr_store(Product.HRES, basins, list(dates))

    def _write_forecast_day(day_idx: int) -> int:
        z = zarr.open_group(store_path, mode='r+')
        for band in PRODUCT_BANDS[Product.HRES]:
            vals = np.full(
                (len(basins), 10), float(day_idx + 0.5), dtype=np.float32
            )
            z[band][:, day_idx, :] = vals
        return day_idx

    futures = [dask_client.submit(_write_forecast_day, i) for i in range(6)]
    results = [f.result() for f in futures]
    assert len(results) == 6

    writer.consolidate_metadata(Product.HRES)

    with xr.open_zarr(store_path) as ds:
        for band in PRODUCT_BANDS[Product.HRES]:
            for day_idx in range(6):
                expected = float(day_idx + 0.5)
                actual = ds[band].to_numpy()[:, day_idx, :]
                assert np.all(actual == expected), (
                    f'Mismatch in {band} at day {day_idx}'
                )


def test_dask_cpc_numerical_equivalence_with_serial(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify Dask parallel extraction matches serial extraction exactly."""
    dir_serial = tmp_path / 'serial'
    dir_dask = tmp_path / 'dask'

    stores_serial = extract_multimet_serial(
        basins=us_basins_geojson_path,
        output_dir=dir_serial,
        products=['CPC'],
        start_date='2020-01-01',
        end_date='2020-01-02',
        source='public',
    )
    store_dask = extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=dir_dask,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        use_bounding_box=True,
    )

    with (
        xr.open_zarr(stores_serial['CPC']) as ds_s,
        xr.open_zarr(store_dask) as ds_d,
    ):
        assert list(ds_s['basin'].to_numpy()) == list(ds_d['basin'].to_numpy())
        assert len(ds_s['date']) == len(ds_d['date'])
        val_s = ds_s['cpc_precipitation'].to_numpy()
        val_d = ds_d['cpc_precipitation'].to_numpy()
        np.testing.assert_allclose(
            val_s, val_d, rtol=1e-5, atol=1e-5, equal_nan=True
        )
        assert float(np.nanmax(np.abs(val_s - val_d))) == 0.0


def test_dask_resumption_skips_completed_chunks(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify resume=True detects existing chunks and skips re-computation."""
    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-03',
        client=dask_client,
        source='public',
        use_bounding_box=True,
        overwrite=True,
    )

    store_path = MultiMetZarrWriter(tmp_path).get_store_path(Product.CPC)
    with xr.open_zarr(store_path) as ds1:
        val1 = ds1['cpc_precipitation'].to_numpy().copy()
    assert val1.shape == (5, 3)
    assert np.all(~np.isnan(val1))

    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-03',
        client=dask_client,
        source='public',
        use_bounding_box=True,
        resume=True,
    )

    with xr.open_zarr(store_path) as ds2:
        np.testing.assert_array_equal(val1, ds2['cpc_precipitation'].to_numpy())


def test_dask_multi_file_basins(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify Dask pipeline runs smoothly with multiple basin files."""
    full_gdf = gpd.read_file(str(us_basins_geojson_path))
    p1 = tmp_path / 'part1.geojson'
    p2 = tmp_path / 'part2.geojson'
    full_gdf.iloc[:2].to_file(str(p1), driver='GeoJSON')
    full_gdf.iloc[2:].to_file(str(p2), driver='GeoJSON')

    out_dir = tmp_path / 'zarr_out'
    out_dir.mkdir()

    store_path = extract_product_dask(
        product='CPC',
        basins=[str(p1), str(p2)],
        output_dir=out_dir,
        start_date='2020-01-01',
        end_date='2020-01-01',
        client=dask_client,
        source='public',
        use_bounding_box=True,
        overwrite=True,
    )

    with xr.open_zarr(store_path) as ds:
        assert len(ds['basin']) == 5
        assert ds['cpc_precipitation'].shape == (5, 1)
        assert np.all(~np.isnan(ds['cpc_precipitation'].to_numpy()))


def test_dask_store_exists_and_overwrite_fsspec(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify check_zarr_store_exists and remove_store_path locally/remote."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        zarr_writer,
    )
    from openhydronet.multimet.utils import storage  # noqa: PLC0415

    orig_resolve = storage.resolve_zarr_target

    def _resolve_with_memory(target: str) -> tuple[str, bool]:
        if target.startswith('memory://'):
            return target, True
        return orig_resolve(target)

    monkeypatch.setattr(storage, 'resolve_zarr_target', _resolve_with_memory)
    monkeypatch.setattr(
        zarr_writer, 'resolve_zarr_target', _resolve_with_memory
    )
    local_store = tmp_path / 'local_test.zarr'
    assert not check_zarr_store_exists(local_store)
    local_store.mkdir()
    (local_store / 'zarr.json').write_text('{}', encoding='utf-8')
    assert check_zarr_store_exists(local_store)
    remove_store_path(local_store)
    assert not check_zarr_store_exists(local_store)

    remote_store = 'memory://test_bucket/remote_test.zarr'
    fs_remote, remote_path = fsspec.core.url_to_fs(remote_store)
    if fs_remote.exists(remote_path):
        fs_remote.rm(remote_path, recursive=True)
    assert not check_zarr_store_exists(remote_store)
    fs_remote.makedirs(remote_path, exist_ok=True)
    fs_remote.touch(f'{remote_path}/zarr.json')
    assert check_zarr_store_exists(remote_store)
    remove_store_path(remote_store)
    assert not check_zarr_store_exists(remote_store)


def test_gcp_project_autodetection_and_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Test GCP project autodetection precedence and fsspec configuration."""
    assert auto_detect_gcp_project('explicit-proj-123') == 'explicit-proj-123'

    for key in (
        'GOOGLE_CLOUD_PROJECT',
        'GOOGLE_CLOUD_QUOTA_PROJECT',
        'CLOUDSDK_CORE_PROJECT',
        'GCP_PROJECT',
        'GCLOUD_PROJECT',
    ):
        monkeypatch.delenv(key, raising=False)

    cfg_dir = tmp_path / 'gcloud'
    (cfg_dir / 'configurations').mkdir(parents=True)
    (cfg_dir / 'active_config').write_text('custom\n', encoding='utf-8')
    (cfg_dir / 'configurations' / 'config_custom').write_text(
        '[core]\nproject = ini-proj-321\n', encoding='utf-8'
    )
    monkeypatch.setenv('CLOUDSDK_CONFIG', str(cfg_dir))
    assert auto_detect_gcp_project() == 'ini-proj-321'

    monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'env-proj-456')
    assert auto_detect_gcp_project() == 'env-proj-456'

    proj = configure_gcp_project('configured-proj-789')
    assert proj == 'configured-proj-789'
    assert os.environ.get('GOOGLE_CLOUD_PROJECT') == 'configured-proj-789'
    assert 'GOOGLE_CLOUD_QUOTA_PROJECT' not in os.environ
    assert (
        fsspec.config.conf.get('gs', {}).get('project') == 'configured-proj-789'
    )
    assert (
        fsspec.config.conf.get('gcs', {}).get('project')
        == 'configured-proj-789'
    )


def test_dask_append_dates_nowcast(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify Dask extends an existing store with new dates when append=True."""
    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        use_bounding_box=True,
    )

    store_path = MultiMetZarrWriter(tmp_path).get_store_path(Product.CPC)
    with xr.open_zarr(store_path) as ds1:
        assert ds1['cpc_precipitation'].shape == (5, 2)
        val1 = ds1['cpc_precipitation'].to_numpy().copy()

    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-03',
        client=dask_client,
        source='public',
        use_bounding_box=True,
        append=True,
    )

    with xr.open_zarr(store_path) as ds2:
        assert ds2['cpc_precipitation'].shape == (5, 3)
        np.testing.assert_array_equal(
            ds2['cpc_precipitation'].to_numpy()[:, :2], val1
        )
        assert np.all(~np.isnan(ds2['cpc_precipitation'].to_numpy()[:, 2]))


def test_dask_append_basins_nowcast(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify Dask appends new basins across existing store dates."""
    full_gdf = gpd.read_file(str(us_basins_geojson_path))
    p_initial = tmp_path / 'basins_init.geojson'
    p_new = tmp_path / 'basins_new.geojson'
    full_gdf.iloc[:2].to_file(str(p_initial), driver='GeoJSON')
    full_gdf.iloc[2:].to_file(str(p_new), driver='GeoJSON')

    out_dir = tmp_path / 'zarr_out'
    extract_product_dask(
        product='CPC',
        basins=p_initial,
        output_dir=out_dir,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        use_bounding_box=True,
    )

    store_path = MultiMetZarrWriter(out_dir).get_store_path(Product.CPC)
    with xr.open_zarr(store_path) as ds1:
        assert ds1['cpc_precipitation'].shape == (2, 2)
        init_basins = list(ds1['basin'].to_numpy())

    extract_product_dask(
        product='CPC',
        basins=p_new,
        output_dir=out_dir,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        use_bounding_box=True,
        append=True,
    )

    with xr.open_zarr(store_path) as ds2:
        assert ds2['cpc_precipitation'].shape == (5, 2)
        all_basins = list(ds2['basin'].to_numpy())
        assert all_basins[:2] == init_basins
        assert len(all_basins) == 5
        assert np.all(~np.isnan(ds2['cpc_precipitation'].to_numpy()))


def test_dask_reject_simultaneous_2d_expansion(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify Dask raises ValueError on simultaneous basin + date expansion."""
    full_gdf = gpd.read_file(str(us_basins_geojson_path))
    p_initial = tmp_path / 'basins_init.geojson'
    p_new = tmp_path / 'basins_new.geojson'
    full_gdf.iloc[:2].to_file(str(p_initial), driver='GeoJSON')
    full_gdf.iloc[2:].to_file(str(p_new), driver='GeoJSON')

    out_dir = tmp_path / 'zarr_out'
    extract_product_dask(
        product='CPC',
        basins=p_initial,
        output_dir=out_dir,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        use_bounding_box=True,
    )

    with pytest.raises(
        ValueError, match=r'Cannot append both new basins .* and new dates'
    ):
        extract_product_dask(
            product='CPC',
            basins=p_new,
            output_dir=out_dir,
            start_date='2020-01-01',
            end_date='2020-01-04',
            client=dask_client,
            source='public',
            use_bounding_box=True,
        )


def test_dask_automatic_append_without_flag(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify omitting append=True still appends new dates automatically."""
    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        use_bounding_box=True,
    )

    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-03',
        client=dask_client,
        source='public',
        use_bounding_box=True,
    )

    store_path = MultiMetZarrWriter(tmp_path).get_store_path(Product.CPC)
    with xr.open_zarr(store_path) as ds:
        assert ds['cpc_precipitation'].shape == (5, 3)
        assert np.all(~np.isnan(ds['cpc_precipitation'].to_numpy()))


def test_dask_prepend_dates_and_overlap_nowcast(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify Dask prepends earlier dates and preserves existing dates."""
    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-02',
        end_date='2020-01-03',
        client=dask_client,
        source='public',
        use_bounding_box=True,
    )

    store_path = MultiMetZarrWriter(tmp_path).get_store_path(Product.CPC)
    with xr.open_zarr(store_path) as ds1:
        assert ds1['cpc_precipitation'].shape == (5, 2)
        val_jan3 = ds1['cpc_precipitation'].to_numpy()[:, 1].copy()

    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        use_bounding_box=True,
    )

    with xr.open_zarr(store_path) as ds2:
        assert ds2['cpc_precipitation'].shape == (5, 3)
        dates_str = [
            pd.to_datetime(d).strftime('%Y-%m-%d')
            for d in ds2['date'].to_numpy()
        ]
        assert dates_str == ['2020-01-01', '2020-01-02', '2020-01-03']
        assert np.all(~np.isnan(ds2['cpc_precipitation'].to_numpy()))
        np.testing.assert_array_equal(
            ds2['cpc_precipitation'].to_numpy()[:, 2], val_jan3
        )


def test_dask_rewrite_dates_nowcast(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify resume=False rewrites existing dates without overwrite=True."""
    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        use_bounding_box=True,
    )

    store_path = MultiMetZarrWriter(tmp_path).get_store_path(Product.CPC)
    with xr.open_zarr(store_path) as ds1:
        val1 = ds1['cpc_precipitation'].to_numpy().copy()

    extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        use_bounding_box=True,
        resume=False,
    )

    with xr.open_zarr(store_path) as ds2:
        assert ds2['cpc_precipitation'].shape == (5, 2)
        assert np.all(~np.isnan(ds2['cpc_precipitation'].to_numpy()))
        np.testing.assert_allclose(
            ds2['cpc_precipitation'].to_numpy(), val1, rtol=1e-5, atol=1e-5
        )


def test_dask_weights_cache_mismatch_recomputes_and_append_validation(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Verify mismatched weights_cache recomputes and append checks fire."""
    with pytest.raises(ValueError, match=r'overwrite=True and append=True'):
        extract_product_dask(
            product='CPC',
            basins=us_basins_geojson_path,
            output_dir=tmp_path / 'conflict',
            start_date='2020-01-01',
            end_date='2020-01-01',
            client=dask_client,
            overwrite=True,
            append=True,
        )

    with pytest.raises(FileNotFoundError, match=r'Cannot append'):
        extract_product_dask(
            product='CPC',
            basins=us_basins_geojson_path,
            output_dir=tmp_path / 'missing_append',
            start_date='2020-01-01',
            end_date='2020-01-01',
            client=dask_client,
            append=True,
        )

    wrong_gdf = gpd.GeoDataFrame(
        {'geometry': [shapely.geometry.box(-80.0, 35.0, -79.0, 36.0)]},
        index=pd.Index(['wrong_basin'], name='basin'),
        crs='EPSG:4326',
    )
    wrong_weights = ZonalWeightMatrix.from_geodataframe(
        wrong_gdf,
        np.array([35.5], dtype=np.float64),
        np.array([-79.5], dtype=np.float64),
        cell_res_lat=1.0,
        cell_res_lon=1.0,
    )
    bad_cache = tmp_path / 'mismatched_weights.npz'
    wrong_weights.save(str(bad_cache))

    store_path = extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=tmp_path / 'recomputed_out',
        start_date='2020-01-01',
        end_date='2020-01-01',
        client=dask_client,
        source='public',
        weights_cache=str(bad_cache),
        overwrite=True,
    )
    with xr.open_zarr(store_path) as ds:
        assert ds['cpc_precipitation'].shape == (5, 1)
        assert np.all(np.isfinite(ds['cpc_precipitation'].to_numpy()))


def test_dask_reordered_basins_preserve_values_and_subset_raises(
    dask_client: distributed.Client,
    us_basins_gdf: gpd.GeoDataFrame,
    tmp_path: pathlib.Path,
) -> None:
    """Verify B1: reordered basins never scramble values; subset raises."""
    # Seed initial 2-day store in canonical order.
    store_path = extract_product_dask(
        product='CPC',
        basins=us_basins_gdf,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
        overwrite=True,
    )
    # Reference full 3-day extraction in canonical order.
    ref_dir = tmp_path / 'ref'
    ref_store = extract_product_dask(
        product='CPC',
        basins=us_basins_gdf,
        output_dir=ref_dir,
        start_date='2020-01-01',
        end_date='2020-01-03',
        client=dask_client,
        source='public',
        overwrite=True,
    )

    # Strict subset of basins on an existing store must raise ValueError.
    with pytest.raises(ValueError, match=r'strict subset of basins'):
        extract_product_dask(
            product='CPC',
            basins=us_basins_gdf.iloc[:3],
            output_dir=tmp_path,
            start_date='2020-01-01',
            end_date='2020-01-03',
            client=dask_client,
            source='public',
            append=True,
        )

    # Reversed basin order must reindex to store order and match reference.
    reversed_gdf = us_basins_gdf.iloc[::-1]
    extract_product_dask(
        product='CPC',
        basins=reversed_gdf,
        output_dir=tmp_path,
        start_date='2020-01-01',
        end_date='2020-01-03',
        client=dask_client,
        source='public',
        append=True,
    )

    with (
        xr.open_zarr(store_path) as ds_out,
        xr.open_zarr(ref_store) as ds_ref,
    ):
        assert list(ds_out['basin'].to_numpy()) == list(
            ds_ref['basin'].to_numpy()
        )
        np.testing.assert_allclose(
            ds_out['cpc_precipitation'].to_numpy(),
            ds_ref['cpc_precipitation'].to_numpy(),
            rtol=1e-5,
            atol=1e-5,
        )


def test_dask_rejects_earthdata_secrets_unconditionally(
    us_basins_gdf: gpd.GeoDataFrame,
    tmp_path: pathlib.Path,
) -> None:
    """Verify S1/I6: passing Earthdata secrets raises locally and remotely."""
    with pytest.raises(
        ValueError, match=r'Refusing to serialize earthdata_password'
    ):
        extract_product_dask(
            product='IMERG',
            basins=us_basins_gdf,
            output_dir=tmp_path,
            start_date='2020-01-01',
            end_date='2020-01-01',
            dask_scheduler='tcp://127.0.0.1:8786',
            earthdata_token='secret-token',  # noqa: S106 - synthetic test value
        )

    # Local Dask (no dask_scheduler) must also reject Earthdata secrets.
    with pytest.raises(
        ValueError, match=r'Refusing to serialize earthdata_password'
    ):
        extract_product_dask(
            product='IMERG',
            basins=us_basins_gdf,
            output_dir=tmp_path,
            start_date='2020-01-01',
            end_date='2020-01-01',
            earthdata_token='secret-token',  # noqa: S106 - synthetic test value
        )

    with pytest.raises(
        ValueError, match=r'Refusing to serialize earthdata_password'
    ):
        extract_multimet_dask(
            basins=us_basins_gdf,
            output_dir=tmp_path,
            products=['IMERG'],
            start_date='2020-01-01',
            end_date='2020-01-01',
            earthdata_password='secret-password',  # noqa: S106 - synthetic test
        )


def test_cli_defaults_and_upfront_validation_without_spawning_cluster(
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify B7: default --products drops ERA5_LAND; bad inputs fail fast."""
    serial_args = build_serial_parser().parse_args(
        [
            '--basins-path',
            str(us_basins_geojson_path),
            '--output-dir',
            str(tmp_path),
            '--start-date',
            '2020-01-01',
            '--end-date',
            '2020-01-02',
        ]
    )
    assert 'ERA5_LAND' not in serial_args.products.split(',')
    assert serial_args.products == 'CPC,IMERG,HRES'

    dask_args = build_dask_parser().parse_args(
        [
            '--basins-path',
            str(us_basins_geojson_path),
            '--output-dir',
            str(tmp_path),
            '--start-date',
            '2020-01-01',
            '--end-date',
            '2020-01-02',
        ]
    )
    assert 'ERA5_LAND' not in dask_args.products.split(',')
    assert dask_args.products == 'CPC,IMERG,HRES'

    def _fail_if_cluster_spawned(*_args: object, **_kwargs: object) -> None:
        raise AssertionError('LocalCluster must not spawn on invalid inputs!')

    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.dask_runner.init_dask_client',
        _fail_if_cluster_spawned,
    )

    rc_dask = dask_main(
        [
            '--basins-path',
            str(us_basins_geojson_path),
            '--output-dir',
            str(tmp_path),
            '--products',
            'UNKNOWN_PRODUCT',
            '--start-date',
            '2020-01-01',
            '--end-date',
            '2020-01-02',
        ]
    )
    assert rc_dask == 1
    assert 'Error:' in capsys.readouterr().err

    rc_serial = serial_main(
        [
            '--basins-path',
            str(us_basins_geojson_path),
            '--output-dir',
            str(tmp_path),
            '--products',
            'UNKNOWN_PRODUCT',
            '--start-date',
            '2020-01-01',
            '--end-date',
            '2020-01-02',
        ]
    )
    assert rc_serial == 1
    assert 'Error:' in capsys.readouterr().err


def test_serial_rerun_preserves_existing_valid_data(
    us_basins_gdf: gpd.GeoDataFrame,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify I1: serial re-run with overwrite=False preserves valid values."""
    out_dir = tmp_path / 'serial_preserve'
    stores = extract_multimet_serial(
        basins=us_basins_gdf,
        output_dir=out_dir,
        products=['CPC'],
        start_date='2020-01-01',
        end_date='2020-01-02',
        source='public',
    )
    with xr.open_zarr(stores['CPC']) as ds_initial:
        orig_vals = ds_initial['cpc_precipitation'].to_numpy().copy()
    assert np.all(np.isfinite(orig_vals))

    # Simulate an upstream outage returning all-NaN on a re-run.
    def _all_nan_extract(
        self: object,
        basins_gdf: gpd.GeoDataFrame,
        start_date: object,
        end_date: object,
        **_kwargs: object,
    ) -> xr.Dataset:
        del self
        dates = pd.date_range(
            pd.Timestamp(start_date), pd.Timestamp(end_date), freq='D'
        )
        n_b = len(basins_gdf)
        return xr.Dataset(
            data_vars={
                'cpc_precipitation': (
                    ['basin', 'date'],
                    np.full((n_b, len(dates)), np.nan, dtype=np.float32),
                ),
                'cpc_missing_fraction': (
                    ['basin', 'date'],
                    np.ones((n_b, len(dates)), dtype=np.float32),
                ),
            },
            coords={
                'basin': [str(b) for b in basins_gdf.index],
                'date': dates.to_numpy(),
            },
        )

    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.cpc.CPCExtractor.extract_for_basins',
        _all_nan_extract,
    )

    extract_multimet_serial(
        basins=us_basins_gdf,
        output_dir=out_dir,
        products=['CPC'],
        start_date='2020-01-01',
        end_date='2020-01-02',
        source='public',
        overwrite=False,
    )

    with xr.open_zarr(stores['CPC']) as ds_after:
        np.testing.assert_allclose(
            ds_after['cpc_precipitation'].to_numpy(), orig_vals, rtol=1e-5
        )


def test_cli_mistyped_id_column_exits_cleanly(
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """B1: mistyped --id-column returns exit code 1 cleanly without crash."""
    common_args = [
        '--basins-path',
        str(us_basins_geojson_path),
        '--output-dir',
        str(tmp_path),
        '--products',
        'CPC',
        '--start-date',
        '2020-01-01',
        '--end-date',
        '2020-01-01',
        '--id-column',
        'nonexistent_id_col',
    ]
    assert serial_main(common_args) == 1
    assert 'Error:' in capsys.readouterr().err
    assert dask_main(common_args) == 1
    assert 'Error:' in capsys.readouterr().err


def test_serial_overwrite_preserves_original_store_on_failure(
    us_basins_gdf: gpd.GeoDataFrame,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """I2: serial overwrite=True keeps original store on extract failure."""
    out_dir = tmp_path / 'atomic_overwrite'
    stores = extract_multimet_serial(
        basins=us_basins_gdf,
        output_dir=out_dir,
        products=['CPC'],
        start_date='2020-01-01',
        end_date='2020-01-02',
        source='public',
    )
    with xr.open_zarr(stores['CPC']) as ds_initial:
        orig_vals = ds_initial['cpc_precipitation'].to_numpy().copy()

    def _boom(*_args: object, **_kwargs: object) -> xr.Dataset:
        raise OSError('simulated upstream failure')

    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.cpc.CPCExtractor.extract_for_basins',
        _boom,
    )
    with pytest.raises(OSError, match='simulated upstream failure'):
        extract_multimet_serial(
            basins=us_basins_gdf,
            output_dir=out_dir,
            products=['CPC'],
            start_date='2020-01-01',
            end_date='2020-01-02',
            source='public',
            overwrite=True,
        )

    assert check_zarr_store_exists(stores['CPC'])
    with xr.open_zarr(stores['CPC']) as ds_after:
        np.testing.assert_allclose(
            ds_after['cpc_precipitation'].to_numpy(), orig_vals, rtol=1e-5
        )


def test_dask_cpc_local_binary_parity_with_serial(
    dask_client: distributed.Client,
    us_basins_geojson_path: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """B2: Dask CPC source='local' matches serial across all 5 basins."""
    bin_root = tmp_path / 'cpc_local_bin'
    yr_dir = bin_root / '2020'
    yr_dir.mkdir(parents=True)
    for day_offset, date_str in enumerate(('20200101', '20200102')):
        precip_01mm = np.full((360, 720), 25.0 + 10.0 * day_offset, dtype='<f4')
        num_stations = np.full((360, 720), 3.0 + day_offset, dtype='<f4')
        payload = precip_01mm.tobytes() + num_stations.tobytes()
        (yr_dir / f'PRCP_CU_GAUGE_V1.0GLB_0.50deg.lnx.{date_str}').write_bytes(
            payload
        )

    dir_serial = tmp_path / 'serial_local'
    dir_dask = tmp_path / 'dask_local'

    stores_s = extract_multimet_serial(
        basins=us_basins_geojson_path,
        output_dir=dir_serial,
        products=['CPC'],
        start_date='2020-01-01',
        end_date='2020-01-02',
        source='local',
        data_dirs={'CPC': str(bin_root)},
    )
    store_d = extract_product_dask(
        product='CPC',
        basins=us_basins_geojson_path,
        output_dir=dir_dask,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='local',
        data_dir=str(bin_root),
        use_bounding_box=True,
    )

    with (
        xr.open_zarr(stores_s['CPC']) as ds_s,
        xr.open_zarr(store_d) as ds_d,
    ):
        assert ds_d['cpc_precipitation'].shape == (5, 2)
        assert np.all(np.isfinite(ds_d['cpc_precipitation'].to_numpy()))
        np.testing.assert_allclose(
            ds_d['cpc_precipitation'].to_numpy(),
            ds_s['cpc_precipitation'].to_numpy(),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            ds_d['cpc_num_stations'].to_numpy(),
            ds_s['cpc_num_stations'].to_numpy(),
            rtol=1e-5,
            atol=1e-5,
        )


def test_dask_resume_fills_existing_basin_gaps_when_adding_new_basins(
    dask_client: distributed.Client,
    us_basins_gdf: gpd.GeoDataFrame,
    tmp_path: pathlib.Path,
) -> None:
    """I1: adding new basins after partial failure still fills existing gaps."""
    out_dir = tmp_path / 'resume_gap_new_basins'
    initial_gdf = us_basins_gdf.iloc[:2]

    store_path = extract_product_dask(
        product='CPC',
        basins=initial_gdf,
        output_dir=out_dir,
        start_date='2020-01-01',
        end_date='2020-01-03',
        client=dask_client,
        source='public',
    )

    # Simulate partial failure: day 1 on basin 0 left unwritten (all NaN).
    z_root = zarr.open_group(store_path, mode='r+')
    z_root['cpc_precipitation'][0, 1] = np.nan
    z_root['cpc_missing_fraction'][0, 1] = np.nan

    # Re-run with all 5 basins (2 existing + 3 new) under resume=True.
    extract_product_dask(
        product='CPC',
        basins=us_basins_gdf,
        output_dir=out_dir,
        start_date='2020-01-01',
        end_date='2020-01-03',
        client=dask_client,
        source='public',
        resume=True,
    )

    with xr.open_zarr(store_path) as ds_out:
        assert ds_out['cpc_precipitation'].shape == (5, 3)
        assert np.all(np.isfinite(ds_out['cpc_precipitation'].to_numpy()))


def test_dask_date_append_with_toggled_ensemble_members_raises(
    us_basins_gdf: gpd.GeoDataFrame,
    tmp_path: pathlib.Path,
) -> None:
    """I6: toggling include_ensemble_members on an existing store raises."""
    writer = MultiMetZarrWriter(tmp_path)
    dates = list(pd.date_range('2025-01-01', periods=2, freq='D'))
    writer.initialize_zarr_store(
        Product.GEFS,
        basin_ids=[str(b) for b in us_basins_gdf.index],
        dates=dates,
        include_ensemble_members=False,
    )
    with pytest.raises(ValueError, match=r'Ensemble member setting mismatch'):
        extract_product_dask(
            product='GEFS',
            basins=us_basins_gdf,
            output_dir=tmp_path,
            start_date='2025-01-01',
            end_date='2025-01-03',
            source='public',
            include_ensemble_members=True,
        )


def test_extract_multimet_dask_skips_cluster_when_resume_complete(
    dask_client: distributed.Client,
    us_basins_gdf: gpd.GeoDataFrame,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """I6: extract_multimet_dask skips LocalCluster when 0 days are missing."""
    out_dir = tmp_path / 'skip_cluster'
    extract_product_dask(
        product='CPC',
        basins=us_basins_gdf,
        output_dir=out_dir,
        start_date='2020-01-01',
        end_date='2020-01-02',
        client=dask_client,
        source='public',
    )

    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.dask_runner._get_active_global_client',
        lambda: None,
    )

    def _fail_if_spawned(*_args: object, **_kwargs: object) -> None:
        raise AssertionError('LocalCluster must not spawn when 0 days missing!')

    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.dask_runner.init_dask_client',
        _fail_if_spawned,
    )

    stores = extract_multimet_dask(
        basins=us_basins_gdf,
        output_dir=out_dir,
        products=['CPC'],
        start_date='2020-01-01',
        end_date='2020-01-02',
        source='public',
        resume=True,
    )
    assert 'CPC' in stores


def test_runners_and_realtime_close_extractors_and_archive_handles(
    us_basins_gdf: gpd.GeoDataFrame,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serial, Dask worker/precheck, and realtime runners close resources."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        dask_runner,
        realtime,
        runner,
    )
    from openhydronet.multimet.timeseries_extractors.base import (  # noqa: PLC0415
        BaseExtractor,
    )

    events: list[str] = []

    class _TrackedExtractor(BaseExtractor):
        lats = np.array([35.0, 35.5])
        lons = np.array([-80.0, -79.5])

        def __init__(self, **_kwargs: object) -> None:
            super().__init__(Product.CPC)

        def extract_for_basins(
            self,
            basins_gdf: gpd.GeoDataFrame,
            start_date: object = None,
            end_date: object = None,
            **_kwargs: object,
        ) -> xr.Dataset:
            del start_date, end_date
            n_b = len(basins_gdf)
            return xr.Dataset(
                {
                    'cpc_precipitation': (
                        ['basin', 'date'],
                        np.ones((n_b, 1), dtype=np.float32),
                    ),
                    'cpc_missing_fraction': (
                        ['basin', 'date'],
                        np.zeros((n_b, 1), dtype=np.float32),
                    ),
                },
                coords={
                    'basin': list(basins_gdf.index),
                    'date': pd.date_range('2020-01-01', periods=1).to_numpy(),
                },
            )

        def close(self) -> None:
            events.append('extractor_closed')

    # 1. Serial runner
    monkeypatch.setattr(
        runner, '_build_serial_extractor', lambda *_a, **_k: _TrackedExtractor()
    )
    extract_multimet_serial(
        basins=us_basins_gdf,
        output_dir=tmp_path / 'serial',
        products=['CPC'],
        start_date='2020-01-01',
        end_date='2020-01-01',
    )
    assert events == ['extractor_closed']

    # 2. Dask worker task
    events.clear()
    writer = MultiMetZarrWriter(tmp_path / 'worker')
    store_path = writer.initialize_zarr_store(
        Product.CPC,
        list(us_basins_gdf.index),
        [pd.Timestamp('2020-01-01')],
    )
    dask_runner._extract_and_write_chunk_task(  # noqa: SLF001
        store_path,
        'CPC',
        _TrackedExtractor,
        {},
        us_basins_gdf,
        None,
        '2020-01-01',
        '2020-01-01',
        0,
        1,
    )
    assert events == ['extractor_closed']

    # 3. Dask archive pre-check closes dataset handle
    class _TrackedDS:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            events.append('archive_closed')

    events.clear()
    monkeypatch.setattr(
        dask_runner, 'open_gridded_archive', lambda _u: _TrackedDS()
    )
    monkeypatch.setattr(
        dask_runner, 'resolve_band_sources', lambda *_a, **_k: ({}, ())
    )
    dask_runner._precheck_archive_source(  # noqa: SLF001
        Product.CPC,
        {'source': 'archive', 'data_dir': '/tmp/fake.zarr'},  # noqa: S108
    )
    assert events == ['archive_closed']

    # 4. Realtime fetcher closes non-cached extractor
    events.clear()
    fetcher = realtime.RealtimeForcingFetcher(tmp_path / 'rt')
    monkeypatch.setattr(
        fetcher, '_build_realtime_extractor', lambda _p: _TrackedExtractor()
    )
    fetcher._extract_product_dataset(  # noqa: SLF001
        'CPC',
        us_basins_gdf,
        pd.Timestamp('2020-01-01'),
        pd.Timestamp('2020-01-01'),
        pd.Timestamp('2020-01-01'),
    )
    assert events == ['extractor_closed']


def test_init_dask_client_cleans_up_on_worker_setup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify init_dask_client closes client, cluster, and scratch on error."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        dask_runner,
    )

    events: list[str] = []
    created_dir: list[pathlib.Path] = []

    class _FakeCluster:
        def __init__(self, **kwargs: object) -> None:
            created_dir.append(pathlib.Path(str(kwargs['local_directory'])))

        def close(self, **_kwargs: object) -> None:
            events.append('cluster_closed')

    class _FakeClient:
        def __init__(self, cluster: _FakeCluster) -> None:
            self.cluster = cluster

        def run(self, *_args: object, **_kwargs: object) -> None:
            raise KeyboardInterrupt('abort setup')

        def close(self, **_kwargs: object) -> None:
            events.append('client_closed')

    monkeypatch.setattr(dask_runner, '_get_active_global_client', lambda: None)
    monkeypatch.setattr(dask_runner.distributed, 'LocalCluster', _FakeCluster)
    monkeypatch.setattr(dask_runner.distributed, 'Client', _FakeClient)

    with pytest.raises(KeyboardInterrupt, match='abort setup'):
        dask_runner.init_dask_client(num_workers=1)

    assert events == ['client_closed', 'cluster_closed']
    assert len(created_dir) == 1
    assert not created_dir[0].exists()
