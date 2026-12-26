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

"""Unit tests for MultiMet Zarr store writer, config metadata, and _common."""

from __future__ import annotations

import argparse
import importlib.resources
import json
import os
import shutil
import stat
import typing
from pathlib import Path

import fsspec
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from shapely.geometry import box

from openhydronet.multimet.timeseries_extractors import _common
from openhydronet.multimet.timeseries_extractors.config import (
    ENSEMBLE_MEMBER_BANDS,
    ENSEMBLE_MISSING_FRACTION_VAR,
    PRODUCT_BANDS,
    PRODUCT_METADATA_ATTRS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
    check_zarr_store_exists,
    remove_store_path,
)
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

pytestmark = pytest.mark.unit


def _make_cpc_ds(
    basins: list[str],
    dates: pd.DatetimeIndex,
    value: float | np.ndarray = 1.0,
) -> xr.Dataset:
    """Build a minimal valid CPC nowcast Dataset."""
    arr = (
        np.asarray(value, dtype=np.float32)
        if isinstance(value, np.ndarray)
        else np.full((len(basins), len(dates)), value, dtype=np.float32)
    )
    return xr.Dataset(
        data_vars={'cpc_precipitation': (['basin', 'date'], arr)},
        coords={'basin': basins, 'date': dates.to_numpy()},
    )


def _make_hres_ds(
    basins: list[str],
    dates: pd.DatetimeIndex,
    value: float = 1.0,
) -> xr.Dataset:
    """Build a minimal valid HRES 10-day forecast Dataset."""
    leads = pd.to_timedelta(range(1, 11), unit='D')
    shape = (len(basins), len(dates), len(leads))
    return xr.Dataset(
        data_vars={
            band: (
                ['basin', 'date', 'lead_time'],
                np.full(shape, value, dtype=np.float32),
            )
            for band in PRODUCT_BANDS[Product.HRES]
        },
        coords={
            'basin': basins,
            'date': dates.to_numpy(),
            'lead_time': leads.to_numpy(),
        },
    )


def _make_gefs_ds(
    basins: list[str],
    dates: pd.DatetimeIndex,
    *,
    include_members: bool = False,
    n_members: int = 3,
) -> xr.Dataset:
    """Build a minimal valid GEFS forecast Dataset with optional 4D members."""
    leads = pd.to_timedelta(range(1, 11), unit='D')
    shape_3d = (len(basins), len(dates), len(leads))
    data_vars: dict[str, tuple[list[str], np.ndarray]] = {
        band: (
            ['basin', 'date', 'lead_time'],
            np.ones(shape_3d, dtype=np.float32),
        )
        for band in PRODUCT_BANDS[Product.GEFS]
    }
    coords: dict[str, object] = {
        'basin': basins,
        'date': dates.to_numpy(),
        'lead_time': leads.to_numpy(),
    }
    if include_members:
        shape_4d = (len(basins), len(dates), n_members, len(leads))
        coords['ensemble_member'] = np.arange(n_members, dtype=np.int64)
        for band in ENSEMBLE_MEMBER_BANDS[Product.GEFS]:
            data_vars[band] = (
                ['basin', 'date', 'ensemble_member', 'lead_time'],
                np.ones(shape_4d, dtype=np.float32),
            )
    return xr.Dataset(data_vars=data_vars, coords=coords)


@pytest.fixture
def writer(tmp_path: Path) -> MultiMetZarrWriter:
    """Create a MultiMetZarrWriter rooted in ``tmp_path``."""
    return MultiMetZarrWriter(tmp_path)


def test_write_and_append_nowcast(writer: MultiMetZarrWriter) -> None:
    """Write initial CPC store and append a new basin across identical dates."""
    basins_1 = ['basin_A', 'basin_B']
    dates = pd.date_range('2020-01-01', '2020-01-10', freq='D')
    store_path = writer.write_or_append(
        _make_cpc_ds(basins_1, dates, 2.0), Product.CPC
    )
    assert Path(store_path).as_posix().endswith('CPC/timeseries.zarr')

    with xr.open_zarr(store_path) as read_ds:
        assert list(read_ds['basin'].values) == basins_1
        assert len(read_ds['date']) == 10
        assert read_ds['cpc_precipitation'].dtype == np.float32

    writer.write_or_append(_make_cpc_ds(['basin_C'], dates, 4.0), Product.CPC)
    with xr.open_zarr(store_path) as read_ds2:
        assert list(read_ds2['basin'].values) == [
            'basin_A',
            'basin_B',
            'basin_C',
        ]
        assert read_ds2['cpc_precipitation'].shape == (3, 10)


def test_write_and_append_forecast(writer: MultiMetZarrWriter) -> None:
    """Write a 3D HRES forecast store and verify coordinates and bands."""
    dates = pd.date_range('2021-01-01', '2021-01-05', freq='D')
    store_path = writer.write_or_append(
        _make_hres_ds(['basin_X'], dates), Product.HRES
    )
    assert Path(store_path).as_posix().endswith('HRES/timeseries.zarr')

    with xr.open_zarr(store_path) as read_ds:
        assert 'lead_time' in read_ds.coords
        assert len(read_ds['lead_time']) == 10
        for band in PRODUCT_BANDS[Product.HRES]:
            assert band in read_ds.data_vars


def test_schema_validation_failure(writer: MultiMetZarrWriter) -> None:
    """Missing required product bands must raise ValueError."""
    ds_bad = xr.Dataset(
        data_vars={
            'wrong_var': (['basin', 'date'], np.zeros((2, 2), dtype=np.float32))
        },
        coords={
            'basin': ['b1', 'b2'],
            'date': pd.date_range('2020-01-01', periods=2),
        },
    )
    with pytest.raises(ValueError, match='missing required band'):
        writer.write_or_append(ds_bad, Product.CPC)


def test_append_dates_nowcast(writer: MultiMetZarrWriter) -> None:
    """Appending new dates preserves existing data and allows direct writes."""
    dates_init = pd.date_range('2020-01-01', periods=5, freq='D')
    store_path = writer.write_or_append(
        _make_cpc_ds(['basin_1', 'basin_2'], dates_init, 1.0), Product.CPC
    )

    dates_new = pd.date_range('2020-01-06', periods=3, freq='D')
    start_idx, end_idx = writer.append_dates(Product.CPC, dates_new)
    assert (start_idx, end_idx) == (5, 8)

    with xr.open_zarr(store_path) as ds_ext:
        assert ds_ext['cpc_precipitation'].shape == (2, 8)
        assert np.all(ds_ext['cpc_precipitation'].to_numpy()[:, :5] == 1.0)
        assert np.all(np.isnan(ds_ext['cpc_precipitation'].to_numpy()[:, 5:]))

    writer.write_direct_chunk(
        Product.CPC,
        'cpc_precipitation',
        5,
        np.array([42.0, 43.0], dtype=np.float32),
    )
    writer.consolidate_metadata(Product.CPC)
    with xr.open_zarr(store_path) as ds_written:
        np.testing.assert_array_equal(
            ds_written['cpc_precipitation'].to_numpy()[:, 5], [42.0, 43.0]
        )


def test_append_basins_nowcast(writer: MultiMetZarrWriter) -> None:
    """Appending new basins over identical dates concatenates along basin."""
    dates = pd.date_range('2020-01-01', periods=5, freq='D')
    store_path = writer.write_or_append(
        _make_cpc_ds(['basin_A', 'basin_B'], dates, 1.0), Product.CPC
    )
    writer.append_basins(
        Product.CPC, _make_cpc_ds(['basin_C', 'basin_D'], dates, 88.0)
    )
    with xr.open_zarr(store_path) as ds_res:
        assert list(ds_res['basin'].values) == [
            'basin_A',
            'basin_B',
            'basin_C',
            'basin_D',
        ]
        assert ds_res['cpc_precipitation'].shape == (4, 5)
        assert np.all(
            ds_res['cpc_precipitation'].sel(basin='basin_C').to_numpy() == 88.0
        )


def test_reject_simultaneous_2d_expansion(writer: MultiMetZarrWriter) -> None:
    """Simultaneously adding basins and dates raises ValueError by default."""
    writer.write_or_append(
        _make_cpc_ds(
            ['basin_1', 'basin_2'], pd.date_range('2020-01-01', periods=5)
        ),
        Product.CPC,
    )
    ds_both = _make_cpc_ds(
        ['basin_3'], pd.date_range('2020-01-06', periods=3, freq='D')
    )
    with pytest.raises(
        ValueError, match='Cannot add both new basins and new dates'
    ):
        writer.write_or_append(ds_both, Product.CPC)


def test_expand_date_range_prepending_and_overlap(
    writer: MultiMetZarrWriter,
) -> None:
    """Prepending and overlapping dates preserve existing slices cleanly."""
    dates = pd.date_range('2020-01-10', periods=5, freq='D')
    writer.write_or_append(_make_cpc_ds(['basin_1'], dates, 1.0), Product.CPC)

    earlier_dates = pd.date_range('2020-01-01', periods=3, freq='D')
    all_dates, indices = writer.expand_date_range(Product.CPC, earlier_dates)
    assert len(all_dates) == 8
    assert indices == [0, 1, 2]

    store_path = writer.get_store_path(Product.CPC)
    with xr.open_zarr(store_path) as res_ds:
        assert np.isnan(res_ds['cpc_precipitation'].to_numpy()[0, :3]).all()
        np.testing.assert_array_equal(
            res_ds['cpc_precipitation'].to_numpy()[0, 3:],
            np.ones(5, dtype=np.float32),
        )

    even_earlier = pd.date_range('2019-12-30', periods=2, freq='D')
    start_idx, end_idx = writer.append_dates(Product.CPC, even_earlier)
    assert (start_idx, end_idx) == (0, 2)
    info = writer.get_store_info(Product.CPC)
    assert info is not None
    assert len(info['dates']) == 10

    overlap_dates = pd.date_range('2020-01-10', periods=3, freq='D')
    all_dates3, indices3 = writer.expand_date_range(Product.CPC, overlap_dates)
    assert len(all_dates3) == 10
    assert indices3 == [5, 6, 7]


def test_reject_mismatched_dates_on_append_basins(
    writer: MultiMetZarrWriter,
) -> None:
    """append_basins rejects datasets whose date coordinate differs."""
    writer.write_or_append(
        _make_cpc_ds(['basin_1'], pd.date_range('2020-01-01', periods=5)),
        Product.CPC,
    )
    ds_bad = _make_cpc_ds(['basin_2'], pd.date_range('2020-01-01', periods=4))
    with pytest.raises(ValueError, match='dates mismatch'):
        writer.append_basins(Product.CPC, ds_bad)


def test_write_or_append_prepending_and_rewriting(
    writer: MultiMetZarrWriter,
) -> None:
    """write_or_append supports prepending earlier dates and overlap updates."""
    writer.write_or_append(
        _make_cpc_ds(['basin_1'], pd.date_range('2020-01-05', periods=3), 1.0),
        Product.CPC,
    )
    writer.write_or_append(
        _make_cpc_ds(['basin_1'], pd.date_range('2020-01-03', periods=3), 2.0),
        Product.CPC,
    )
    with xr.open_zarr(writer.get_store_path(Product.CPC)) as res_ds:
        assert len(res_ds['date']) == 5
        vals = res_ds['cpc_precipitation'].to_numpy()[0]
        np.testing.assert_array_equal(vals[:3], [2.0, 2.0, 2.0])
        np.testing.assert_array_equal(vals[3:], [1.0, 1.0])


def test_expand_date_range_forecast_product(writer: MultiMetZarrWriter) -> None:
    """Date expansion works on 3D forecast stores."""
    writer.write_or_append(
        _make_hres_ds(['basin_A'], pd.date_range('2020-01-05', periods=2), 1.0),
        Product.HRES,
    )
    req_dates = pd.date_range('2020-01-03', periods=5, freq='D')
    all_dates, indices = writer.expand_date_range(Product.HRES, req_dates)
    assert len(all_dates) == 5
    assert indices == [0, 1, 2, 3, 4]

    with xr.open_zarr(writer.get_store_path(Product.HRES)) as res_ds:
        vals = res_ds['hres_surface_net_solar_radiation'].to_numpy()
        assert vals.shape == (1, 5, 10)
        assert np.isnan(vals[0, :2, :]).all()
        np.testing.assert_array_equal(
            vals[0, 2:4, :], np.ones((2, 10), dtype=np.float32)
        )
        assert np.isnan(vals[0, 4, :]).all()


def _allow_memory_zarr_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow fsspec ``memory://`` URIs solely inside an in-memory unit test."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        zarr_writer,
    )
    from openhydronet.multimet.utils import storage  # noqa: PLC0415

    orig_resolve = storage.resolve_zarr_target

    def _resolve(target: str) -> tuple[str, bool]:
        if target.startswith('memory://'):
            return target, True
        return orig_resolve(target)

    monkeypatch.setattr(storage, 'resolve_zarr_target', _resolve)
    monkeypatch.setattr(zarr_writer, 'resolve_zarr_target', _resolve)


def test_initialize_zarr_store_local_and_remote_memory_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify initialize_zarr_store on memory:// and local ensemble stores."""
    _allow_memory_zarr_scheme(monkeypatch)
    basins = ['b_01', 'b_02', 'b_03']
    dates = pd.date_range('2022-01-01', periods=4, freq='D')

    mem_root = 'memory://test_init_zarr_store_roundtrip'
    mem_writer = MultiMetZarrWriter(mem_root)
    store_uri = mem_writer.initialize_zarr_store(
        Product.ERA5_LAND,
        basin_ids=basins,
        dates=list(dates),
        extra_attrs={'source_test': 'unit'},
    )
    assert check_zarr_store_exists(store_uri)

    with xr.open_zarr(store_uri, consolidated=True) as ds:
        assert list(ds['basin'].values) == basins
        assert len(ds['date']) == 4
        assert ds.attrs.get('source_test') == 'unit'
        assert np.all(np.isnan(ds['era5land_total_precipitation'].values))

    mem_writer.write_direct_chunk(
        Product.ERA5_LAND,
        'era5land_total_precipitation',
        1,
        np.array([10.0, 20.0, 30.0], dtype=np.float32),
    )
    with xr.open_zarr(store_uri, consolidated=True) as ds_written:
        np.testing.assert_allclose(
            ds_written['era5land_total_precipitation'].to_numpy()[:, 1],
            [10.0, 20.0, 30.0],
        )

    # Re-initializing must wipe previously written chunks.
    MultiMetZarrWriter(mem_root).initialize_zarr_store(
        Product.ERA5_LAND, basin_ids=basins, dates=list(dates)
    )
    with xr.open_zarr(store_uri, consolidated=True) as ds_reinit:
        assert np.all(
            np.isnan(ds_reinit['era5land_total_precipitation'].to_numpy())
        )

    local_writer = MultiMetZarrWriter(tmp_path / 'ens_init')
    ens_store = local_writer.initialize_zarr_store(
        Product.GEFS,
        basin_ids=['b_ens'],
        dates=list(dates[:2]),
        include_ensemble_members=True,
        ensemble_members=[0, 1, 2],
    )
    with xr.open_zarr(ens_store, consolidated=True) as ds_ens:
        assert list(ds_ens['ensemble_member'].values) == [0, 1, 2]
        assert ds_ens['gefs_total_precipitation_ensemble'].shape == (
            1,
            2,
            3,
            10,
        )
    assert '_f32_template' not in zarr.open_group(ens_store, mode='r')


def test_write_or_append_2d_expansion_and_basin_dtype_widening(
    writer: MultiMetZarrWriter,
) -> None:
    """Adding new basins with shifted dates and longer IDs widens dtype."""
    basins_init = [
        'catchment_hydroatlas_POINT_38526_81631_38525_81630',
        'catchment_hydroatlas_HYRIV_70689198_35212_81698',
    ]
    store_path = writer.write_or_append(
        _make_hres_ds(basins_init, pd.date_range('2025-10-12', periods=3), 1.0),
        Product.HRES,
    )

    basins_next = [
        *basins_init,
        'catchment_hydroatlas_HYRIV_70674197_35782_81497',
    ]
    writer.write_or_append(
        _make_hres_ds(basins_next, pd.date_range('2025-10-13', periods=3), 2.0),
        Product.HRES,
        preserve_existing_valid=True,
        allow_2d_expansion=True,
    )

    long_basin = 'catchment_hydroatlas_VERY_LONG_CUSTOM_BASIN_IDENTIFIER_99999'
    writer.write_or_append(
        _make_hres_ds(
            [long_basin], pd.date_range('2025-10-16', periods=1), 5.0
        ),
        Product.HRES,
        preserve_existing_valid=True,
        allow_2d_expansion=True,
    )

    with xr.open_zarr(store_path) as res_ds:
        assert list(res_ds['basin'].values) == [*basins_next, long_basin]
        assert res_ds['hres_total_precipitation'].shape == (4, 5, 10)
        assert np.isnan(
            res_ds['hres_total_precipitation']
            .sel(
                basin='catchment_hydroatlas_HYRIV_70674197_35782_81497',
                date='2025-10-12',
            )
            .values
        ).all()
        np.testing.assert_allclose(
            res_ds['hres_total_precipitation']
            .sel(basin=long_basin, date='2025-10-16')
            .values,
            5.0,
        )


def test_write_or_append_sorts_unsorted_dates_and_preserves_untouched_basins(
    writer: MultiMetZarrWriter,
) -> None:
    """Unsorted dates are sorted and subset overwrites preserve other basins."""
    unsorted = pd.to_datetime(['2025-12-03', '2025-12-01', '2025-12-02'])
    vals = np.array(
        [[30.0, 10.0, 20.0], [300.0, 100.0, 200.0]], dtype=np.float32
    )
    ds1 = xr.Dataset(
        data_vars={'imerg_precipitation': (['basin', 'date'], vals)},
        coords={'basin': ['b1', 'b2'], 'date': unsorted.to_numpy()},
    )
    store_path = writer.write_or_append(ds1, Product.IMERG)

    ds_sub = xr.Dataset(
        data_vars={
            'imerg_precipitation': (
                ['basin', 'date'],
                np.array([[99.0]], dtype=np.float32),
            )
        },
        coords={
            'basin': ['b1'],
            'date': pd.to_datetime(['2025-12-02']).to_numpy(),
        },
    )
    writer.write_or_append(
        ds_sub,
        Product.IMERG,
        overwrite_existing_basins=True,
        preserve_existing_valid=False,
    )
    with xr.open_zarr(store_path) as ds_after:
        np.testing.assert_allclose(
            ds_after['imerg_precipitation'].sel(basin='b1').values,
            [10.0, 99.0, 30.0],
        )
        np.testing.assert_allclose(
            ds_after['imerg_precipitation'].sel(basin='b2').values,
            [100.0, 200.0, 300.0],
        )


def test_append_empty_basins_with_multi_date_chunks_and_repair(
    tmp_path: Path,
) -> None:
    """Appending a basin self-heals partial basin dimension mismatches."""
    writer = MultiMetZarrWriter(tmp_path)
    dates = pd.date_range('2025-01-01', periods=10, freq='D')
    basins = ['b1', 'b2', 'b3', 'b4', 'b5', 'b6']
    ds = _make_hres_ds(basins, dates, 1.0)
    store_path = writer.get_store_path(Product.HRES)
    ds.chunk({'basin': 6, 'date': 9, 'lead_time': 10}).to_zarr(
        store_path, mode='w', zarr_format=2, consolidated=True
    )

    thermal_za = (
        Path(store_path) / 'hres_surface_net_thermal_radiation' / '.zarray'
    )
    za_doc = json.loads(thermal_za.read_text(encoding='utf-8'))
    za_doc['shape'][0] = 9
    thermal_za.write_text(json.dumps(za_doc), encoding='utf-8')

    writer._append_empty_basins(Product.HRES, ['b7'])  # noqa: SLF001
    info = writer.get_store_info(Product.HRES)
    assert info is not None
    assert info['basins'] == [*basins, 'b7']
    with xr.open_zarr(store_path, consolidated=False) as out_ds:
        assert dict(out_ds.sizes) == {'basin': 7, 'date': 10, 'lead_time': 10}


def test_write_or_append_remote_memory_store_without_local_dir_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remote memory:// writes never create local ./memory: directories."""
    _allow_memory_zarr_scheme(monkeypatch)
    work_dir = tmp_path / 'clean_cwd'
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    mem_root = 'memory://test_write_or_append_remote_c11'
    fs, root_path = fsspec.core.url_to_fs(mem_root)
    if fs.exists(root_path):
        fs.rm(root_path, recursive=True)

    remote_writer = MultiMetZarrWriter(mem_root)
    store_uri = remote_writer.write_or_append(
        _make_cpc_ds(['b1', 'b2'], pd.date_range('2025-01-01', periods=2), 3.0),
        Product.CPC,
    )
    assert store_uri == f'{mem_root}/CPC/timeseries.zarr'
    assert list(work_dir.iterdir()) == []

    remote_writer.write_or_append(
        _make_cpc_ds(['b1', 'b2'], pd.date_range('2025-01-03', periods=2), 7.0),
        Product.CPC,
    )
    remote_writer.write_or_append(
        _make_cpc_ds(
            ['b1', 'b2'], pd.date_range('2025-01-01', periods=4), 11.0
        ),
        Product.CPC,
        overwrite_existing_basins=True,
    )
    with xr.open_zarr(store_uri, consolidated=True) as ds_after:
        np.testing.assert_allclose(ds_after['cpc_precipitation'].values, 11.0)
    assert list(work_dir.iterdir()) == []
    if fs.exists(root_path):
        fs.rm(root_path, recursive=True)


def test_initialize_zarr_store_preserves_long_basin_ids(tmp_path: Path) -> None:
    """initialize_zarr_store dynamically sizes Unicode dtype past 22 chars."""
    writer = MultiMetZarrWriter(tmp_path / 'long_ids')
    long_basins = [
        'catchment_hydroatlas_VERY_LONG_BASIN_ID_1234567890',
        'short_id',
    ]
    dates = list(pd.date_range('2025-01-01', periods=2, freq='D'))
    store_path = writer.initialize_zarr_store(Product.CPC, long_basins, dates)
    with xr.open_zarr(store_path, consolidated=True) as ds:
        assert list(ds['basin'].values) == long_basins


def test_expand_date_range_failed_local_move_rolls_back_original_store(
    writer: MultiMetZarrWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed local swap in expand_date_range restores the original store."""
    dates = pd.date_range('2020-01-10', periods=3, freq='D')
    store_path = writer.write_or_append(
        _make_cpc_ds(['b1'], dates, 7.5), Product.CPC
    )

    real_move = shutil.move
    call_count = {'n': 0}

    def _flaky_move(src: str, dst: str) -> str:
        call_count['n'] += 1
        # 1st call moves existing store -> .bak; 2nd call moves tmp -> target.
        if call_count['n'] == 2:
            raise OSError('simulated disk move failure')
        return real_move(src, dst)

    monkeypatch.setattr(shutil, 'move', _flaky_move)

    with pytest.raises(OSError, match='simulated disk move failure'):
        writer.expand_date_range(
            Product.CPC, pd.date_range('2020-01-01', periods=2, freq='D')
        )

    # Original store must still exist intact with its original values!
    assert check_zarr_store_exists(store_path)
    with xr.open_zarr(store_path) as restored:
        assert len(restored['date']) == 3
        np.testing.assert_allclose(restored['cpc_precipitation'].values, 7.5)


def test_remove_store_path_refuses_dangerous_roots() -> None:
    """remove_store_path refuses dangerous local roots and GCS bucket roots."""
    with pytest.raises(ValueError, match='dangerous root'):
        remove_store_path('/')
    with pytest.raises(ValueError, match='dangerous root'):
        remove_store_path(str(Path.home()))
    with pytest.raises(ValueError, match='bucket root'):
        remove_store_path('gs://some-bucket')
    with pytest.raises(ValueError, match='bucket root'):
        remove_store_path('gs://some-bucket/')


def test_toggling_include_ensemble_members_on_append_raises(
    writer: MultiMetZarrWriter,
) -> None:
    """Toggling include_ensemble_members on append raises a clear ValueError."""
    dates_1 = pd.date_range('2025-01-01', periods=2, freq='D')
    dates_2 = pd.date_range('2025-01-03', periods=2, freq='D')
    writer.write_or_append(
        _make_gefs_ds(['b1'], dates_1, include_members=False), Product.GEFS
    )
    with pytest.raises(ValueError, match='Variable set mismatch'):
        writer.write_or_append(
            _make_gefs_ds(['b1'], dates_2, include_members=True), Product.GEFS
        )


def test_hres_unavailable_bands_and_is_date_chunk_written(
    tmp_path: Path,
) -> None:
    """WB2 unavailable_bands skips radiation; Open Data does not."""
    dates = list(pd.date_range('2024-03-10', periods=2, freq='D'))
    rad_bands = (
        'hres_surface_net_solar_radiation',
        'hres_surface_net_thermal_radiation',
    )

    # 1. WB2 HRES store explicitly marks radiation unavailable.
    wb2_writer = MultiMetZarrWriter(tmp_path / 'wb2')
    wb2_store = wb2_writer.initialize_zarr_store(
        Product.HRES,
        basin_ids=['b1'],
        dates=dates,
        unavailable_bands=rad_bands,
    )
    wb2_grp = zarr.open_group(wb2_store, mode='r')
    for b in rad_bands:
        assert wb2_grp[b].attrs.get('status') == 'unavailable'

    assert not wb2_writer.is_date_chunk_written(Product.HRES, 0)
    for b in (
        'hres_surface_pressure',
        'hres_temperature_2m',
        'hres_total_precipitation',
    ):
        wb2_writer.write_direct_chunk(
            Product.HRES, b, 0, np.ones((1, 10), dtype=np.float32)
        )
    assert wb2_writer.is_date_chunk_written(Product.HRES, 0)

    # 2. Open Data HRES store (default unavailable_bands=()) does NOT mark
    #    radiation unavailable, so missing radiation keeps chunk unwritten.
    od_writer = MultiMetZarrWriter(tmp_path / 'open_data')
    od_store = od_writer.initialize_zarr_store(
        Product.HRES, basin_ids=['b1'], dates=dates
    )
    od_grp = zarr.open_group(od_store, mode='r')
    for b in rad_bands:
        assert 'status' not in od_grp[b].attrs
    for b in (
        'hres_surface_pressure',
        'hres_temperature_2m',
        'hres_total_precipitation',
    ):
        od_writer.write_direct_chunk(
            Product.HRES, b, 0, np.ones((1, 10), dtype=np.float32)
        )
    assert not od_writer.is_date_chunk_written(Product.HRES, 0)


def test_validate_date_chunk_alignment(tmp_path: Path) -> None:
    """validate_date_chunk_alignment rejects misaligned multi-day chunks."""
    writer = MultiMetZarrWriter(tmp_path)
    dates = pd.date_range('2025-01-01', periods=6, freq='D')
    store_path = writer.get_store_path(Product.CPC)
    _make_cpc_ds(['b1'], dates, 1.0).chunk({'basin': 1, 'date': 3}).to_zarr(
        store_path, mode='w', zarr_format=2, consolidated=True
    )
    writer.validate_date_chunk_alignment(
        Product.CPC, batch_size=3, batches=[(0, 3), (3, 6)]
    )
    writer.validate_date_chunk_alignment(
        Product.CPC, batch_size=6, batches=[(0, 6)]
    )
    with pytest.raises(ValueError, match='incompatible with lock-free'):
        writer.validate_date_chunk_alignment(Product.CPC, batch_size=1)
    with pytest.raises(ValueError, match='does not start on a date_chunk'):
        writer.validate_date_chunk_alignment(
            Product.CPC, batch_size=3, batches=[(1, 4)]
        )
    with pytest.raises(ValueError, match='share date chunk'):
        writer.validate_date_chunk_alignment(
            Product.CPC, batch_size=3, batches=[(0, 2), (0, 3)]
        )


def test_remote_memory_write_or_append_longer_basin_id_readable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B3: memory:// basin dtype widening keeps backup outside Zarr root."""
    _allow_memory_zarr_scheme(monkeypatch)
    mem_root = 'memory://test_remote_b3_longer_basin_id'
    fs, root_path = fsspec.core.url_to_fs(mem_root)
    if fs.exists(root_path):
        fs.rm(root_path, recursive=True)

    try:
        remote_writer = MultiMetZarrWriter(mem_root)
        dates = pd.date_range('2025-01-01', periods=2, freq='D')
        store_uri = remote_writer.write_or_append(
            _make_cpc_ds(['b1', 'b2'], dates, 2.0), Product.CPC
        )

        # Appending a much longer basin ID widens the Unicode basin coord.
        long_id = 'camelsaus_102101A'
        remote_writer.write_or_append(
            _make_cpc_ds([long_id], dates, 5.0), Product.CPC
        )

        # Store must open cleanly with both consolidated=True and False,
        # and no .basin_bak_* entry may pollute the Zarr store root.
        with xr.open_zarr(store_uri, consolidated=True) as ds_cons:
            assert list(ds_cons['basin'].values) == ['b1', 'b2', long_id]
            np.testing.assert_allclose(
                ds_cons['cpc_precipitation'].sel(basin=long_id).values, 5.0
            )
        with xr.open_zarr(store_uri, consolidated=False) as ds_raw:
            assert list(ds_raw['basin'].values) == ['b1', 'b2', long_id]

        z_grp = zarr.open_group(store_uri, mode='r')
        assert not any(k.startswith('.basin_bak') for k in z_grp)
    finally:
        if fs.exists(root_path):
            fs.rm(root_path, recursive=True)


def test_is_date_chunk_written_checks_per_basin_completeness(
    tmp_path: Path,
) -> None:
    """I1: is_date_chunk_written requires every basin to be populated."""
    writer = MultiMetZarrWriter(tmp_path / 'per_basin')
    dates = list(pd.date_range('2025-01-01', periods=2, freq='D'))
    writer.initialize_zarr_store(Product.CPC, ['b1', 'b2'], dates)

    # Only b1 has finite data; b2 is still unwritten skeleton NaN -> False.
    writer.write_direct_chunk(
        Product.CPC,
        'cpc_precipitation',
        0,
        np.array([4.0, np.nan], dtype=np.float32),
    )
    writer.write_direct_chunk(
        Product.CPC,
        'cpc_missing_fraction',
        0,
        np.array([0.0, np.nan], dtype=np.float32),
    )
    assert not writer.is_date_chunk_written(Product.CPC, 0)

    # Marking b2 explicitly missing (missing_fraction == 1.0) -> True.
    writer.write_direct_chunk(
        Product.CPC,
        'cpc_missing_fraction',
        0,
        np.array([0.0, 1.0], dtype=np.float32),
    )
    assert writer.is_date_chunk_written(Product.CPC, 0)

    # Both basins having finite data -> True.
    writer.write_direct_chunk(
        Product.CPC,
        'cpc_precipitation',
        1,
        np.array([2.0, 3.0], dtype=np.float32),
    )
    writer.write_direct_chunk(
        Product.CPC,
        'cpc_missing_fraction',
        1,
        np.array([0.0, 0.0], dtype=np.float32),
    )
    assert writer.is_date_chunk_written(Product.CPC, 1)


def test_get_type_hints_zarr3_compatible() -> None:
    """typing.get_type_hints on write_direct_chunk succeeds under Zarr 3."""
    hints = typing.get_type_hints(MultiMetZarrWriter.write_direct_chunk)
    assert hints['root_group'] == zarr.Group | None


def test_product_metadata_json_integrity_and_licenses() -> None:
    """product_metadata.json has accurate provenance, licenses, no CHIRPS."""
    raw_text = (
        importlib.resources.files('openhydronet.multimet.timeseries_extractors')
        .joinpath('product_metadata.json')
        .read_text(encoding='utf-8')
    )
    assert 'CHIRPS' not in raw_text
    assert 'Open-MultiMet' not in raw_text
    assert 'Version 1.1' not in raw_text
    assert '"Version": "1.1"' not in raw_text
    assert '2024-11-18' not in raw_text
    assert 'three contiguous archives' not in raw_text

    # All Product enum members are present and loaded.
    assert set(PRODUCT_METADATA_ATTRS) == set(Product)
    assert not hasattr(Product, 'CHIRPS')
    assert not hasattr(Product, 'CHIRPS_GEFS')

    # HRES Open Data coverage starts 2024-02-29 (ssr/str 2024-03-06).
    hres_meta = PRODUCT_METADATA_ATTRS[Product.HRES]
    assert '2024-02-29' in hres_meta['Sources']
    assert '2024-03-06' in hres_meta['Sources']
    assert '2023-07-13' not in hres_meta['Sources']

    # IMERG license: NASA Earth Science Open Data Policy, no CC-BY-4.0.
    imerg_meta = PRODUCT_METADATA_ATTRS[Product.IMERG]
    assert 'NASA Earth Science Open Data Policy' in imerg_meta['License']
    assert 'CC-BY-4.0' not in imerg_meta['License']

    # ERA5-Land license: CC BY 4.0 (July 2025 migration).
    era5_meta = PRODUCT_METADATA_ATTRS[Product.ERA5_LAND]
    assert 'CC BY 4.0' in era5_meta['License']
    assert 'July 2025' in era5_meta['License']


def test_common_helpers_behavior(tmp_path: Path) -> None:
    """Verify _common helpers: UTC dates, cache dir, weights, sources, CLI."""
    # 1. normalize_utc_date
    ts_tz = pd.Timestamp('2025-05-01T23:30:00-05:00')
    assert _common.normalize_utc_date(ts_tz) == pd.Timestamp('2025-05-02')
    assert _common.normalize_utc_date('2025-05-01') == pd.Timestamp(
        '2025-05-01'
    )

    # 2. ensure_private_cache_dir
    cache_dir = _common.ensure_private_cache_dir(tmp_path / 'private_cache')
    assert cache_dir.is_dir()
    if hasattr(os, 'getuid'):
        assert stat.S_IMODE(cache_dir.lstat().st_mode) == 0o700
    link_path = tmp_path / 'cache_link'
    link_path.symlink_to(cache_dir)
    with pytest.raises(PermissionError, match='symlink'):
        _common.ensure_private_cache_dir(link_path)

    # 3. align_or_build_weights refuses silent rebuild on placeholder GDF
    lats = np.array([35.0, 35.5], dtype=np.float64)
    lons = np.array([-80.0, -79.5], dtype=np.float64)
    real_gdf = gpd.GeoDataFrame(
        {'geometry': [box(-80.25, 34.75, -79.25, 35.75)]},
        index=pd.Index(['b1'], name='basin'),
        crs='EPSG:4326',
    )
    wm = ZonalWeightMatrix.from_geodataframe(real_gdf, lats, lons)
    assert _common.weights_match_extractor(wm, real_gdf, lats, lons)
    placeholder_gdf = gpd.GeoDataFrame(
        {'geometry': [None]},
        index=pd.Index(['b1'], name='basin'),
        crs='EPSG:4326',
    )
    with pytest.raises(ValueError, match='cannot be aligned'):
        _common.align_or_build_weights(
            placeholder_gdf,
            np.array([10.0, 10.5]),
            np.array([10.0, 10.5]),
            weights_matrix=wm,
        )

    # 4. normalize_source_mode & parse_product_uri_pairs & CLI args
    assert _common.normalize_source_mode(Product.CPC, 'public') == 'psl'
    assert _common.normalize_source_mode(Product.HRES, 'ecmwf') == 'open_data'
    with pytest.raises(ValueError, match='Invalid source'):
        _common.normalize_source_mode(Product.CPC, 'totally_bogus')
    assert _common.parse_product_uri_pairs(['cpc=gs://b/c.zarr']) == {
        'CPC': 'gs://b/c.zarr'
    }

    parser = argparse.ArgumentParser()
    _common.add_common_extraction_args(parser, include_dask=True)
    ns = parser.parse_args(
        [
            '--basins-path',
            'a.geojson',
            '--output-dir',
            str(tmp_path / 'out'),
            '--start-date',
            '2025-01-01',
            '--end-date',
            '2025-01-02',
            '--no-resume',
            '--no-bounding-box',
            '--n-workers',
            '4',
        ]
    )
    assert ns.resume is False
    assert ns.use_bounding_box is False
    assert ns.num_workers == 4


def test_hres_is_date_chunk_written_mixed_era_radiation(
    tmp_path: Path,
) -> None:
    """Mixed-era HRES store treats radiation as optional before 2024-03-06."""
    writer = MultiMetZarrWriter(tmp_path)
    dates = [pd.Timestamp('2023-01-09'), pd.Timestamp('2024-03-10')]
    writer.initialize_zarr_store(Product.HRES, ['b1'], dates)

    ones = np.ones((1, 10), dtype=np.float32)
    zeros = np.zeros((1, 10), dtype=np.float32)
    for day_idx in (0, 1):
        for band in (
            'hres_temperature_2m',
            'hres_surface_pressure',
            'hres_total_precipitation',
        ):
            writer.write_direct_chunk(Product.HRES, band, day_idx, ones)
        writer.write_direct_chunk(
            Product.HRES, 'hres_missing_fraction', day_idx, zeros
        )

    assert writer.is_date_chunk_written(Product.HRES, 0) is True
    assert writer.is_date_chunk_written(Product.HRES, 1) is False

    for rad_band in (
        'hres_surface_net_solar_radiation',
        'hres_surface_net_thermal_radiation',
    ):
        writer.write_direct_chunk(Product.HRES, rad_band, 1, ones)
    assert writer.is_date_chunk_written(Product.HRES, 1) is True


@pytest.mark.parametrize('four_d_first', [False, True])
def test_merge_4d_ensemble_with_3d_missing_fraction_fallback(
    tmp_path: Path, *, four_d_first: bool
) -> None:
    """4D ensemble merge reduces use_new over member axis for 3D mask."""
    import zarr  # noqa: PLC0415

    writer = MultiMetZarrWriter(tmp_path)
    store_path = writer.get_store_path(Product.AIFS_ENS)
    dates = pd.date_range('2025-01-01', periods=1, freq='D')
    basins = np.array(['b1'], dtype='<U22')
    members = np.array([0, 1], dtype=np.int64)
    leads = np.arange(1, 3, dtype=np.int64)
    coords = {
        'basin': basins,
        'date': dates.to_numpy(),
        'ensemble_member': members,
        'lead_time': leads,
    }
    init_ds = xr.Dataset(
        data_vars={
            'aifs_ens_temperature_2m_mean': (
                ['basin', 'date', 'lead_time'],
                np.full((1, 1, 2), np.nan, dtype=np.float32),
            ),
            'aifs_ens_temperature_2m_ensemble': (
                ['basin', 'date', 'ensemble_member', 'lead_time'],
                np.full((1, 1, 2, 2), np.nan, dtype=np.float32),
            ),
            'aifs_ens_missing_fraction': (
                ['basin', 'date', 'lead_time'],
                np.ones((1, 1, 2), dtype=np.float32),
            ),
        },
        coords=coords,
    )
    init_ds.to_zarr(store_path, mode='w', zarr_format=2, consolidated=True)

    ens_vals = np.array([[[[5.0, np.nan], [np.nan, np.nan]]]], dtype=np.float32)
    mean_vals = np.full((1, 1, 2), np.nan, dtype=np.float32)
    miss_vals = np.array([[[0.2, 0.2]]], dtype=np.float32)
    dvars = (
        {
            'aifs_ens_temperature_2m_ensemble': (
                ['basin', 'date', 'ensemble_member', 'lead_time'],
                ens_vals,
            ),
            'aifs_ens_temperature_2m_mean': (
                ['basin', 'date', 'lead_time'],
                mean_vals,
            ),
            'aifs_ens_missing_fraction': (
                ['basin', 'date', 'lead_time'],
                miss_vals,
            ),
        }
        if four_d_first
        else {
            'aifs_ens_temperature_2m_mean': (
                ['basin', 'date', 'lead_time'],
                mean_vals,
            ),
            'aifs_ens_temperature_2m_ensemble': (
                ['basin', 'date', 'ensemble_member', 'lead_time'],
                ens_vals,
            ),
            'aifs_ens_missing_fraction': (
                ['basin', 'date', 'lead_time'],
                miss_vals,
            ),
        }
    )
    ds_aligned = xr.Dataset(data_vars=dvars, coords=coords)
    writer._merge_aligned_dataset(  # noqa: SLF001
        ds_aligned,
        Product.AIFS_ENS,
        store_path,
        [0],
        effective_preserve=True,
        all_basins_in_incoming=True,
        in_incoming_mask=np.array([True]),
    )
    z_root = zarr.open_group(store_path, mode='r')
    # Lead 0 had a valid member -> updated to 0.2; lead 1 stays 1.0.
    np.testing.assert_allclose(
        np.asarray(z_root['aifs_ens_missing_fraction'][:])[0, 0],
        [0.2, 1.0],
        atol=1e-6,
    )


def test_remove_store_path_rejects_chaining_and_symlinks(
    tmp_path: Path,
) -> None:
    """Verify remove_store_path rejects '::' URIs and symlink directories."""
    with pytest.raises(ValueError, match='::'):
        remove_store_path('simplecache::gs://bucket/store.zarr')

    victim = tmp_path / 'victim.zarr'
    victim.mkdir()
    sentinel = victim / 'keep.txt'
    sentinel.write_text('precious', encoding='utf-8')
    link = tmp_path / 'link.zarr'
    link.symlink_to(victim, target_is_directory=True)

    with pytest.raises(ValueError, match='symlink'):
        remove_store_path(link)
    assert sentinel.read_text(encoding='utf-8') == 'precious'


def test_expand_date_range_strips_stale_chunk_encoding(
    writer: MultiMetZarrWriter,
) -> None:
    """Verify expand_date_range rewrites stores with date_chunk > 1."""
    dates = pd.date_range('2020-01-10', periods=4, freq='D')
    store_path = Path(writer.get_store_path(Product.CPC))
    store_path.parent.mkdir(parents=True, exist_ok=True)
    ds = _make_cpc_ds(['b1'], dates, 3.5).chunk({'basin': 1, 'date': 4})
    ds.to_zarr(store_path, mode='w', zarr_format=2, consolidated=True)

    all_dates, indices = writer.expand_date_range(
        Product.CPC, pd.date_range('2020-01-08', periods=2, freq='D')
    )
    assert len(all_dates) == 6
    assert indices == [0, 1]
    with xr.open_zarr(store_path, consolidated=True) as reopened:
        vals = reopened['cpc_precipitation'].to_numpy()[0]
        assert np.isnan(vals[:2]).all()
        np.testing.assert_allclose(vals[2:], 3.5)


def test_is_date_chunk_written_checks_4d_ensemble_and_missing_var(
    tmp_path: Path,
) -> None:
    """Verify 4D ensemble member bands and ens_missing_fraction are checked."""
    writer = MultiMetZarrWriter(tmp_path / 'ens_check')
    dates = list(pd.date_range('2025-01-01', periods=2, freq='D'))
    store_path = writer.initialize_zarr_store(
        Product.AIFS_ENS,
        ['b1'],
        dates,
        include_ensemble_members=True,
        ensemble_members=[0, 1],
    )
    z_root = zarr.open_group(store_path, mode='r+')
    for band in PRODUCT_BANDS[Product.AIFS_ENS]:
        z_root[band][:, 0, :] = 1.0
    z_root['aifs_ens_missing_fraction'][:, 0, :] = 0.0

    # Summary bands populated, but 4D ensemble member bands are still NaN.
    assert writer.is_date_chunk_written(Product.AIFS_ENS, 0) is False

    ens_bands = ENSEMBLE_MEMBER_BANDS[Product.AIFS_ENS]
    ens_miss = ENSEMBLE_MISSING_FRACTION_VAR[Product.AIFS_ENS]
    for eb in ens_bands:
        z_root[eb][:, 0, 0, 0] = 2.0
    assert writer.is_date_chunk_written(Product.AIFS_ENS, 0) is True
    assert (
        writer.is_date_chunk_written(Product.AIFS_ENS, 0, var_name=ens_bands[0])
        is True
    )

    # All-NaN 4D band marked explicitly missing via ens_missing_fraction == 1.
    for eb in ens_bands:
        z_root[eb][:, 0, :, :] = np.nan
    z_root[ens_miss][:, 0, :, :] = 1.0
    assert writer.is_date_chunk_written(Product.AIFS_ENS, 0) is True


def test_resolve_weights_cache_path_nonexistent_dir(tmp_path: Path) -> None:
    """Verify non-existent paths without .npz suffix resolve per product."""
    missing_dir = tmp_path / 'weights_dir'
    assert _common.resolve_weights_cache_path(str(missing_dir), 'CPC') == (
        missing_dir / 'weights_cpc.npz'
    )
    missing_npz = tmp_path / 'single.npz'
    assert (
        _common.resolve_weights_cache_path(str(missing_npz), 'CPC')
        == missing_npz
    )


def test_is_date_chunk_written_4d_falls_back_to_3d_missing_fraction(
    tmp_path: Path,
) -> None:
    """Verify 4D ensemble band falls back to 3D missing_fraction when absent."""
    writer = MultiMetZarrWriter(tmp_path / 'ens_fallback')
    dates = list(pd.date_range('2025-01-01', periods=1, freq='D'))
    store_path = writer.initialize_zarr_store(
        Product.AIFS_ENS,
        ['b1'],
        dates,
        include_ensemble_members=True,
        ensemble_members=[0, 1],
    )
    ens_miss = ENSEMBLE_MISSING_FRACTION_VAR[Product.AIFS_ENS]
    assert ens_miss is not None
    z_root = zarr.open_group(store_path, mode='r+')
    del z_root[ens_miss]
    writer.consolidate_metadata(Product.AIFS_ENS)
    z_root = zarr.open_group(store_path, mode='r+')
    assert ens_miss not in z_root
    z_root['aifs_ens_missing_fraction'][:, 0, :] = 1.0
    assert writer.is_date_chunk_written(Product.AIFS_ENS, 0) is True

    z_root['aifs_ens_missing_fraction'][:, 0, :] = 0.0
    assert writer.is_date_chunk_written(Product.AIFS_ENS, 0) is False


def test_remove_store_path_dotdot_and_symlink_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify .. & symlink ancestors succeed while leaf symlinks fail."""
    # 1. Prepend expand_date_range under a symlinked parent dir leaves no tmp.
    real_root = tmp_path / 'real_root'
    real_root.mkdir()
    sym_root = tmp_path / 'sym_root'
    sym_root.symlink_to(real_root, target_is_directory=True)
    out_dir = sym_root / 'out'
    writer = MultiMetZarrWriter(out_dir)
    writer.write_or_append(
        _make_cpc_ds(['b1'], pd.date_range('2020-01-10', periods=2), 2.0),
        Product.CPC,
        overwrite=True,
    )
    writer.expand_date_range(
        Product.CPC, pd.date_range('2020-01-08', periods=2)
    )
    assert not list((real_root / 'out').glob('.tmp_swap_*'))
    assert not list((real_root / 'out').glob('*.bak_*'))

    # 2. Relative '../store.zarr' succeeds; leaf symlink is rejected.
    work = tmp_path / 'work'
    work.mkdir()
    rel = tmp_path / 'rel.zarr'
    rel.mkdir()
    monkeypatch.chdir(work)
    remove_store_path('../rel.zarr')
    assert not rel.exists()

    victim = tmp_path / 'victim.zarr'
    victim.mkdir()
    link = tmp_path / 'link.zarr'
    link.symlink_to(victim, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        remove_store_path(link)
    assert victim.is_dir()


def test_rollback_cleanup_failures_preserve_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify rollback restore/cleanup errors never mask original errors."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        zarr_writer as zw,
    )

    # 1. _swap_store_directory rollback errors do not mask original error.
    target = tmp_path / 'target.zarr'
    target.mkdir()
    staging = tmp_path / 'staging'
    staging.mkdir()
    staged_store = staging / 'new.zarr'
    staged_store.mkdir()

    def _fail_remove(_path: object) -> None:
        raise ValueError('cleanup failure')

    orig_move = zw.shutil.move
    calls = {'n': 0}

    def _scripted_move(src: str, dst: str) -> str:
        calls['n'] += 1
        if calls['n'] == 1:
            return orig_move(src, dst)
        if calls['n'] == 2:
            raise RuntimeError('original swap failure')
        raise OSError('restore failure')

    with monkeypatch.context() as mp:
        mp.setattr(zw.shutil, 'move', _scripted_move)
        mp.setattr(zw, 'remove_store_path', _fail_remove)
        with pytest.raises(RuntimeError, match='original swap failure'):
            zw._swap_store_directory(  # noqa: SLF001
                str(staged_store), str(target), tmp_parent_dir=str(staging)
            )

    # 2. _rewrite_local_basin_coord rollback errors do not mask original error.
    basin_store = tmp_path / 'basin_out'
    basin_writer = MultiMetZarrWriter(basin_store)
    sp = Path(
        basin_writer.write_or_append(
            _make_cpc_ds(['b1'], pd.date_range('2020-01-01', periods=1), 1.0),
            Product.CPC,
            overwrite=True,
        )
    )
    orig_replace = Path.replace
    rep_calls = {'n': 0}

    def _scripted_replace(self: Path, dst: Path) -> Path:
        if self.name not in ('basin', 'basin_old'):
            return orig_replace(self, dst)
        rep_calls['n'] += 1
        if rep_calls['n'] == 1:
            return orig_replace(self, dst)
        if rep_calls['n'] == 2:
            raise RuntimeError('original replace failure')
        raise OSError('restore replace failure')

    coord_ds = xr.Dataset(coords={'basin': np.array(['b1'], dtype='<U10')})
    with monkeypatch.context() as mp:
        mp.setattr(Path, 'replace', _scripted_replace)
        with pytest.raises(RuntimeError, match='original replace failure'):
            basin_writer._rewrite_local_basin_coord(  # noqa: SLF001
                Product.CPC, str(sp), coord_ds, 'suf'
            )
    assert rep_calls['n'] == 3
    backup_dir = (
        basin_store / f'.tmp_coord_{Product.CPC.value}_suf' / 'basin_old'
    )
    assert backup_dir.is_dir()
    assert not (sp / 'basin').exists()


def test_local_basin_coord_cleanup_failure_preserves_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Post-restore cleanup failure never masks the original replace error."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        zarr_writer as zw,
    )

    basin_store = tmp_path / 'basin_out'
    basin_writer = MultiMetZarrWriter(basin_store)
    sp = Path(
        basin_writer.write_or_append(
            _make_cpc_ds(['b1'], pd.date_range('2020-01-01', periods=1), 1.0),
            Product.CPC,
            overwrite=True,
        )
    )
    coord_ds = xr.Dataset(coords={'basin': np.array(['b1'], dtype='<U10')})
    orig_replace = Path.replace
    rep_calls = {'n': 0}

    def _fail_swap_only(self: Path, dst: Path) -> Path:
        if self.name not in ('basin', 'basin_old'):
            return orig_replace(self, dst)
        rep_calls['n'] += 1
        if rep_calls['n'] == 2:
            raise RuntimeError('original replace failure')
        return orig_replace(self, dst)

    def _fail_remove(_path: object) -> None:
        raise ValueError('cleanup failure')

    with monkeypatch.context() as mp:
        mp.setattr(Path, 'replace', _fail_swap_only)
        mp.setattr(zw, 'remove_store_path', _fail_remove)
        with pytest.raises(RuntimeError, match='original replace failure'):
            basin_writer._rewrite_local_basin_coord(  # noqa: SLF001
                Product.CPC, str(sp), coord_ds, 'suf2'
            )
    assert rep_calls['n'] == 3
    assert (sp / 'basin').is_dir()


def test_remote_basin_coord_rollback_exists_failure_preserves_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient fs.exists error during rollback keeps original write error."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        zarr_writer as zw,
    )

    basin_writer = MultiMetZarrWriter(tmp_path / 'remote_out')
    coord_ds = xr.Dataset(coords={'basin': np.array(['b1'], dtype='<U10')})

    class _FlakyRemoteFS:
        def __init__(self) -> None:
            self.exists_calls = 0

        def exists(self, _path: str) -> bool:
            self.exists_calls += 1
            if self.exists_calls == 1:
                return True
            raise OSError('transient fs.exists failure')

        def copy(
            self, _src: str, _dst: str, *, recursive: bool = False
        ) -> None:
            del recursive

        def rm(self, _path: str, *, recursive: bool = False) -> None:
            del recursive

    flaky_fs = _FlakyRemoteFS()

    def _fail_to_zarr(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError('original remote write failure')

    with monkeypatch.context() as mp:
        mp.setattr(
            zw.fsspec.core,
            'url_to_fs',
            lambda _url: (flaky_fs, 'bucket/cpc.zarr'),
        )
        mp.setattr(zw, '_safe_to_zarr', _fail_to_zarr)
        with pytest.raises(RuntimeError, match='original remote write failure'):
            basin_writer._rewrite_remote_basin_coord(  # noqa: SLF001
                'gs://bucket/cpc.zarr', coord_ds, 'rsuf'
            )
    assert flaky_fs.exists_calls == 2
