# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for openhydronet.model.datasetzoo.caravan."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openhydronet.model.datasetzoo import caravan


@pytest.fixture
def mock_caravan_dir(tmp_path):
    """Create Caravan directory structure with attributes and timeseries."""
    root = tmp_path / 'caravan_data'
    attr_dir = root / 'attributes' / 'camelsus'
    attr_dir.mkdir(parents=True)

    # Attributes CSV
    attr_df = pd.DataFrame({
        'gauge_id': ['camelsus_01022500', 'camelsus_01547700'],
        'area': [100.5, 250.0],
        'p_mean': [3.5, 4.2],
    })
    attr_df.to_csv(attr_dir / 'attributes_other.csv', index=False)

    # Timeseries netCDF
    ts_nc_dir = root / 'timeseries' / 'netcdf' / 'camelsus'
    ts_nc_dir.mkdir(parents=True)

    dates = pd.date_range('2020-01-01', periods=10, freq='D')
    for basin in ['camelsus_01022500', 'camelsus_01547700']:
        ds = xr.Dataset(
            {
                'streamflow': (['date'], np.random.rand(10).astype(np.float32)),
                'precipitation': (
                    ['date'],
                    np.random.rand(10).astype(np.float32),
                ),
            },
            coords={'date': dates},
        )
        ds.to_netcdf(ts_nc_dir / f'{basin}.nc')
        ds.close()

    # Timeseries CSV
    ts_csv_dir = root / 'timeseries' / 'csv' / 'camelsus'
    ts_csv_dir.mkdir(parents=True)
    for basin in ['camelsus_01022500', 'camelsus_01547700']:
        df = pd.DataFrame({
            'date': dates,
            'streamflow': np.random.rand(10).astype(np.float32),
            'precipitation': np.random.rand(10).astype(np.float32),
        })
        df.to_csv(ts_csv_dir / f'{basin}.csv', index=False)

    return root


@pytest.mark.unit
def test_load_caravan_attributes(mock_caravan_dir):
    # Load all attributes
    ds = caravan.load_caravan_attributes(data_dir=mock_caravan_dir)
    assert 'basin' in ds.coords
    assert len(ds['basin']) == 2
    assert 'area' in ds.data_vars or 'area' in ds.coords
    ds.close()

    # Subdataset loading
    ds_sub = caravan.load_caravan_attributes(
        data_dir=mock_caravan_dir, subdataset='camelsus'
    )
    assert len(ds_sub['basin']) == 2
    ds_sub.close()

    # Specific basins
    ds_basin = caravan.load_caravan_attributes(
        data_dir=mock_caravan_dir,
        basins=['camelsus_01022500'],
    )
    assert len(ds_basin['basin']) == 1
    ds_basin.close()

    # Missing subdataset error
    with pytest.raises(FileNotFoundError, match='No subdataset non_existent'):
        caravan.load_caravan_attributes(
            data_dir=mock_caravan_dir, subdataset='non_existent'
        )

    # Missing basin in attribute file error
    with pytest.raises(ValueError, match='missing static attributes'):
        caravan.load_caravan_attributes(
            data_dir=mock_caravan_dir,
            basins=['camelsus_missing_gauge'],
        )


@pytest.mark.unit
def test_load_csvs_as_ds(mock_caravan_dir):
    ts_csv = mock_caravan_dir / 'timeseries' / 'csv' / 'camelsus'
    csv_paths = {
        'camelsus_01022500': ts_csv / 'camelsus_01022500.csv',
        'camelsus_01547700': ts_csv / 'camelsus_01547700.csv',
    }
    ds = caravan.load_csvs_as_ds(csv_paths)
    assert 'basin' in ds.dims or 'basin' in ds.coords
    assert 'date' in ds.dims or 'date' in ds.coords
    assert 'streamflow' in ds.data_vars
    ds.close()


@pytest.mark.unit
def test_load_caravan_timeseries_together_netcdf(mock_caravan_dir):
    basins = ['camelsus_01022500', 'camelsus_01547700']
    ds = caravan.load_caravan_timeseries_together(
        data_dir=mock_caravan_dir,
        basins=basins,
        target_features=['streamflow'],
        csv=False,
    )
    assert 'basin' in ds.coords
    assert 'streamflow' in ds.data_vars
    assert len(ds['basin']) == 2
    ds.close()


@pytest.mark.unit
def test_load_caravan_timeseries_together_csv(mock_caravan_dir):
    basins = ['camelsus_01022500']
    ds = caravan.load_caravan_timeseries_together(
        data_dir=mock_caravan_dir,
        basins=basins,
        target_features=['streamflow'],
        csv=True,
    )
    assert 'streamflow' in ds.data_vars
    ds.close()


@pytest.mark.unit
def test_load_caravan_timeseries_missing_file_error(mock_caravan_dir):
    with pytest.raises(FileNotFoundError, match='No basin file found'):
        caravan.load_caravan_timeseries_together(
            data_dir=mock_caravan_dir,
            basins=['camelsus_nonexistent'],
            target_features=['streamflow'],
            csv=False,
        )


@pytest.mark.unit
def test_resolve_zarr_store_and_missing_paths(mock_caravan_dir, tmp_path):
    # GCS URI normalization
    assert (
        caravan._resolve_zarr_store('gs:/bucket/path', 'attributes.zarr')
        == 'gs://bucket/path/attributes.zarr'
    )
    assert (
        caravan._resolve_zarr_store(
            'gs://bucket/path/custom.zarr/', 'attributes.zarr'
        )
        == 'gs://bucket/path/custom.zarr'
    )

    # Missing explicit .zarr path must raise FileNotFoundError immediately
    # and never fall back to CSV/NetCDF even if sibling CSV/NetCDF files exist
    with pytest.raises(FileNotFoundError, match='Zarr store not found'):
        caravan.load_caravan_attributes(
            data_dir=mock_caravan_dir / 'missing_attributes.zarr'
        )
    with pytest.raises(FileNotFoundError, match='Zarr store not found'):
        caravan.load_caravan_timeseries(
            data_dir=mock_caravan_dir / 'missing_streamflow.zarr',
            basins=['camelsus_01022500'],
            target_features=['streamflow'],
        )

    # Missing data_dir must raise FileNotFoundError immediately
    with pytest.raises(FileNotFoundError, match='Data path not found'):
        caravan.load_caravan_attributes(data_dir=tmp_path / 'does_not_exist')
    with pytest.raises(FileNotFoundError, match='Data path not found'):
        caravan.load_caravan_timeseries(
            data_dir=tmp_path / 'does_not_exist',
            basins=['camelsus_01022500'],
            target_features=['streamflow'],
        )


@pytest.mark.unit
def test_caravan_strict_feature_validation(mock_caravan_dir, tmp_path):
    # Legacy CSV attributes: missing requested feature raises ValueError
    with pytest.raises(
        ValueError, match=r'Requested static attributes.*not found'
    ):
        caravan.load_caravan_attributes(
            data_dir=mock_caravan_dir,
            features=['area', 'nonexistent_attr'],
        )

    # Legacy NetCDF/CSV timeseries: missing target feature raises ValueError
    for csv in (False, True):
        with pytest.raises(
            ValueError, match=r'Requested target features.*not found'
        ):
            caravan.load_caravan_timeseries(
                data_dir=mock_caravan_dir,
                basins=['camelsus_01022500'],
                target_features=['streamflow', 'nonexistent_target'],
                csv=csv,
            )

    # Zarr attributes and streamflow stores: valid load + missing feature ValueError
    zarr_root = tmp_path / 'zarr_caravan'
    attr_ds = xr.Dataset(
        {'area': (('basin',), np.array([100.5], dtype=np.float32))},
        coords={'basin': ['camelsus_01022500']},
    )
    attr_ds.to_zarr(zarr_root / 'attributes.zarr', mode='w')

    ts_ds = xr.Dataset(
        {
            'streamflow': (
                ('basin', 'date'),
                np.ones((1, 5), dtype=np.float32),
            )
        },
        coords={
            'basin': ['camelsus_01022500'],
            'date': pd.date_range('2020-01-01', periods=5, freq='D'),
        },
    )
    ts_ds.to_zarr(zarr_root / 'streamflow.zarr', mode='w')

    loaded_attr = caravan.load_caravan_attributes(
        data_dir=zarr_root, features=['area']
    )
    assert 'area' in loaded_attr
    with pytest.raises(
        ValueError, match=r'Requested static attributes.*not found'
    ):
        caravan.load_caravan_attributes(
            data_dir=zarr_root, features=['missing_attr']
        )

    loaded_ts = caravan.load_caravan_timeseries(
        data_dir=zarr_root,
        basins=['camelsus_01022500'],
        target_features=['streamflow'],
    )
    assert 'streamflow' in loaded_ts
    with pytest.raises(
        ValueError, match=r'Requested target features.*not found'
    ):
        caravan.load_caravan_timeseries(
            data_dir=zarr_root,
            basins=['camelsus_01022500'],
            target_features=['missing_target'],
        )


@pytest.mark.unit
def test_multi_store_attributes_closes_handles_and_promotes_coords(
    tmp_path,
) -> None:
    """Multi-store loader closes handles, promotes 1D coords, and drops extra coords."""
    store1 = tmp_path / 's1_zarr'
    store2 = tmp_path / 's2_nc'
    store2.mkdir()
    xr.Dataset(
        {'area': (('basin',), np.array([10.0, 20.0], dtype=np.float32))},
        coords={
            'basin': ['b1', 'b2'],
            'elev_coord': (('basin',), np.array([100, 200], dtype=np.int32)),
            'lat': (('basin',), np.array([40.0, 41.0], dtype=np.float32)),
        },
    ).to_zarr(store1 / 'attributes.zarr', mode='w')
    xr.Dataset(
        {'p_mean': (('basin',), np.array([1.5, 2.5], dtype=np.float32))},
        coords={
            'basin': ['b1', 'b2'],
            'slope_coord': (('basin',), np.array([0.1, 0.2], dtype=np.float32)),
            # Conflicting unrequested coord must not trigger MergeError.
            'lat': (('basin',), np.array([40.0001, 41.0001], dtype=np.float32)),
        },
    ).to_netcdf(store2 / 'attrs.nc')

    merged = caravan.load_caravan_attributes(
        data_dir=[store1, store2],
        basins=['b1', 'b2'],
        features=['area', 'elev_coord', 'p_mean', 'slope_coord'],
    )
    try:
        assert set(merged.data_vars) == {
            'area',
            'elev_coord',
            'p_mean',
            'slope_coord',
        }
        assert 'lat' not in merged.coords
        assert merged['elev_coord'].dtype == np.float32
    finally:
        merged.close()

    with pytest.raises(
        ValueError, match=r'Requested static attributes.*missing_attr'
    ) as exc_info:
        caravan.load_caravan_attributes(
            data_dir=[store1, store2],
            basins=['b1', 'b2'],
            features=['area', 'missing_attr'],
        )
    assert 'PosixPath' not in str(exc_info.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    'bad_basin',
    ['../outside_01', '.._01', 'a/b_01', '_missingprefix'],
)
def test_caravan_rejects_basin_prefix_path_traversal(
    mock_caravan_dir: Path, bad_basin: str
) -> None:
    """Basin-derived subdataset prefixes must reject path traversal."""
    with pytest.raises(ValueError, match='Invalid'):
        caravan.load_caravan_attributes(
            data_dir=mock_caravan_dir,
            basins=[bad_basin],
        )
    with pytest.raises(ValueError, match='Invalid'):
        caravan.load_caravan_timeseries_together(
            data_dir=mock_caravan_dir,
            basins=[bad_basin],
            target_features=['streamflow'],
            csv=False,
        )


@pytest.mark.unit
def test_caravan_timeseries_rejects_traversal_in_basin_filename(
    mock_caravan_dir: Path,
) -> None:
    """Full basin IDs used as timeseries filenames must reject traversal."""
    with pytest.raises(ValueError, match='Invalid basin ID'):
        caravan.load_caravan_timeseries_together(
            data_dir=mock_caravan_dir,
            basins=['camelsus_../evil'],
            target_features=['streamflow'],
            csv=False,
        )


@pytest.mark.unit
def test_caravan_rejects_symlink_escape_in_subdataset(
    mock_caravan_dir: Path, tmp_path: Path
) -> None:
    """Symlinked subdataset dirs escaping the Caravan root must be rejected."""
    outside = tmp_path / 'outside_subdataset'
    outside.mkdir()
    (outside / 'attributes_other.csv').write_text(
        'gauge_id,area\nescape_01,10.0\n', encoding='utf-8'
    )
    (mock_caravan_dir / 'attributes' / 'escape').symlink_to(outside)
    with pytest.raises(ValueError, match='escapes'):
        caravan.load_caravan_attributes(
            data_dir=mock_caravan_dir,
            basins=['escape_01'],
        )

    (mock_caravan_dir / 'timeseries' / 'netcdf' / 'escape').symlink_to(outside)
    with pytest.raises(ValueError, match='escapes'):
        caravan.load_caravan_timeseries_together(
            data_dir=mock_caravan_dir,
            basins=['escape_01'],
            target_features=['streamflow'],
            csv=False,
        )
