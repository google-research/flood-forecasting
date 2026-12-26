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

"""Unit tests for googlehydrology.datasetzoo.caravan."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from googlehydrology.datasetzoo import caravan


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
def test_load_caravan_timeseries_together_keeps_hourly_values(
    tmp_path: Path,
) -> None:
    """Sub-daily files are reindexed on their own frequency, not daily."""
    ts_dir = tmp_path / 'timeseries' / 'netcdf' / 'camelsus'
    ts_dir.mkdir(parents=True)
    dates = pd.date_range('2020-01-01', periods=48, freq='h')
    basins = ['camelsus_01022500', 'camelsus_01547700']
    for i, basin in enumerate(basins):
        ds = xr.Dataset(
            {
                'streamflow': (
                    ['date'],
                    np.arange(48, dtype=np.float32) + i,
                ),
            },
            coords={'date': dates},
        )
        ds.to_netcdf(ts_dir / f'{basin}.nc')
        ds.close()

    ds = caravan.load_caravan_timeseries_together(
        data_dir=tmp_path,
        basins=basins,
        target_features=['streamflow'],
        csv=False,
    ).compute()

    n_hours = 48
    dates_out = ds['date'].to_numpy()
    assert len(dates_out) == n_hours
    assert pd.Timedelta(dates_out[1] - dates_out[0]) == pd.Timedelta(hours=1)
    assert not ds['streamflow'].isnull().any()  # noqa: PD003 (xarray)
    np.testing.assert_array_equal(
        ds['streamflow'].sel(basin=basins[1]).to_numpy(),
        np.arange(48, dtype=np.float32) + 1,
    )


def _write_basins(
    tmp_path: Path, index_by_basin: dict[str, object]
) -> tuple[Path, list[str]]:
    """Write one NetCDF per basin, with values 0..n-1 on the given index."""
    ts_dir = tmp_path / 'timeseries' / 'netcdf' / 'camelsus'
    ts_dir.mkdir(parents=True)
    for basin, index in index_by_basin.items():
        values = np.arange(len(index), dtype=np.float32)
        ds = xr.Dataset(
            {'streamflow': (['date'], values)}, coords={'date': index}
        )
        ds.to_netcdf(ts_dir / f'{basin}.nc')
        ds.close()
    return tmp_path, list(index_by_basin)


def _load(tmp_path: Path, index_by_basin: dict[str, object]) -> xr.Dataset:
    data_dir, basins = _write_basins(tmp_path, index_by_basin)
    return caravan.load_caravan_timeseries_together(
        data_dir=data_dir,
        basins=basins,
        target_features=['streamflow'],
        csv=False,
    ).compute()


@pytest.mark.unit
def test_load_caravan_timeseries_together_missing_timestamps_raise(
    tmp_path: Path,
) -> None:
    """Missing timestamps raise with the gap counts and the fix."""
    dates = pd.date_range('2000-01-01', periods=10, freq='D')
    dates = dates.delete([2, 3, 6])  # gaps of 2 and 1 missing days
    with pytest.raises(
        ValueError,
        match=r'camelsus_01022500.*2 gaps \(3 missing steps of 1D, '
        r'largest 3D\).*NaN',
    ):
        _load(tmp_path, {'camelsus_01022500': dates})


@pytest.mark.unit
def test_load_caravan_timeseries_together_nan_values_load(
    tmp_path: Path,
) -> None:
    """NaN values on a continuous index are valid and kept as NaN."""
    dates = pd.date_range('2000-01-01', periods=10, freq='D')
    ds = _load(tmp_path, {'camelsus_01022500': dates})
    assert ds['streamflow'].sizes['date'] == len(dates)

    ts_file = tmp_path / 'timeseries' / 'netcdf' / 'camelsus'
    values = np.arange(10, dtype=np.float32)
    values[[2, 3]] = np.nan
    xr.Dataset(
        {'streamflow': (['date'], values)}, coords={'date': dates}
    ).to_netcdf(ts_file / 'camelsus_01022500.nc')
    ds = caravan.load_caravan_timeseries_together(
        data_dir=tmp_path,
        basins=['camelsus_01022500'],
        target_features=['streamflow'],
        csv=False,
    ).compute()
    n_nan = 2
    assert int(ds['streamflow'].isnull().sum()) == n_nan  # noqa: PD003 (xarray)


@pytest.mark.unit
def test_load_caravan_timeseries_together_monthly_data_loads(
    tmp_path: Path,
) -> None:
    """Calendar months have unequal steps but are not gaps."""
    dates = pd.date_range('2000-01-01', periods=12, freq='MS')
    ds = _load(tmp_path, {'camelsus_01022500': dates})
    n_valid = int(ds['streamflow'].notnull().sum())  # noqa: PD004 (xarray)
    assert n_valid == len(dates)


@pytest.mark.unit
def test_load_caravan_timeseries_together_unsorted_dates_raise(
    tmp_path: Path,
) -> None:
    """Unsorted dates raise instead of silently falling back to daily."""
    dates = pd.date_range('2020-01-01', periods=6, freq='h')
    dates = dates[[0, 2, 1, 3, 4, 5]]
    with pytest.raises(ValueError, match=r'camelsus_01022500.*not sorted'):
        _load(tmp_path, {'camelsus_01022500': dates})


@pytest.mark.unit
def test_load_caravan_timeseries_together_duplicate_dates_raise(
    tmp_path: Path,
) -> None:
    """Duplicated dates raise."""
    dates = pd.DatetimeIndex(
        ['2020-01-01', '2020-01-02', '2020-01-02', '2020-01-03']
    )
    with pytest.raises(ValueError, match=r'camelsus_01022500.*duplicates'):
        _load(tmp_path, {'camelsus_01022500': dates})


@pytest.mark.unit
def test_load_caravan_timeseries_together_integer_time_raises(
    tmp_path: Path,
) -> None:
    """A date axis that is not decoded to datetimes raises."""
    with pytest.raises(ValueError, match=r'camelsus_01022500.*datetimes'):
        _load(tmp_path, {'camelsus_01022500': np.arange(10)})


@pytest.mark.unit
def test_load_caravan_timeseries_together_stray_timestamp_raises(
    tmp_path: Path,
) -> None:
    """One off-step timestamp raises with the common step and the count."""
    dates = pd.date_range('2020-01-01', periods=10, freq='15min')
    dates = dates.delete(5).insert(5, dates[5] + pd.Timedelta(minutes=7))
    with pytest.raises(ValueError, match=r'camelsus_01022500.*15min.*2 steps'):
        _load(tmp_path, {'camelsus_01022500': dates})


@pytest.mark.unit
def test_load_caravan_timeseries_together_mixed_steps_raise(
    tmp_path: Path,
) -> None:
    """Daily and hourly basins in one batch raise and list each step."""
    with pytest.raises(
        ValueError, match=r'camelsus_01022500: 1D.*camelsus_01547700: 1h'
    ):
        _load(
            tmp_path,
            {
                'camelsus_01022500': pd.date_range('2020-01-01', periods=5),
                'camelsus_01547700': pd.date_range(
                    '2020-01-01', periods=48, freq='h'
                ),
            },
        )


@pytest.mark.unit
def test_load_caravan_timeseries_together_phase_offset_raises(
    tmp_path: Path,
) -> None:
    """Values whose timestamps miss the batch grid raise with a count."""
    on_grid = pd.date_range('2020-01-01 00:00', periods=10, freq='h')
    shifted = pd.date_range('2020-01-01 00:30', periods=10, freq='h')
    with pytest.raises(ValueError, match=r'camelsus_01547700: 10 values'):
        _load(
            tmp_path,
            {'camelsus_01022500': on_grid, 'camelsus_01547700': shifted},
        )


@pytest.mark.unit
def test_load_caravan_timeseries_together_gapless_record_logs_nothing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A record without gaps or off-step timestamps logs no warning."""
    with caplog.at_level(logging.WARNING):
        _load(
            tmp_path,
            {'camelsus_01022500': pd.date_range('2020-01-01', periods=10)},
        )

    assert not caplog.records
