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

import numpy as np
import pandas as pd
import xarray as xr
import pytest
from unittest.mock import patch, ANY

from openhydronet.model.datautils.validate_samples import (
    validate_samples,
    validate_samples_for_nan_handling,
    validate_samples_any_all_group,
    validate_samples_all_any_group,
    validate_samples_any,
    validate_samples_all,
    validate_sequence_all,
    validate_sequence_any,
)

# --- Pytest Fixtures and Helper Functions ---


@pytest.fixture
def sample_dates_fixture():
    """Fixture for sample_dates (pd.DatetimeIndex)."""
    return pd.to_datetime(
        ['2020-01-01', '2020-01-02', '2020-01-03', '2020-01-04', '2020-01-05']
    )


@pytest.fixture
def basins_fixture():
    """Fixture for basin names."""
    return ['basin_A', 'basin_B', 'basin_C']


def create_test_dataset(
    data_vars: dict,
    basins: list[str],
    dates: pd.DatetimeIndex,
    lead_times: list[int] | None = None,
) -> xr.Dataset:
    """Helper to create a flexible xarray Dataset for testing."""
    coords = {'basin': basins, 'date': dates}
    dims = ['basin', 'date']

    if lead_times is not None:
        coords['lead_time'] = lead_times
        dims.append('lead_time')

    dataset = xr.Dataset()
    for var_name, data_array_data in data_vars.items():
        # Adjust data_array_data shape to match dims
        if lead_times is not None:
            # Assuming data_array_data is (num_basins, num_dates, num_lead_times)
            data_array = xr.DataArray(
                np.array(data_array_data).reshape(
                    len(basins), len(dates), len(lead_times)
                ),
                coords=coords,
                dims=dims,
            )
        else:
            # Assuming data_array_data is (num_basins, num_dates)
            data_array = xr.DataArray(
                np.array(data_array_data).reshape(len(basins), len(dates)),
                coords={'basin': basins, 'date': dates},
                dims=['basin', 'date'],
            )
        dataset[var_name] = data_array
    return dataset


# --- Tests for validate_samples_any ---


def test_validate_samples_any_no_lead_time_some_nan(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_any without lead_time, some NaNs."""
    data_vars = {
        'var1': [
            [1, 2, np.nan, 4, 5],
            [6, 7, 8, 9, 10],
            [11, np.nan, 13, 14, 15],
        ],
        'var2': [[1, 2, 3, 4, 5], [np.nan, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture
    )
    mask = validate_samples_any(dataset)
    expected_mask = xr.DataArray(
        [
            [True, True, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, True],
        ],
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask, expected_mask)


def test_validate_samples_any_with_lead_time_some_nan(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_any with lead_time, some NaNs."""
    lead_times = [0, 1, 2]
    data_vars = {
        'var1': np.array(
            [
                [
                    [1, 2, 3],
                    [4, np.nan, 6],
                    [7, 8, 9],
                    [10, 11, 12],
                    [13, 14, 15],
                ],  # basin_A
                [
                    [1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9],
                    [10, 11, 12],
                    [np.nan, np.nan, np.nan],
                ],  # basin_B (last date all NaN)
                [
                    [1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9],
                    [10, 11, 12],
                    [13, 14, 15],
                ],  # basin_C
            ]
        ),
        'var2': np.array(
            [
                [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]],
                [
                    [1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9],
                    [10, 11, 12],
                    [np.nan, np.nan, np.nan],
                ],
                [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]],
            ]
        ),
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture, lead_times
    )
    mask = validate_samples_any(dataset)
    expected_mask_data = np.array(
        [
            [True, True, True, True, True],
            [
                True,
                True,
                True,
                True,
                False,
            ],  # basin_B, date=2020-01-05 is False
            [True, True, True, True, True],
        ]
    )
    expected_mask = xr.DataArray(
        expected_mask_data,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask, expected_mask)


def test_validate_samples_any_no_nan(basins_fixture, sample_dates_fixture):
    """Test validate_samples_any with no NaNs."""
    data_vars = {
        'var1': np.ones((len(basins_fixture), len(sample_dates_fixture))),
        'var2': np.ones((len(basins_fixture), len(sample_dates_fixture))),
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture
    )
    mask = validate_samples_any(dataset)
    expected_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask, expected_mask)


# --- Tests for validate_samples_all ---


def test_validate_samples_all_no_lead_time_some_nan(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_all without lead_time, some NaNs."""
    data_vars = {
        'var1': [
            [1, 2, np.nan, 4, 5],
            [6, 7, 8, 9, 10],
            [11, np.nan, 13, 14, 15],
        ],
        'var2': [[1, 2, 3, 4, 5], [np.nan, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture
    )
    mask = validate_samples_all(dataset)
    expected_mask_data = np.array(
        [
            [True, True, False, True, True],
            [False, True, True, True, True],
            [True, False, True, True, True],
        ]
    )
    expected_mask = xr.DataArray(
        expected_mask_data,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask, expected_mask)


def test_validate_samples_all_with_lead_time_some_nan(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_all with lead_time, some NaNs."""
    lead_times = [0, 1, 2]
    data_vars = {
        'var1': np.array(
            [
                [
                    [1, 2, 3],
                    [4, np.nan, 6],
                    [7, 8, 9],
                    [10, 11, 12],
                    [13, 14, 15],
                ],  # basin_A (date 2 has NaN)
                [
                    [1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9],
                    [10, 11, 12],
                    [np.nan, np.nan, np.nan],
                ],  # basin_B (last date all NaN)
                [
                    [1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9],
                    [10, 11, 12],
                    [13, 14, 15],
                ],  # basin_C
            ]
        ),
        'var2': np.array(
            [
                [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]],
                [
                    [1, 2, 3],
                    [4, 5, 6],
                    [7, 8, 9],
                    [10, 11, 12],
                    [np.nan, np.nan, np.nan],
                ],
                [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]],
            ]
        ),
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture, lead_times
    )
    mask = validate_samples_all(dataset)
    expected_mask_data = np.array(
        [
            [
                True,
                False,
                True,
                True,
                True,
            ],  # basin_A, date=2020-01-02 is False
            [
                True,
                True,
                True,
                True,
                False,
            ],  # basin_B, date=2020-01-05 is False
            [True, True, True, True, True],
        ]
    )
    expected_mask = xr.DataArray(
        expected_mask_data,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask, expected_mask)


def test_validate_samples_all_no_nan(basins_fixture, sample_dates_fixture):
    """Test validate_samples_all with no NaNs."""
    data_vars = {
        'var1': np.ones((len(basins_fixture), len(sample_dates_fixture))),
        'var2': np.ones((len(basins_fixture), len(sample_dates_fixture))),
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture
    )
    mask = validate_samples_all(dataset)
    expected_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask, expected_mask)


# --- Tests for validate_samples_any_all_group ---


def test_validate_samples_any_all_group_success(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_any_all_group where at least one group is all valid."""
    feature_groups = [['f1', 'f2'], ['f3', 'f4']]
    data_vars = {
        'f1': [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
        'f2': [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
        'f3': [[1, 2, 3, np.nan, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
        'f4': [[1, 2, 3, np.nan, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture
    )
    mask = validate_samples_any_all_group(dataset, feature_groups)
    # Result is ANY group is valid. So, as long as Group 0 is valid, the result is True.
    expected_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask, expected_mask)


def test_validate_samples_any_all_group_no_valid_group(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_any_all_group where no group is all valid."""
    feature_groups = [['f1', 'f2'], ['f3', 'f4']]
    data_vars = {
        'f1': [[1, 2, 3, np.nan, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
        'f2': [
            [1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15],
        ],  # f2 is all valid
        'f3': [[1, 2, 3, np.nan, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
        'f4': [
            [1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15],
        ],  # f4 is all valid
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture
    )
    mask = validate_samples_any_all_group(dataset, feature_groups)

    # Group 0 (f1, f2): f1 has NaN at date=2020-01-04 for basin_A. validate_samples_all(dataset[['f1','f2']]) will be False for basin_A, date=2020-01-04.
    # Group 1 (f3, f4): f3 has NaN at date=2020-01-04 for basin_A. validate_samples_all(dataset[['f3','f4']]) will be False for basin_A, date=2020-01-04.
    # Since both groups are False for basin_A, date=2020-01-04, the final result for that sample should be False.
    expected_mask_data = np.array(
        [
            [
                True,
                True,
                True,
                False,
                True,
            ],  # basin_A, date=2020-01-04 is False
            [True, True, True, True, True],
            [True, True, True, True, True],
        ]
    )
    expected_mask = xr.DataArray(
        expected_mask_data,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask, expected_mask)


def test_validate_samples_any_all_group_empty_feature_groups(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_any_all_group with empty feature_groups."""
    feature_groups = []
    data_vars = {
        'f1': np.ones((len(basins_fixture), len(sample_dates_fixture))),
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture
    )
    with pytest.raises(ValueError, match='No feature groups provided.'):
        validate_samples_any_all_group(dataset, feature_groups)


# --- Tests for validate_samples_all_any_group ---


def test_validate_samples_all_any_group_success(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_all_any_group where all groups pass ANY check."""
    feature_groups = [['f1', 'f2'], ['f3', 'f4']]
    data_vars = {
        'f1': [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
        'f2': [
            [1, 2, 3, np.nan, 5],
            [6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15],
        ],  # f2 has NaN
        'f3': [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
        'f4': [
            [1, 2, 3, np.nan, 5],
            [6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15],
        ],  # f4 has NaN
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture
    )
    mask = validate_samples_all_any_group(dataset, feature_groups)

    # Group 0 (f1, f2): f1 is all valid, f2 has NaN at date=2020-01-04 for basin_A.
    # validate_samples_any(dataset[['f1','f2']]) will be True for basin_A, date=2020-01-04 because f1 is valid.
    # Group 1 (f3, f4): f3 is all valid, f4 has NaN at date=2020-01-04 for basin_A.
    # validate_samples_any(dataset[['f3','f4']]) will be True for basin_A, date=2020-01-04 because f3 is valid.
    # Since both groups pass the ANY check, the final result is True.
    expected_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask, expected_mask)


def test_validate_samples_all_any_group_one_group_fails_any(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_all_any_group where one group fails ANY check."""
    feature_groups = [['f1', 'f2'], ['f3', 'f4']]
    # Group 0 (f1, f2): f1 is all valid, f2 is all valid. validate_samples_any is True.
    # Group 1 (f3, f4): f3 & f4 have NaN at date=2020-01-04 for basin_A, and only f3 has NaN for basin_A, date=2020-01-04.
    data_vars_fail = {
        'f1': [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
        'f2': [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
        'f3': [
            [np.nan, 2, 3, np.nan, 5],
            [6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15],
        ],
        'f4': [
            [np.nan, np.nan, np.nan, 4, np.nan],
            [6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15],
        ],
    }
    dataset_fail = create_test_dataset(
        data_vars_fail, basins_fixture, sample_dates_fixture
    )
    mask_fail = validate_samples_all_any_group(dataset_fail, feature_groups)
    expected_mask_data_fail = np.array(
        [
            [
                False,
                True,
                True,
                True,
                True,
            ],  # basin_A, date=2020-01-01 is False
            [True, True, True, True, True],
            [True, True, True, True, True],
        ]
    )
    expected_mask_fail = xr.DataArray(
        expected_mask_data_fail,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(mask_fail, expected_mask_fail)


def test_validate_samples_all_any_group_empty_feature_groups(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples_all_any_group with empty feature_groups."""
    feature_groups = []
    data_vars = {
        'f1': np.ones((len(basins_fixture), len(sample_dates_fixture))),
    }
    dataset = create_test_dataset(
        data_vars, basins_fixture, sample_dates_fixture
    )
    with pytest.raises(ValueError, match='No feature groups provided.'):
        validate_samples_all_any_group(dataset, feature_groups)


# --- Tests for validate_samples_for_nan_handling ---
@patch('openhydronet.model.datautils.validate_samples.validate_samples_all')
@patch('openhydronet.model.datautils.validate_samples.validate_samples_any')
@patch(
    'openhydronet.model.datautils.validate_samples.validate_samples_any_all_group'
)
@patch(
    'openhydronet.model.datautils.validate_samples.validate_samples_all_any_group'
)
def test_validate_samples_for_nan_handling_dispatch(
    mock_all_any_group,
    mock_any_all_group,
    mock_any,
    mock_all,
    basins_fixture,
    sample_dates_fixture,
):
    """Test validate_samples_for_nan_handling dispatches to correct function."""
    dummy_dataset = create_test_dataset(
        {'var': np.ones((len(basins_fixture), len(sample_dates_fixture)))},
        basins_fixture,
        sample_dates_fixture,
    )
    dummy_feature_groups = [['var']]
    mock_return_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture[0], 'date': sample_dates_fixture[0]},
        dims=['basin', 'date'],
    )

    mock_all.return_value = mock_return_mask
    mock_any.return_value = mock_return_mask
    mock_any_all_group.return_value = mock_return_mask
    mock_all_any_group.return_value = mock_return_mask

    # Test None
    validate_samples_for_nan_handling(dummy_dataset, None, dummy_feature_groups)
    mock_all.assert_called_once_with(dummy_dataset)
    mock_all.reset_mock()

    # Test 'input_replacing'
    validate_samples_for_nan_handling(
        dummy_dataset, 'input_replacing', dummy_feature_groups
    )
    mock_any.assert_called_once_with(dummy_dataset)
    mock_any.reset_mock()

    # Test 'masked_mean'
    validate_samples_for_nan_handling(
        dummy_dataset, 'masked_mean', dummy_feature_groups
    )
    mock_any_all_group.assert_called_once_with(
        dummy_dataset, dummy_feature_groups
    )
    mock_any_all_group.reset_mock()

    # Test 'attention'
    validate_samples_for_nan_handling(
        dummy_dataset, 'attention', dummy_feature_groups
    )
    mock_any_all_group.assert_called_once_with(
        dummy_dataset, dummy_feature_groups
    )
    mock_any_all_group.reset_mock()

    # Test 'unioning'
    validate_samples_for_nan_handling(
        dummy_dataset, 'unioning', dummy_feature_groups
    )
    mock_all_any_group.assert_called_once_with(
        dummy_dataset, dummy_feature_groups
    )
    mock_all_any_group.reset_mock()

    # Test unrecognized method
    with pytest.raises(
        ValueError, match='Unrecognized NaN-handling method: unknown_method.'
    ):
        validate_samples_for_nan_handling(
            dummy_dataset, 'unknown_method', dummy_feature_groups
        )


# --- Tests for validate_sequence_all ---


def test_validate_sequence_all_basic(sample_dates_fixture):
    """Test validate_sequence_all with a simple mask."""
    mask_data = np.array([True, True, False, True, True])
    mask = xr.DataArray(
        mask_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    seq_length = 2
    shift_right = 0
    result = validate_sequence_all(mask, seq_length, shift_right)

    # Expected:
    # [T, T, F, T, T] (mask)
    # Rolling window of 2, all true:
    # [~,T] -> F
    # [T,T] -> T
    # [T,F] -> F
    # [F,T] -> F
    # [T,T] -> T
    # Result before shift: [T, F, F, T, F (NaN from rolling)]
    # After shift(0) and fillna(False): [T, F, F, T, False]
    expected_data = np.array([False, True, False, False, True])
    expected_mask = xr.DataArray(
        expected_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    xr.testing.assert_equal(result, expected_mask)


def test_validate_sequence_all_shift_right(sample_dates_fixture):
    """Test validate_sequence_all with positive shift_right."""
    mask_data = np.array([True, True, True, False, True])
    mask = xr.DataArray(
        mask_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    seq_length = 3
    shift_right = 1  # Shift right by 1 means the window ends 1 step earlier
    result = validate_sequence_all(mask, seq_length, shift_right)

    # Mask: [T, T, T, F, T]
    # Rolling(3, all):
    # [~,T,T] -> F
    # [T,T,T] -> T
    # [T,T,F] -> F
    # [T,F,T] -> F
    expected_data = np.array([False, True, False, False, False])
    expected_mask = xr.DataArray(
        expected_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    xr.testing.assert_equal(result, expected_mask)


def test_validate_sequence_all_shift_left(sample_dates_fixture):
    """Test validate_sequence_all with negative shift_right (shift left)."""
    mask_data = np.array([True, True, True, False, True])
    mask = xr.DataArray(
        mask_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    seq_length = 2
    shift_right = -1  # Shift left by 1 means the window starts 1 step later
    result = validate_sequence_all(mask, seq_length, shift_right)

    # Mask: [T, T, T, F, T]
    # Rolling(2, all) result (right-aligned):
    # [~,~] -> F
    # [~,T] -> F
    # [T,T] -> T (at 01-02)
    # [T,T] -> T (at 01-03)
    # [T,F] -> F (at 01-04)
    expected_data = np.array([False, False, True, True, False])
    expected_mask = xr.DataArray(
        expected_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    xr.testing.assert_equal(result, expected_mask)


# --- Tests for validate_sequence_any ---


def test_validate_sequence_any_basic(sample_dates_fixture):
    """Test validate_sequence_any with a simple mask."""
    mask_data = np.array([False, False, True, False, False])
    mask = xr.DataArray(
        mask_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    seq_length = 3
    shift_right = 0
    result = validate_sequence_any(mask, seq_length, shift_right)

    # Mask: [F, F, T, F, F]
    # Rolling(3, any):
    # [F,F,T] -> T (at 01-03)
    # [F,T,F] -> T (at 01-04)
    # [T,F,F] -> T (at 01-05)
    # Result before shift: [F, F, T, T, T] (aligned to dates 01-01 to 01-05)
    expected_data = np.array([False, False, True, True, True])
    expected_mask = xr.DataArray(
        expected_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    xr.testing.assert_equal(result, expected_mask)


def test_validate_sequence_any_shift_right(sample_dates_fixture):
    """Test validate_sequence_any with positive shift_right."""
    mask_data = np.array([False, False, True, False, False])
    mask = xr.DataArray(
        mask_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    seq_length = 3
    shift_right = 1
    result = validate_sequence_any(mask, seq_length, shift_right)

    # Mask: [F, F, T, F, F]
    # Rolling(3, any) result (right-aligned):
    # [~,F,F] -> F (at 01-03)
    # [F,F,T] -> T (at 01-04)
    # [F,T,F] -> T (at 01-05)
    # [T,T,T] -> T (at 01-05)
    # [T,T,~] -> F Even with an ANY check, we do not return sequences that run past the end of the dates.
    expected_data = np.array([False, True, True, True, False])
    expected_mask = xr.DataArray(
        expected_data, coords={'date': sample_dates_fixture}, dims=['date']
    )
    xr.testing.assert_equal(result, expected_mask)


# --- Tests for validate_samples (main function) ---


# Mock dependencies for validate_samples
@patch('openhydronet.model.datautils.validate_samples.validate_samples_all')
@patch(
    'openhydronet.model.datautils.validate_samples.validate_samples_for_nan_handling'
)
@patch('openhydronet.model.datautils.validate_samples.validate_sequence_all')
@patch('openhydronet.model.datautils.validate_samples.validate_sequence_any')
def test_validate_samples_no_features_raises_error(
    mock_validate_sequence_any,
    mock_validate_sequence_all,
    mock_validate_samples_for_nan_handling,
    mock_validate_samples_all,
    basins_fixture,
    sample_dates_fixture,
):
    """Test validate_samples raises ValueError if no feature lists are provided."""
    dummy_dataset = create_test_dataset(
        {'var': np.ones((len(basins_fixture), len(sample_dates_fixture)))},
        basins_fixture,
        sample_dates_fixture,
    )
    with pytest.raises(
        ValueError,
        match='At least one feature list is required to validate samples.',
    ):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method=None,
            feature_groups=[],
        )
    # Ensure no internal validation functions were called
    mock_validate_samples_all.assert_not_called()
    mock_validate_samples_for_nan_handling.assert_not_called()
    mock_validate_sequence_all.assert_not_called()
    mock_validate_sequence_any.assert_not_called()


@patch('openhydronet.model.datautils.validate_samples.validate_samples_any')
@patch('openhydronet.model.datautils.validate_samples.validate_samples_all')
@patch(
    'openhydronet.model.datautils.validate_samples.validate_samples_for_nan_handling'
)
@patch('openhydronet.model.datautils.validate_samples.validate_sequence_all')
@patch('openhydronet.model.datautils.validate_samples.validate_sequence_any')
def test_validate_samples_static_features_only(
    mock_validate_sequence_any,
    mock_validate_sequence_all,
    mock_validate_samples_for_nan_handling,
    mock_validate_samples_all,
    mock_validate_samples_any,
    basins_fixture,
    sample_dates_fixture,
):
    """Test validate_samples with only static features."""
    dummy_dataset = create_test_dataset(
        {
            'static_var': np.ones(
                (len(basins_fixture), len(sample_dates_fixture))
            )
        },
        basins_fixture,
        sample_dates_fixture,
    )
    mock_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    mock_validate_samples_all.return_value = mock_mask

    result_mask, masks = validate_samples(
        is_train=False,
        dataset=dummy_dataset,
        sample_dates=sample_dates_fixture,
        nan_handling_method=None,
        feature_groups=[],
        static_features=['static_var'],
    )

    mock_validate_samples_all.assert_called_once_with(
        dataset=dummy_dataset[['static_var']]
    )
    mock_validate_samples_any.assert_not_called()
    mock_validate_sequence_any.assert_not_called()
    mock_validate_sequence_all.assert_not_called()
    assert len(masks) == 2
    assert masks[0].name == 'statics'
    assert masks[1].name == 'dates'
    xr.testing.assert_equal(result_mask, mock_mask)


@patch(
    'openhydronet.model.datautils.validate_samples.validate_samples_for_nan_handling'
)
@patch('openhydronet.model.datautils.validate_samples.validate_sequence_all')
def test_validate_samples_hindcast_features(
    mock_validate_sequence_all,
    mock_validate_samples_for_nan_handling,
    basins_fixture,
    sample_dates_fixture,
):
    """Test validate_samples with hindcast features."""
    dummy_dataset = create_test_dataset(
        {
            'h1': np.ones((len(basins_fixture), len(sample_dates_fixture))),
            'h2': np.ones((len(basins_fixture), len(sample_dates_fixture))),
        },
        basins_fixture,
        sample_dates_fixture,
    )
    mock_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    mock_validate_samples_for_nan_handling.return_value = mock_mask
    mock_validate_sequence_all.return_value = mock_mask

    result_mask, masks = validate_samples(
        is_train=False,
        dataset=dummy_dataset,
        sample_dates=sample_dates_fixture,
        nan_handling_method='input_replacing',
        feature_groups=[['h1', 'h2']],
        hindcast_features=['h1', 'h2'],
        seq_length=5,
    )

    mock_validate_samples_for_nan_handling.assert_called_once_with(
        dataset=dummy_dataset[['h1', 'h2']],
        nan_handling_method='input_replacing',
        feature_groups=[['h1', 'h2']],
    )
    mock_validate_sequence_all.assert_called_once_with(
        mask=mock_mask, seq_length=5, shift_right=0
    )
    assert len(masks) == 2
    assert masks[0].name == 'hindcasts'
    assert masks[1].name == 'dates'
    xr.testing.assert_equal(result_mask, mock_mask)


@patch(
    'openhydronet.model.datautils.validate_samples.validate_samples_for_nan_handling'
)
def test_validate_samples_forecast_features(
    mock_validate_samples_for_nan_handling, basins_fixture, sample_dates_fixture
):
    """Test validate_samples with forecast features."""
    lead_times = [0, 1, 2]
    dummy_dataset = create_test_dataset(
        {
            'f1': np.ones(
                (
                    len(basins_fixture),
                    len(sample_dates_fixture),
                    len(lead_times),
                )
            ),
            'f2': np.ones(
                (
                    len(basins_fixture),
                    len(sample_dates_fixture),
                    len(lead_times),
                )
            ),
        },
        basins_fixture,
        sample_dates_fixture,
        lead_times,
    )
    mock_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    mock_validate_samples_for_nan_handling.return_value = mock_mask

    result_mask, masks = validate_samples(
        is_train=False,
        dataset=dummy_dataset,
        sample_dates=sample_dates_fixture,
        nan_handling_method='input_replacing',
        feature_groups=[['f1', 'f2']],
        forecast_features=['f1', 'f2'],
    )

    mock_validate_samples_for_nan_handling.assert_called_once_with(
        dataset=dummy_dataset[['f1', 'f2']],
        nan_handling_method='input_replacing',
        feature_groups=[['f1', 'f2']],
    )
    assert len(masks) == 2
    assert masks[0].name == 'forecasts'
    assert masks[1].name == 'dates'
    xr.testing.assert_equal(result_mask, mock_mask)


@patch(
    'openhydronet.model.datautils.validate_samples.validate_samples_for_nan_handling'
)
@patch('openhydronet.model.datautils.validate_samples.validate_sequence_all')
def test_validate_samples_forecast_features_with_overlap(
    mock_validate_sequence_all,
    mock_validate_samples_for_nan_handling,
    basins_fixture,
    sample_dates_fixture,
):
    """Test validate_samples with forecast features and overlap."""
    lead_times = [0, 1, 2]
    dummy_dataset = create_test_dataset(
        {
            'f1': np.ones(
                (
                    len(basins_fixture),
                    len(sample_dates_fixture),
                    len(lead_times),
                )
            ),
            'f2': np.ones(
                (
                    len(basins_fixture),
                    len(sample_dates_fixture),
                    len(lead_times),
                )
            ),
        },
        basins_fixture,
        sample_dates_fixture,
        lead_times,
    )
    mock_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    mock_validate_samples_for_nan_handling.side_effect = [
        mock_mask,
        mock_mask,
    ]  # For forecast and forecast_overlap calls
    mock_validate_sequence_all.return_value = mock_mask

    result_mask, masks = validate_samples(
        is_train=False,
        dataset=dummy_dataset,
        sample_dates=sample_dates_fixture,
        nan_handling_method='input_replacing',
        feature_groups=[['f1', 'f2']],
        forecast_features=['f1', 'f2'],
        forecast_overlap=3,
        min_lead_time=1,
    )

    assert (
        mock_validate_samples_for_nan_handling.call_count == 2
    )  # Once for forecast, once for forecast_overlap
    assert (
        mock_validate_sequence_all.call_count == 1
    )  # Once for forecast_overlap
    assert len(masks) == 3
    assert masks[0].name == 'forecasts'
    assert masks[1].name == 'forecast_overlap'
    assert masks[2].name == 'dates'
    xr.testing.assert_equal(result_mask, mock_mask)


@patch('openhydronet.model.datautils.validate_samples.validate_samples_any')
@patch('openhydronet.model.datautils.validate_samples.validate_sequence_any')
def test_validate_samples_target_features_train(
    mock_validate_sequence_any,
    mock_validate_samples_any,
    basins_fixture,
    sample_dates_fixture,
):
    """Test validate_samples with target features in training mode."""
    lead_times = [0, 1, 2]
    dummy_dataset = create_test_dataset(
        {
            't1': np.ones(
                (
                    len(basins_fixture),
                    len(sample_dates_fixture),
                    len(lead_times),
                )
            )
        },
        basins_fixture,
        sample_dates_fixture,
        lead_times,
    )
    mock_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    mock_validate_samples_any.return_value = mock_mask
    mock_validate_sequence_any.return_value = mock_mask

    result_mask, masks = validate_samples(
        is_train=True,
        dataset=dummy_dataset,
        sample_dates=sample_dates_fixture,
        nan_handling_method=None,
        feature_groups=[],
        target_features=['t1'],
        predict_last_n=2,
        lead_time=1,
    )

    mock_validate_samples_any.assert_called_once_with(
        dataset=dummy_dataset[['t1']]
    )
    mock_validate_sequence_any.assert_called_once_with(
        mask=mock_mask, seq_length=2, shift_right=1
    )
    assert [mask.name for mask in masks] == [
        'targets',
        'dates',
    ]
    xr.testing.assert_equal(result_mask, mock_mask)


@patch('openhydronet.model.datautils.validate_samples.validate_sequence_any')
def test_validate_samples_target_features_train_zeros(
    mock_validate_sequence_any, basins_fixture, sample_dates_fixture
):
    """Test that samples with all zero targets are skipped in training mode."""
    lead_times = [0, 1, 2]
    dummy_dataset = create_test_dataset(
        {
            't1': np.zeros(
                (
                    len(basins_fixture),
                    len(sample_dates_fixture),
                    len(lead_times),
                )
            )
        },
        basins_fixture,
        sample_dates_fixture,
        lead_times,
    )
    mock_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    mock_validate_sequence_any.return_value = mock_mask

    expected_mask = xr.DataArray(
        False,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )

    result_mask, masks = validate_samples(
        is_train=True,
        dataset=dummy_dataset,
        sample_dates=sample_dates_fixture,
        nan_handling_method=None,
        feature_groups=[],
        target_features=['t1'],
        predict_last_n=2,
        lead_time=1,
        allzero_samples_are_invalid=True,
    )

    mock_validate_sequence_any.assert_called_once_with(
        mask=ANY, seq_length=2, shift_right=1
    )
    assert [mask.name for mask in masks] == [
        'non_zero_targets',
        'targets',
        'dates',
    ]
    xr.testing.assert_equal(result_mask, expected_mask)


@patch('openhydronet.model.datautils.validate_samples.validate_samples_any')
@patch('openhydronet.model.datautils.validate_samples.validate_sequence_any')
def test_validate_samples_target_features_inference(
    mock_validate_sequence_any,
    mock_validate_samples_any,
    basins_fixture,
    sample_dates_fixture,
):
    """Test validate_samples with target features in inference mode (should not validate targets)."""
    lead_times = [0, 1, 2]
    dummy_dataset = create_test_dataset(
        {
            't1': np.ones(
                (
                    len(basins_fixture),
                    len(sample_dates_fixture),
                    len(lead_times),
                )
            )
        },
        basins_fixture,
        sample_dates_fixture,
        lead_times,
    )

    result_mask, masks = validate_samples(
        is_train=False,  # Key difference
        dataset=dummy_dataset,
        sample_dates=sample_dates_fixture,
        nan_handling_method=None,
        feature_groups=[],
        target_features=['t1'],
        predict_last_n=2,
        lead_time=1,
    )

    mock_validate_samples_any.assert_not_called()
    mock_validate_sequence_any.assert_not_called()
    assert len(masks) == 1
    # The result_mask should be a full True mask based on sample_dates and basin_fixture
    expected_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    xr.testing.assert_equal(result_mask, expected_mask)


# --- Test ValueError conditions in validate_samples ---


def test_validate_samples_hindcast_missing_seq_length_raises_error(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples raises ValueError if seq_length is missing for hindcasts."""
    dummy_dataset = create_test_dataset(
        {'h1': np.ones((len(basins_fixture), len(sample_dates_fixture)))},
        basins_fixture,
        sample_dates_fixture,
    )
    with pytest.raises(
        ValueError,
        match='Sequence length is required when validating hindcast data.',
    ):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method=None,
            feature_groups=[],
            hindcast_features=['h1'],
            seq_length=None,  # Missing seq_length
        )


@patch(
    'openhydronet.model.datautils.validate_samples.validate_samples_for_nan_handling'
)
def test_validate_samples_forecast_overlap_missing_min_lead_time_raises_error(
    mock_validate_samples_for_nan_handling, basins_fixture, sample_dates_fixture
):
    """Test validate_samples raises ValueError if min_lead_time is missing for forecast overlap."""
    lead_times = [0, 1, 2]
    dummy_dataset = create_test_dataset(
        {
            'f1': np.ones(
                (
                    len(basins_fixture),
                    len(sample_dates_fixture),
                    len(lead_times),
                )
            )
        },
        basins_fixture,
        sample_dates_fixture,
        lead_times,
    )
    mock_mask = xr.DataArray(
        True,
        coords={'basin': basins_fixture, 'date': sample_dates_fixture},
        dims=['basin', 'date'],
    )
    mock_validate_samples_for_nan_handling.return_value = mock_mask

    with pytest.raises(
        ValueError,
        match='`min_lead_time`is required when validating a forecast overlap sequence.',
    ):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method=None,
            feature_groups=[['f1']],
            forecast_features=['f1'],
            forecast_overlap=3,
            min_lead_time=None,  # Missing min_lead_time
        )


def test_validate_samples_target_missing_predict_last_n_raises_error(
    basins_fixture, sample_dates_fixture
):
    """Test validate_samples raises ValueError if predict_last_n is missing for targets in training mode."""
    lead_times = [0, 1, 2]
    dummy_dataset = create_test_dataset(
        {
            't1': np.ones(
                (
                    len(basins_fixture),
                    len(sample_dates_fixture),
                    len(lead_times),
                )
            )
        },
        basins_fixture,
        sample_dates_fixture,
        lead_times,
    )
    with pytest.raises(
        ValueError,
        match='Target sequence length is required when validating target data.',
    ):
        validate_samples(
            is_train=True,  # Training mode
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method=None,
            feature_groups=[],
            target_features=['t1'],
            predict_last_n=None,  # Missing predict_last_n
        )


def test_validate_samples_windows_account_for_min_lead_time():
    """Hindcast, overlap and target windows follow the issue-date convention.

    With `min_lead_time=1` a sample issued on date D uses hindcasts and
    forecast overlap up to D-1 and targets up to D + lead_time - 1, so NaNs
    must invalidate exactly the samples whose windows touch them.
    """
    basins = ['basin_A', 'basin_B']
    dates = pd.date_range('2020-01-01', periods=12, freq='D')
    lead_times = [1, 2]
    hindcast = np.ones((2, 12))
    hindcast[0, 3] = np.nan
    forecast = np.ones((2, 12, 2))
    forecast[0, 6, 0] = np.nan
    targets = np.ones((2, 12))
    targets[0, 10] = np.nan
    dataset = xr.Dataset(
        {
            'h1': (('basin', 'date'), hindcast),
            'f1': (('basin', 'date', 'lead_time'), forecast),
            't1': (('basin', 'date'), targets),
        },
        coords={'basin': basins, 'date': dates, 'lead_time': lead_times},
    )

    valid_mask, masks = validate_samples(
        is_train=True,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method=None,
        feature_groups=[['h1'], ['f1']],
        hindcast_features=['h1'],
        forecast_features=['f1'],
        target_features=['t1'],
        seq_length=2,
        forecast_overlap=2,
        predict_last_n=1,
        lead_time=2,
        min_lead_time=1,
    )

    masks_by_name = {m.name: m.sel(basin='basin_A').values for m in masks}
    # Hindcast window [D-2, D-1]: incomplete at D=0,1; touches day 3 at D=4,5.
    np.testing.assert_array_equal(
        np.flatnonzero(~masks_by_name['hindcasts']), [0, 1, 4, 5]
    )
    # Overlap window [D-2, D-1] at lead_time=0: incomplete at D=0,1; touches
    # day 6 at D=7,8.
    np.testing.assert_array_equal(
        np.flatnonzero(~masks_by_name['forecast_overlap']), [0, 1, 7, 8]
    )
    # Target day D+1: touches day 10 at D=9; out of range at D=11.
    np.testing.assert_array_equal(
        np.flatnonzero(~masks_by_name['targets']), [9, 11]
    )
    # Combined valid issue dates for basin_A: D=6 is also excluded by the
    # forecast rollout on day 6, leaving [2, 3, 10].
    np.testing.assert_array_equal(
        np.flatnonzero(valid_mask.sel(basin='basin_A').values), [2, 3, 10]
    )
    # basin_B has no NaNs, so only boundary dates D=0,1 (incomplete hindcast/
    # overlap lookback) and D=11 (target D+1 out of range) are invalid.
    np.testing.assert_array_equal(
        np.flatnonzero(valid_mask.sel(basin='basin_B').values),
        list(range(2, 11)),
    )


@pytest.mark.unit
def test_validate_samples_per_product_groups_masked_mean_and_strict() -> None:
    """Verify per-product hindcast and forecast group NaN handling."""
    basins = ['basin_A']
    dates = pd.date_range('2020-01-01', periods=9, freq='D')
    lead_times = [1, 2]

    # Hindcast product 1: 2 bands, partial-band NaN on date 2, all-NaN date 5.
    g1_b1 = np.ones((1, 9))
    g1_b2 = np.ones((1, 9))
    g1_b1[0, 2] = np.nan
    g1_b1[0, 5] = np.nan
    g1_b2[0, 5] = np.nan

    # Hindcast product 2: partial-band NaN on dates 1 & 2, all-NaN on date 5.
    # Date 2 has partial-band NaN in BOTH groups simultaneously (g1=[NaN, 1],
    # g2=[1, NaN]): masked_mean/attention MUST drop it (distinguishing them
    # from input_replacing/unioning), while unioning/input_replacing keep it.
    g2_b1 = np.ones((1, 9))
    g2_b2 = np.ones((1, 9))
    g2_b1[0, 1] = np.nan
    g2_b2[0, 2] = np.nan
    g2_b1[0, 5] = np.nan
    g2_b2[0, 5] = np.nan

    # Forecast product 1: valid everywhere.
    f1_b1 = np.ones((1, 9, 2))
    f1_b2 = np.ones((1, 9, 2))

    # Forecast product 2: completely NaN across all dates and lead times.
    f2_b1 = np.full((1, 9, 2), np.nan)

    dataset = xr.Dataset(
        {
            'g1_b1': (('basin', 'date'), g1_b1),
            'g1_b2': (('basin', 'date'), g1_b2),
            'g2_b1': (('basin', 'date'), g2_b1),
            'g2_b2': (('basin', 'date'), g2_b2),
            'f1_b1': (('basin', 'date', 'lead_time'), f1_b1),
            'f1_b2': (('basin', 'date', 'lead_time'), f1_b2),
            'f2_b1': (('basin', 'date', 'lead_time'), f2_b1),
        },
        coords={'basin': basins, 'date': dates, 'lead_time': lead_times},
    )
    hindcast_features = ['g1_b1', 'g1_b2', 'g2_b1', 'g2_b2']
    forecast_features = ['f1_b1', 'f1_b2', 'f2_b1']
    hindcast_groups = [['g1_b1', 'g1_b2'], ['g2_b1', 'g2_b2']]
    forecast_groups = [['f1_b1', 'f1_b2'], ['f2_b1']]

    # Under masked_mean / MASKED_MEAN / attention (and dask-chunked datasets):
    # - date 1 stays valid via complete Product 1 despite partial Product 2,
    # - date 2 has partial NaN in BOTH groups -> invalidates D=3 and D=4,
    # - date 5 has BOTH groups all-NaN -> invalidates D=6 and D=7,
    # - all-NaN forecast Product 2 is tolerated via complete forecast Product 1.
    for ds_variant in (dataset, dataset.chunk({'date': 3})):
        for method in ('masked_mean', 'MASKED_MEAN', 'attention'):
            valid_mask, _ = validate_samples(
                is_train=False,
                dataset=ds_variant,
                sample_dates=dates,
                nan_handling_method=method,
                feature_groups=[hindcast_groups, forecast_groups],
                hindcast_features=hindcast_features,
                forecast_features=forecast_features,
                seq_length=2,
                forecast_overlap=2,
                lead_time=2,
                min_lead_time=1,
            )
            np.testing.assert_array_equal(
                np.flatnonzero(valid_mask.sel(basin='basin_A').to_numpy()),
                [2, 5, 8],
            )

    # Unambiguous flat feature_groups produces identical results under
    # masked_mean.
    valid_flat, _ = validate_samples(
        is_train=False,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method='masked_mean',
        feature_groups=[*hindcast_groups, *forecast_groups],
        hindcast_features=hindcast_features,
        forecast_features=forecast_features,
        seq_length=2,
        forecast_overlap=2,
        lead_time=2,
        min_lead_time=1,
    )
    np.testing.assert_array_equal(
        np.flatnonzero(valid_flat.sel(basin='basin_A').to_numpy()),
        [2, 5, 8],
    )

    # Contrast with input_replacing (ANY band non-NaN): keeps date 2, so D=3,4
    # stay valid (proving masked_mean does not collapse to input_replacing).
    valid_replacing, _ = validate_samples(
        is_train=False,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method='input_replacing',
        hindcast_features=hindcast_features,
        forecast_features=forecast_features,
        seq_length=2,
        forecast_overlap=2,
        lead_time=2,
        min_lead_time=1,
    )
    np.testing.assert_array_equal(
        np.flatnonzero(valid_replacing.sel(basin='basin_A').to_numpy()),
        [2, 3, 4, 5, 8],
    )

    # Under nan_handling_method=None, missing forecast Product 2 drops all
    # dates for the basin.
    valid_strict, _ = validate_samples(
        is_train=False,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method=None,
        feature_groups=[hindcast_groups, forecast_groups],
        hindcast_features=hindcast_features,
        forecast_features=forecast_features,
        seq_length=2,
        forecast_overlap=2,
        lead_time=2,
        min_lead_time=1,
    )
    assert not valid_strict.sel(basin='basin_A').any()

    # Under unioning (all_any_group), every group needs >= 1 valid band:
    # 1) With all-NaN forecast Product 2 included, all dates must be invalid.
    valid_union_all_false, _ = validate_samples(
        is_train=False,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method='unioning',
        hindcast_groups=hindcast_groups,
        forecast_groups=forecast_groups,
        hindcast_features=hindcast_features,
        forecast_features=forecast_features,
        seq_length=2,
        forecast_overlap=2,
        lead_time=2,
        min_lead_time=1,
    )
    assert not valid_union_all_false.sel(basin='basin_A').any()

    # 2) With only forecast Product 1 configured, date 2 passes (each hindcast
    # group has 1 valid band) while date 5 drops D=6,7.
    valid_union, _ = validate_samples(
        is_train=False,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method='unioning',
        hindcast_groups=hindcast_groups,
        forecast_groups=[['f1_b1', 'f1_b2']],
        hindcast_features=hindcast_features,
        forecast_features=['f1_b1', 'f1_b2'],
        seq_length=2,
        forecast_overlap=2,
        lead_time=2,
        min_lead_time=1,
    )
    np.testing.assert_array_equal(
        np.flatnonzero(valid_union.sel(basin='basin_A').to_numpy()),
        [2, 3, 4, 5, 8],
    )


@pytest.mark.unit
def test_validate_samples_static_nan_drops_basin_under_masked_mean() -> None:
    """Any NaN static attribute drops that basin even with masked_mean."""
    basins = ['basin_valid', 'basin_missing_static']
    dates = pd.date_range('2020-01-01', periods=5, freq='D')
    dataset = xr.Dataset(
        {
            's1': (('basin',), np.array([1.0, 2.0])),
            's2': (('basin',), np.array([3.0, np.nan])),
            'g1_p': (('basin', 'date'), np.ones((2, 5))),
            'g2_p': (('basin', 'date'), np.full((2, 5), np.nan)),
        },
        coords={'basin': basins, 'date': dates},
    )
    valid_mask, _ = validate_samples(
        is_train=False,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method='masked_mean',
        hindcast_groups=[['g1_p'], ['g2_p']],
        hindcast_features=['g1_p', 'g2_p'],
        static_features=['s1', 's2'],
        seq_length=2,
    )
    assert valid_mask.sel(basin='basin_valid').any()
    assert not valid_mask.sel(basin='basin_missing_static').any()


@pytest.mark.unit
def test_validate_samples_invalid_or_empty_feature_groups_fail_loudly(
    basins_fixture: list[str],
    sample_dates_fixture: pd.DatetimeIndex,
) -> None:
    """Missing, empty, or non-subset feature groups raise ValueError loudly."""
    dummy_dataset = create_test_dataset(
        {
            'h1': np.ones((len(basins_fixture), len(sample_dates_fixture))),
            'h2': np.ones((len(basins_fixture), len(sample_dates_fixture))),
        },
        basins_fixture,
        sample_dates_fixture,
    )
    with pytest.raises(ValueError, match='not a subset'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            feature_groups=[['h1', 'unknown_feature']],
            hindcast_features=['h1', 'h2'],
            seq_length=2,
        )
    with pytest.raises(ValueError, match='not a subset'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            feature_groups=[[['unknown_feature']], []],
            hindcast_features=['h1', 'h2'],
            seq_length=2,
        )
    for method in ('masked_mean', 'MASKED_MEAN', 'attention', 'unioning'):
        with pytest.raises(ValueError, match='Feature groups is empty'):
            validate_samples(
                is_train=False,
                dataset=dummy_dataset,
                sample_dates=sample_dates_fixture,
                nan_handling_method=method,
                feature_groups=[],
                hindcast_features=['h1', 'h2'],
                seq_length=2,
            )
    with pytest.raises(ValueError, match='non-empty lists of feature names'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            hindcast_groups=[[], ['h1']],
            hindcast_features=['h1', 'h2'],
            seq_length=2,
        )
    with pytest.raises(ValueError, match='non-empty lists of feature names'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            feature_groups=[[], []],
            hindcast_features=['h1', 'h2'],
            seq_length=2,
        )
    with pytest.raises(ValueError, match='non-empty lists of feature names'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            feature_groups=[[['h1'], 'bad'], []],
            hindcast_features=['h1', 'h2'],
            seq_length=2,
        )
    with pytest.raises(
        ValueError,
        match=r'^Feature groups must be non-empty lists of feature names\.$',
    ):
        validate_samples_any_all_group(dummy_dataset, [[], ['h1']])
    with pytest.raises(
        ValueError,
        match=r'^Feature groups must be non-empty lists of feature names\.$',
    ):
        validate_samples_all_any_group(dummy_dataset, [[], ['h1']])
    with pytest.raises(ValueError, match='do not cover'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            hindcast_groups=[['h1']],
            hindcast_features=['h1', 'h2'],
            seq_length=2,
        )
    with pytest.raises(ValueError, match='not both'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            feature_groups=[['h1'], ['h2']],
            hindcast_groups=[['h1'], ['h2']],
            hindcast_features=['h1', 'h2'],
            seq_length=2,
        )
    with pytest.raises(ValueError, match='Ambiguous flat feature_groups'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            feature_groups=[['h1', 'h2'], ['h1']],
            hindcast_features=['h1', 'h2'],
            forecast_features=['h1'],
            seq_length=2,
        )
    with pytest.raises(ValueError, match='cannot be non-empty'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            feature_groups=[['h1']],
            static_features=['h1'],
        )
    with pytest.raises(ValueError, match='must be a list of feature groups'):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            feature_groups='not_a_list',  # type: ignore[arg-type]
            hindcast_features=['h1'],
            seq_length=2,
        )
    with pytest.raises(
        TypeError, match='must be a dict or list of feature groups'
    ):
        validate_samples(
            is_train=False,
            dataset=dummy_dataset,
            sample_dates=sample_dates_fixture,
            nan_handling_method='masked_mean',
            hindcast_groups='not_a_list',  # type: ignore[arg-type]
            hindcast_features=['h1'],
            seq_length=2,
        )
    for invalid_method in (123, True):
        with pytest.raises(TypeError, match='Unrecognized NaN-handling method'):
            validate_samples(
                is_train=False,
                dataset=dummy_dataset,
                sample_dates=sample_dates_fixture,
                nan_handling_method=invalid_method,  # type: ignore[arg-type]
                hindcast_features=['h1'],
                seq_length=2,
            )

    # Legacy direct callers passing feature_groups=[hindcast_features,
    # forecast_features] with nan_handling_method=None keep working.
    legacy_mask, _ = validate_samples(
        is_train=False,
        dataset=dummy_dataset,
        sample_dates=sample_dates_fixture,
        nan_handling_method=None,
        feature_groups=[['h1', 'h2'], ['h1']],
        hindcast_features=['h1', 'h2'],
        forecast_features=['h1'],
        seq_length=2,
    )
    assert legacy_mask.any()


@pytest.mark.unit
def test_validate_samples_shared_group_horizon_invariant() -> None:
    """Mixed shared + forecast-only groups require a valid shared horizon."""
    basins = ['basin_A']
    dates = pd.date_range('2020-01-01', periods=8, freq='D')
    lead_times = [1, 2]

    h_only = np.ones((1, 8))
    shared_a = np.ones((1, 8, 2))
    shared_b = np.ones((1, 8, 2))
    f_only = np.ones((1, 8, 2))

    # On date 3, shared_a is NaN at lead_time=1: with 1 shared group, D=3 must
    # drop while D=4,5 stay valid via overlap (h_only + f_only).
    shared_a[0, 3, 0] = np.nan
    # On date 6, both shared_a and shared_b are NaN at lead_time=2 (horizon
    # for D=6 -> drops D=6 even with 2 shared groups; lead_time=1 stays valid).
    shared_a[0, 6, 1] = np.nan
    shared_b[0, 6, 1] = np.nan

    dataset = xr.Dataset(
        {
            'h_only': (('basin', 'date'), h_only),
            'shared_a': (('basin', 'date', 'lead_time'), shared_a),
            'shared_b': (('basin', 'date', 'lead_time'), shared_b),
            'f_only': (('basin', 'date', 'lead_time'), f_only),
        },
        coords={'basin': basins, 'date': dates, 'lead_time': lead_times},
    )
    # 1) Single shared group + forecast-only: masked_mean and attention drop
    # D=3 and D=6 while keeping D=2,4,5,7.
    for method in ('masked_mean', 'attention'):
        valid_mask, _ = validate_samples(
            is_train=False,
            dataset=dataset,
            sample_dates=dates,
            nan_handling_method=method,
            hindcast_groups={'h': ['h_only'], 'a': ['shared_a']},
            forecast_groups={'a': ['shared_a'], 'f': ['f_only']},
            hindcast_features=['h_only', 'shared_a'],
            forecast_features=['shared_a', 'f_only'],
            seq_length=2,
            forecast_overlap=2,
            lead_time=2,
            min_lead_time=1,
        )
        np.testing.assert_array_equal(
            np.flatnonzero(valid_mask.sel(basin='basin_A').to_numpy()),
            [2, 4, 5, 7],
        )

    # 2) Named dict groups match shared groups by NAME (matching the model):
    # even though 'x' and 'y' share feature 'f_only', different dict keys are
    # NOT shared, so 'a' remains the sole shared group and D=3,6 still drop.
    valid_mismatched_names, _ = validate_samples(
        is_train=False,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method='masked_mean',
        hindcast_groups={'a': ['shared_a'], 'x': ['f_only']},
        forecast_groups={'a': ['shared_a'], 'y': ['f_only']},
        hindcast_features=['shared_a', 'f_only'],
        forecast_features=['shared_a', 'f_only'],
        seq_length=2,
        forecast_overlap=2,
        lead_time=2,
        min_lead_time=1,
    )
    np.testing.assert_array_equal(
        np.flatnonzero(valid_mismatched_names.sel(basin='basin_A').to_numpy()),
        [2, 4, 5, 7],
    )

    # 3) Two shared groups + one forecast-only: on date 3 shared_b covers the
    # horizon so D=3 stays valid; on date 6 both shared groups fail -> drops 6.
    valid_two_shared, _ = validate_samples(
        is_train=False,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method='masked_mean',
        hindcast_groups={
            'h': ['h_only'],
            'a': ['shared_a'],
            'b': ['shared_b'],
        },
        forecast_groups={
            'a': ['shared_a'],
            'b': ['shared_b'],
            'f': ['f_only'],
        },
        hindcast_features=['h_only', 'shared_a', 'shared_b'],
        forecast_features=['shared_a', 'shared_b', 'f_only'],
        seq_length=2,
        forecast_overlap=2,
        lead_time=2,
        min_lead_time=1,
    )
    np.testing.assert_array_equal(
        np.flatnonzero(valid_two_shared.sel(basin='basin_A').to_numpy()),
        [2, 3, 4, 5, 7],
    )

    # 4) Under unioning (all_any_group), every group is already required to
    # have a valid band; with shared_a all-NaN on date 3 at lead 1 (and valid
    # at lead 2), unioning keeps D=3,6 (confirming no shared-group restriction).
    valid_union, _ = validate_samples(
        is_train=False,
        dataset=dataset,
        sample_dates=dates,
        nan_handling_method='unioning',
        hindcast_groups={'h': ['h_only'], 'a': ['shared_a']},
        forecast_groups={'a': ['shared_a'], 'f': ['f_only']},
        hindcast_features=['h_only', 'shared_a'],
        forecast_features=['shared_a', 'f_only'],
        seq_length=2,
        forecast_overlap=2,
        lead_time=2,
        min_lead_time=1,
    )
    # Date 3 has lead_time=0 (overlap) NaN -> drops D=4,5; D=3,6 stay valid
    # because shared_a has 1 valid lead time on both dates under ANY.
    np.testing.assert_array_equal(
        np.flatnonzero(valid_union.sel(basin='basin_A').to_numpy()),
        [2, 3, 6, 7],
    )


@pytest.mark.unit
def test_validate_samples_overlap_preserves_size_one_dims() -> None:
    """forecast_overlap validation keeps size-1 basin and date dims intact."""
    dates_1d = pd.date_range('2020-01-01', periods=1, freq='D')
    ds_1x1 = xr.Dataset(
        {
            'f_p': (('basin', 'date', 'lead_time'), np.ones((1, 1, 2))),
        },
        coords={'basin': ['basin_0'], 'date': dates_1d, 'lead_time': [1, 2]},
    )
    valid_1x1, masks_1x1 = validate_samples(
        is_train=False,
        dataset=ds_1x1,
        sample_dates=dates_1d,
        nan_handling_method=None,
        forecast_features=['f_p'],
        forecast_overlap=1,
        lead_time=2,
        min_lead_time=1,
    )
    assert valid_1x1.dims == ('basin', 'date')
    assert valid_1x1.shape == (1, 1)
    overlap_1x1 = next(m for m in masks_1x1 if m.name == 'forecast_overlap')
    assert overlap_1x1.dims == ('basin', 'date')

    dates_4d = pd.date_range('2020-01-01', periods=4, freq='D')
    ds_1x4 = xr.Dataset(
        {
            'f_p': (('basin', 'date', 'lead_time'), np.ones((1, 4, 2))),
        },
        coords={'basin': ['basin_0'], 'date': dates_4d, 'lead_time': [1, 2]},
    )
    valid_1x4, masks_1x4 = validate_samples(
        is_train=False,
        dataset=ds_1x4,
        sample_dates=dates_4d,
        nan_handling_method=None,
        forecast_features=['f_p'],
        forecast_overlap=2,
        lead_time=2,
        min_lead_time=1,
    )
    overlap_1x4 = next(m for m in masks_1x4 if m.name == 'forecast_overlap')
    assert overlap_1x4.dims == ('basin', 'date')
    np.testing.assert_array_equal(
        valid_1x4.sel(basin='basin_0').to_numpy(),
        [False, False, True, True],
    )
