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

import logging
import re
from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import Callable
from unittest.mock import MagicMock, patch

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
import zarr.errors
from dask.callbacks import Callback

from openhydronet.model.datasetzoo.caravan import (
    load_caravan_attributes,
    load_caravan_timeseries,
)
from openhydronet.model.datasetzoo.multimet import (
    Multimet,
    MultimetDataLoader,
    _find_product_zarr_path,
    _find_single_dynamics_zarr_path,
    _finest_chunks,
    _get_products_and_bands_from_feature_strings,
    _get_products_and_bands_from_features,
    _open_zarr,
    _slice_dataset_to_date_bounds,
    rechunk,
)
from openhydronet.model.datautils.netcdf import load_netcdf_timeseries
from openhydronet.model.datautils.scaler import Scaler
from openhydronet.model.datautils.validate_samples import (
    validate_model_nan_handling,
)
from openhydronet.model.evaluation.tester import RegressionTester
from openhydronet.model.modelzoo.handoff_forecast_lstm import (
    HandoffForecastLSTM,
)
from openhydronet.model.modelzoo.mean_embedding_forecast_lstm import (
    MeanEmbeddingForecastLSTM,
)
from openhydronet.model.training.basetrainer import BaseTrainer
from openhydronet.model.utils.configutils import (
    canonical_product_name,
    normalize_product_key,
    product_name_from_feature,
)
from openhydronet.model.training.loss import MaskedMSELoss
from openhydronet.model.utils.config import Config
from openhydronet.model.utils.errors import (
    NoEvaluationDataError,
    NoTrainDataError,
)


# --- Helper for Config attributes ---
def _get_default_config_attributes(**kwargs):
    """Returns a dictionary of default config attributes."""
    defaults = {
        'base_run_dir': Path('/tmp/test_run'),
        'run_dir': Path('/tmp/test_run'),
        'lead_time': 1,
        'seq_length': 3,
        'predict_last_n': 1,
        'forecast_overlap': 0,
        'static_attributes': ['static_f1'],
        'target_variables': ['target_v1'],
        'hindcast_inputs': ['hindcast_i1'],
        'forecast_inputs': ['forecast_i1'],
        'statics_data_dir': Path('/tmp/data/statics'),
        'dynamics_data_dir': Path('/tmp/data/dynamics'),
        'targets_data_dir': Path('/tmp/data/targets'),
        'nan_handling_method': 'none',
        'timestep_counter': False,
        'train_start_date': ['01/01/2000', '01/02/2006'],
        'train_end_date': ['03/01/2000', '03/02/2006'],
        'test_start_date': '01/01/2000',
        'test_end_date': '03/01/2000',
        'validation_start_date': '01/01/2000',
        'validation_end_date': '03/01/2000',
        'loss': 'mse',
        'custom_normalization': {},
        'is_finetuning': False,
    }
    defaults.update(kwargs)
    return defaults


# --- Pytest Fixtures ---


@pytest.fixture
def get_config(tmp_path: Path) -> Callable[[str], Config]:
    """Fixture that provides a function to fetch a run configuration specified by its name.

    The fetched run configuration will use a tmp folder as its run directory.
    This version simulates loading a config without an actual file, by manually
    setting attributes on a Config object.

    Parameters
    ----------
    tmp_path : Path
        Path to the tmp directory to use in the run configuration.

    Returns
    -------
    Callable[[str], Config]
        Function that returns a run configuration.
    """

    def _get_config(name):
        # To satisfy Config's constructor which expects a file, we create a minimal dummy YAML file.
        # Its content will be immediately overridden by manual attribute setting.
        dummy_config_path = tmp_path / f'{name}.yml'
        dummy_config_path.write_text(
            'dataset: dummy\n'
        )  # Minimal valid YAML content

        config = Config(dummy_config_path)

        # Manually set attributes, overriding any defaults loaded from the dummy file.
        attrs = _get_default_config_attributes(
            base_run_dir=tmp_path / 'run_base',
            run_dir=tmp_path / 'run',
            train_basin_file=tmp_path / 'train_basins.txt',
            validation_basin_file=tmp_path / 'validation_basins.txt',
            test_basin_file=tmp_path / 'test_basins.txt',
        )
        config.update_config(attrs)

        # Ensure run directories exist for Scaler
        config.base_run_dir.mkdir(parents=True, exist_ok=True)
        config.run_dir.mkdir(parents=True, exist_ok=True)

        return config

    return _get_config


@pytest.fixture
def sample_basins():
    """Provides a list of sample basin IDs."""
    return ['basin_01', 'basin_02']


@pytest.fixture
def sample_dates(get_config):
    """Provides a date range for the dataset based on mock_config."""
    cfg = get_config('default')  # Get a default config
    # This range needs to be large enough to cover seq_length + sample_dates + lead_time
    start_date = pd.to_datetime(cfg.train_start_date[0]) - pd.Timedelta(
        days=cfg.seq_length + cfg.lead_time
    )
    end_date = pd.to_datetime(cfg.train_end_date[-1]) + pd.Timedelta(
        days=cfg.seq_length + cfg.lead_time
    )
    return pd.date_range(start_date, end_date, freq='D')


@pytest.fixture
def mock_load_data_return(get_config, sample_basins, sample_dates):
    """
    Returns a mock xarray.Dataset that simulates the output of _load_data.
    This dataset is structured to satisfy the requirements of Scaler and validate_samples.
    """
    cfg = get_config('default')  # Get a default config
    data_vars = {}
    coords = {
        'basin': sample_basins,
        'date': sample_dates,
    }

    # Add lead_time coordinate if forecast_inputs are present
    if cfg.forecast_inputs:
        coords['lead_time'] = [
            np.timedelta64(t, 'D') for t in range(1, cfg.lead_time + 1)
        ]

    # Populate data variables based on cfg's feature lists
    for var in cfg.static_attributes:
        data_vars[var] = (('basin',), np.random.rand(len(sample_basins)))
    for var in cfg.hindcast_inputs:
        data_vars[var] = (
            ('basin', 'date'),
            np.random.rand(len(sample_basins), len(sample_dates)),
        )
    for var in cfg.target_variables:
        data_vars[var] = (
            ('basin', 'date'),
            np.random.rand(len(sample_basins), len(sample_dates)),
        )

    if cfg.forecast_inputs:
        for var in cfg.forecast_inputs:
            data_vars[var] = (
                ('basin', 'date', 'lead_time'),
                np.random.rand(
                    len(sample_basins),
                    len(sample_dates),
                    len(coords['lead_time']),
                ),
            )

    return xr.Dataset(data_vars, coords=coords).astype('float32')


# --- Tests for Multimet ---


# Patching `Multimet._load_data` because it's a NotImplementedError in the base class
# and needs to return a concrete Dataset for the rest of __init__ to function.
@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
@patch('openhydronet.model.datasetzoo.multimet.Scaler')
def test_forecast_dataset_init_success(
    mock_scaler,
    mock_load_data,
    mock_load_basin_file,
    get_config,
    sample_basins,
    mock_load_data_return,
):
    """
    Tests successful initialization of Multimet.
    """
    # Configure mocks *before* instantiating the dataset
    mock_load_basin_file.return_value = sample_basins
    mock_load_data.return_value = mock_load_data_return
    # Configure the mock Scaler instance that Multimet will create
    mock_scaler_instance = MagicMock()
    mock_scaler.return_value = mock_scaler_instance  # When Scaler() is called, return this mock instance
    mock_scaler_instance.scale.return_value = mock_load_data_return
    mock_scaler_instance.check_zero_scale.return_value = None
    mock_scaler_instance.save.return_value = None  # save() does nothing

    cfg = get_config('default')  # Get a default config

    # Instantiate the dataset
    dataset = Multimet(cfg=cfg, is_train=True, period='train')

    # Assertions
    mock_load_basin_file.assert_called_once()
    mock_load_data.assert_called_once()
    mock_scaler_instance.scale.assert_called_once_with(mock_load_data_return)
    mock_scaler_instance.save.assert_called_once()  # When compute_scaler=True
    mock_scaler_instance.check_zero_scale.assert_called_once()

    expected_call_order = ['check_zero_scale', 'save', 'scale']
    actual_call_order = [e[0] for e in mock_scaler_instance.method_calls]
    assert actual_call_order == expected_call_order

    assert dataset.is_train is True
    assert dataset._period == 'train'
    assert dataset._basins == sample_basins
    assert hasattr(dataset, 'scaler')
    assert (
        dataset._num_samples > 0
    )  # Should have samples if validate_samples works as expected
    assert dataset._dataset is not None


@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_len(
    mock_load_data,
    mock_load_basin_file,
    get_config,
    sample_basins,
    mock_load_data_return,
):
    """
    Tests the __len__ method of Multimet.
    """
    cfg = get_config('default')  # Get a default config
    mock_load_basin_file.return_value = sample_basins
    mock_load_data.return_value = mock_load_data_return

    dataset = Multimet(cfg=cfg, is_train=True, period='train')

    # The exact number of samples depends on the dates, seq_length, etc.
    # We just need to ensure it's a positive integer.
    assert isinstance(len(dataset), int)
    assert len(dataset) > 0


@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_getitem(
    mock_load_data,
    mock_load_basin_file,
    get_config,
    sample_basins,
    mock_load_data_return,
):
    """
    Tests the __getitem__ method of Multimet.
    """
    cfg = get_config('default')  # Get a default config
    mock_load_basin_file.return_value = sample_basins
    mock_load_data.return_value = mock_load_data_return

    dataset = Multimet(cfg=cfg, is_train=True, period='train')

    # Test valid index
    sample = dataset[0]
    assert isinstance(sample, dict)
    assert 'date' in sample
    assert 'x_s' in sample
    assert 'x_d_hindcast' in sample and isinstance(sample['x_d_hindcast'], dict)
    assert 'x_d_forecast' in sample and isinstance(sample['x_d_forecast'], dict)
    assert 'y' in sample

    # Assert all values are np.ndarray
    for k, v in sample.items():
        if isinstance(v, dict):
            for k1, v1 in v.items():
                assert isinstance(v1, np.ndarray), f'{k=} {k1=}'
        else:
            assert isinstance(v, np.ndarray), f'{k=}'

    # Check shapes (basic check, more detailed checks can be added)
    assert sample['x_s'].shape == (1,)  # For a single static feature
    assert sample['y'].shape == (
        cfg.seq_length,
        1,
    )  # seq_length, num_target_features
    assert sample['x_d_hindcast']['hindcast_i1'].shape == (cfg.seq_length, 1)
    assert sample['x_d_forecast']['forecast_i1'].shape == (cfg.lead_time, 1)

    # Test IndexError for out-of-bounds
    with pytest.raises(IndexError):
        dataset[len(dataset)]

    # Test ValueError for negative index
    with pytest.raises(ValueError):
        dataset[-1]

    # Test ValueError for non-integer index
    with pytest.raises(ValueError):
        dataset[0.5]


@patch('openhydronet.model.datasetzoo.multimet.validate_samples')
@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_no_train_data_error(
    mock_load_data,
    mock_load_basin_file,
    mock_validate_samples,
    get_config,
    sample_basins,
    mock_load_data_return,
):
    """
    Tests that NoTrainDataError is raised when no valid training samples are found.
    This requires mocking `validate_samples` to return an empty mask.
    """
    cfg = get_config('default')  # Get a default config
    mock_load_basin_file.return_value = sample_basins
    mock_load_data.return_value = mock_load_data_return
    empty_mask = xr.DataArray(
        np.full(
            (len(sample_basins), len(mock_load_data_return['date'])), False
        ),
        coords={
            'basin': sample_basins,
            'date': mock_load_data_return['date'].values,
        },
        dims=['basin', 'date'],
    )
    mock_validate_samples.return_value = (empty_mask, {})

    with pytest.raises(NoTrainDataError):
        Multimet(cfg=cfg, is_train=True, period='train')


@patch('openhydronet.model.datasetzoo.multimet.validate_samples')
@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch('openhydronet.model.datasetzoo.multimet.Scaler')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_no_evaluation_data_error(
    mock_load_data,
    mock_scaler,
    mock_load_basin_file,
    mock_validate_samples,
    get_config,
    sample_basins,
    mock_load_data_return,
):
    """
    Tests that NoEvaluationDataError is raised when no valid evaluation samples are found.
    """
    cfg = get_config('default')
    mock_load_basin_file.return_value = sample_basins
    mock_load_data.return_value = mock_load_data_return
    empty_mask = xr.DataArray(
        np.full(
            (len(sample_basins), len(mock_load_data_return['date'])), False
        ),
        coords={
            'basin': sample_basins,
            'date': mock_load_data_return['date'].values,
        },
        dims=['basin', 'date'],
    )
    mock_validate_samples.return_value = (empty_mask, {})
    mock_scaler_instance = MagicMock()
    mock_scaler.return_value = mock_scaler_instance  # When Scaler() is called, return this mock instance
    mock_scaler_instance.scale.return_value = mock_load_data_return
    mock_scaler_instance.save.return_value = None  # save() does nothing

    with pytest.raises(NoEvaluationDataError):
        Multimet(cfg=cfg, is_train=False, period='test', compute_scaler=False)


@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_init_period_error(
    mock_load_data, mock_load_basin_file, get_config
):
    """
    Tests ValueError for invalid 'period' argument during initialization.
    """
    cfg = get_config('default')  # Get a default config
    with pytest.raises(
        ValueError,
        match="'period' must be one of 'train', 'validation' or 'test'",
    ):
        Multimet(cfg=cfg, is_train=True, period='invalid_period')


@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_init_forecast_hindcast_mismatch_error(
    mock_load_data, mock_load_basin_file, get_config
):
    """
    Tests ValueError when only one of `forecast_inputs` or `hindcast_inputs` is supplied.
    """
    # Case 1: No inputs are supplied
    cfg = get_config('default')
    cfg.update_config(
        {'hindcast_inputs': [], 'forecast_inputs': []}
    )
    with pytest.raises(
        ValueError,
        match='hindcast_inputs must be supplied.',
    ):
        Multimet(cfg=cfg, is_train=True, period='train')

    # Case 2: Hindcast_inputs are not supplied
    cfg = get_config('default')
    cfg.update_config({'hindcast_inputs': []})
    with pytest.raises(
        ValueError,
        match='hindcast_inputs must be supplied.',
    ):
        Multimet(cfg=cfg, is_train=True, period='train')


@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_init_compute_scaler_error(
    mock_load_data, mock_load_basin_file, get_config
):
    """
    Tests ValueError when compute_scaler is True for validation/test/finetuning periods.
    """
    cfg = get_config('default')  # Get a default config
    # Validation period
    with pytest.raises(
        ValueError,
        match=re.escape(
            'Scaler must be loaded (not computed) for validation, test, and finetuning.'
        ),
    ):
        Multimet(
            cfg=cfg, is_train=False, period='validation', compute_scaler=True
        )

    # Test period
    with pytest.raises(
        ValueError,
        match=re.escape(
            'Scaler must be loaded (not computed) for validation, test, and finetuning.'
        ),
    ):
        Multimet(cfg=cfg, is_train=False, period='test', compute_scaler=True)

    # Finetuning
    cfg_finetuning = get_config('default')
    cfg_finetuning.is_finetuning = True  # Manually set attribute
    with pytest.raises(
        ValueError,
        match=re.escape(
            'Scaler must be loaded (not computed) for validation, test, and finetuning.'
        ),
    ):
        Multimet(
            cfg=cfg_finetuning,
            is_train=True,
            period='train',
            compute_scaler=True,
        )


@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_nan_handling_method_error(
    mock_load_data, mock_load_basin_file, get_config
):
    """
    Tests ValueError when feature groups are required but not supplied for nan_handling_method.
    """
    # Simulate a scenario where hindcast_inputs are strings, not lists of lists
    cfg_nan_handling = get_config('default')
    cfg_nan_handling.update_config({'hindcast_inputs': ['single_feature']})
    cfg_nan_handling.update_config(
        {'forecast_inputs': ['another_single_feature']}
    )
    cfg_nan_handling.update_config({'nan_handling_method': 'masked_mean'})
    with pytest.raises(
        ValueError,
        match='Feature groups are required for masked_mean NaN-handling.',
    ):
        Multimet(cfg=cfg_nan_handling, is_train=True, period='train')

    cfg_nan_handling_attention = get_config('default')
    cfg_nan_handling_attention.update_config(
        {'hindcast_inputs': ['single_feature']}
    )
    cfg_nan_handling_attention.update_config(
        {'forecast_inputs': ['another_single_feature']}
    )
    cfg_nan_handling_attention.update_config(
        {'nan_handling_method': 'attention'}
    )
    with pytest.raises(
        ValueError,
        match='Feature groups are required for attention NaN-handling.',
    ):
        Multimet(cfg=cfg_nan_handling_attention, is_train=True, period='train')

    cfg_nan_handling_unioning = get_config('default')
    cfg_nan_handling_unioning.update_config(
        {'hindcast_inputs': ['single_feature']}
    )
    cfg_nan_handling_unioning.update_config(
        {'forecast_inputs': ['another_single_feature']}
    )
    cfg_nan_handling_unioning.update_config({'nan_handling_method': 'unioning'})
    with pytest.raises(
        ValueError,
        match='Feature groups are required for unioning NaN-handling.',
    ):
        Multimet(cfg=cfg_nan_handling_unioning, is_train=True, period='train')


@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_per_basin_target_stds(
    mock_load_data,
    mock_load_basin_file,
    get_config,
    sample_basins,
    mock_load_data_return,
):
    """
    Tests that per_basin_target_stds is calculated when loss requires it.
    """
    cfg = get_config('default')  # Get a default config
    mock_load_basin_file.return_value = sample_basins
    mock_load_data.return_value = mock_load_data_return

    cfg_nse = get_config('default')
    cfg_nse.loss = 'nse'  # Manually set attribute
    dataset_nse = Multimet(cfg=cfg_nse, is_train=True, period='train')
    sample_nse = dataset_nse[0]
    assert 'per_basin_target_stds' in sample_nse
    assert isinstance(sample_nse['per_basin_target_stds'], np.ndarray)
    assert sample_nse['per_basin_target_stds'].shape == (
        1,
        1,
    )  # 1 basin, 1 target variable

    cfg_mse = get_config('default')
    cfg_mse.loss = 'mse'  # Manually set attribute
    dataset_mse = Multimet(cfg=cfg_mse, is_train=True, period='train')
    sample_mse = dataset_mse[0]
    assert 'per_basin_target_stds' not in sample_mse


@pytest.mark.unit
@pytest.mark.parametrize(
    ('da_loss', 'expected'), [('NSE', True), ('nse', True), ('MSE', False)]
)
@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_per_basin_target_stds_for_assimilation_loss(
    mock_load_data,
    mock_load_basin_file,
    get_config,
    sample_basins,
    mock_load_data_return,
    da_loss,
    expected,
):
    """An NSE assimilation loss provides the stds like an NSE training loss."""
    mock_load_basin_file.return_value = sample_basins
    mock_load_data.return_value = mock_load_data_return
    cfg = get_config('default')
    cfg.loss = 'mse'
    cfg.update_config(
        {
            'assimilation_config': {
                'assimilation_components': ['static_embedding'],
                'assimilation_window': 1,
                'initial_learning_rate': 0.1,
                'loss': da_loss,
            }
        }
    )

    sample = Multimet(cfg=cfg, is_train=True, period='train')[0]

    assert ('per_basin_target_stds' in sample) is expected


@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_timestep_counter(
    mock_load_data,
    mock_load_basin_file,
    get_config,
    sample_basins,
    mock_load_data_return,
):
    """
    Tests that timestep counters are added when cfg.timestep_counter is True.
    """
    cfg = get_config('default')  # Get a default config
    mock_load_basin_file.return_value = sample_basins
    mock_load_data.return_value = mock_load_data_return

    cfg_with_counter = get_config('default')
    cfg_with_counter.update_config(
        {'timestep_counter': True}
    )  # Manually set attribute
    dataset = Multimet(cfg=cfg_with_counter, is_train=True, period='train')
    sample = dataset[0]

    assert 'hindcast_counter' in sample['x_d_hindcast']
    assert isinstance(sample['x_d_hindcast']['hindcast_counter'], np.ndarray)
    assert sample['x_d_hindcast']['hindcast_counter'].shape == (
        cfg_with_counter.seq_length,
        1,
    )

    assert 'forecast_counter' in sample['x_d_forecast']
    assert isinstance(sample['x_d_forecast']['forecast_counter'], np.ndarray)
    assert sample['x_d_forecast']['forecast_counter'].shape == (
        cfg_with_counter.lead_time + cfg_with_counter.forecast_overlap,
        1,
    )


@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
@patch.object(Multimet, '_load_data')
def test_forecast_dataset_no_forecast_features_renames_key(
    mock_load_data,
    mock_load_basin_file,
    get_config,
    sample_basins,
    mock_load_data_return,
):
    """
    Tests that 'x_d_hindcast' is renamed to 'x_d' if no forecast features are present.
    """
    cfg = get_config('default')  # Get a default config
    mock_load_basin_file.return_value = sample_basins
    # Create a config with no forecast inputs
    cfg_no_forecast = get_config('default')
    cfg_no_forecast.update_config({'forecast_inputs': []})
    cfg_no_forecast.update_config({'hindcast_inputs': ['hindcast_i1']})

    # Adjust the mock_load_data_return to not include lead_time dim if no forecast_inputs
    data_vars = {}
    coords = {
        'basin': sample_basins,
        'date': mock_load_data_return['date'].values,
    }
    for var in cfg_no_forecast.static_attributes:
        data_vars[var] = (('basin',), np.random.rand(len(sample_basins)))
    for var in cfg_no_forecast.hindcast_inputs:
        data_vars[var] = (
            ('basin', 'date'),
            np.random.rand(len(sample_basins), len(coords['date'])),
        )
    for var in cfg_no_forecast.target_variables:
        data_vars[var] = (
            ('basin', 'date'),
            np.random.rand(len(sample_basins), len(coords['date'])),
        )

    mock_load_data.return_value = xr.Dataset(data_vars, coords=coords).astype(
        'float32'
    )

    dataset = Multimet(cfg=cfg_no_forecast, is_train=True, period='train')
    sample = dataset[0]

    assert 'x_d' in sample
    assert 'x_d_hindcast' not in sample
    assert 'x_d_forecast' not in sample


def test_product_name_parsing_and_normalization():
    assert normalize_product_key('CHIRPS_GEFS') == 'chirpsgefs'
    assert normalize_product_key('era5-land') == 'era5land'

    assert canonical_product_name('chirps_gefs') == 'CHIRPS_GEFS'
    assert canonical_product_name('chirpsgefs') == 'CHIRPS_GEFS'
    assert canonical_product_name('ERA5_LAND') == 'ERA5_LAND'
    assert canonical_product_name('era5land') == 'ERA5_LAND'
    assert canonical_product_name('graphcast') == 'GRAPHCAST'
    assert canonical_product_name('custom_prod') == 'CUSTOM_PROD'

    # Feature string parsing with underscores and token-boundary safety
    assert (
        product_name_from_feature('chirps_gefs_precipitation') == 'CHIRPS_GEFS'
    )
    assert product_name_from_feature('CHIRPS_GEFS_precip') == 'CHIRPS_GEFS'
    assert product_name_from_feature('era5_land_temperature') == 'ERA5_LAND'
    assert product_name_from_feature('era5land_temperature') == 'ERA5_LAND'
    assert product_name_from_feature('cpc_precip') == 'CPC'
    assert product_name_from_feature('chirps2_precip') == 'CHIRPS2'

    # Flat string feature list
    features = ['chirps_gefs_precip', 'era5_land_temperature', 'cpc_precip']
    pb = _get_products_and_bands_from_feature_strings(features)
    assert pb == {
        'CHIRPS_GEFS': ['chirps_gefs_precip'],
        'ERA5_LAND': ['era5_land_temperature'],
        'CPC': ['cpc_precip'],
    }

    # Nested feature groups (list[list[str]])
    nested_features = [
        ['chirps_gefs_precip', 'cpc_precip'],
        ['era5_land_temperature'],
    ]
    pb_nested = _get_products_and_bands_from_features(nested_features)
    assert pb_nested == {
        'CHIRPS_GEFS': ['chirps_gefs_precip'],
        'CPC': ['cpc_precip'],
        'ERA5_LAND': ['era5_land_temperature'],
    }

    # Dict-formatted inputs (including duplicate canonical keys)
    dict_features = {
        'chirps_gefs': ['chirps_gefs_precip'],
        'era5land': ['era5_land_temperature'],
        'ERA5_LAND': ['era5_land_pressure'],
    }
    pb_dict = _get_products_and_bands_from_features(dict_features)
    assert pb_dict == {
        'CHIRPS_GEFS': ['chirps_gefs_precip'],
        'ERA5_LAND': ['era5_land_temperature', 'era5_land_pressure'],
    }


@patch('openhydronet.model.datasetzoo.multimet.load_caravan_attributes')
@patch('openhydronet.model.datasetzoo.multimet.load_caravan_timeseries')
@patch('openhydronet.model.datasetzoo.multimet._open_zarr')
@patch('openhydronet.model.datasetzoo.multimet.load_basin_file')
def test_multimet_dict_inputs_and_missing_band_validation(
    mock_load_basin_file,
    mock_open_zarr,
    mock_load_targets,
    mock_load_statics,
    get_config,
    sample_basins,
):
    mock_load_basin_file.return_value = sample_basins
    dates = pd.date_range('1999-12-25', '2006-03-10', freq='D')
    lead_times = [pd.Timedelta(days=1)]
    rng = np.random.default_rng(42)

    mock_load_statics.return_value = xr.Dataset(
        {
            'static_f1': (
                ('basin',),
                rng.random(len(sample_basins), dtype=np.float32),
            )
        },
        coords={'basin': sample_basins},
    )
    mock_load_targets.return_value = xr.Dataset(
        {
            'target_v1': (
                ('basin', 'date'),
                rng.random(
                    (len(sample_basins), len(dates)), dtype=np.float32
                ),
            )
        },
        coords={'basin': sample_basins, 'date': dates},
    )

    chirps_gefs_ds = xr.Dataset(
        {
            'chirps_gefs_precip': (
                ('basin', 'date', 'lead_time'),
                rng.random(
                    (len(sample_basins), len(dates), len(lead_times)),
                    dtype=np.float32,
                ),
            )
        },
        coords={'basin': sample_basins, 'date': dates, 'lead_time': lead_times},
    )
    era5_land_ds = xr.Dataset(
        {
            'era5_land_temp': (
                ('basin', 'date'),
                rng.random(
                    (len(sample_basins), len(dates)), dtype=np.float32
                ),
            )
        },
        coords={'basin': sample_basins, 'date': dates},
    )

    def fake_open_zarr(path: Path):
        if 'CHIRPS_GEFS' in str(path):
            return chirps_gefs_ds
        if 'ERA5_LAND' in str(path):
            return era5_land_ds
        raise FileNotFoundError(path)

    mock_open_zarr.side_effect = fake_open_zarr

    cfg = get_config('dict_inputs')
    dynamics_dir = cfg.run_dir / 'dynamics'
    (dynamics_dir / 'CHIRPS_GEFS' / 'timeseries.zarr').mkdir(parents=True)
    (dynamics_dir / 'ERA5_LAND' / 'timeseries.zarr').mkdir(parents=True)
    cfg.update_config(
        {
            'dynamics_data_dir': dynamics_dir,
            'hindcast_inputs': {
                'chirps_gefs': ['chirps_gefs_precip'],
                'era5_land': ['era5_land_temp'],
            },
            'forecast_inputs': {
                'chirps_gefs': ['chirps_gefs_precip'],
            },
        }
    )

    dataset = Multimet(cfg=cfg, is_train=True, period='train')
    mock_load_targets.assert_called_once()
    sample = dataset[0]
    assert 'chirps_gefs_precip' in sample['x_d_hindcast']
    assert 'era5_land_temp' in sample['x_d_hindcast']
    assert 'chirps_gefs_precip' in sample['x_d_forecast']

    # Verify missing variable in Zarr store raises ValueError immediately
    cfg_missing = get_config('dict_inputs_missing')
    cfg_missing.update_config(
        {
            'dynamics_data_dir': dynamics_dir,
            'hindcast_inputs': {
                'era5_land': ['era5_land_missing_var'],
            },
            'forecast_inputs': {
                'chirps_gefs': ['chirps_gefs_precip'],
            },
        }
    )
    with pytest.raises(ValueError, match='era5_land_missing_var'):
        Multimet(cfg=cfg_missing, is_train=True, period='train')


def _day_offset_dataset(
    basins: list[str],
    dates: pd.DatetimeIndex,
    lead_times: list[np.timedelta64],
) -> xr.Dataset:
    """Builds a dataset whose values encode the valid date of each entry.

    Each value is the day offset of its valid date from `dates[0]`, so a
    misaligned extraction window shows up as the wrong numbers. Following
    Caravan-MultiMet, a forecast issued on date t with `lead_time = k days` is
    valid on day t + (k - 1).
    """
    day_offsets = np.arange(len(dates), dtype=np.float32)
    forecast_vals = np.stack(
        [
            day_offsets + (lt / np.timedelta64(1, 'D') - 1)
            for lt in lead_times
        ],
        axis=-1,
    )
    n_basins = len(basins)
    static_vals = np.arange(1, n_basins + 1, dtype=np.float32)
    return xr.Dataset(
        {
            'static_f1': (('basin',), static_vals),
            'era5land_2d': (
                ('basin', 'date'),
                np.tile(day_offsets, (n_basins, 1)),
            ),
            'hres_3d': (
                ('basin', 'date', 'lead_time'),
                np.tile(forecast_vals, (n_basins, 1, 1)).astype(np.float32),
            ),
            'target_v1': (
                ('basin', 'date'),
                np.tile(day_offsets * 10.0, (n_basins, 1)).astype(np.float32),
            ),
        },
        coords={'basin': basins, 'date': dates, 'lead_time': lead_times},
    )


def _write_multimet_stores(
    root: Path,
    cfg: Config,
    ds: xr.Dataset,
    basins: list[str],
    basin_chunk: int | None = None,
) -> None:
    """Writes real basin and Zarr stores under `root` and updates `cfg`.

    When `basin_chunk` is given, the targets and dynamics stores are chunked
    on disk with `basin_chunk` basins per chunk (like `basin=128` in
    Caravan-MultiMet) while the attributes store keeps all basins in one
    chunk.
    """
    statics_dir = root / 'statics'
    targets_dir = root / 'targets'
    dynamics_dir = root / 'dynamics'

    def encoding(name: str) -> dict[str, dict[str, tuple[int, ...]]]:
        if basin_chunk is None:
            return {}
        shape = ds[name].shape
        return {name: {'chunks': (basin_chunk, *shape[1:])}}

    ds[['static_f1']].to_zarr(statics_dir / 'attributes.zarr', mode='w')
    ds[['target_v1']].to_zarr(
        targets_dir / 'streamflow.zarr',
        mode='w',
        encoding=encoding('target_v1'),
    )
    ds[['era5land_2d']].drop_vars('lead_time', errors='ignore').to_zarr(
        dynamics_dir / 'ERA5_LAND' / 'timeseries.zarr',
        mode='w',
        encoding=encoding('era5land_2d'),
    )
    ds[['hres_3d']].to_zarr(
        dynamics_dir / 'HRES' / 'timeseries.zarr',
        mode='w',
        encoding=encoding('hres_3d'),
    )
    cfg.train_basin_file.write_text('\n'.join(basins) + '\n')
    cfg.update_config(
        {
            'statics_data_dir': statics_dir,
            'targets_data_dir': targets_dir,
            'dynamics_data_dir': dynamics_dir,
        }
    )


def test_multimet_lead_time_temporal_alignment(
    tmp_path: Path,
    get_config,
):
    """Verifies Caravan-MultiMet temporal alignment end-to-end without mocks.

    With seq_length=3, forecast_overlap=2 and lead_time=2 for issue date D:
    - 2D hindcasts and 3D hindcasts (first lead time) both cover [D-3, D-1].
    - The forecast overlap (first lead time) covers [D-2, D-1], followed by
      the forecast rollout issued on D, valid on [D, D+1].
    - `date` and `y` end at D + lead_time - 1 = D + 1 and cover [D-1, D+1].
    - `union_mapping` fills NaNs across 2D and 3D products using the same
      valid-date alignment.
    """
    basins = ['basin_01', 'basin_02']
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    ds = _day_offset_dataset(basins, dates, lead_times)

    # Inject a NaN into the 2D feature on 1999-12-30 (day offset 5) and into
    # the 3D feature at issue date 2000-01-01 (offset 7), lead_time=2D (valid
    # on 2000-01-02, offset 8). Bidirectional union_mapping must restore both.
    ds['era5land_2d'].loc[{'basin': 'basin_01', 'date': '1999-12-30'}] = np.nan
    ds['hres_3d'].loc[
        {
            'basin': 'basin_01',
            'date': '2000-01-01',
            'lead_time': np.timedelta64(2, 'D'),
        }
    ] = np.nan

    cfg = get_config('default')
    _write_multimet_stores(tmp_path / 'stores', cfg, ds, basins)
    identity_norm = {'centering': 'none', 'scaling': 'none'}
    cfg.update_config(
        {
            'seq_length': 3,
            'lead_time': 2,
            'forecast_overlap': 2,
            'predict_last_n': 3,
            'timestep_counter': True,
            'hindcast_inputs': ['era5land_2d', 'hres_3d'],
            'forecast_inputs': ['hres_3d'],
            'union_mapping': {
                'era5land_2d': 'hres_3d',
                'hres_3d': 'era5land_2d',
            },
            'custom_normalization': {
                'era5land_2d': identity_norm,
                'hres_3d': identity_norm,
                'target_v1': identity_norm,
            },
            'train_start_date': ['01/01/2000'],
            'train_end_date': ['02/01/2000'],
        }
    )

    dataset = Multimet(cfg=cfg, is_train=True, period='train')
    assert len(dataset) == 4  # 2 basins x 2 issue dates
    assert dataset.min_lead_time == 1

    # Sample 0: basin_01, issue date D = 2000-01-01 (day offset 7).
    # Sample 1: basin_01, issue date D = 2000-01-02 (day offset 8).
    for sample_idx, d_offset in [(0, 7.0), (1, 8.0)]:
        sample = dataset[sample_idx]
        expected_hindcast = np.arange(
            d_offset - 3.0, d_offset, dtype=np.float32
        )[:, None]
        np.testing.assert_array_equal(
            sample['x_d_hindcast']['era5land_2d'], expected_hindcast
        )
        np.testing.assert_array_equal(
            sample['x_d_hindcast']['hres_3d'], expected_hindcast
        )
        np.testing.assert_array_equal(
            sample['x_d_hindcast']['hindcast_counter'],
            np.zeros((3, 1), dtype=np.int64),
        )

        # Overlap [D-2, D-1] followed by rollout valid on [D, D+1].
        expected_forecast = np.arange(
            d_offset - 2.0, d_offset + 2.0, dtype=np.float32
        )[:, None]
        np.testing.assert_array_equal(
            sample['x_d_forecast']['hres_3d'], expected_forecast
        )
        np.testing.assert_array_equal(
            sample['x_d_forecast']['forecast_counter'],
            np.array([[1], [1], [1], [2]], dtype=np.int64),
        )

        # Targets of length seq_length=3 ending at D + 1 -> [D-1, D, D+1].
        expected_dates = pd.date_range(
            dates[int(d_offset) - 1], dates[int(d_offset) + 1], freq='D'
        ).values
        np.testing.assert_array_equal(sample['date'], expected_dates)
        expected_targets = (
            np.arange(d_offset - 1.0, d_offset + 2.0, dtype=np.float32)[:, None]
            * 10.0
        )
        np.testing.assert_array_equal(sample['y'], expected_targets)


def test_multimet_hindcast_only_alignment(
    tmp_path: Path,
    get_config,
):
    """Without forecast inputs, 2D and 3D hindcasts end on the sample date.

    In a hindcast-only run (`forecast_inputs: []`, `lead_time: 0`) a 3D
    feature used as a hindcast input is loaded from Zarr via `_lead_time_slice`
    and read at its first lead time, which is valid on the issue date, so it
    must line up with the 2D features and with `date` / `y`.
    """
    basins = ['basin_01', 'basin_02']
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    ds = _day_offset_dataset(basins, dates, lead_times)

    cfg = get_config('default')
    _write_multimet_stores(tmp_path / 'stores', cfg, ds, basins)
    identity_norm = {'centering': 'none', 'scaling': 'none'}
    cfg.update_config(
        {
            'seq_length': 3,
            'lead_time': 0,
            'forecast_overlap': 0,
            'predict_last_n': 1,
            'hindcast_inputs': ['era5land_2d', 'hres_3d'],
            'forecast_inputs': [],
            'custom_normalization': {
                'era5land_2d': identity_norm,
                'hres_3d': identity_norm,
                'target_v1': identity_norm,
            },
            'train_start_date': ['01/01/2000'],
            'train_end_date': ['02/01/2000'],
        }
    )

    dataset = Multimet(cfg=cfg, is_train=True, period='train')
    assert len(dataset) == 4
    assert dataset.min_lead_time == 0
    sample = dataset[0]

    # Sample date D is 2000-01-01 (day offset 7); window [D-2, D] -> [5, 6, 7].
    expected = np.array([[5.0], [6.0], [7.0]], dtype=np.float32)
    assert 'x_d' in sample
    np.testing.assert_array_equal(sample['x_d']['era5land_2d'], expected)
    np.testing.assert_array_equal(sample['x_d']['hres_3d'], expected)
    np.testing.assert_array_equal(
        sample['date'],
        pd.date_range('1999-12-30', '2000-01-01', freq='D').values,
    )
    np.testing.assert_array_equal(sample['y'], expected * 10.0)


@pytest.mark.parametrize('forecast_inputs', [['hres_3d'], []])
def test_multimet_valid_samples_match_extracted_windows(
    tmp_path: Path,
    get_config,
    forecast_inputs,
):
    """Accepted samples match the exact set of windows with valid data.

    Runs the full unmocked Multimet pipeline (including Zarr loading and
    Scaler) and checks both soundness (no accepted sample has NaN inputs or
    all-NaN targets) and completeness (every (basin, issue_date) whose
    extracted windows are valid is included in the dataset).
    """
    rng = np.random.default_rng(0)
    basins = ['basin_01', 'basin_02']
    dates = pd.date_range('1999-11-01', '2000-03-01', freq='D')
    lead_times = [np.timedelta64(k, 'D') for k in (1, 2, 3)]
    ds = _day_offset_dataset(basins, dates, lead_times)
    for name, nan_fraction in [
        ('era5land_2d', 0.03),
        ('hres_3d', 0.01),
        ('target_v1', 0.5),
    ]:
        values = ds[name].values
        values[rng.random(values.shape) < nan_fraction] = np.nan

    seq_length = 5
    predict_last_n = 4
    lead_time = 3 if forecast_inputs else 0
    forecast_overlap = 2 if forecast_inputs else 0
    min_lead = 1 if forecast_inputs else 0

    cfg = get_config('default')
    _write_multimet_stores(tmp_path / 'stores', cfg, ds, basins)
    cfg.update_config(
        {
            'seq_length': seq_length,
            'predict_last_n': predict_last_n,
            'lead_time': lead_time,
            'forecast_overlap': forecast_overlap,
            'hindcast_inputs': ['era5land_2d', 'hres_3d'],
            'forecast_inputs': forecast_inputs,
            'nan_handling_method': 'none',
            'train_start_date': ['01/12/1999'],
            'train_end_date': ['15/02/2000'],
        }
    )

    dataset = Multimet(cfg=cfg, is_train=True, period='train')

    # Independently determine which (basin_idx, issue_date) pairs have valid
    # windows in the raw dataset.
    sample_dates = set(pd.date_range('1999-12-01', '2000-02-15', freq='D'))
    hres_loaded = ds['hres_3d'].isel(lead_time=slice(0, max(lead_time, 1)))
    era5_vals = ds['era5land_2d'].values
    hres_vals = hres_loaded.values
    target_vals = ds['target_v1'].values
    expected_target_end_dates = []
    for b_idx in range(len(basins)):
        for d_idx, d_val in enumerate(dates):
            if d_val not in sample_dates:
                continue
            h_end = d_idx - min_lead
            h_start = h_end - (seq_length - 1)
            if h_start < 0:
                continue
            if np.isnan(era5_vals[b_idx, h_start : h_end + 1]).any():
                continue
            if np.isnan(hres_vals[b_idx, h_start : h_end + 1, :]).any():
                continue
            if forecast_inputs:
                if np.isnan(hres_vals[b_idx, d_idx, :]).any():
                    continue
                ov_start = d_idx - forecast_overlap
                if np.isnan(hres_vals[b_idx, ov_start:d_idx, 0]).any():
                    continue
            t_end = d_idx + lead_time - min_lead
            t_start = t_end - (predict_last_n - 1)
            if np.isnan(target_vals[b_idx, t_start : t_end + 1]).all():
                continue
            expected_target_end_dates.append(
                (b_idx, dates[t_end].to_datetime64())
            )

    assert len(expected_target_end_dates) > 0
    assert len(dataset) == len(expected_target_end_dates)

    actual_target_end_dates = []
    for i in range(len(dataset)):
        sample = dataset[i]
        b_idx = int(dataset._sample_index[i]['basin'])
        actual_target_end_dates.append((b_idx, sample['date'][-1]))
        inputs = sample.get('x_d_hindcast', sample.get('x_d'))
        for name, values in inputs.items():
            assert not np.isnan(values).any(), (i, name)
        for name, values in sample.get('x_d_forecast', {}).items():
            assert not np.isnan(values).any(), (i, name)
        assert not np.isnan(sample['y'][-cfg.predict_last_n :]).all(), i

    assert actual_target_end_dates == expected_target_end_dates


def test_multimet_rejects_unexpected_minimum_lead_time(
    tmp_path: Path,
    get_config,
):
    """The date arithmetic assumes the shortest loaded lead time is 1 day."""
    basins = ['basin_01', 'basin_02']
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(2, 'D'), np.timedelta64(3, 'D')]
    ds = _day_offset_dataset(basins, dates, lead_times)

    cfg = get_config('default')
    _write_multimet_stores(tmp_path / 'stores', cfg, ds, basins)
    cfg.update_config(
        {
            'lead_time': 3,
            'hindcast_inputs': ['era5land_2d'],
            'forecast_inputs': ['hres_3d'],
        }
    )

    with pytest.raises(ValueError, match='minimum forecast lead time'):
        Multimet(cfg=cfg, is_train=True, period='train')


@pytest.mark.unit
@pytest.mark.parametrize(
    ('hindcast_inputs', 'forecast_inputs', 'nan_method'),
    [
        (
            {
                'era5land': ['era5land_2d'],
                'cpc': ['cpc_precip'],
                'hres': ['hres_3d'],
            },
            {'hres': ['hres_3d'], 'graphcast': ['graphcast_3d']},
            'masked_mean',
        ),
        (
            [['era5land_2d'], ['cpc_precip'], ['hres_3d']],
            [['hres_3d'], ['graphcast_3d']],
            'MASKED_MEAN',
        ),
    ],
)
def test_multimet_masked_mean_retains_basin_when_one_product_missing(
    tmp_path: Path,
    get_config: Callable[[str], Config],
    hindcast_inputs: dict[str, list[str]] | list[list[str]],
    forecast_inputs: dict[str, list[str]] | list[list[str]],
    nan_method: str,
) -> None:
    """Missing one product in a basin must not drop it under masked_mean."""
    basins = ['basin_complete', 'basin_missing_products']
    expected_dates = 5
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    base_ds = _day_offset_dataset(basins, dates, lead_times)

    # Second hindcast product (cpc) and second forecast product (graphcast) are
    # completely NaN for basin_missing_products, while era5land and hres exist.
    cpc_vals = base_ds['era5land_2d'].to_numpy().copy()
    cpc_vals[1, :] = np.nan
    graphcast_vals = base_ds['hres_3d'].to_numpy().copy()
    graphcast_vals[1, :, :] = np.nan

    def _write_two_product_stores(store_root: Path, run_cfg: Config) -> None:
        _write_multimet_stores(store_root, run_cfg, base_ds, basins)
        xr.Dataset(
            {'cpc_precip': (('basin', 'date'), cpc_vals)},
            coords={'basin': basins, 'date': dates},
        ).to_zarr(store_root / 'dynamics' / 'CPC' / 'timeseries.zarr', mode='w')
        xr.Dataset(
            {'graphcast_3d': (('basin', 'date', 'lead_time'), graphcast_vals)},
            coords={'basin': basins, 'date': dates, 'lead_time': lead_times},
        ).to_zarr(
            store_root / 'dynamics' / 'GRAPHCAST' / 'timeseries.zarr', mode='w'
        )

    cfg = get_config('default')
    _write_two_product_stores(tmp_path / 'stores', cfg)

    common_updates = {
        'seq_length': 3,
        'lead_time': 2,
        'forecast_overlap': 3,
        'predict_last_n': 2,
        'timestep_counter': True,
        'hindcast_inputs': hindcast_inputs,
        'forecast_inputs': forecast_inputs,
        'train_start_date': ['01/01/2000'],
        'train_end_date': ['05/01/2000'],
        'model': 'mean_embedding_forecast_lstm',
        'hidden_size': 8,
        'head': 'regression',
        'output_activation': 'linear',
        'output_dropout': 0.0,
        'statics_embedding': {'type': 'fc', 'hiddens': [4]},
        'hindcast_embedding': {'type': 'fc', 'hiddens': [4]},
        'forecast_embedding': {'type': 'fc', 'hiddens': [4]},
    }
    cfg.update_config({**common_updates, 'nan_handling_method': nan_method})

    dataset = Multimet(cfg=cfg, is_train=True, period='train')
    assert len(dataset) == expected_dates * len(basins)

    loader = MultimetDataLoader(
        dataset,
        batch_size=len(dataset),
        shuffle=False,
        lazy_load=False,
        logging_level=logging.WARNING,
        collate_fn=dataset.collate_fn,
    )
    batch = next(iter(loader))
    assert set(batch['basin_index'].tolist()) == {0, 1}

    # Verify MeanEmbeddingForecastLSTM produces finite predictions and finite
    # gradients on a sample from basin_missing_products (containing NaN inputs).
    missing_mask = batch['basin_index'] == 1
    assert torch.isnan(batch['x_d_hindcast']['cpc_precip'][missing_mask]).all()
    assert torch.isnan(
        batch['x_d_forecast']['graphcast_3d'][missing_mask]
    ).all()

    torch.manual_seed(0)
    model = MeanEmbeddingForecastLSTM(cfg)
    loss_fn = MaskedMSELoss(cfg)
    predictions = model(batch)
    assert torch.isfinite(predictions['y_hat']).all()
    loss, _ = loss_fn(predictions, batch)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)

    # Contrast: under nan_handling_method=None, basin_missing_products drops.
    cfg_strict = get_config('default')
    _write_two_product_stores(tmp_path / 'stores_strict', cfg_strict)
    cfg_strict.update_config({**common_updates, 'nan_handling_method': None})
    dataset_strict = Multimet(cfg=cfg_strict, is_train=True, period='train')
    strict_loader = MultimetDataLoader(
        dataset_strict,
        batch_size=len(dataset_strict),
        shuffle=False,
        lazy_load=False,
        logging_level=logging.WARNING,
        collate_fn=dataset_strict.collate_fn,
    )
    strict_batch = next(iter(strict_loader))
    assert set(strict_batch['basin_index'].tolist()) == {0}
    assert len(dataset_strict) == expected_dates


@pytest.mark.unit
def test_multimet_rejects_empty_malformed_or_uppercase_flat_groups(
    get_config: Callable[[str], Config],
) -> None:
    """Validate group structure checks including case-insensitive methods."""
    cfg_upper = get_config('default')
    cfg_upper.update_config(
        {
            'hindcast_inputs': ['single_feature'],
            'forecast_inputs': [],
            'nan_handling_method': 'MASKED_MEAN',
        }
    )
    with pytest.raises(
        ValueError, match='Feature groups are required for MASKED_MEAN'
    ):
        Multimet(cfg=cfg_upper, is_train=True, period='train')

    cfg_empty_dict_group = get_config('default')
    cfg_empty_dict_group.update_config(
        {
            'hindcast_inputs': {'era5land': []},
            'forecast_inputs': [],
            'nan_handling_method': 'masked_mean',
        }
    )
    with pytest.raises(ValueError, match='must be a non-empty list'):
        Multimet(cfg=cfg_empty_dict_group, is_train=True, period='train')

    cfg_empty_list_group = get_config('default')
    cfg_empty_list_group.update_config(
        {
            'hindcast_inputs': [['era5land_2d'], []],
            'forecast_inputs': [],
            'nan_handling_method': 'masked_mean',
        }
    )
    with pytest.raises(ValueError, match='must be non-empty lists'):
        Multimet(cfg=cfg_empty_list_group, is_train=True, period='train')

    for bad_hindcast in ({'era5land': None}, {'era5land': 'era5land_2d'}):
        cfg_bad = get_config('default')
        cfg_bad.update_config(
            {
                'hindcast_inputs': bad_hindcast,
                'forecast_inputs': [],
                'nan_handling_method': 'masked_mean',
            }
        )
        with pytest.raises(ValueError, match='must be a non-empty list'):
            Multimet(cfg=cfg_bad, is_train=True, period='train')

    # Mixed grouped + flat inputs must fail for group-based NaN methods.
    for h_in, f_in in (
        ({'era5land': ['era5land_2d']}, ['hres_3d']),
        (['era5land_2d'], {'hres': ['hres_3d']}),
    ):
        cfg_mixed = get_config('default')
        cfg_mixed.update_config(
            {
                'hindcast_inputs': h_in,
                'forecast_inputs': f_in,
                'nan_handling_method': 'masked_mean',
            }
        )
        with pytest.raises(ValueError, match='Feature groups are required'):
            Multimet(cfg=cfg_mixed, is_train=True, period='train')

    # Invalid nan_handling_method fails eagerly before data loading.
    for bad_method in (123, True):
        cfg_bad_type = get_config('default')
        cfg_bad_type.update_config(
            {
                'hindcast_inputs': {'era5land': ['era5land_2d']},
                'forecast_inputs': [],
                'nan_handling_method': bad_method,
            }
        )
        with pytest.raises(TypeError, match='Unrecognized NaN-handling method'):
            Multimet(cfg=cfg_bad_type, is_train=True, period='train')

    for bad_forecast in ({'hres': []}, ['hres_3d', ['graphcast_3d']]):
        cfg_bad_f = get_config('default')
        cfg_bad_f.update_config(
            {
                'hindcast_inputs': {'era5land': ['era5land_2d']},
                'forecast_inputs': bad_forecast,
                'nan_handling_method': 'masked_mean',
            }
        )
        with pytest.raises(ValueError, match='forecast_inputs'):
            Multimet(cfg=cfg_bad_f, is_train=True, period='train')

    # Duplicate prefixes in nested lists collide in group_features_list and
    # must fail loudly instead of silently diverging from the model.
    cfg_dup_prefix = get_config('default')
    cfg_dup_prefix.update_config(
        {
            'hindcast_inputs': [['hres_t2m'], ['hres_tp'], ['cpc_precip']],
            'forecast_inputs': [],
            'nan_handling_method': 'masked_mean',
        }
    )
    with pytest.raises(ValueError, match='Duplicate product group prefix'):
        Multimet(cfg=cfg_dup_prefix, is_train=True, period='train')

    cfg_typo = get_config('default')
    cfg_typo.update_config(
        {
            'hindcast_inputs': {'era5land': ['era5land_2d']},
            'forecast_inputs': [],
            'nan_handling_method': 'masked-mean',
        }
    )
    with pytest.raises(ValueError, match='Unrecognized NaN-handling method'):
        Multimet(cfg=cfg_typo, is_train=True, period='train')


@pytest.mark.unit
def test_multimet_shared_group_horizon_prevents_nan_loss(
    tmp_path: Path,
    get_config: Callable[[str], Config],
) -> None:
    """Missing sole shared group drops unusable horizon samples cleanly."""
    basins = ['basin_complete', 'basin_missing_hres']
    expected_dates = 5
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    base_ds = _day_offset_dataset(basins, dates, lead_times)

    # Make hres_3d (the sole shared group in the asymmetric layout) all-NaN for
    # basin_missing_hres, while graphcast_3d (forecast-only) and era5land_2d
    # (hindcast-only) remain completely finite.
    graphcast_vals = base_ds['hres_3d'].to_numpy().copy()
    hres_vals = base_ds['hres_3d'].to_numpy().copy()
    hres_vals[1, :, :] = np.nan
    base_ds['hres_3d'] = (('basin', 'date', 'lead_time'), hres_vals)

    def _write_stores(store_root: Path, run_cfg: Config) -> None:
        _write_multimet_stores(store_root, run_cfg, base_ds, basins)
        xr.Dataset(
            {'graphcast_3d': (('basin', 'date', 'lead_time'), graphcast_vals)},
            coords={'basin': basins, 'date': dates, 'lead_time': lead_times},
        ).to_zarr(
            store_root / 'dynamics' / 'GRAPHCAST' / 'timeseries.zarr', mode='w'
        )

    base_updates = {
        'seq_length': 3,
        'lead_time': 2,
        'forecast_overlap': 3,
        'predict_last_n': 2,
        'timestep_counter': True,
        'train_start_date': ['01/01/2000'],
        'train_end_date': ['05/01/2000'],
        'model': 'mean_embedding_forecast_lstm',
        'nan_handling_method': 'masked_mean',
        'hidden_size': 8,
        'head': 'regression',
        'output_activation': 'linear',
        'output_dropout': 0.0,
        'statics_embedding': {'type': 'fc', 'hiddens': [4]},
        'hindcast_embedding': {'type': 'fc', 'hiddens': [4]},
        'forecast_embedding': {'type': 'fc', 'hiddens': [4]},
    }

    # Asymmetric layout (hres shared, graphcast forecast-only): basin 1 cannot
    # produce finite forecasts and must be excluded so batch loss stays finite.
    cfg_asym = get_config('default')
    _write_stores(tmp_path / 'asym', cfg_asym)
    cfg_asym.update_config(
        {
            **base_updates,
            'hindcast_inputs': {
                'era5land': ['era5land_2d'],
                'hres': ['hres_3d'],
            },
            'forecast_inputs': {
                'hres': ['hres_3d'],
                'graphcast': ['graphcast_3d'],
            },
        }
    )
    ds_asym = Multimet(cfg=cfg_asym, is_train=True, period='train')
    assert len(ds_asym) == expected_dates
    batch_asym = next(
        iter(
            MultimetDataLoader(
                ds_asym,
                batch_size=len(ds_asym),
                shuffle=False,
                lazy_load=False,
                logging_level=logging.WARNING,
                collate_fn=ds_asym.collate_fn,
            )
        )
    )
    assert set(batch_asym['basin_index'].tolist()) == {0}
    torch.manual_seed(0)
    model_asym = MeanEmbeddingForecastLSTM(cfg_asym)
    preds_asym = model_asym(batch_asym)
    assert torch.isfinite(preds_asym['y_hat']).all()
    loss_asym, _ = MaskedMSELoss(cfg_asym)(preds_asym, batch_asym)
    assert torch.isfinite(loss_asym)
    loss_asym.backward()
    asym_grads = [p.grad for p in model_asym.parameters() if p.grad is not None]
    assert asym_grads
    assert all(torch.isfinite(grad).all() for grad in asym_grads)

    # Symmetric FloodHub layout (both hres and graphcast shared): missing hres
    # still leaves graphcast valid across the horizon, so both basins stay.
    cfg_sym = get_config('default')
    _write_stores(tmp_path / 'sym', cfg_sym)
    cfg_sym.update_config(
        {
            **base_updates,
            'hindcast_inputs': {
                'era5land': ['era5land_2d'],
                'hres': ['hres_3d'],
                'graphcast': ['graphcast_3d'],
            },
            'forecast_inputs': {
                'hres': ['hres_3d'],
                'graphcast': ['graphcast_3d'],
            },
        }
    )
    ds_sym = Multimet(cfg=cfg_sym, is_train=True, period='train')
    assert len(ds_sym) == expected_dates * len(basins)
    batch_sym = next(
        iter(
            MultimetDataLoader(
                ds_sym,
                batch_size=len(ds_sym),
                shuffle=False,
                lazy_load=False,
                logging_level=logging.WARNING,
                collate_fn=ds_sym.collate_fn,
            )
        )
    )
    assert set(batch_sym['basin_index'].tolist()) == {0, 1}
    torch.manual_seed(0)
    model_sym = MeanEmbeddingForecastLSTM(cfg_sym)
    preds_sym = model_sym(batch_sym)
    assert torch.isfinite(preds_sym['y_hat']).all()
    loss_sym, _ = MaskedMSELoss(cfg_sym)(preds_sym, batch_sym)
    assert torch.isfinite(loss_sym)
    loss_sym.backward()
    sym_grads = [p.grad for p in model_sym.parameters() if p.grad is not None]
    assert sym_grads
    assert all(torch.isfinite(grad).all() for grad in sym_grads)


@pytest.mark.unit
def test_multimet_multiband_partial_nan_union_mapping_and_modes(
    tmp_path: Path,
    get_config: Callable[[str], Config],
) -> None:
    """Exercise 2-band partial NaNs, union_mapping, attention, and lazy_load."""
    basins = ['basin_complete', 'basin_partial_hres']
    expected_dates = 5
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    base_ds = _day_offset_dataset(basins, dates, lead_times)

    era5_temp = base_ds['era5land_2d'].to_numpy().copy()
    hres_b1 = base_ds['hres_3d'].to_numpy().copy()
    hres_b2 = base_ds['hres_3d'].to_numpy().copy()
    # Basin 1 has a partial-band NaN in 2-band hres (b1 valid, b2 NaN).
    hres_b2[1, :, :] = np.nan
    gc_b1 = base_ds['hres_3d'].to_numpy().copy()
    gc_b2 = base_ds['hres_3d'].to_numpy().copy()

    def _write_multiband_stores(store_root: Path, run_cfg: Config) -> None:
        _write_multimet_stores(store_root, run_cfg, base_ds, basins)
        xr.Dataset(
            {
                'era5land_2d': (('basin', 'date'), era5_temp),
                'era5land_temp': (('basin', 'date'), era5_temp),
            },
            coords={'basin': basins, 'date': dates},
        ).to_zarr(
            store_root / 'dynamics' / 'ERA5_LAND' / 'timeseries.zarr', mode='w'
        )
        xr.Dataset(
            {
                'hres_b1': (('basin', 'date', 'lead_time'), hres_b1),
                'hres_b2': (('basin', 'date', 'lead_time'), hres_b2),
            },
            coords={'basin': basins, 'date': dates, 'lead_time': lead_times},
        ).to_zarr(
            store_root / 'dynamics' / 'HRES' / 'timeseries.zarr', mode='w'
        )
        xr.Dataset(
            {
                'graphcast_b1': (('basin', 'date', 'lead_time'), gc_b1),
                'graphcast_b2': (('basin', 'date', 'lead_time'), gc_b2),
            },
            coords={'basin': basins, 'date': dates, 'lead_time': lead_times},
        ).to_zarr(
            store_root / 'dynamics' / 'GRAPHCAST' / 'timeseries.zarr', mode='w'
        )

    base_updates = {
        'seq_length': 3,
        'lead_time': 2,
        'forecast_overlap': 3,
        'predict_last_n': 2,
        'timestep_counter': True,
        'train_start_date': ['01/01/2000'],
        'train_end_date': ['05/01/2000'],
        'model': 'mean_embedding_forecast_lstm',
        'hidden_size': 8,
        'head': 'regression',
        'output_activation': 'linear',
        'output_dropout': 0.0,
        'statics_embedding': {'type': 'fc', 'hiddens': [4]},
        'hindcast_embedding': {'type': 'fc', 'hiddens': [4]},
        'forecast_embedding': {'type': 'fc', 'hiddens': [4]},
    }

    # 1) Single 2-band product group with partial-band NaN MUST drop basin 1
    # (proving Multimet enforces ALL-within-group, not ANY-feature).
    cfg_sole = get_config('default')
    _write_multiband_stores(tmp_path / 'sole_group', cfg_sole)
    cfg_sole.update_config(
        {
            **base_updates,
            'hindcast_inputs': {'hres': ['hres_b1', 'hres_b2']},
            'forecast_inputs': {'hres': ['hres_b1', 'hres_b2']},
            'nan_handling_method': 'masked_mean',
        }
    )
    ds_sole = Multimet(cfg=cfg_sole, is_train=True, period='train')
    assert len(ds_sole) == expected_dates

    # 2) Two 2-band product groups with lazy_load=True + attention: complete
    # graphcast retains basin 1 with finite predictions and gradients.
    cfg_two = get_config('default')
    _write_multiband_stores(tmp_path / 'two_groups_lazy', cfg_two)
    cfg_two.update_config(
        {
            **base_updates,
            'hindcast_inputs': {
                'hres': ['hres_b1', 'hres_b2'],
                'graphcast': ['graphcast_b1', 'graphcast_b2'],
            },
            'forecast_inputs': {
                'hres': ['hres_b1', 'hres_b2'],
                'graphcast': ['graphcast_b1', 'graphcast_b2'],
            },
            'nan_handling_method': 'attention',
            'lazy_load': True,
        }
    )
    ds_two = Multimet(cfg=cfg_two, is_train=True, period='train')
    assert len(ds_two) == expected_dates * len(basins)
    batch_two = next(
        iter(
            MultimetDataLoader(
                ds_two,
                batch_size=len(ds_two),
                shuffle=False,
                lazy_load=True,
                logging_level=logging.WARNING,
                collate_fn=ds_two.collate_fn,
            )
        )
    )
    assert set(batch_two['basin_index'].tolist()) == {0, 1}
    torch.manual_seed(0)
    model_two = MeanEmbeddingForecastLSTM(cfg_two)
    preds_two = model_two(batch_two)
    assert torch.isfinite(preds_two['y_hat']).all()
    loss_two, _ = MaskedMSELoss(cfg_two)(preds_two, batch_two)
    assert torch.isfinite(loss_two)
    loss_two.backward()
    two_grads = [p.grad for p in model_two.parameters() if p.grad is not None]
    assert two_grads
    assert all(torch.isfinite(grad).all() for grad in two_grads)

    # 3) union_mapping + masked_mean: filling hres_b2 from era5land_temp
    # recovers basin 1 even when hres is the sole configured product group.
    cfg_union = get_config('default')
    _write_multiband_stores(tmp_path / 'union_masked_mean', cfg_union)
    cfg_union.update_config(
        {
            **base_updates,
            'hindcast_inputs': {'hres': ['hres_b1', 'hres_b2']},
            'forecast_inputs': {'hres': ['hres_b1', 'hres_b2']},
            'union_mapping': {'hres_b2': 'era5land_temp'},
            'nan_handling_method': 'masked_mean',
        }
    )
    ds_union = Multimet(cfg=cfg_union, is_train=True, period='train')
    assert len(ds_union) == expected_dates * len(basins)


@pytest.mark.unit
def test_model_nan_handling_compatibility_guards(
    tmp_path: Path,
    get_config: Callable[[str], Config],
) -> None:
    """Trainer and tester reject unsupported model + nan_handling_method."""
    validate_model_nan_handling(MeanEmbeddingForecastLSTM, 'masked_mean')
    validate_model_nan_handling(MeanEmbeddingForecastLSTM, 'attention')
    validate_model_nan_handling(HandoffForecastLSTM, None)
    validate_model_nan_handling(HandoffForecastLSTM, 'none')

    with pytest.raises(ValueError, match='HandoffForecastLSTM'):
        validate_model_nan_handling(HandoffForecastLSTM, 'masked_mean')
    with pytest.raises(ValueError, match='MeanEmbeddingForecastLSTM'):
        validate_model_nan_handling(MeanEmbeddingForecastLSTM, 'unioning')

    # BaseTrainer.initialize_training fails before loading datasets.
    cfg_handoff = get_config('default')
    cfg_handoff.train_basin_file.write_text('basin_01\n')
    cfg_handoff.update_config(
        {
            'model': 'handoff_forecast_lstm',
            'nan_handling_method': 'masked_mean',
            'run_dir': tmp_path / 'handoff_train',
        }
    )
    trainer = BaseTrainer(cfg_handoff)
    with pytest.raises(ValueError, match='HandoffForecastLSTM'):
        trainer.initialize_training()

    # BaseTester.__init__ also rejects unsupported model + nan_handling_method.
    eval_dir = tmp_path / 'handoff_eval'
    eval_dir.mkdir(parents=True, exist_ok=True)
    cfg_eval = get_config('default')
    cfg_eval.update_config(
        {
            'model': 'handoff_forecast_lstm',
            'nan_handling_method': 'masked_mean',
            'run_dir': eval_dir,
        }
    )
    with pytest.raises(ValueError, match='HandoffForecastLSTM'):
        RegressionTester(cfg_eval, run_dir=eval_dir, period='test')


@pytest.mark.unit
@pytest.mark.parametrize('lazy_load', [False, True])
def test_multimet_hindcast_only_masked_mean_and_lazy_load(
    tmp_path: Path,
    get_config: Callable[[str], Config],
    *,
    lazy_load: bool,
) -> None:
    """Hindcast-only (forecast_inputs=[]) works under masked_mean and lazy."""
    basins = ['basin_complete', 'basin_missing_cpc']
    expected_dates = 5
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    base_ds = _day_offset_dataset(basins, dates, lead_times)
    cpc_vals = base_ds['era5land_2d'].to_numpy().copy()
    cpc_vals[1, :] = np.nan

    cfg = get_config('default')
    store_root = tmp_path / f'hindcast_only_{lazy_load}'
    _write_multimet_stores(store_root, cfg, base_ds, basins)
    xr.Dataset(
        {'cpc_precip': (('basin', 'date'), cpc_vals)},
        coords={'basin': basins, 'date': dates},
    ).to_zarr(store_root / 'dynamics' / 'CPC' / 'timeseries.zarr', mode='w')

    cfg.update_config(
        {
            'seq_length': 3,
            'lead_time': 0,
            'forecast_overlap': 0,
            'predict_last_n': 1,
            'hindcast_inputs': {
                'era5land': ['era5land_2d'],
                'cpc': ['cpc_precip'],
            },
            'forecast_inputs': [],
            'nan_handling_method': 'masked_mean',
            'lazy_load': lazy_load,
            'train_start_date': ['01/01/2000'],
            'train_end_date': ['05/01/2000'],
        }
    )
    dataset = Multimet(cfg=cfg, is_train=True, period='train')
    assert len(dataset) == expected_dates * len(basins)
    batch = next(
        iter(
            MultimetDataLoader(
                dataset,
                batch_size=len(dataset),
                shuffle=False,
                lazy_load=lazy_load,
                logging_level=logging.WARNING,
                collate_fn=dataset.collate_fn,
            )
        )
    )
    assert set(batch['basin_index'].tolist()) == {0, 1}


@pytest.mark.unit
@pytest.mark.parametrize(
    'config_relpath',
    [
        'example-configs/floodhub-settings-config.yml',
        'example-configs/camels-multimet-mean-embedding-forecast-lstm-config.yml',
        'example-configs/camels-multimet-mean-embedding-forecast-lstm-assimilation-config.yml',
        'tutorial/configs/train-config.yml',
    ],
)
def test_mean_embedding_example_configs_enable_masked_mean(
    config_relpath: str,
) -> None:
    """FloodHub / MeanEmbedding example configs use masked_mean with groups."""
    repo_root = Path(__file__).resolve().parents[3]
    cfg = Config(repo_root / config_relpath)
    assert cfg.model == 'mean_embedding_forecast_lstm'
    assert cfg.nan_handling_method == 'masked_mean'
    assert isinstance(cfg.hindcast_inputs, dict)
    assert isinstance(cfg.forecast_inputs, dict)


def _make_multimet_cfg(
    tmp_path: Path,
    get_config,
    *,
    basins: list[str] | None = None,
    basin_chunk: int | None = None,
    **overrides: object,
) -> Config:
    basins = basins or ['basin_01', 'basin_02']
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    ds = _day_offset_dataset(basins, dates, lead_times)
    cfg = get_config('default')
    _write_multimet_stores(
        tmp_path / 'stores', cfg, ds, basins, basin_chunk=basin_chunk
    )
    cfg.update_config(
        {
            'seq_length': 3,
            'lead_time': 2,
            'forecast_overlap': 0,
            'predict_last_n': 2,
            'hindcast_inputs': ['era5land_2d'],
            'forecast_inputs': ['hres_3d'],
            'train_start_date': ['01/01/2000'],
            'train_end_date': ['02/01/2000'],
            **overrides,
        }
    )
    return cfg


def _single_batch(dataset: Multimet, *, lazy_load: bool) -> dict:
    loader = MultimetDataLoader(
        dataset,
        lazy_load=lazy_load,
        logging_level=dataset._cfg.logging_level,  # noqa: SLF001
        batch_size=len(dataset),
        shuffle=False,
        num_workers=0,
        collate_fn=dataset.collate_fn,
    )
    (batch,) = list(loader)
    return batch


@pytest.mark.unit
def test_single_store_dynamics_detection_and_strict_validation(
    tmp_path: Path,
    get_config,
):
    """Single-store dynamics detection requires no sibling subdirs and strict features."""
    basins = ['basin_01', 'basin_02']
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    ds = _day_offset_dataset(basins, dates, lead_times)

    statics_dir = tmp_path / 'statics'
    targets_dir = tmp_path / 'targets'
    dynamics_dir = tmp_path / 'single_dynamics'
    ds[['static_f1']].to_zarr(statics_dir / 'attributes.zarr', mode='w')
    ds[['target_v1']].to_zarr(targets_dir / 'streamflow.zarr', mode='w')
    ds[['era5land_2d', 'hres_3d']].to_zarr(
        dynamics_dir / 'timeseries.zarr', mode='w'
    )

    assert (
        _find_single_dynamics_zarr_path(dynamics_dir)
        == dynamics_dir / 'timeseries.zarr'
    )

    cfg = get_config('single_store')
    cfg.train_basin_file.write_text('\n'.join(basins) + '\n')
    cfg.update_config(
        {
            'statics_data_dir': statics_dir,
            'targets_data_dir': targets_dir,
            'dynamics_data_dir': dynamics_dir,
            'seq_length': 3,
            'lead_time': 2,
            'forecast_overlap': 0,
            'predict_last_n': 1,
            'hindcast_inputs': ['era5land_2d'],
            'forecast_inputs': ['hres_3d'],
            'train_start_date': ['01/01/2000'],
            'train_end_date': ['02/01/2000'],
        }
    )

    dataset = Multimet(cfg=cfg, is_train=True, period='train')
    assert len(dataset) == 4

    for override, match in [
        (
            {'hindcast_inputs': ['completely_missing_hindcast']},
            r'Requested hindcast features.*completely_missing_hindcast.*not found',
        ),
        (
            {'forecast_inputs': ['completely_missing_forecast']},
            r'Requested forecast features.*completely_missing_forecast.*not found',
        ),
    ]:
        cfg_missing = Config({**cfg.as_dict(), **override})
        with pytest.raises(ValueError, match=match):
            Multimet(cfg=cfg_missing, is_train=True, period='train')

    (dynamics_dir / 'ERA5_LAND').mkdir(parents=True)
    assert _find_single_dynamics_zarr_path(dynamics_dir) is None

    with pytest.raises(
        FileNotFoundError, match='Dynamics Zarr store not found'
    ):
        _find_single_dynamics_zarr_path(tmp_path / 'missing_store.zarr')
    with pytest.raises(
        FileNotFoundError, match='Dynamics data path not found'
    ):
        _find_single_dynamics_zarr_path(tmp_path / 'missing_dynamics_dir')

    multi_dyn_dir = tmp_path / 'multi_dynamics'
    multi_dyn_dir.mkdir()
    with pytest.raises(
        FileNotFoundError,
        match=r"No Zarr store or NetCDF directory found for product 'CPC'",
    ):
        _find_product_zarr_path(multi_dyn_dir, 'CPC')


@pytest.mark.unit
def test_multimet_basin_index_consistent_int64_across_128_boundary(
    tmp_path: Path,
    get_config,
) -> None:
    """Multimet emits fixed int64 basin_index across the 128-basin boundary."""
    num_basins = 130
    basins = [f'basin_{idx:03d}' for idx in range(num_basins)]
    cfg = _make_multimet_cfg(
        tmp_path, get_config, basins=basins, forecast_overlap=1
    )

    dataset = Multimet(cfg=cfg, is_train=True, period='train')
    assert len(dataset) == num_basins * 2

    for sample_idx, expected_basin_idx in [
        (0, 0),
        (254, 127),
        (256, 128),
        (258, 129),
    ]:
        sample = dataset[sample_idx]
        assert sample['basin_index'].dtype == np.int64
        assert int(sample['basin_index']) == expected_basin_idx

    batch = _single_batch(dataset, lazy_load=True)
    assert batch['basin_index'].dtype == torch.int64
    assert batch['basin_index'].tolist() == [
        idx for idx in range(num_basins) for _ in range(2)
    ]


@pytest.mark.unit
@pytest.mark.parametrize('forecast_overlap', [0, 3])
def test_multimet_fast_get_batch_handles_seq_length_zero_hot_start(
    tmp_path: Path, get_config, forecast_overlap: int
) -> None:
    """Vectorized eager get_batch supports seq_length=0 with and without overlap."""
    cfg = _make_multimet_cfg(
        tmp_path,
        get_config,
        seq_length=0,
        forecast_overlap=forecast_overlap,
        lazy_load=False,
    )
    eager = Multimet(cfg=cfg, is_train=True, period='train')
    lazy = Multimet(
        cfg=Config({**cfg.as_dict(), 'lazy_load': True}),
        is_train=True,
        period='train',
    )
    batch = _single_batch(eager, lazy_load=False)
    lazy_batch = _single_batch(lazy, lazy_load=True)

    assert batch['x_d_hindcast']['era5land_2d'].shape == (len(eager), 0, 1)
    assert batch['x_d_forecast']['hres_3d'].shape == (
        len(eager),
        2 + forecast_overlap,
        1,
    )
    assert batch['y'].shape == lazy_batch['y'].shape == (len(eager), 2, 1)
    assert batch['date'].shape == lazy_batch['date'].shape == (len(eager), 2)
    assert np.array_equal(batch['date'], lazy_batch['date'])
    assert torch.allclose(batch['y'], lazy_batch['y'], equal_nan=True)
    assert torch.equal(
        batch['x_d_forecast']['hres_3d'], lazy_batch['x_d_forecast']['hres_3d']
    )
    assert torch.equal(batch['x_s'], lazy_batch['x_s'])
    assert torch.equal(batch['basin_index'], lazy_batch['basin_index'])


@pytest.mark.unit
@pytest.mark.parametrize('lazy', [True, False])
def test_multimet_integer_zarr_statics_cast_to_float32_and_stay_lazy(
    tmp_path: Path, get_config, *, lazy: bool
) -> None:
    """Integer Zarr global and local statics stay float32 (never Double) and lazy."""
    basins = ['basin_01', 'basin_02']
    cfg = _make_multimet_cfg(tmp_path, get_config, basins=basins, seq_length=2)
    int_attr_path = tmp_path / 'int_attrs.zarr'
    xr.Dataset(
        {
            'int_global': (('basin',), np.array([50000, 60000], dtype=np.int32)),
            'int_local': (('basin',), np.array([10, 20], dtype=np.int64)),
        },
        coords={'basin': basins},
    ).to_zarr(int_attr_path, mode='w')

    cfg_local = Config(
        {
            **cfg.as_dict(),
            'run_dir': tmp_path / f'int_run_{lazy}',
            'statics_data_dir': [cfg.statics_data_dir, int_attr_path],
            'static_attributes': ['static_f1', 'int_global'],
            'local_static_attributes': {'local_int': ['int_local']},
            'lazy_load': lazy,
        }
    )
    cfg_local.run_dir.mkdir(parents=True, exist_ok=True)
    ds_local = Multimet(cfg=cfg_local, is_train=True, period='train')
    assert ds_local[0]['x_s'].dtype == np.float32
    assert ds_local[0]['x_s_local']['int_local'].dtype == np.float32
    if lazy:
        assert isinstance(ds_local[0]['x_s_local']['int_local'], da.Array)
    else:
        batch = ds_local.get_batch([0])
        assert batch['x_s'].dtype == torch.float32
        assert batch['x_s_local']['int_local'].dtype == torch.float32


@pytest.mark.unit
def test_local_zarr_reopen_not_stale_and_shared_netcdf_stays_lazy(
    tmp_path: Path, get_config
) -> None:
    """Local Zarr rewrites reflect immediately and shared hindcast/forecast NC stays lazy."""
    zarr_path = tmp_path / 'rewritable.zarr'
    xr.Dataset(
        {'v1': (('basin',), np.array([1.0], dtype=np.float32))},
        coords={'basin': ['b1']},
    ).to_zarr(zarr_path, mode='w')
    assert 'v1' in _open_zarr(zarr_path).data_vars

    xr.Dataset(
        {'v2': (('basin',), np.array([2.0], dtype=np.float32))},
        coords={'basin': ['b1']},
    ).to_zarr(zarr_path, mode='w')
    reopened = _open_zarr(zarr_path)
    assert 'v2' in reopened.data_vars and 'v1' not in reopened.data_vars

    # Shared hindcast+forecast NetCDF product opens once so xr.merge stays lazy.
    basins = ['basin_01', 'basin_02']
    dates = pd.date_range('1999-12-25', '2000-01-10', freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    ds = _day_offset_dataset(basins, dates, lead_times)
    nc_dyn = tmp_path / 'nc_dyn'
    (nc_dyn / 'HRES').mkdir(parents=True)
    ds[['hres_3d']].to_netcdf(nc_dyn / 'HRES' / 'all.nc')

    cfg = _make_multimet_cfg(
        tmp_path,
        get_config,
        basins=basins,
        dynamics_data_dir=nc_dyn,
        hindcast_inputs=['hres_3d'],
        forecast_inputs=['hres_3d'],
        lazy_load=True,
    )
    with patch(
        'openhydronet.model.datasetzoo.multimet.load_netcdf_timeseries',
        wraps=load_netcdf_timeseries,
    ) as spy_load:
        ds_nc = Multimet(cfg=cfg, is_train=True, period='train')
    assert spy_load.call_count == 1
    assert isinstance(ds_nc._dataset['hres_3d'].data, da.Array)  # noqa: SLF001


@pytest.mark.unit
def test_rechunk_keeps_finest_basin_chunks() -> None:
    """`rechunk` never merges the `basin` chunks of a merged dataset."""
    basins = [f'basin_{idx:02d}' for idx in range(1, 6)]
    dates = pd.date_range('2000-01-01', periods=20, freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]
    ds = _day_offset_dataset(basins, dates, lead_times)
    statics = ds[['static_f1']].chunk({'basin': -1})
    dynamics = ds[['hres_3d']].chunk({'basin': 2})
    # Targets cover fewer dates than the dynamics to exercise the outer join.
    targets = ds[['target_v1']].isel(date=slice(5, None)).chunk({'basin': 2})
    legacy_numpy = ds[['era5land_2d']]
    assert legacy_numpy['era5land_2d'].chunks is None

    merged = xr.merge([statics, dynamics, targets, legacy_numpy], join='outer')
    rechunked = rechunk(merged)

    assert dict(rechunked.chunksizes) == {
        'basin': (2, 2, 1),
        'date': (20,),
        'lead_time': (2,),
    }
    for name in ['static_f1', 'hres_3d', 'target_v1', 'era5land_2d']:
        assert rechunked[name].chunksizes['basin'] == (2, 2, 1), name
    xr.testing.assert_identical(rechunked.compute(), merged.compute())

    # _finest_chunks must not collapse per-basin (chunk=1) or eager multi-dim
    # variables into a 1D static mega-chunk.
    for dyn_arr in (
        da.ones((4, 10), chunks=(1, 10), dtype=np.float32),
        np.ones((4, 10), dtype=np.float32),
    ):
        chunked_ds = xr.Dataset(
            {
                'dyn': (('basin', 'date'), dyn_arr),
                'stat': (
                    ('basin',),
                    da.ones((4,), chunks=(4,), dtype=np.float32),
                ),
            }
        )
        assert _finest_chunks(chunked_ds, 'basin') is None


class _CountZarrChunkReads(Callback):
    """Dask callback counting executed on-disk Zarr chunk reads."""

    def __init__(self) -> None:
        super().__init__()
        self.num_reads = 0

    def _pretask(
        self, key: Hashable, _dsk: Mapping, _state: dict
    ) -> None:
        if isinstance(key, tuple) and str(key[0]).startswith('open_dataset-'):
            self.num_reads += 1


def _num_zarr_chunk_reads(sample: dict) -> int:
    """Count the on-disk Zarr chunk reads executed to compute `sample`."""
    counter = _CountZarrChunkReads()
    with (
        dask.config.set(
            scheduler='sync', **{'optimization.fuse.active': False}
        ),
        counter,
    ):
        dask.compute(sample)
    return counter.num_reads


@pytest.mark.unit
def test_multimet_lazy_load_keeps_on_disk_basin_chunks(
    tmp_path: Path,
    get_config,
) -> None:
    """Lazy samples only read the on-disk `basin` chunk of their own basin."""
    basins = [f'basin_{idx:02d}' for idx in range(1, 6)]
    cfg = _make_multimet_cfg(
        tmp_path,
        get_config,
        basins=basins,
        basin_chunk=2,
        predict_last_n=1,
        hindcast_inputs=['era5land_2d', 'hres_3d'],
        forecast_inputs=['hres_3d'],
        loss='NSE',
        lazy_load=True,
    )

    dynamics = _open_zarr(cfg.dynamics_data_dir / 'HRES' / 'timeseries.zarr')
    assert dynamics['hres_3d'].chunksizes['basin'] == (2, 2, 1)
    targets = load_caravan_timeseries(
        cfg.targets_data_dir, basins=basins, target_features=['target_v1']
    )
    assert targets['target_v1'].chunksizes['basin'] == (2, 2, 1)
    statics = load_caravan_attributes(
        cfg.statics_data_dir, basins=basins, features=['static_f1']
    )
    assert statics['static_f1'].chunksizes['basin'] == (5,)

    lazy = Multimet(cfg=cfg, is_train=True, period='train')
    assert len(lazy) == len(basins) * 2
    assert lazy._dataset.chunksizes['basin'] == (2, 2, 1)
    assert lazy._per_basin_target_stds is not None
    assert lazy._per_basin_target_stds.chunks == {}
    variables = ['static_f1', 'era5land_2d', 'hres_3d', 'target_v1']
    for name in variables:
        assert lazy._dataset[name].chunksizes['basin'] == (2, 2, 1), name

    sample = lazy[len(lazy) - 1]
    assert int(sample['basin_index']) == len(basins) - 1
    assert _num_zarr_chunk_reads(sample) == len(variables)

    eager = Multimet(
        cfg=Config({**cfg.as_dict(), 'lazy_load': False}),
        is_train=True,
        period='train',
    )
    lazy_batch = _single_batch(lazy, lazy_load=True)
    eager_batch = _single_batch(eager, lazy_load=False)
    assert lazy_batch.keys() == eager_batch.keys()
    np.testing.assert_array_equal(lazy_batch['date'], eager_batch['date'])
    assert torch.equal(lazy_batch['basin_index'], eager_batch['basin_index'])
    assert torch.equal(lazy_batch['x_s'], eager_batch['x_s'])
    assert torch.equal(lazy_batch['y'], eager_batch['y'])
    assert torch.equal(
        lazy_batch['per_basin_target_stds'],
        eager_batch['per_basin_target_stds'],
    )
    for group in ['x_d_hindcast', 'x_d_forecast']:
        assert lazy_batch[group].keys() == eager_batch[group].keys()
        for name, values in lazy_batch[group].items():
            assert torch.equal(values, eager_batch[group][name]), (group, name)
    assert not torch.isnan(lazy_batch['y']).any()


@pytest.mark.unit
def test_dataset_close_callbacks_and_union_mapping_and_gcs_errors(
    tmp_path: Path, get_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Propagate xarray _close callbacks, filter union_mapping, & keep GCS errs."""
    cfg = _make_multimet_cfg(tmp_path, get_config, seq_length=2)

    # 1. Propagate _close callbacks for _open_zarr and caravan loaders.
    for loader, call in (
        (xr, lambda: _open_zarr(cfg.dynamics_data_dir / 'HRES' / 'timeseries.zarr')),
        (
            xr,
            lambda: load_caravan_attributes(
                cfg.statics_data_dir, basins=['basin_01'], features=['static_f1']
            ),
        ),
        (
            xr,
            lambda: load_caravan_timeseries(
                cfg.targets_data_dir,
                basins=['basin_01'],
                target_features=['target_v1'],
            ),
        ),
    ):
        closed: list[bool] = []
        orig_open = loader.open_zarr

        def _wrapped_open(*args, _orig=orig_open, _closed=closed, **kwargs):
            raw = _orig(*args, **kwargs)
            orig_close = raw._close

            def _track() -> None:
                _closed.append(True)
                if orig_close is not None:
                    orig_close()

            raw.set_close(_track)
            return raw

        monkeypatch.setattr(loader, 'open_zarr', _wrapped_open)
        ds = call()
        assert closed == []
        ds.close()
        assert closed == [True]
        monkeypatch.undo()

    # 2. _active_union_sources skips keys not in hindcast | forecast features.
    cfg_u = Config(
        {
            **cfg.as_dict(),
            'union_mapping': {'unconfigured_feat': 'nonexistent_product_var'},
        }
    )
    ds_u = Multimet(cfg=cfg_u, is_train=True, period='train')
    assert ds_u._active_union_sources() == []

    # 3. GCS fallback preserves PermissionError, TimeoutError, and ValueError.
    empty_dir = tmp_path / 'empty'
    empty_dir.mkdir()
    for exc_cls in (PermissionError, TimeoutError, ValueError):
        monkeypatch.setattr(
            ds_u,
            '_open_zarr_cached',
            lambda _p, _cls=exc_cls: (_ for _ in ()).throw(_cls('boom')),
        )
        ds_u._dynamics_data_path = [empty_dir, 'gs://bucket/dyn']
        with pytest.raises(exc_cls, match='boom'):
            ds_u._load_product_dynamics(
                kind='hindcast',
                product='MISSING_PROD',
                bands=['missing_prod_x'],
                require_lead_time=False,
                raw_paths=[empty_dir, 'gs://bucket/dyn'],
                local_roots=[empty_dir],
            )

    # 4. Zarr v3 GroupNotFoundError subclasses (ValueError, FileNotFoundError)
    #    and must still be wrapped with the local_roots + GCS URI diagnostic.
    class _DualNotFoundError(ValueError, FileNotFoundError):
        pass

    for exc_obj in (
        _DualNotFoundError('missing'),
        zarr.errors.GroupNotFoundError('missing'),
    ):
        monkeypatch.setattr(
            ds_u,
            '_open_zarr_cached',
            lambda _p, _err=exc_obj: (_ for _ in ()).throw(_err),
        )
        with pytest.raises(FileNotFoundError, match='gs://bucket/dyn') as ei:
            ds_u._load_product_dynamics(  # noqa: SLF001
                kind='hindcast',
                product='MISSING_PROD',
                bands=['missing_prod_x'],
                require_lead_time=False,
                raw_paths=[empty_dir, 'gs://bucket/dyn'],
                local_roots=[empty_dir],
            )
        assert str(empty_dir) in str(ei.value)


@pytest.mark.unit
def test_slice_dataset_to_date_bounds_edge_cases() -> None:
    """Slice lazily across ordering, NaT, units, timezones, and empty ranges."""
    dates = pd.date_range('2020-01-01', periods=6, freq='D')
    vals = np.arange(6, dtype=np.float32)
    ds_inc = xr.Dataset({'v': (('date',), vals)}, coords={'date': dates})
    lo, hi = pd.Timestamp('2020-01-02'), pd.Timestamp('2020-01-04')

    # Increasing: partial, full identity, non-overlapping, reversed bounds.
    np.testing.assert_array_equal(
        _slice_dataset_to_date_bounds(ds_inc, lo, hi)['v'].values, [1, 2, 3]
    )
    assert _slice_dataset_to_date_bounds(ds_inc, dates[0], dates[-1]) is ds_inc
    assert (
        _slice_dataset_to_date_bounds(
            ds_inc, pd.Timestamp('2021-01-01'), pd.Timestamp('2021-01-05')
        ).sizes['date']
        == 0
    )
    assert _slice_dataset_to_date_bounds(ds_inc, hi, lo).sizes['date'] == 0
    assert _slice_dataset_to_date_bounds(ds_inc, pd.NaT, hi) is ds_inc

    # Decreasing (with duplicate) and out-of-range.
    dec_dates = pd.DatetimeIndex(
        [
            '2020-01-05',
            '2020-01-04',
            '2020-01-04',
            '2020-01-03',
            '2020-01-02',
            '2020-01-01',
        ]
    )
    ds_dec = xr.Dataset({'v': (('date',), vals)}, coords={'date': dec_dates})
    np.testing.assert_array_equal(
        _slice_dataset_to_date_bounds(ds_dec, lo, hi)['v'].values, [1, 2, 3, 4]
    )
    assert _slice_dataset_to_date_bounds(ds_dec, dates[0], dates[-1]) is ds_dec
    assert (
        _slice_dataset_to_date_bounds(
            ds_dec, pd.Timestamp('2019-01-01'), pd.Timestamp('2019-01-02')
        ).sizes['date']
        == 0
    )

    # Unsorted and NaT-containing coordinates.
    unsorted = pd.DatetimeIndex(
        ['2020-01-04', '2020-01-01', '2020-01-03', '2020-01-06']
    )
    ds_uns = xr.Dataset(
        {'v': (('date',), np.arange(4, dtype=np.float32))},
        coords={'date': unsorted},
    )
    np.testing.assert_array_equal(
        _slice_dataset_to_date_bounds(ds_uns, lo, hi)['v'].values, [0, 2]
    )
    with_nat = pd.DatetimeIndex(
        ['2020-01-01', pd.NaT, '2020-01-03', '2020-01-06']
    )
    ds_nat = xr.Dataset(
        {'v': (('date',), np.arange(4, dtype=np.float32))},
        coords={'date': with_nat},
    )
    np.testing.assert_array_equal(
        _slice_dataset_to_date_bounds(ds_nat, lo, hi)['v'].values, [2]
    )

    # Second-precision datetime index with nanosecond Timestamp bounds.
    dates_s = pd.date_range('2020-01-01', periods=6, freq='D').as_unit('s')
    ds_s = xr.Dataset({'v': (('date',), vals)}, coords={'date': dates_s})
    np.testing.assert_array_equal(
        _slice_dataset_to_date_bounds(
            ds_s, lo.as_unit('ns'), hi.as_unit('ns')
        )['v'].values,
        [1, 2, 3],
    )

    # Timezone alignment: aware index with naive/other-tz, naive with aware.
    ds_utc = xr.Dataset(
        {'v': (('date',), vals)}, coords={'date': dates.tz_localize('UTC')}
    )
    np.testing.assert_array_equal(
        _slice_dataset_to_date_bounds(ds_utc, lo, hi)['v'].values, [1, 2, 3]
    )
    np.testing.assert_array_equal(
        _slice_dataset_to_date_bounds(
            ds_utc,
            lo.tz_localize('UTC').tz_convert('US/Eastern'),
            hi.tz_localize('UTC').tz_convert('US/Eastern'),
        )['v'].values,
        [1, 2, 3],
    )
    np.testing.assert_array_equal(
        _slice_dataset_to_date_bounds(
            ds_inc, lo.tz_localize('UTC'), hi.tz_localize('UTC')
        )['v'].values,
        [1, 2, 3],
    )

    # Non-date, empty-date, and non-DatetimeIndex datasets are unchanged.
    ds_static = xr.Dataset({'s': (('basin',), np.ones(2, dtype=np.float32))})
    ds_empty = ds_inc.isel(date=slice(0, 0))
    ds_int = xr.Dataset(
        {'v': (('date',), np.arange(3))}, coords={'date': [0, 1, 2]}
    )
    assert _slice_dataset_to_date_bounds(ds_static, lo, hi) is ds_static
    assert _slice_dataset_to_date_bounds(ds_empty, lo, hi) is ds_empty
    assert _slice_dataset_to_date_bounds(ds_int, lo, hi) is ds_int


@pytest.mark.unit
def test_multimet_crops_before_rechunk_and_skips_unread_chunks(
    tmp_path: Path, get_config: Callable[[str], Config]
) -> None:
    """Out-of-window and disjoint-gap single-day chunks are never read."""
    basins = [f'basin_{i:02d}' for i in range(4)]
    dates = pd.date_range('2000-01-01', periods=2000, freq='D')
    lead_times = [np.timedelta64(1, 'D'), np.timedelta64(2, 'D')]

    def _write_daily_stores(store_root: Path, src: xr.Dataset) -> None:
        src[['static_f1']].to_zarr(
            store_root / 'statics' / 'attributes.zarr', mode='w'
        )
        src[['target_v1']].to_zarr(
            store_root / 'targets' / 'streamflow.zarr',
            mode='w',
            encoding={'target_v1': {'chunks': (4, 1)}},
        )
        src[['era5land_2d']].to_zarr(
            store_root / 'dynamics' / 'ERA5_LAND' / 'timeseries.zarr',
            mode='w',
            encoding={'era5land_2d': {'chunks': (4, 1)}},
        )
        src[['hres_3d']].to_zarr(
            store_root / 'dynamics' / 'HRES' / 'timeseries.zarr',
            mode='w',
            encoding={'hres_3d': {'chunks': (4, 1, 2)}},
        )

    root = tmp_path / 'stores'
    _write_daily_stores(root, _day_offset_dataset(basins, dates, lead_times))

    def _chunk_path(store: Path, var: str, day_idx: int) -> Path:
        base = store / var / 'c' / '0' / str(day_idx)
        return base / '0' if var == 'hres_3d' else base

    # Corrupt chunks before window 1, inside gap, and after window 2.
    corrupted_days = (10, 1000, 1990)
    stores_and_vars = (
        (root / 'dynamics' / 'ERA5_LAND' / 'timeseries.zarr', 'era5land_2d'),
        (root / 'dynamics' / 'HRES' / 'timeseries.zarr', 'hres_3d'),
        (root / 'targets' / 'streamflow.zarr', 'target_v1'),
    )
    for store, var in stores_and_vars:
        for day_idx in corrupted_days:
            cpath = _chunk_path(store, var, day_idx)
            assert cpath.is_file(), f'expected chunk file {cpath}'
            cpath.write_bytes(b'corrupt!')

    with (
        xr.open_zarr(
            root / 'dynamics' / 'ERA5_LAND' / 'timeseries.zarr',
            chunks={},
            consolidated=False,
        ) as raw_era,
        pytest.raises(Exception),  # noqa: B017, PT011
    ):
        _ = raw_era['era5land_2d'].isel(date=10).to_numpy()

    def _fmt(ts: pd.Timestamp) -> str:
        return ts.strftime('%d/%m/%Y')

    def _build_cfg(
        run_name: str, starts: list[str], ends: list[str], store_root: Path
    ) -> Config:
        cfg = get_config('default')
        run_dir = tmp_path / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg.train_basin_file.write_text('\n'.join(basins) + '\n')
        cfg.update_config(
            {
                'run_dir': run_dir,
                'statics_data_dir': store_root / 'statics',
                'targets_data_dir': store_root / 'targets',
                'dynamics_data_dir': store_root / 'dynamics',
                'seq_length': 3,
                'lead_time': 2,
                'forecast_overlap': 0,
                'predict_last_n': 2,
                'hindcast_inputs': ['era5land_2d', 'hres_3d'],
                'forecast_inputs': ['hres_3d'],
                'train_start_date': starts,
                'train_end_date': ends,
                'lazy_load': False,
            }
        )
        return cfg

    # (a) Single 10-day window (with HRES shared across hindcast & forecast).
    cfg_single = _build_cfg(
        'run_single', [_fmt(dates[500])], [_fmt(dates[509])], root
    )
    mm_single = Multimet(cfg=cfg_single, is_train=True, period='train')
    assert len(mm_single) == len(basins) * 10
    expected_single = dates[497:512]
    np.testing.assert_array_equal(
        mm_single._dataset['date'].to_numpy(),  # noqa: SLF001
        expected_single.to_numpy(),
    )
    scaler_single = Scaler(
        scaler_dir=cfg_single.run_dir, calculate_scaler=False
    )
    cols = ['era5land_2d', 'hres_3d', 'target_v1']
    unscaled_single = scaler_single.unscale(
        mm_single._dataset[cols]  # noqa: SLF001
    )
    raw_expected = np.arange(497, 512, dtype=np.float32)
    np.testing.assert_allclose(
        unscaled_single['era5land_2d'][0].to_numpy(), raw_expected, atol=1e-4
    )
    np.testing.assert_allclose(
        unscaled_single['hres_3d'][0, :, 0].to_numpy(), raw_expected, atol=1e-4
    )
    np.testing.assert_allclose(
        unscaled_single['target_v1'][0].to_numpy(),
        raw_expected * 10.0,
        atol=1e-3,
    )

    # (b) Disjoint date windows also skip the corrupted gap chunk (day 1000).
    cfg_disjoint = _build_cfg(
        'run_disjoint',
        [_fmt(dates[500]), _fmt(dates[1500])],
        [_fmt(dates[509]), _fmt(dates[1509])],
        root,
    )
    mm_disjoint = Multimet(cfg=cfg_disjoint, is_train=True, period='train')
    assert len(mm_disjoint) == len(basins) * 20
    scaler_disjoint = Scaler(
        scaler_dir=cfg_disjoint.run_dir, calculate_scaler=False
    )
    unscaled_disjoint = scaler_disjoint.unscale(
        mm_disjoint._dataset[['era5land_2d']]  # noqa: SLF001
    )
    np.testing.assert_allclose(
        unscaled_disjoint['era5land_2d'][0].to_numpy(),
        np.concatenate(
            [
                np.arange(497, 512, dtype=np.float32),
                np.arange(1497, 1512, dtype=np.float32),
            ]
        ),
        atol=1e-3,
    )
    assert pd.Timestamp(dates[1000]) not in pd.DatetimeIndex(
        mm_disjoint._dataset['date'].to_numpy()  # noqa: SLF001
    )

    # (c) Direct `_load_data()` still returns a full, dask-backed rechunked ds.
    small_root = tmp_path / 'small_stores'
    small_dates = pd.date_range('2000-01-01', periods=30, freq='D')
    _write_daily_stores(
        small_root, _day_offset_dataset(basins, small_dates, lead_times)
    )
    cfg_small = _build_cfg(
        'run_small',
        [_fmt(small_dates[10])],
        [_fmt(small_dates[12])],
        small_root,
    )
    mm_small = Multimet(cfg=cfg_small, is_train=True, period='train')
    loaded = mm_small._load_data()  # noqa: SLF001
    assert loaded.sizes['date'] == 30
    assert all(v.chunks is not None for v in loaded.data_vars.values())
    assert loaded['era5land_2d'].chunksizes['date'] == (30,)
