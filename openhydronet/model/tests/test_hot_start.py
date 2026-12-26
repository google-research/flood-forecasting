# Copyright 2025 Google LLC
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

import csv
import io
import logging
import os
import stat
import struct
import warnings
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from openhydronet.model.datasetzoo.multimet import SampleIndexer
from openhydronet.model.evaluation import tester as tester_mod
from openhydronet.model.evaluation.tester import BaseTester, RegressionTester
from openhydronet.model.modelzoo import basemodel
from openhydronet.model.modelzoo.handoff_forecast_lstm import (
    HandoffForecastLSTM,
)
from openhydronet.model.modelzoo.mean_embedding_forecast_lstm import (
    MeanEmbeddingForecastLSTM,
)
from openhydronet.model.run import eval_run
from openhydronet.model.utils.config import Config


def get_base_cfg(tmp_path: Path) -> dict:
    basin_file = tmp_path / 'test_basin.txt'
    with open(basin_file, 'w') as f:
        f.write('us_03338780\n')

    return {
        'model': 'HandoffForecastLSTM',
        'run_dir': str(tmp_path),
        'experiment_name': 'test_hot_start',
        'data_dir': str(tmp_path),
        'test_basin_file': str(basin_file),
        'train_basin_file': str(basin_file),
        'validation_basin_file': str(basin_file),
        'test_start_date': '01/01/2012',
        'test_end_date': '05/01/2012',
        'train_start_date': '01/01/2011',
        'train_end_date': '31/12/2011',
        'validation_start_date': '01/01/2011',
        'validation_end_date': '31/12/2011',
        'seq_length': 30,
        'lead_time': 5,
        'head': 'regression',
        'target_variables': ['streamflow'],
        'hindcast_inputs': ['pr_day_gridmet', 'tmmn_day_gridmet'],
        'forecast_inputs': ['pr_day_gridmet', 'tmmn_day_gridmet'],
        'static_attributes': ['area_gages2', 'elev_mean_x', 'p_mean_x'],
        'hidden_size': 16,
        'forecast_overlap': 2,
        'state_handoff_network': {
            'type': 'fc',
            'hiddens': [16],
            'activation': ['relu'],
            'dropout': 0.0,
        },
        'hindcast_embedding': {
            'type': 'fc',
            'hiddens': [16],
            'activation': ['relu'],
            'dropout': 0.0,
        },
        'forecast_embedding': {
            'type': 'fc',
            'hiddens': [16],
            'activation': ['relu'],
            'dropout': 0.0,
        },
        'statics_embedding': {
            'type': 'fc',
            'hiddens': [16],
            'activation': ['relu'],
            'dropout': 0.0,
        },
        'lazy_load': False,
        'batch_size': 2,
        'epochs': 1,
        'initial_learning_rate': 1e-3,
        'loss': 'nse',
        'optimizer': 'Adam',
        'number_of_basins': 1,
        'nan_handling_method': 'masked_mean',
        'predict_last_n': 0,
    }


@pytest.mark.parametrize('state_ext', ['npz', 'csv'])
@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_handoff_forecast_lstm_hot_start(
    mock_check, mock_load, tmp_path, state_ext
):
    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict['model'] = 'HandoffForecastLSTM'
    cfg = Config(cfg_dict, dev_mode=True)
    model = HandoffForecastLSTM(cfg)
    model.eval()

    device = next(model.parameters()).device
    batch_size = 2
    data = {}

    data['x_d_hindcast'] = {
        'pr_day_gridmet': torch.rand(
            batch_size, cfg.seq_length, 1, device=device
        ),
        'tmmn_day_gridmet': torch.rand(
            batch_size, cfg.seq_length, 1, device=device
        ),
    }
    data['x_d_forecast'] = {
        'pr_day_gridmet': torch.rand(
            batch_size, cfg.lead_time + cfg.forecast_overlap, 1, device=device
        ),
        'tmmn_day_gridmet': torch.rand(
            batch_size, cfg.lead_time + cfg.forecast_overlap, 1, device=device
        ),
    }
    data['x_s'] = torch.rand(
        batch_size, len(cfg.static_attributes), device=device
    )

    state_path = tmp_path / f'state_handoff.{state_ext}'
    with torch.no_grad():
        model.seq_length = cfg.seq_length
        model.save_state(data, state_path)
        cold_preds = model(data)

    # Hot start run with seq_length=0
    cfg.seq_length = 0
    cfg.hot_start_path = str(state_path)
    model.seq_length = 0
    model.load_state_from_disk(state_path)

    hot_data = {}
    hot_data['x_d_hindcast'] = {
        k: v[:, 0:0, :] for k, v in data['x_d_hindcast'].items()
    }
    hot_data['x_d_forecast'] = data['x_d_forecast']
    hot_data['x_s'] = data['x_s']

    with torch.no_grad():
        hot_preds = model(hot_data)

    cold_last = cold_preds['y_hat'][:, -cfg.lead_time :, :]
    hot_last = hot_preds['y_hat'][:, -cfg.lead_time :, :]
    assert (cold_last - hot_last).abs().max() < 1e-5


@pytest.mark.parametrize('state_ext', ['npz', 'csv'])
@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_mean_embedding_forecast_lstm_hot_start(
    mock_check, mock_load, tmp_path, state_ext
):
    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict['model'] = 'MeanEmbeddingForecastLSTM'
    cfg_dict['n_distributions'] = 1
    # For MeanEmbedding, forecast_overlap is typically sequence length.
    cfg_dict['forecast_overlap'] = cfg_dict['seq_length']
    cfg = Config(cfg_dict, dev_mode=True)
    model = MeanEmbeddingForecastLSTM(cfg)
    model.eval()

    device = next(model.parameters()).device
    batch_size = 2
    data = {}

    data['x_d_hindcast'] = {
        'pr_day_gridmet': torch.rand(
            batch_size, cfg.seq_length + cfg.lead_time, 1, device=device
        ),
        'tmmn_day_gridmet': torch.rand(
            batch_size, cfg.seq_length + cfg.lead_time, 1, device=device
        ),
    }
    data['x_d_forecast'] = {
        'pr_day_gridmet': torch.rand(
            batch_size, cfg.seq_length + cfg.lead_time, 1, device=device
        ),
        'tmmn_day_gridmet': torch.rand(
            batch_size, cfg.seq_length + cfg.lead_time, 1, device=device
        ),
    }
    data['x_s'] = torch.rand(
        batch_size, len(cfg.static_attributes), device=device
    )

    state_path = tmp_path / f'state_mean.{state_ext}'
    with torch.no_grad():
        model.seq_length = cfg.seq_length
        model.save_state(data, state_path)
        cold_preds = model(data)

    # Hot start run with seq_length=0
    cfg.seq_length = 0
    cfg.hot_start_path = str(state_path)
    model.seq_length = 0
    model.load_state_from_disk(state_path)

    hot_data = {}
    hot_data['x_d_hindcast'] = {
        k: v[:, -(cfg.lead_time) :, :] for k, v in data['x_d_hindcast'].items()
    }
    hot_data['x_d_forecast'] = {
        k: v[:, -(cfg.lead_time) :, :] for k, v in data['x_d_forecast'].items()
    }
    hot_data['x_s'] = data['x_s']

    with torch.no_grad():
        hot_preds = model(hot_data)

    cold_last = cold_preds['y_hat'][:, -cfg.lead_time :, :]
    hot_last = hot_preds['y_hat'][:, -cfg.lead_time :, :]
    assert (cold_last - hot_last).abs().max() < 1e-5


@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_hot_start_preloading(mock_check, mock_load, tmp_path):
    cfg_dict = get_base_cfg(tmp_path)
    cfg = Config(cfg_dict, dev_mode=True)
    model = HandoffForecastLSTM(cfg)
    model.eval()

    device = next(model.parameters()).device
    batch_size = 2
    data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.rand(
                batch_size, cfg.seq_length, 1, device=device
            ),
            'tmmn_day_gridmet': torch.rand(
                batch_size, cfg.seq_length, 1, device=device
            ),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.rand(
                batch_size,
                cfg.lead_time + cfg.forecast_overlap,
                1,
                device=device,
            ),
            'tmmn_day_gridmet': torch.rand(
                batch_size,
                cfg.lead_time + cfg.forecast_overlap,
                1,
                device=device,
            ),
        },
        'x_s': torch.rand(
            batch_size, len(cfg.static_attributes), device=device
        ),
    }

    state_path = tmp_path / 'state_preload.npz'
    model.save_state(data, state_path)

    # Test preloading into model
    cfg.seq_length = 0
    cfg.hot_start_path = str(state_path)
    model.seq_length = 0
    model.load_state_from_disk(state_path)

    hot_data = {
        'x_d_hindcast': {
            k: v[:, 0:0, :] for k, v in data['x_d_hindcast'].items()
        },
        'x_d_forecast': data['x_d_forecast'],
        'x_s': data['x_s'],
    }
    with torch.no_grad():
        preds = model(hot_data)
    assert preds['y_hat'].shape[1] == cfg.lead_time


def test_hot_start_batch_size_validation(tmp_path):
    import pytest

    from openhydronet.model.evaluation.tester import RegressionTester

    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict['hot_start_path'] = str(tmp_path / 'dummy_state.npz')
    cfg_dict['batch_size'] = 16
    cfg = Config(cfg_dict, dev_mode=True)

    with pytest.raises(
        ValueError, match='Hot-start inference requires batch_size=1'
    ):
        RegressionTester(cfg, run_dir=tmp_path, init_model=False)


@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_multi_basin_state_isolation(mock_check, mock_load, tmp_path):
    cfg_dict = get_base_cfg(tmp_path)
    cfg = Config(cfg_dict, dev_mode=True)
    model = HandoffForecastLSTM(cfg)

    state_path = tmp_path / 'state_basin_a.npz'
    dummy_data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.rand(1, cfg.seq_length, 1),
            'tmmn_day_gridmet': torch.rand(1, cfg.seq_length, 1),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.rand(
                1, cfg.lead_time + cfg.forecast_overlap, 1
            ),
            'tmmn_day_gridmet': torch.rand(
                1, cfg.lead_time + cfg.forecast_overlap, 1
            ),
        },
        'x_s': torch.rand(1, len(cfg.static_attributes)),
    }
    model.save_state(dummy_data, state_path)

    # Basin A: Loads state
    model.load_state_from_disk(state_path)
    assert model._preloaded_state is not None

    # Basin B: Resets state between basins
    model.reset_state()
    assert model._preloaded_state is None


@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_cold_start_output_shape(mock_check, mock_load, tmp_path):
    cfg_dict = get_base_cfg(tmp_path)
    cfg = Config(cfg_dict, dev_mode=True)
    model = HandoffForecastLSTM(cfg)
    model.eval()

    device = next(model.parameters()).device
    batch_size = 2
    data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.rand(
                batch_size, cfg.seq_length, 1, device=device
            ),
            'tmmn_day_gridmet': torch.rand(
                batch_size, cfg.seq_length, 1, device=device
            ),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.rand(
                batch_size,
                cfg.lead_time + cfg.forecast_overlap,
                1,
                device=device,
            ),
            'tmmn_day_gridmet': torch.rand(
                batch_size,
                cfg.lead_time + cfg.forecast_overlap,
                1,
                device=device,
            ),
        },
        'x_s': torch.rand(
            batch_size, len(cfg.static_attributes), device=device
        ),
    }
    with torch.no_grad():
        cold_preds = model(data)

    # In cold start, output must have length == seq_length
    assert cold_preds['y_hat'].shape[1] == cfg.seq_length


@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_forecast_overlap_variations(mock_check, mock_load, tmp_path):
    # Test with forecast_overlap = 0
    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict['forecast_overlap'] = 0
    cfg = Config(cfg_dict, dev_mode=True)
    model = HandoffForecastLSTM(cfg)
    model.eval()

    device = next(model.parameters()).device
    batch_size = 2
    data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.rand(
                batch_size, cfg.seq_length, 1, device=device
            ),
            'tmmn_day_gridmet': torch.rand(
                batch_size, cfg.seq_length, 1, device=device
            ),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.rand(
                batch_size, cfg.lead_time, 1, device=device
            ),
            'tmmn_day_gridmet': torch.rand(
                batch_size, cfg.lead_time, 1, device=device
            ),
        },
        'x_s': torch.rand(
            batch_size, len(cfg.static_attributes), device=device
        ),
    }
    state_path = tmp_path / 'state_no_overlap.npz'
    model.save_state(data, state_path)

    cfg.seq_length = 0
    cfg.hot_start_path = str(state_path)
    model.seq_length = 0
    model.load_state_from_disk(state_path)

    hot_data = {
        'x_d_hindcast': {
            k: v[:, 0:0, :] for k, v in data['x_d_hindcast'].items()
        },
        'x_d_forecast': data['x_d_forecast'],
        'x_s': data['x_s'],
    }
    with torch.no_grad():
        hot_preds = model(hot_data)
    assert hot_preds['y_hat'].shape[1] == cfg.lead_time


@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_csv_state_schema_and_mismatched_hidden_sizes(
    _mock_check: MagicMock, _mock_load: MagicMock, tmp_path: Path
) -> None:
    """Verify CSV schema and bit-exact parity with NPZ for mismatched sizes."""
    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict['model'] = 'HandoffForecastLSTM'
    cfg_dict['hindcast_hidden_size'] = 12
    cfg_dict['forecast_hidden_size'] = 20
    cfg_dict['state_handoff_network']['hiddens'] = [12]
    cfg = Config(cfg_dict, dev_mode=True)
    model = HandoffForecastLSTM(cfg)
    model.eval()

    batch_size = 2
    data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.rand(batch_size, cfg.seq_length, 1),
            'tmmn_day_gridmet': torch.rand(batch_size, cfg.seq_length, 1),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.rand(
                batch_size, cfg.lead_time + cfg.forecast_overlap, 1
            ),
            'tmmn_day_gridmet': torch.rand(
                batch_size, cfg.lead_time + cfg.forecast_overlap, 1
            ),
        },
        'x_s': torch.rand(batch_size, len(cfg.static_attributes)),
    }

    npz_path = tmp_path / 'state.npz'
    csv_path = tmp_path / 'state.csv'
    with torch.no_grad():
        model.save_state(data, npz_path)
        model.save_state(data, csv_path)

    with csv_path.open('r', encoding='utf-8', newline='') as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ['state', 'layer', 'batch', 'unit', 'value']
    expected_rows = 2 * (1 * batch_size * 12) + 2 * (1 * batch_size * 20)
    assert len(rows) - 1 == expected_rows

    model.load_state_from_disk(npz_path)
    npz_state = model._preloaded_state
    model.load_state_from_disk(csv_path)
    csv_state = model._preloaded_state

    assert set(csv_state.keys()) == set(npz_state.keys())
    for key in npz_state:
        assert csv_state[key].shape == npz_state[key].shape
        assert csv_state[key].dtype == np.float32
        np.testing.assert_array_equal(csv_state[key], npz_state[key])


def test_save_state_format_config_validation(tmp_path: Path) -> None:
    """Validate normalization and error handling for save_state_format."""
    cfg_dict = get_base_cfg(tmp_path)
    cfg = Config(cfg_dict)
    assert cfg.save_state_format == 'npz'

    cfg_csv = Config(
        {
            **cfg_dict,
            'save_state_format': ' CSV ',
            'experiment_name': 'exp_{save_state_format}',
        }
    )
    assert cfg_csv.save_state_format == 'csv'
    assert cfg_csv.as_dict()['save_state_format'] == 'csv'
    assert cfg_csv.experiment_name == 'exp_csv'

    cfg_none = Config(
        {
            **cfg_dict,
            'save_state_format': None,
            'experiment_name': 'exp_{save_state_format}',
        }
    )
    assert cfg_none.save_state_format == 'npz'
    assert cfg_none.as_dict()['save_state_format'] == 'npz'
    assert cfg_none.experiment_name == 'exp_npz'

    cfg.save_state_format = 'csv'
    assert cfg.save_state_format == 'csv'
    cfg.save_state_format = None
    assert cfg.save_state_format == 'npz'

    with pytest.raises(ValueError, match='Unsupported save_state_format'):
        Config({**cfg_dict, 'save_state_format': 'parquet'})

    with pytest.raises(TypeError, match='save_state_format must be a string'):
        cfg.save_state_format = 123  # type: ignore[assignment]


@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_state_file_errors_fail_loudly(
    _mock_check: MagicMock, _mock_load: MagicMock, tmp_path: Path
) -> None:
    """Ensure corrupt, missing, or unsupported state files raise loudly."""
    cfg = Config(get_base_cfg(tmp_path), dev_mode=True)
    model = HandoffForecastLSTM(cfg)

    with pytest.raises(FileNotFoundError, match='state file not found'):
        model.load_state_from_disk(tmp_path / 'missing.csv')

    dir_csv = tmp_path / 'as_dir.csv'
    dir_csv.mkdir()
    with pytest.raises(IsADirectoryError, match='is a directory'):
        model.load_state_from_disk(dir_csv)
    with pytest.raises(IsADirectoryError, match='is a directory'):
        model._write_state_file(
            {'h_hindcast': np.zeros((1, 1, 2), dtype=np.float32)}, dir_csv
        )

    bad_ext = tmp_path / 'state.json'
    bad_ext.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='Unsupported hot-start state file'):
        model.load_state_from_disk(bad_ext)
    with pytest.raises(ValueError, match='Unsupported hot-start state file'):
        model._write_state_file(
            {'h_hindcast': np.zeros((1, 1, 2), dtype=np.float32)}, bad_ext
        )

    header = 'state,layer,batch,unit,value\n'
    bad_cases = [
        ('', 'empty'),
        ('bad,header,cols,here,now\n', 'Invalid header'),
        (header, 'no data rows'),
        (f'{header}h_hindcast,0,0,0\n', 'column count'),
        (f'{header},0,0,0,1.0\n', 'Empty state name'),
        (f'{header},,,,\n', 'Empty state name'),
        (f'{header}h_hindcast,-1,0,0,1.0\n', 'non-negative'),
        (f'{header}h_hindcast,0,0,0,nan\n', 'finite float'),
        (f'{header}h_hindcast,0,0,0,inf\n', 'finite float'),
        (f'{header}h_hindcast,0,0,0,\u0663.\u0665\n', 'finite float'),
        (f'{header}h_hindcast,0,0,0,{"1" * 10000}x\n', 'finite float'),
        (
            f'{header}h_hindcast,0,0,0,1.0\nh_hindcast,0,0,0,2.0\n',
            'Duplicate coordinate',
        ),
        (
            f'{header}h_hindcast,0,0,0,1.0\nh_hindcast,0,0,2,2.0\n',
            'Incomplete 3D grid',
        ),
        (f'{header}\n\nh_hindcast,0,0,0,bad\n', 'line 4'),
    ]
    for idx, (content, err_match) in enumerate(bad_cases):
        bad_csv = tmp_path / f'bad_{idx}.csv'
        bad_csv.write_text(content, encoding='utf-8')
        with pytest.raises(ValueError, match=err_match):
            model.load_state_from_disk(bad_csv)

    overflow_csv = tmp_path / 'overflow.csv'
    overflow_csv.write_text(
        f'{header}h_hindcast,0,0,0,1e39\n', encoding='utf-8'
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match='Overflow to non-finite float32'):
            model.load_state_from_disk(overflow_csv)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)


@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_state_file_npz_and_write_validation_errors(
    _mock_check: MagicMock, _mock_load: MagicMock, tmp_path: Path
) -> None:
    """Reject malformed NPZ archives and invalid CSV write inputs."""
    cfg = Config(get_base_cfg(tmp_path), dev_mode=True)
    model = HandoffForecastLSTM(cfg)

    npy_as_npz = tmp_path / 'array_not_archive.npz'
    with npy_as_npz.open('wb') as handle:
        np.save(handle, np.zeros((1, 1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match='not a valid NPZ archive'):
        model.load_state_from_disk(npy_as_npz)

    empty_npz = tmp_path / 'empty_archive.npz'
    with empty_npz.open('wb') as handle:
        np.savez_compressed(handle)
    with pytest.raises(ValueError, match='contains no arrays'):
        model.load_state_from_disk(empty_npz)

    corrupt_npz = tmp_path / 'corrupt.npz'
    corrupt_npz.write_text('not a zip', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid or corrupted hot-start NPZ'):
        model.load_state_from_disk(corrupt_npz)

    bad_crc_npz = tmp_path / 'bad_crc.npz'
    arr = np.arange(32, dtype=np.float32).reshape(1, 1, 32)
    model._write_state_file(
        {
            'h_hindcast': arr,
            'c_hindcast': arr,
            'h_forecast': arr,
            'c_forecast': arr,
        },
        bad_crc_npz,
    )
    raw_bytes = bytearray(bad_crc_npz.read_bytes())
    raw_bytes[90] ^= 0xFF
    bad_crc_npz.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError, match='Invalid or corrupted hot-start NPZ'):
        model.load_state_from_disk(bad_crc_npz)

    bad_writes = [
        (
            {'h_hindcast': np.array([[[np.nan]]], dtype=np.float32)},
            'non-finite',
        ),
        (
            {'h_hindcast': np.array([[[1e100]]], dtype=np.float64)},
            'float32-overflowing',
        ),
        (
            {'h_hindcast': np.array([[[1 + 2j]]], dtype=np.complex64)},
            'real numeric dtype',
        ),
        ({}, 'dictionary is empty'),
        (
            {' h_hindcast ': np.zeros((1, 1, 2), dtype=np.float32)},
            'state name must be non-empty',
        ),
        (
            {'h_hindcast': np.zeros((1, 0, 2), dtype=np.float32)},
            'empty dimension',
        ),
    ]
    for idx, (bad_state, err_match) in enumerate(bad_writes):
        with pytest.raises(ValueError, match=err_match):
            model._write_state_file(
                bad_state, tmp_path / f'bad_write_{idx}.csv'
            )


@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_state_file_key_validation_and_atomic_write(
    _mock_check: MagicMock, _mock_load: MagicMock, tmp_path: Path
) -> None:
    """Validate LSTM state keys and verify atomic, permission-safe writes."""
    cfg = Config(get_base_cfg(tmp_path), dev_mode=True)
    handoff = HandoffForecastLSTM(cfg)
    mean_cfg = Config(
        {**get_base_cfg(tmp_path), 'model': 'MeanEmbeddingForecastLSTM'},
        dev_mode=True,
    )
    mean_model = MeanEmbeddingForecastLSTM(mean_cfg)

    arr = np.array([[[0.25, -0.5, 1.5]]], dtype=np.float32)
    full_state = {
        'h_hindcast': arr,
        'c_hindcast': arr,
        'h_forecast': arr,
        'c_forecast': arr,
    }
    legacy_state = {
        'h_hind': arr,
        'c_hind': arr,
        'h_fore': arr,
        'c_fore': arr,
    }

    # Legacy alias names still load cleanly on both models.
    legacy_csv = tmp_path / 'legacy.csv'
    handoff._write_state_file(legacy_state, legacy_csv)
    handoff.load_state_from_disk(legacy_csv)
    mean_model.load_state_from_disk(legacy_csv)

    # Misspelled, missing, ambiguous, or shape-mismatched keys fail loudly.
    bad_states = [
        (
            {
                'h_hindcst': arr,
                'c_hindcast': arr,
                'h_forecast': arr,
                'c_forecast': arr,
            },
            'Unrecognized hot-start state key',
        ),
        (
            {'h_hindcast': arr, 'c_hindcast': arr},
            'Missing required forecast hot-start state',
        ),
        (
            {**full_state, 'h_hind': arr},
            'Ambiguous hot-start state',
        ),
        (
            {
                **full_state,
                'c_forecast': np.zeros((1, 1, 4), dtype=np.float32),
            },
            'Mismatched shapes for forecast',
        ),
    ]
    for idx, (bad_state, err_match) in enumerate(bad_states):
        bad_path = tmp_path / f'bad_keys_{idx}.csv'
        handoff._write_state_file(bad_state, bad_path)
        for model in (handoff, mean_model):
            with pytest.raises(ValueError, match=err_match):
                model.load_state_from_disk(bad_path)

    # Mid-write error preserves the existing file and leaves no temp files.
    target_csv = tmp_path / 'atomic.csv'
    handoff._write_state_file(full_state, target_csv)
    original_bytes = target_csv.read_bytes()
    with (
        patch.object(
            HandoffForecastLSTM,
            '_write_csv_rows',
            side_effect=OSError('simulated disk full'),
        ),
        pytest.raises(OSError, match='simulated disk full'),
    ):
        handoff._write_state_file(full_state, target_csv)
    assert target_csv.read_bytes() == original_bytes
    assert not list(tmp_path.glob('*.tmp'))

    # On POSIX, writes respect umask (not forced 0600) and reject symlinks.
    if os.name == 'posix':
        ref_file = tmp_path / 'umask_ref.txt'
        ref_file.write_text('x', encoding='utf-8')
        expected_mode = stat.S_IMODE(ref_file.stat().st_mode)
        assert stat.S_IMODE(target_csv.stat().st_mode) == expected_mode

        target_npz = tmp_path / 'atomic.npz'
        handoff._write_state_file(full_state, target_npz)
        assert stat.S_IMODE(target_npz.stat().st_mode) == expected_mode

        real_target = tmp_path / 'real_state.csv'
        link_path = tmp_path / 'current_state.csv'
        link_path.symlink_to(real_target)
        with pytest.raises(ValueError, match=r'Refusing to write.*symlink'):
            handoff._write_state_file(full_state, link_path)
        assert not real_target.exists()

        # Symlinked parent directory is also rejected on write and read.
        outside_dir = tmp_path / 'outside_victim'
        outside_dir.mkdir()
        link_dir = tmp_path / 'linked_states_dir'
        link_dir.symlink_to(outside_dir)
        with pytest.raises(ValueError, match=r'Refusing to write.*symlink'):
            handoff._write_state_file(full_state, link_dir / 'state_b1.csv')
        assert not list(outside_dir.iterdir())
        (outside_dir / 'state_b1.csv').write_text(
            'state,layer,batch,unit,value\n', encoding='utf-8'
        )
        with pytest.raises(ValueError, match=r'Refusing to load.*symlink'):
            handoff._read_state_file(link_dir / 'state_b1.csv')

        real_target.write_text('secret-first-line\n', encoding='utf-8')
        with pytest.raises(ValueError, match=r'Refusing to load.*symlink'):
            handoff._read_state_file(link_path)
        with pytest.raises(ValueError, match='Invalid header') as exc_info:
            handoff._read_state_file(real_target)
        assert 'secret-first-line' not in str(exc_info.value)


@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_state_file_uppercase_npz_and_bom_csv_roundtrip(
    _mock_check: MagicMock, _mock_load: MagicMock, tmp_path: Path
) -> None:
    """Handle uppercase .NPZ filenames and BOM/blank lines in CSV files."""
    cfg = Config(get_base_cfg(tmp_path), dev_mode=True)
    model = HandoffForecastLSTM(cfg)
    arr = np.array([[[0.25, -0.5, 1.5]]], dtype=np.float32)
    full_state = {
        'h_hindcast': arr,
        'c_hindcast': arr,
        'h_forecast': arr,
        'c_forecast': arr,
    }

    upper_npz = tmp_path / 'state_upper.NPZ'
    model._write_state_file(full_state, upper_npz)
    assert upper_npz.is_file()
    assert not (tmp_path / 'state_upper.NPZ.npz').exists()
    model.load_state_from_disk(upper_npz)
    np.testing.assert_array_equal(model._preloaded_state['h_hindcast'], arr)

    bom_csv = tmp_path / 'state_excel_bom.CSV'
    model._write_state_file(full_state, bom_csv)
    raw_text = bom_csv.read_text(encoding='utf-8')
    bom_csv.write_bytes(
        b'\xef\xbb\xbf' + (raw_text + '\n   \n').encode('utf-8')
    )
    model.load_state_from_disk(bom_csv)
    np.testing.assert_array_equal(model._preloaded_state['h_hindcast'], arr)


def test_resolve_basin_state_path(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Resolve single-file and directory state paths across formats."""
    tester = object.__new__(BaseTester)
    cfg_dict = get_base_cfg(tmp_path)
    tester.cfg = Config(cfg_dict)

    single_csv = tmp_path / 'custom_state.csv'
    single_csv.write_text('state,layer,batch,unit,value\n', encoding='utf-8')
    assert tester._resolve_basin_state_path(single_csv, '0101') == single_csv
    assert (
        tester._resolve_basin_state_path(tmp_path / 'missing.csv', '0101')
        is None
    )

    state_dir = tmp_path / 'states'
    state_dir.mkdir()
    assert tester._resolve_basin_state_path(state_dir, '0101') is None

    # Uppercase extension in a directory resolves case-insensitively on Linux.
    upper_dir = tmp_path / 'upper_states'
    upper_dir.mkdir()
    upper_csv = upper_dir / 'state_0101.CSV'
    upper_csv.write_text('', encoding='utf-8')
    with caplog.at_level(logging.WARNING):
        assert tester._resolve_basin_state_path(upper_dir, '0101') == upper_csv
    assert not caplog.records

    bare_csv = state_dir / '0101.csv'
    bare_csv.write_text('', encoding='utf-8')
    with caplog.at_level(logging.WARNING):
        assert tester._resolve_basin_state_path(state_dir, '0101') == bare_csv
    assert not caplog.records

    prefixed_csv = state_dir / 'state_0101.csv'
    prefixed_csv.write_text('', encoding='utf-8')
    with caplog.at_level(logging.WARNING):
        assert (
            tester._resolve_basin_state_path(state_dir, '0101') == prefixed_csv
        )
    assert any(
        'Multiple hot-start state files found' in rec.message
        for rec in caplog.records
    )

    caplog.clear()
    prefixed_npz = state_dir / 'state_0101.npz'
    prefixed_npz.write_bytes(b'')
    with caplog.at_level(logging.WARNING):
        assert (
            tester._resolve_basin_state_path(state_dir, '0101') == prefixed_npz
        )
    assert any('preferred format: npz' in rec.message for rec in caplog.records)

    caplog.clear()
    tester.cfg.save_state_format = 'csv'
    with caplog.at_level(logging.WARNING):
        assert (
            tester._resolve_basin_state_path(state_dir, '0101') == prefixed_csv
        )
    assert any('preferred format: csv' in rec.message for rec in caplog.records)


@pytest.mark.parametrize(
    'bad_basin',
    ['../escape', 'foo/bar', r'foo\bar', '..', '.', '', 'basin\x00id', 'C:foo'],
)
def test_hot_start_basin_id_rejects_path_traversal(
    tmp_path: Path, bad_basin: str
) -> None:
    """Hot-start state resolution rejects traversal, drive-letter, and NUL IDs."""
    tester = object.__new__(BaseTester)
    tester.cfg = Config({'save_state_format': 'npz'})
    state_dir = tmp_path / 'states'
    state_dir.mkdir()
    with pytest.raises(ValueError, match='Invalid basin ID'):
        tester._resolve_basin_state_path(state_dir, bad_basin)


def test_hot_start_state_dir_ignores_and_rejects_symlinks(
    tmp_path: Path,
) -> None:
    """Reject symlinked state files and symlinked state directories."""
    if os.name != 'posix':
        pytest.skip('POSIX symlink test')
    tester = object.__new__(BaseTester)
    tester.cfg = Config({'save_state_format': 'csv'})
    outside_dir = tmp_path / 'outside_states'
    outside_dir.mkdir()
    outside = outside_dir / 'state_basin_01.csv'
    outside.write_text('secret\n', encoding='utf-8')

    state_dir = tmp_path / 'states'
    state_dir.mkdir()
    link_in_dir = state_dir / 'state_basin_01.csv'
    link_in_dir.symlink_to(outside)

    assert tester._index_state_dir(state_dir) == {}
    assert tester._resolve_basin_state_path(state_dir, 'basin_01') is None
    with pytest.raises(ValueError, match=r'Refusing to load.*symlink'):
        tester._resolve_basin_state_path(link_in_dir, 'basin_01')

    # Symlinked state directory itself is also rejected.
    link_dir = tmp_path / 'link_states_dir'
    link_dir.symlink_to(outside_dir)
    with pytest.raises(ValueError, match=r'Refusing to load.*symlink'):
        tester._index_state_dir(link_dir)
    with pytest.raises(ValueError, match=r'Refusing to load.*symlink'):
        tester._resolve_basin_state_path(link_dir, 'basin_01')


@pytest.mark.unit
def test_handoff_save_state_seq_length_equals_forecast_overlap(
    tmp_path: Path,
) -> None:
    """save_state works when seq_length == forecast_overlap (0-len spinup)."""
    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict['seq_length'] = 4
    cfg_dict['forecast_overlap'] = 4
    cfg_dict['lead_time'] = 3
    cfg = Config(cfg_dict, dev_mode=True)
    with (
        patch('openhydronet.model.datautils.scaler.Scaler.load'),
        patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale'),
    ):
        model = HandoffForecastLSTM(cfg)
    model.eval()

    batch_size = 2
    data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.rand(batch_size, cfg.seq_length, 1),
            'tmmn_day_gridmet': torch.rand(batch_size, cfg.seq_length, 1),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.rand(
                batch_size, cfg.lead_time + cfg.forecast_overlap, 1
            ),
            'tmmn_day_gridmet': torch.rand(
                batch_size, cfg.lead_time + cfg.forecast_overlap, 1
            ),
        },
        'x_s': torch.rand(batch_size, len(cfg.static_attributes)),
    }

    state_path = tmp_path / 'state_equal_overlap.npz'
    with torch.no_grad():
        model.save_state(data, state_path)
        cold_preds = model(data)

    model.seq_length = 0
    model.load_state_from_disk(state_path)
    hot_data = {
        'x_d_hindcast': {
            k: v[:, 0:0, :] for k, v in data['x_d_hindcast'].items()
        },
        'x_d_forecast': data['x_d_forecast'],
        'x_s': data['x_s'],
    }
    with torch.no_grad():
        hot_preds = model(hot_data)

    torch.testing.assert_close(
        cold_preds['y_hat'][:, -cfg.lead_time :, :],
        hot_preds['y_hat'][:, -cfg.lead_time :, :],
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.unit
@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_save_state_uses_preloaded_state_and_seq_length_zero(
    _mock_check: MagicMock, _mock_load: MagicMock, tmp_path: Path
) -> None:
    """save_state propagates _preloaded_state and short-circuits seq_length=0."""
    torch.manual_seed(0)
    # 1. HandoffForecastLSTM: save_state with preloaded state differs from cold.
    h_cfg = Config(get_base_cfg(tmp_path), dev_mode=True)
    handoff = HandoffForecastLSTM(h_cfg).eval()
    h_data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.rand(1, h_cfg.seq_length, 1),
            'tmmn_day_gridmet': torch.rand(1, h_cfg.seq_length, 1),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.rand(
                1, h_cfg.lead_time + h_cfg.forecast_overlap, 1
            ),
            'tmmn_day_gridmet': torch.rand(
                1, h_cfg.lead_time + h_cfg.forecast_overlap, 1
            ),
        },
        'x_s': torch.rand(1, len(h_cfg.static_attributes)),
    }
    cold_path = tmp_path / 'h_cold.npz'
    seed_path = tmp_path / 'h_seed.npz'
    hot_path = tmp_path / 'h_hot.npz'
    handoff.save_state(h_data, cold_path)
    handoff._write_state_file(
        {
            k: np.full((1, 1, h_cfg.hidden_size), 2.5, dtype=np.float32)
            for k in ('h_hindcast', 'c_hindcast', 'h_forecast', 'c_forecast')
        },
        seed_path,
    )
    handoff.load_state_from_disk(seed_path)
    handoff.save_state(h_data, hot_path)
    with np.load(cold_path) as cold_s, np.load(hot_path) as hot_s:
        assert not np.allclose(cold_s['h_hindcast'], hot_s['h_hindcast'])
        assert not np.allclose(cold_s['h_forecast'], hot_s['h_forecast'])

    # HandoffForecastLSTM rejects 0 < T_hind <= overlap with preloaded state.
    short_data = {
        **h_data,
        'x_d_hindcast': {
            k: v[:, : h_cfg.forecast_overlap, :]
            for k, v in h_data['x_d_hindcast'].items()
        },
    }
    with pytest.raises(ValueError, match='seq_length > forecast_overlap'):
        handoff(short_data)

    # HandoffForecastLSTM guards lead_time=0 without slice wrap.
    handoff.reset_state()
    handoff.lead_time = 0
    handoff.seq_length = 4
    handoff.overlap_output = True
    z_data = {
        'x_d_hindcast': {
            k: v[:, :4, :] for k, v in h_data['x_d_hindcast'].items()
        },
        'x_d_forecast': {
            k: v[:, : h_cfg.forecast_overlap, :]
            for k, v in h_data['x_d_forecast'].items()
        },
        'x_s': h_data['x_s'],
    }
    z_out = handoff(z_data)
    assert z_out['y_hat'].shape == (1, 4, 1)
    assert z_out['y_forecast_overlap'].shape == (1, h_cfg.forecast_overlap, 1)

    # 2. MeanEmbeddingForecastLSTM: preloaded state + seq_length=0 short-circuit.
    m_dict = get_base_cfg(tmp_path)
    m_dict.update(
        {
            'model': 'MeanEmbeddingForecastLSTM',
            'seq_length': 5,
            'lead_time': 3,
            'forecast_overlap': 5,
            'n_distributions': 1,
        }
    )
    m_cfg = Config(m_dict, dev_mode=True)
    mean_m = MeanEmbeddingForecastLSTM(m_cfg).eval()
    m_data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.rand(1, 5, 1),
            'tmmn_day_gridmet': torch.rand(1, 5, 1),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.rand(1, 8, 1),
            'tmmn_day_gridmet': torch.rand(1, 8, 1),
        },
        'x_s': torch.rand(1, len(m_cfg.static_attributes)),
    }
    m_cold = tmp_path / 'm_cold.npz'
    m_hot = tmp_path / 'm_hot.npz'
    mean_m.save_state(m_data, m_cold)
    mean_m.load_state_from_disk(seed_path)
    mean_m.save_state(m_data, m_hot)
    with np.load(m_cold) as cold_s, np.load(m_hot) as hot_s:
        assert not np.allclose(cold_s['h_hindcast'], hot_s['h_hindcast'])
        assert not np.allclose(cold_s['h_forecast'], hot_s['h_forecast'])

    # seq_length=0 saves preloaded state (and zeros when cold) without RNN call.
    mean_m.seq_length = 0
    m_zero_data = {
        'x_d_hindcast': {k: v[:, 0:0, :] for k, v in m_data['x_d_hindcast'].items()},
        'x_d_forecast': {k: v[:, :3, :] for k, v in m_data['x_d_forecast'].items()},
        'x_s': m_data['x_s'],
    }
    m_zero_hot = tmp_path / 'm_zero_hot.npz'
    mean_m.save_state(m_zero_data, m_zero_hot)
    with np.load(m_zero_hot) as saved:
        np.testing.assert_allclose(saved['h_hindcast'], 2.5)
    mean_m.reset_state()
    m_zero_cold = tmp_path / 'm_zero_cold.npz'
    mean_m.save_state(m_zero_data, m_zero_cold)
    with np.load(m_zero_cold) as saved:
        np.testing.assert_array_equal(
            saved['h_forecast'], np.zeros((1, 1, m_cfg.hidden_size), np.float32)
        )

    # _add_nan_padding preserves bfloat16 dtype.
    emb_bf16 = torch.ones((1, 0, 16), dtype=torch.bfloat16)
    padded = mean_m._add_nan_padding(emb_bf16)  # noqa: SLF001
    assert padded.dtype == torch.bfloat16
    assert padded.shape == (1, 3, 16)
    assert torch.isnan(padded).all()


@pytest.mark.unit
@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_npz_validation_zip_bomb_and_write_traversal(
    _mock_check: MagicMock, _mock_load: MagicMock, tmp_path: Path
) -> None:
    """Reject bad NPZ dtypes/dims/non-finite, zip bombs, and '..' writes."""
    import zipfile as _zf

    from openhydronet.model.modelzoo import basemodel

    cfg = Config(get_base_cfg(tmp_path), dev_mode=True)
    model = HandoffForecastLSTM(cfg)
    ok = np.zeros((1, 1, 4), dtype=np.float32)

    bad_payloads = [
        (np.array([[[np.nan, 0, 0, 0]]], dtype=np.float32), 'non-finite'),
        (np.array([[[np.inf, 0, 0, 0]]], dtype=np.float32), 'non-finite'),
        (np.zeros((1, 1, 4), dtype=np.complex64), 'real numeric dtype'),
        (np.zeros((1, 1, 4), dtype=np.bool_), 'real numeric dtype'),
        (np.zeros((), dtype=np.float32), '1 to 3 dimensions'),
        (np.zeros((1, 1, 1, 4), dtype=np.float32), '1 to 3 dimensions'),
    ]
    for idx, (bad_arr, match) in enumerate(bad_payloads):
        p = tmp_path / f'bad_{idx}.npz'
        np.savez(
            p, h_hindcast=bad_arr, c_hindcast=bad_arr, h_forecast=ok, c_forecast=ok
        )
        with pytest.raises(ValueError, match=match):
            model.load_state_from_disk(p)

    # Zip bomb: tiny compressed file whose uncompressed member exceeds cap.
    bomb = tmp_path / 'bomb.npz'
    with _zf.ZipFile(bomb, 'w', compression=_zf.ZIP_DEFLATED) as zf:
        zf.writestr('h_hindcast.npy', b'\x00' * (1024 * 64))
    with (
        patch.object(basemodel, '_MAX_STATE_FILE_BYTES', 1024),
        pytest.raises(ValueError, match='uncompressed size'),
    ):
        model.load_state_from_disk(bomb)

    # _write_state_file rejects '..' traversal just like _read_state_file.
    sub = tmp_path / 'sub'
    sub.mkdir()
    with pytest.raises(ValueError, match=r'parent traversal|\.\.'):
        model._write_state_file(
            {'h_hindcast': ok, 'c_hindcast': ok, 'h_forecast': ok, 'c_forecast': ok},
            sub / '..' / 'escape.npz',
        )


@pytest.mark.unit
def test_tester_evaluate_seq_length_zero_lead_time_seven(tmp_path: Path) -> None:
    """BaseTester.evaluate supports seq_length=0, lead_time=7, predict_last_n=7."""
    import pandas as pd

    from openhydronet.model.datasetzoo.multimet import SampleIndexer
    from openhydronet.model.evaluation import tester as tester_mod
    from openhydronet.model.evaluation.tester import RegressionTester
    from openhydronet.model.run import eval_run

    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict.update(
        {
            'model': 'handoff_forecast_lstm',
            'nan_handling_method': 'none',
            'seq_length': 0,
            'lead_time': 7,
            'predict_last_n': 7,
            'forecast_overlap': 0,
            'batch_size': 1,
            'loss': 'mse',
            'metrics': [],
            'log_n_figures': 0,
            'device': 'cpu',
            'test_start_date': '01/01/2012',
            'test_end_date': '02/01/2012',
        }
    )
    cfg = Config(cfg_dict, dev_mode=True)
    with (
        patch('openhydronet.model.datautils.scaler.Scaler.load'),
        patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale'),
    ):
        model = HandoffForecastLSTM(cfg).eval()
    ckpt = tmp_path / 'model_epoch001.pt'
    torch.save(model.state_dict(), ckpt)
    state_path = tmp_path / 'state_us_03338780.npz'
    zeros = np.zeros((1, 1, cfg.hidden_size), dtype=np.float32)
    np.savez(
        state_path,
        h_hindcast=zeros,
        c_hindcast=zeros,
        h_forecast=zeros,
        c_forecast=zeros,
    )
    cfg.hot_start_path = str(state_path)

    issue_dates = pd.date_range('2012-01-01', periods=2, freq='1D')
    batches = [
        {
            'basin_index': torch.tensor([0], dtype=torch.int64),
            'date': pd.date_range(d, periods=7, freq='1D').to_numpy()[None, :],
            'x_s': torch.zeros(1, len(cfg.static_attributes)),
            'x_d_hindcast': {
                'pr_day_gridmet': torch.empty(1, 0, 1),
                'tmmn_day_gridmet': torch.empty(1, 0, 1),
            },
            'x_d_forecast': {
                'pr_day_gridmet': torch.zeros(1, 7, 1),
                'tmmn_day_gridmet': torch.zeros(1, 7, 1),
            },
            'y': torch.ones(1, 7, 1),
        }
        for d in issue_dates
    ]

    class _FakeLoader:
        def __init__(self) -> None:
            self.dataset = MagicMock(
                _basins=['us_03338780'],
                _sample_index=SampleIndexer(
                    (
                        ('basin', np.array([0, 0], dtype=np.int64)),
                        ('date', np.array([0, 1], dtype=np.int64)),
                    )
                ),
                lead_time=7,
                min_lead_time=1,
            )
            self.dataset.scaler.unscale.side_effect = lambda ds: ds

        def __iter__(self):
            return iter(batches)

        def __len__(self) -> int:
            return len(batches)

    captured_xrs = []
    orig_build = RegressionTester._build_basin_xarray

    def _spy_build(self, y_hat, y, dates):
        ds = orig_build(self, y_hat, y, dates)
        captured_xrs.append(ds)
        return ds

    fake_loader = _FakeLoader()
    with (
        patch('openhydronet.model.datautils.scaler.Scaler.load'),
        patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale'),
        patch.object(
            RegressionTester,
            '_get_dataset_all',
            return_value=fake_loader.dataset,
        ),
        patch.object(RegressionTester, '_calc_exclude_basins', return_value=[]),
        patch.object(tester_mod, 'MultimetDataLoader', return_value=fake_loader),
        patch.object(RegressionTester, '_build_basin_xarray', new=_spy_build),
    ):
        eval_run(cfg, run_dir=tmp_path, period='test', epoch=1)

    assert len(captured_xrs) == 1
    assert captured_xrs[0]['streamflow_sim'].shape == (2, 7)
    assert list(captured_xrs[0]['time_step'].to_numpy()) == [1, 2, 3, 4, 5, 6, 7]


@pytest.mark.unit
@patch('openhydronet.model.datautils.scaler.Scaler.load')
@patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale')
def test_npz_header_bomb_forged_size_and_dtypes(
    _mock_check: MagicMock,  # noqa: PT019
    _mock_load: MagicMock,  # noqa: PT019
    tmp_path: Path,
) -> None:
    """Reject .npy header bombs, forged zip sizes, overflow, & longdouble."""
    cfg = Config(get_base_cfg(tmp_path), dev_mode=True)
    model = HandoffForecastLSTM(cfg)
    ok = np.zeros((1, 1, cfg.hidden_size), dtype=np.float32)

    # 1. Tiny .npz whose .npy header claims shape=(100_000_000,), dtype='<f4'.
    hdr = b"{'descr': '<f4', 'fortran_order': False, 'shape': (100000000,), }"
    hdr += b' ' * ((16 - (10 + len(hdr) + 1) % 16) % 16) + b'\n'
    truncated_npy = b'\x93NUMPY\x01\x00' + struct.pack('<H', len(hdr)) + hdr
    hdr_bomb = tmp_path / 'hdr_bomb.npz'
    with zipfile.ZipFile(hdr_bomb, 'w', compression=zipfile.ZIP_STORED) as zf:
        zf.writestr('h_hindcast.npy', truncated_npy)
    with pytest.raises(ValueError, match='declared payload size'):
        model.load_state_from_disk(hdr_bomb)

    # 2. Forged info.file_size smaller than actual deflated payload.
    forged_buf = io.BytesIO()
    with zipfile.ZipFile(
        forged_buf, 'w', compression=zipfile.ZIP_DEFLATED
    ) as zf:
        zf.writestr('h_hindcast.npy', b'\x00' * 8192)
    raw = forged_buf.getvalue().replace(
        struct.pack('<I', 8192), struct.pack('<I', 4)
    )
    forged = tmp_path / 'forged.npz'
    forged.write_bytes(raw)
    with (
        patch.object(basemodel, '_MAX_STATE_FILE_BYTES', 512),
        pytest.raises(ValueError, match='Invalid or corrupted'),
    ):
        model.load_state_from_disk(forged)
    # Directly verify cumulative chunked byte cap even when info.file_size == 4.
    small = tmp_path / 'small.npz'
    with zipfile.ZipFile(small, 'w', compression=zipfile.ZIP_STORED) as zf:
        zf.writestr('h_hindcast.npy', b'abcd')
    with (
        patch.object(basemodel, '_MAX_STATE_FILE_BYTES', 512),
        patch.object(
            zipfile.ZipFile,
            'open',
            return_value=io.BytesIO(b'\x00' * 1024),
        ),
        pytest.raises(ValueError, match='uncompressed size'),
    ):
        model.load_state_from_disk(small)

    # 3. float64 value overflowing float32 raises ValueError (no NaN/inf leak).
    ovf = np.full((1, 1, cfg.hidden_size), 1e308, dtype=np.float64)
    ovf_path = tmp_path / 'ovf.npz'
    np.savez(
        ovf_path, h_hindcast=ovf, c_hindcast=ovf, h_forecast=ok, c_forecast=ok
    )
    with pytest.raises(ValueError, match='non-finite'):
        model.load_state_from_disk(ovf_path)

    # 4. Non-native big-endian float32 ('>f4') normalizes and decodes cleanly.
    be = np.full((1, 1, cfg.hidden_size), 1.25, dtype='>f4')
    be_path = tmp_path / 'be.npz'
    np.savez(
        be_path, h_hindcast=be, c_hindcast=be, h_forecast=be, c_forecast=be
    )
    model.load_state_from_disk(be_path)
    h_hind, h_fore = model._decode_preloaded_lstm_states(  # noqa: SLF001
        device=torch.device('cpu'), dtype=torch.float32
    )
    assert h_hind is not None
    assert h_fore is not None
    assert torch.allclose(h_hind[0], torch.full((1, 1, cfg.hidden_size), 1.25))

    # 5. Extended-precision longdouble (>8 bytes) is rejected cleanly.
    if np.dtype(np.longdouble).itemsize > 8:
        ld = np.ones((1, 1, cfg.hidden_size), dtype=np.longdouble)
        ld_path = tmp_path / 'ld.npz'
        np.savez(
            ld_path, h_hindcast=ld, c_hindcast=ld, h_forecast=ok, c_forecast=ok
        )
        with pytest.raises(ValueError, match='extended-precision'):
            model.load_state_from_disk(ld_path)


@pytest.mark.unit
@pytest.mark.parametrize('with_hindcast_only', [False, True])
@pytest.mark.parametrize('predict_last_n', [7, 8])
def test_mean_embedding_seq_length_zero_with_forecast_overlap_eval_parity(
    tmp_path: Path,
    with_hindcast_only: bool,  # noqa: FBT001
    predict_last_n: int,
) -> None:
    """MeanEmbedding hot-start seq_length=0 trims overlap and matches cold."""
    torch.manual_seed(0)
    cold_seq, lead_time, overlap = 5, 7, 2
    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict.update(
        {
            'model': 'mean_embedding_forecast_lstm',
            'nan_handling_method': 'masked_mean',
            'seq_length': cold_seq,
            'lead_time': lead_time,
            'forecast_overlap': cold_seq,
            'predict_last_n': predict_last_n,
            'n_distributions': 1,
            'batch_size': 1,
            'loss': 'mse',
            'metrics': [],
            'log_n_figures': 0,
            'device': 'cpu',
            'test_start_date': '01/01/2012',
            'test_end_date': '02/01/2012',
            'hindcast_inputs': (
                {'cpc': ['cpc_p'], 'hres': ['hres_p']}
                if with_hindcast_only
                else {'hres': ['hres_p']}
            ),
            'forecast_inputs': {'hres': ['hres_p']},
        }
    )
    cold_cfg = Config(cfg_dict, dev_mode=True)
    with (
        patch('openhydronet.model.datautils.scaler.Scaler.load'),
        patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale'),
    ):
        model = MeanEmbeddingForecastLSTM(cold_cfg).eval()

    x_s = torch.randn(1, len(cold_cfg.static_attributes))
    hres_full = torch.randn(1, cold_seq + lead_time, 1)
    cpc_hind = torch.randn(1, cold_seq, 1)
    cold_data = {
        'x_s': x_s,
        'x_d_hindcast': (
            {'cpc_p': cpc_hind, 'hres_p': hres_full[:, :cold_seq, :]}
            if with_hindcast_only
            else {'hres_p': hres_full[:, :cold_seq, :]}
        ),
        'x_d_forecast': {'hres_p': hres_full},
    }
    state_path = tmp_path / 'state_us_03338780.npz'
    with torch.no_grad():
        model.save_state(cold_data, state_path)
        expected = model(cold_data)['y_hat'][:, -lead_time:, :].numpy()

    ckpt = tmp_path / 'model_epoch001.pt'
    torch.save(model.state_dict(), ckpt)

    hot_cfg = Config(
        {
            **cfg_dict,
            'seq_length': 0,
            'forecast_overlap': overlap,
            'hot_start_path': str(state_path),
        },
        dev_mode=True,
    )
    # Multimet supplies 0 hindcast and (overlap + lead_time) forecast steps.
    batch = {
        'basin_index': torch.tensor([0], dtype=torch.int64),
        'date': (
            pd.date_range('2012-01-01', periods=lead_time, freq='1D')
            .to_numpy()[None, :]
        ),
        'x_s': x_s,
        'x_d_hindcast': (
            {'cpc_p': torch.empty(1, 0, 1), 'hres_p': torch.empty(1, 0, 1)}
            if with_hindcast_only
            else {'hres_p': torch.empty(1, 0, 1)}
        ),
        'x_d_forecast': {'hres_p': hres_full[:, -(overlap + lead_time) :, :]},
        'y': torch.zeros(1, lead_time, 1),
    }

    class _FakeLoader:
        def __init__(self) -> None:
            self.dataset = MagicMock(
                _basins=['us_03338780'],
                _sample_index=SampleIndexer(
                    (
                        ('basin', np.array([0], dtype=np.int64)),
                        ('date', np.array([0], dtype=np.int64)),
                    )
                ),
                lead_time=lead_time,
                min_lead_time=1,
            )
            self.dataset.scaler.unscale.side_effect = lambda ds: ds

        def __iter__(self):
            return iter([batch])

        def __len__(self) -> int:
            return 1

    captured = []
    orig_build = RegressionTester._build_basin_xarray  # noqa: SLF001

    def _spy(
        self: RegressionTester, y_hat: object, y: object, dates: object
    ) -> object:
        ds = orig_build(self, y_hat, y, dates)
        captured.append(ds)
        return ds

    loader = _FakeLoader()
    with (
        patch('openhydronet.model.datautils.scaler.Scaler.load'),
        patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale'),
        patch.object(
            RegressionTester, '_get_dataset_all', return_value=loader.dataset
        ),
        patch.object(RegressionTester, '_calc_exclude_basins', return_value=[]),
        patch.object(tester_mod, 'MultimetDataLoader', return_value=loader),
        patch.object(RegressionTester, '_build_basin_xarray', new=_spy),
    ):
        eval_run(hot_cfg, run_dir=tmp_path, period='test', epoch=1)

    assert len(captured) == 1
    sim = captured[0]['streamflow_sim'].to_numpy()
    assert sim.shape == (1, lead_time)
    np.testing.assert_allclose(sim, expected[:, :, 0], atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize('head', ['regression', 'cmal'])
def test_mean_embedding_seq_length_zero_lead_time_zero(
    tmp_path: Path, head: str
) -> None:
    """MeanEmbedding forward and _calc_lstm handle T=0 without calling LSTM."""
    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict.update(
        {
            'model': 'MeanEmbeddingForecastLSTM',
            'seq_length': 0,
            'lead_time': 0,
            'forecast_overlap': 2,
            'head': head,
            'loss': 'cmal' if head == 'cmal' else 'mse',
            'n_distributions': 1,
        }
    )
    cfg = Config(cfg_dict, dev_mode=True)
    with (
        patch('openhydronet.model.datautils.scaler.Scaler.load'),
        patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale'),
    ):
        model = MeanEmbeddingForecastLSTM(cfg).eval()

    data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.empty(1, 0, 1),
            'tmmn_day_gridmet': torch.empty(1, 0, 1),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.randn(1, 2, 1),
            'tmmn_day_gridmet': torch.randn(1, 2, 1),
        },
        'x_s': torch.randn(1, len(cfg.static_attributes)),
    }
    state_path = tmp_path / f'state_{head}.npz'
    h_init = np.full((1, 1, cfg.hidden_size), 1.5, dtype=np.float32)
    np.savez(
        state_path,
        h_hindcast=h_init,
        c_hindcast=h_init,
        h_forecast=h_init,
        c_forecast=h_init,
    )

    for use_hot_start in (False, True):
        if use_hot_start:
            model.load_state_from_disk(state_path)
        else:
            model.reset_state()
        with torch.no_grad():
            out = model(data)
        if head == 'regression':
            assert out['y_hat'].shape == (1, 0, 1)
        else:
            assert out['mu'].shape[:2] == (1, 0)
            assert out['b'].shape[:2] == (1, 0)
            assert out['tau'].shape[:2] == (1, 0)
            assert out['pi'].shape[:2] == (1, 0)

    if head == 'regression':
        empty_emb = torch.empty(2, 0, 16, dtype=torch.float64)
        static_emb = torch.empty(2, 16, dtype=torch.float64)
        given_state = (
            torch.ones(1, 2, cfg.hidden_size, dtype=torch.float64),
            torch.full((1, 2, cfg.hidden_size), 2.0, dtype=torch.float64),
        )
        with patch.object(
            model.hindcast_lstm,
            'forward',
            side_effect=AssertionError('LSTM should not be called for T=0'),
        ):
            out_only = model._calc_lstm(  # noqa: SLF001
                model.hindcast_lstm, empty_emb, static_emb
            )
            assert out_only.shape == (2, 0, cfg.hidden_size)
            assert out_only.dtype == torch.float64

            out_cold, (h_c, c_c) = model._calc_lstm(  # noqa: SLF001
                model.hindcast_lstm, empty_emb, static_emb, return_state=True
            )
            assert out_cold.shape == (2, 0, cfg.hidden_size)
            assert h_c.shape == (1, 2, cfg.hidden_size)
            assert h_c.dtype == torch.float64
            assert torch.equal(h_c, torch.zeros_like(h_c))
            assert torch.equal(c_c, torch.zeros_like(c_c))

            _, (h_g, c_g) = model._calc_lstm(  # noqa: SLF001
                model.hindcast_lstm,
                empty_emb,
                static_emb,
                initial_state=given_state,
                return_state=True,
            )
            assert h_g is given_state[0]
            assert c_g is given_state[1]


@pytest.mark.unit
@pytest.mark.parametrize(
    ('model_cls', 'model_name'),
    [
        (MeanEmbeddingForecastLSTM, 'MeanEmbeddingForecastLSTM'),
        (HandoffForecastLSTM, 'HandoffForecastLSTM'),
    ],
)
@pytest.mark.parametrize('seq_length', [0, 6])
def test_compiled_hot_start_inference_mode_state_switching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_cls: type[basemodel.BaseModel],
    model_name: str,
    seq_length: int,
) -> None:
    """torch.compile works with hot-start state decoding in inference_mode."""
    cfg_dict = get_base_cfg(tmp_path)
    cfg_dict.update(
        {
            'model': model_name,
            'seq_length': seq_length,
            'lead_time': 4,
            'forecast_overlap': 2,
            'hidden_size': 8,
            'state_handoff_network': {
                'type': 'fc',
                'hiddens': [8],
                'activation': ['relu'],
                'dropout': 0.0,
            },
            'hindcast_embedding': {
                'type': 'fc',
                'hiddens': [8],
                'activation': ['relu'],
                'dropout': 0.0,
            },
            'forecast_embedding': {
                'type': 'fc',
                'hiddens': [8],
                'activation': ['relu'],
                'dropout': 0.0,
            },
            'statics_embedding': {
                'type': 'fc',
                'hiddens': [8],
                'activation': ['relu'],
                'dropout': 0.0,
            },
        }
    )
    cfg = Config(cfg_dict, dev_mode=True)
    with (
        patch('openhydronet.model.datautils.scaler.Scaler.load'),
        patch('openhydronet.model.datautils.scaler.Scaler.check_zero_scale'),
    ):
        eager = model_cls(cfg).eval()

    torch.manual_seed(0)
    data = {
        'x_d_hindcast': {
            'pr_day_gridmet': torch.randn(1, seq_length, 1),
            'tmmn_day_gridmet': torch.randn(1, seq_length, 1),
        },
        'x_d_forecast': {
            'pr_day_gridmet': torch.randn(1, 6, 1),
            'tmmn_day_gridmet': torch.randn(1, 6, 1),
        },
        'x_s': torch.randn(1, len(cfg.static_attributes)),
    }
    state_a = tmp_path / f'{model_name}_{seq_length}_a.npz'
    state_b = tmp_path / f'{model_name}_{seq_length}_b.npz'
    for path, val in ((state_a, 0.75), (state_b, -0.75)):
        arr = np.full((1, 1, cfg.hidden_size), val, dtype=np.float32)
        np.savez(
            path,
            h_hindcast=arr,
            c_hindcast=arr * 0.5,
            h_forecast=-arr,
            c_forecast=arr * 0.25,
        )

    try:
        # conftest.py disables Dynamo globally for speed; re-enable with the
        # compiler-free 'eager' backend so Dynamo tracing/guards actually run.
        monkeypatch.setattr(
            torch._dynamo.config, 'disable', False  # noqa: SLF001
        )
        monkeypatch.setattr(
            torch._dynamo.config, 'suppress_errors', False  # noqa: SLF001
        )
        torch._dynamo.reset()  # noqa: SLF001
        compiled = torch.compile(eager, backend='eager')
        outputs: dict[str, torch.Tensor] = {}
        for label, state_path in (
            ('none_0', None),
            ('state_a', state_a),
            ('state_b', state_b),
            ('none_1', None),
        ):
            if state_path is None:
                compiled.reset_state()
            else:
                compiled.load_state_from_disk(state_path)
            with torch.inference_mode():
                y_eager = eager(data)['y_hat'].clone()
                y_compiled = compiled(data)['y_hat'].clone()
            assert torch.isfinite(y_compiled).all()
            assert torch.allclose(y_compiled, y_eager, atol=1e-5), (
                f'{model_name} seq={seq_length} {label}: '
                f'max_diff={(y_compiled - y_eager).abs().max().item()}'
            )
            outputs[label] = y_compiled

        assert torch.allclose(outputs['none_0'], outputs['none_1'], atol=1e-6)
        assert not torch.allclose(
            outputs['state_a'], outputs['state_b'], atol=1e-4
        )
        assert not torch.allclose(
            outputs['none_0'], outputs['state_a'], atol=1e-4
        )

        # Cold path must not break in `_decode_preloaded_lstm_states`.
        eager.reset_state()
        torch._dynamo.reset()  # noqa: SLF001
        with torch.inference_mode():
            explained = torch._dynamo.explain(eager)(data)  # noqa: SLF001
        assert not any(
            '_decode_preloaded_lstm_states' in str(reason)
            for reason in explained.break_reasons
        )
    finally:
        torch._dynamo.reset()  # noqa: SLF001
