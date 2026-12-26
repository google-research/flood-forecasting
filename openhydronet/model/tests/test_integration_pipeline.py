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

"""Integration tests for OpenHydroNet training and evaluation pipeline."""

from pathlib import Path
import gc
import logging
import shutil
import sys
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

from openhydronet.model import run
from openhydronet.model.datasetzoo.caravan import load_caravan_timeseries_together
from openhydronet.model.evaluation import get_tester
from openhydronet.model.evaluation.evaluate import start_evaluation
from openhydronet.model.run import continue_run
from openhydronet.model.run import eval_run
from openhydronet.model.run import start_run
from openhydronet.model.training.train import start_training
from openhydronet.model.utils.config import Config


@pytest.fixture(scope='module')
def integration_data_env(tmp_path_factory: pytest.TempPathFactory):
    """Builds a temporary dynamic dataset environment using tutorial NetCDFs."""
    tmp_dir = tmp_path_factory.mktemp('hydrology_integration')
    base_path = Path(__file__).resolve().parents[3]
    nc_dir = base_path / 'tutorial' / 'Caravan-nc'
    train_basin_file = (
        base_path / 'tutorial' / 'basin-lists' / '5-basin-train.txt'
    )
    test_basin_file = (
        base_path / 'tutorial' / 'basin-lists' / '8-basin-test.txt'
    )

    with open(test_basin_file) as f:
        basins = [line.strip() for line in f if line.strip()]

    raw_features = ['total_precipitation_sum', 'temperature_2m_mean']
    ds = load_caravan_timeseries_together(
        nc_dir, basins=basins, target_features=raw_features, csv=False
    )
    ds = ds.rename(
        {
            'total_precipitation_sum': 'era5land_total_precipitation',
            'temperature_2m_mean': 'era5land_temperature_2m',
        }
    )
    lead_times = pd.to_timedelta(np.arange(8), unit='D')
    ds_forecast = ds.expand_dims(lead_time=lead_times).copy()

    dynamics_dir = tmp_dir / 'dynamics'
    era5_zarr = dynamics_dir / 'ERA5_LAND' / 'timeseries.zarr'
    era5_zarr.parent.mkdir(parents=True, exist_ok=True)
    ds_forecast.to_zarr(era5_zarr, consolidated=True)
    ds.close()
    ds_forecast.close()

    env_info = {
        'tmp_dir': str(tmp_dir),
        'nc_dir': str(nc_dir.resolve()),
        'dynamics_dir': str(dynamics_dir.resolve()),
        'train_basin_file': str(train_basin_file.resolve()),
        'test_basin_file': str(test_basin_file.resolve()),
    }

    yield env_info

    try:
        from openhydronet.model.datasetzoo.multimet import _open_zarr

        _open_zarr.cache_clear()
    except Exception:
        pass
    gc.collect()
    shutil.rmtree(tmp_dir)


def _get_base_config_dict(
    env_info: dict[str, str], exp_name: str, run_dir: str
) -> dict[str, Any]:
    """Generates standard baseline config dictionary using fixed seed."""
    return {
        'experiment_name': exp_name,
        'run_dir': run_dir,
        'dataset': 'multimet',
        'train_basin_file': env_info['train_basin_file'],
        'validation_basin_file': env_info['train_basin_file'],
        'test_basin_file': env_info['test_basin_file'],
        'targets_data_dir': env_info['nc_dir'],
        'statics_data_dir': env_info['nc_dir'],
        'dynamics_data_dir': env_info['dynamics_dir'],
        'train_start_date': '01/01/2000',
        'train_end_date': '01/03/2000',
        'validation_start_date': '01/01/2001',
        'validation_end_date': '31/03/2001',
        'test_start_date': '01/01/2001',
        'test_end_date': '31/03/2001',
        'hindcast_inputs': {
            'era5land': [
                'era5land_total_precipitation',
                'era5land_temperature_2m',
            ]
        },
        'forecast_inputs': {
            'era5land': [
                'era5land_total_precipitation',
                'era5land_temperature_2m',
            ]
        },
        'static_attributes': ['area', 'p_mean'],
        'target_variables': ['streamflow'],
        'model': 'mean_embedding_forecast_lstm',
        'hidden_size': 16,
        'head': 'regression',
        'output_activation': 'linear',
        'statics_embedding': {
            'type': 'fc',
            'hiddens': [32, 16],
            'activation': ['tanh', 'linear'],
            'dropout': 0.0,
        },
        'hindcast_embedding': {
            'type': 'fc',
            'hiddens': [32, 16],
            'activation': ['tanh', 'linear'],
            'dropout': 0.0,
        },
        'forecast_embedding': {
            'type': 'fc',
            'hiddens': [32, 16],
            'activation': ['tanh', 'linear'],
            'dropout': 0.0,
        },
        'seq_length': 30,
        'lead_time': 7,
        'forecast_overlap': 10,
        'timestep_counter': True,
        'output_dropout': 0.0,
        'compile': False,
        'device': 'cpu',
        'seed': 42,
        'loss': 'MSE',
        'optimizer': 'Adam',
        'epochs': 2,
        'save_weights_every': 1,
        'batch_size': 32,
        'initial_learning_rate': 0.001,
        'metrics': ['NSE', 'KGE', 'RMSE'],
        'predict_last_n': 8,
        'num_workers': 0,
        'validate_every': 1,
        'validate_n_random_basins': -1,
        'cache': {'enabled': False},
    }


@pytest.mark.slow
@pytest.mark.integration
def test_mean_embedding_forecast_lstm_regression_pipeline(
    integration_data_env, tmp_path
):
    """Integration test for MeanEmbeddingForecastLSTM with Regression."""
    run_dir = str(tmp_path / 'runs_mean_emb')
    cfg_dict = _get_base_config_dict(
        integration_data_env, 'test_mean_emb_reg', run_dir
    )
    cfg = Config(cfg_dict)

    # 1. Train model from scratch
    start_training(cfg)

    created_runs = list((tmp_path / 'runs_mean_emb').glob('*'))
    assert len(created_runs) == 1
    actual_run_dir = created_runs[0]

    # Verify artifacts and checkpoints
    assert (actual_run_dir / 'config.yml').is_file()
    assert (actual_run_dir / 'output.log').is_file()
    assert (actual_run_dir / 'train_data').is_dir()
    assert (actual_run_dir / 'model_epoch001.pt').is_file()
    assert (actual_run_dir / 'model_epoch002.pt').is_file()

    # 2. Run evaluation on test period
    start_evaluation(cfg=cfg, run_dir=actual_run_dir, epoch=2, period='test')

    test_eval_dir = actual_run_dir / 'test' / 'model_epoch002'
    assert test_eval_dir.is_dir()
    assert (test_eval_dir / 'test_results.zarr').is_dir()
    assert (test_eval_dir / 'test_metrics.csv').is_file()

    # Verify results contents and metrics values
    with xr.open_zarr(
        test_eval_dir / 'test_results.zarr', consolidated=False
    ) as ds_pred:
        assert 'streamflow_sim' in ds_pred
        assert 'streamflow_obs' in ds_pred
        sim_vals = ds_pred['streamflow_sim'].values
        assert np.all(np.isfinite(sim_vals)), 'Predictions contain NaNs or Infs'
        assert sim_vals.shape[0] == 8  # 8 basins

    # Read metrics summary CSV
    df_metrics = pd.read_csv(test_eval_dir / 'test_metrics.csv')
    assert len(df_metrics) == 8, 'Metrics missing for evaluated basins'
    assert 'NSE' in df_metrics.columns
    assert 'KGE' in df_metrics.columns
    assert 'RMSE' in df_metrics.columns
    assert not df_metrics['NSE'].isna().all(), 'NSE metrics are all NaN'
    assert np.all(np.isfinite(df_metrics['NSE'].values)), (
        'NSE contains non-finite values'
    )
    assert np.all(df_metrics['RMSE'].values >= 0.0), (
        'RMSE contains negative values'
    )


@pytest.mark.slow
@pytest.mark.integration
def test_handoff_forecast_lstm_cmal_pipeline(
    integration_data_env, tmp_path, caplog
):
    """End-to-end integration test for HandoffForecastLSTM with CMAL."""
    run_dir = str(tmp_path / 'runs_handoff_cmal')
    cfg_dict = _get_base_config_dict(
        integration_data_env, 'test_handoff_cmal', run_dir
    )
    cfg_dict.update(
        {
            'model': 'handoff_forecast_lstm',
            'head': 'cmal',
            'loss': 'CMAL',
            'n_distributions': 3,
            'n_samples': 5,
            'clip_gradient_norm': 1.0,
            'log_tensorboard': True,
            'log_loss_every_nth_update': 100,
            'state_handoff_network': {
                'type': 'fc',
                'hiddens': [32, 16],
                'activation': ['tanh', 'linear'],
                'dropout': 0.0,
            },
            'epochs': 1,
        }
    )
    cfg = Config(cfg_dict)

    # 1. Train CMAL model
    with caplog.at_level(logging.INFO):
        start_training(cfg)

    created_runs = list((tmp_path / 'runs_handoff_cmal').glob('*'))
    assert len(created_runs) == 1
    actual_run_dir = created_runs[0]

    assert (actual_run_dir / 'model_epoch001.pt').is_file()

    # Gradient diagnostics must reach both logging and TensorBoard even
    # when loss logging is sampled. Validation must not consume these metrics.
    assert 'Epoch 1 gradient clipped' in caplog.text
    assert 'median norm' in caplog.text
    events = EventAccumulator(str(actual_run_dir)).Reload()
    prefix = 'train/gradient_clipping/'
    stats = {
        name.removeprefix(prefix): events.Scalars(name)[0].value
        for name in events.Tags()['scalars']
        if name.startswith(prefix)
    }
    assert stats['checked_steps'] > 2
    assert stats['nonfinite_steps'] == 0
    assert stats['finite_steps'] == stats['checked_steps']
    assert stats['clipped_fraction'] == pytest.approx(
        stats['clipped_steps'] / stats['finite_steps']
    )
    assert 0 <= stats['norm_median'] <= stats['norm_p90'] <= stats['norm_p99']
    assert events.Scalars(prefix + 'norm_median')[0].step == 1

    # 2. Evaluate CMAL probabilistic model
    start_evaluation(cfg=cfg, run_dir=actual_run_dir, epoch=1, period='test')

    test_eval_dir = actual_run_dir / 'test' / 'model_epoch001'
    assert (test_eval_dir / 'test_results.zarr').is_dir()

    with xr.open_zarr(
        test_eval_dir / 'test_results.zarr', consolidated=False
    ) as ds_pred:
        assert 'streamflow_sim' in ds_pred
        sim_vals = ds_pred['streamflow_sim'].values
        assert np.all(np.isfinite(sim_vals)), (
            'CMAL predictions contain NaNs or Infs'
        )
        assert sim_vals.shape[0] == 8  # 8 basins


@pytest.mark.slow
@pytest.mark.integration
def test_continue_training_and_finetuning_pipeline(
    integration_data_env, tmp_path
):
    """Tests checkpoint resuming and freezing modules for fine-tuning."""
    run_dir = str(tmp_path / 'runs_finetune_base')
    cfg_dict = _get_base_config_dict(
        integration_data_env, 'test_finetune_base', run_dir
    )
    cfg_dict['epochs'] = 1
    cfg_dict['clip_gradient_norm'] = 1.0
    cfg = Config(cfg_dict)

    # 1. Initial 1-epoch training
    start_training(cfg)
    actual_run_dir = list((tmp_path / 'runs_finetune_base').glob('*'))[0]
    ckpt_epoch1 = actual_run_dir / 'model_epoch001.pt'
    assert ckpt_epoch1.is_file()

    # Record weights from epoch 1
    weights_epoch1 = torch.load(
        ckpt_epoch1, weights_only=True, map_location='cpu'
    )

    # 2. Test continue_run (train for 1 more epoch)
    continue_cfg_dict = _get_base_config_dict(
        integration_data_env, 'test_finetune_base', str(actual_run_dir.parent)
    )
    continue_cfg_dict.update(
        {
            'base_run_dir': str(actual_run_dir),
            'run_dir': str(actual_run_dir),
            'is_continue_training': True,
            'continue_from_epoch': 1,
            'epochs': 1,
            'clip_gradient_norm': 1.0,
        }
    )
    continue_cfg = Config(continue_cfg_dict)
    start_training(continue_cfg)

    continue_run_dir = actual_run_dir / 'continue_training_from_epoch001'
    assert continue_run_dir.is_dir()
    ckpt_epoch2 = continue_run_dir / 'model_epoch002.pt'
    assert ckpt_epoch2.is_file()
    weights_epoch2 = torch.load(
        ckpt_epoch2, weights_only=True, map_location='cpu'
    )

    # Weights must remain finite and update from epoch 1 to epoch 2
    for k in weights_epoch2:
        assert torch.all(torch.isfinite(weights_epoch2[k])), (
            f'Weight {k} contains NaN/Inf'
        )

    lstm_weights_updated = any(
        not torch.equal(weights_epoch1[k], weights_epoch2[k])
        for k in weights_epoch1
        if 'lstm' in k
    )
    assert lstm_weights_updated, (
        'LSTM weights did not update during continue_run'
    )

    # 3. Test finetune with frozen feature embeddings (only train head)
    finetune_dir = str(tmp_path / 'runs_finetune_child')
    finetune_cfg_dict = _get_base_config_dict(
        integration_data_env, 'test_finetuned', finetune_dir
    )
    finetune_cfg_dict.update(
        {
            'base_run_dir': str(actual_run_dir),
            'is_finetuning': True,
            'finetune_modules': ['head'],
            'epochs': 1,
            'clip_gradient_norm': 1.0,
        }
    )
    finetune_cfg = Config(finetune_cfg_dict)
    start_training(finetune_cfg)

    actual_finetune_dir = list((tmp_path / 'runs_finetune_child').glob('*'))[0]
    ckpt_finetuned = actual_finetune_dir / 'model_epoch001.pt'
    assert ckpt_finetuned.is_file()

    weights_finetuned = torch.load(
        ckpt_finetuned, weights_only=True, map_location='cpu'
    )

    # Static embedding and LSTM weights must remain FROZEN while head weights update
    head_updated = False
    for k in weights_finetuned:
        if 'static_embedding_fc' in k or 'hindcast_lstm' in k:
            assert torch.equal(weights_finetuned[k], weights_epoch1[k]), (
                f'Frozen parameter {k} changed during finetuning!'
            )
        elif 'head' in k:
            assert torch.all(torch.isfinite(weights_finetuned[k])), (
                f'Head parameter {k} contains NaN/Inf'
            )
            if not torch.equal(weights_finetuned[k], weights_epoch1[k]):
                head_updated = True
    assert head_updated, (
        'Unfrozen head parameters did not update during finetuning!'
    )

    # Resuming uses the restored epoch, whereas finetuning starts at epoch 1.
    # Frozen parameters have no gradients and must not prevent diagnostics.
    for directory, epoch in [
        (actual_run_dir, 1),
        (continue_run_dir, 2),
        (actual_finetune_dir, 1),
    ]:
        events = EventAccumulator(str(directory)).Reload()
        norms = events.Scalars('train/gradient_clipping/norm_median')
        assert len(norms) == 1
        assert norms[0].step == epoch
        assert np.isfinite(norms[0].value)
        counts = events.Scalars('train/gradient_clipping/checked_steps')
        assert counts[0].value > 0


@pytest.mark.slow
@pytest.mark.integration
def test_inference_mode_without_ground_truth(integration_data_env, tmp_path):
    """Tests evaluation in inference mode when observations are unavailable."""
    run_dir = str(tmp_path / 'runs_infer_mode')
    cfg_dict = _get_base_config_dict(
        integration_data_env, 'test_infer_mode', run_dir
    )
    cfg_dict['epochs'] = 1
    cfg_dict['tester_skip_obs_all_nan'] = False
    cfg = Config(cfg_dict)

    start_training(cfg)
    actual_run_dir = list((tmp_path / 'runs_infer_mode').glob('*'))[0]

    # Evaluate on test period without raising errors when unobserved
    start_evaluation(cfg=cfg, run_dir=actual_run_dir, epoch=1, period='test')
    test_eval_dir = actual_run_dir / 'test' / 'model_epoch001'
    assert (test_eval_dir / 'test_results.zarr').is_dir()

    with xr.open_zarr(
        test_eval_dir / 'test_results.zarr', consolidated=False
    ) as ds_pred:
        assert 'streamflow_sim' in ds_pred
        sim_vals = ds_pred['streamflow_sim'].values
        assert np.all(np.isfinite(sim_vals)), (
            'Inference predictions contain NaNs or Infs'
        )
        assert sim_vals.shape[0] == 8  # 8 basins


@pytest.mark.slow
@pytest.mark.integration
def test_numerical_determinism_with_fixed_seed(integration_data_env, tmp_path):
    """Verifies that runs with fixed seeds produce exact numerical equality."""
    run_dir_1 = str(tmp_path / 'runs_determ_1')
    run_dir_2 = str(tmp_path / 'runs_determ_2')

    cfg_dict_1 = _get_base_config_dict(
        integration_data_env, 'test_determ_1', run_dir_1
    )
    cfg_dict_1['epochs'] = 1
    cfg_dict_1['seed'] = 42

    cfg_dict_2 = _get_base_config_dict(
        integration_data_env, 'test_determ_2', run_dir_2
    )
    cfg_dict_2['epochs'] = 1
    cfg_dict_2['seed'] = 42

    cfg_1 = Config(cfg_dict_1)
    cfg_2 = Config(cfg_dict_2)

    start_training(cfg_1)
    start_training(cfg_2)

    actual_dir_1 = list((tmp_path / 'runs_determ_1').glob('*'))[0]
    actual_dir_2 = list((tmp_path / 'runs_determ_2').glob('*'))[0]

    weights_1 = torch.load(
        actual_dir_1 / 'model_epoch001.pt',
        weights_only=True,
        map_location='cpu',
    )
    weights_2 = torch.load(
        actual_dir_2 / 'model_epoch001.pt',
        weights_only=True,
        map_location='cpu',
    )

    # 1. Assert exact identical trained weights across all parameter layers
    assert set(weights_1.keys()) == set(weights_2.keys())
    for k in weights_1:
        assert torch.equal(weights_1[k], weights_2[k]), (
            f'Weights for {k} diverged between deterministic runs!'
        )

    # 2. Evaluate both models and assert identical predicted time series
    start_evaluation(cfg=cfg_1, run_dir=actual_dir_1, epoch=1, period='test')
    start_evaluation(cfg=cfg_2, run_dir=actual_dir_2, epoch=1, period='test')

    with (
        xr.open_zarr(
            actual_dir_1 / 'test' / 'model_epoch001' / 'test_results.zarr',
            consolidated=False,
        ) as ds_pred_1,
        xr.open_zarr(
            actual_dir_2 / 'test' / 'model_epoch001' / 'test_results.zarr',
            consolidated=False,
        ) as ds_pred_2,
    ):
        np.testing.assert_allclose(
            ds_pred_1['streamflow_sim'].values,
            ds_pred_2['streamflow_sim'].values,
            rtol=1e-5,
            atol=1e-5,
            err_msg='Evaluated predictions differed between identical seed runs!',
        )


@pytest.mark.slow
@pytest.mark.integration
def test_run_cli_entrypoints(integration_data_env, tmp_path):
    """Tests the openhydronet.model.run CLI entrypoints."""
    run_dir = str(tmp_path / 'runs_cli')
    cfg_dict = _get_base_config_dict(
        integration_data_env, 'test_cli_pipeline', run_dir
    )
    cfg_dict['epochs'] = 1
    cfg = Config(cfg_dict)

    # 1. start_run
    start_run(config=cfg, gpu=-1)
    actual_run_dir = list((tmp_path / 'runs_cli').glob('*'))[0]
    assert (actual_run_dir / 'model_epoch001.pt').is_file()

    # 2. eval_run
    eval_run(
        config=cfg,
        run_dir=actual_run_dir,
        period='test',
        epoch=1,
        gpu=-1,
    )
    assert (
        actual_run_dir / 'test' / 'model_epoch001' / 'test_results.zarr'
    ).is_dir()

    # 3. continue_run
    continue_run(run_dir=actual_run_dir, gpu=-1)
    continue_dir = actual_run_dir / 'continue_training_from_epoch001'
    assert continue_dir.is_dir()


def run_cli(argv: list[str]) -> None:
    """Run the ``openhydronet.model`` CLI in-process with the given arguments."""
    with patch.object(sys, 'argv', ['openhydronet.model', *argv]):
        run._main()  # noqa: SLF001


def _assimilation_config_dict() -> dict[str, Any]:
    return {
        'assimilation_components': {
            'static_embedding': {'regularization_weight': 0.01},
            'hindcast_embedding': {'regularization_weight': 0.01},
        },
        'assimilation_window': 10,
        'epochs': 5,
        'initial_learning_rate': 0.05,
        'loss': 'MSE',
    }


def _train_run_with_da_config(
    env_info: dict[str, str], root: Path, head: str
) -> Path:
    """Train one epoch with a DA block (DA off) and return the run directory."""
    cfg_dict = _get_base_config_dict(env_info, f'test_da_{head}', str(root))
    cfg_dict['epochs'] = 1
    # Figures are only logged for up to `validate_n_random_basins` basins.
    cfg_dict['log_n_figures'] = 1
    cfg_dict['validate_n_random_basins'] = 8
    cfg_dict['save_state'] = True
    cfg_dict['assimilation_config'] = _assimilation_config_dict()
    if head == 'cmal':
        cfg_dict.update(
            {
                'head': 'cmal',
                'loss': 'CMAL',
                'n_distributions': 3,
                'n_samples': 5,
            }
        )
    start_training(Config(cfg_dict))
    return next(root.glob('*'))


def _update_run_config(run_dir: Path, **updates: object) -> Config:
    """Update the run's config.yml (what the CLI reads) in place."""
    cfg = Config(run_dir / 'config.yml')
    cfg.update_config(updates)
    (run_dir / 'config.yml').unlink()  # dump_config refuses to overwrite.
    cfg.dump_config(run_dir)
    return cfg


def _evaluate_cli(run_dir: Path, *, assimilate: bool) -> Path:
    """Evaluate epoch 1 of the run through the CLI; return the results dir."""
    _update_run_config(run_dir, assimilate=assimilate)
    run_cli(['evaluate', '--run-dir', str(run_dir), '--epoch', '1'])
    return run_dir / 'test' / 'model_epoch001'


def _snapshot(paths: list[Path]) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in paths}


@pytest.fixture(scope='module')
def trained_regression_run(
    integration_data_env: dict[str, str],
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Train a regression run (one epoch) whose config carries a DA block."""
    root = tmp_path_factory.mktemp('runs_da_regression')
    return _train_run_with_da_config(integration_data_env, root, 'regression')


@pytest.fixture(scope='module')
def trained_cmal_run(
    integration_data_env: dict[str, str],
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Train a CMAL run (one epoch) whose config carries a DA block."""
    root = tmp_path_factory.mktemp('runs_da_cmal')
    return _train_run_with_da_config(integration_data_env, root, 'cmal')


@pytest.mark.slow
@pytest.mark.integration
def test_evaluation_with_data_assimilation(
    trained_regression_run: Path,
) -> None:
    """`evaluate` with `assimilate: true` writes separate, different results."""
    run_dir = trained_regression_run
    eval_dir = _evaluate_cli(run_dir, assimilate=False)
    # `evaluate` (not `infer`) writes metrics only; DA results are persisted
    # regardless of the mode because they are the point of running DA.
    assert not (eval_dir / 'test_results.zarr').exists()
    metrics_baseline = pd.read_csv(eval_dir / 'test_metrics.csv')
    figures = sorted(
        Path(Config(run_dir / 'config.yml').img_log_dir).rglob('*.png')
    )
    states = sorted((run_dir / 'hot_start_states').glob('state_*.npz'))
    assert figures
    assert states
    side_effects = _snapshot(figures + states)

    eval_dir = _evaluate_cli(run_dir, assimilate=True)

    da_results = eval_dir / 'test_results_data_assimilation.zarr'
    assert da_results.is_dir()
    df_metrics = pd.read_csv(eval_dir / 'test_metrics_data_assimilation.csv')
    assert len(df_metrics) == len(metrics_baseline) == 8
    assert np.all(np.isfinite(df_metrics['NSE'].to_numpy()))
    assert not np.allclose(
        df_metrics['NSE'].to_numpy(), metrics_baseline['NSE'].to_numpy()
    )
    # Non-DA artefacts are untouched; DA side effects use the suffix.
    pd.testing.assert_frame_equal(
        pd.read_csv(eval_dir / 'test_metrics.csv'), metrics_baseline
    )
    assert _snapshot(figures + states) == side_effects
    assert sorted(
        (run_dir / 'hot_start_states').glob('*_data_assimilation.npz')
    )
    assert any(
        'data_assimilation' in p.name
        for p in Path(figures[0]).parent.rglob('*.png')
    )

    # The assimilated series are finite, aligned with the observations and
    # differ from a baseline inference run.
    _update_run_config(run_dir, assimilate=False)
    run_cli(['infer', '--run-dir', str(run_dir), '--epoch', '1'])
    with (
        xr.open_zarr(eval_dir / 'test_results.zarr', consolidated=False) as ds,
        xr.open_zarr(da_results, consolidated=False) as ds_da,
    ):
        sim = ds['streamflow_sim'].to_numpy()
        sim_da = ds_da['streamflow_sim'].to_numpy()
        assert sim_da.shape == sim.shape
        assert np.all(np.isfinite(sim_da))
        np.testing.assert_array_equal(
            ds_da['streamflow_obs'].to_numpy(), ds['streamflow_obs'].to_numpy()
        )
        assert not np.allclose(sim_da, sim)


@pytest.mark.slow
@pytest.mark.integration
def test_data_assimilation_without_config_raises(
    integration_data_env: dict[str, str], tmp_path: Path
) -> None:
    """Requesting DA on a run without an assimilation_config fails loudly."""
    cfg_dict = _get_base_config_dict(
        integration_data_env, 'test_da_no_config', str(tmp_path / 'runs')
    )
    cfg_dict['epochs'] = 1
    start_training(Config(cfg_dict))
    run_dir = next((tmp_path / 'runs').glob('*'))

    with pytest.raises(ValueError, match='no assimilation_config'):
        _evaluate_cli(run_dir, assimilate=True)


@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize('da_loss', ['MSE', 'NSE'])
def test_cmal_evaluation_with_data_assimilation(
    trained_cmal_run: Path, da_loss: str
) -> None:
    """DA on a CMAL model samples from the assimilated outputs (any loss)."""
    run_dir = trained_cmal_run
    eval_dir = _evaluate_cli(run_dir, assimilate=False)
    metrics_baseline = pd.read_csv(eval_dir / 'test_metrics.csv')
    # The NSE assimilation loss needs per-basin target stds although the
    # training loss is CMAL (the shipped example config uses this combination).
    _update_run_config(
        run_dir,
        assimilation_config={**_assimilation_config_dict(), 'loss': da_loss},
    )

    eval_dir = _evaluate_cli(run_dir, assimilate=True)

    df_metrics = pd.read_csv(eval_dir / 'test_metrics_data_assimilation.csv')
    assert len(df_metrics) == 8
    assert np.all(np.isfinite(df_metrics['NSE'].to_numpy()))
    assert not np.allclose(
        df_metrics['NSE'].to_numpy(), metrics_baseline['NSE'].to_numpy()
    )
    with xr.open_zarr(
        eval_dir / 'test_results_data_assimilation.zarr', consolidated=False
    ) as ds:
        sim = ds['streamflow_sim']
        assert sim.sizes['samples'] == 5
        assert np.all(np.isfinite(sim.to_numpy()))


@pytest.mark.slow
@pytest.mark.integration
def test_evaluation_assimilate_flag_overrides_config(
    trained_regression_run: Path,
) -> None:
    """`--assimilate` runs DA despite the config saying `assimilate: false`."""
    run_dir = trained_regression_run
    _update_run_config(run_dir, assimilate=False)
    run_cli(
        ['evaluate', '--run-dir', str(run_dir), '--epoch', '1', '--assimilate']
    )
    eval_dir = run_dir / 'test' / 'model_epoch001'
    assert (eval_dir / 'test_results_data_assimilation.zarr').is_dir()
    assert (eval_dir / 'test_metrics_data_assimilation.csv').is_file()
    # The flag must not be written back into the run config.
    assert Config(run_dir / 'config.yml').assimilate is False


# Basin counts of the tutorial basin lists used by the DA fixtures.
N_TEST_BASINS = 8
N_VALIDATION_BASINS = 5  # The validation basin file is the train file.


def _da_zarr(eval_dir: Path) -> Path:
    return eval_dir / 'test_results_data_assimilation.zarr'


def _load_da_sim(eval_dir: Path) -> xr.DataArray:
    """Load the assimilated simulation into memory (the store may change)."""
    with xr.open_zarr(_da_zarr(eval_dir), consolidated=False) as ds:
        return ds['streamflow_sim'].load()


@pytest.mark.slow
@pytest.mark.integration
def test_evaluate_with_external_config_file_and_assimilate(
    trained_regression_run: Path,
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """`--config-file` supplies the DA block; the run config stays untouched.

    The run config is stripped of its DA block first, so DA can only come
    from the external file (`--config-file` replaces the run config in
    evaluate/infer). The block is restored afterwards for the other tests
    sharing the module fixture.
    """
    run_dir = trained_regression_run
    run_config = run_dir / 'config.yml'
    da_block = _assimilation_config_dict()
    request.addfinalizer(
        lambda: _update_run_config(run_dir, assimilation_config=da_block)
    )
    _update_run_config(run_dir, assimilate=False, assimilation_config=None)
    assert Config(run_config).assimilation_config is None
    before = run_config.read_bytes()

    external = Config(run_config)
    external.update_config(
        {
            'assimilate': True,
            'assimilation_config': {**da_block, 'epochs': 2},
        }
    )
    external.dump_config(tmp_path, 'external.yml')
    eval_dir = run_dir / 'test' / 'model_epoch001'
    shutil.rmtree(_da_zarr(eval_dir), ignore_errors=True)

    run_cli(
        [
            'evaluate',
            '--run-dir',
            str(run_dir),
            '--config-file',
            str(tmp_path / 'external.yml'),
            '--epoch',
            '1',
            '--assimilate',
        ]
    )
    assert _da_zarr(eval_dir).is_dir()
    assert (eval_dir / 'test_metrics_data_assimilation.csv').is_file()
    assert run_config.read_bytes() == before


@pytest.mark.slow
@pytest.mark.integration
def test_infer_with_data_assimilation(trained_regression_run: Path) -> None:
    """`infer --assimilate` writes finite assimilated series for all basins."""
    run_dir = trained_regression_run
    _update_run_config(run_dir, assimilate=False)
    basin_file = Path(Config(run_dir / 'config.yml').test_basin_file)
    with basin_file.open() as f:
        basins = sorted(line.strip() for line in f if line.strip())
    assert len(basins) == N_TEST_BASINS

    run_cli(
        ['infer', '--run-dir', str(run_dir), '--epoch', '1', '--assimilate']
    )

    eval_dir = run_dir / 'test' / 'model_epoch001'
    assert _da_zarr(eval_dir).is_dir()
    with xr.open_zarr(_da_zarr(eval_dir), consolidated=False) as ds:
        assert sorted(ds['basin'].to_numpy().tolist()) == basins
        sim = ds['streamflow_sim'].to_numpy()
        obs = ds['streamflow_obs'].to_numpy()
    assert np.isfinite(obs).any()
    assert np.all(np.isfinite(sim[np.isfinite(obs)]))


@pytest.mark.slow
@pytest.mark.integration
def test_data_assimilation_is_deterministic(
    trained_regression_run: Path,
) -> None:
    """Two DA evaluations of the same run give bit-identical simulations."""
    run_dir = trained_regression_run
    eval_dir = _evaluate_cli(run_dir, assimilate=True)
    first = _load_da_sim(eval_dir)

    eval_dir = _evaluate_cli(run_dir, assimilate=True)
    second = _load_da_sim(eval_dir)

    assert np.all(np.isfinite(first.to_numpy()))
    xr.testing.assert_identical(first, second)


@pytest.mark.slow
@pytest.mark.integration
def test_assimilate_validation_period(trained_regression_run: Path) -> None:
    """DA on the validation period writes metrics but no results store.

    This pins the current behaviour of the tester: the results zarr is only
    written for the test period, whatever the mode.
    """
    run_dir = trained_regression_run
    _update_run_config(run_dir, assimilate=False)
    run_cli(
        [
            'evaluate',
            '--run-dir',
            str(run_dir),
            '--period',
            'validation',
            '--epoch',
            '1',
            '--assimilate',
        ]
    )

    val_dir = run_dir / 'validation' / 'model_epoch001'
    assert (val_dir / 'validation_metrics_data_assimilation.csv').is_file()
    df_metrics = pd.read_csv(
        val_dir / 'validation_metrics_data_assimilation.csv'
    )
    assert len(df_metrics) == N_VALIDATION_BASINS
    assert not (val_dir / 'validation_results_data_assimilation.zarr').exists()


@pytest.mark.slow
@pytest.mark.integration
def test_assimilate_without_epoch_uses_last_checkpoint(
    trained_regression_run: Path,
) -> None:
    """Without `--epoch`, DA evaluates the last checkpoint of the run."""
    run_dir = trained_regression_run
    _update_run_config(run_dir, assimilate=False)
    last = max(run_dir.glob('model_epoch*.pt'))

    run_cli(['evaluate', '--run-dir', str(run_dir), '--assimilate'])

    eval_dir = run_dir / 'test' / last.stem
    assert eval_dir.name == 'model_epoch001'
    assert _da_zarr(eval_dir).is_dir()
    assert (eval_dir / 'test_metrics_data_assimilation.csv').is_file()


@pytest.mark.slow
@pytest.mark.integration
def test_evaluate_flag_false_skips_engine_despite_config(
    trained_regression_run: Path,
) -> None:
    """`evaluate(data_assimilation=False)` never calls the engine."""
    run_dir = trained_regression_run
    cfg = _update_run_config(run_dir, assimilate=True)
    tester = get_tester(
        cfg=cfg, run_dir=run_dir, period='test', init_model=True
    )
    assert tester.assimilation is not None

    with patch.object(
        tester.assimilation, 'assimilate', side_effect=AssertionError
    ) as mocked:
        tester.evaluate(epoch=1, data_assimilation=False)

    mocked.assert_not_called()
    eval_dir = run_dir / 'test' / 'model_epoch001'
    assert (eval_dir / 'test_metrics.csv').is_file()


@pytest.mark.slow
@pytest.mark.integration
def test_handoff_run_rejects_assimilation_before_loading_data(
    integration_data_env: dict[str, str], tmp_path: Path
) -> None:
    """A HandoffForecastLSTM run with a DA block fails fast with the flag."""
    cfg_dict = _get_base_config_dict(
        integration_data_env, 'test_da_handoff', str(tmp_path / 'runs')
    )
    cfg_dict.update(
        {
            'model': 'handoff_forecast_lstm',
            'epochs': 1,
            'state_handoff_network': {
                'type': 'fc',
                'hiddens': [32, 16],
                'activation': ['tanh', 'linear'],
                'dropout': 0.0,
            },
            'assimilation_config': _assimilation_config_dict(),
        }
    )
    start_training(Config(cfg_dict))
    run_dir = next((tmp_path / 'runs').glob('*'))

    with pytest.raises(ValueError, match='does not support data assimilation'):
        run_cli(
            [
                'evaluate',
                '--run-dir',
                str(run_dir),
                '--epoch',
                '1',
                '--assimilate',
            ]
        )
    assert not (run_dir / 'test').exists()
