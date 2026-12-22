# Copyright 2026 Google LLC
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

"""Unit and integration tests for local input fine-tuning."""

import logging
import os
import re
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
import yaml

from openhydronet.model.datasetzoo.multimet import (
    Multimet,
    _find_product_zarr_path,
)
from openhydronet.model.datautils.netcdf import find_product_netcdf_dir
from openhydronet.model.datautils.scaler import Scaler
from openhydronet.model.evaluation import get_tester
from openhydronet.model.modelzoo import get_model, load_model_weights
from openhydronet.model.run import continue_run, eval_run, finetune, start_run
from openhydronet.model.training.basetrainer import BaseTrainer
from openhydronet.model.utils.config import Config
from openhydronet.utils.file_paths import SCALER_ZARR_NAME

_BASINS = ['camels_01013500', 'camels_01022500']
_GLOBAL_HINDCAST = {
    'era5_land': ['era5land_total_precipitation', 'era5land_temperature_2m'],
    'cpc': ['cpc_precipitation'],
    'hres': ['hres_total_precipitation', 'hres_temperature_2m'],
}
_GLOBAL_FORECAST = {
    'hres': ['hres_total_precipitation', 'hres_temperature_2m'],
}
_DAYMET_BANDS = ['daymet_prcp', 'daymet_tmax', 'daymet_tmin']
_GEFS_BANDS = ['gefs_reforecast_apcp_sfc', 'gefs_reforecast_tmp_2m']


def _write_yml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding='utf-8')
    return path


def _create_synthetic_datasets(root: Path) -> dict[str, Path]:
    dates = pd.date_range('2000-01-01', '2000-06-30', freq='D')
    lead_times = pd.timedelta_range('1D', '7D', freq='D')
    rng = np.random.default_rng(42)

    data_dir = root / 'data'
    global_dyn, local_dyn = data_dir / 'global_dyn', data_dir / 'local_dyn'
    global_dyn.mkdir(parents=True)
    local_dyn.mkdir(parents=True)

    attr_path = data_dir / 'attributes.zarr'
    xr.Dataset(
        {
            'area': ('basin', np.array([100.0, 250.0], dtype=np.float32)),
            'p_mean': ('basin', np.array([3.2, 4.1], dtype=np.float32)),
        },
        coords={'basin': _BASINS},
    ).to_zarr(attr_path, mode='w')

    local_attr_path = data_dir / 'local_attributes.zarr'
    xr.Dataset(
        {
            'soil_depth': ('basin', np.array([1.5, 2.8], dtype=np.float32)),
            'geol_porosity': (
                'basin',
                np.array([0.12, 0.25], dtype=np.float32),
            ),
            'const_flag': ('basin', np.array([1.0, 1.0], dtype=np.float32)),
        },
        coords={'basin': _BASINS},
    ).to_zarr(local_attr_path, mode='w')

    sf_path = data_dir / 'streamflow.zarr'
    xr.Dataset(
        {
            'streamflow': (
                ('basin', 'date'),
                rng.uniform(0.5, 5.0, size=(len(_BASINS), len(dates))).astype(
                    np.float32
                ),
            )
        },
        coords={'basin': _BASINS, 'date': dates},
    ).to_zarr(sf_path, mode='w')

    products = [
        (global_dyn, 'ERA5_LAND', _GLOBAL_HINDCAST['era5_land'], False),
        (global_dyn, 'CPC', _GLOBAL_HINDCAST['cpc'], False),
        (global_dyn, 'HRES', _GLOBAL_FORECAST['hres'], True),
        (local_dyn, 'DAYMET', _DAYMET_BANDS, False),
        (local_dyn, 'GEFS_REFORECAST', _GEFS_BANDS, True),
    ]
    for parent, prod, bands, is_3d in products:
        pdir = parent / prod
        pdir.mkdir(parents=True)
        loc, scale = (2.0, 0.8) if parent == local_dyn else (1.0, 0.5)
        dims = ('basin', 'date', 'lead_time') if is_3d else ('basin', 'date')
        shape = (
            (len(_BASINS), len(dates), len(lead_times))
            if is_3d
            else (len(_BASINS), len(dates))
        )
        coords = (
            {'basin': _BASINS, 'date': dates, 'lead_time': lead_times}
            if is_3d
            else {'basin': _BASINS, 'date': dates}
        )
        xr.Dataset(
            {
                b: (dims, rng.normal(loc, scale, size=shape).astype(np.float32))
                for b in bands
            },
            coords=coords,
        ).to_zarr(pdir / 'timeseries.zarr', mode='w')

    all_basins = root / 'all_basins.txt'
    all_basins.write_text('\n'.join(_BASINS) + '\n', encoding='utf-8')
    single_basin = root / 'single_basin.txt'
    single_basin.write_text(_BASINS[0] + '\n', encoding='utf-8')
    return {
        'attr_path': attr_path,
        'local_attr_path': local_attr_path,
        'sf_path': sf_path,
        'global_dyn_dir': global_dyn,
        'local_dyn_dir': local_dyn,
        'all_basins_file': all_basins,
        'single_basin_file': single_basin,
    }


def _make_base_cfg(
    run_dir: Path, paths: dict[str, Path] | None = None
) -> dict[str, object]:
    emb = {'type': 'fc', 'hiddens': [8], 'activation': ['tanh'], 'dropout': 0.0}
    cfg: dict[str, object] = {
        'experiment_name': 'pretrain_global',
        'run_dir': str(run_dir),
        'dataset': 'multimet',
        'model': 'mean_embedding_forecast_lstm',
        'head': 'regression',
        'loss': 'mse',
        'device': 'cpu',
        'seed': 42,
        'compile': False,
        'epochs': 1,
        'batch_size': 16,
        'optimizer': 'Adam',
        'initial_learning_rate': 0.001,
        'seq_length': 10,
        'lead_time': 3,
        'forecast_overlap': 10,
        'predict_last_n': 3,
        'hidden_size': 16,
        'statics_embedding': emb,
        'hindcast_embedding': emb,
        'forecast_embedding': emb,
        'target_variables': ['streamflow'],
        'static_attributes': ['area', 'p_mean'],
        'hindcast_inputs': dict(_GLOBAL_HINDCAST),
        'forecast_inputs': dict(_GLOBAL_FORECAST),
        'nan_handling_method': 'masked_mean',
        'train_start_date': '01/01/2000',
        'train_end_date': '30/04/2000',
        'validation_start_date': '01/05/2000',
        'validation_end_date': '31/05/2000',
        'test_start_date': '01/05/2000',
        'test_end_date': '30/06/2000',
        'validate_every': 1,
        'validate_n_random_basins': 2,
        'metrics': ['NSE'],
    }
    if paths is not None:
        cfg.update(
            {
                'train_basin_file': str(paths['all_basins_file']),
                'validation_basin_file': str(paths['all_basins_file']),
                'test_basin_file': str(paths['all_basins_file']),
                'statics_data_dir': str(paths['attr_path']),
                'targets_data_dir': str(paths['sf_path']),
                'dynamics_data_dir': str(paths['global_dyn_dir']),
            }
        )
    return cfg


def _make_run_cfg(
    tmp_path: Path, name: str, paths: dict[str, Path], **overrides: object
) -> Config:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return Config({**_make_base_cfg(run_dir, paths), **overrides})


def _ft_cfg(
    paths: dict[str, Path],
    base_run_dir: Path,
    run_dir: Path,
    **overrides: object,
) -> dict[str, object]:
    return {
        'base_run_dir': str(base_run_dir),
        'run_dir': str(run_dir),
        'epochs': 2,
        'initial_learning_rate': 0.01,
        'train_basin_file': str(paths['single_basin_file']),
        'validation_basin_file': str(paths['single_basin_file']),
        'test_basin_file': str(paths['single_basin_file']),
        **overrides,
    }


def _copy_zarr_with_nan(
    src: Path, dst: Path, var: str, loc: dict | None = None
) -> Path:
    shutil.copytree(src, dst)
    ds = xr.open_zarr(dst).load()
    if loc is None:
        ds[var][:] = np.nan
    else:
        ds[var].loc[loc] = np.nan
    ds.to_zarr(dst, mode='w')
    return dst


def _assert_scaler_matches(
    ft_scaler: xr.Dataset,
    raw_ds: xr.Dataset,
    variables: list[str] | tuple[str, ...],
    *,
    rtol: float = 1e-4,
) -> None:
    for var in variables:
        np.testing.assert_allclose(
            float(ft_scaler[var].sel(parameter='center').values),
            float(np.nanmean(raw_ds[var].values)),
            rtol=rtol,
        )
        np.testing.assert_allclose(
            float(ft_scaler[var].sel(parameter='scale').values),
            float(np.nanstd(raw_ds[var].values)),
            rtol=rtol,
        )


def _assert_eval_finite(
    run_dir: Path, *, epoch: int = 2, check_zarr: bool = False
) -> None:
    eval_run(
        Config(run_dir / 'config.yml'),
        run_dir=run_dir,
        period='test',
        epoch=epoch,
        gpu=-1,
    )
    eval_dir = run_dir / 'test' / f'model_epoch{epoch:03d}'
    assert np.isfinite(pd.read_csv(eval_dir / 'test_metrics.csv')['NSE']).all()
    if check_zarr:
        ds = xr.open_zarr(
            eval_dir / 'test_results.zarr', consolidated=False
        ).load()
        assert np.isfinite(ds['streamflow_sim'].values).all()


@pytest.fixture(scope='module')
def synthetic_ft_env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Module-scoped synthetic Zarr stores and one pretrained global run."""
    root = tmp_path_factory.mktemp('local_ft_env')
    paths = _create_synthetic_datasets(root)
    pretrain_cfg = _write_yml(
        root / 'pretrain.yml', _make_base_cfg(root / 'runs', paths)
    )
    start_run(Config(pretrain_cfg), gpu=-1)
    base_run_dir = next((root / 'runs').glob('pretrain_global*'))
    return {
        'paths': paths,
        'base_run_dir': base_run_dir,
        'base_ckpt': torch.load(
            base_run_dir / 'model_epoch001.pt', weights_only=True
        ),
        'base_scaler': xr.open_zarr(base_run_dir / SCALER_ZARR_NAME).load(),
    }


@pytest.fixture(scope='module')
def base_model_ckpt(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Module-scoped minimal scaler and base checkpoint for fast unit tests."""
    run_dir = tmp_path_factory.mktemp('base_unit_ckpt')
    ds = xr.Dataset(
        {
            'streamflow': (
                ('basin', 'date'),
                np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32),
            ),
            'area': (('basin',), np.array([100.0, 200.0], dtype=np.float32)),
            'p_mean': (('basin',), np.array([3.0, 5.0], dtype=np.float32)),
        },
        coords={
            'basin': _BASINS,
            'date': pd.date_range('2000-01-01', periods=2, freq='D'),
        },
    )
    scaler = Scaler(scaler_dir=run_dir, calculate_scaler=True, dataset=ds)
    scaler.scaler = scaler.scaler.compute()
    scaler.save()

    cfg_dict = _make_base_cfg(run_dir)
    model = get_model(Config(cfg_dict)).eval()
    ckpt_path = run_dir / 'model_epoch001.pt'
    torch.save(model.state_dict(), ckpt_path)
    return {
        'run_dir': run_dir,
        'cfg_dict': cfg_dict,
        'ckpt_path': ckpt_path,
        'state_dict': model.state_dict(),
    }


@pytest.fixture(scope='module')
def ft_local_run(
    synthetic_ft_env: dict, tmp_path_factory: pytest.TempPathFactory
) -> dict:
    """Module-scoped local dynamic fine-tune run shared by resume/eval tests."""
    root = tmp_path_factory.mktemp('ft_local_run')
    paths = synthetic_ft_env['paths']
    cfg_dict = _ft_cfg(
        paths,
        synthetic_ft_env['base_run_dir'],
        root / 'runs',
        experiment_name='ft_local_only',
        dynamics_data_dir=[
            str(paths['global_dyn_dir']),
            str(paths['local_dyn_dir']),
        ],
        hindcast_inputs={**_GLOBAL_HINDCAST, 'daymet': _DAYMET_BANDS},
        forecast_inputs={**_GLOBAL_FORECAST, 'gefs_reforecast': _GEFS_BANDS},
        finetune_modules={
            'hindcast_embeddings_fc': ['daymet'],
            'forecast_embeddings_fc': ['gefs_reforecast'],
        },
    )
    finetune(_write_yml(root / 'ft_local.yml', cfg_dict), gpu=-1)
    ft_dir = next((root / 'runs').glob('ft_local_only*'))
    return {'dir': ft_dir, 'cfg_dict': cfg_dict}


@pytest.mark.integration
def test_local_dynamic_finetune_scaler_and_weights(
    synthetic_ft_env: dict, ft_local_run: dict
) -> None:
    """Local dynamic fine-tuning extends scaler and updates only new heads."""
    paths = synthetic_ft_env['paths']
    base_ckpt = synthetic_ft_env['base_ckpt']
    base_scaler = synthetic_ft_env['base_scaler']
    ft_dir = ft_local_run['dir']

    ft_ep1 = torch.load(ft_dir / 'model_epoch001.pt', weights_only=True)
    ft_ep2 = torch.load(ft_dir / 'model_epoch002.pt', weights_only=True)

    ft_scaler = xr.open_zarr(ft_dir / SCALER_ZARR_NAME).load()
    for base_var in base_scaler.data_vars:
        xr.testing.assert_equal(ft_scaler[base_var], base_scaler[base_var])
    for prod, variables, sel in [
        (
            'DAYMET',
            _DAYMET_BANDS,
            {'basin': [_BASINS[0]], 'date': slice('2000-01-01', '2000-05-03')},
        ),
        (
            'GEFS_REFORECAST',
            _GEFS_BANDS,
            {
                'basin': [_BASINS[0]],
                'date': slice('2000-01-01', '2000-05-03'),
                'lead_time': slice(pd.Timedelta(days=1), pd.Timedelta(days=3)),
            },
        ),
    ]:
        raw = (
            xr.open_zarr(paths['local_dyn_dir'] / prod / 'timeseries.zarr')
            .sel(**sel)
            .load()
        )
        _assert_scaler_matches(ft_scaler, raw, variables)

    for key, base_val in base_ckpt.items():
        assert torch.equal(base_val, ft_ep2[key])
    for key in (
        'hindcast_embeddings_fc.daymet.net.0.weight',
        'forecast_embeddings_fc.gefs_reforecast.net.0.weight',
    ):
        assert not torch.allclose(ft_ep1[key], ft_ep2[key])


@pytest.mark.integration
def test_local_dynamic_finetune_continue_and_eval(
    ft_local_run: dict, tmp_path: Path
) -> None:
    """Continuing a fine-tuned run honors updated freeze masks and evaluates."""
    ft_dir = ft_local_run['dir']
    ft_ep2 = torch.load(ft_dir / 'model_epoch002.pt', weights_only=True)
    daymet_key = 'hindcast_embeddings_fc.daymet.net.0.weight'

    resume_yml = _write_yml(
        tmp_path / 'resume.yml',
        {
            'epochs': 1,
            'finetune_modules': {
                'forecast_embeddings_fc': ['gefs_reforecast'],
                'head': True,
            },
        },
    )
    continue_run(ft_dir, config_file=resume_yml, gpu=-1)
    ft_ep3 = torch.load(
        ft_dir / 'continue_training_from_epoch002' / 'model_epoch003.pt',
        weights_only=True,
    )
    assert torch.equal(ft_ep2[daymet_key], ft_ep3[daymet_key])
    assert not torch.equal(
        ft_ep2['head.net.0.weight'], ft_ep3['head.net.0.weight']
    )
    _assert_eval_finite(ft_dir, epoch=2, check_zarr=True)


@pytest.mark.integration
def test_local_dynamic_finetune_with_static_and_head_unfrozen(
    synthetic_ft_env: dict, ft_local_run: dict, tmp_path: Path
) -> None:
    """Unfreezing static_embedding_fc and head keeps LSTMs frozen."""
    base_ckpt = synthetic_ft_env['base_ckpt']
    cfg_dict = {
        **ft_local_run['cfg_dict'],
        'run_dir': str(tmp_path / 'runs'),
        'experiment_name': 'ft_local_static_head',
        'epochs': 1,
        'finetune_modules': {
            'hindcast_embeddings_fc': ['daymet'],
            'forecast_embeddings_fc': ['gefs_reforecast'],
            'static_embedding_fc': True,
            'head': True,
        },
    }
    finetune(_write_yml(tmp_path / 'ft_static_head.yml', cfg_dict), gpu=-1)
    ft_dir = next((tmp_path / 'runs').glob('ft_local_static_head*'))
    ft_ckpt = torch.load(ft_dir / 'model_epoch001.pt', weights_only=True)
    assert torch.equal(
        base_ckpt['hindcast_lstm.weight_ih_l0'],
        ft_ckpt['hindcast_lstm.weight_ih_l0'],
    )
    assert not torch.equal(
        base_ckpt['head.net.0.weight'], ft_ckpt['head.net.0.weight']
    )
    assert not torch.equal(
        base_ckpt['static_embedding_fc.net.0.weight'],
        ft_ckpt['static_embedding_fc.net.0.weight'],
    )


@pytest.mark.unit
@pytest.mark.parametrize('lazy_load', [False, True])
def test_multimet_masked_mean_allows_partial_local_product_record(
    synthetic_ft_env: dict, tmp_path: Path, *, lazy_load: bool
) -> None:
    """Retain samples under masked_mean when a local product has early NaNs."""
    paths = synthetic_ft_env['paths']
    mut_local = tmp_path / 'local_dyn'
    _copy_zarr_with_nan(
        paths['local_dyn_dir'] / 'DAYMET' / 'timeseries.zarr',
        mut_local / 'DAYMET' / 'timeseries.zarr',
        'daymet_prcp',
        {'date': slice('2000-01-01', '2000-01-30')},
    )
    common = {
        'lazy_load': lazy_load,
        'dynamics_data_dir': [str(paths['global_dyn_dir']), str(mut_local)],
        'hindcast_inputs': {
            'era5_land': _GLOBAL_HINDCAST['era5_land'],
            'daymet': _DAYMET_BANDS,
        },
    }
    ds_masked = Multimet(
        cfg=_make_run_cfg(tmp_path, f'partial_{lazy_load}', paths, **common),
        is_train=True,
        period='train',
    )
    ds_global = Multimet(
        cfg=_make_run_cfg(
            tmp_path,
            f'global_{lazy_load}',
            paths,
            **{
                **common,
                'hindcast_inputs': {'era5_land': _GLOBAL_HINDCAST['era5_land']},
            },
        ),
        is_train=True,
        period='train',
    )
    ds_strict = Multimet(
        cfg=_make_run_cfg(
            tmp_path,
            f'strict_{lazy_load}',
            paths,
            **{**common, 'nan_handling_method': None},
        ),
        is_train=True,
        period='train',
    )
    assert len(ds_masked) == len(ds_global)
    assert len(ds_strict) < len(ds_masked)


@pytest.mark.unit
def test_finetune_scaler_extension_lazy_nan_and_custom_normalization(
    synthetic_ft_env: dict, tmp_path: Path
) -> None:
    """Verify lazy extension, constant custom_normalization, and all-NaN error."""
    paths = synthetic_ft_env['paths']
    mut_local = tmp_path / 'local_dyn'
    shutil.copytree(paths['local_dyn_dir'] / 'DAYMET', mut_local / 'DAYMET')
    ft_common = {
        'is_finetuning': True,
        'base_run_dir': str(synthetic_ft_env['base_run_dir']),
        'dynamics_data_dir': [str(paths['global_dyn_dir']), str(mut_local)],
        'hindcast_inputs': {**_GLOBAL_HINDCAST, 'daymet': _DAYMET_BANDS},
    }

    cfg_lazy = _make_run_cfg(
        tmp_path,
        'ft_lazy',
        paths,
        **ft_common,
        lazy_load=True,
        train_basin_file=str(paths['single_basin_file']),
        statics_data_dir=[
            str(paths['attr_path']),
            str(paths['local_attr_path']),
        ],
        local_static_attributes={'local_survey': ['const_flag']},
        custom_normalization={
            'const_flag': {'centering': 'none', 'scaling': 'none'}
        },
    )
    ds_lazy = Multimet(
        cfg=cfg_lazy, is_train=True, period='train', compute_scaler=False
    )
    assert {'daymet_prcp', 'const_flag'} <= set(ds_lazy.scaler.scaler.data_vars)

    daymet_zarr = mut_local / 'DAYMET' / 'timeseries.zarr'
    daymet_ds = xr.open_zarr(daymet_zarr).load()
    daymet_ds['daymet_prcp'][:] = np.nan
    daymet_ds.to_zarr(daymet_zarr, mode='w')

    cfg_nan = _make_run_cfg(tmp_path, 'ft_nan', paths, **ft_common)
    with pytest.raises(
        ValueError, match=r'NaN or Inf values found.*daymet_prcp'
    ):
        Multimet(
            cfg=cfg_nan, is_train=True, period='train', compute_scaler=False
        )
    with pytest.raises(
        ValueError,
        match=r'Fine-tuning evaluation dataset contains features.*missing from scaler',
    ):
        Multimet(
            cfg=cfg_nan, is_train=False, period='test', compute_scaler=False
        )


@pytest.mark.unit
@pytest.mark.parametrize('nan_method', ['MASKED_MEAN', 'attention'])
def test_local_static_nan_tolerance_case_insensitive_and_attention(
    synthetic_ft_env: dict, tmp_path: Path, nan_method: str
) -> None:
    """Basins with NaN local_static_attributes are retained under MASKED_MEAN/attention."""
    paths = synthetic_ft_env['paths']
    mut_local_attr = _copy_zarr_with_nan(
        paths['local_attr_path'],
        tmp_path / 'local_attributes.zarr',
        'soil_depth',
        {'basin': _BASINS[0]},
    )
    cfg = _make_run_cfg(
        tmp_path,
        f'run_{nan_method}',
        paths,
        nan_handling_method=nan_method,
        statics_data_dir=[str(paths['attr_path']), str(mut_local_attr)],
        local_static_attributes={'local_survey': ['soil_depth']},
        custom_normalization={
            'soil_depth': {'centering': 'none', 'scaling': 'none'}
        },
    )
    ds = Multimet(cfg=cfg, is_train=True, period='train')
    assert set(ds._sample_index.get_column('basin').tolist()) == {0, 1}  # noqa: SLF001


@pytest.mark.unit
def test_handoff_model_rejects_local_static_attributes(
    synthetic_ft_env: dict, base_model_ckpt: dict, tmp_path: Path
) -> None:
    """HandoffForecastLSTM rejects local_static_attributes in trainer, tester, and get_model."""
    paths = synthetic_ft_env['paths']
    cfg_dict = _make_base_cfg(tmp_path / 'handoff_run', paths)
    cfg_dict.update(
        {
            'model': 'handoff_forecast_lstm',
            'nan_handling_method': None,
            'hindcast_inputs': ['era5land_total_precipitation'],
            'forecast_inputs': ['hres_total_precipitation'],
            'state_handoff_network': {
                'type': 'fc',
                'hiddens': [8],
                'activation': ['tanh'],
                'dropout': 0.0,
            },
            'local_static_attributes': ['soil_depth'],
        }
    )
    cfg = Config(cfg_dict)
    match = (
        r"Model 'handoff_forecast_lstm' \(HandoffForecastLSTM\) does not "
        r"support 'local_static_attributes'.*mean_embedding_forecast_lstm"
    )
    with pytest.raises(ValueError, match=match):
        BaseTrainer(cfg).initialize_training()
    with pytest.raises(ValueError, match=match):
        get_tester(
            cfg,
            run_dir=base_model_ckpt['run_dir'],
            period='test',
            init_model=False,
        )
    with pytest.raises(ValueError, match=match):
        get_model(cfg)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('overrides', 'expected_err', 'match'),
    [
        (
            {'forecast_inputs': {'gefs_reforecast': _GEFS_BANDS}},
            ValueError,
            r"Product 'hres' moved from 'shared_embeddings_fc' in checkpoint "
            r"to 'hindcast_embeddings_fc'",
        ),
        (
            {
                'hindcast_embedding': {
                    'type': 'fc',
                    'hiddens': [16, 8],
                    'activation': ['tanh', 'tanh'],
                    'dropout': 0.0,
                }
            },
            RuntimeError,
            r'Missing keys|size mismatch',
        ),
        (
            {
                'hindcast_inputs': {
                    **_GLOBAL_HINDCAST,
                    'era5_land': ['era5land_total_precipitation'],
                }
            },
            RuntimeError,
            r'size mismatch',
        ),
    ],
)
def test_load_model_weights_rejects_migration_and_architecture_mismatch(
    base_model_ckpt: dict,
    overrides: dict,
    expected_err: type[Exception],
    match: str,
) -> None:
    """Reject prefix migration, layer depth changes, and band count changes."""
    cfg = Config({**base_model_ckpt['cfg_dict'], **overrides})
    with pytest.raises(expected_err, match=match):
        load_model_weights(
            get_model(cfg),
            base_model_ckpt['ckpt_path'],
            device='cpu',
            allow_new_embeddings=True,
        )


@pytest.mark.unit
def test_load_model_weights_core_strictness_and_local_static_prefix(
    base_model_ckpt: dict, tmp_path: Path
) -> None:
    """Enforce strict core keys while allowing local statics sharing forcing names."""
    cfg_dict = base_model_ckpt['cfg_dict']
    state_dict = base_model_ckpt['state_dict']
    model = get_model(Config(cfg_dict))

    for name, state, match in [
        (
            'missing.pt',
            {
                k: v
                for k, v in state_dict.items()
                if k != 'hindcast_lstm.weight_ih_l0'
            },
            'Missing keys',
        ),
        (
            'unexpected.pt',
            {**state_dict, 'unexpected_module.weight': torch.zeros(4, 4)},
            'Unexpected keys',
        ),
    ]:
        p = tmp_path / name
        torch.save(state, p)
        with pytest.raises(RuntimeError, match=match):
            load_model_weights(
                model, p, device='cpu', allow_new_embeddings=True
            )

    same_name_static = {
        **cfg_dict,
        'local_static_attributes': {'hres': ['soil_depth', 'geol_porosity']},
    }
    newly_init, dropped = load_model_weights(
        get_model(Config(same_name_static)),
        base_model_ckpt['ckpt_path'],
        device='cpu',
        allow_new_embeddings=True,
    )
    assert ('local_static_embeddings_fc', 'hres') in newly_init
    assert dropped == set()


@pytest.mark.unit
def test_freeze_model_parts_rejects_frozen_newly_initialized_embedding(
    base_model_ckpt: dict,
) -> None:
    """Leaving a freshly added product embedding frozen raises with YAML hint."""
    cfg_dict = {
        **base_model_ckpt['cfg_dict'],
        'is_finetuning': True,
        'base_run_dir': str(base_model_ckpt['run_dir']),
        'hindcast_inputs': {**_GLOBAL_HINDCAST, 'daymet': _DAYMET_BANDS},
        'finetune_modules': {'head': True},
    }
    trainer = object.__new__(BaseTrainer)
    trainer.cfg = Config(cfg_dict)
    trainer.device = torch.device('cpu')
    trainer.model = get_model(trainer.cfg)
    trainer._load_model_weights(  # noqa: SLF001
        base_model_ckpt['ckpt_path'], allow_new_embeddings=True
    )
    with pytest.raises(
        ValueError,
        match=(
            r"Embedding 'hindcast_embeddings_fc\.daymet' is not in the base "
            r'checkpoint.*hindcast_embeddings_fc: \[daymet\]'
        ),
    ):
        trainer._freeze_model_parts()  # noqa: SLF001


@pytest.mark.unit
def test_product_resolution_precedence_cloud_fallback_and_security_guards(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Local Zarr > local NetCDF > cloud GCS; block traversal and symlink escapes."""
    global_dir, local_dir = tmp_path / 'global_dyn', tmp_path / 'local_dyn'
    (global_dir / 'ERA5_LAND' / 'timeseries.zarr').mkdir(parents=True)
    (local_dir / 'DAYMET' / 'timeseries.zarr').mkdir(parents=True)

    assert (
        _find_product_zarr_path(
            ['gs://caravan-multimet/v1.1', local_dir], 'DAYMET'
        )
        == local_dir / 'DAYMET' / 'timeseries.zarr'
    )
    assert (
        _find_product_zarr_path(
            ['gs://caravan-multimet/v1.1', local_dir], 'ERA5_LAND'
        )
        == 'gs://caravan-multimet/v1.1/ERA5_LAND/timeseries.zarr'
    )

    missing_dir = tmp_path / 'nonexistent_local_dir'
    with pytest.raises(
        FileNotFoundError,
        match=re.escape(f'Dynamics data path not found: {missing_dir}'),
    ):
        _find_product_zarr_path(
            ['gs://caravan-multimet/v1.1', missing_dir], 'CPC'
        )

    second_local_dir = tmp_path / 'second_local_dir'
    (second_local_dir / 'DAYMET' / 'timeseries.zarr').mkdir(parents=True)
    with caplog.at_level(logging.WARNING):
        dup = _find_product_zarr_path([local_dir, second_local_dir], 'DAYMET')
    assert dup == local_dir / 'DAYMET' / 'timeseries.zarr'
    assert "Product 'DAYMET' found in multiple local directories" in caplog.text

    # Local NetCDF product takes precedence over speculative GCS path
    nc_root = tmp_path / 'nc_dyn'
    nc_prod_dir = nc_root / 'LOCAL_RADAR'
    nc_prod_dir.mkdir(parents=True)
    xr.Dataset(
        {
            'local_radar_rain': (
                ('basin', 'date'),
                np.ones((2, 5), dtype=np.float32),
            )
        },
        coords={
            'basin': _BASINS,
            'date': pd.date_range('2000-01-01', periods=5, freq='D'),
        },
    ).to_netcdf(nc_prod_dir / 'all.nc')
    ds_probe = object.__new__(Multimet)
    ds_probe._dynamics_data_path = ['gs://caravan-multimet/v1.1', nc_root]  # noqa: SLF001
    ds_probe._basins = list(_BASINS)  # noqa: SLF001
    ds_probe.lead_time = 1
    loaded = ds_probe._load_dynamic_features(  # noqa: SLF001
        kind='hindcast',
        features=['local_radar_rain'],
        product_bands={'LOCAL_RADAR': ['local_radar_rain']},
        require_lead_time=False,
    )
    assert 'local_radar_rain' in loaded[0].data_vars

    # Misspelled local product falling through to GCS mentions checked local roots
    with (
        patch(
            'openhydronet.model.datasetzoo.multimet._open_zarr',
            side_effect=FileNotFoundError('not on gcs'),
        ),
        pytest.raises(
            FileNotFoundError,
            match=rf'not found in local dynamics_data_dir.*{re.escape(str(nc_root))}',
        ),
    ):
        ds_probe._load_dynamic_features(  # noqa: SLF001
            kind='hindcast',
            features=['typoprod_rain'],
            product_bands={'TYPOPROD': ['typoprod_rain']},
            require_lead_time=False,
        )

    for bad_product in (
        '../escape',
        'foo/bar',
        r'foo\bar',
        '..',
        '/abs',
        'ERA5?alt=media',
        'ERA5#frag',
        '___',
        'CON',
    ):
        with pytest.raises(ValueError, match='Invalid product name'):
            _find_product_zarr_path(local_dir, bad_product)
        with pytest.raises(ValueError, match='Invalid product name'):
            find_product_netcdf_dir(local_dir, bad_product)

    # Escaping symlink timeseries.zarr inside exact or case-folded dir is blocked
    if os.name == 'posix':
        outside_zarr = tmp_path / 'outside_secret.zarr'
        outside_zarr.mkdir()
        (outside_zarr / '.zgroup').write_text('{}', encoding='utf-8')
        sym_root = tmp_path / 'sym_dyn'
        for subdir_name in ('ERA5_LAND', 'cpc_alt'):
            prod_dir = sym_root / subdir_name
            prod_dir.mkdir(parents=True)
            (prod_dir / 'timeseries.zarr').symlink_to(outside_zarr)
        for prod_name in ('ERA5_LAND', 'CPC_ALT'):
            with pytest.raises(
                FileNotFoundError, match='No Zarr store or NetCDF directory'
            ):
                _find_product_zarr_path(sym_root, prod_name)


@pytest.mark.unit
def test_local_static_embedding_residual_preserves_epoch0_predictions(
    base_model_ckpt: dict, tmp_path: Path
) -> None:
    """Zero-initialized local static embeddings preserve step-0 predictions."""
    base_cfg_dict = base_model_ckpt['cfg_dict']
    base_cfg = Config(base_cfg_dict)
    base_model = get_model(base_cfg).eval()
    base_model.load_state_dict(base_model_ckpt['state_dict'])

    local_model = get_model(
        Config(
            {
                **base_cfg_dict,
                'run_dir': str(tmp_path / 'epoch0_local'),
                'base_run_dir': str(base_model_ckpt['run_dir']),
                'is_finetuning': True,
                'local_static_attributes': {
                    'local_survey': ['soil_depth', 'geol_porosity']
                },
            }
        )
    )
    load_model_weights(
        local_model,
        base_model_ckpt['ckpt_path'],
        device='cpu',
        allow_new_embeddings=True,
    )
    local_model.eval()

    gen = torch.Generator().manual_seed(7)
    base_batch = {
        'x_s': torch.randn(3, 2, generator=gen),
        'x_d_hindcast': {
            n: torch.randn(3, base_cfg.seq_length, 1, generator=gen)
            for g in base_cfg.hindcast_inputs.values()
            for n in g
        },
        'x_d_forecast': {
            n: torch.randn(
                3, base_cfg.seq_length + base_cfg.lead_time, 1, generator=gen
            )
            for g in base_cfg.forecast_inputs.values()
            for n in g
        },
    }
    valid_batch = {
        **base_batch,
        'x_s_local': {
            'soil_depth': torch.randn(3, 1, generator=gen) * 10.0,
            'geol_porosity': torch.randn(3, 1, generator=gen) * 10.0,
        },
    }
    nan_batch = {
        **base_batch,
        'x_s_local': {
            'soil_depth': torch.tensor([[1.0], [float('nan')], [float('nan')]]),
            'geol_porosity': torch.tensor([[2.0], [3.0], [float('nan')]]),
        },
    }
    with torch.no_grad():
        y_base = base_model(base_batch)['y_hat']
        assert torch.allclose(
            local_model(valid_batch)['y_hat'], y_base, atol=1e-6, rtol=1e-6
        )
        assert torch.allclose(
            local_model(nan_batch)['y_hat'], y_base, atol=1e-6, rtol=1e-6
        )


@pytest.mark.integration
def test_local_static_attributes_finetune_and_zero_init(
    synthetic_ft_env: dict,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify local_static_attributes scaler extension, warning, and FT."""
    paths = synthetic_ft_env['paths']
    base_ckpt = synthetic_ft_env['base_ckpt']
    local_attr_ds = xr.open_zarr(paths['local_attr_path']).load()

    ft_cfg = _ft_cfg(
        paths,
        synthetic_ft_env['base_run_dir'],
        tmp_path / 'runs',
        experiment_name='ft_local_static',
        statics_data_dir=[
            str(paths['attr_path']),
            str(paths['local_attr_path']),
        ],
        local_static_attributes={
            'local_survey': ['soil_depth', 'geol_porosity']
        },
        finetune_modules={
            'local_static_embeddings_fc': ['local_survey'],
            'head': True,
        },
    )
    with caplog.at_level(logging.WARNING):
        finetune(_write_yml(tmp_path / 'ft_static.yml', ft_cfg), gpu=-1)
    assert 'across ALL basins present in statics_data_dir' in caplog.text
    assert 'PUB' in caplog.text

    ft_dir = next((tmp_path / 'runs').glob('ft_local_static*'))
    ft_ep1 = torch.load(ft_dir / 'model_epoch001.pt', weights_only=True)
    ft_ep2 = torch.load(ft_dir / 'model_epoch002.pt', weights_only=True)

    ft_scaler = xr.open_zarr(ft_dir / SCALER_ZARR_NAME).load()
    _assert_scaler_matches(
        ft_scaler, local_attr_ds, ('soil_depth', 'geol_porosity'), rtol=1e-5
    )
    assert torch.equal(
        base_ckpt['static_embedding_fc.net.0.weight'],
        ft_ep2['static_embedding_fc.net.0.weight'],
    )
    local_key = 'local_static_embeddings_fc.local_survey.net.0.weight'
    assert torch.isfinite(ft_ep2[local_key]).all()
    assert not torch.allclose(ft_ep1[local_key], ft_ep2[local_key])
    _assert_eval_finite(ft_dir, epoch=2)
