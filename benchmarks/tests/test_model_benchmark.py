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

"""Unit tests for ``benchmarks.model``."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from benchmarks import model as model_bench
from benchmarks.model import (
    DEFAULT_STATIC_ATTRIBUTES,
    VALID_ARCHITECTURES,
    ModelBenchSpec,
    _assert_no_fallback_or_imputation,
    _benchmark_state_handoff_for_model,
    _benchmark_warm_start_convergence,
    _build_base_config_dict,
    _can_reuse_pretrained_run,
    _copy_trained_run_for_eval,
    _evaluate_forcing_pair_rows,
    _get_current_rss_mb,
    _measure_basin_hot_vs_cold,
    _metric_series,
    _non_negative_delta,
    _resolve_architecture,
    _run_hot_start_basin_loop,
    _sanitize_json,
    _summarize_comparison_frame,
    _train_fresh_run,
    benchmark_architectures,
    benchmark_hot_start,
    compare_forcings,
    main,
    parse_args,
    run_benchmark,
)
from benchmarks.tests.conftest import symlink_or_skip, write_zarr_v2
from openhydronet.model.utils.config import Config

pytestmark = pytest.mark.unit

_TWO_BASINS = 2
_TWO_HOT_START_MODELS = 2
_THREE_ARCHS = 3
_FOUR_MEM_MODES = 4
_HOT_START_TOL = 1e-5
_RSS_COLS = ('rss_before_mb', 'rss_after_mb', 'rss_delta_mb', 'cuda_peak_mb')
_REMOVED_COLS = ('tracemalloc_peak_mb', 'limit_n_basins_supported')


def _common_kwargs(env: dict[str, Path], out_dir: Path) -> dict[str, Any]:
    """Return shared benchmark kwargs for the synthetic fixture."""
    return {
        'canonical_multimet_dir': env['can_dir'],
        'caravan_dir': env['caravan_dir'],
        'basin_file': env['basin_file'],
        'output_dir': out_dir,
        'seq_length': 4,
        'lead_time': 2,
        'hidden_size': 8,
        'batch_size': 8,
        'epochs': 1,
        'seed': 42,
        'train_start_date': '06/04/2018',
        'train_end_date': '12/04/2018',
        'test_start_date': '06/04/2018',
        'test_end_date': '14/04/2018',
    }


def _save_fixture_zarr(ds: xr.Dataset, path: Path) -> None:
    """Create parent directories and persist a clean float32 Zarr v2 store."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_zarr_v2(ds, path)


@pytest.fixture(scope='module')
def synthetic_benchmark_env(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Path]:
    """Create one shared deterministic Caravan + MultiMet Zarr env."""
    root = tmp_path_factory.mktemp('model_benchmark_fixture')
    basins = ['hysets_01010000', 'hysets_01020000']
    dates = pd.date_range('2018-04-01', '2018-04-18', freq='1D')
    lead_times = np.array(
        [np.timedelta64(i, 'D') for i in range(1, 5)], dtype='timedelta64[ns]'
    )

    rng = np.random.default_rng(12345)
    n_b, n_d, n_l = len(basins), len(dates), len(lead_times)

    basin_file = root / 'basins.txt'
    basin_file.write_text('\n'.join(basins) + '\n', encoding='utf-8')

    caravan_dir = root / 'caravan'
    sf_vals = (
        2.0
        + np.sin(np.linspace(0.0, 4.0 * np.pi, n_d))[None, :]
        + rng.uniform(0.1, 0.5, size=(n_b, n_d))
    ).astype(np.float32)
    _save_fixture_zarr(
        xr.Dataset(
            data_vars={'streamflow': (('basin', 'date'), sf_vals)},
            coords={'basin': basins, 'date': dates},
        ),
        caravan_dir / 'streamflow.zarr',
    )

    attr_vars = {
        attr: (
            ('basin',),
            np.array([10.0 + i, 20.0 + i], dtype=np.float32),
        )
        for i, attr in enumerate(DEFAULT_STATIC_ATTRIBUTES)
    }
    _save_fixture_zarr(
        xr.Dataset(data_vars=attr_vars, coords={'basin': basins}),
        caravan_dir / 'attributes.zarr',
    )

    can_dir = root / 'canonical_multimet'
    rec_dir = root / 'reconstructed_multimet'
    cpc_can = rng.uniform(0.5, 10.0, size=(n_b, n_d)).astype(np.float32)
    imerg_can = rng.uniform(0.5, 12.0, size=(n_b, n_d)).astype(np.float32)

    for base_dir, delta in ((can_dir, 0.0), (rec_dir, 0.15)):
        _save_fixture_zarr(
            xr.Dataset(
                data_vars={
                    'cpc_precipitation': (
                        ('basin', 'date'),
                        (cpc_can + delta).astype(np.float32),
                    )
                },
                coords={'basin': basins, 'date': dates},
            ),
            base_dir / 'CPC' / 'timeseries.zarr',
        )
        _save_fixture_zarr(
            xr.Dataset(
                data_vars={
                    'imerg_precipitation': (
                        ('basin', 'date'),
                        (imerg_can + delta * 1.5).astype(np.float32),
                    )
                },
                coords={'basin': basins, 'date': dates},
            ),
            base_dir / 'IMERG' / 'timeseries.zarr',
        )
        hres_vars = {}
        for j, vname in enumerate(
            (
                'hres_total_precipitation',
                'hres_temperature_2m',
                'hres_surface_pressure',
                'hres_surface_net_solar_radiation',
                'hres_surface_net_thermal_radiation',
            )
        ):
            base_arr = (
                (j + 1) * 5.0
                + np.cos(np.linspace(0.0, 3.0 * np.pi, n_d))[None, :, None]
                + np.arange(n_l, dtype=np.float32)[None, None, :] * 0.2
                + np.arange(n_b, dtype=np.float32)[:, None, None] * 0.5
            ).astype(np.float32)
            hres_vars[vname] = (
                ('basin', 'date', 'lead_time'),
                (base_arr + delta).astype(np.float32),
            )
        _save_fixture_zarr(
            xr.Dataset(
                data_vars=hres_vars,
                coords={
                    'basin': basins,
                    'date': dates,
                    'lead_time': lead_times,
                },
            ),
            base_dir / 'HRES' / 'timeseries.zarr',
        )

    return {
        'basin_file': basin_file,
        'caravan_dir': caravan_dir,
        'can_dir': can_dir,
        'rec_dir': rec_dir,
    }


@pytest.fixture(scope='module')
def arch_benchmark_result(
    synthetic_benchmark_env: dict[str, Path],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """Run ``benchmark_architectures`` once and share trained checkpoints."""
    out_dir = tmp_path_factory.mktemp('arch_benchmark_out')
    return benchmark_architectures(
        reconstructed_multimet_dir=synthetic_benchmark_env['rec_dir'],
        architectures=list(VALID_ARCHITECTURES),
        **_common_kwargs(synthetic_benchmark_env, out_dir),
    )


def test_assert_no_fallback_or_imputation_rejects_violations(
    synthetic_benchmark_env: dict[str, Path], tmp_path: Path
) -> None:
    """Verify union_mapping fallback and silent basin skipping are rejected."""
    spec = ModelBenchSpec(
        canonical_multimet_dir=synthetic_benchmark_env['can_dir'],
        caravan_dir=synthetic_benchmark_env['caravan_dir'],
        basin_file=synthetic_benchmark_env['basin_file'],
    )
    cfg_dict = _build_base_config_dict(
        spec, experiment_name='test_guard', run_dir=tmp_path
    )
    cfg_union = Config(
        {
            **cfg_dict,
            'union_mapping': {'cpc_precipitation': 'imerg_precipitation'},
        }
    )
    with pytest.raises(ValueError, match='union_mapping fallback'):
        _assert_no_fallback_or_imputation(cfg_union)

    cfg_skip = Config({**cfg_dict, 'tester_skip_obs_all_nan': True})
    with pytest.raises(ValueError, match='tester_skip_obs_all_nan'):
        _assert_no_fallback_or_imputation(cfg_skip)


def test_device_statics_dir_threading_and_rss_helpers(
    synthetic_benchmark_env: dict[str, Path], tmp_path: Path
) -> None:
    """Verify device/statics_dir propagate and RSS/delta helpers behave."""
    custom_statics = tmp_path / 'custom_statics'
    spec = ModelBenchSpec(
        canonical_multimet_dir=synthetic_benchmark_env['can_dir'],
        caravan_dir=synthetic_benchmark_env['caravan_dir'],
        basin_file=synthetic_benchmark_env['basin_file'],
        statics_dir=custom_statics,
        device='cuda:0',
    )
    cfg_dict = _build_base_config_dict(
        spec, experiment_name='test_thread', run_dir=tmp_path
    )
    assert cfg_dict['device'] == 'cuda:0'
    assert cfg_dict['statics_data_dir'] == str(custom_statics)

    rss_mb = _get_current_rss_mb()
    assert math.isfinite(rss_mb)
    assert rss_mb > 0.0

    assert math.isnan(_non_negative_delta(float('nan'), 10.0))
    assert math.isnan(_non_negative_delta(10.0, float('nan')))
    assert _non_negative_delta(5.0, 10.0) == 0.0
    assert _non_negative_delta(15.0, 10.0) == pytest.approx(5.0)


def test_compare_forcings_identical_and_perturbed(
    synthetic_benchmark_env: dict[str, Path],
    arch_benchmark_result: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify zero diff on identical stores and finite diff on perturbed."""
    pretrained = arch_benchmark_result['trained_runs'][
        'mean_embedding_forecast_lstm'
    ]
    res_ident = compare_forcings(
        reconstructed_multimet_dir=synthetic_benchmark_env['can_dir'],
        forecast_overlap=4,
        predict_last_n=3,
        trained_run_dir=pretrained,
        epoch=1,
        **_common_kwargs(synthetic_benchmark_env, tmp_path / 'ident'),
    )
    summary_ident = res_ident['summary']
    assert summary_ident['total_basins'] == _TWO_BASINS
    assert summary_ident['evaluated_basins'] == _TWO_BASINS
    assert summary_ident['missing_basins_count'] == 0
    assert summary_ident['failed_or_nan_basins'] == 0
    assert summary_ident['pred_nan_when_obs_valid_can'] == 0
    assert summary_ident['pred_nan_when_obs_valid_rec'] == 0
    assert summary_ident['pred_max_abs_diff'] == pytest.approx(0.0, abs=1e-6)
    assert summary_ident['max_abs_delta_NSE'] == pytest.approx(0.0, abs=1e-6)

    res_pert = compare_forcings(
        reconstructed_multimet_dir=synthetic_benchmark_env['rec_dir'],
        forecast_overlap=4,
        predict_last_n=3,
        trained_run_dir=res_ident['trained_run_dir'],
        epoch=1,
        **_common_kwargs(synthetic_benchmark_env, tmp_path / 'pert'),
    )
    summary_pert = res_pert['summary']
    assert summary_pert['evaluated_basins'] == _TWO_BASINS
    assert summary_pert['failed_or_nan_basins'] == 0
    assert summary_pert['pred_max_abs_diff'] > 0.0
    assert np.isfinite(summary_pert['median_NSE_canonical'])
    assert np.isfinite(summary_pert['median_NSE_reconstructed'])
    assert Path(summary_pert['per_basin_csv']).is_file()
    assert Path(summary_pert['per_lead_csv']).is_file()


def test_compare_forcings_records_cmal_metadata_from_cfg_can(
    synthetic_benchmark_env: dict[str, Path],
    arch_benchmark_result: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compare_forcings records model and head from cfg_can (CMAL)."""
    cmal_lead_df = arch_benchmark_result['by_lead_df']
    cmal_rows = cmal_lead_df[cmal_lead_df['head'] == 'cmal']
    assert not cmal_rows.empty
    assert (cmal_rows['model'] == 'handoff_forecast_lstm').all()

    cmal_spec = ModelBenchSpec(
        canonical_multimet_dir=synthetic_benchmark_env['can_dir'],
        caravan_dir=synthetic_benchmark_env['caravan_dir'],
        basin_file=synthetic_benchmark_env['basin_file'],
        model_name='handoff_forecast_lstm_cmal',
    )
    cmal_cfg = Config(
        _build_base_config_dict(
            cmal_spec,
            experiment_name='cmal_meta',
            run_dir=tmp_path / 'cmal_run',
        )
    )
    dates = pd.date_range('2018-04-06', periods=5, freq='1D')
    obs = np.array(
        [
            [[1.0], [2.0], [3.0], [4.0], [5.0]],
            [[2.0], [3.0], [4.0], [5.0], [6.0]],
        ]
    )
    ds_eval = xr.Dataset(
        data_vars={
            'streamflow_obs': (('basin', 'date', 'time_step'), obs),
            'streamflow_sim': (('basin', 'date', 'time_step'), obs + 0.1),
        },
        coords={
            'basin': ['hysets_01010000', 'hysets_01020000'],
            'date': dates,
            'time_step': [1],
        },
    )
    monkeypatch.setattr(
        model_bench,
        '_train_fresh_run',
        lambda *_a, **_kw: model_bench._TrainRunStats(  # noqa: SLF001
            run_dir=tmp_path / 'cmal_run',
            elapsed_sec=0.1,
            n_samples=10,
            n_batches=2,
            rss_before_mb=10.0,
            rss_after_mb=10.0,
            cuda_peak_mb=float('nan'),
        ),
    )
    monkeypatch.setattr(
        model_bench,
        '_evaluate_run_against_forcing',
        lambda *_a, **_kw: (cmal_cfg, ds_eval, 0.05),
    )
    res = compare_forcings(
        reconstructed_multimet_dir=synthetic_benchmark_env['rec_dir'],
        model_name='handoff_forecast_lstm_cmal',
        **_common_kwargs(synthetic_benchmark_env, tmp_path / 'cmal_comp'),
    )
    assert res['summary']['model'] == 'handoff_forecast_lstm'
    assert res['summary']['head'] == 'cmal'
    assert (res['per_basin_df']['head'] == 'cmal').all()
    assert (res['per_lead_df']['head'] == 'cmal').all()


def test_benchmark_architectures(
    arch_benchmark_result: dict[str, Any],
) -> None:
    """Verify all three supported architectures, RSS columns, and artifacts."""
    arch_df = arch_benchmark_result['architecture_df']
    mem_df = arch_benchmark_result['memory_df']

    assert len(arch_df) == _THREE_ARCHS
    assert set(arch_df['architecture']) == set(VALID_ARCHITECTURES)
    assert (arch_df['evaluated_basins'] == _TWO_BASINS).all()
    assert (arch_df['failed_or_nan_basins'] == 0).all()

    cmal_row = arch_df[
        arch_df['architecture'] == 'handoff_forecast_lstm_cmal'
    ].iloc[0]
    assert cmal_row['model_class'] == 'handoff_forecast_lstm'
    assert cmal_row['head'] == 'cmal'

    for df in (arch_df, mem_df):
        for col in _RSS_COLS:
            assert col in df.columns
        for removed in _REMOVED_COLS:
            assert removed not in df.columns
        assert (df['rss_before_mb'] > 0.0).all()
        assert (df['rss_after_mb'] > 0.0).all()
        assert (df['rss_delta_mb'] >= 0.0).all()

    assert len(mem_df) == _FOUR_MEM_MODES
    assert set(arch_benchmark_result['trained_runs']) == set(
        VALID_ARCHITECTURES
    )
    for run_dir in arch_benchmark_result['trained_runs'].values():
        assert (Path(run_dir) / 'config.yml').is_file()
    assert Path(arch_benchmark_result['architecture_csv']).is_file()
    assert Path(arch_benchmark_result['memory_csv']).is_file()


def test_benchmark_hot_start(
    synthetic_benchmark_env: dict[str, Path],
    arch_benchmark_result: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify state handoff parity and warm-start convergence reuse."""
    pretrained = arch_benchmark_result['trained_runs'][
        'mean_embedding_forecast_lstm'
    ]
    hs_res = benchmark_hot_start(
        pretrained_run_dir=pretrained,
        **_common_kwargs(synthetic_benchmark_env, tmp_path / 'hs_out'),
    )
    state_df = hs_res['state_df']
    assert len(state_df) == _TWO_HOT_START_MODELS
    assert set(state_df['model']) == {
        'handoff_forecast_lstm',
        'mean_embedding_forecast_lstm',
    }
    assert (state_df['max_abs_diff'] < _HOT_START_TOL).all()
    assert (state_df['failed_or_nan_basins'] == 0).all()

    conv_df = hs_res['convergence_df']
    assert len(conv_df) == 2
    assert set(conv_df['init_mode']) == {'cold_start', 'warm_start_checkpoint'}
    for col in (
        'epoch',
        'total_basins',
        'evaluated_basins',
        'failed_or_nan_basins',
        'median_NSE',
        'mean_NSE',
        'median_KGE',
        'mean_KGE',
        'median_RMSE',
        'mean_RMSE',
        'train_sec_per_epoch',
    ):
        assert col in conv_df.columns
    assert (conv_df['evaluated_basins'] == _TWO_BASINS).all()
    assert (conv_df['failed_or_nan_basins'] == 0).all()
    assert Path(hs_res['state_csv']).is_file()
    assert Path(hs_res['convergence_csv']).is_file()


def test_cli_run_benchmark_and_main(
    synthetic_benchmark_env: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CLI dispatch, checkpoint reuse, and strict RFC 8259 JSON."""
    calls: dict[str, dict[str, object]] = {}
    fake_run = tmp_path / 'fake_trained_run'

    def _fake_arch(**kwargs: object) -> dict[str, Any]:
        calls['arch'] = kwargs
        return {
            'architecture_df': pd.DataFrame(
                [
                    {
                        'architecture': 'mean_embedding_forecast_lstm',
                        'cuda_peak_mb': float('nan'),
                        'rss_delta_mb': 1.25,
                    }
                ]
            ),
            'memory_df': pd.DataFrame(
                [{'mode': 'eager_all_basins', 'cuda_peak_mb': float('inf')}]
            ),
            'trained_runs': {'mean_embedding_forecast_lstm': fake_run},
        }

    def _fake_compare(**kwargs: object) -> dict[str, Any]:
        calls['compare'] = kwargs
        return {
            'summary': {
                'model': 'mean_embedding_forecast_lstm',
                'median_NSE_canonical': 0.75,
                'max_abs_delta_NSE': float('nan'),
            },
            'trained_run_dir': kwargs.get('trained_run_dir') or fake_run,
        }

    def _fake_hot_start(**kwargs: object) -> dict[str, Any]:
        calls['hot_start'] = kwargs
        return {
            'state_df': pd.DataFrame(
                [{'model': 'handoff_forecast_lstm', 'max_abs_diff': 0.0}]
            ),
            'convergence_df': pd.DataFrame(
                [{'init_mode': 'cold_start', 'median_NSE': float('-inf')}]
            ),
        }

    monkeypatch.setattr(model_bench, 'benchmark_architectures', _fake_arch)
    monkeypatch.setattr(model_bench, 'compare_forcings', _fake_compare)
    monkeypatch.setattr(model_bench, 'benchmark_hot_start', _fake_hot_start)

    out_all = tmp_path / 'cli_all'
    base_cli = [
        '--canonical-multimet-dir',
        str(synthetic_benchmark_env['can_dir']),
        '--reconstructed-multimet-dir',
        str(synthetic_benchmark_env['rec_dir']),
        '--caravan-dir',
        str(synthetic_benchmark_env['caravan_dir']),
        '--statics-dir',
        str(synthetic_benchmark_env['caravan_dir']),
        '--device',
        'cpu',
        '--basin-file',
        str(synthetic_benchmark_env['basin_file']),
        '--output-dir',
        str(out_all),
        '--seq-length',
        '4',
        '--lead-time',
        '2',
        '--hidden-size',
        '8',
        '--batch-size',
        '8',
        '--epochs',
        '1',
    ]
    res_all = run_benchmark(['--mode', 'all', *base_cli])
    assert set(res_all) == {
        'architectures',
        'memory_scaling',
        'compare_forcings',
        'hot_start_state',
        'hot_start_convergence',
    }
    assert calls['compare']['trained_run_dir'] == fake_run
    assert calls['hot_start']['pretrained_run_dir'] == fake_run

    summary_path = out_all / 'benchmark_summary.json'
    raw_json = summary_path.read_text(encoding='utf-8')
    assert 'NaN' not in raw_json
    assert 'Infinity' not in raw_json

    def _reject_non_rfc(token: str) -> object:
        raise ValueError(f'Non-RFC 8259 JSON token: {token}')

    parsed = json.loads(raw_json, parse_constant=_reject_non_rfc)
    assert parsed['architectures'][0]['cuda_peak_mb'] is None
    assert parsed['memory_scaling'][0]['cuda_peak_mb'] is None
    assert parsed['compare_forcings']['max_abs_delta_NSE'] is None
    assert parsed['hot_start_convergence'][0]['median_NSE'] is None

    out_main = tmp_path / 'cli_main'
    rc = main(
        [
            '--mode',
            'hot-start',
            '--canonical-multimet-dir',
            str(synthetic_benchmark_env['can_dir']),
            '--caravan-dir',
            str(synthetic_benchmark_env['caravan_dir']),
            '--basin-file',
            str(synthetic_benchmark_env['basin_file']),
            '--output-dir',
            str(out_main),
        ]
    )
    assert rc == 0
    assert (out_main / 'benchmark_summary.json').is_file()


@pytest.mark.parametrize(
    'bad_arch',
    ['cudalstm', 'unknown_arch', '../evil', 'foo/bar'],
)
def test_security_rejects_invalid_and_traversal_architectures(
    bad_arch: str,
    synthetic_benchmark_env: dict[str, Path],
    tmp_path: Path,
) -> None:
    """Verify removed, unknown, and traversal architectures are rejected."""
    with pytest.raises(ValueError, match=r'model_name|Unknown architecture'):
        _resolve_architecture(bad_arch)

    with pytest.raises(SystemExit) as exc_info:
        parse_args(
            [
                '--mode',
                'architectures',
                '--canonical-multimet-dir',
                str(synthetic_benchmark_env['can_dir']),
                '--reconstructed-multimet-dir',
                str(synthetic_benchmark_env['rec_dir']),
                '--caravan-dir',
                str(synthetic_benchmark_env['caravan_dir']),
                '--basin-file',
                str(synthetic_benchmark_env['basin_file']),
                '--output-dir',
                str(tmp_path / 'bad_cli'),
                '--architectures',
                bad_arch,
            ]
        )
    assert exc_info.value.code == 2

    with pytest.raises(ValueError, match=r'model_name|Unknown architecture'):
        benchmark_architectures(
            reconstructed_multimet_dir=synthetic_benchmark_env['rec_dir'],
            architectures=[bad_arch],
            **_common_kwargs(synthetic_benchmark_env, tmp_path / 'bad_arch'),
        )

    with pytest.raises(ValueError, match=r'model_name|Unknown architecture'):
        compare_forcings(
            reconstructed_multimet_dir=synthetic_benchmark_env['rec_dir'],
            model_name=bad_arch,
            **_common_kwargs(synthetic_benchmark_env, tmp_path / 'bad_comp'),
        )


@pytest.mark.parametrize('bad_basin', ['../evil', 'foo/bar'])
def test_security_state_handoff_rejects_traversal_basin_ids(
    bad_basin: str,
    synthetic_benchmark_env: dict[str, Path],
    arch_benchmark_result: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _benchmark_state_handoff_for_model validates basin IDs."""
    pretrained = arch_benchmark_result['trained_runs'][
        'mean_embedding_forecast_lstm'
    ]
    dummy_tester = SimpleNamespace(
        model=SimpleNamespace(eval=lambda: None),
        device=torch.device('cpu'),
    )
    monkeypatch.setattr(
        model_bench, 'RegressionTester', lambda *_, **__: dummy_tester
    )
    monkeypatch.setattr(
        model_bench, 'load_model_weights', lambda *_, **__: None
    )
    monkeypatch.setattr(
        model_bench, '_collect_last_sample_per_basin', lambda *_, **__: {}
    )

    spec = model_bench.ModelBenchSpec.from_mapping(
        _common_kwargs(synthetic_benchmark_env, tmp_path)
    )
    with pytest.raises(ValueError, match='basin'):
        _benchmark_state_handoff_for_model(
            'mean_embedding_forecast_lstm',
            spec,
            out_dir=tmp_path / 'bad_basin_hs',
            configured_basins=[bad_basin],
            pretrained_run_dir=pretrained,
        )


def test_security_copy_trained_run_rejects_symlink_and_overlap(
    tmp_path: Path,
) -> None:
    """Verify _copy_trained_run_for_eval rejects symlinks and overlaps."""
    trained = tmp_path / 'trained_run'
    trained.mkdir()
    dyn_dir = tmp_path / 'dyn'
    dyn_dir.mkdir()

    symlink_target = tmp_path / 'real_eval_target'
    symlink_target.mkdir()
    symlink_eval = tmp_path / 'eval_link'
    symlink_or_skip(symlink_eval, symlink_target)

    with pytest.raises(ValueError, match='symlink'):
        _copy_trained_run_for_eval(
            trained,
            symlink_eval,
            dyn_dir,
            epoch=1,
            allowed_parent=tmp_path,
        )

    for bad_eval in (trained, trained / 'nested_eval'):
        with pytest.raises(ValueError, match='overlap'):
            _copy_trained_run_for_eval(
                trained,
                bad_eval,
                dyn_dir,
                epoch=1,
                allowed_parent=tmp_path,
            )

    nested_trained = tmp_path / 'eval_parent' / 'trained_child'
    nested_trained.mkdir(parents=True)
    with pytest.raises(ValueError, match='overlap'):
        _copy_trained_run_for_eval(
            nested_trained,
            tmp_path / 'eval_parent',
            dyn_dir,
            epoch=1,
            allowed_parent=tmp_path,
        )


def _make_eval_dataset(
    basin: str,
    dates: pd.DatetimeIndex,
    obs: list[float],
    sim: list[float],
    *,
    time_steps: tuple[int, ...] = (1,),
) -> xr.Dataset:
    """Build a compact ``(basin, date, time_step)`` test evaluation dataset."""
    n_t = len(time_steps)
    obs_arr = np.broadcast_to(
        np.asarray(obs, dtype=np.float64)[None, :, None],
        (1, len(dates), n_t),
    ).copy()
    sim_arr = np.broadcast_to(
        np.asarray(sim, dtype=np.float64)[None, :, None],
        (1, len(dates), n_t),
    ).copy()
    return xr.Dataset(
        data_vars={
            'streamflow_obs': (('basin', 'date', 'time_step'), obs_arr),
            'streamflow_sim': (('basin', 'date', 'time_step'), sim_arr),
        },
        coords={
            'basin': [basin],
            'date': dates,
            'time_step': list(time_steps),
        },
    )


def test_b2_date_alignment_inf_masking_and_failure_count_parity() -> None:
    """Verify date outer-join, +-inf masking, and per-lead/summary parity."""
    dates_can = pd.date_range('2018-04-01', periods=6, freq='1D')
    dates_rec = pd.date_range('2018-04-03', periods=4, freq='1D')
    obs_vals = [1.0, 2.0, 3.0, 5.0, 4.0, 6.0]
    sim_vals = [1.1, 2.1, 3.0, 5.0, 4.0, 6.0]

    ds_can = _make_eval_dataset('b1', dates_can, obs_vals, sim_vals)
    ds_rec = _make_eval_dataset('b1', dates_rec, obs_vals[2:], sim_vals[2:])

    rows = _evaluate_forcing_pair_rows(
        model_name='mean_embedding_forecast_lstm',
        head='regression',
        configured_basins=['b1'],
        evaluated_basins_set={'b1'},
        time_steps=[1],
        ds_can=ds_can,
        ds_rec=ds_rec,
        obs_key='streamflow_obs',
        sim_key='streamflow_sim',
    )
    assert len(rows) == 1
    row = rows[0]
    assert row['pred_max_abs_diff'] == pytest.approx(0.0)
    assert row['pred_rmse_diff'] == pytest.approx(0.0)
    assert row['pred_nan_when_obs_valid_can'] == 0
    assert row['pred_nan_when_obs_valid_rec'] == 2
    assert row['status'] == 'NAN_PRED'

    # +-inf in predictions and observations must be masked without crashing.
    dates_inf = pd.date_range('2018-04-01', periods=6, freq='1D')
    ds_inf_can = _make_eval_dataset(
        'b_inf',
        dates_inf,
        [1.0, 2.0, float('inf'), 4.0, 5.0, 6.0],
        [float('inf'), 2.1, 3.0, 4.1, 5.1, 6.1],
    )
    ds_inf_rec = _make_eval_dataset(
        'b_inf',
        dates_inf,
        [1.0, 2.0, float('-inf'), 4.0, 5.0, 6.0],
        [1.1, float('-inf'), 3.0, 4.2, 5.2, 6.2],
    )
    inf_rows = _evaluate_forcing_pair_rows(
        model_name='mean_embedding_forecast_lstm',
        head='regression',
        configured_basins=['b_inf'],
        evaluated_basins_set={'b_inf'},
        time_steps=[1],
        ds_can=ds_inf_can,
        ds_rec=ds_inf_rec,
        obs_key='streamflow_obs',
        sim_key='streamflow_sim',
    )
    inf_row = inf_rows[0]
    assert inf_row['pred_nan_when_obs_valid_can'] == 1
    assert inf_row['pred_nan_when_obs_valid_rec'] == 1
    assert inf_row['status'] == 'NAN_PRED'
    assert math.isfinite(inf_row['pred_max_abs_diff'])
    assert math.isfinite(inf_row['NSE_canonical'])
    assert math.isfinite(inf_row['NSE_reconstructed'])

    # Per-lead and overall summaries must agree on failed_or_nan_basins.
    ok_rows = _evaluate_forcing_pair_rows(
        model_name='mean_embedding_forecast_lstm',
        head='regression',
        configured_basins=['b_ok', 'b_missing'],
        evaluated_basins_set={'b_ok'},
        time_steps=[1],
        ds_can=_make_eval_dataset('b_ok', dates_can, obs_vals, sim_vals),
        ds_rec=_make_eval_dataset('b_ok', dates_can, obs_vals, sim_vals),
        obs_key='streamflow_obs',
        sim_key='streamflow_sim',
    )
    combined_df = pd.DataFrame([*rows, *inf_rows, *ok_rows])
    per_lead = _summarize_comparison_frame(
        combined_df[combined_df['lead_time'] == 1], include_rmse=True
    )
    overall = _summarize_comparison_frame(combined_df, include_rmse=False)
    assert per_lead['failed_or_nan_basins'] == 3
    assert overall['failed_or_nan_basins'] == per_lead['failed_or_nan_basins']


def test_hot_start_finally_restores_seq_length_and_empty_records_nan(
    synthetic_benchmark_env: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify try..finally state restoration on error and empty-record NaNs."""

    class _FailingHotModel:
        def __init__(self, seq_length: int) -> None:
            self.seq_length = seq_length
            self.reset_calls = 0

        def reset_state(self) -> None:
            self.reset_calls += 1

        def save_state(self, data: dict[str, Any], path: Path) -> None:
            del data
            path.write_bytes(b'state')

        def load_state_from_disk(self, path: Path) -> None:
            assert path.is_file()

        def __call__(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
            del batch
            if self.seq_length == 0:
                raise RuntimeError('hot forward boom')
            return {'y_hat': torch.ones((1, 6, 1), dtype=torch.float32)}

    model = _FailingHotModel(seq_length=4)
    eval_cfg = SimpleNamespace(seq_length=4)
    tester = SimpleNamespace(model=model, device=torch.device('cpu'))
    spec = model_bench.ModelBenchSpec.from_mapping(
        _common_kwargs(synthetic_benchmark_env, tmp_path)
    )
    batch = {
        'x_d_hindcast': {'cpc': torch.zeros((1, 4, 1))},
        'x_d_forecast': {'hres': torch.zeros((1, 6, 1))},
    }

    with pytest.raises(RuntimeError, match='hot forward boom'):
        _measure_basin_hot_vs_cold(
            tester,  # type: ignore[arg-type]
            eval_cfg,  # type: ignore[arg-type]
            batch,
            tmp_path / 'state.npz',
            spec,
        )

    assert model.seq_length == 4
    assert eval_cfg.seq_length == 4
    assert model.reset_calls == 4

    # Empty sample map must return NaN stats instead of raising on np.max([]).
    monkeypatch.setattr(
        model_bench, '_collect_last_sample_per_basin', lambda *_, **__: {}
    )
    empty_res = _run_hot_start_basin_loop(
        tester,  # type: ignore[arg-type]
        eval_cfg,  # type: ignore[arg-type]
        spec,
        ['hysets_01010000', 'hysets_01020000'],
        tmp_path,
    )
    assert empty_res['evaluated_basins'] == 0
    assert empty_res['failed_or_nan_basins'] == _TWO_BASINS
    for stat_key in (
        'mean_save_state_ms',
        'mean_cold_forward_ms',
        'mean_hot_forward_ms',
        'hot_start_speedup_x',
        'max_abs_diff',
        'median_max_abs_diff',
        'mean_rmse_diff',
    ):
        assert math.isnan(empty_res[stat_key])


def test_metric_series_single_and_multi_target_and_cli_int_validation(
    synthetic_benchmark_env: dict[str, Path], tmp_path: Path
) -> None:
    """Verify _metric_series fallback and CLI positive/non-negative checks."""
    df_single = pd.DataFrame({'NSE': [0.5, 0.8]})
    df_multi = pd.DataFrame({'streamflow_NSE': [0.6, 0.9]})
    assert list(_metric_series(df_single, 'NSE', 'streamflow')) == [0.5, 0.8]
    assert list(_metric_series(df_multi, 'NSE', 'streamflow')) == [0.6, 0.9]
    with pytest.raises(KeyError, match='NSE'):
        _metric_series(pd.DataFrame({'other': [1.0]}), 'NSE', 'streamflow')

    required = [
        '--canonical-multimet-dir',
        str(synthetic_benchmark_env['can_dir']),
        '--reconstructed-multimet-dir',
        str(synthetic_benchmark_env['rec_dir']),
        '--caravan-dir',
        str(synthetic_benchmark_env['caravan_dir']),
        '--basin-file',
        str(synthetic_benchmark_env['basin_file']),
        '--output-dir',
        str(tmp_path / 'cli_val'),
    ]
    parsed_zero_overlap = parse_args([*required, '--forecast-overlap', '0'])
    assert parsed_zero_overlap.forecast_overlap == 0

    for bad_flag in (
        ('--seq-length', '0'),
        ('--seq-length', '-2'),
        ('--lead-time', '0'),
        ('--forecast-overlap', '-1'),
        ('--predict-last-n', '0'),
        ('--hidden-size', '0'),
        ('--batch-size', '0'),
        ('--epochs', '0'),
    ):
        with pytest.raises(SystemExit) as exc_info:
            parse_args([*required, *bad_flag])
        assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info:
        parse_args(
            [
                '--mode',
                'compare-forcings',
                '--canonical-multimet-dir',
                str(synthetic_benchmark_env['can_dir']),
                '--caravan-dir',
                str(synthetic_benchmark_env['caravan_dir']),
                '--basin-file',
                str(synthetic_benchmark_env['basin_file']),
                '--output-dir',
                str(tmp_path / 'missing_rec'),
            ]
        )
    assert exc_info.value.code == 2

    for bad_date_flag in (
        ('--train-start-date', '2018-04-01'),
        ('--train-end-date', '2018/05/15'),
        ('--test-start-date', '31/02/2018'),
        ('--test-end-date', '1/4/2018'),
    ):
        with pytest.raises(SystemExit) as exc_info:
            parse_args([*required, *bad_date_flag])
        assert exc_info.value.code == 2


def test_round2_containment_and_pretrained_overlap_guards(
    synthetic_benchmark_env: dict[str, Path], tmp_path: Path
) -> None:
    """Reject nonexistent escaped eval_root_dir and hot-start dir overlaps."""
    allowed_parent = tmp_path / 'allowed'
    allowed_parent.mkdir()
    trained = tmp_path / 'trained'
    trained.mkdir()
    dyn_dir = tmp_path / 'dyn'
    dyn_dir.mkdir()
    escaped_eval = allowed_parent / '..' / 'nonexistent_escape'
    assert not escaped_eval.exists()

    with pytest.raises(ValueError, match='outside'):
        _copy_trained_run_for_eval(
            trained,
            escaped_eval,
            dyn_dir,
            epoch=1,
            allowed_parent=allowed_parent,
        )
    assert not escaped_eval.exists()

    spec = ModelBenchSpec.from_mapping(
        _common_kwargs(synthetic_benchmark_env, tmp_path)
    )
    out_dir = tmp_path / 'hs_guard'
    out_dir.mkdir()
    hs_root = out_dir / 'hot_start_state_mean_embedding_forecast_lstm'
    hs_child = hs_root / 'saved_ckpt'
    hs_child.mkdir(parents=True)
    sentinel_hs = hs_child / 'keep.txt'
    sentinel_hs.write_text('keep', encoding='utf-8')
    for bad_pre in (hs_root, hs_child, out_dir):
        with pytest.raises(ValueError, match='overlap'):
            _benchmark_state_handoff_for_model(
                'mean_embedding_forecast_lstm',
                spec,
                out_dir=out_dir,
                configured_basins=['hysets_01010000'],
                pretrained_run_dir=bad_pre,
            )
    assert sentinel_hs.is_file()

    conv_root = out_dir / 'hot_start_convergence'
    conv_child = conv_root / 'saved_ckpt'
    conv_child.mkdir(parents=True)
    sentinel_conv = conv_child / 'keep.txt'
    sentinel_conv.write_text('keep', encoding='utf-8')
    for bad_pre in (conv_root, conv_child, out_dir):
        with pytest.raises(ValueError, match='overlap'):
            _benchmark_warm_start_convergence(
                spec,
                out_dir=out_dir,
                configured_basins=['hysets_01010000'],
                pretrained_run_dir=bad_pre,
            )
    assert sentinel_conv.is_file()


def test_round2_compare_forcings_reuses_run_with_different_basin_file(
    synthetic_benchmark_env: dict[str, Path],
    arch_benchmark_result: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Reusing a 2-basin checkpoint on a 1-basin file has 0 missing basins."""
    pretrained = arch_benchmark_result['trained_runs'][
        'mean_embedding_forecast_lstm'
    ]
    one_basin_file = tmp_path / 'one_basin.txt'
    one_basin_file.write_text('hysets_01010000\n', encoding='utf-8')
    kwargs = _common_kwargs(synthetic_benchmark_env, tmp_path / 'one_basin_out')
    kwargs['basin_file'] = one_basin_file

    res = compare_forcings(
        reconstructed_multimet_dir=synthetic_benchmark_env['rec_dir'],
        trained_run_dir=pretrained,
        epoch=1,
        **kwargs,
    )
    summary = res['summary']
    assert summary['total_basins'] == 1
    assert summary['evaluated_basins'] == 1
    assert summary['missing_basins_count'] == 0
    assert set(res['per_basin_df']['basin']) == {'hysets_01010000'}


def test_round2_can_reuse_pretrained_run_checks_architecture_shapes(
    synthetic_benchmark_env: dict[str, Path],
    arch_benchmark_result: dict[str, Any],
    tmp_path: Path,
) -> None:
    """_can_reuse_pretrained_run rejects hidden_size and feature mismatches."""
    pretrained = arch_benchmark_result['trained_runs'][
        'mean_embedding_forecast_lstm'
    ]
    spec = ModelBenchSpec.from_mapping(
        _common_kwargs(synthetic_benchmark_env, tmp_path)
    )
    assert _can_reuse_pretrained_run(
        pretrained,
        model_name='mean_embedding_forecast_lstm',
        spec=spec,
        require_window_match=True,
    )
    for mismatched in (
        replace(spec, hidden_size=spec.hidden_size + 4),
        replace(spec, target_variables=['other_target']),
        replace(spec, static_attributes=['area']),
        replace(spec, hindcast_inputs={'cpc': ['cpc_precipitation']}),
        replace(spec, forecast_inputs={'hres': ['hres_total_precipitation']}),
    ):
        assert not _can_reuse_pretrained_run(
            pretrained,
            model_name='mean_embedding_forecast_lstm',
            spec=mismatched,
            require_window_match=False,
        )


def test_round2_sanitize_json_np_bool_and_zero_overlap_mean_embedding(
    synthetic_benchmark_env: dict[str, Path], tmp_path: Path
) -> None:
    """Verify np.bool_ JSON sanitization and forecast_overlap=0 training."""
    flags = np.array([True, False], dtype=np.bool_)
    sanitized = _sanitize_json(
        {
            't': flags[0],
            'f': flags[1],
            'i': np.int64(3),
            'nan': np.float64('nan'),
        }
    )
    assert isinstance(sanitized, dict)
    assert sanitized['t'] is True
    assert sanitized['f'] is False
    assert sanitized['i'] == 3
    assert sanitized['nan'] is None
    assert json.loads(json.dumps(sanitized, allow_nan=False)) == sanitized

    spec = replace(
        ModelBenchSpec.from_mapping(
            _common_kwargs(synthetic_benchmark_env, tmp_path)
        ),
        model_name='mean_embedding_forecast_lstm',
        forecast_overlap=0,
    )
    run_root = tmp_path / 'zero_overlap_train'
    cfg_dict = _build_base_config_dict(
        spec, experiment_name='zero_overlap', run_dir=run_root
    )
    assert cfg_dict['forecast_overlap'] == spec.seq_length

    stats = _train_fresh_run(
        cfg_dict, run_root=run_root, parent_dir=tmp_path, seed=spec.seed
    )
    assert stats.n_samples > 0
    assert (stats.run_dir / 'output.log').stat().st_size > 0
    assert not any(
        isinstance(h, logging.FileHandler) for h in logging.root.handlers
    )


def test_entrypoints_reject_unknown_spec_kwargs(tmp_path: Path) -> None:
    """Strict ModelBenchSpec validation rejects unexpected kwargs."""
    with pytest.raises(TypeError, match='bogus_flag'):
        ModelBenchSpec.from_mapping(
            {
                'canonical_multimet_dir': tmp_path,
                'caravan_dir': tmp_path,
                'basin_file': tmp_path / 'b.txt',
                'bogus_flag': 1,
            },
            strict=True,
        )
    for fn in (compare_forcings, benchmark_architectures):
        with pytest.raises(TypeError, match='bogus_flag'):
            fn(
                tmp_path,
                tmp_path,
                tmp_path,
                tmp_path / 'b.txt',
                tmp_path,
                bogus_flag=1,
            )
    with pytest.raises(TypeError, match='bogus_flag'):
        benchmark_hot_start(
            tmp_path, tmp_path, tmp_path / 'b.txt', tmp_path, bogus_flag=1
        )
