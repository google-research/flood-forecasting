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

"""Canonical benchmark suite for OpenHydroNet (``openhydronet.model``).

Sub-benchmarks with strict zero-imputation, zero-masking, and zero-fallback
guarantees:

1. ``compare_forcings``: Evaluates one trained checkpoint and scaler against
   two MultiMet forcing directories and quantifies date-aligned per-basin and
   per-lead skill differences (NSE, KGE, RMSE, Alpha-NSE, Beta-NSE, Pearson-r,
   FHV, FMS, FLV).
2. ``benchmark_architectures``: Benchmarks ``mean_embedding_forecast_lstm``,
   ``handoff_forecast_lstm``, and ``handoff_forecast_lstm_cmal`` for
   throughput, memory (``psutil`` RSS and optional CUDA peak), eager vs. lazy
   dataset scaling, and forcing sensitivity.
3. ``benchmark_hot_start``: Benchmarks LSTM state-handoff hot-start inference
   (``save_state`` + ``load_state_from_disk`` at ``seq_length=0`` vs. cold
   spinup) and checkpoint warm-start fine-tuning convergence.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import logging
import math
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
import psutil
import torch
import xarray as xr

from benchmarks._common import (
    non_negative_int,
    positive_int,
    safe_rmtree_within,
)
from openhydronet.model.datasetzoo import get_dataset
from openhydronet.model.datasetzoo.multimet import MultimetDataLoader
from openhydronet.model.datautils.utils import load_basin_file
from openhydronet.model.evaluation.evaluate import start_evaluation
from openhydronet.model.evaluation.metrics import calculate_metrics
from openhydronet.model.evaluation.tester import RegressionTester
from openhydronet.model.evaluation.utils import get_samples_indexes
from openhydronet.model.modelzoo import load_model_weights
from openhydronet.model.training.basetrainer import BaseTrainer
from openhydronet.model.utils import (
    move_batch_to_device,
    resolve_checkpoint,
    safe_torch_load,
)
from openhydronet.model.utils.config import Config
from openhydronet.utils.file_paths import validate_safe_path_segment

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from openhydronet.model.modelzoo.basemodel import BaseModel

_MIN_METRIC_SAMPLES = 2
_BYTES_PER_MIB = 1024.0 * 1024.0
_MS_PER_SEC = 1000.0
_DDMMYYYY_RE = re.compile(r'^(\d{2})/(\d{2})/(\d{4})$')

VALID_ARCHITECTURES: tuple[str, ...] = (
    'mean_embedding_forecast_lstm',
    'handoff_forecast_lstm',
    'handoff_forecast_lstm_cmal',
)
VALID_HEADS: tuple[str, ...] = ('regression', 'cmal', 'cmal_deterministic')

_HRES_BANDS: list[str] = [
    'hres_total_precipitation',
    'hres_temperature_2m',
    'hres_surface_pressure',
    'hres_surface_net_solar_radiation',
    'hres_surface_net_thermal_radiation',
]
DEFAULT_HINDCAST_INPUTS: dict[str, list[str]] = {
    'cpc': ['cpc_precipitation'],
    'imerg': ['imerg_precipitation'],
    'hres': list(_HRES_BANDS),
}
DEFAULT_FORECAST_INPUTS: dict[str, list[str]] = {'hres': list(_HRES_BANDS)}
DEFAULT_STATIC_ATTRIBUTES: list[str] = [
    'area',
    'p_mean',
    'pet_mean_ERA5_LAND',
    'aridity_ERA5_LAND',
    'ele_mt_smn',
    'slp_dg_sav',
]
BENCHMARK_METRICS: list[str] = [
    'NSE',
    'KGE',
    'MSE',
    'RMSE',
    'Alpha-NSE',
    'Beta-NSE',
    'Pearson-r',
    'FHV',
    'FMS',
    'FLV',
]
_PAIR_METRIC_SPECS: tuple[tuple[str, str, bool, bool], ...] = (
    ('NSE', 'NSE', True, True),
    ('KGE', 'KGE', True, True),
    ('RMSE', 'RMSE', True, False),
    ('Alpha-NSE', 'Alpha_NSE', False, False),
    ('Beta-NSE', 'Beta_NSE', False, False),
    ('FHV', 'FHV', True, False),
    ('FLV', 'FLV', True, False),
    ('FMS', 'FMS', True, False),
)
_ARCH_SUMMARY_KEYS: tuple[str, ...] = (
    'evaluated_basins',
    'failed_or_nan_basins',
    'pred_nan_when_obs_valid_can',
    'pred_nan_when_obs_valid_rec',
    'median_NSE_canonical',
    'median_NSE_reconstructed',
    'median_abs_delta_NSE',
    'max_abs_delta_NSE',
    'median_KGE_canonical',
    'median_KGE_reconstructed',
    'median_abs_delta_KGE',
    'pred_mean_abs_diff',
    'pred_max_abs_diff',
    'pred_rmse_diff',
    'pred_median_pearson_r',
)


@dataclass(frozen=True)
class ModelBenchSpec:
    """Shared paths and hyperparameters threaded through internal helpers."""

    canonical_multimet_dir: Path
    caravan_dir: Path
    basin_file: Path
    statics_dir: Path | None = None
    device: str = 'cpu'
    model_name: str = 'mean_embedding_forecast_lstm'
    head: str = 'regression'
    seq_length: int = 30
    lead_time: int = 7
    forecast_overlap: int | None = None
    predict_last_n: int | None = None
    hidden_size: int = 32
    batch_size: int = 32
    epochs: int = 2
    seed: int = 42
    train_start_date: str = '01/04/2018'
    train_end_date: str = '15/05/2018'
    test_start_date: str = '01/04/2018'
    test_end_date: str = '20/06/2018'
    hindcast_inputs: dict[str, list[str]] | list[str] | None = None
    forecast_inputs: dict[str, list[str]] | list[str] | None = None
    static_attributes: list[str] | None = None
    target_variables: list[str] | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ModelBenchSpec:
        """Build a spec from a mapping such as ``locals()`` or CLI args."""
        vals = {f.name: data[f.name] for f in fields(cls) if f.name in data}
        for key in ('canonical_multimet_dir', 'caravan_dir', 'basin_file'):
            if key in vals:
                vals[key] = Path(vals[key])
        if vals.get('statics_dir') is not None:
            vals['statics_dir'] = Path(vals['statics_dir'])
        return cls(**vals)

    def as_kwargs(self, *, exclude: tuple[str, ...] = ()) -> dict[str, Any]:
        """Return spec fields as kwargs, optionally excluding named keys."""
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in exclude
        }


class _TrainRunStats(NamedTuple):
    run_dir: Path
    elapsed_sec: float
    n_samples: int
    n_batches: int
    rss_before_mb: float
    rss_after_mb: float
    cuda_peak_mb: float


def _clear_zarr_cache() -> None:
    """Clear Multimet's internal Zarr open cache when loaded."""
    mm_mod = sys.modules.get('openhydronet.model.datasetzoo.multimet')
    if mm_mod is not None:
        open_zarr = getattr(mm_mod, '_open_zarr', None)
        if open_zarr is not None and hasattr(open_zarr, 'cache_clear'):
            open_zarr.cache_clear()


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    """Return True if two paths are equal or in a parent/child relationship."""
    res_a, res_b = path_a.resolve(), path_b.resolve()
    return (
        res_a == res_b
        or res_a.is_relative_to(res_b)
        or res_b.is_relative_to(res_a)
    )


@contextlib.contextmanager
def _isolated_root_logging() -> Iterator[None]:
    """Detach existing root handlers around ``BaseTrainer`` to prevent leaks.

    ``BaseTrainer.__init__`` invokes ``setup_logging``, which opens a new
    ``FileHandler`` and passes it to ``logging.basicConfig`` without
    ``force=True``. When ``logging.root.handlers`` is non-empty,
    ``basicConfig`` becomes a no-op and leaks the unattached ``FileHandler``.
    """
    saved_handlers = list(logging.root.handlers)
    for handler in saved_handlers:
        logging.root.removeHandler(handler)
        if isinstance(handler, logging.FileHandler):
            handler.close()
    preserved = [
        h for h in saved_handlers if not isinstance(h, logging.FileHandler)
    ]
    try:
        yield
    finally:
        for handler in list(logging.root.handlers):
            logging.root.removeHandler(handler)
            if isinstance(handler, logging.FileHandler):
                handler.close()
        for handler in preserved:
            if handler not in logging.root.handlers:
                logging.root.addHandler(handler)


def _ddmmyyyy_date(value: str) -> str:
    """Validate a strict ``DD/MM/YYYY`` CLI date string."""
    match = _DDMMYYYY_RE.fullmatch(value)
    if match is not None:
        day, month, year = (int(g) for g in match.groups())
        try:
            date(year, month, day)
        except ValueError:
            pass
        else:
            return value
    raise argparse.ArgumentTypeError(
        f'Expected a valid DD/MM/YYYY date, got {value!r}.'
    )


def _seed_all(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for deterministic benchmarks."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_current_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB via psutil."""
    try:
        return float(psutil.Process().memory_info().rss) / _BYTES_PER_MIB
    except (psutil.Error, OSError):
        return float('nan')


def _non_negative_delta(after: float, before: float) -> float:
    """Return ``max(0.0, after - before)``, preserving NaN when missing."""
    delta = after - before
    return float('nan') if math.isnan(delta) else max(0.0, delta)


def _cuda_peak_mb(device: str | torch.device, *, reset: bool = False) -> float:
    """Reset or read peak CUDA allocated memory in MiB (NaN off CUDA)."""
    dev = torch.device(device)
    if dev.type != 'cuda' or not torch.cuda.is_available():
        return float('nan')
    if reset:
        torch.cuda.reset_peak_memory_stats(dev)
        return 0.0
    return float(torch.cuda.max_memory_allocated(dev)) / _BYTES_PER_MIB


def _sync_device(device: str | torch.device) -> None:
    """Synchronize CUDA or MPS queues before/after wall-clock timing."""
    dev = torch.device(device)
    if dev.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
    elif (
        dev.type == 'mps'
        and hasattr(torch, 'mps')
        and hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
    ):
        torch.mps.synchronize()


def _resolve_architecture(
    model_name: str, head: str = 'regression'
) -> tuple[str, str, str]:
    """Validate architecture and head, returning ``(arch, model, head)``."""
    arch = validate_safe_path_segment(
        model_name.strip(), label='model_name'
    ).lower()
    if arch not in VALID_ARCHITECTURES:
        raise ValueError(
            f'Unknown architecture {model_name!r}. '
            f'Valid architectures: {", ".join(VALID_ARCHITECTURES)}.'
        )
    eff_head = validate_safe_path_segment(head.strip(), label='head').lower()
    if eff_head not in VALID_HEADS:
        raise ValueError(
            f'Unknown head {head!r}. Valid heads: {", ".join(VALID_HEADS)}.'
        )
    if arch.endswith('_cmal'):
        return arch, arch.removesuffix('_cmal'), 'cmal'
    return arch, arch, eff_head


def _assert_no_fallback_or_imputation(cfg: Config) -> None:
    """Enforce zero union_mapping fallback and zero silent basin skipping."""
    if cfg.union_mapping:
        raise ValueError(
            'Benchmark violation: union_mapping fallback is strictly '
            f'prohibited, got {cfg.union_mapping}.'
        )
    if cfg.tester_skip_obs_all_nan:
        raise ValueError(
            'Benchmark violation: tester_skip_obs_all_nan must be False.'
        )


def _build_base_config_dict(
    spec: ModelBenchSpec,
    *,
    experiment_name: str,
    run_dir: Path,
    dynamics_data_dir: str | Path | None = None,
    epochs: int | None = None,
) -> dict[str, Any]:
    """Build a validated Config dict with zero fallback or basin masking."""
    _, eff_model, eff_head = _resolve_architecture(spec.model_name, spec.head)
    if eff_model == 'mean_embedding_forecast_lstm':
        eff_overlap = (
            spec.seq_length
            if spec.forecast_overlap is None or spec.forecast_overlap <= 0
            else spec.forecast_overlap
        )
    elif spec.forecast_overlap is None:
        eff_overlap = min(10, max(1, spec.seq_length // 2))
    elif spec.seq_length > 1:
        eff_overlap = min(spec.forecast_overlap, spec.seq_length - 1)
    else:
        eff_overlap = spec.forecast_overlap

    fc_tpl = {
        'type': 'fc',
        'hiddens': [max(16, spec.hidden_size)],
        'activation': ['tanh'],
        'dropout': 0.0,
    }
    statics_path = (
        spec.caravan_dir if spec.statics_dir is None else spec.statics_dir
    )
    dyn_path = (
        spec.canonical_multimet_dir
        if dynamics_data_dir is None
        else Path(dynamics_data_dir)
    )
    h_in = (
        DEFAULT_HINDCAST_INPUTS
        if spec.hindcast_inputs is None
        else spec.hindcast_inputs
    )
    f_in = (
        DEFAULT_FORECAST_INPUTS
        if spec.forecast_inputs is None
        else spec.forecast_inputs
    )
    s_attr = (
        DEFAULT_STATIC_ATTRIBUTES
        if spec.static_attributes is None
        else spec.static_attributes
    )
    t_vars = (
        ['streamflow']
        if spec.target_variables is None
        else spec.target_variables
    )
    basin_str = str(spec.basin_file)
    cfg_dict: dict[str, Any] = {
        'experiment_name': experiment_name,
        'run_dir': str(run_dir),
        'dataset': 'multimet',
        'train_basin_file': basin_str,
        'validation_basin_file': basin_str,
        'test_basin_file': basin_str,
        'targets_data_dir': str(spec.caravan_dir),
        'statics_data_dir': str(statics_path),
        'dynamics_data_dir': str(dyn_path),
        'train_start_date': spec.train_start_date,
        'train_end_date': spec.train_end_date,
        'validation_start_date': spec.test_start_date,
        'validation_end_date': spec.test_end_date,
        'test_start_date': spec.test_start_date,
        'test_end_date': spec.test_end_date,
        'hindcast_inputs': copy.deepcopy(h_in),
        'forecast_inputs': copy.deepcopy(f_in),
        'static_attributes': list(s_attr),
        'target_variables': list(t_vars),
        'model': eff_model,
        'hidden_size': spec.hidden_size,
        'head': eff_head,
        'output_activation': 'linear',
        'statics_embedding': copy.deepcopy(fc_tpl),
        'hindcast_embedding': copy.deepcopy(fc_tpl),
        'forecast_embedding': copy.deepcopy(fc_tpl),
        'seq_length': spec.seq_length,
        'lead_time': spec.lead_time,
        'forecast_overlap': eff_overlap,
        'timestep_counter': True,
        'output_dropout': 0.0,
        'compile': False,
        'device': spec.device,
        'seed': spec.seed,
        'loss': 'CMAL' if eff_head == 'cmal' else 'MSE',
        'optimizer': 'Adam',
        'epochs': spec.epochs if epochs is None else epochs,
        'save_weights_every': 1,
        'batch_size': spec.batch_size,
        'initial_learning_rate': 0.001,
        'clip_gradient_norm': 1.0,
        'metrics': ['NSE', 'KGE', 'RMSE'],
        'predict_last_n': (
            max(2, spec.lead_time + 1)
            if spec.predict_last_n is None
            else spec.predict_last_n
        ),
        'num_workers': 0,
        'validate_every': None,
        'validate_n_random_basins': 0,
        'log_n_figures': 0,
        'log_tensorboard': False,
        'lazy_load': False,
        'tester_skip_obs_all_nan': False,
        'inference_mode': True,
        'cache': {'enabled': False},
    }
    if eff_model == 'handoff_forecast_lstm':
        cfg_dict['state_handoff_network'] = copy.deepcopy(fc_tpl)
        if eff_head == 'regression' and eff_overlap > 0:
            cfg_dict['regularization'] = ['forecast_overlap']
    if eff_head == 'cmal':
        cfg_dict['n_distributions'] = 3
        cfg_dict['n_samples'] = 20
    return cfg_dict


def _train_fresh_run(
    cfg_dict: dict[str, Any], *, run_root: Path, parent_dir: Path, seed: int
) -> _TrainRunStats:
    """Clear ``run_root``, train via ``BaseTrainer``, and return run stats."""
    _clear_zarr_cache()
    safe_rmtree_within(run_root, parent_dir)
    run_root.mkdir(parents=True, exist_ok=True)
    cfg = Config(cfg_dict)
    _assert_no_fallback_or_imputation(cfg)
    _seed_all(seed)

    gc.collect()
    rss_before = _get_current_rss_mb()
    _cuda_peak_mb(cfg.device, reset=True)
    _sync_device(cfg.device)
    t0 = time.perf_counter()
    with _isolated_root_logging():
        trainer = BaseTrainer(cfg=cfg)
        trainer.initialize_training()
        trainer.train_and_validate()
        _sync_device(cfg.device)
        stats = _TrainRunStats(
            run_dir=cfg.run_dir,
            elapsed_sec=time.perf_counter() - t0,
            n_samples=len(trainer.loader.dataset),
            n_batches=len(trainer.loader),
            rss_before_mb=rss_before,
            rss_after_mb=_get_current_rss_mb(),
            cuda_peak_mb=_cuda_peak_mb(cfg.device),
        )
        del trainer
    gc.collect()
    return stats


def _copy_trained_run_for_eval(  # noqa: PLR0913
    trained_run_dir: Path,
    eval_root_dir: Path,
    dynamics_data_dir: Path,
    epoch: int,
    *,
    allowed_parent: Path,
    spec: ModelBenchSpec | None = None,
    device: str | None = None,
    statics_dir: Path | str | None = None,
) -> tuple[Config, Path]:
    """Create an isolated copy of trained checkpoint + scaler for eval."""
    if eval_root_dir.is_symlink():
        raise ValueError(f'Refusing symlink eval directory: {eval_root_dir}')
    ev_res = eval_root_dir.resolve()
    parent_res = allowed_parent.resolve()
    if ev_res == parent_res or not ev_res.is_relative_to(parent_res):
        raise ValueError(
            f'Refusing eval directory outside {parent_res}: {ev_res}'
        )
    if _paths_overlap(trained_run_dir, eval_root_dir):
        raise ValueError(
            f'Eval directory ({ev_res}) must not overlap trained run '
            f'directory ({trained_run_dir.resolve()}).'
        )
    safe_rmtree_within(eval_root_dir, allowed_parent)
    eval_root_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_run_dir / 'config.yml', eval_root_dir / 'config.yml')
    _, ckpt_src, _ = resolve_checkpoint(trained_run_dir, epoch=epoch)
    shutil.copy2(ckpt_src, eval_root_dir / ckpt_src.name)
    for subdir in ('scaler.zarr', 'train_data'):
        if (src := trained_run_dir / subdir).exists():
            shutil.copytree(src, eval_root_dir / subdir)

    cfg = Config(eval_root_dir / 'config.yml')
    updates: dict[str, Any] = {
        'run_dir': eval_root_dir,
        'dynamics_data_dir': Path(dynamics_data_dir),
        'tester_skip_obs_all_nan': False,
        'inference_mode': True,
    }
    if spec is not None:
        updates.update(
            {
                'device': spec.device,
                'test_basin_file': spec.basin_file,
                'targets_data_dir': spec.caravan_dir,
                'test_start_date': spec.test_start_date,
                'test_end_date': spec.test_end_date,
            }
        )
        if spec.statics_dir is not None:
            updates['statics_data_dir'] = spec.statics_dir
    if device is not None:
        updates['device'] = device
    if statics_dir is not None:
        updates['statics_data_dir'] = Path(statics_dir)
    cfg.update_config(updates)
    _assert_no_fallback_or_imputation(cfg)
    return cfg, eval_root_dir


def _select_series(
    ds: xr.Dataset, key: str, basin: str, ts: int
) -> xr.DataArray:
    """Extract 1D ``(date,)`` series, averaging probabilistic samples if any."""
    da = ds[key].sel(basin=basin, time_step=ts)
    if 'samples' in da.dims:
        da = da.mean(dim='samples')
    return da.drop_vars(['basin', 'time_step'], errors='ignore')


def _compute_safe_series_metrics(
    obs_da: xr.DataArray, sim_da: xr.DataArray
) -> dict[str, float]:
    """Compute hydrological metrics on 1D ``(date,)`` arrays without masking."""
    obs_vals, sim_vals = obs_da.to_numpy(), sim_da.to_numpy()
    valid_both = np.isfinite(obs_vals) & np.isfinite(sim_vals)
    if int(valid_both.sum()) < _MIN_METRIC_SAMPLES:
        return dict.fromkeys(BENCHMARK_METRICS, float('nan'))
    obs_v, sim_v = obs_vals[valid_both], sim_vals[valid_both]
    if float(np.std(obs_v)) == 0.0 or float(np.std(sim_v)) == 0.0:
        mse_val = float(np.mean((sim_v - obs_v) ** 2))
        return {
            **dict.fromkeys(BENCHMARK_METRICS, float('nan')),
            'MSE': mse_val,
            'RMSE': float(np.sqrt(mse_val)),
        }
    return calculate_metrics(
        obs_da.where(np.isfinite(obs_da)),
        sim_da.where(np.isfinite(sim_da)),
        metrics=BENCHMARK_METRICS,
        resolution='1D',
    )


def _compute_prediction_diff_stats(
    sim_c_vals: np.ndarray, sim_r_vals: np.ndarray
) -> tuple[float, float, float, float]:
    """Compute max/mean abs diff, RMSE, and Pearson r on finite pairs."""
    finite = np.isfinite(sim_c_vals) & np.isfinite(sim_r_vals)
    if int(finite.sum()) < _MIN_METRIC_SAMPLES:
        nan = float('nan')
        return nan, nan, nan, nan
    sc, sr = sim_c_vals[finite], sim_r_vals[finite]
    diff = sc - sr
    abs_diff = np.abs(diff)
    max_abs = float(np.max(abs_diff))
    pearson_r = (
        float(np.corrcoef(sc, sr)[0, 1])
        if float(np.std(sc)) > 0.0 and float(np.std(sr)) > 0.0
        else (1.0 if max_abs == 0.0 else float('nan'))
    )
    return (
        max_abs,
        float(np.mean(abs_diff)),
        float(np.sqrt(np.mean(diff**2))),
        pearson_r,
    )


def _make_pair_row(
    meta: tuple[str, str, str, int, str, int, int, int],
    pred_stats: tuple[float, float, float, float],
    m_can: dict[str, float],
    m_rec: dict[str, float],
) -> dict[str, Any]:
    """Assemble one per-(basin, lead_time) forcing comparison row."""
    model_name, head, basin, ts, status, n_obs, nan_c, nan_r = meta
    max_abs, mean_abs, rmse, pearson_r = pred_stats
    row: dict[str, Any] = {
        'model': model_name,
        'head': head,
        'basin': basin,
        'lead_time': ts,
        'status': status,
        'n_valid_obs': n_obs,
        'pred_nan_when_obs_valid_can': nan_c,
        'pred_nan_when_obs_valid_rec': nan_r,
        'pred_max_abs_diff': max_abs,
        'pred_mean_abs_diff': mean_abs,
        'pred_rmse_diff': rmse,
        'pred_pearson_r': pearson_r,
    }
    for key, prefix, with_delta, with_abs in _PAIR_METRIC_SPECS:
        can_v, rec_v = m_can[key], m_rec[key]
        row[f'{prefix}_canonical'] = can_v
        row[f'{prefix}_reconstructed'] = rec_v
        if with_delta:
            delta = rec_v - can_v
            row[f'delta_{prefix}'] = delta
            if with_abs:
                row[f'abs_delta_{prefix}'] = abs(delta)
    return row


def _evaluate_forcing_pair_rows(  # noqa: PLR0913
    *,
    model_name: str,
    head: str,
    configured_basins: list[str],
    evaluated_basins_set: set[str],
    time_steps: list[int],
    ds_can: xr.Dataset,
    ds_rec: xr.Dataset,
    obs_key: str,
    sim_key: str,
) -> list[dict[str, Any]]:
    """Build date-aligned per-(basin, lead_time) rows across two forcings."""
    rows: list[dict[str, Any]] = []
    nan = float('nan')
    nan_m = dict.fromkeys(BENCHMARK_METRICS, nan)
    nan_p = (nan, nan, nan, nan)

    for basin in configured_basins:
        if basin not in evaluated_basins_set:
            rows.extend(
                _make_pair_row(
                    (model_name, head, basin, ts, 'MISSING_BASIN', 0, 0, 0),
                    nan_p,
                    nan_m,
                    nan_m,
                )
                for ts in time_steps
            )
            continue

        for ts in time_steps:
            obs_c, sim_c, obs_r, sim_r = xr.align(
                _select_series(ds_can, obs_key, basin, ts),
                _select_series(ds_can, sim_key, basin, ts),
                _select_series(ds_rec, obs_key, basin, ts),
                _select_series(ds_rec, sim_key, basin, ts),
                join='outer',
            )
            sim_c_v, sim_r_v = sim_c.to_numpy(), sim_r.to_numpy()
            obs_valid = np.isfinite(obs_c.to_numpy()) | np.isfinite(
                obs_r.to_numpy()
            )
            nan_c = int(np.sum(obs_valid & ~np.isfinite(sim_c_v)))
            nan_r = int(np.sum(obs_valid & ~np.isfinite(sim_r_v)))
            status = 'OK' if (nan_c == 0 and nan_r == 0) else 'NAN_PRED'
            rows.append(
                _make_pair_row(
                    (
                        model_name,
                        head,
                        basin,
                        ts,
                        status,
                        int(obs_valid.sum()),
                        nan_c,
                        nan_r,
                    ),
                    _compute_prediction_diff_stats(sim_c_v, sim_r_v),
                    _compute_safe_series_metrics(obs_c, sim_c),
                    _compute_safe_series_metrics(obs_r, sim_r),
                )
            )
    return rows


def _summarize_comparison_frame(
    df: pd.DataFrame, *, include_rmse: bool = False
) -> dict[str, Any]:
    """Compute failure counts, central, and tail comparison stats."""
    fail_mask = (
        (df['status'] != 'OK')
        | df['NSE_canonical'].isna()
        | df['NSE_reconstructed'].isna()
        | df['KGE_canonical'].isna()
        | df['KGE_reconstructed'].isna()
        | (df['pred_nan_when_obs_valid_can'] > 0)
        | (df['pred_nan_when_obs_valid_rec'] > 0)
    )
    stats: dict[str, Any] = {
        'failed_or_nan_basins': int(df.loc[fail_mask, 'basin'].nunique()),
        'pred_nan_when_obs_valid_can': int(
            df['pred_nan_when_obs_valid_can'].sum()
        ),
        'pred_nan_when_obs_valid_rec': int(
            df['pred_nan_when_obs_valid_rec'].sum()
        ),
    }
    for metric in ('NSE', 'KGE'):
        for src in ('canonical', 'reconstructed'):
            col = df[f'{metric}_{src}']
            stats[f'min_{metric}_{src}'] = float(col.min())
            stats[f'p10_{metric}_{src}'] = float(col.quantile(0.10))
            stats[f'median_{metric}_{src}'] = float(col.median())
        abs_col = df[f'abs_delta_{metric}']
        stats[f'median_abs_delta_{metric}'] = float(abs_col.median())
        stats[f'p95_abs_delta_{metric}'] = float(abs_col.quantile(0.95))
        stats[f'max_abs_delta_{metric}'] = float(abs_col.max())
    if include_rmse:
        stats['median_RMSE_canonical'] = float(df['RMSE_canonical'].median())
        stats['median_RMSE_reconstructed'] = float(
            df['RMSE_reconstructed'].median()
        )
    return {
        **stats,
        'pred_mean_abs_diff': float(df['pred_mean_abs_diff'].mean()),
        'pred_max_abs_diff': float(df['pred_max_abs_diff'].max()),
        'pred_rmse_diff': float(df['pred_rmse_diff'].mean()),
        'pred_median_pearson_r': float(df['pred_pearson_r'].median()),
    }


def _evaluate_run_against_forcing(  # noqa: PLR0913
    actual_run_dir: Path,
    eval_dir: Path,
    dynamics_dir: Path,
    eval_epoch: int,
    *,
    allowed_parent: Path,
    spec: ModelBenchSpec,
) -> tuple[Config, xr.Dataset, float]:
    """Copy a trained run, evaluate it on dynamics_dir, and load test zarr."""
    _clear_zarr_cache()
    cfg, resolved_dir = _copy_trained_run_for_eval(
        actual_run_dir,
        eval_dir,
        dynamics_dir,
        eval_epoch,
        allowed_parent=allowed_parent,
        spec=spec,
    )
    _seed_all(spec.seed)
    _sync_device(spec.device)
    t0 = time.perf_counter()
    start_evaluation(
        cfg=cfg, run_dir=resolved_dir, epoch=eval_epoch, period='test'
    )
    _sync_device(spec.device)
    elapsed = time.perf_counter() - t0
    zarr_path = (
        resolved_dir
        / 'test'
        / f'model_epoch{eval_epoch:03d}'
        / 'test_results.zarr'
    )
    with xr.open_zarr(zarr_path, consolidated=False) as ds_raw:
        return cfg, ds_raw.load(), elapsed


def compare_forcings(  # noqa: PLR0913
    canonical_multimet_dir: Path | str,
    reconstructed_multimet_dir: Path | str,
    caravan_dir: Path | str,
    basin_file: Path | str,
    output_dir: Path | str,
    *,
    statics_dir: Path | str | None = None,
    device: str = 'cpu',
    model_name: str = 'mean_embedding_forecast_lstm',
    head: str = 'regression',
    seq_length: int = 30,
    lead_time: int = 7,
    forecast_overlap: int | None = None,
    predict_last_n: int | None = None,
    hidden_size: int = 32,
    batch_size: int = 32,
    epochs: int = 2,
    seed: int = 42,
    train_start_date: str = '01/04/2018',
    train_end_date: str = '15/05/2018',
    test_start_date: str = '01/04/2018',
    test_end_date: str = '20/06/2018',
    hindcast_inputs: dict[str, list[str]] | list[str] | None = None,
    forecast_inputs: dict[str, list[str]] | list[str] | None = None,
    static_attributes: list[str] | None = None,
    target_variables: list[str] | None = None,
    trained_run_dir: Path | str | None = None,
    epoch: int | None = None,
) -> dict[str, Any]:
    """Compare model predictions across canonical vs. reconstructed forcings."""
    spec = ModelBenchSpec.from_mapping(locals())
    rec_dir, out_dir = Path(reconstructed_multimet_dir), Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, path in (
        ('Canonical', spec.canonical_multimet_dir),
        ('Reconstructed', rec_dir),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f'{label} MultiMet directory not found: {path}'
            )

    arch_key, _, resolved_head = _resolve_architecture(model_name, head)
    configured_basins = load_basin_file(spec.basin_file)
    total_basins = len(configured_basins)

    if trained_run_dir is None:
        train_root = out_dir / f'train_{arch_key}_{resolved_head}'
        actual_run_dir = _train_fresh_run(
            _build_base_config_dict(
                replace(spec, model_name=arch_key, head=resolved_head),
                experiment_name=f'bench_{arch_key}_{resolved_head}',
                run_dir=train_root,
            ),
            run_root=train_root,
            parent_dir=out_dir,
            seed=spec.seed,
        ).run_dir
        eval_epoch = spec.epochs if epoch is None else epoch
    else:
        actual_run_dir = Path(trained_run_dir)
        eval_epoch = (
            resolve_checkpoint(actual_run_dir)[0] if epoch is None else epoch
        )

    cfg_can, ds_can, can_sec = _evaluate_run_against_forcing(
        actual_run_dir,
        out_dir / f'eval_canonical_{arch_key}_{resolved_head}',
        spec.canonical_multimet_dir,
        eval_epoch,
        allowed_parent=out_dir,
        spec=spec,
    )
    _, ds_rec, rec_sec = _evaluate_run_against_forcing(
        actual_run_dir,
        out_dir / f'eval_reconstructed_{arch_key}_{resolved_head}',
        rec_dir,
        eval_epoch,
        allowed_parent=out_dir,
        spec=spec,
    )

    actual_model = validate_safe_path_segment(cfg_can.model, label='model')
    actual_head = validate_safe_path_segment(cfg_can.head, label='head')
    target_var = cfg_can.target_variables[0]
    evaluated_set = (
        {str(b) for b in ds_can['basin'].to_numpy()}
        & {str(b) for b in ds_rec['basin'].to_numpy()}
        & set(configured_basins)
    )
    raw_ts = ds_can['time_step'].to_numpy()
    time_steps = [int(ts) for ts in raw_ts if int(ts) >= 1] or [int(raw_ts[-1])]

    per_basin_df = pd.DataFrame(
        _evaluate_forcing_pair_rows(
            model_name=actual_model,
            head=actual_head,
            configured_basins=configured_basins,
            evaluated_basins_set=evaluated_set,
            time_steps=time_steps,
            ds_can=ds_can,
            ds_rec=ds_rec,
            obs_key=f'{target_var}_obs',
            sim_key=f'{target_var}_sim',
        )
    )
    per_lead_df = pd.DataFrame(
        [
            {
                'model': actual_model,
                'head': actual_head,
                'lead_time': int(ts),
                'total_basins': total_basins,
                'evaluated_basins': len(evaluated_set),
                **_summarize_comparison_frame(grp, include_rmse=True),
            }
            for ts, grp in per_basin_df.groupby('lead_time', as_index=False)
        ]
    )
    suffix = f'{actual_model}_{actual_head}.csv'
    per_basin_csv = out_dir / f'forcings_comparison_per_basin_{suffix}'
    per_lead_csv = out_dir / f'forcings_comparison_by_lead_{suffix}'
    per_basin_df.to_csv(per_basin_csv, index=False)
    per_lead_df.to_csv(per_lead_csv, index=False)

    summary: dict[str, Any] = {
        'model': actual_model,
        'head': actual_head,
        'seq_length': cfg_can.seq_length,
        'lead_time': cfg_can.lead_time,
        'total_basins': total_basins,
        'evaluated_basins': len(evaluated_set),
        'missing_basins_count': total_basins - len(evaluated_set),
        'canonical_eval_sec': can_sec,
        'reconstructed_eval_sec': rec_sec,
        **_summarize_comparison_frame(per_basin_df, include_rmse=False),
        'per_basin_csv': str(per_basin_csv),
        'per_lead_csv': str(per_lead_csv),
    }
    return {
        'summary': summary,
        'per_lead_df': per_lead_df,
        'per_basin_df': per_basin_df,
        'trained_run_dir': actual_run_dir,
    }


def _benchmark_memory_scaling(
    spec: ModelBenchSpec, out_dir: Path
) -> list[dict[str, Any]]:
    """Measure eager vs. lazy dataset initialization latency and RSS."""
    all_basins = load_basin_file(spec.basin_file)
    half_n = min(len(all_basins), max(2, len(all_basins) // 2))
    rows: list[dict[str, Any]] = []
    for mode_label, is_lazy, subset in (
        ('eager_all_basins', False, all_basins),
        ('lazy_all_basins', True, all_basins),
        ('eager_limited_basins', False, all_basins[:half_n]),
        ('lazy_limited_basins', True, all_basins[:half_n]),
    ):
        _clear_zarr_cache()
        gc.collect()
        sub_file = out_dir / f'basins_{mode_label}.txt'
        sub_file.write_text('\n'.join(subset) + '\n', encoding='utf-8')
        mem_dir = out_dir / f'mem_{mode_label}'
        safe_rmtree_within(mem_dir, out_dir)
        mem_dir.mkdir(parents=True, exist_ok=True)
        mem_cfg = Config(
            {
                **_build_base_config_dict(
                    replace(
                        spec,
                        basin_file=sub_file,
                        model_name='mean_embedding_forecast_lstm',
                        head='regression',
                    ),
                    experiment_name=f'mem_{mode_label}',
                    run_dir=mem_dir,
                    epochs=1,
                ),
                'lazy_load': is_lazy,
            }
        )
        rss_before = _get_current_rss_mb()
        _cuda_peak_mb(spec.device, reset=True)
        t0 = time.perf_counter()
        ds_obj = get_dataset(
            cfg=mem_cfg, is_train=True, period='train', compute_scaler=True
        )
        init_sec = time.perf_counter() - t0
        rss_after, cuda_peak = _get_current_rss_mb(), _cuda_peak_mb(spec.device)
        n_samples = len(ds_obj)
        del ds_obj
        gc.collect()
        rows.append(
            {
                'mode': mode_label,
                'lazy_load': is_lazy,
                'n_basins': len(subset),
                'n_samples': n_samples,
                'dataset_init_sec': init_sec,
                'rss_before_mb': rss_before,
                'rss_after_mb': rss_after,
                'rss_delta_mb': _non_negative_delta(rss_after, rss_before),
                'cuda_peak_mb': cuda_peak,
            }
        )
    return rows


def _benchmark_single_architecture(
    arch: str, spec: ModelBenchSpec, *, out_dir: Path, rec_dir: Path
) -> tuple[dict[str, Any], pd.DataFrame, Path]:
    """Train and evaluate one model architecture on canonical vs rec data."""
    arch_key, _, head = _resolve_architecture(arch)
    arch_dir = out_dir / f'arch_{arch_key}'
    safe_rmtree_within(arch_dir, out_dir)
    arch_dir.mkdir(parents=True, exist_ok=True)

    arch_spec = replace(spec, model_name=arch_key, head=head)
    train_root = arch_dir / 'train'
    stats = _train_fresh_run(
        _build_base_config_dict(
            arch_spec,
            experiment_name=f'arch_{arch_key}',
            run_dir=train_root,
        ),
        run_root=train_root,
        parent_dir=arch_dir,
        seed=spec.seed,
    )
    run_cfg = Config(stats.run_dir / 'config.yml')
    _, ckpt_path, _ = resolve_checkpoint(stats.run_dir, epoch=spec.epochs)
    n_params = int(
        sum(
            v.numel()
            for v in safe_torch_load(ckpt_path, map_location='cpu').values()
        )
    )
    comp_spec = replace(
        arch_spec,
        seq_length=run_cfg.seq_length,
        lead_time=run_cfg.lead_time,
        forecast_overlap=run_cfg.forecast_overlap,
        predict_last_n=run_cfg.predict_last_n,
    )
    comp = compare_forcings(
        reconstructed_multimet_dir=rec_dir,
        output_dir=arch_dir / 'forcings_comp',
        trained_run_dir=stats.run_dir,
        epoch=spec.epochs,
        **comp_spec.as_kwargs(),
    )
    comp_sum = comp['summary']
    eval_sec = comp_sum['canonical_eval_sec']
    total_basins = comp_sum['total_basins']
    t_sec = stats.elapsed_sec
    row: dict[str, Any] = {
        'architecture': arch_key,
        'model_class': run_cfg.model,
        'head': run_cfg.head,
        'seq_length': run_cfg.seq_length,
        'lead_time': run_cfg.lead_time,
        'forecast_overlap': run_cfg.forecast_overlap,
        'predict_last_n': run_cfg.predict_last_n,
        'hidden_size': spec.hidden_size,
        'n_parameters': n_params,
        'epochs': spec.epochs,
        'n_train_samples': stats.n_samples,
        'train_total_sec': t_sec,
        'train_sec_per_epoch': t_sec / max(spec.epochs, 1),
        'train_samples_per_sec': (
            (stats.n_samples * spec.epochs) / max(t_sec, 1e-9)
        ),
        'train_batches_per_sec': (
            (stats.n_batches * spec.epochs) / max(t_sec, 1e-9)
        ),
        'eval_total_sec': eval_sec,
        'eval_basins_per_sec': total_basins / max(eval_sec, 1e-9),
        'rss_before_mb': stats.rss_before_mb,
        'rss_after_mb': stats.rss_after_mb,
        'rss_delta_mb': _non_negative_delta(
            stats.rss_after_mb, stats.rss_before_mb
        ),
        'cuda_peak_mb': stats.cuda_peak_mb,
        'total_basins': total_basins,
        **{k: comp_sum[k] for k in _ARCH_SUMMARY_KEYS},
    }
    return row, comp['per_lead_df'], stats.run_dir


def benchmark_architectures(  # noqa: PLR0913
    canonical_multimet_dir: Path | str,
    reconstructed_multimet_dir: Path | str,
    caravan_dir: Path | str,
    basin_file: Path | str,
    output_dir: Path | str,
    *,
    statics_dir: Path | str | None = None,
    device: str = 'cpu',
    architectures: list[str] | None = None,
    seq_length: int = 30,
    lead_time: int = 7,
    forecast_overlap: int | None = None,
    predict_last_n: int | None = None,
    hidden_size: int = 32,
    batch_size: int = 32,
    epochs: int = 2,
    seed: int = 42,
    train_start_date: str = '01/04/2018',
    train_end_date: str = '15/05/2018',
    test_start_date: str = '01/04/2018',
    test_end_date: str = '20/06/2018',
    hindcast_inputs: dict[str, list[str]] | list[str] | None = None,
    forecast_inputs: dict[str, list[str]] | list[str] | None = None,
    static_attributes: list[str] | None = None,
    target_variables: list[str] | None = None,
) -> dict[str, Any]:
    """Benchmark model architectures for throughput, memory, and accuracy."""
    spec = ModelBenchSpec.from_mapping(locals())
    out_dir, rec_dir = Path(output_dir), Path(reconstructed_multimet_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arch_list = [
        _resolve_architecture(a)[0]
        for a in (
            VALID_ARCHITECTURES if architectures is None else architectures
        )
    ]
    arch_rows, lead_dfs, trained_runs = [], [], {}
    for arch in arch_list:
        row, lead_df, run_dir = _benchmark_single_architecture(
            arch, spec, out_dir=out_dir, rec_dir=rec_dir
        )
        arch_rows.append(row)
        lead_dfs.append(lead_df)
        trained_runs[arch] = run_dir

    arch_df = pd.DataFrame(arch_rows)
    mem_df = pd.DataFrame(_benchmark_memory_scaling(spec, out_dir))
    by_lead_df = (
        pd.concat(lead_dfs, ignore_index=True) if lead_dfs else pd.DataFrame()
    )
    arch_csv = out_dir / 'architecture_benchmark.csv'
    mem_csv = out_dir / 'memory_scaling_benchmark.csv'
    arch_df.to_csv(arch_csv, index=False)
    mem_df.to_csv(mem_csv, index=False)
    by_lead_df.to_csv(
        out_dir / 'architecture_by_lead_benchmark.csv', index=False
    )
    return {
        'architecture_df': arch_df,
        'memory_df': mem_df,
        'by_lead_df': by_lead_df,
        'trained_runs': trained_runs,
        'architecture_csv': str(arch_csv),
        'memory_csv': str(mem_csv),
    }


def _safe_stat(values: list[float], fn: Callable[[Any], Any]) -> float:
    return float(fn(values)) if values else float('nan')


def _measure_basin_hot_vs_cold(
    tester: RegressionTester,
    eval_cfg: Config,
    data: dict[str, Any],
    state_path: Path,
    spec: ModelBenchSpec,
) -> tuple[float, float, float, np.ndarray]:
    """Measure save-state, cold-start, and hot-start forward pass latency."""
    model: BaseModel = tester.model
    device = tester.device
    seq_length, lead_time = spec.seq_length, spec.lead_time
    orig_model_seq = getattr(model, 'seq_length', seq_length)
    orig_cfg_seq = eval_cfg.seq_length

    def _timed(fn: Callable[[], Any]) -> tuple[Any, float]:
        _sync_device(device)
        t0 = time.perf_counter()
        result = fn()
        _sync_device(device)
        return result, (time.perf_counter() - t0) * _MS_PER_SEC

    try:
        model.reset_state()
        model.seq_length = eval_cfg.seq_length = seq_length
        with torch.inference_mode():
            _, save_ms = _timed(lambda: model.save_state(data, state_path))
            model.reset_state()
            cold_out, cold_ms = _timed(
                lambda: model(data)['y_hat'][:, -lead_time:, :]
            )
            model.reset_state()
            model.load_state_from_disk(state_path)
            model.seq_length = eval_cfg.seq_length = 0
            hot_data = {
                **data,
                'x_d_hindcast': {
                    k: v[:, :0, :] for k, v in data['x_d_hindcast'].items()
                },
                'x_d_forecast': {
                    k: v[:, -lead_time:, :]
                    for k, v in data['x_d_forecast'].items()
                },
            }
            hot_out, hot_ms = _timed(
                lambda: model(hot_data)['y_hat'][:, -lead_time:, :]
            )
    finally:
        model.seq_length = orig_model_seq
        eval_cfg.seq_length = orig_cfg_seq
        model.reset_state()
    return save_ms, cold_ms, hot_ms, (cold_out - hot_out).abs().cpu().numpy()


def _collect_last_sample_per_basin(
    tester: RegressionTester, eval_cfg: Config
) -> dict[str, dict[str, Any]]:
    """Load only the final valid sample per basin (O(N_basins) work)."""
    col = tester.dataset._sample_index.get_column('basin')  # noqa: SLF001
    b_idxs = get_samples_indexes(
        tester.dataset._basins,  # noqa: SLF001
        samples=list(tester.basins),
    )
    starts = np.searchsorted(col, b_idxs, side='left')
    ends = np.searchsorted(col, b_idxs, side='right')
    batches = [[int(e - 1)] for s, e in zip(starts, ends, strict=True) if e > s]
    if not batches:
        return {}
    loader = MultimetDataLoader(
        tester.dataset,
        lazy_load=eval_cfg.lazy_load,
        logging_level=eval_cfg.logging_level,
        batch_sampler=batches,
        num_workers=0,
        collate_fn=tester.dataset.collate_fn,
        pin_memory=False,
    )
    return {
        tester.dataset._basins[int(b['basin_index'][0].item())]: b  # noqa: SLF001
        for b in loader
    }


def _can_reuse_pretrained_run(
    run_dir: Path | None,
    *,
    model_name: str,
    spec: ModelBenchSpec,
    require_window_match: bool,
) -> bool:
    """Return True if ``run_dir`` matches architecture and feature shapes."""
    if run_dir is None or not (cfg_path := run_dir / 'config.yml').is_file():
        return False
    pre_cfg = Config(cfg_path)
    expected_targets = (
        ['streamflow']
        if spec.target_variables is None
        else list(spec.target_variables)
    )
    expected_statics = (
        list(DEFAULT_STATIC_ATTRIBUTES)
        if spec.static_attributes is None
        else list(spec.static_attributes)
    )
    expected_hindcast = (
        DEFAULT_HINDCAST_INPUTS
        if spec.hindcast_inputs is None
        else spec.hindcast_inputs
    )
    expected_forecast = (
        DEFAULT_FORECAST_INPUTS
        if spec.forecast_inputs is None
        else spec.forecast_inputs
    )
    if (
        pre_cfg.model != model_name
        or pre_cfg.head != 'regression'
        or pre_cfg.hidden_size != spec.hidden_size
        or list(pre_cfg.target_variables) != expected_targets
        or list(pre_cfg.static_attributes) != expected_statics
        or pre_cfg.hindcast_inputs != expected_hindcast
        or pre_cfg.forecast_inputs != expected_forecast
    ):
        return False
    return not require_window_match or (
        pre_cfg.seq_length == spec.seq_length
        and pre_cfg.lead_time == spec.lead_time
    )


def _run_hot_start_basin_loop(
    tester: RegressionTester,
    eval_cfg: Config,
    spec: ModelBenchSpec,
    configured_basins: list[str],
    state_dir: Path,
) -> dict[str, Any]:
    """Run one warmup pass then time cold vs. hot forward passes per basin."""
    samples = _collect_last_sample_per_basin(tester, eval_cfg)
    if first := next((b for b in configured_basins if b in samples), None):
        move_batch_to_device(samples[first], tester.device)
        warmup = state_dir / '_warmup_state.npz'
        try:
            _measure_basin_hot_vs_cold(
                tester, eval_cfg, samples[first], warmup, spec
            )
        finally:
            warmup.unlink(missing_ok=True)

    records: list[tuple[float, float, float, float, float]] = []
    failed = 0
    for basin in configured_basins:
        safe_basin = validate_safe_path_segment(basin, label='basin')
        if basin not in samples:
            failed += 1
            continue
        data = samples[basin]
        move_batch_to_device(data, tester.device)
        s_ms, c_ms, h_ms, diff = _measure_basin_hot_vs_cold(
            tester, eval_cfg, data, state_dir / f'state_{safe_basin}.npz', spec
        )
        if not np.all(np.isfinite(diff)):
            failed += 1
        records.append(
            (
                s_ms,
                c_ms,
                h_ms,
                float(np.max(diff)),
                float(np.sqrt(np.mean(diff**2))),
            )
        )

    save_l, cold_l, hot_l, max_d, rmse_d = (
        [r[i] for r in records] for i in range(5)
    )
    mean_cold = _safe_stat(cold_l, np.mean)
    mean_hot = _safe_stat(hot_l, np.mean)
    speedup = (
        mean_cold / max(mean_hot, 1e-9)
        if (math.isfinite(mean_cold) and math.isfinite(mean_hot))
        else float('nan')
    )
    return {
        'total_basins': len(configured_basins),
        'evaluated_basins': len(records),
        'failed_or_nan_basins': failed,
        'mean_save_state_ms': _safe_stat(save_l, np.mean),
        'mean_cold_forward_ms': mean_cold,
        'mean_hot_forward_ms': mean_hot,
        'hot_start_speedup_x': speedup,
        'max_abs_diff': _safe_stat(max_d, np.max),
        'median_max_abs_diff': _safe_stat(max_d, np.median),
        'mean_rmse_diff': _safe_stat(rmse_d, np.mean),
    }


def _benchmark_state_handoff_for_model(
    model_name: str,
    spec: ModelBenchSpec,
    *,
    out_dir: Path,
    configured_basins: list[str],
    pretrained_run_dir: Path | None = None,
) -> dict[str, Any]:
    """Benchmark LSTM state save/reload hot-start vs cold-start for 1 model."""
    arch_key, eff_model, _ = _resolve_architecture(model_name, 'regression')
    hs_root = out_dir / f'hot_start_state_{arch_key}'
    if pretrained_run_dir is not None and _paths_overlap(
        pretrained_run_dir, hs_root
    ):
        raise ValueError(
            f'Pretrained run directory ({pretrained_run_dir.resolve()}) must '
            f'not overlap hot-start directory ({hs_root.resolve()}).'
        )
    safe_rmtree_within(hs_root, out_dir)
    hs_root.mkdir(parents=True, exist_ok=True)

    if pretrained_run_dir is not None and _can_reuse_pretrained_run(
        pretrained_run_dir,
        model_name=eff_model,
        spec=spec,
        require_window_match=True,
    ):
        actual_run_dir = pretrained_run_dir
    else:
        train_root = hs_root / 'train'
        actual_run_dir = _train_fresh_run(
            _build_base_config_dict(
                replace(spec, model_name=arch_key, head='regression'),
                experiment_name=f'hs_{arch_key}',
                run_dir=train_root,
                epochs=1,
            ),
            run_root=train_root,
            parent_dir=hs_root,
            seed=spec.seed,
        ).run_dir

    eval_cfg = Config(actual_run_dir / 'config.yml')
    eval_cfg.update_config(
        {
            'batch_size': 1,
            'save_state': True,
            'device': spec.device,
            'test_basin_file': spec.basin_file,
            'targets_data_dir': spec.caravan_dir,
            'dynamics_data_dir': spec.canonical_multimet_dir,
            'statics_data_dir': (
                spec.caravan_dir
                if spec.statics_dir is None
                else spec.statics_dir
            ),
            'test_start_date': spec.test_start_date,
            'test_end_date': spec.test_end_date,
            'tester_skip_obs_all_nan': False,
        }
    )
    _assert_no_fallback_or_imputation(eval_cfg)
    tester = RegressionTester(eval_cfg, run_dir=actual_run_dir, period='test')
    _, weight_path, _ = resolve_checkpoint(actual_run_dir)
    load_model_weights(tester.model, weight_path, tester.device)
    tester.model.eval()

    state_dir = hs_root / 'saved_states'
    state_dir.mkdir(parents=True, exist_ok=True)
    return {
        'model': eff_model,
        'seq_length': spec.seq_length,
        'lead_time': spec.lead_time,
        'forecast_overlap': eval_cfg.forecast_overlap,
        **_run_hot_start_basin_loop(
            tester, eval_cfg, spec, configured_basins, state_dir
        ),
    }


def _metric_series(df: pd.DataFrame, metric: str, target_var: str) -> pd.Series:
    """Return metric column for single-target or multi-target CSVs."""
    for col in (metric, f'{target_var}_{metric}'):
        if col in df.columns:
            return df[col]
    raise KeyError(
        f'Metric {metric!r} not found in columns {list(df.columns)}.'
    )


def _benchmark_warm_start_convergence(
    spec: ModelBenchSpec,
    *,
    out_dir: Path,
    configured_basins: list[str],
    pretrained_run_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Compare checkpoint warm-start fine-tuning vs cold-start convergence."""
    conv_root = out_dir / 'hot_start_convergence'
    if pretrained_run_dir is not None and _paths_overlap(
        pretrained_run_dir, conv_root
    ):
        raise ValueError(
            f'Pretrained run directory ({pretrained_run_dir.resolve()}) must '
            f'not overlap warm-start directory ({conv_root.resolve()}).'
        )
    safe_rmtree_within(conv_root, out_dir)
    conv_root.mkdir(parents=True, exist_ok=True)

    base_spec = replace(
        spec, model_name='mean_embedding_forecast_lstm', head='regression'
    )

    def _train(
        name: str,
        subdir: str,
        sub_spec: ModelBenchSpec,
        extra: dict[str, Any] | None = None,
    ) -> _TrainRunStats:
        root = conv_root / subdir
        cfg_d = _build_base_config_dict(
            sub_spec, experiment_name=name, run_dir=root
        )
        if extra:
            cfg_d.update(extra)
        return _train_fresh_run(
            cfg_d, run_root=root, parent_dir=conv_root, seed=sub_spec.seed
        )

    if pretrained_run_dir is not None and _can_reuse_pretrained_run(
        pretrained_run_dir,
        model_name='mean_embedding_forecast_lstm',
        spec=base_spec,
        require_window_match=False,
    ):
        base_run_dir = pretrained_run_dir
    else:
        base_run_dir = _train('pretrain_base', 'pretrain', base_spec).run_dir

    next_seed = spec.seed + 1
    run_spec = replace(base_spec, seed=next_seed)
    cold_stats = _train('cold_start_train', 'cold_start', run_spec)
    warm_stats = _train(
        'warm_start_finetune',
        'warm_start',
        run_spec,
        extra={
            'base_run_dir': str(base_run_dir),
            'is_finetuning': True,
            'finetune_modules': ['hindcast_lstm', 'forecast_lstm', 'head'],
        },
    )

    rows: list[dict[str, Any]] = []
    for mode_name, stats in (
        ('cold_start', cold_stats),
        ('warm_start_checkpoint', warm_stats),
    ):
        r_cfg = Config(stats.run_dir / 'config.yml')
        _assert_no_fallback_or_imputation(r_cfg)
        target_var = r_cfg.target_variables[0]
        for ep in range(1, spec.epochs + 1):
            _seed_all(next_seed)
            start_evaluation(
                cfg=r_cfg, run_dir=stats.run_dir, epoch=ep, period='test'
            )
            df_m = pd.read_csv(
                stats.run_dir
                / 'test'
                / f'model_epoch{ep:03d}'
                / 'test_metrics.csv'
            )
            cols = {
                m: _metric_series(df_m, m, target_var)
                for m in ('NSE', 'KGE', 'RMSE')
            }
            rows.append(
                {
                    'init_mode': mode_name,
                    'epoch': ep,
                    'total_basins': len(configured_basins),
                    'evaluated_basins': len(df_m),
                    'failed_or_nan_basins': (
                        int(cols['NSE'].isna().sum())
                        + max(0, len(configured_basins) - len(df_m))
                    ),
                    **{
                        f'{agg}_{m}': float(getattr(cols[m], agg)())
                        for m in ('NSE', 'KGE', 'RMSE')
                        for agg in ('median', 'mean')
                    },
                    'train_sec_per_epoch': (
                        stats.elapsed_sec / max(spec.epochs, 1)
                    ),
                }
            )
    return rows


def benchmark_hot_start(  # noqa: PLR0913
    canonical_multimet_dir: Path | str,
    caravan_dir: Path | str,
    basin_file: Path | str,
    output_dir: Path | str,
    *,
    statics_dir: Path | str | None = None,
    device: str = 'cpu',
    seq_length: int = 30,
    lead_time: int = 7,
    forecast_overlap: int | None = None,
    predict_last_n: int | None = None,
    hidden_size: int = 32,
    batch_size: int = 32,
    epochs: int = 3,
    seed: int = 42,
    train_start_date: str = '01/04/2018',
    train_end_date: str = '15/05/2018',
    test_start_date: str = '01/04/2018',
    test_end_date: str = '20/06/2018',
    hindcast_inputs: dict[str, list[str]] | list[str] | None = None,
    forecast_inputs: dict[str, list[str]] | list[str] | None = None,
    static_attributes: list[str] | None = None,
    target_variables: list[str] | None = None,
    pretrained_run_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Benchmark LSTM state-handoff hot-start and checkpoint warm-start."""
    spec = ModelBenchSpec.from_mapping(locals())
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configured_basins = load_basin_file(spec.basin_file)
    pre_path = None if pretrained_run_dir is None else Path(pretrained_run_dir)
    if pre_path is not None and not pre_path.is_dir():
        raise FileNotFoundError(
            f'Pretrained run directory not found: {pre_path}'
        )

    state_df = pd.DataFrame(
        [
            _benchmark_state_handoff_for_model(
                m,
                spec,
                out_dir=out_dir,
                configured_basins=configured_basins,
                pretrained_run_dir=pre_path,
            )
            for m in ('handoff_forecast_lstm', 'mean_embedding_forecast_lstm')
        ]
    )
    conv_df = pd.DataFrame(
        _benchmark_warm_start_convergence(
            spec,
            out_dir=out_dir,
            configured_basins=configured_basins,
            pretrained_run_dir=pre_path,
        )
    )
    state_csv = out_dir / 'hot_start_state_benchmark.csv'
    conv_csv = out_dir / 'hot_start_convergence_benchmark.csv'
    state_df.to_csv(state_csv, index=False)
    conv_df.to_csv(conv_csv, index=False)
    return {
        'state_df': state_df,
        'convergence_df': conv_df,
        'state_csv': str(state_csv),
        'convergence_csv': str(conv_csv),
    }


def _sanitize_json(obj: object) -> object:
    """Recursively replace non-finite floats with ``None`` for RFC 8259."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    return (
        [_sanitize_json(v) for v in obj]
        if isinstance(obj, (list, tuple))
        else obj
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``benchmarks.model``."""
    parser = argparse.ArgumentParser(
        prog='python -m benchmarks.model',
        description='Canonical & Reconstructed MultiMet Model Benchmark Suite.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--mode',
        choices=(
            'all',
            'compare-forcings',
            'forcing-sensitivity',
            'architectures',
            'hot-start',
        ),
        default='all',
        help='Benchmark sub-suite to run.',
    )
    parser.add_argument(
        '--canonical-multimet-dir',
        '--canonical-dynamics-dir',
        dest='canonical_multimet_dir',
        type=Path,
        required=True,
        help='Path to canonical MultiMet Zarr directory.',
    )
    parser.add_argument(
        '--reconstructed-multimet-dir',
        '--reconstructed-dynamics-dir',
        dest='reconstructed_multimet_dir',
        type=Path,
        default=None,
        help='Path to reconstructed MultiMet Zarr dir (skip in hot-start).',
    )
    parser.add_argument(
        '--caravan-dir',
        '--targets-dir',
        dest='caravan_dir',
        type=Path,
        required=True,
        help='Path to Caravan directory (streamflow.zarr and attributes.zarr).',
    )
    parser.add_argument(
        '--statics-dir',
        type=Path,
        default=None,
        help='Optional statics directory (defaults to --caravan-dir).',
    )
    parser.add_argument(
        '--basin-file',
        '--basins-file',
        dest='basin_file',
        type=Path,
        required=True,
        help='Path to text file listing gauge IDs.',
    )
    parser.add_argument(
        '--output-dir',
        '-o',
        dest='output_dir',
        type=Path,
        required=True,
        help='Directory to write benchmark CSV/JSON outputs.',
    )
    for flag, typ, default, hlp in (
        ('--seq-length', positive_int, 30, 'Hindcast length in days.'),
        ('--lead-time', positive_int, 7, 'Forecast lead time in days.'),
        ('--forecast-overlap', non_negative_int, None, 'Overlap window days.'),
        ('--predict-last-n', positive_int, None, 'Trailing loss/eval steps.'),
        ('--hidden-size', positive_int, 32, 'LSTM hidden state width.'),
        ('--batch-size', positive_int, 32, 'Training mini-batch size.'),
        ('--epochs', positive_int, 2, 'Training epochs per benchmark run.'),
        ('--seed', int, 42, 'Random seed for deterministic runs.'),
        ('--device', str, 'cpu', "PyTorch device, e.g. 'cpu' or 'cuda:0'."),
        (
            '--train-start-date',
            _ddmmyyyy_date,
            '01/04/2018',
            'Train start (DD/MM/YYYY).',
        ),
        (
            '--train-end-date',
            _ddmmyyyy_date,
            '15/05/2018',
            'Train end (DD/MM/YYYY).',
        ),
        (
            '--test-start-date',
            _ddmmyyyy_date,
            '01/04/2018',
            'Eval start (DD/MM/YYYY).',
        ),
        (
            '--test-end-date',
            _ddmmyyyy_date,
            '20/06/2018',
            'Eval end (DD/MM/YYYY).',
        ),
    ):
        parser.add_argument(flag, type=typ, default=default, help=hlp)
    parser.add_argument(
        '--architectures',
        nargs='+',
        choices=VALID_ARCHITECTURES,
        default=None,
        help='Architectures to benchmark (all valid if omitted).',
    )
    args = parser.parse_args(argv)
    if (
        args.mode
        in ('all', 'compare-forcings', 'forcing-sensitivity', 'architectures')
        and args.reconstructed_multimet_dir is None
    ):
        parser.error(
            f'--reconstructed-multimet-dir is required for --mode '
            f'{args.mode!r}.'
        )
    return args


def run_benchmark(argv: list[str] | None = None) -> dict[str, Any]:
    """Execute the model benchmark suite from CLI args and return summary."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec = ModelBenchSpec.from_mapping(vars(args))
    base_kw = spec.as_kwargs(exclude=('model_name', 'head'))
    results: dict[str, Any] = {}
    trained_runs: dict[str, Path] = {}

    if args.mode in ('all', 'architectures'):
        arch_res = benchmark_architectures(
            reconstructed_multimet_dir=args.reconstructed_multimet_dir,
            output_dir=args.output_dir / 'architectures',
            architectures=args.architectures,
            **base_kw,
        )
        trained_runs = arch_res['trained_runs']
        results['architectures'] = arch_res['architecture_df'].to_dict(
            orient='records'
        )
        results['memory_scaling'] = arch_res['memory_df'].to_dict(
            orient='records'
        )

    reused_run = trained_runs.get('mean_embedding_forecast_lstm')
    if args.mode in ('all', 'compare-forcings', 'forcing-sensitivity'):
        comp_res = compare_forcings(
            reconstructed_multimet_dir=args.reconstructed_multimet_dir,
            output_dir=args.output_dir / 'compare_forcings',
            trained_run_dir=reused_run,
            epoch=args.epochs if reused_run is not None else None,
            **spec.as_kwargs(),
        )
        reused_run = reused_run or comp_res['trained_run_dir']
        results['compare_forcings'] = comp_res['summary']

    if args.mode in ('all', 'hot-start'):
        hs_res = benchmark_hot_start(
            output_dir=args.output_dir / 'hot_start',
            pretrained_run_dir=reused_run,
            **base_kw,
        )
        results['hot_start_state'] = hs_res['state_df'].to_dict(
            orient='records'
        )
        results['hot_start_convergence'] = hs_res['convergence_df'].to_dict(
            orient='records'
        )

    (args.output_dir / 'benchmark_summary.json').write_text(
        json.dumps(_sanitize_json(results), indent=2, allow_nan=False),
        encoding='utf-8',
    )
    return results


def main(argv: list[str] | None = None) -> int:
    """Run the ``python -m benchmarks.model`` CLI entrypoint."""
    run_benchmark(argv)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
