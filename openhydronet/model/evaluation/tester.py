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

"""Tester classes that run a trained model and score its predictions."""

import contextlib
import itertools
import logging
import random
import re
import shutil
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.cuda
import xarray
import zarr
from torch.amp import autocast
from torch.utils.data import Dataset

from openhydronet.model.datasetzoo import get_dataset
from openhydronet.model.datasetzoo.multimet import MultimetDataLoader
from openhydronet.model.datautils.utils import load_basin_file
from openhydronet.model.datautils.validate_samples import (
    normalize_nan_handling_method,
    validate_model_nan_handling,
)
from openhydronet.model.evaluation import plots
from openhydronet.model.evaluation.assimilation import Assimilation
from openhydronet.model.evaluation.metrics import (
    calculate_metrics,
    resolve_metric_names,
)
from openhydronet.model.evaluation.utils import (
    BasinBatchSampler,
    get_samples_indexes,
    metrics_to_dataframe,
)
from openhydronet.model.modelzoo import (
    get_model,
    get_model_class,
    load_model_weights,
    validate_local_static_attributes_support,
)
from openhydronet.model.modelzoo.basemodel import BaseModel
from openhydronet.model.training import get_loss_obj, get_regularization_obj
from openhydronet.model.training.logger import Logger, do_log_figures
from openhydronet.model.utils import move_batch_to_device, resolve_checkpoint
from openhydronet.model.utils.config import (
    VALID_STATE_FORMATS,
    Config,
    TesterSamplesReduction,
)
from openhydronet.model.utils.tqdm import AutoRefreshTqdm
from openhydronet.utils.file_paths import validate_safe_path_segment

LOGGER = logging.getLogger(__name__)

_CMAL_DET_MEAN_INDEX = 0
_CMAL_DET_MEDIAN_INDEX = 5
_BatchDict = dict[str, Any]


class BaseTester(object):
    """Base class to run inference on a model.

    Use subclasses of this class to evaluate a trained model on its train, test, or validation period.
    For regression settings, `RegressionTester` is used; for uncertainty prediction, `UncertaintyTester`.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    run_dir : Path
        Path to the run directory.
    period : {'train', 'validation', 'test'}, optional
        The period to evaluate, by default 'test'.
    init_model : bool, optional
        If True, the model weights will be initialized with the checkpoint from the last available epoch in `run_dir`.
    """

    def __init__(
        self,
        cfg: Config,
        run_dir: Path,
        period: str = 'test',
        init_model: bool = True,
    ):
        self.cfg = cfg
        self.run_dir = run_dir
        self.init_model = init_model
        if period in ['train', 'validation', 'test']:
            self.period = period
        else:
            raise ValueError(
                f'Invalid period {period}. Must be one of ["train", "validation", "test"]'
            )

        if getattr(self.cfg, 'hot_start_path', None) is not None:
            if self.cfg.batch_size != 1:
                raise ValueError(
                    f'Hot-start inference requires batch_size=1 per basin. '
                    f'Got batch_size={self.cfg.batch_size}.'
                )

        if (
            getattr(self.cfg, 'save_state', False)
            or getattr(self.cfg, 'hot_start_path', None) is not None
        ):
            _ = self.cfg.save_state_format
        if (
            getattr(self.cfg, 'save_state', False)
            and self.period != 'train'
            and (self.cfg.batch_size != 1 or self.cfg.seq_length == 0)
        ):
            LOGGER.warning(
                'save_state=True is intended for batch_size=1 and '
                'seq_length > 0 (got batch_size=%s, seq_length=%s).',
                self.cfg.batch_size,
                self.cfg.seq_length,
            )

        # determine device
        self._set_device()

        if cfg.local_static_attributes:
            validate_local_static_attributes_support(cfg, get_model_class(cfg))
        if normalize_nan_handling_method(cfg.nan_handling_method) not in (
            None,
            'none',
        ):
            validate_model_nan_handling(
                get_model_class(cfg), cfg.nan_handling_method
            )

        if self.init_model:
            self.model = get_model(cfg).to(self.device)
            validate_model_nan_handling(self.model, cfg.nan_handling_method)

        self._disable_pbar = cfg.verbose == 0

        # pre-initialize variables, defined in class methods
        self.basins = None

        # initialize loss object to compute the loss of the evaluation data
        self.loss_obj = get_loss_obj(cfg)
        self.loss_obj.set_regularization_terms(
            get_regularization_obj(cfg=self.cfg)
        )

        # data assimilation engine, only built if the run config defines one
        assimilation_config = cfg.assimilation_config
        self.assimilation = (
            Assimilation(assimilation_config)
            if assimilation_config is not None
            else None
        )
        # Fail before the dataset is loaded if the model cannot assimilate the
        # configured components (e.g. HandoffForecastLSTM supports none).
        if self.assimilation is not None and cfg.assimilate and self.init_model:
            self.model.validate_assimilation_components(
                assimilation_config.assimilation_components
            )
        self._load_run_data()  # Sets self.basins

        self.dataset = self._get_dataset_all()

        exclude_basins = set(self._calc_exclude_basins())  # Needs self.dataset
        self.basins = [e for e in self.basins if e not in exclude_basins]

    def _set_device(self):
        if self.cfg.device is not None:
            if self.cfg.device.startswith('cuda'):
                gpu_id = int(self.cfg.device.split(':')[-1])
                if gpu_id >= torch.cuda.device_count():
                    raise RuntimeError(
                        f'This machine does not have GPU #{gpu_id} '
                    )
                else:
                    self.device = torch.device(self.cfg.device)
            elif self.cfg.device == 'mps':
                if torch.backends.mps.is_available():
                    self.device = torch.device('mps')
                else:
                    raise RuntimeError('MPS device is not available.')
            else:
                self.device = torch.device('cpu')
        else:
            if torch.cuda.is_available():
                self.device = torch.device('cuda:0')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')

    def _load_run_data(self):
        """Load run specific data from run directory"""

        # get list of basins
        self.basins = load_basin_file(
            getattr(self.cfg, f'{self.period}_basin_file')
        )

    def _get_weight_file(self, epoch: int | None) -> Path:
        """Return the checkpoint weight file for ``epoch`` (or latest)."""
        if epoch is None:
            _, weight_file, _ = resolve_checkpoint(
                self.run_dir, label='run_dir'
            )
            return weight_file
        return self.run_dir / f'model_epoch{str(epoch).zfill(3)}.pt'

    def _load_weights(self, epoch: int | None = None) -> None:
        """Load weights of a certain (or the last) epoch into the model."""
        weight_file = self._get_weight_file(epoch)

        LOGGER.info('Using the model weights from %s', weight_file)
        load_model_weights(self.model, weight_file, self.device)

    def _get_dataset_all(self) -> Dataset:
        """Get dataset for all basins."""
        return get_dataset(
            cfg=self.cfg,
            is_train=False,
            period=self.period,
            basins=None,
            compute_scaler=False,
        )

    @contextlib.contextmanager
    def _isolated_random_seeds(self) -> Iterator[None]:
        """Temporarily seed RNGs for deterministic evaluation, then restore."""
        raw_seed = getattr(self.cfg, 'seed', None)
        seed = (
            raw_seed
            if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
            else 42
        )
        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_active = (
            torch.cuda.is_available()
            and (
                torch.cuda.is_initialized()
                or getattr(self, 'device', torch.device('cpu')).type == 'cuda'
            )
        )
        cuda_states = torch.cuda.get_rng_state_all() if cuda_active else None
        mps_active = (
            hasattr(torch, 'mps')
            and hasattr(torch.backends, 'mps')
            and torch.backends.mps.is_available()
        )
        mps_state = torch.mps.get_rng_state() if mps_active else None
        try:
            random.seed(seed)
            np.random.seed(seed)
            if cuda_active or mps_active:
                torch.manual_seed(seed)
            else:
                torch.default_generator.manual_seed(seed)
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)

    def evaluate(
        self,
        epoch: int | None = None,
        save_results: bool = True,
        metrics: str
        | Sequence[str]
        | Mapping[str, str | Sequence[str]]
        | None = None,
        model: torch.nn.Module | None = None,
        experiment_logger: Logger | None = None,
        data_assimilation: bool | None = None,
    ) -> None:
        """Evaluate the model.

        Every metric in ``metrics`` is reported per basin and target variable
        as an un-suffixed aggregate and, when more than one step is predicted,
        once more per predicted step. The un-suffixed value (e.g. ``NSE``)
        pools the observation and simulation pairs of all ``predict_last_n``
        predicted steps, including the nowcast step (``time_step == 0``), into
        one series before scoring (the three peak metrics -- ``Peak-Timing``,
        ``Missed-Peaks``, and ``Peak-MAPE`` -- average their per-step scores
        instead of splicing peaks across steps). The per-step values carry a
        step suffix: ``NSE_lead{k}`` for forecast lead ``time_step == k >= 1``,
        ``NSE_hindcast`` for ``time_step == 0``, and ``NSE_hindcast{n}`` for
        ``time_step == -n``.

        Parameters
        ----------
        epoch : int, optional
            Define a specific epoch to evaluate. By default, the weights of the last epoch are used.
        save_results : bool, optional
            If True, stores the evaluation results in the run directory. By default, True.
        metrics : str | Sequence[str] | Mapping[str, str | Sequence[str]]
            Metrics to compute during evaluation. Can be a metric name (e.g.
            ``'NSE'`` or ``'all'``), a sequence of metric names, or a mapping
            from target variables to metric names or sequences. Optional; by
            default, ``self.cfg.metrics`` is used. Pass an empty list to skip
            metric computation.
        model : torch.nn.Module, optional
            If a model is passed, this is used for validation.
        experiment_logger : Logger, optional
            Logger can be passed during training to log metrics
        data_assimilation : bool, optional
            If True, the model outputs are corrected by data assimilation
            before they are evaluated, and the output files get the suffix
            `_data_assimilation`. By default, the `assimilate` config value
            is used.
        """
        if metrics is None:
            metrics = self.cfg.metrics
        if metrics is None:
            metrics = []
        if isinstance(metrics, Mapping):
            if metrics:
                missing_targets = [
                    t for t in self.cfg.target_variables if t not in metrics
                ]
                if missing_targets:
                    raise KeyError(
                        'Metrics mapping is missing target variable(s): '
                        f'{missing_targets}'
                    )
                metrics = {
                    target: resolve_metric_names(metrics[target])
                    for target in self.cfg.target_variables
                }
            else:
                metrics = {}
        else:
            metrics = resolve_metric_names(metrics)
        if data_assimilation is None:
            data_assimilation = self.cfg.assimilate
        if data_assimilation and self.assimilation is None:
            raise ValueError(
                'Data assimilation requested but no assimilation_config is '
                'defined in the run config. Add an assimilation_config block '
                'to a copy of the config and pass it via --config-file.'
            )
        # DA outputs never overwrite the regular evaluation outputs.
        suffix = '_data_assimilation' if data_assimilation else ''

        if model is None:
            if self.init_model:
                self._load_weights(epoch=epoch)
                model = self.model
            else:
                raise RuntimeError(
                    'No model was initialized for the evaluation'
                )

        with self._isolated_random_seeds():
            self._run_evaluation(
                model=model,
                epoch=epoch,
                save_results=save_results,
                metrics=metrics,
                experiment_logger=experiment_logger,
                data_assimilation=data_assimilation,
                suffix=suffix,
            )

    def _run_evaluation(
        self,
        *,
        model: torch.nn.Module,
        epoch: int | None,
        save_results: bool,
        metrics: list[str] | dict[str, list[str]],
        experiment_logger: Logger | None,
        data_assimilation: bool,
        suffix: str,
    ) -> None:
        """Execute evaluation inside an isolated RNG context."""
        # during validation, depending on settings, only evaluate on a random subset of basins
        basins = self.basins
        if (
            self.period == 'validation'
            and self.cfg.validate_n_random_basins >= 1
            and len(basins) > self.cfg.validate_n_random_basins
        ):
            basins = random.sample(basins, k=self.cfg.validate_n_random_basins)

        model.eval()

        # The sample index stores each basin as its position in the dataset's
        # full basin list, not in `self.basins`, which `_calc_exclude_basins`
        # may have shortened.
        batch_sampler = BasinBatchSampler(
            sample_index=self.dataset._sample_index,
            batch_size=self.cfg.batch_size,
            basins_indexes=get_samples_indexes(
                self.dataset._basins, samples=list(basins)
            ),
        )
        loader = MultimetDataLoader(
            self.dataset,
            lazy_load=self.cfg.lazy_load,
            logging_level=self.cfg.logging_level,
            batch_sampler=batch_sampler,
            num_workers=0,
            collate_fn=self.dataset.collate_fn,
            pin_memory=True,  # avoid 1 of 2 mem copies to gpu
        )

        # validate_n_random_basins < 1 means all basins, so it sets no limit
        max_figures = min(self.cfg.log_n_figures, len(basins))
        if self.cfg.validate_n_random_basins >= 1:
            max_figures = min(max_figures, self.cfg.validate_n_random_basins)
        basins_for_figures = random.sample(list(basins), k=max_figures)

        eval_data_it = self._evaluate(
            model,
            loader,
            basins,
            data_assimilation=data_assimilation,
            suffix=suffix,
        )
        pbar = AutoRefreshTqdm(
            eval_data_it,
            file=sys.stdout,
            disable=self._disable_pbar,
            total=len(basins),
        )
        if self.period == 'validation':
            pbar.set_description('# Validation')
        else:
            pbar.set_description(
                '# Inference' if self.cfg.inference_mode else '# Evaluation'
            )

        self._ensure_no_previous_results_saved(epoch, suffix=suffix)

        metrics_results = {}
        csv_columns_cache: list[str] | None = None

        for basin_data in pbar:
            basin = basin_data['basin']
            y_hat = basin_data['preds']
            y = basin_data['obs']
            dates = basin_data['dates']
            all_losses = basin_data['mean_losses']

            # log loss of this basin plus number of samples in the logger to compute epoch aggregates later
            if experiment_logger is not None:
                experiment_logger.log_step(
                    **{k: (v, len(loader)) for k, v in all_losses.items()}
                )

            # Create data_vars dictionary for the xarray.Dataset
            data_vars = self._create_xarray_data_vars(y_hat, y)

            # Create coords dictionary for the xarray.Dataset. 'date' can be
            # directly inferred from the dates array. We index the sample by
            # the date of the last timestep of the sequence. The 'time_step'
            # index that specifies the position in the output sequence
            # (relative to the end) can be inferred by computing the timedelta
            # of the dates. If this is a forecast model, `date` should refer
            # to the issue dates and the `time_step` coordinates should be
            # positive for positive lead times (negative for any lookback into
            # the hindcast).
            time_step_coords = (
                (dates[0, :] - dates[0, -1]) / pd.Timedelta('1D')
            ).astype(np.int64)
            date_coords = dates[:, -1]
            if hasattr(self.dataset, 'lead_time') and self.dataset.lead_time:
                time_step_coords += self.dataset.lead_time
                min_lead_time = getattr(self.dataset, 'min_lead_time', 1)
                date_coords = dates[:, -1] - (
                    self.dataset.lead_time - min_lead_time
                ) * pd.Timedelta('1D')
            coords = {'date': date_coords, 'time_step': time_step_coords}
            xr = xarray.Dataset(data_vars=data_vars, coords=coords)
            xr = xr.reindex(
                {
                    'date': pd.DatetimeIndex(
                        pd.date_range(
                            xr['date'].to_numpy()[0],
                            xr['date'].to_numpy()[-1],
                            freq='1D',
                        ),
                        name='date',
                    )
                }
            )
            xr = self.dataset.scaler.unscale(xr)
            results = {'xr': xr}

            date_range = pd.date_range(
                start=dates[0, -1],
                end=dates[-1, -1],
                freq='1D',
            )

            if metrics:
                for target_variable in self.cfg.target_variables:
                    var_metrics = (
                        metrics[target_variable]
                        if isinstance(metrics, Mapping)
                        else metrics
                    )
                    if not var_metrics:
                        continue
                    target_results = self._evaluate_target_metrics(
                        xr=xr,
                        basin=basin,
                        target_variable=target_variable,
                        var_metrics=var_metrics,
                        date_range=date_range,
                    )
                    if experiment_logger is not None:
                        experiment_logger.log_step(**target_results)
                    results.update(target_results)

            if basin in basins_for_figures:
                self._create_and_log_figures(
                    basin, results, experiment_logger, epoch or -1, suffix
                )

            csv_columns_cache = self._save_incremental_results(
                basin,
                results=results,
                save_results=save_results,
                epoch=epoch,
                suffix=suffix,
                data_assimilation=data_assimilation,
                metrics=metrics,
                existing_columns=csv_columns_cache,
            )

            if metrics and not experiment_logger:
                for name, metric in results.items():
                    if name == 'xr':
                        continue
                    metrics_results.setdefault(name, []).append(metric)

        if metrics and not experiment_logger:
            for name, metric in metrics_results.items():
                median = np.nanmedian(metric)
                LOGGER.info('%s median=%f', name, median)

        # Consolidate metadata for the output Zarr store if one was created
        if (
            (self.cfg.inference_mode or data_assimilation)
            and self.period == 'test'
            and save_results
        ):
            parent_directory = self._parent_directory_for_results(epoch)
            result_file = (
                parent_directory / f'{self.period}_results{suffix}.zarr'
            )
            if result_file.exists():
                zarr.consolidate_metadata(str(result_file))
                LOGGER.debug('Consolidated metadata for %s', result_file)

    def _prepare_target_series(
        self,
        xr: xarray.Dataset,
        target_variable: str,
        date_range: pd.DatetimeIndex,
    ) -> tuple[xarray.DataArray, xarray.DataArray]:
        """Return `(time_step, datetime)` observed and reduced simulated arrays."""
        obs_steps = (
            xr[f'{target_variable}_obs']
            .rename({'date': 'datetime'})
            .assign_coords(datetime=date_range)
        )
        sim_steps = (
            xr[f'{target_variable}_sim']
            .rename({'date': 'datetime'})
            .assign_coords(datetime=date_range)
        )
        if target_variable in self.cfg.clip_targets_to_zero:
            sim_steps = xarray.where(sim_steps < 0, 0, sim_steps)
        if 'samples' in sim_steps.dims:
            is_cmal_det = self.cfg.head.lower() == 'cmal_deterministic'
            match self.cfg.tester_sample_reduction:
                case TesterSamplesReduction.MEAN:
                    sim_steps = (
                        sim_steps.isel(samples=_CMAL_DET_MEAN_INDEX)
                        if is_cmal_det
                        else sim_steps.mean(dim='samples')
                    )
                case TesterSamplesReduction.MEDIAN:
                    sim_steps = (
                        sim_steps.isel(samples=_CMAL_DET_MEDIAN_INDEX)
                        if is_cmal_det
                        else sim_steps.median(dim='samples')
                    )
                case _:
                    raise ValueError(
                        'Unsupported tester_sample_reduction: '
                        f'{self.cfg.tester_sample_reduction!r}'
                    )
        return (
            obs_steps.transpose('time_step', 'datetime'),
            sim_steps.transpose('time_step', 'datetime'),
        )

    @staticmethod
    def _has_valid_values(obs: xarray.DataArray, sim: xarray.DataArray) -> bool:
        """Return True if neither ``obs`` nor ``sim`` is entirely NaN."""
        has_valid_obs = not bool(np.isnan(obs.to_numpy()).all())
        has_valid_sim = not bool(np.isnan(sim.to_numpy()).all())
        return has_valid_obs and has_valid_sim

    @staticmethod
    def _time_step_suffix(time_step: int) -> str:
        """Return the metric-name suffix of a ``time_step`` coordinate."""
        if time_step >= 1:
            return f'lead{time_step}'
        if time_step == 0:
            return 'hindcast'
        return f'hindcast{abs(time_step)}'

    def _score_series(
        self,
        obs: xarray.DataArray,
        sim: xarray.DataArray,
        var_metrics: list[str],
        warning_label: str,
    ) -> dict[str, float]:
        """Score ``obs`` vs ``sim``, or warn and return NaN if all-NaN."""
        if self._has_valid_values(obs, sim):
            return calculate_metrics(
                obs, sim, metrics=var_metrics, resolution='1D'
            )
        LOGGER.warning(
            '%s has all-NaN obs or sim; setting metrics to NaN.', warning_label
        )
        return dict.fromkeys(var_metrics, np.nan)

    def _evaluate_target_metrics(
        self,
        xr: xarray.Dataset,
        basin: str,
        target_variable: str,
        var_metrics: list[str],
        date_range: pd.DatetimeIndex,
    ) -> dict[str, float]:
        """Compute aggregate and per-step metrics for one target variable."""
        obs_steps, sim_steps = self._prepare_target_series(
            xr, target_variable, date_range
        )
        metric_prefix = (
            f'{target_variable}_' if len(self.cfg.target_variables) > 1 else ''
        )
        time_steps = [int(ts) for ts in obs_steps['time_step'].to_numpy()]
        step_suffixes = (
            [self._time_step_suffix(ts) for ts in time_steps]
            if len(time_steps) > 1
            else []
        )

        if not self._has_valid_values(obs_steps, sim_steps):
            LOGGER.warning(
                'Basin %s target %s has all-NaN obs or sim; setting metrics '
                'to NaN.',
                basin,
                target_variable,
            )
            nan_keys = [f'{metric_prefix}{name}' for name in var_metrics] + [
                f'{metric_prefix}{name}_{step_suffix}'
                for step_suffix in step_suffixes
                for name in var_metrics
            ]
            return dict.fromkeys(nan_keys, np.nan)

        obs_all = obs_steps.stack(sample=('time_step', 'datetime'))
        sim_all = sim_steps.stack(sample=('time_step', 'datetime'))
        aggregate_values = calculate_metrics(
            obs_all,
            sim_all,
            metrics=var_metrics,
            resolution='1D',
        )
        target_results = {
            f'{metric_prefix}{name}': value
            for name, value in aggregate_values.items()
        }
        for step_idx, step_suffix in enumerate(step_suffixes):
            step_values = self._score_series(
                obs_steps.isel(time_step=step_idx, drop=True),
                sim_steps.isel(time_step=step_idx, drop=True),
                var_metrics,
                f'Target {target_variable} step {step_suffix}',
            )
            for metric_name, metric_val in step_values.items():
                target_results[f'{metric_prefix}{metric_name}_{step_suffix}'] = (
                    metric_val
                )
        return target_results

    def _period_dates(self) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
        """Return the start and end dates of the evaluated period."""
        if self.period == 'validation':
            return self.cfg.validation_start_date, self.cfg.validation_end_date
        if self.period == 'train':
            return self.cfg.train_start_date, self.cfg.train_end_date
        return self.cfg.test_start_date, self.cfg.test_end_date

    def _calc_exclude_basins(self) -> Iterator[str]:
        """Yield basins whose targets are all-NaN over the evaluated period."""
        if not self.cfg.tester_skip_obs_all_nan:
            return

        period_start, period_end = self._period_dates()

        if self.cfg.lazy_load:
            LOGGER.warning(
                'tester_skip_obs_all_nan combined with lazy_load may be slow, '
                'it goes over all the data.'
            )

        if not self.basins:
            return

        observations = (
            self.dataset._dataset[self.cfg.target_variables]
            .sel(basin=self.basins)
            .to_array(dim='__target__')
        )
        record_dates = observations.date.to_numpy()
        if len(record_dates) == 0:
            return

        in_period = np.zeros(len(record_dates), dtype=bool)
        for start, end in zip(period_start, period_end, strict=True):
            in_period |= (record_dates >= np.datetime64(start)) & (
                record_dates <= np.datetime64(end)
            )
        if not in_period.any():
            return

        window_obs = observations.isel(date=in_period)
        non_basin_dims = [dim for dim in window_obs.dims if dim != 'basin']
        excluded_mask = (
            window_obs.isnull().all(dim=non_basin_dims).to_numpy()
        )

        for basin, excluded in zip(self.basins, excluded_mask, strict=True):
            if excluded:
                yield basin

    def _create_and_log_figures(
        self,
        basin: str,
        results: dict,
        experiment_logger: Logger | None,
        epoch: int,
        suffix: str = '',
    ) -> None:
        """Plot obs vs. sim; `suffix` keeps DA figures apart from others."""
        xr = results['xr']
        for target_var in self.cfg.target_variables:
            obs = xr[f'{target_var}_obs'].to_numpy()
            sim = xr[f'{target_var}_sim'].to_numpy()
            # clip negative predictions to zero, if variable is listed in config 'clip_target_to_zero'
            if target_var in self.cfg.clip_targets_to_zero:
                sim = np.where(sim < 0, 0, sim)
            figures = [
                self._get_plots(
                    obs,
                    sim,
                    title=f'{target_var} - Basin {basin} - Epoch {epoch}',
                )[0],
            ]
            # make sure preamble and basin suffix are valid file name segments
            preamble = re.sub(
                r'[^A-Za-z0-9\._\-]+', '', f'{target_var}{suffix}'
            )
            safe_basin = re.sub(r'[^A-Za-z0-9\._\-]+', '_', str(basin))
            if experiment_logger:
                experiment_logger.log_figures(
                    figures, preamble, self.period, safe_basin
                )
            else:
                do_log_figures(
                    None,
                    self.cfg.img_log_dir,
                    epoch,
                    figures,
                    preamble,
                    self.period,
                    safe_basin,
                )

    def _ensure_no_previous_results_saved(
        self, epoch: int | None = None, suffix: str = ''
    ):
        parent_directory = self._parent_directory_for_results(epoch)

        zarr_stores_to_remove = [
            parent_directory / f'{self.period}_results{suffix}.zarr',
        ]
        for zarr_store in zarr_stores_to_remove:
            shutil.rmtree(zarr_store, ignore_errors=True)

        metrics_csv_path = (
            parent_directory / f'{self.period}_metrics{suffix}.csv'
        )
        if metrics_csv_path.exists():
            metrics_csv_path.unlink()

    def _save_incremental_results(
        self,
        basin: str,
        *,
        results: dict[str, Any],
        save_results: bool,
        epoch: int | None,
        suffix: str = '',
        data_assimilation: bool = False,
        metrics: str
        | Iterable[str]
        | Mapping[str, str | Iterable[str]]
        | None = None,
        existing_columns: list[str] | None = None,
    ) -> list[str] | None:
        """Store per-basin metrics CSV rows and optional Zarr results.

        ``suffix`` is appended to the file stems (e.g. ``_data_assimilation``).
        ``metrics`` overrides ``self.cfg.metrics`` when writing the metrics
        CSV; pass ``None`` to fall back to ``self.cfg.metrics`` or an empty
        sequence to skip writing the CSV.
        The results zarr store is written in inference mode and, whatever the
        mode, when ``data_assimilation`` is set: assimilation exists to produce
        updated forecasts, so its results are always persisted. The metrics
        csv is unaffected.
        """
        parent_directory = self._parent_directory_for_results(epoch)
        columns_out = existing_columns

        # Save metrics any time this function is called, as long as they exist
        active_metrics = self.cfg.metrics if metrics is None else metrics
        if active_metrics and results:
            df = metrics_to_dataframe(
                {basin: results}, active_metrics, self.cfg.target_variables
            )
            # Empty when there are no results or no (target, metric) pairs
            if not df.empty:
                metrics_file = (
                    parent_directory / f'{self.period}_metrics{suffix}.csv'
                )
                if metrics_file.exists():
                    if columns_out is None:
                        columns_out = list(
                            pd.read_csv(
                                metrics_file, index_col=0, nrows=0
                            ).columns
                        )
                    extra_cols = [
                        c for c in df.columns if c not in columns_out
                    ]
                    if extra_cols:
                        LOGGER.warning(
                            'Dropping unexpected metric column(s) %s for '
                            'basin %s to match existing CSV header.',
                            extra_cols,
                            basin,
                        )
                    df = df.reindex(columns=columns_out)
                    df.to_csv(metrics_file, mode='a', header=False)
                else:
                    columns_out = list(df.columns)
                    df.to_csv(metrics_file, mode='w', header=True)

        # store all results in a zarr store
        if (
            results
            and save_results
            and (self.cfg.inference_mode or data_assimilation)
            and self.period == 'test'
        ):
            result_file = (
                parent_directory / f'{self.period}_results{suffix}.zarr'
            )

            ds = results['xr'].expand_dims(basin=[basin])
            ds = _ensure_unicode_or_bytes_are_strings(ds)

            if result_file.exists():
                ds.to_zarr(result_file, append_dim='basin', consolidated=False)
            else:
                ds.to_zarr(result_file, mode='w', consolidated=False)

        return columns_out

    def _parent_directory_for_results(self, epoch: int | None = None) -> Path:
        """Create and return the output directory for evaluation results."""
        weight_file = self._get_weight_file(epoch=epoch)
        parent_directory = self.run_dir / self.period / weight_file.stem
        parent_directory.mkdir(parents=True, exist_ok=True)
        return parent_directory

    @staticmethod
    def _mean_losses(losses: list[dict[str, float]]) -> dict[str, float]:
        """Average every loss term over the batches of one basin."""
        if len(losses) == 0:
            return {'loss': np.nan}
        mean_losses = {}
        for loss_name in losses[0]:
            loss_values = [loss[loss_name] for loss in losses]
            mean_losses[loss_name] = (
                np.nanmean(loss_values)
                if not np.all(np.isnan(loss_values))
                else np.nan
            )
        return mean_losses

    @staticmethod
    def _index_state_dir(state_dir: Path) -> dict[str, list[Path]]:
        """Map file stems in ``state_dir`` to non-symlink state files."""
        if state_dir.is_symlink():
            raise ValueError(
                'Refusing to load hot-start state from symlink: '
                f'{state_dir}'
            )
        valid_exts = frozenset(VALID_STATE_FORMATS)
        resolved_dir = state_dir.resolve()
        index: dict[str, list[Path]] = {}
        for entry in state_dir.iterdir():
            ext = entry.suffix.lstrip('.').lower()
            if (
                ext in valid_exts
                and not entry.is_symlink()
                and entry.is_file()
                and entry.resolve().parent == resolved_dir
            ):
                index.setdefault(entry.stem, []).append(entry)
        return index

    def _resolve_basin_state_path(
        self,
        state_path: Path,
        basin: str,
        *,
        state_index: dict[str, list[Path]] | None = None,
    ) -> Path | None:
        """Resolve the hot-start state file path for ``basin`` if present."""
        if state_path.is_symlink():
            raise ValueError(
                f'Refusing to load hot-start state from symlink: {state_path}'
            )
        if not state_path.is_dir():
            return state_path if state_path.is_file() else None
        validate_safe_path_segment(
            basin, label='basin ID for hot-start state path'
        )
        preferred_ext = self.cfg.save_state_format
        extensions = (
            preferred_ext,
            *(ext for ext in VALID_STATE_FORMATS if ext != preferred_ext),
        )
        ext_rank = {ext: idx for idx, ext in enumerate(extensions)}
        dir_index = (
            state_index
            if state_index is not None
            else self._index_state_dir(state_path)
        )
        resolved_dir = state_path.resolve()
        prefixed_stem = f'state_{basin}'
        matches = [
            path
            for path in (
                *dir_index.get(prefixed_stem, ()),
                *dir_index.get(basin, ()),
            )
            if not path.is_symlink() and path.resolve().parent == resolved_dir
        ]
        if not matches:
            return None
        matches.sort(
            key=lambda p: (
                ext_rank[p.suffix.lstrip('.').lower()],
                0 if p.stem == prefixed_stem else 1,
                p.name,
            )
        )
        if len(matches) > 1:
            LOGGER.warning(
                'Multiple hot-start state files found for basin %s in %s '
                '(%s); loading %s (preferred format: %s).',
                basin,
                state_path,
                ', '.join(p.name for p in matches),
                matches[0].name,
                preferred_ext,
            )
        return matches[0]

    def _evaluate(
        self,
        model: BaseModel,
        loader: MultimetDataLoader,
        basins: set[str] | list[str] | None = None,
        *,
        data_assimilation: bool = False,
        suffix: str = '',
    ) -> Iterator[dict[str, Any]]:
        """Yield predictions, observations, dates, and losses per basin."""
        basins_set = set(basins) if basins is not None else set()
        predict_last_n = self.cfg.predict_last_n

        hot_start_path = getattr(self.cfg, 'hot_start_path', None)
        if hot_start_path is not None and hot_start_path.is_symlink():
            raise ValueError(
                'Refusing to load hot-start state from symlink: '
                f'{hot_start_path}'
            )
        hot_start_index = (
            self._index_state_dir(hot_start_path)
            if hot_start_path is not None and hot_start_path.is_dir()
            else None
        )

        # Data assimilation optimizes model components with autograd and thus
        # cannot run in inference mode.
        with (
            contextlib.nullcontext()
            if data_assimilation
            else torch.inference_mode()
        ):
            basin_samples = itertools.groupby(
                loader, lambda data: data['basin_index'][0].item()
            )
            for basin_index, samples in basin_samples:
                basin = loader.dataset._basins[basin_index]
                if basin not in basins_set:
                    continue

                model.reset_state()
                # Pre-load hot-start state for this basin if configured
                if hot_start_path is not None:
                    basin_state = self._resolve_basin_state_path(
                        hot_start_path, basin, state_index=hot_start_index
                    )
                    if basin_state is not None:
                        model.load_state_from_disk(basin_state)

                preds = None
                obs = None
                dates = None
                losses = []
                last_data = None

                for batch in samples:
                    last_data = batch
                    move_batch_to_device(batch, self.device)

                    with autocast(
                        self.device.type, enabled=(self.device.type == 'cuda')
                    ):
                        data = model.pre_model_hook(batch, is_train=False)
                        predictions, loss = self._get_predictions_and_loss(
                            model, data, data_assimilation=data_assimilation
                        )

                    y_hat_sub = predictions['y_hat'][:, -predict_last_n:, :]
                    y_sub = data['y'][:, -predict_last_n:, :]
                    # Date subsetting is universal across all models.
                    date_sub = data['date'][:, -predict_last_n:]

                    if preds is None:
                        preds = y_hat_sub
                        obs = y_sub
                        dates = date_sub
                    else:
                        preds = torch.cat((preds, y_hat_sub), 0)
                        obs = torch.cat((obs, y_sub), 0)
                        dates = np.concatenate((dates, date_sub), axis=0)

                    losses.append(loss)

                # Save hot-start state for this basin if configured
                if (
                    getattr(self.cfg, 'save_state', False)
                    and last_data is not None
                    and self.period != 'train'
                ):
                    validate_safe_path_segment(
                        basin, label='basin ID for hot-start state path'
                    )
                    save_dir = self.run_dir / 'hot_start_states'
                    if save_dir.is_symlink() or not save_dir.resolve().is_relative_to(
                        self.run_dir.resolve()
                    ):
                        raise ValueError(
                            'Refusing to write hot-start state through symlink '
                            f'or outside run_dir: {save_dir}'
                        )
                    save_dir.mkdir(parents=True, exist_ok=True)
                    # `save_state` runs an unassimilated forward pass; the
                    # suffix keeps a DA run from overwriting the regular state.
                    state_ext = self.cfg.save_state_format
                    state_save_path = (
                        save_dir / f'state_{basin}{suffix}.{state_ext}'
                    )
                    if (
                        state_save_path.is_symlink()
                        or state_save_path.resolve().parent
                        != save_dir.resolve()
                    ):
                        raise ValueError(
                            'Refusing to write hot-start state through symlink '
                            f'or outside target directory: {state_save_path}'
                        )
                    model.save_state(last_data, state_save_path)

                res = {
                    'basin': basin,
                    'preds': preds.to('cpu', non_blocking=True),
                    'obs': obs.to('cpu', non_blocking=True),
                    'dates': dates,
                    'losses': losses,
                    'mean_losses': self._mean_losses(losses),
                }
                # Await the non-blocking GPU -> CPU copies above. Without an
                # explicit device, `synchronize` only waits on the *current*
                # device (cuda:0), so on any other GPU the copied arrays could
                # still be incomplete when read.
                if self.device.type == 'cuda':
                    torch.cuda.synchronize(self.device)
                yield res

    def _get_predictions_and_loss(
        self,
        model: BaseModel,
        data: _BatchDict,
        *,
        data_assimilation: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        predictions = (
            self.assimilation.assimilate(model, data)
            if data_assimilation
            else model(data)
        )
        # Outside inference mode (DA path), grads are not needed for the loss.
        with torch.no_grad() if data_assimilation else contextlib.nullcontext():
            _, all_losses = self.loss_obj(predictions, data)
        return predictions, {k: v.item() for k, v in all_losses.items()}

    def _create_xarray_data_vars(
        self,
        y_hat: torch.Tensor | np.ndarray,
        y: torch.Tensor | np.ndarray,
    ) -> dict[str, tuple[tuple[str, ...], torch.Tensor | np.ndarray]]:
        raise NotImplementedError

    def _get_plots(
        self, qobs: np.ndarray, qsim: np.ndarray, title: str
    ) -> tuple[Any, Any]:
        raise NotImplementedError


class RegressionTester(BaseTester):
    """Tester class to run inference on a regression model.

    Use the `evaluate` method of this class to evaluate a trained model on its train, test, or validation period.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    run_dir : Path
        Path to the run directory.
    period : {'train', 'validation', 'test'}
        The period to evaluate.
    init_model : bool, optional
        If True, the model weights will be initialized with the checkpoint from the last available epoch in `run_dir`.
    """

    def _create_xarray_data_vars(
        self,
        y_hat: torch.Tensor | np.ndarray,
        y: torch.Tensor | np.ndarray,
    ) -> dict[str, tuple[tuple[str, ...], torch.Tensor | np.ndarray]]:
        data = {}
        for i, var in enumerate(self.cfg.target_variables):
            data[f'{var}_obs'] = (('date', 'time_step'), y[:, :, i])
            data[f'{var}_sim'] = (('date', 'time_step'), y_hat[:, :, i])
        return data

    def _get_plots(
        self, qobs: np.ndarray, qsim: np.ndarray, title: str
    ) -> tuple[Any, Any]:
        return plots.regression_plot(qobs, qsim, title)


class UncertaintyTester(BaseTester):
    """Tester class to run inference on an uncertainty model.

    Use the `evaluate` method of this class to evaluate a trained model on its train, test, or validation period.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    run_dir : Path
        Path to the run directory.
    period : {'train', 'validation', 'test'}
        The period to evaluate.
    init_model : bool, optional
        If True, the model weights will be initialized with the checkpoint from the last available epoch in `run_dir`.
    """

    def _get_predictions_and_loss(
        self,
        model: BaseModel,
        data: _BatchDict,
        *,
        data_assimilation: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        # With DA, the samples are drawn from the assimilated head outputs.
        outputs, losses = super()._get_predictions_and_loss(
            model, data, data_assimilation=data_assimilation
        )
        # Outside inference mode (DA path), grads are not needed for sampling.
        with torch.no_grad() if data_assimilation else contextlib.nullcontext():
            predictions = model.sample(
                data, self.cfg.n_samples, outputs=outputs
            )
        return predictions, losses

    def _create_xarray_data_vars(
        self,
        y_hat: torch.Tensor | np.ndarray,
        y: torch.Tensor | np.ndarray,
    ) -> dict[str, tuple[tuple[str, ...], torch.Tensor | np.ndarray]]:
        data = {}
        for i, var in enumerate(self.cfg.target_variables):
            data[f'{var}_obs'] = (('date', 'time_step'), y[:, :, i])
            data[f'{var}_sim'] = (
                ('date', 'time_step', 'samples'),
                y_hat[:, :, i, :],
            )
        return data

    def _get_plots(
        self, qobs: np.ndarray, qsim: np.ndarray, title: str
    ) -> tuple[Any, Any]:
        return plots.uncertainty_plot(qobs, qsim, title)


def _ensure_unicode_or_bytes_are_strings(ds: xarray.Dataset) -> xarray.Dataset:
    """Cast Unicode/byte string coordinates to object dtype for Zarr v2."""
    updates = {
        name: coord.astype('O')
        for name, coord in ds.coords.items()
        if coord.dtype.kind in ('U', 'S')
    }
    return ds.assign_coords(updates)
