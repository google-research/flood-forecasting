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

import contextlib
import itertools
import logging
import random
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
import torch.cuda
import xarray
import zarr
from torch.amp import autocast
from torch.utils.data import Dataset

from googlehydrology.datasetzoo import get_dataset
from googlehydrology.datasetzoo.multimet import MultimetDataLoader
from googlehydrology.datautils.utils import (
    get_frequency_factor,
    load_basin_file,
    sort_frequencies,
)
from googlehydrology.datautils.validate_samples import (
    normalize_nan_handling_method,
    validate_model_nan_handling,
)
from googlehydrology.evaluation import plots
from googlehydrology.evaluation.assimilation import Assimilation
from googlehydrology.evaluation.metrics import (
    calculate_metrics,
    resolve_metric_names,
)
from googlehydrology.evaluation.utils import (
    BasinBatchSampler,
    get_samples_indexes,
    metrics_to_dataframe,
)
from googlehydrology.modelzoo import get_model, get_model_class
from googlehydrology.modelzoo.basemodel import BaseModel
from googlehydrology.training import get_loss_obj, get_regularization_obj
from googlehydrology.training.logger import Logger, do_log_figures
from googlehydrology.utils import safe_torch_load
from googlehydrology.utils.config import (
    VALID_STATE_FORMATS,
    Config,
    TesterSamplesReduction,
)
from googlehydrology.utils.errors import AllNaNError
from googlehydrology.utils.tqdm import AutoRefreshTqdm as tqdm

LOGGER = logging.getLogger(__name__)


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

        # determine device
        self._set_device()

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

    def _get_weight_file(self, epoch: int | None):
        """Get file path to weight file"""
        if epoch is None:
            weight_file = sorted(list(self.run_dir.glob('model_epoch*.pt')))[-1]
        else:
            weight_file = self.run_dir / f'model_epoch{str(epoch).zfill(3)}.pt'

        return weight_file

    def _load_weights(self, epoch: int = None):
        """Load weights of a certain (or the last) epoch into the model."""
        weight_file = self._get_weight_file(epoch)

        LOGGER.info('Using the model weights from %s', weight_file)
        state_dict = safe_torch_load(weight_file, map_location=self.device)
        # Drop `_orig_mod.` prefix introduced by torch.compile.
        state_dict = {
            k.removeprefix('_orig_mod.'): v for k, v in state_dict.items()
        }
        model_to_load = getattr(self.model, '_orig_mod', self.model)
        model_to_load.load_state_dict(state_dict)

    def _get_dataset_all(self) -> Dataset:
        """Get dataset for all basins."""
        return get_dataset(
            cfg=self.cfg,
            is_train=False,
            period=self.period,
            basins=None,
            compute_scaler=False,
        )

    def evaluate(
        self,
        epoch: int = None,
        save_results: bool = True,
        metrics: str
        | Sequence[str]
        | Mapping[str, str | Sequence[str]]
        | None = None,
        model: torch.nn.Module = None,
        experiment_logger: Logger = None,
        data_assimilation: bool | None = None,
    ) -> dict:
        """Evaluate the model.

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
        if not isinstance(metrics, Mapping):
            metrics = resolve_metric_names(metrics)
        if data_assimilation is None:
            data_assimilation = self.cfg.assimilate
        if data_assimilation and self.assimilation is None:
            raise ValueError(
                'data assimilation requested but no assimilation_config is '
                'defined in the run config.'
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

        # during validation, depending on settings, only evaluate on a random subset of basins
        basins = self.basins
        if (
            self.period == 'validation'
            and self.cfg.validate_n_random_basins >= 1
            and len(basins) > self.cfg.validate_n_random_basins
        ):
            basins = random.sample(basins, k=self.cfg.validate_n_random_basins)

        # force model to train-mode when doing mc-dropout evaluation
        if self.cfg.mc_dropout:
            model.train()
        else:
            model.eval()

        batch_sampler = BasinBatchSampler(
            sample_index=self.dataset._sample_index,
            batch_size=self.cfg.batch_size,
            basins_indexes=get_samples_indexes(
                self.basins, samples=list(basins)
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
            self.dataset.frequencies,
            basins,
            data_assimilation=data_assimilation,
            suffix=suffix,
        )
        pbar = tqdm(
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

        for basin_data in pbar:
            results = {}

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

            predict_last_n = self.cfg.predict_last_n
            seq_length = self.cfg.seq_length
            # if predict_last_n/seq_length are int, there's only one frequency
            if isinstance(predict_last_n, int):
                predict_last_n = {self.dataset.frequencies[0]: predict_last_n}
            if isinstance(seq_length, int):
                seq_length = {self.dataset.frequencies[0]: seq_length}
            lowest_freq = sort_frequencies(self.dataset.frequencies)[0]

            for freq in self.dataset.frequencies:
                if predict_last_n[freq] == 0:
                    continue  # this frequency is not being predicted
                results.setdefault(freq, {})

                # Create data_vars dictionary for the xarray.Dataset
                data_vars = self._create_xarray_data_vars(y_hat[freq], y[freq])

                # freq_range are the steps of the current frequency at each lowest-frequency step
                frequency_factor = int(get_frequency_factor(lowest_freq, freq))

                # Create coords dictionary for the xarray.Dataset. 'date' can be directly infered from the dates
                # dictionary. We index the sample by the date of the last timestep of the sequence. The 'time_step'
                # index that specifies the position in the output sequence (relative to the end) can be inferred by
                # computing the timedelta of the dates. To account for predict_last_n > 1 and multi-freq stuff, we
                # need to add the frequency factor and remove 1 (to start at zero). If this is a forecast model,
                # `date` should refer to the issue dates and the `time_step` coordinates should be positive for
                # positive lead times (negative for any lookback into the hindcast).
                time_step_coords = (
                    (
                        (dates[freq][0, :] - dates[freq][0, -1])
                        / pd.Timedelta(freq)
                    ).astype(np.int64)
                    + frequency_factor
                    - 1
                )
                date_coords = dates[lowest_freq][:, -1]
                # TODO (future) : As in all of the forecast models (but not `Multimet`), this assumes
                # that all lead times are present from 1 to `self.dataset.lead_time`.
                if (
                    hasattr(self.dataset, 'lead_time')
                    and self.dataset.lead_time
                ):
                    time_step_coords += self.dataset.lead_time
                    # The last target date is the issue date plus the number of
                    # forecast steps beyond the (1-indexed) first lead time.
                    # Deriving the issue date from it, instead of indexing a
                    # column, also works when predict_last_n < lead_time.
                    min_lead_time = getattr(self.dataset, 'min_lead_time', 1)
                    date_coords = dates[lowest_freq][:, -1] - (
                        self.dataset.lead_time - min_lead_time
                    ) * pd.Timedelta(lowest_freq)
                coords = {'date': date_coords, 'time_step': time_step_coords}
                xr = xarray.Dataset(data_vars=data_vars, coords=coords)
                xr = xr.reindex(
                    {
                        'date': pd.DatetimeIndex(
                            pd.date_range(
                                xr['date'].values[0],
                                xr['date'].values[-1],
                                freq=lowest_freq,
                            ),
                            name='date',
                        )
                    }
                )
                xr = self.dataset.scaler.unscale(xr)
                results[freq]['xr'] = xr

                # create datetime range at the current frequency
                freq_date_range = pd.date_range(
                    start=dates[lowest_freq][0, -1],
                    end=dates[freq][-1, -1],
                    freq=freq,
                )
                # remove datetime steps that are not being predicted from the datetime range
                mask = np.ones(frequency_factor).astype(bool)
                mask[: -predict_last_n[freq]] = False
                freq_date_range = freq_date_range[
                    np.tile(mask, len(xr['date']))
                ]

                # only warn once per freq
                if frequency_factor < predict_last_n[freq] and basin == next(
                    iter(basins)
                ):
                    tqdm.write(
                        f'Metrics for {freq} are calculated over last {frequency_factor} elements only. '
                        f'Ignoring {predict_last_n[freq] - frequency_factor} predictions per sequence.'
                    )

                if metrics:
                    for target_variable in self.cfg.target_variables:
                        # stack dates and time_steps so we don't just evaluate every 24h when use_frequencies=[1D, 1h]
                        obs = (
                            xr.isel(
                                time_step=slice(
                                    -predict_last_n[freq],
                                    -predict_last_n[freq] + 1,
                                )
                            )
                            .stack(datetime=['date', 'time_step'])
                            .drop_vars({'datetime', 'date', 'time_step'})[
                                f'{target_variable}_obs'
                            ]
                        )
                        obs['datetime'] = freq_date_range
                        # check if there are observations for this period
                        if obs.notnull().any():
                            sim = (
                                xr.isel(
                                    time_step=slice(
                                        -predict_last_n[freq],
                                        -predict_last_n[freq] + 1,
                                    )
                                )
                                .stack(datetime=['date', 'time_step'])
                                .drop_vars({'datetime', 'date', 'time_step'})[
                                    f'{target_variable}_sim'
                                ]
                            )
                            sim['datetime'] = freq_date_range

                            # clip negative predictions to zero, if variable is listed in config 'clip_target_to_zero'
                            if target_variable in self.cfg.clip_targets_to_zero:
                                sim = xarray.where(sim < 0, 0, sim)

                            if 'samples' in sim.dims:
                                match self.cfg.tester_sample_reduction:
                                    case TesterSamplesReduction.MEAN:
                                        sim = sim.mean(dim='samples')
                                    case TesterSamplesReduction.MEDIAN:
                                        sim = sim.median(dim='samples')
                                    case _:
                                        msg = f'Supported {self.cfg.tester_sample_reduction=}'
                                        raise KeyError(msg)

                            var_metrics = (
                                resolve_metric_names(metrics[target_variable])
                                if isinstance(metrics, Mapping)
                                else metrics
                            )
                            try:
                                values = calculate_metrics(
                                    obs,
                                    sim,
                                    metrics=var_metrics,
                                    resolution=freq,
                                )
                            except AllNaNError as err:
                                msg = (
                                    f'Basin {basin} '
                                    + (
                                        f'{target_variable} '
                                        if len(self.cfg.target_variables) > 1
                                        else ''
                                    )
                                    + (
                                        f'{freq} '
                                        if len(self.dataset.frequencies) > 1
                                        else ''
                                    )
                                    + str(err)
                                )
                                LOGGER.warning(msg)
                                values = {
                                    metric: np.nan for metric in var_metrics
                                }

                            # add variable identifier to metrics if needed
                            if len(self.cfg.target_variables) > 1:
                                values = {
                                    f'{target_variable}_{key}': val
                                    for key, val in values.items()
                                }
                            # add frequency identifier to metrics if needed
                            if len(self.dataset.frequencies) > 1:
                                values = {
                                    f'{key}_{freq}': val
                                    for key, val in values.items()
                                }
                            if experiment_logger is not None:
                                experiment_logger.log_step(**values)
                            results[freq].update(values)

            if basin in basins_for_figures:
                self._create_and_log_figures(
                    basin, results, experiment_logger, epoch or -1, suffix
                )

            self._save_incremental_results(
                basin,
                results=results,
                states={},
                save_results=save_results,
                epoch=epoch,
                suffix=suffix,
                data_assimilation=data_assimilation,
                metrics=metrics,
            )

            if metrics and not experiment_logger:
                for freq, freq_metrics in results.items():
                    for name, metric in freq_metrics.items():
                        if name == 'xr':
                            continue
                        metrics_results.setdefault(freq, {}).setdefault(
                            name, []
                        ).append(metric)

        if metrics and not experiment_logger:
            for freq, freq_metrics in metrics_results.items():
                for name, metric in freq_metrics.items():
                    median = np.nanmedian(metric)
                    LOGGER.info('%s %s median=%f', freq, name, median)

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
                try:
                    zarr.consolidate_metadata(str(result_file))
                    LOGGER.debug('Consolidated metadata for %s', result_file)
                except Exception as e:
                    LOGGER.warning('Could not consolidate metadata for %s: %s', result_file, e)

    def _calc_exclude_basins(self) -> Iterator[str]:
        if not self.cfg.tester_skip_obs_all_nan:
            return

        period_start, period_end = (
            self.cfg.test_start_date,
            self.cfg.test_end_date,
        )
        if self.period == 'validation':
            period_start, period_end = (
                self.cfg.validation_start_date,
                self.cfg.validation_end_date,
            )

        if self.cfg.lazy_load:
            LOGGER.warning(
                'tester_skip_obs_all_nan combined with lazy_load may be slow, '
                'it goes over all the data.'
            )
        # TODO(future): this may be optimized to work vectorically via xarray on all
        # basins at once.
        for basin in self.basins:
            basin_ds = self.dataset._dataset.sel(basin=basin)
            # Calculate all-nan ranges
            diffs = np.diff(
                basin_ds.streamflow.isnull(), prepend=[0], append=[0]
            )
            (starts,), (ends,) = np.where(diffs == 1), np.where(diffs == -1)

            nan_date_starts = basin_ds.date.data[starts]
            nan_date_ends = basin_ds.date.data[ends - 1]
            for start, end in zip(period_start, period_end):
                if np.any((nan_date_starts <= start) & (nan_date_ends >= end)):
                    yield basin

    def _create_and_log_figures(
        self,
        basin: str,
        results: dict,
        experiment_logger: Logger | None,
        epoch: int,
        suffix: str = '',
    ):
        """Plot obs vs. sim; `suffix` keeps DA figures apart from others."""
        for target_var in self.cfg.target_variables:
            for freq in results:
                xr = results[freq]['xr']
                obs = xr[f'{target_var}_obs'].values
                sim = xr[f'{target_var}_sim'].values
                # clip negative predictions to zero, if variable is listed in config 'clip_target_to_zero'
                if target_var in self.cfg.clip_targets_to_zero:
                    sim = xarray.where(sim < 0, 0, sim)
                figures = [
                    self._get_plots(
                        obs,
                        sim,
                        title=f'{target_var} - Basin {basin} - Epoch {epoch} - Frequency {freq}',
                    )[0],
                ]
                # make sure the preamble is a valid file name
                preamble = re.sub(
                    r'[^A-Za-z0-9\._\-]+', '', f'{target_var}{suffix}'
                )
                if experiment_logger:
                    experiment_logger.log_figures(
                        figures, freq, preamble, self.period, basin
                    )
                else:
                    do_log_figures(
                        None,
                        self.cfg.img_log_dir,
                        epoch,
                        figures,
                        freq,
                        preamble,
                        self.period,
                        basin,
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
        results: dict,
        states: dict,
        save_results: bool,
        epoch: int | None,
        suffix: str = '',
        data_assimilation: bool = False,
        metrics: str
        | Sequence[str]
        | Mapping[str, str | Sequence[str]]
        | None = None,
    ):
        """Store results in various formats to disk.

        `suffix` is appended to the file stems (e.g. `_data_assimilation`).
        `metrics` overrides `self.cfg.metrics` when writing the metrics CSV;
        pass `None` to fall back to `self.cfg.metrics` or an empty sequence to
        skip writing the CSV.
        The results zarr store is written in inference mode and, whatever the
        mode, when `data_assimilation` is set: assimilation exists to produce
        updated forecasts, so its results are always persisted. The metrics
        csv is unaffected.

        Developer note: We cannot store the time series data (the xarray objects) as netCDF file but have to use
        pickle as a wrapper. The reason is that netCDF files have special constraints on the characters/symbols that can
        be used as variable names. However, for convenience we will store metrics, if calculated, in a separate csv-file.
        """
        parent_directory = self._parent_directory_for_results(epoch)

        # save metrics any time this function is called, as long as they exist
        active_metrics = self.cfg.metrics if metrics is None else metrics
        if active_metrics is None:
            metrics_list: list[str] = []
        elif isinstance(active_metrics, Mapping):
            metrics_list = resolve_metric_names(
                list(set(active_metrics.values()))
            )
        else:
            metrics_list = resolve_metric_names(active_metrics)
        if metrics_list and results:
            df = metrics_to_dataframe(
                {basin: results}, metrics_list, self.cfg.target_variables
            )
            metrics_file = (
                parent_directory / f'{self.period}_metrics{suffix}.csv'
            )
            df.to_csv(metrics_file, mode='a', header=not metrics_file.exists())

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

            dss = (
                freq_results['xr'].assign_coords(freq=freq)
                for freq, freq_results in results.items()
            )
            ds = xarray.concat(dss, dim='freq').expand_dims(basin=[basin])
            ds = _ensure_unicode_or_bytes_are_strings(ds)

            if result_file.exists():
                ds.to_zarr(result_file, append_dim='basin', consolidated=False)
            else:
                ds.to_zarr(result_file, mode='w', consolidated=False)

    def _parent_directory_for_results(self, epoch: int | None = None):
        # determine parent directory name and create if needed
        weight_file = self._get_weight_file(epoch=epoch)
        parent_directory = self.run_dir / self.period / weight_file.stem
        parent_directory.mkdir(parents=True, exist_ok=True)
        return parent_directory

    @staticmethod
    def _index_state_dir(state_dir: Path) -> dict[str, list[Path]]:
        """Map file stems in ``state_dir`` to state files with valid formats."""
        valid_exts = frozenset(VALID_STATE_FORMATS)
        index: dict[str, list[Path]] = {}
        for entry in state_dir.iterdir():
            ext = entry.suffix.lstrip('.').lower()
            if ext in valid_exts and entry.is_file():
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
        if not state_path.is_dir():
            return state_path if state_path.is_file() else None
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
        prefixed_stem = f'state_{basin}'
        matches = [
            *dir_index.get(prefixed_stem, ()),
            *dir_index.get(basin, ()),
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
        frequencies: list[str],
        basins: set[str] = set(),
        data_assimilation: bool = False,
        suffix: str = '',
    ):
        predict_last_n = self.cfg.predict_last_n
        if isinstance(predict_last_n, int):
            predict_last_n = {
                frequencies[0]: predict_last_n
            }  # if predict_last_n is int, there's only one frequency

        hot_start_path = getattr(self.cfg, 'hot_start_path', None)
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
                if basin not in basins:
                    continue

                model.reset_state()
                # Pre-load hot-start state for this basin if configured
                if hot_start_path is not None:
                    basin_state = self._resolve_basin_state_path(
                        hot_start_path, basin, state_index=hot_start_index
                    )
                    if basin_state is not None:
                        model.load_state_from_disk(basin_state)

                preds = {}
                obs = {}
                dates = {}
                losses = []
                mean_losses = {}
                last_data = None

                for data in samples:
                    last_data = data
                    for key in data:
                        if key.startswith('x_d'):
                            data[key] = {
                                k: v.to(self.device)
                                for k, v in data[key].items()
                            }
                        elif not key.startswith('date'):
                            data[key] = data[key].to(self.device)

                    with autocast(
                        self.device.type, enabled=(self.device.type == 'cuda')
                    ):
                        data = model.pre_model_hook(data, is_train=False)
                        predictions, loss = self._get_predictions_and_loss(
                            model, data, data_assimilation=data_assimilation
                        )

                    for freq in frequencies:
                        if predict_last_n[freq] == 0:
                            continue  # no predictions for this frequency
                        freq_key = '' if len(frequencies) == 1 else f'_{freq}'
                        y_hat_sub, y_sub = self._subset_targets(
                            model,
                            data,
                            predictions,
                            predict_last_n[freq],
                            freq_key,
                        )
                        # Date subsetting is universal across all models and thus happens here.
                        date_sub = data[f'date{freq_key}'][
                            :, -predict_last_n[freq] :
                        ]

                        if freq not in preds:
                            preds[freq] = y_hat_sub
                            obs[freq] = y_sub
                            dates[freq] = date_sub
                        else:
                            preds[freq] = torch.cat((preds[freq], y_hat_sub), 0)
                            obs[freq] = torch.cat((obs[freq], y_sub), 0)
                            dates[freq] = np.concatenate(
                                (dates[freq], date_sub), axis=0
                            )

                    losses.append(loss)

                # Save hot-start state for this basin if configured
                if (
                    getattr(self.cfg, 'save_state', False)
                    and last_data is not None
                    and self.period != 'train'
                ):
                    save_dir = self.run_dir / 'hot_start_states'
                    save_dir.mkdir(parents=True, exist_ok=True)
                    # `save_state` runs an unassimilated forward pass; the
                    # suffix keeps a DA run from overwriting the regular state.
                    state_ext = self.cfg.save_state_format
                    state_save_path = (
                        save_dir / f'state_{basin}{suffix}.{state_ext}'
                    )
                    model.save_state(last_data, state_save_path)

                # set to NaN explicitly if all losses are NaN to avoid RuntimeWarning
                if len(losses) == 0:
                    mean_losses['loss'] = np.nan
                else:
                    for loss_name in losses[0].keys():
                        loss_values = [loss[loss_name] for loss in losses]
                        mean_losses[loss_name] = (
                            np.nanmean(loss_values)
                            if not np.all(np.isnan(loss_values))
                            else np.nan
                        )

                res = {
                    'basin': basin,
                    'preds': _values_to_cpu(preds),
                    'obs': _values_to_cpu(obs),
                    'dates': dates,
                    'losses': losses,
                    'mean_losses': mean_losses,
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
        data: dict[str, torch.Tensor],
        data_assimilation: bool = False,
    ) -> tuple[torch.Tensor, float]:
        predictions = (
            self.assimilation.assimilate(model, data)
            if data_assimilation
            else model(data)
        )
        # Outside inference mode (DA path), grads are not needed for the loss.
        with torch.no_grad() if data_assimilation else contextlib.nullcontext():
            _, all_losses = self.loss_obj(predictions, data)
        return predictions, {k: v.item() for k, v in all_losses.items()}

    def _subset_targets(
        self,
        model: BaseModel,
        data: dict[str, torch.Tensor],
        predictions: np.ndarray,
        predict_last_n: int,
        freq: str,
    ):
        raise NotImplementedError

    def _create_xarray_data_vars(self, y_hat: np.ndarray, y: np.ndarray):
        raise NotImplementedError

    def _get_plots(self, qobs: np.ndarray, qsim: np.ndarray, title: str):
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

    def __init__(
        self,
        cfg: Config,
        run_dir: Path,
        period: str = 'test',
        init_model: bool = True,
    ):
        super(RegressionTester, self).__init__(cfg, run_dir, period, init_model)

    def _subset_targets(
        self,
        model: BaseModel,
        data: dict[str, torch.Tensor],
        predictions: np.ndarray,
        predict_last_n: np.ndarray,
        freq: str,
    ):
        y_hat_sub = predictions[f'y_hat{freq}'][:, -predict_last_n:, :]
        y_sub = data[f'y{freq}'][:, -predict_last_n:, :]
        return y_hat_sub, y_sub

    def _create_xarray_data_vars(self, y_hat: np.ndarray, y: np.ndarray):
        data = {}
        for i, var in enumerate(self.cfg.target_variables):
            data[f'{var}_obs'] = (('date', 'time_step'), y[:, :, i])
            data[f'{var}_sim'] = (('date', 'time_step'), y_hat[:, :, i])
        return data

    def _get_plots(self, qobs: np.ndarray, qsim: np.ndarray, title: str):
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

    def __init__(
        self,
        cfg: Config,
        run_dir: Path,
        period: str = 'test',
        init_model: bool = True,
    ):
        super(UncertaintyTester, self).__init__(
            cfg, run_dir, period, init_model
        )

    def _get_predictions_and_loss(
        self,
        model: BaseModel,
        data: dict[str, torch.Tensor],
        data_assimilation: bool = False,
    ) -> tuple[torch.Tensor, float]:
        # With DA, the samples are drawn from the assimilated head outputs.
        outputs, losses = super()._get_predictions_and_loss(
            model, data, data_assimilation=data_assimilation
        )
        # Outside inference mode (DA path), grads are not needed for sampling.
        with torch.no_grad() if data_assimilation else contextlib.nullcontext():
            predictions = model.sample(
                data, self.cfg.n_samples, outputs=outputs
            )
        model.eval()
        return predictions, losses

    def _subset_targets(
        self,
        model: BaseModel,
        data: dict[str, torch.Tensor],
        predictions: np.ndarray,
        predict_last_n: int,
        freq: str = None,
    ):
        y_hat_sub = predictions[f'y_hat{freq}'][:, -predict_last_n:, :]
        y_sub = data[f'y{freq}'][:, -predict_last_n:, :]
        return y_hat_sub, y_sub

    def _create_xarray_data_vars(self, y_hat: np.ndarray, y: np.ndarray):
        data = {}
        for i, var in enumerate(self.cfg.target_variables):
            data[f'{var}_obs'] = (('date', 'time_step'), y[:, :, i])
            data[f'{var}_sim'] = (
                ('date', 'time_step', 'samples'),
                y_hat[:, :, i, :],
            )
        return data

    def _get_plots(self, qobs: np.ndarray, qsim: np.ndarray, title: str):
        return plots.uncertainty_plot(qobs, qsim, title)


def _ensure_unicode_or_bytes_are_strings(ds: xarray.Dataset):
    updates = {
        name: coord.astype('O')
        for name, coord in ds.coords.items()
        if coord.dtype.kind in ('U', 'S')
    }
    return ds.assign_coords(updates)


def _values_to_cpu(x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.to('cpu', non_blocking=True) for k, v in x.items()}
