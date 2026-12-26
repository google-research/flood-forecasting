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

"""Caravan-MultiMet forecast dataset, data loader, and sample indexer."""

import functools
import itertools
import logging
from collections.abc import Hashable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Literal

import dask
import dask.array
import numpy as np
import pandas as pd
import torch
import xarray as xr
from dask.sizeof import sizeof
from torch.utils.data import Dataset

from openhydronet.model.datasetzoo.caravan import (
    load_caravan_attributes,
    load_caravan_timeseries,
)
from openhydronet.model.datautils.netcdf import (
    _as_path_list,
    _cast_numeric_to_float32,
    _close_all,
    _make_closer,
    _reject_netcdf_file_path,
    _validate_product_name,
    find_product_netcdf_dir,
    has_netcdf_files,
    load_netcdf_timeseries,
    resolve_zarr_store,
)
from openhydronet.model.datautils.scaler import Scaler, resolve_scaler_dir
from openhydronet.model.datautils.union_features import union_features
from openhydronet.model.datautils.utils import load_basin_file
from openhydronet.model.datautils.validate_samples import (
    GROUP_NAN_HANDLING_METHODS,
    normalize_nan_handling_method,
    validate_samples,
)
from openhydronet.model.utils import memory
from openhydronet.model.utils.config import Config
from openhydronet.model.utils.configutils import (
    canonical_product_name,
    feature_group_prefix,
    flatten_feature_list,
    normalize_product_key,
    product_name_from_feature,
)
from openhydronet.model.utils.errors import (
    NoEvaluationDataError,
    NoTrainDataError,
)
from openhydronet.model.utils.tqdm import AutoRefreshTqdm
from openhydronet.utils.file_paths import (
    SCALER_ZARR_NAME,
    TIMESERIES_ZARR_NAME,
    is_gcs_uri,
    is_zarr_dir,
    normalize_gcs_uri,
)

LOGGER = logging.getLogger(__name__)
_LOCAL_STATIC_NAN_METHODS = frozenset({'masked_mean', 'attention'})


def _extract_feature_groups(
    inputs: list[str] | list[list[str]] | dict[str, list[str]] | None,
    label: str,
) -> tuple[bool, dict[str, list[str]]]:
    """Validate raw hindcast/forecast inputs and return named feature groups."""
    if not inputs:
        return False, {}
    if isinstance(inputs, dict):
        groups: dict[str, list[str]] = {}
        for group_name, group in inputs.items():
            if (
                not isinstance(group_name, str)
                or not isinstance(group, list)
                or not group
                or not all(isinstance(feature, str) for feature in group)
            ):
                raise ValueError(
                    f'{label} group {group_name!r} must be a non-empty list '
                    'of feature names.'
                )
            groups[group_name] = list(dict.fromkeys(group))
        return False, groups
    if isinstance(inputs, list):
        if all(isinstance(item, str) for item in inputs):
            return True, {'_flat': list(dict.fromkeys(inputs))}
        if all(isinstance(item, list) for item in inputs):
            groups = {}
            for subgroup in inputs:
                if not subgroup or not all(
                    isinstance(feature, str) for feature in subgroup
                ):
                    raise ValueError(
                        f'{label} feature groups must be non-empty lists of '
                        'feature names.'
                    )
                group_name = feature_group_prefix(subgroup[0])
                if group_name in groups:
                    raise ValueError(
                        f'Duplicate product group prefix {group_name!r} in '
                        f'{label}; combine bands into one group or use a dict '
                        'mapping.'
                    )
                groups[group_name] = list(dict.fromkeys(subgroup))
            return False, groups
    raise ValueError(f'Unsupported {label} format: {inputs!r}')


def _merge_product_bands(
    *mappings: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Merge ``product -> bands`` dicts preserving order without duplicates."""
    merged: dict[str, list[str]] = {}
    for mapping in mappings:
        for product, bands in mapping.items():
            existing = merged.setdefault(product, [])
            for band in bands:
                if band not in existing:
                    existing.append(band)
    return merged


# Data types for all keys in the sample dictionary.
NUMPY_VARS = ['date']
TENSOR_VARS = [
    'x_s',
    'x_s_local',
    'x_d',
    'x_d_hindcast',
    'x_d_forecast',
    'y',
    'per_basin_target_stds',
    'basin_index',
]
MULTIMET_MINIMUM_LEAD_TIME = 1


def _needs_per_basin_target_stds(cfg: Config) -> bool:
    """Whether the training loss or the data assimilation loss is NSE."""
    if cfg.loss.lower() == 'nse':
        return True
    assimilation_config = cfg.assimilation_config
    return (
        assimilation_config is not None
        and assimilation_config.loss.lower() == 'nse'
    )


class MultimetDataLoader(torch.utils.data.DataLoader):
    """Custom DataLoader that handles lazy data loading.

    Ignores num_workers to avoid issues with dask/xarray in subprocesses.
    Triggers compute() every batch using dask IFF `lazy_load` is True.

    Parameters
    ----------
    *args
        Positional arguments passed to the parent class.
    lazy_load : bool
        Iff True, the data is computed using dask before collating.
    logging_level : int
        The value of the logging level e.g. DEBUG INFO etc.
    **kwargs
        Keyword arguments passed to the parent class.
    """

    def __init__(self, *args, lazy_load: bool, logging_level: int, **kwargs):
        kwargs['num_workers'] = 0
        super().__init__(*args, **kwargs)
        self._lazy_load = lazy_load
        self._debug = logging_level <= logging.DEBUG

    def __iter__(self):
        if (
            not self._lazy_load
            and isinstance(self.dataset, Multimet)
            and self.dataset.fast_ready
        ):
            for indices in self.batch_sampler:
                yield self.dataset.get_batch(indices)
            return

        for indices in self.batch_sampler:
            # Known limitations: samples are fetched one at a time (there is
            # no batched `__getitems__`), which costs memory and runtime due to
            # many independent dask graphs, especially in lazy mode.
            batch = AutoRefreshTqdm(
                (self.dataset[i] for i in indices),
                desc='Prepare batch',
                unit='sample',
                disable=not self._lazy_load or not self._debug,
                total=len(indices),
            )

            batch = dask.compute(*batch) if self._lazy_load else tuple(batch)

            # TODO(future): Assess first collating to save memory.
            batch = [
                {k: _convert_to_tensor(k, v) for k, v in sample.items()}
                for sample in batch
            ]
            batch = self.collate_fn(batch)

            del indices
            yield batch

    def __len__(self):
        return len(self.batch_sampler)


class Multimet(Dataset):
    """Base data set class for forecast models.

    Use subclasses of this class for training/evaluating a model with forecast capabilities.
    Currently, the only supported forecast dataset is Caravan-Multimet.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    is_train : bool
        Defines if the dataset is used for training or evaluating. If True (training), means/stds for each feature
        are computed and stored to the run directory. If False, a precomputed scaler must be loaded
        (``compute_scaler`` must be ``False``).
    period : {'train', 'validation', 'test'}
        Defines the period for which the data will be loaded
    basins : list[str], optional
        If passed, the data for only these basins will be loaded. Otherwise, the basin(s) is(are) read from the
        appropriate basin file, corresponding to the `period`.
    compute_scaler : bool
        Forces the dataset to calculate a new scaler instead of loading a precalculated scaler. Used during training, but
        not finetuning.
    """

    def __init__(
        self,
        cfg: Config,
        is_train: bool,
        period: str,
        basins: list[str] | None = None,
        compute_scaler: bool = True,
    ):
        self._cfg = cfg

        # Sequence length parameters.
        self.lead_time = cfg.lead_time
        self._seq_length = cfg.seq_length
        self._predict_last_n = cfg.predict_last_n
        self._forecast_overlap = cfg.forecast_overlap
        self._allzero_samples_are_invalid = cfg.allzero_samples_are_invalid

        # Feature lists by type.
        self._static_features = cfg.static_attributes
        self._local_static_features = flatten_feature_list(
            cfg.local_static_attributes
        )
        self._all_static_features = list(
            dict.fromkeys(
                [
                    *(self._static_features or []),
                    *self._local_static_features,
                ]
            )
        )
        self._target_features = cfg.target_variables
        if not cfg.hindcast_inputs:
            raise ValueError('hindcast_inputs must be supplied.')
        # Validate input groups and NaN-handling options before flattening.
        self._configure_feature_groups(cfg)
        self._forecast_features = flatten_feature_list(cfg.forecast_inputs)
        self._hindcast_features = flatten_feature_list(cfg.hindcast_inputs)
        self._hindcast_inputs = cfg.hindcast_inputs
        self._forecast_inputs = cfg.forecast_inputs
        self._union_mapping = cfg.union_mapping

        # Feature data paths by type. This allows the option to load some data from cloud and some locally.
        self._statics_data_path = cfg.statics_data_dir
        self._dynamics_data_path = cfg.dynamics_data_dir
        self._targets_data_path = cfg.targets_data_dir

        # Validating samples depends on whether we are training or testing.
        self.is_train = is_train

        self._period = period
        if period not in ['train', 'validation', 'test']:
            raise ValueError(
                "'period' must be one of 'train', 'validation' or 'test' "
            )

        if period in ['validation', 'test'] or cfg.is_finetuning:
            if compute_scaler:
                raise ValueError(
                    'Scaler must be loaded (not computed) for validation, test, and finetuning.'
                )

        # TODO (future) :: Consolidate the basin list loading somewhere instead of in two different places.
        self._basins = basins or load_basin_file(
            getattr(cfg, f'{period}_basin_file')
        )

        # Load & preprocess the data.
        sample_dates, extended_dates = self._compute_period_dates(cfg)
        LOGGER.debug('load data')
        self._load_date_bounds = (
            (extended_dates.min(), extended_dates.max())
            if len(extended_dates) > 0
            else None
        )
        self._defer_rechunk = True
        self._needs_rechunk = False
        try:
            self._dataset = self._load_data()
        finally:
            self._load_date_bounds = None
            self._defer_rechunk = False
        memory.release()
        LOGGER.debug('validate all floats are float32')
        _assert_floats_are_float32(self._dataset)

        self._init_lead_times_and_hindcast_split()
        self._crop_to_period_dates(
            cfg, period_dates=(sample_dates, extended_dates)
        )
        if self._needs_rechunk:
            LOGGER.debug('rechunk')
            self._dataset = rechunk(self._dataset)
            self._needs_rechunk = False
        self._init_timestep_counters(cfg)

        # Union features to extend certain data records.
        if self._union_mapping:
            LOGGER.debug('union features')
            self._dataset = union_features(self._dataset, self._union_mapping)

        # Scale the dataset AFTER cropping dates.
        self._setup_normalization(cfg, compute_scaler=compute_scaler)
        self._init_sample_index_and_stats(cfg)

        LOGGER.debug('forecast dataset init complete (%s)', self._period)

    def _init_lead_times_and_hindcast_split(self) -> None:
        """Validate min lead time and split hindcast vars by lead_time dim."""
        # TODO (future) :: Make this work for non-continuous date ranges.
        # TODO (future) :: This only works for daily data.
        self._min_lead_time = 0
        self._lead_times = []
        if self._forecast_features:
            self._min_lead_time = int(
                (self._dataset.lead_time.min() / np.timedelta64(1, 'D')).item()
            )
            # The date arithmetic in `_calc_date_range` and `_extract_hindcasts`
            # relies on the shortest loaded lead time being the Caravan-MultiMet
            # first lead (1 day, valid on the issue date itself).
            if self._min_lead_time != MULTIMET_MINIMUM_LEAD_TIME:
                raise ValueError(
                    'Expected the minimum forecast lead time to be '
                    f'{MULTIMET_MINIMUM_LEAD_TIME} day(s), got '
                    f'{self._min_lead_time}.'
                )
            self._lead_times = list(
                range(self._min_lead_time, self.lead_time + 1)
            )

        self._hindcast_features_with_lead_time = [
            feature
            for feature in self._hindcast_features
            if 'lead_time' in self._dataset[feature].dims
        ]
        self._hindcast_features_without_lead_time = [
            feature
            for feature in self._hindcast_features
            if feature not in self._hindcast_features_with_lead_time
        ]

    def _compute_period_dates(
        self, cfg: Config
    ) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
        """Return ``(sample_dates, extended_dates)`` for ``self._period``."""
        start_dates, end_dates = cfg.get_period_dates(self._period)
        sample_dates = self._union_ranges(start_dates, end_dates)
        lookback = max(self._seq_length, self._forecast_overlap or 0)
        extended_start_dates = [
            start_date - pd.Timedelta(days=lookback)
            for start_date in start_dates
        ]
        extended_end_dates = [
            end_date + pd.Timedelta(days=self.lead_time)
            for end_date in end_dates
        ]
        extended_dates = self._union_ranges(
            extended_start_dates, extended_end_dates
        )
        return sample_dates, extended_dates

    def _crop_to_period_dates(
        self,
        cfg: Config,
        period_dates: tuple[pd.DatetimeIndex, pd.DatetimeIndex] | None = None,
    ) -> None:
        """Reindex dataset to period dates plus lookback/horizon buffer."""
        if period_dates is None:
            self._sample_dates, extended_dates = self._compute_period_dates(cfg)
        else:
            self._sample_dates, extended_dates = period_dates
        LOGGER.debug('reindex data')
        self._dataset = self._dataset.reindex(date=extended_dates).sel(
            date=extended_dates
        )

    def _init_timestep_counters(self, cfg: Config) -> None:
        """Build optional hindcast/forecast timestep counter arrays."""
        self._hindcast_counter = None
        self._forecast_counter = None
        if cfg.timestep_counter:
            self._hindcast_counter = np.full((self._seq_length,), 0)
            self._forecast_counter = np.asarray(
                self._lead_times, dtype=np.int64
            )
            if self._forecast_overlap:
                overlap_counter = np.full(
                    (self._forecast_overlap,), self._min_lead_time
                )
                self._forecast_counter = np.concatenate(
                    [overlap_counter, self._forecast_counter], 0
                )

    def _init_sample_index_and_stats(self, cfg: Config) -> None:
        """Compute eager data, sample index, target stds, and fast views."""
        if not cfg.lazy_load:
            LOGGER.debug('[eager load] compute dataset')
            (self._dataset,) = dask.compute(self._dataset)
            memory.release()
        else:
            LOGGER.debug('[lazy load] not computing dataset')

        LOGGER.debug('create valid sample mask and indices plan')
        valid_sample_mask, indices = self._create_valid_sample_mask()

        self._per_basin_target_stds = None
        if _needs_per_basin_target_stds(cfg):
            LOGGER.debug('create per_basin_target_stds')
            self._per_basin_target_stds = self._dataset[
                self._target_features
            ].std(
                dim=[
                    d
                    for d in self._dataset[self._target_features].dims
                    if d != 'basin'
                ],
                skipna=True,
            )

        LOGGER.debug('compute indices')
        indices, self._per_basin_target_stds = dask.compute(
            indices, self._per_basin_target_stds
        )
        memory.release()

        LOGGER.debug('Dataset size: %s MB', sizeof(self._dataset) / 1024**2)
        LOGGER.debug('Dataset on disk: %s MB', self._dataset.nbytes / 1024**2)
        LOGGER.debug('Sample index size: %s MB', sizeof(indices) / 1024**2)

        LOGGER.debug('create sample index')
        self._create_sample_index(valid_sample_mask, indices)

        self._data_cache: dict[str, xr.DataArray] = {}
        self._fast_ready = False
        if not cfg.lazy_load:
            self._init_fast_batch_extractor()

    def _configure_feature_groups(self, cfg: Config) -> None:
        """Validate NaN-handling configuration and build per-product groups."""
        self._nan_handling_method = normalize_nan_handling_method(
            cfg.nan_handling_method
        )
        hindcast_is_flat, self._hindcast_groups = _extract_feature_groups(
            cfg.hindcast_inputs, 'hindcast_inputs'
        )
        forecast_is_flat, self._forecast_groups = _extract_feature_groups(
            cfg.forecast_inputs, 'forecast_inputs'
        )
        if (
            hindcast_is_flat or forecast_is_flat
        ) and self._nan_handling_method in GROUP_NAN_HANDLING_METHODS:
            raise ValueError(
                'Feature groups are required for '
                f'{cfg.nan_handling_method} NaN-handling.'
            )

    def _extend_scaler_with_new_features(
        self, new_vars: list[str]
    ) -> list[xr.Dataset]:
        """Calculate scaler stats for new fine-tune features.

        Returns any temporary datasets opened for stats computation so the
        caller can close them once ``dask.compute(self.scaler.scaler)`` runs.
        """
        LOGGER.info(
            'Extending base scaler with new fine-tuning features: %s',
            new_vars,
        )

        def _uses_no_scaling(var: str) -> bool:
            norm = self._cfg.custom_normalization.get(var)
            if not isinstance(norm, dict):
                return False
            scaling = norm.get('scaling')
            return isinstance(scaling, str) and scaling.strip().lower() == 'none'

        static_only_vars = [
            v
            for v in new_vars
            if 'date' not in self._dataset[v].dims
            and self._dataset.sizes.get('basin', 0) < 2
            and not _uses_no_scaling(v)
        ]
        dyn_or_multi_vars = [v for v in new_vars if v not in static_only_vars]
        if dyn_or_multi_vars:
            self.scaler.calculate(self._dataset[dyn_or_multi_vars])
        opened_tmp: list[xr.Dataset] = []
        if static_only_vars:
            LOGGER.warning(
                'Fine-tuning with fewer than 2 basins; computing normalization '
                'statistics for new static attribute(s) %s across ALL basins '
                'present in statics_data_dir (%s). Ensure held-out evaluation '
                '(e.g. PUB) basins are excluded from the local static store to '
                'avoid normalization leakage.',
                static_only_vars,
                self._statics_data_path,
            )
            full_static_ds = load_caravan_attributes(
                data_dir=self._statics_data_path,
                basins=None,
                features=static_only_vars,
            )
            opened_tmp.append(full_static_ds)
            self.scaler.calculate(full_static_ds[static_only_vars])
        return opened_tmp

    def _setup_normalization(
        self, cfg: Config, *, compute_scaler: bool
    ) -> None:
        """Initialize, extend, validate, save, and apply the dataset scaler."""
        LOGGER.debug('init scaler')
        scaler_dir = resolve_scaler_dir(cfg, is_train=self.is_train)
        if scaler_dir is None:
            raise ValueError(
                'Cannot resolve scaler directory: cfg.run_dir (or '
                'cfg.base_run_dir when fine-tuning) must be set.'
            )
        self.scaler = Scaler(
            scaler_dir=scaler_dir,
            calculate_scaler=compute_scaler,
            custom_normalization=cfg.custom_normalization,
            dataset=(self._dataset if compute_scaler else None),
        )
        temp_datasets: list[xr.Dataset] = []
        try:
            if cfg.is_finetuning and isinstance(
                self.scaler.scaler, xr.Dataset
            ):
                missing_vars = [
                    v
                    for v in self._dataset.data_vars
                    if v not in self.scaler.scaler.data_vars
                ]
                if missing_vars:
                    if self.is_train:
                        temp_datasets = self._extend_scaler_with_new_features(
                            missing_vars
                        )
                    else:
                        expected_scaler = (
                            cfg.run_dir / SCALER_ZARR_NAME
                            if cfg.run_dir is not None
                            else Path(SCALER_ZARR_NAME)
                        )
                        raise ValueError(
                            'Fine-tuning evaluation dataset contains features '
                            f'{missing_vars} missing from scaler loaded at '
                            f'{self.scaler.scaler_dir}. Ensure fine-tuning '
                            'training has written the extended scaler to '
                            f'{expected_scaler}.'
                        )

            LOGGER.debug('compute scaler')
            (self.scaler.scaler,) = dask.compute(self.scaler.scaler)
            memory.release()
        finally:
            for tmp_ds in temp_datasets:
                tmp_ds.close()

        LOGGER.debug('scaler check zero scale')
        self.scaler.check_zero_scale()
        if compute_scaler or (
            cfg.is_finetuning
            and self.is_train
            and cfg.run_dir is not None
            and isinstance(self.scaler.scaler, xr.Dataset)
        ):
            LOGGER.debug('scaler save')
            self.scaler.scaler_dir = cfg.run_dir
            self.scaler.save()

        LOGGER.debug('scale data')
        self._dataset = self.scaler.scale(self._dataset)

    def _init_fast_batch_extractor(self) -> None:
        """Precompute contiguous arrays and sliding window views for batching.

        Builds zero-copy ``sliding_window_view`` arrays over the eager in-memory
        ``(basin, date)`` and ``(basin, date, lead_time)`` dataset arrays so
        that ``get_batch`` can slice a full batch of samples in a single
        vectorized NumPy indexing step. Also supports ``seq_length == 0``
        (hot-start).
        """
        swv = np.lib.stride_tricks.sliding_window_view
        self._fast_basin_col = self._sample_index.get_column('basin').astype(
            np.intp
        )
        self._fast_date_col = self._sample_index.get_column('date').astype(
            np.intp
        )
        self._fast_statics = np.ascontiguousarray(
            np.stack(
                [
                    self._dataset[feat].transpose('basin').data
                    for feat in self._static_features
                ],
                axis=-1,
            ),
            dtype=np.float32,
        )
        self._fast_local_statics: dict[str, np.ndarray] = {
            feat: np.ascontiguousarray(
                self._dataset[feat].transpose('basin').data, dtype=np.float32
            )
            for feat in self._local_static_features
        }
        out_len = self._output_window_length()
        if out_len > 0:
            target_arr = np.stack(
                [
                    self._dataset[feat].transpose('basin', 'date').data
                    for feat in self._target_features
                ],
                axis=-1,
            )
            self._fast_date_win: np.ndarray | None = swv(
                self._dataset['date'].data, out_len, axis=0
            )
            self._fast_target_win: np.ndarray | None = np.moveaxis(
                swv(target_arr, out_len, axis=1), -1, 2
            )
        else:
            self._fast_date_win = None
            self._fast_target_win = None

        self._fast_hindcast_wins: dict[str, np.ndarray] = {}
        if self._seq_length > 0:
            for feature in self._hindcast_features:
                da = self._dataset[feature]
                if 'lead_time' in da.dims:
                    da = da.isel(lead_time=0)
                self._fast_hindcast_wins[feature] = swv(
                    da.transpose('basin', 'date').data, self._seq_length, axis=1
                )

        if self._per_basin_target_stds is not None:
            self._fast_stds: np.ndarray | None = np.stack(
                [
                    self._per_basin_target_stds[feat].transpose('basin').data
                    for feat in self._target_features
                ],
                axis=-1,
            )[:, None, :]
        else:
            self._fast_stds = None

        self._fast_forecast_3d: dict[str, np.ndarray] = {}
        self._fast_forecast_overlap_wins: dict[str, np.ndarray] = {}
        for feature in self._forecast_features:
            arr_3d = (
                self._dataset[feature]
                .transpose('basin', 'date', 'lead_time')
                .data
            )
            self._fast_forecast_3d[feature] = arr_3d
            if (
                self._forecast_overlap is not None
                and self._forecast_overlap > 0
            ):
                self._fast_forecast_overlap_wins[feature] = swv(
                    arr_3d[:, :, 0], self._forecast_overlap, axis=1
                )
        self._fast_ready = True

    @property
    def fast_ready(self) -> bool:
        """Whether vectorized eager batch extraction is initialized."""
        return self._fast_ready

    def _build_batch_forecast(
        self,
        b_idx: np.ndarray,
        d_idx: np.ndarray,
        h_end: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        """Build the ``x_d_forecast`` tensor dictionary for a batch of indices."""
        if not self._forecast_features:
            return {}
        has_overlap = bool(self._forecast_overlap and self._forecast_overlap > 0)
        ov_start = h_end - self._forecast_overlap if has_overlap else None
        batch_forecast: dict[str, torch.Tensor] = {}
        for feature in self._forecast_features:
            arr = self._fast_forecast_3d[feature][b_idx, d_idx, :]
            if has_overlap:
                arr = np.concatenate(
                    [
                        self._fast_forecast_overlap_wins[feature][
                            b_idx, ov_start
                        ],
                        arr,
                    ],
                    axis=1,
                )
            batch_forecast[feature] = torch.from_numpy(arr).unsqueeze(-1)
        if self._forecast_counter is not None:
            batch_forecast['forecast_counter'] = (
                torch.from_numpy(self._forecast_counter)
                .view(1, -1, 1)
                .repeat(len(b_idx), 1, 1)
            )
        return batch_forecast

    def _finalize_sample_dict(
        self,
        sample: dict[str, torch.Tensor | np.ndarray | dict[str, torch.Tensor]],
        *,
        local_statics: dict[str, torch.Tensor] | dict[str, np.ndarray] | None,
        per_basin_stds: torch.Tensor | np.ndarray | None,
        basin_index: torch.Tensor | np.ndarray,
    ) -> dict[str, torch.Tensor | np.ndarray | dict[str, torch.Tensor]]:
        """Attach optional fields, rename hindcast-only key, set basin_index."""
        if local_statics:
            sample['x_s_local'] = local_statics
        if per_basin_stds is not None:
            sample['per_basin_target_stds'] = per_basin_stds
        if not self._forecast_features:
            sample['x_d'] = sample.pop('x_d_hindcast')
            sample.pop('x_d_forecast')
        sample['basin_index'] = basin_index
        return sample

    def get_batch(
        self, indices: Sequence[int] | np.ndarray
    ) -> dict[str, torch.Tensor | np.ndarray | dict[str, torch.Tensor]]:
        """Extract a collated batch of samples via vectorized indexing.

        Parameters
        ----------
        indices : Sequence[int] | np.ndarray
            1D sequence or NumPy array of integer sample indices.

        Returns
        -------
        dict[str, torch.Tensor | np.ndarray | dict[str, torch.Tensor]]
            Collated batch tensors and date arrays matching
            ``self.collate_fn([_convert_to_tensor(self[i]) for i in indices])``.

        Raises
        ------
        RuntimeError
            If the dataset was initialized with ``lazy_load=True`` and fast
            batch views are not available.
        """
        if not self._fast_ready:
            raise RuntimeError(
                'Fast batch extractor is not initialized because the dataset '
                'was constructed with lazy_load=True.'
            )
        if len(indices) == 0:
            return {}
        idx = np.asarray(indices, dtype=np.intp)
        b_idx = self._fast_basin_col[idx]
        d_idx = self._fast_date_col[idx]
        bsz = len(idx)

        h_end = d_idx + 1 - self._min_lead_time
        out_len = self._output_window_length()
        if out_len > 0:
            if self._fast_date_win is None or self._fast_target_win is None:
                raise RuntimeError(
                    'Fast batch sliding windows are not initialized.'
                )
            target_end = d_idx + self.lead_time - self._min_lead_time
            target_start = target_end - (out_len - 1)
            date_end = (
                d_idx
                if not self._lead_times and self._seq_length > 0
                else target_end
            )
            date_start = date_end - (out_len - 1)

            batch_dates = self._fast_date_win[date_start]
            batch_targets = torch.from_numpy(
                self._fast_target_win[b_idx, target_start]
            )
        else:
            target_dtype = np.result_type(
                *(self._dataset[feat].dtype for feat in self._target_features)
            )
            batch_dates = np.empty((bsz, 0), dtype=self._dataset['date'].dtype)
            batch_targets = torch.from_numpy(
                np.empty(
                    (bsz, 0, len(self._target_features)), dtype=target_dtype
                )
            )

        if self._seq_length > 0:
            h_start = h_end - self._seq_length
            batch_hindcast: dict[str, torch.Tensor] = {
                feature: torch.from_numpy(win[b_idx, h_start]).unsqueeze(-1)
                for feature, win in self._fast_hindcast_wins.items()
            }
        else:
            batch_hindcast = {
                feature: torch.from_numpy(
                    np.empty((bsz, 0, 1), dtype=self._dataset[feature].dtype)
                )
                for feature in self._hindcast_features
            }
        if self._hindcast_counter is not None:
            batch_hindcast['hindcast_counter'] = (
                torch.from_numpy(self._hindcast_counter)
                .view(1, -1, 1)
                .repeat(bsz, 1, 1)
            )

        batch_forecast = self._build_batch_forecast(b_idx, d_idx, h_end)
        local_statics = (
            {
                feat: torch.from_numpy(arr[b_idx]).unsqueeze(-1)
                for feat, arr in self._fast_local_statics.items()
            }
            if self._fast_local_statics
            else None
        )
        per_basin_stds = (
            torch.from_numpy(self._fast_stds[b_idx])
            if self._fast_stds is not None
            else None
        )
        return self._finalize_sample_dict(
            {
                'date': batch_dates,
                'x_s': torch.from_numpy(self._fast_statics[b_idx]),
                'x_d_hindcast': batch_hindcast,
                'x_d_forecast': batch_forecast,
                'y': batch_targets,
            },
            local_statics=local_statics,
            per_basin_stds=per_basin_stds,
            basin_index=torch.from_numpy(b_idx.astype(np.int64)),
        )

    def __len__(self) -> int:
        return self._num_samples

    @property
    def min_lead_time(self) -> int:
        """Shortest forecast lead time in days, or 0 without forecast inputs."""
        return self._min_lead_time

    def __getitem__(
        self, item: int
    ) -> dict[str, torch.Tensor | np.ndarray | dict[str, torch.Tensor]]:
        """Retrieves a sample by integer index."""

        # Stop iteration.
        if item >= self._num_samples:
            raise IndexError(
                f'Requested index {item} > the total number of samples {self._num_samples}.'
            )

        # Negative and non-integer indexes raise an error instead of stop iterating.
        if item < 0:
            raise ValueError(f'Requested index {item} < 0.')
        if item % 1 != 0:
            raise ValueError(f'Requested index {item} is not an integer.')

        # TODO (future) :: Suggest remove outer keys and use only feature names. Major change required.
        sample_index = self._sample_index[item]
        sample = {
            'date': self._extract_dates(sample_index),
            'x_s': self._extract_statics(sample_index),
            'x_d_hindcast': self._extract_hindcasts(sample_index),
            'x_d_forecast': self._extract_forecasts(sample_index),
            'y': self._extract_targets(sample_index),
        }
        if self._hindcast_counter is not None:
            sample['x_d_hindcast']['hindcast_counter'] = np.expand_dims(
                self._hindcast_counter, -1
            )
        if self._forecast_counter is not None:
            sample['x_d_forecast']['forecast_counter'] = np.expand_dims(
                self._forecast_counter, -1
            )
        return self._finalize_sample_dict(
            sample,
            local_statics=(
                self._extract_local_statics(sample_index)
                if self._local_static_features
                else None
            ),
            per_basin_stds=(
                self._extract_per_basin_stds(sample_index)
                if self._per_basin_target_stds is not None
                else None
            ),
            basin_index=np.array(sample_index['basin'], dtype=np.int64),
        )

    def _output_window_length(self) -> int:
        """Return target/date window length (``lead_time`` when hot-starting with ``seq_length=0``)."""
        if self._seq_length > 0:
            return self._seq_length
        return self.lead_time if self.lead_time > 0 else 0

    def _calc_date_range(
        self, sample_index: dict[str, int], *, lead: bool = False
    ) -> range:
        date = int(sample_index['date'])
        duration = self._output_window_length() - 1
        if not lead and not self._lead_times and self._seq_length > 0:
            return range(date - duration, date + 1)
        end = date + self.lead_time - self._min_lead_time
        return range(end - duration, end + 1)

    def _extract_dates(self, sample_index: dict[str, int]) -> np.ndarray:
        date = self._calc_date_range(sample_index)
        features = self._extract_dataset(
            self._dataset, ['date'], {'date': date}
        )
        return features['date']

    def _extract_statics(self, sample_index: dict[str, int]) -> np.ndarray:
        basin = sample_index['basin']
        features = self._extract_dataset(
            self._dataset, self._static_features, {'basin': basin}
        )
        return np.stack(
            [features[e] for e in self._static_features], axis=-1
        ).astype(np.float32, copy=False)

    def _extract_local_statics(
        self, sample_index: dict[str, int]
    ) -> dict[str, np.ndarray]:
        """Extract local static attributes as trailing-dim float32 arrays."""
        basin = sample_index['basin']
        features = self._extract_dataset(
            self._dataset, self._local_static_features, {'basin': basin}
        )
        return {
            name: np.expand_dims(val.astype(np.float32), -1)
            for name, val in features.items()
        }

    def _extract_hindcasts(
        self, sample_index: dict[str, int]
    ) -> dict[str, np.ndarray]:
        # In Caravan-MultiMet the first lead time (1 day) of a forecast issued
        # on date D covers [D 00:00, D+1 00:00]. The completed hindcast days
        # before D 00:00 are therefore [D - seq_length, ..., D - 1] when
        # forecasting (_min_lead_time = 1), and [D - seq_length + 1, ..., D]
        # when hindcast-only (_min_lead_time = 0).
        hindcast_end = int(sample_index['date']) + 1 - self._min_lead_time
        hindcast_date_range = range(
            hindcast_end - self._seq_length,
            hindcast_end,
        )

        # Extract hindcast features without lead_time.
        dim_indexes_without_lead_time = sample_index.copy()
        dim_indexes_without_lead_time['date'] = hindcast_date_range
        features = self._extract_dataset(
            self._dataset,
            self._hindcast_features_without_lead_time,
            dim_indexes_without_lead_time,
        )

        # Forecast features with lead_time may be used as hindcast features.
        # The first lead time (index 0) on date t covers [t 00:00, t+1 00:00],
        # so it shares the valid date range of the 2D hindcast features.
        dim_indexes_with_lead_time = sample_index.copy()
        dim_indexes_with_lead_time['lead_time'] = 0
        dim_indexes_with_lead_time['date'] = hindcast_date_range
        features |= self._extract_dataset(
            self._dataset,
            self._hindcast_features_with_lead_time,
            dim_indexes_with_lead_time,
        )

        return {
            name: np.expand_dims(feature, -1)
            for name, feature in features.items()
        }

    def _extract_forecasts(
        self, sample_index: dict[str, int]
    ) -> dict[str, np.ndarray]:
        features = self._extract_dataset(
            self._dataset, self._forecast_features, sample_index
        )
        if self._forecast_overlap is not None and self._forecast_overlap > 0:
            dim_indexes = sample_index.copy()
            issue_date = int(dim_indexes['date'])
            dim_indexes['date'] = range(
                issue_date
                + 1
                - self._min_lead_time
                - self._forecast_overlap,
                issue_date + 1 - self._min_lead_time,
            )
            dim_indexes['lead_time'] = 0
            overlaps = self._extract_dataset(
                self._dataset, self._forecast_features, dim_indexes
            )
            features = {
                name: np.concatenate([overlaps[name], feature])
                for name, feature in features.items()
            }
        return {
            name: np.expand_dims(feature, -1)
            for name, feature in features.items()
        }

    def _extract_targets(self, sample_index: dict[str, int]) -> np.ndarray:
        dim_indexes = sample_index.copy()
        dim_indexes['date'] = self._calc_date_range(sample_index, lead=True)
        features = self._extract_dataset(
            self._dataset, self._target_features, dim_indexes
        )
        return np.stack([features[e] for e in self._target_features], axis=-1)

    def _extract_per_basin_stds(
        self, sample_index: dict[str, int]
    ) -> np.ndarray:
        assert self._per_basin_target_stds is not None
        features = self._extract_dataset(
            self._per_basin_target_stds,
            self._target_features,
            {'basin': sample_index['basin']},
        )
        return np.expand_dims(
            np.stack([features[e] for e in self._target_features], axis=-1),
            axis=0,
        )

    def _union_ranges(
        self, start_dates: list[pd.Timestamp], end_dates: list[pd.Timestamp]
    ) -> pd.DatetimeIndex:
        ranges = [
            pd.date_range(start, end)
            for start, end in zip(start_dates, end_dates)
        ]
        return functools.reduce(pd.Index.union, ranges)

    def _create_valid_sample_mask(self):
        """Map int sample indexes to the int positions into the xr.Dataset.

        Allows index-based sample retrieval, faster than coordinate-based sample
        retrieval.
        """
        # Create a boolean mask for the original dataset noting valid (True) vs. invalid (False) samples.
        valid_sample_mask = validate_samples(
            is_train=self.is_train,
            dataset=self._dataset,
            nan_handling_method=self._nan_handling_method,
            sample_dates=self._sample_dates,
            lead_time=self.lead_time,
            seq_length=self._seq_length,
            predict_last_n=self._predict_last_n,
            forecast_overlap=self._forecast_overlap,
            min_lead_time=self._min_lead_time,
            static_features=(
                self._static_features
                if self._nan_handling_method in _LOCAL_STATIC_NAN_METHODS
                else self._all_static_features
            ),
            forecast_features=self._forecast_features,
            hindcast_features=self._hindcast_features,
            target_features=self._target_features,
            hindcast_groups=self._hindcast_groups,
            forecast_groups=self._forecast_groups,
            allzero_samples_are_invalid=self._allzero_samples_are_invalid,
        )[0]

        # Convert boolean valid sample mask into indexes of all samples. This retains
        # only the portion of the valid sample mask with True values.
        # Each element is a list of valid integer positions (indexers) for which
        # values are True for a dimension.
        indices = dask.array.nonzero(valid_sample_mask.data)
        # Compact memory widths. Values are indexes within each mask's shape.
        min_dtypes = map(np.min_scalar_type, valid_sample_mask.shape)
        indices = tuple(idx.astype(dt) for idx, dt in zip(indices, min_dtypes))

        return valid_sample_mask, indices

    def _create_sample_index(
        self, valid_sample_mask: xr.DataArray, indices: np.ndarray
    ):
        """Create the sample index structure to access the mapping."""
        # Count the number of valid samples.
        num_samples = len(indices[0]) if indices else 0
        if num_samples == 0:
            if self._period == 'train':
                raise NoTrainDataError
            else:
                raise NoEvaluationDataError

        # Align dim name with its respective list of int indices (index arrays),
        # i.e. columns of all basins, all dates, etc.
        aligned_indices = tuple(
            (dim, indices[i])
            for i, dim in enumerate(valid_sample_mask.dims)
            if dim != 'sample'
        )

        self._sample_index = SampleIndexer(aligned_indices)
        self._num_samples = num_samples

    def _extract_dataset(
        self,
        data: xr.Dataset,
        features: list[str],
        indexers: dict[Hashable, int | range | slice],
    ) -> dict[str, np.ndarray | np.float32]:
        def extract(feature_name: str):
            key = f'{id(data)}{feature_name}'
            feature = self._data_cache.get(key)
            if feature is None:
                feature = self._data_cache[key] = data[feature_name]
            return _extract_dataarray(feature, indexers)

        return {
            feature_name: extract(feature_name) for feature_name in features
        }

    def _active_union_sources(self) -> list[str]:
        """Return ``union_mapping`` fallback features whose target is configured."""
        if not self._union_mapping:
            return []
        configured = set(self._hindcast_features or ()) | set(
            self._forecast_features or ()
        )
        return [
            src for dst, src in self._union_mapping.items() if dst in configured
        ]

    def _load_data(self) -> xr.Dataset:
        """Main loading function for Caravan-Multimet.

        Returns an xr dataset of features with the following dimensions: (basin, date, lead_time).
        This loading function aggregates hindcast, forecast, statics, and target data.

        Returns
        -------
        xr.Dataset
            Dataset containing the loaded features with various dimensions.
        """
        datasets = []
        # Share opened dynamic product datasets across hindcast and forecast
        # loads within one `_load_data` call so shared NetCDF/Zarr products
        # keep identical Dask task keys and avoid eager `xr.merge` evaluation.
        self._dynamic_load_cache: dict[tuple[str, str], xr.Dataset] = {}
        self._all_dynamic_features: list[str] = list(
            dict.fromkeys(
                [
                    *(self._hindcast_features or []),
                    *self._active_union_sources(),
                    *(self._forecast_features or []),
                ]
            )
        )
        self._all_product_bands = _merge_product_bands(
            self._hindcast_product_bands() if self._hindcast_features else {},
            (
                _get_products_and_bands_from_features(self._forecast_inputs)
                if self._forecast_features
                else {}
            ),
        )
        try:
            if self._static_features is not None:
                LOGGER.debug('load attributes')
                datasets.append(self._load_static_features())
            if self._hindcast_features is not None:
                LOGGER.debug('load hindcast features')
                datasets.extend(self._load_hindcast_features())
            if self._forecast_features is not None:
                LOGGER.debug('load forecast features')
                datasets.extend(self._load_forecast_features())
            if self._target_features is not None:
                LOGGER.debug('load target features')
                datasets.append(self._load_target_features())
            if not datasets:
                raise ValueError('At least one type of data must be loaded.')

            date_bounds = getattr(self, '_load_date_bounds', None)
            if date_bounds is not None:
                lo, hi = date_bounds
                datasets = [
                    _slice_dataset_to_date_bounds(item, lo, hi)
                    for item in datasets
                ]

            LOGGER.debug('merge')
            ds = xr.merge(datasets, join='outer', compat='no_conflicts')
        finally:
            self._dynamic_load_cache.clear()
            self._all_dynamic_features = []
            self._all_product_bands = {}

        if getattr(self, '_defer_rechunk', False):
            self._needs_rechunk = True
            return ds
        LOGGER.debug('rechunk')
        return rechunk(ds)

    def _load_netcdf_dynamics(
        self,
        data_dir: Path | str,
        features: list[str],
        *,
        require_lead_time: bool = False,
        product: str | None = None,
    ) -> xr.Dataset:
        cache = getattr(self, '_dynamic_load_cache', None)
        cache_key = ('nc', str(Path(data_dir).resolve()))
        cached = cache.get(cache_key) if cache is not None else None
        if cached is not None and all(f in cached.data_vars for f in features):
            ds = cached
        else:
            if cache is not None and product is not None:
                load_features = self._all_product_bands.get(product, features)
            elif cache is not None and self._all_dynamic_features:
                load_features = self._all_dynamic_features
            else:
                load_features = features
            ds = load_netcdf_timeseries(
                data_dir=data_dir,
                basins=self._basins,
                features=load_features,
                require_lead_time=require_lead_time
                and load_features == features,
            )
            if 'lead_time' in ds.dims:
                ds = ds.sel(lead_time=self._lead_time_slice())
            if cache is not None:
                cache[cache_key] = ds
        if require_lead_time:
            missing_lt = [
                f for f in features if 'lead_time' not in ds[f].dims
            ]
            if missing_lt:
                raise ValueError(
                    f'Lead times do not exist for forecast features '
                    f'{missing_lt} in {data_dir}.'
                )
        return ds[features]

    def _open_zarr_cached(self, path: Path | str) -> xr.Dataset:
        cache = getattr(self, '_dynamic_load_cache', None)
        key = (
            'zarr',
            normalize_gcs_uri(path) if is_gcs_uri(path) else str(path),
        )
        if cache is not None and key in cache:
            return cache[key]
        ds = _open_zarr(path)
        if cache is not None:
            cache[key] = ds
        return ds

    def _select_zarr_dynamics(
        self,
        ds: xr.Dataset,
        variables: list[str],
        *,
        require_lead_time: bool,
        missing_msg: str,
        no_lt_msg: str,
    ) -> xr.Dataset:
        missing = sorted(set(variables) - set(ds.data_vars))
        if missing:
            raise ValueError(missing_msg.format(missing=missing))
        if require_lead_time and 'lead_time' not in ds:
            raise ValueError(no_lt_msg)
        ds = ds[variables]
        date_bounds = getattr(self, '_load_date_bounds', None)
        if date_bounds is not None:
            ds = _slice_dataset_to_date_bounds(ds, *date_bounds)
        if 'lead_time' in ds:
            # The same product may be used for both forecast and hindcast;
            # keep lead_time and select lead_time=0 during hindcast sampling.
            ds = ds.sel(basin=self._basins, lead_time=self._lead_time_slice())
        else:
            ds = ds.sel(basin=self._basins)
        return ds

    def _hindcast_product_bands(self) -> dict[str, list[str]]:
        product_bands = _get_products_and_bands_from_features(
            self._hindcast_inputs
        )
        union_sources = self._active_union_sources()
        if union_sources:
            return _merge_product_bands(
                product_bands,
                _get_products_and_bands_from_feature_strings(union_sources),
            )
        return product_bands

    def _load_product_dynamics(  # noqa: PLR0913
        self,
        *,
        kind: Literal['hindcast', 'forecast'],
        product: str,
        bands: list[str],
        require_lead_time: bool,
        raw_paths: list[Path | str],
        local_roots: list[Path],
    ) -> xr.Dataset:
        """Load one product: local Zarr -> local NetCDF -> GCS fallback."""
        product_path = _resolve_product_zarr_path(
            self._dynamics_data_path, product, allow_cloud=False
        )
        if product_path is None:
            product_nc_dir = _find_product_netcdf_dir(
                self._dynamics_data_path, product
            )
            if product_nc_dir is not None:
                LOGGER.info(
                    "Loading %s product '%s' from NetCDF: %s",
                    kind,
                    product,
                    bands,
                )
                return self._load_netcdf_dynamics(
                    product_nc_dir,
                    bands,
                    require_lead_time=require_lead_time,
                    product=product,
                )
            product_path = next(
                (
                    f'{normalize_gcs_uri(dp)}/{product}/{TIMESERIES_ZARR_NAME}'
                    for dp in raw_paths
                    if is_gcs_uri(dp)
                ),
                None,
            )
            if product_path is None:
                raise _missing_product_store_error(
                    self._dynamics_data_path, product
                )
        LOGGER.info(
            "Loading %s product '%s' with bands %s", kind, product, bands
        )
        try:
            product_ds = self._open_zarr_cached(product_path)
        except FileNotFoundError as err:
            # Handle before ValueError: zarr>=3 GroupNotFoundError inherits
            # from both ValueError and FileNotFoundError.
            if is_gcs_uri(product_path) and local_roots:
                raise FileNotFoundError(
                    f"Product '{product}' was not found in local "
                    f'dynamics_data_dir {[str(r) for r in local_roots]} '
                    f'and opening the GCS fallback {product_path} failed: '
                    f'{err}'
                ) from err
            raise
        except (PermissionError, TimeoutError, ValueError):
            raise
        except Exception as err:
            if is_gcs_uri(product_path) and local_roots:
                raise FileNotFoundError(
                    f"Product '{product}' was not found in local "
                    f'dynamics_data_dir {[str(r) for r in local_roots]} '
                    f'and opening the GCS fallback {product_path} failed: '
                    f'{err}'
                ) from err
            raise

        return self._select_zarr_dynamics(
            product_ds,
            bands,
            require_lead_time=require_lead_time,
            missing_msg=(
                f'Requested features {{missing}} not found in product '
                f"'{product}'. Available variables: "
                f'{list(product_ds.data_vars)}'
            ),
            no_lt_msg=(
                f'Lead times do not exist for forecast product ({product}).'
            ),
        )

    def _load_dynamic_features(
        self,
        *,
        kind: Literal['hindcast', 'forecast'],
        features: list[str],
        product_bands: dict[str, list[str]],
        require_lead_time: bool,
    ) -> list[xr.Dataset]:
        """Load hindcast or forecast dynamic features from Zarr or NetCDF."""
        if not features:
            return []

        raw_paths = _as_path_list(self._dynamics_data_path)
        local_roots = [
            _reject_netcdf_file_path(dp)
            for dp in raw_paths
            if not is_gcs_uri(dp)
        ]

        # 1. Single unified dynamics Zarr store.
        single_store_path = _find_single_dynamics_zarr_path(
            self._dynamics_data_path
        )
        if single_store_path is not None:
            ds = self._open_zarr_cached(single_store_path)
            return [
                self._select_zarr_dynamics(
                    ds,
                    features,
                    require_lead_time=require_lead_time,
                    missing_msg=(
                        f'Requested {kind} features {{missing}} not found in '
                        f'{single_store_path}.'
                    ),
                    no_lt_msg=(
                        f'Lead times do not exist in {kind} dataset at '
                        f'{single_store_path}.'
                    ),
                )
            ]

        # 2. Flat single-directory NetCDF layout (no per-product subdirs).
        if (
            not isinstance(self._dynamics_data_path, list)
            and not _has_any_product_dynamics(
                self._dynamics_data_path, product_bands
            )
            and has_netcdf_files(self._dynamics_data_path)
        ):
            return [
                self._load_netcdf_dynamics(
                    self._dynamics_data_path,
                    features,
                    require_lead_time=require_lead_time,
                )
            ]

        # 3. Per-product stores with strict precedence:
        #    (a) local Zarr -> (b) local NetCDF -> (c) cloud gs:// Zarr.
        return [
            self._load_product_dynamics(
                kind=kind,
                product=product,
                bands=bands,
                require_lead_time=require_lead_time,
                raw_paths=raw_paths,
                local_roots=local_roots,
            )
            for product, bands in product_bands.items()
        ]

    def _load_hindcast_features(self) -> list[xr.Dataset]:
        """Load Caravan-Multimet data for hindcast features."""
        # dict.fromkeys deduplicates while preserving insertion order so
        # resulting `data_vars` order is stable across processes.
        features = list(
            dict.fromkeys(
                [
                    *self._hindcast_features,
                    *self._active_union_sources(),
                ]
            )
        )
        return self._load_dynamic_features(
            kind='hindcast',
            features=features,
            product_bands=self._hindcast_product_bands(),
            require_lead_time=False,
        )

    def _load_forecast_features(self) -> list[xr.Dataset]:
        """Load Caravan-Multimet data for forecast features."""
        return self._load_dynamic_features(
            kind='forecast',
            features=self._forecast_features,
            product_bands=_get_products_and_bands_from_features(
                self._forecast_inputs
            ),
            require_lead_time=True,
        )

    def _load_target_features(self) -> xr.Dataset:
        """Load Caravan streamflow data.

        Returns
        -------
        xr.Dataset
            Dataset containing the loaded features with dimensions (date, basin).
        """
        return load_caravan_timeseries(
            data_dir=self._targets_data_path,
            basins=self._basins,
            target_features=self._target_features,
            csv=self._cfg.load_as_csv,
        )

    def _load_static_features(self) -> xr.Dataset:
        """Load Caravan static attributes.

        Returns
        -------
        xr.Dataset
            Dataset containing the loaded features with dimensions (basin).
        """
        return load_caravan_attributes(
            data_dir=self._statics_data_path,
            basins=self._basins,
            features=self._all_static_features,
        )

    def _lead_time_slice(self) -> slice:
        # https://pandas.pydata.org/pandas-docs/stable/user_guide/advanced.html#endpoints-are-inclusive
        max_lead_time = max(self.lead_time, MULTIMET_MINIMUM_LEAD_TIME)
        return slice(
            pd.Timedelta(days=MULTIMET_MINIMUM_LEAD_TIME),
            pd.Timedelta(days=max_lead_time),
        )

    @staticmethod
    def collate_fn(
        samples: list[
            dict[str, torch.Tensor | np.ndarray | dict[str, torch.Tensor]]
        ],
    ) -> dict[str, torch.Tensor | np.ndarray | dict[str, torch.Tensor]]:
        batch = {}
        if not samples:
            return batch
        features = list(samples[0].keys())
        for feature in features:
            if feature.startswith('date'):
                # Dates are stored as a numpy array of datetime64, which we maintain as numpy array.
                batch[feature] = np.stack(
                    [sample[feature] for sample in samples], axis=0
                )
            elif feature.startswith('x_d') or feature == 'x_s_local':
                # Dynamics and local static attribute groups are stored as
                # dictionaries with feature names as keys.
                batch[feature] = {
                    k: torch.stack(
                        [sample[feature][k] for sample in samples], dim=0
                    )
                    for k in samples[0][feature]
                }
            else:
                # Everything else is a torch.Tensor.
                batch[feature] = torch.stack(
                    [sample[feature] for sample in samples], dim=0
                )
        return batch


def _extract_dataarray(
    data: xr.DataArray, indexers: dict[Hashable, int | range | slice]
) -> np.ndarray | np.float32:
    """Return the values in array according to dims given by indexers.

    This function replaces uses of `isel` with data and indexers.
    """
    locs = (
        indexers[dim] if dim in indexers else slice(None) for dim in data.dims
    )
    # Convert range(0, n) to [0, 1, ..., n-1] as arrays don't support range.
    locs = (list(loc) if isinstance(loc, range) else loc for loc in locs)
    return data.data[tuple(locs)]


def _assert_floats_are_float32(dataset: xr.Dataset):
    items = itertools.chain(dataset.data_vars.items(), dataset.coords.items())
    for name, data_array_or_coord in items:
        if np.issubdtype(data_array_or_coord.dtype, np.floating):
            assert data_array_or_coord.dtype == np.float32, (
                f"Data variable or coord '{name}' is a float but not float32. "
                f'Actual dtype: {data_array_or_coord.dtype}'
            )


def _convert_to_tensor(
    key: str, value: np.ndarray
) -> torch.Tensor | np.ndarray:
    if key in NUMPY_VARS:
        return value
    if key not in TENSOR_VARS:
        raise ValueError(f'Unrecognized data key: {key}')
    if isinstance(value, dict):
        return {k: torch.from_numpy(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    raise ValueError(f'Unrecognized data type: {type(value)}')


def _is_zarr_store(path: Path | str) -> bool:
    """Return True if ``path`` is a GCS URI or an existing local Zarr store."""
    if is_gcs_uri(path):
        return True
    p = Path(path)
    if not p.exists():
        return False
    return p.suffix == '.zarr' or is_zarr_dir(p)


def _zarr_in_product_dir(product_dir: Path, resolved_root: Path) -> Path | None:
    """Return an in-root Zarr store under ``product_dir``, or None."""
    ts = product_dir / TIMESERIES_ZARR_NAME
    if ts.exists() and ts.resolve().is_relative_to(resolved_root):
        return ts
    if _is_zarr_store(product_dir) and product_dir.resolve().is_relative_to(
        resolved_root
    ):
        return product_dir
    return None


def _missing_product_store_error(
    dynamics_path: Path | str | list[Path | str], product: str
) -> FileNotFoundError:
    """Build a consistent FileNotFoundError listing checked product paths."""
    checked = [
        str(Path(dp) / product / TIMESERIES_ZARR_NAME)
        for dp in _as_path_list(dynamics_path)
    ]
    checked_str = checked[0] if len(checked) == 1 else str(checked)
    return FileNotFoundError(
        f"No Zarr store or NetCDF directory found for product '{product}'. "
        f'Checked: {checked_str}'
    )


def _find_product_netcdf_dir(
    dynamics_path: Path | str | list[Path | str], product: str
) -> Path | None:
    """Return the first matching per-product NetCDF directory across paths."""
    matches = [
        nc_dir
        for dp in _as_path_list(dynamics_path)
        if (nc_dir := find_product_netcdf_dir(dp, product)) is not None
    ]
    if len(matches) > 1:
        LOGGER.warning(
            "Product '%s' NetCDF found in multiple local directories %s; "
            'using %s',
            product,
            [str(m) for m in matches],
            matches[0],
        )
    return matches[0] if matches else None


def _has_any_product_dynamics(
    dynamics_path: Path | str | list[Path | str], products: Iterable[str]
) -> bool:
    """Return True if any configured product has a Zarr or NetCDF subdir."""
    return any(
        _resolve_product_zarr_path(dynamics_path, product, allow_cloud=False)
        is not None
        or _find_product_netcdf_dir(dynamics_path, product) is not None
        for product in products
    )


def _find_single_dynamics_zarr_path(
    dynamics_path: Path | str | list[Path | str],
) -> Path | str | None:
    """Return a single unified dynamics Zarr store path/URI, or None."""
    if isinstance(dynamics_path, list):
        return None
    return resolve_zarr_store(
        dynamics_path,
        TIMESERIES_ZARR_NAME,
        append_gcs_canonical=False,
        reject_sibling_dirs=True,
        missing_label='Dynamics',
    )


def _resolve_product_zarr_path(
    dynamics_path: Path | str | list[Path | str],
    product: str,
    *,
    allow_cloud: bool = True,
) -> Path | str | None:
    """Resolve a product Zarr store across one or more roots, or return None."""
    product_norm = _validate_product_name(product)
    local_matches: list[Path] = []
    cloud_candidates: list[str] = []
    for dp in _as_path_list(dynamics_path):
        if is_gcs_uri(dp):
            uri = normalize_gcs_uri(dp)
            cloud_candidates.append(f'{uri}/{product}/{TIMESERIES_ZARR_NAME}')
            continue
        p = Path(dp)
        if not p.exists():
            raise FileNotFoundError(f'Dynamics data path not found: {p}')
        resolved_root = p.resolve()
        candidate_dirs = [p / product]
        if p.is_dir():
            candidate_dirs.extend(
                sub
                for sub in sorted(p.iterdir())
                if sub.is_dir()
                and sub.name != product
                and normalize_product_key(sub.name) == product_norm
            )
        for prod_dir in candidate_dirs:
            found = _zarr_in_product_dir(prod_dir, resolved_root)
            if found is not None:
                local_matches.append(found)
                break
    if local_matches:
        resolved = local_matches[0]
        if len(local_matches) > 1:
            LOGGER.warning(
                "Product '%s' found in multiple local directories %s; using %s",
                product,
                [str(m) for m in local_matches],
                resolved,
            )
        LOGGER.info("Resolved product '%s' Zarr store to %s", product, resolved)
        return resolved
    if allow_cloud and cloud_candidates:
        resolved_uri = cloud_candidates[0]
        LOGGER.info(
            "Resolved product '%s' Zarr store to %s", product, resolved_uri
        )
        return resolved_uri
    return None


def _find_product_zarr_path(
    dynamics_path: Path | str | list[Path | str], product: str
) -> Path | str:
    """Resolve a product Zarr store or raise FileNotFoundError."""
    resolved = _resolve_product_zarr_path(dynamics_path, product)
    if resolved is not None:
        return resolved
    raise _missing_product_store_error(dynamics_path, product)


def _open_zarr_float32(store: str, *, consolidated: bool) -> xr.Dataset:
    """Open a Zarr store, cast numerics to float32, and keep close callback."""
    raw_ds = xr.open_zarr(
        store=store,
        chunks={},
        decode_timedelta=True,
        consolidated=consolidated,
    )
    try:
        ds = _cast_numeric_to_float32(raw_ds)
        if ds is not raw_ds:
            ds.set_close(_make_closer([raw_ds]))
        return ds
    except BaseException:
        _close_all([raw_ds])
        raise


@functools.lru_cache(maxsize=64)
def _open_cloud_zarr(uri: str) -> xr.Dataset:
    """Open and cache an immutable GCS Zarr store."""
    return _open_zarr_float32(uri, consolidated=True)


def _open_zarr(path: Path | str) -> xr.Dataset:
    """Open a Zarr store lazily, caching immutable cloud URIs only."""
    if is_gcs_uri(path):
        return _open_cloud_zarr(normalize_gcs_uri(path))
    # `chunks={}` keeps on-disk Zarr chunks (e.g. `basin=128` in
    # Caravan-MultiMet) so lazily loaded samples only read their own basin's
    # chunk. Local stores are opened fresh to avoid serving stale metadata.
    return _open_zarr_float32(str(path), consolidated=False)


_open_zarr.cache_clear = _open_cloud_zarr.cache_clear  # type: ignore[attr-defined]


def _get_products_and_bands_from_feature_strings(
    features: Iterable[str],
) -> dict[str, list[str]]:
    """Processes feature strings to create a dictionary of product to band(s).

    Parameters
    ----------
    features : Iterable[str]
        Feature names in the format '<product>_<band>'.

    Returns
    -------
    dict[str, list[str]]
        Keys are canonical product names and values are lists of features.
        Feature names are preserved.
    """
    product_bands: dict[str, list[str]] = {}
    for feature in features:
        product = product_name_from_feature(feature)
        existing = product_bands.setdefault(product, [])
        if feature not in existing:
            existing.append(feature)
    return product_bands


def _get_products_and_bands_from_features(
    features: dict[str, list[str]] | list[list[str]] | Iterable[str],
) -> dict[str, list[str]]:
    """Creates a mapping of canonical product names to feature bands.

    Parameters
    ----------
    features : dict[str, list[str]] | list[list[str]] | Iterable[str]
        Either:
        - A dictionary where keys are product names from the config and
          values are lists of features belonging to that product, or
        - A flat or nested iterable of feature names in the format
          '<product>_<band>'.

    Returns
    -------
    dict[str, list[str]]
        Dictionary mapping canonical product names to their associated
        feature bands.
    """
    if isinstance(features, dict):
        return _merge_product_bands(
            *(
                {canonical_product_name(product): bands}
                for product, bands in features.items()
            )
        )

    flat_features = flatten_feature_list(list(features))
    return _get_products_and_bands_from_feature_strings(flat_features)


class SampleIndexer:
    """Reorg columns to rows.

    Map sample index i [0, num_samples) to a dict that maps an int
    position for that sample in each dim.
    E.g. {1: {'basin': 2, 'date': 3}}

    This allows integer indexing into each coordinate dimension of
    the original dataset, while ONLY selecting valid samples. The full
    original dataset is retained (including not-valid samples) for
    sequence construction.
    """

    def __init__(self, aligned_indices: tuple[tuple[str, np.ndarray]]) -> None:
        self._aligned_indices = aligned_indices

    def __getitem__(self, item: int) -> dict[str, int]:
        return {dim: indexes[item] for dim, indexes in self._aligned_indices}

    def keys(self) -> Iterator[int]:
        return range(len(self))

    def values(self) -> Iterator[dict[str, int]]:
        return (self[i] for i in self.keys())

    def items(self) -> Iterator[tuple[int, dict[str, int]]]:
        return zip(self.keys(), self.values())

    def __len__(self) -> int:
        _, indexes = self._aligned_indices[0]
        return len(indexes)

    def get_column(self, dim: str):
        return next(v for (k, v) in self._aligned_indices if k == dim)


def _finest_chunks(ds: xr.Dataset, dim: str) -> tuple[int, ...] | None:
    """Return the finest multi-element chunking of ``dim`` across variables.

    Prefers multi-dimensional variables (e.g., ``(basin, date)`` or
    ``(basin, date, lead_time)`` timeseries) so that sharded 1D static
    attribute files do not artificially split contiguous timeseries stores, and
    never falls back to 1D static chunks when multi-dimensional variables exist
    (which would collapse per-basin NetCDF files into one mega-chunk).
    """
    dim_size = ds.sizes.get(dim, 0)
    has_multi_dim = False
    multi_dim_boundaries: set[int] = set()
    one_dim_boundaries: set[int] = set()
    for variable in ds.variables.values():
        if dim not in variable.dims:
            continue
        is_multi_dim = len(variable.dims) > 1
        if is_multi_dim:
            has_multi_dim = True
        if variable.chunks is None:
            continue
        dim_chunks = variable.chunksizes[dim]
        if not dim_chunks or (dim_size > 1 and max(dim_chunks) == 1):
            continue
        target = multi_dim_boundaries if is_multi_dim else one_dim_boundaries
        target.update(itertools.accumulate(dim_chunks))
    boundaries = multi_dim_boundaries if has_multi_dim else one_dim_boundaries
    if not boundaries:
        return None
    edges = np.array([0, *sorted(boundaries)])
    return tuple(int(size) for size in np.diff(edges))


def _align_timestamp_to_index(
    ts: pd.Timestamp, idx: pd.DatetimeIndex
) -> pd.Timestamp:
    """Match ``ts`` timezone and resolution unit to ``idx``."""
    if idx.tz is not None:
        ts = ts.tz_localize(idx.tz) if ts.tz is None else ts.tz_convert(idx.tz)
    elif ts.tz is not None:
        ts = ts.tz_localize(None)
    unit = getattr(idx, 'unit', None)
    return ts.as_unit(unit) if unit else ts


def _slice_dataset_to_date_bounds(
    ds: xr.Dataset, min_date: pd.Timestamp, max_date: pd.Timestamp
) -> xr.Dataset:
    """Lazily narrow ``ds`` along ``date`` to ``[min_date, max_date]``."""
    if (
        'date' not in ds.dims
        or 'date' not in ds.coords
        or ds.sizes['date'] == 0
    ):
        return ds
    idx = ds.indexes.get('date')
    if not isinstance(idx, pd.DatetimeIndex):
        return ds
    lo, hi = pd.Timestamp(min_date), pd.Timestamp(max_date)
    if pd.isna(lo) or pd.isna(hi):
        return ds
    lo = _align_timestamp_to_index(lo, idx)
    hi = _align_timestamp_to_index(hi, idx)
    n = len(idx)
    if lo > hi:
        indexer: slice | np.ndarray = slice(0, 0)
    elif not idx.hasnans and idx.is_monotonic_increasing:
        start = int(idx.searchsorted(lo, side='left'))
        stop = int(idx.searchsorted(hi, side='right'))
        indexer = slice(start, stop)
    elif not idx.hasnans and idx.is_monotonic_decreasing:
        rev = idx[::-1]
        r_start = int(rev.searchsorted(lo, side='left'))
        r_stop = int(rev.searchsorted(hi, side='right'))
        indexer = slice(n - r_stop, n - r_start)
    else:
        indexer = np.asarray((idx >= lo) & (idx <= hi), dtype=bool)
    if (
        isinstance(indexer, slice) and indexer == slice(0, n)
    ) or (isinstance(indexer, np.ndarray) and bool(indexer.all())):
        return ds
    return ds.isel(date=indexer)


def rechunk(ds: xr.Dataset) -> xr.Dataset:
    """Return ``ds`` with dask-backed variables and consistent chunks.

    Every variable is coerced to a dask array. The ``basin`` dimension keeps the
    finest chunking already present in ``ds`` (the on-disk Zarr chunks, e.g.
    ``basin=128`` in Caravan-MultiMet), so that a lazily loaded sample only
    reads the chunk of its own basin. All other dimensions are chunked with
    dask's ``'auto'`` heuristic, which would otherwise also merge all basins of
    a small dataset into a single chunk.
    """
    chunks: dict[Hashable, str | tuple[int, ...]] = dict.fromkeys(
        ds.dims, 'auto'
    )
    basin_chunks = _finest_chunks(ds, 'basin')
    if basin_chunks is not None:
        chunks['basin'] = basin_chunks
    return ds.chunk(chunks).unify_chunks()
