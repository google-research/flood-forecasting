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

import functools
import itertools
import logging
import math
import pickle
import subprocess
import sys
from collections.abc import Hashable, Iterable, Iterator
from pathlib import Path

import dask
import dask.array
import numpy as np
import pandas as pd
import torch
import xarray as xr
from dask.sizeof import sizeof
from torch.utils.data import Dataset

from googlehydrology.datasetzoo.caravan import (
    load_caravan_attributes,
    load_caravan_timeseries,
    load_caravan_timeseries_together,
)
from googlehydrology.datautils.netcdf import (
    NETCDF_SUFFIXES,
    find_product_netcdf_dir,
    has_netcdf_files,
    load_netcdf_timeseries,
)
from googlehydrology.datautils.scaler import Scaler
from googlehydrology.datautils.union_features import union_features
from googlehydrology.datautils.utils import load_basin_file
from googlehydrology.datautils.validate_samples import (
    GROUP_NAN_HANDLING_METHODS,
    normalize_nan_handling_method,
    validate_samples,
)
from googlehydrology.utils import memory
from googlehydrology.utils.config import Config
from googlehydrology.utils.configutils import (
    PRODUCT_ALIASES,
    feature_group_prefix,
    flatten_feature_list,
)
from googlehydrology.utils.configutils import (
    canonical_product_name as _canonical_product_name,
)
from googlehydrology.utils.configutils import (
    normalize_product_key as _normalize_product_key,
)
from googlehydrology.utils.configutils import (
    product_name_from_feature as _product_name_from_feature,
)
from googlehydrology.utils.errors import NoEvaluationDataError, NoTrainDataError
from googlehydrology.utils.tqdm import AutoRefreshTqdm as tqdm

LOGGER = logging.getLogger(__name__)


def _extract_dict_feature_groups(
    inputs: dict[str, list[str]],
    label: str,
) -> dict[str, list[str]]:
    """Validate and deduplicate dict-keyed feature groups."""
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
    return groups


def _extract_nested_list_groups(
    inputs: list[list[str]],
    label: str,
) -> dict[str, list[str]]:
    """Validate nested list feature groups and key by product prefix."""
    groups: dict[str, list[str]] = {}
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
    return groups


def _extract_feature_groups(
    inputs: list[str] | list[list[str]] | dict[str, list[str]] | None,
    label: str,
) -> tuple[bool, dict[str, list[str]]]:
    """Validate raw hindcast/forecast inputs and return named feature groups.

    Parameters
    ----------
    inputs : list[str] | list[list[str]] | dict[str, list[str]] | None
        Raw ``hindcast_inputs`` or ``forecast_inputs`` from ``Config``.
    label : str
        Config field name used in error messages.

    Returns
    -------
    tuple[bool, dict[str, list[str]]]
        ``(is_flat, groups)`` where ``groups`` preserves product group names
        matching ``group_features_list`` (dict keys for mappings, normalized
        prefixes for nested lists).

    Raises
    ------
    ValueError
        If any group is empty, malformed, unsupported, or collides on product
        prefix in a nested list.
    """
    if not inputs:
        return False, {}
    if isinstance(inputs, dict):
        return False, _extract_dict_feature_groups(inputs, label)
    if isinstance(inputs, list):
        if all(isinstance(item, str) for item in inputs):
            return True, {'_flat': list(dict.fromkeys(inputs))}
        if all(isinstance(item, list) for item in inputs):
            return False, _extract_nested_list_groups(inputs, label)
    raise ValueError(f'Unsupported {label} format: {inputs!r}')


# Data types for all keys in the sample dictionary.
NUMPY_VARS = ['date']
TENSOR_VARS = [
    'x_s',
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
        for indices in self.batch_sampler:
            # TODO(future): Implement getitems (batched getitem) to save memory
            # and runtime due to many independent dask graphs, especially in
            # lazy mode.
            # TODO(future): Consider using dask.Bag to stream results instead.
            # TODO(future): Consider saving mem in non lazy mode by streaming
            # batch samples to tensor conversion below etc.
            batch = tqdm(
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
        are computed and stored to the run directory. If one-hot encoding is used, the mapping for the one-hot encoding
        is created and also stored to disk. If False, the scaler must be calculated (`compute_scaler` must be True).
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
        # TODO (future) :: Remove all old forecast functionality from basedataset.
        self.lead_time = cfg.lead_time
        self._seq_length = cfg.seq_length
        self._predict_last_n = cfg.predict_last_n
        self._forecast_overlap = cfg.forecast_overlap
        self._allzero_samples_are_invalid = cfg.allzero_samples_are_invalid

        # Feature lists by type.
        self._static_features = cfg.static_attributes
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
        # TODO (future) :: Necessary for tester. Remove dependency if possible.
        self.frequencies = ['1D']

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
        LOGGER.debug('load data')
        self._dataset = self._load_data()
        memory.release()
        LOGGER.debug('validate all floats are float32')
        _assert_floats_are_float32(self._dataset)

        # Extract date ranges.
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

        # Split hindcast features to groups with/without lead_time in the dataset.
        # These lists will be used for efficient data selection during sampling.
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

        start_dates, end_dates = self._get_period_dates(cfg)
        self._sample_dates = self._union_ranges(start_dates, end_dates)
        # The convention in NH is that the period dates define the SAMPLE dates.
        # All hindcast (and forecast) seqences are extra. Therefore, when cropping
        # the dataset for sampling, we keep all the hindcast and forecast sequence
        # data on both sides of the period dates. This would be more memory efficient
        # in `_load_data()` but that approach adds complexity to the child classes.
        extended_start_dates = [
            start_date - pd.Timedelta(days=self._seq_length)
            for start_date in start_dates
        ]
        extended_end_dates = [
            end_date + pd.Timedelta(days=self.lead_time)
            for end_date in end_dates
        ]
        extended_dates = self._union_ranges(
            extended_start_dates, extended_end_dates
        )
        LOGGER.debug('reindex data')
        self._dataset = self._dataset.reindex(date=extended_dates).sel(
            date=extended_dates
        )

        # Timestep counters indicate the lead time of each forecast timestep.
        self._hindcast_counter = None
        self._forecast_counter = None
        if cfg.timestep_counter:
            self._hindcast_counter = np.full((self._seq_length,), 0)
            self._forecast_counter = self._lead_times
            if self._forecast_overlap:
                overlap_counter = np.full(
                    (self._forecast_overlap,), self._min_lead_time
                )
                self._forecast_counter = np.concatenate(
                    [overlap_counter, self._forecast_counter], 0
                )

        # Union features to extend certain data records.
        # Martin suggests doing this step prior to training models and then saving the unioned dataset locally.
        # If you do that, then remove this line.
        if self._union_mapping:
            LOGGER.debug('union features')
            self._dataset = union_features(self._dataset, self._union_mapping)

        # Scale the dataset AFTER cropping dates so that we do not calcualte scalers using test or eval data.
        LOGGER.debug('init scaler')
        self.scaler = Scaler(
            scaler_dir=(cfg.base_run_dir if cfg.is_finetuning else cfg.run_dir),
            calculate_scaler=compute_scaler,
            custom_normalization=cfg.custom_normalization,
            dataset=(self._dataset if compute_scaler else None),
        )

        # Note: dep chain to avoid multi passes on all data (lazy mode)
        # scaler computed  1>  scale dataset  2>  create valid masks
        # 1>  else sampling from dataset needs re-scaling on everything,
        # 2>  else calcuation wouldn't be equivalent to as originally done.
        # TODO(future): Invariant 2> may be unneeded.
        # Note: keep materialized `self.scaler.scaler` as also trainer uses it.
        # Note: in non-lazy_mode, dataset is scaled with the non-materialized
        #       scaler, computing scaler needs going over all data, and
        #       computing indices needs going over all data (scaled) - so -
        #       those 3 are computed together.

        LOGGER.debug('compute scaler')
        (self.scaler.scaler,) = dask.compute(self.scaler.scaler)
        memory.release()

        LOGGER.debug('scaler check zero scale')
        self.scaler.check_zero_scale()
        if compute_scaler:
            LOGGER.debug('scaler save')
            self.scaler.save()

        LOGGER.debug('scale data')
        self._dataset = self.scaler.scale(self._dataset)

        if not cfg.lazy_load:
            LOGGER.debug('[eager load] compute dataset')
            (self._dataset,) = dask.compute(self._dataset)
            memory.release()
        else:
            LOGGER.debug('[lazy load] not computing dataset')

        LOGGER.debug('create valid sample mask and indices plan')
        valid_sample_mask, indices = self._create_valid_sample_mask()
        LOGGER.debug('compute indices')
        (indices,) = dask.compute(indices)
        memory.release()

        LOGGER.debug(f'Dataset size: {sizeof(self._dataset) / 1024**2} MB')
        LOGGER.debug(f'Dataset on disk: {self._dataset.nbytes / 1024**2} MB')
        LOGGER.debug(f'Sample index size: {sizeof(indices) / 1024**2} MB')

        # Create sample index lookup table for `__getitem__`.
        LOGGER.debug('create sample index')
        self._create_sample_index(valid_sample_mask, indices)

        # Compute stats for NSE-based loss functions.
        # TODO (future) :: Find a better way to decide whether to calculate these. At least keep a list of
        # losses that require them somewhere like `training.__init__.py`. Perhaps simply always calculate.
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

        self._data_cache: dict[str, xr.DataArray] = {}

        LOGGER.debug('forecast dataset init complete (%s)', self._period)

    def _configure_feature_groups(self, cfg: Config) -> None:
        """Validate NaN-handling configuration and build per-product groups."""
        self._nan_handling_method = cfg.nan_handling_method
        method = normalize_nan_handling_method(self._nan_handling_method)
        hindcast_is_flat, self._hindcast_groups = _extract_feature_groups(
            cfg.hindcast_inputs, 'hindcast_inputs'
        )
        forecast_is_flat, self._forecast_groups = _extract_feature_groups(
            cfg.forecast_inputs, 'forecast_inputs'
        )
        if (
            hindcast_is_flat or forecast_is_flat
        ) and method in GROUP_NAN_HANDLING_METHODS:
            raise ValueError(
                'Feature groups are required for '
                f'{self._nan_handling_method} NaN-handling.'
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
        if self._per_basin_target_stds is not None:
            sample['per_basin_target_stds'] = self._extract_per_basin_stds(
                sample_index
            )
        if self._hindcast_counter is not None:
            sample['x_d_hindcast']['hindcast_counter'] = np.expand_dims(
                self._hindcast_counter, -1
            )
        if self._forecast_counter is not None:
            sample['x_d_forecast']['forecast_counter'] = np.expand_dims(
                self._forecast_counter, -1
            )

        # Rename the hindcast data key if we are not doing forecasting.
        if not self._forecast_features:
            sample['x_d'] = sample.pop('x_d_hindcast')
            _ = sample.pop('x_d_forecast')

        # Can't use strings. Torch does not support it in tensors.
        basin_index = sample_index['basin']
        # Use signed type: -1 handles limits, e.g. 128 > -128 > -129 > int16.
        min_dtype = np.min_scalar_type(-int(basin_index)  - 1)
        sample['basin_index'] = np.array(basin_index , dtype=min_dtype)

        return sample

    def _calc_date_range(
        self, sample_index: dict[str, int], *, lead: bool = False
    ) -> range:
        date = sample_index['date']
        duration = self._seq_length - 1
        if not lead and not self._lead_times:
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
        return np.stack([features[e] for e in self._static_features], axis=-1)

    def _extract_hindcasts(
        self, sample_index: dict[str, int]
    ) -> dict[str, np.ndarray]:
        # In Caravan-MultiMet the first lead time (1 day) of a forecast issued
        # on date D covers [D 00:00, D+1 00:00]. The completed hindcast days
        # before D 00:00 are therefore [D - seq_length, ..., D - 1] when
        # forecasting (_min_lead_time = 1), and [D - seq_length + 1, ..., D]
        # when hindcast-only (_min_lead_time = 0).
        hindcast_end = sample_index['date'] + 1 - self._min_lead_time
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
        # TODO (future) :: This adds a dimension to many features, as required by some models.
        # There is no need for this except that it is how basedataset works, and everything else expects
        # the trailing dim. Remove this dependency in the future.

    def _extract_forecasts(
        self, sample_index: dict[str, int]
    ) -> dict[str, np.ndarray]:
        features = self._extract_dataset(
            self._dataset, self._forecast_features, sample_index
        )
        if self._forecast_overlap is not None and self._forecast_overlap > 0:
            dim_indexes = sample_index.copy()
            dim_indexes['date'] = range(
                dim_indexes['date']
                + 1
                - self._min_lead_time
                - self._forecast_overlap,
                dim_indexes['date'] + 1 - self._min_lead_time,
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
        # TODO (future) :: This adds a dimension to many features, as required by some models.
        # There is no need for this except that it is how basedataset works, and everything else expects
        # the trailing dim. Remove this dependency in the future.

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
        # TODO (future) :: This adds a dimension to many features, as required by some models.
        # There is no need for this except that it is how basedataset works, and everything else expects
        # the trailing dim. Remove this dependency in the future.

    def _get_period_dates(
        self, cfg: Config
    ) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
        if self._period == 'train':
            start_dates, end_dates = cfg.train_start_date, cfg.train_end_date
        elif self._period == 'test':
            start_dates, end_dates = cfg.test_start_date, cfg.test_end_date
        elif self._period == 'validation':
            start_dates, end_dates = (
                cfg.validation_start_date,
                cfg.validation_end_date,
            )
        else:
            raise ValueError(f'Unknown period {self._period}')
        if len(start_dates) != len(end_dates):
            raise ValueError(
                f'Start and end date lists for period {self._period} must have the same length.'
            )
        if any(start >= end for start, end in zip(start_dates, end_dates)):
            raise ValueError(
                f'Start dates {start_dates} are before matched end dates {end_dates}.'
            )
        return start_dates, end_dates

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
            static_features=self._static_features,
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

        LOGGER.debug('merge')
        ds = xr.merge(datasets, join='outer')

        LOGGER.debug('rechunk')
        ds = rechunk(ds)

        return ds

    def _load_netcdf_dynamics(
        self,
        data_dir: Path | str,
        features: list[str],
        *,
        require_lead_time: bool = False,
    ) -> xr.Dataset:
        ds = load_netcdf_timeseries(
            data_dir=data_dir,
            basins=self._basins,
            features=features,
            require_lead_time=require_lead_time,
        )
        if require_lead_time or 'lead_time' in ds.dims:
            ds = ds.sel(lead_time=self._lead_time_slice())
        return ds

    def _hindcast_product_bands(self) -> dict[str, list[str]]:
        product_bands = _get_products_and_bands_from_features(
            self._hindcast_inputs
        )
        if self._union_mapping:
            union_product_bands = _get_products_and_bands_from_feature_strings(
                self._union_mapping.values()
            )
            for product, bands in union_product_bands.items():
                existing_bands = product_bands.setdefault(product, [])
                for band in bands:
                    if band not in existing_bands:
                        existing_bands.append(band)
        return product_bands

    def _load_hindcast_features(self) -> list[xr.Dataset]:
        """Load Caravan-Multimet data for hindcast features.

        Returns
        -------
        xr.Dataset
            Dataset containing the loaded features with dimensions (date, basin).
        """
        dyn_path = Path(self._dynamics_data_path)
        if dyn_path.is_file() and dyn_path.suffix.lower() in NETCDF_SUFFIXES:
            raise ValueError(
                f'Expected a directory containing NetCDF files, got file: '
                f'{dyn_path}. Pass its parent directory instead.'
            )
        product_bands = self._hindcast_product_bands()
        if (
            _find_single_dynamics_zarr_path(self._dynamics_data_path) is None
            and not _has_any_product_dynamics(
                self._dynamics_data_path, product_bands
            )
            and has_netcdf_files(self._dynamics_data_path)
        ):
            features = list(
                dict.fromkeys(
                    [
                        *self._hindcast_features,
                        *(self._union_mapping or {}).values(),
                    ]
                )
            )
            return [
                self._load_netcdf_dynamics(self._dynamics_data_path, features)
            ]
        return self._load_hindcast_as_zarr()

    def _load_hindcast_as_zarr(self) -> list[xr.Dataset]:
        """Load Caravan-Multimet data for hindcast features.

        Returns
        -------
        list[xr.Dataset]
            Datasets containing the loaded hindcast features.
        """
        # Prepare hindcast features to load, including the masks of union_mapping.
        # dict.fromkeys (rather than a set) dedups while preserving insertion
        # order, so the resulting `data_vars` order is stable across processes.
        features = list(
            dict.fromkeys(
                [*self._hindcast_features, *(self._union_mapping or {}).values()]
            )
        )

        # Check if single unified dynamics zarr store contains the features
        single_store_path = _find_single_dynamics_zarr_path(
            self._dynamics_data_path
        )
        if single_store_path is not None:
            ds = _open_zarr(single_store_path)
            if any(f in ds.data_vars for f in features):
                missing = sorted(set(features) - set(ds.data_vars))
                if missing:
                    raise ValueError(
                        f'Requested hindcast features {missing} not found in '
                        f'{single_store_path}.'
                    )
                if 'lead_time' in ds:
                    ds = ds.sel(
                        basin=self._basins, lead_time=self._lead_time_slice()
                    )
                else:
                    ds = ds.sel(basin=self._basins)
                return [ds[features]]

        # Separate products and bands for each product from the configured
        # hindcast inputs (plus fallback variables used by union_mapping).
        product_bands = self._hindcast_product_bands()

        # Initialize storage for product/band datasets to concatenate.
        product_dss = []

        # Load data for the selected products, bands, and basins.
        for product, bands in product_bands.items():
            product_path = _find_product_zarr_path(
                self._dynamics_data_path, product
            )
            if not _is_zarr_store(product_path):
                product_nc_dir = find_product_netcdf_dir(
                    self._dynamics_data_path, product
                )
                if product_nc_dir is not None:
                    LOGGER.info(
                        "Loading hindcast product '%s' from NetCDF: %s",
                        product,
                        bands,
                    )
                    product_dss.append(
                        self._load_netcdf_dynamics(product_nc_dir, bands)
                    )
                    continue
            LOGGER.info(
                "Loading hindcast product '%s' with bands %s", product, bands
            )
            product_ds = _open_zarr(product_path)

            missing = sorted(set(bands) - set(product_ds.data_vars))
            if missing:
                raise ValueError(
                    f"Requested features {missing} not found in product "
                    f"'{product}'. Available variables: "
                    f"{list(product_ds.data_vars)}"
                )

            if 'lead_time' in product_ds:
                # The same product may be used both for forecast and hindcast
                # features. For hindcast, we load it with the full lead_time
                # similar to forecast, and filter minimal lead_time in sampling.
                product_ds = product_ds.sel(
                    basin=self._basins, lead_time=self._lead_time_slice()
                )
            else:
                product_ds = product_ds.sel(basin=self._basins)

            product_ds = product_ds[bands]
            product_dss.append(product_ds)

        return product_dss

    def _load_forecast_features(self) -> list[xr.Dataset]:
        """Load Caravan-Multimet data for forecast features.

        Returns
        -------
        xr.Dataset
            Dataset containing the loaded features with dimensions (date, lead_time, basin).
        """
        if not self._forecast_features:
            return []
        dyn_path = Path(self._dynamics_data_path)
        if dyn_path.is_file() and dyn_path.suffix.lower() in NETCDF_SUFFIXES:
            raise ValueError(
                f'Expected a directory containing NetCDF files, got file: '
                f'{dyn_path}. Pass its parent directory instead.'
            )
        product_bands = _get_products_and_bands_from_features(
            self._forecast_inputs
        )
        if (
            _find_single_dynamics_zarr_path(self._dynamics_data_path) is None
            and not _has_any_product_dynamics(
                self._dynamics_data_path, product_bands
            )
            and has_netcdf_files(self._dynamics_data_path)
        ):
            return [
                self._load_netcdf_dynamics(
                    self._dynamics_data_path,
                    self._forecast_features,
                    require_lead_time=True,
                )
            ]
        return self._load_forecast_as_zarr()

    def _load_forecast_as_zarr(self) -> list[xr.Dataset]:
        """Load Caravan-Multimet data for forecast features.

        Returns
        -------
        xr.Dataset
            Dataset containing loaded features with dimensions
            (date, lead_time, basin).
        """
        # Check if single unified dynamics zarr store contains the forecast features
        single_store_path = _find_single_dynamics_zarr_path(
            self._dynamics_data_path
        )
        if single_store_path is not None:
            ds = _open_zarr(single_store_path)
            if any(f in ds.data_vars for f in self._forecast_features):
                missing = sorted(
                    set(self._forecast_features) - set(ds.data_vars)
                )
                if missing:
                    raise ValueError(
                        f'Requested forecast features {missing} not found in '
                        f'{single_store_path}.'
                    )
                if 'lead_time' not in ds:
                    raise ValueError(
                        f'Lead times do not exist in forecast dataset at '
                        f'{single_store_path}.'
                    )
                ds = ds.sel(
                    basin=self._basins, lead_time=self._lead_time_slice()
                )
                return [ds[self._forecast_features]]

        # Separate products and bands for each product from configured inputs.
        product_bands = _get_products_and_bands_from_features(
            self._forecast_inputs
        )

        # Initialize storage for product/band datasets to concatenate.
        product_dss = []

        # Load data for the selected products, bands, and basins.
        for product, bands in product_bands.items():
            product_path = _find_product_zarr_path(
                self._dynamics_data_path, product
            )
            if not _is_zarr_store(product_path):
                product_nc_dir = find_product_netcdf_dir(
                    self._dynamics_data_path, product
                )
                if product_nc_dir is not None:
                    LOGGER.info(
                        "Loading forecast product '%s' from NetCDF: %s",
                        product,
                        bands,
                    )
                    product_dss.append(
                        self._load_netcdf_dynamics(
                            product_nc_dir,
                            bands,
                            require_lead_time=True,
                        )
                    )
                    continue
            LOGGER.info(
                "Loading forecast product '%s' with bands %s", product, bands
            )
            product_ds = _open_zarr(product_path)

            missing = sorted(set(bands) - set(product_ds.data_vars))
            if missing:
                raise ValueError(
                    f"Requested features {missing} not found in product "
                    f"'{product}'. Available variables: "
                    f"{list(product_ds.data_vars)}"
                )

            # If this is a forecast product, extract only leadtime 0.
            if 'lead_time' not in product_ds:
                raise ValueError(
                    f'Lead times do not exist for forecast product ({product}).'
                )

            product_ds = product_ds.sel(
                basin=self._basins, lead_time=self._lead_time_slice()
            )[bands]
            product_dss.append(product_ds)

        return product_dss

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
            features=self._static_features,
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
            dict[str, torch.Tensor | np.ndarray, dict[str, torch.Tensor]]
        ],
    ) -> dict[str, torch.Tensor | np.ndarray, dict[str, torch.Tensor]]:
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
            elif feature.startswith('x_d'):
                # Dynamics are stored as dictionaries with feature names as keys.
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


def _is_zarr_store(path: Path) -> bool:
    normalized = str(path).replace('\\', '/')
    if normalized.startswith(('gs://', 'gs:/')):
        return True
    if not path.exists():
        return False
    return (
        path.suffix == '.zarr'
        or (path / '.zgroup').exists()
        or (path / 'zarr.json').exists()
        or (path / '.zmetadata').exists()
    )


def _has_any_product_dynamics(
    dynamics_path: Path | str, products: Iterable[str]
) -> bool:
    """Return True if any configured product has a Zarr or NetCDF subdir."""
    for product in products:
        if _is_zarr_store(_find_product_zarr_path(dynamics_path, product)):
            return True
        if find_product_netcdf_dir(dynamics_path, product) is not None:
            return True
    return False


def _find_single_dynamics_zarr_path(dynamics_path: Path | str) -> Path | None:
    path_str = str(dynamics_path).replace('\\', '/')
    if path_str.startswith(('gs://', 'gs:/')):
        if path_str.endswith('.zarr'):
            return Path(path_str)
        return None

    p = Path(dynamics_path)
    is_zarr = (
        p.suffix == '.zarr'
        or (p / '.zgroup').exists()
        or (p / 'zarr.json').exists()
        or (p / '.zmetadata').exists()
    )
    if is_zarr:
        return p
    has_timeseries = (p / 'timeseries.zarr').exists()
    has_other_dirs = any(
        sub.is_dir() for sub in p.glob('*') if sub.name != 'timeseries.zarr'
    )
    if has_timeseries and not has_other_dirs:
        return p / 'timeseries.zarr'
    return None


def _find_product_zarr_path(dynamics_path: Path | str, product: str) -> Path:
    path_str = str(dynamics_path).replace('\\', '/')
    if path_str.startswith(('gs://', 'gs:/')):
        return Path(f"{path_str.rstrip('/')}/{product}/timeseries.zarr")

    p = Path(dynamics_path)
    product_path = p / product / 'timeseries.zarr'
    if product_path.exists():
        return product_path
    if (p / product).exists() and (
        (p / product).suffix == '.zarr'
        or (p / product / '.zgroup').exists()
        or (p / product / 'zarr.json').exists()
        or (p / product / '.zmetadata').exists()
    ):
        return p / product
    # Try case- and separator-insensitive matching
    if p.is_dir():
        product_norm = _normalize_product_key(product)
        for sub in sorted(p.glob('*')):
            if (
                sub.is_dir()
                and _normalize_product_key(sub.name) == product_norm
            ):
                if (sub / 'timeseries.zarr').exists():
                    return sub / 'timeseries.zarr'
                return sub
    return product_path


@functools.cache
def _open_zarr(path: Path) -> xr.Dataset:
    str_path = str(path)
    if str_path.startswith('gs:') or str_path.startswith('gs/'):
        store = path.as_posix().replace('gs:/', 'gs://')
    else:
        store = str_path
    is_cloud = str_path.startswith(('gs:', 'gs/'))
    return xr.open_zarr(
        store=store,
        chunks='auto',
        decode_timedelta=True,
        consolidated=True if is_cloud else False,
    )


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
        product = _product_name_from_feature(feature)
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
        product_bands: dict[str, list[str]] = {}
        for product, bands in features.items():
            canonical = _canonical_product_name(product)
            existing = product_bands.setdefault(canonical, [])
            for band in bands:
                if band not in existing:
                    existing.append(band)
        return product_bands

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

def rechunk(ds: xr.Dataset | xr.DataTree) -> xr.Dataset:
    return ds.chunk('auto').unify_chunks()
