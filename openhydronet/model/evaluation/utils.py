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

"""Helpers for tabulating evaluation results and batching samples by basin."""

import itertools
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from torch.utils.data import BatchSampler, SequentialSampler

from openhydronet.model.datasetzoo.multimet import SampleIndexer
from openhydronet.model.evaluation.metrics import resolve_metric_names


def normalize_metrics_spec(
    metrics: str | Iterable[str] | Mapping[str, str | Iterable[str]],
    targets: Iterable[str],
    *,
    allow_empty_mapping: bool = False,
) -> list[str] | dict[str, list[str]]:
    """Validate and canonicalize a metric spec (list or per-target mapping)."""
    if isinstance(metrics, Mapping):
        if not metrics and allow_empty_mapping:
            return {}
        resolved: dict[str, list[str]] = {}
        missing_targets: list[str] = []
        for target in targets:
            if target not in metrics:
                missing_targets.append(target)
            else:
                resolved[target] = resolve_metric_names(metrics[target])
        if missing_targets:
            raise KeyError(
                'Metrics mapping is missing target variable(s): '
                f'{missing_targets}'
            )
        return resolved
    return resolve_metric_names(metrics)


def metrics_to_dataframe(
    results: dict,
    metrics: str | Iterable[str] | Mapping[str, str | Iterable[str]],
    targets: Iterable[str],
) -> pd.DataFrame:
    """Extract metric values from results and convert to a pandas DataFrame.

    Parameters
    ----------
    results : dict
        Per-basin evaluation results dictionary mapping basin ID to metric
        values (and optionally an ``'xr'`` Dataset).
    metrics : str | Iterable[str] | Mapping[str, str | Iterable[str]]
        Metric name (e.g. ``'NSE'`` or ``'all'``) or iterable of metric names,
        applied to every target, or a mapping from target to such a spec, in
        which case each target only gets the metrics listed for it. Metric names
        are validated, matched case-insensitively, and normalized to their
        canonical names.
    targets : Iterable[str]
        Iterable of target variable names.

    Returns
    -------
    A basin indexed DataFrame with one column per metric (including per-step
    metric columns such as ``NSE_lead1`` or ``NSE_hindcast`` when present).

    Raises
    ------
    TypeError
        If ``metrics``, or a value in a mapping, is not a metric name string
        or iterable of metric names.
    RuntimeError
        If any requested metric name is unknown.
    KeyError
        If ``metrics`` is a mapping without an entry for one of ``targets``.
    """
    targets_list = list(targets)
    normalized = normalize_metrics_spec(metrics, targets_list)
    if isinstance(normalized, dict):
        pairs = [
            (target, metric)
            for target in targets_list
            for metric in normalized[target]
        ]
    else:
        pairs = list(itertools.product(targets_list, normalized))
    requested_keys = [
        f'{target}_{metric}' if len(targets_list) > 1 else metric
        for target, metric in pairs
    ]
    requested_prefixes = tuple(f'{key}_' for key in requested_keys)
    requested_set = set(requested_keys)
    extra_keys = list(
        dict.fromkeys(
            k
            for basin_data in results.values()
            for k in basin_data
            if k != 'xr'
            and k not in requested_set
            and k.startswith(requested_prefixes)
        )
    )
    all_keys = requested_keys + extra_keys
    rows = {
        basin: {k: basin_data.get(k, np.nan) for k in all_keys}
        for basin, basin_data in results.items()
    }
    df = pd.DataFrame.from_dict(rows, orient='index')
    df.index.name = 'basin'

    return df


class BasinBatchSampler(BatchSampler):
    """Groups samples by basin.

    Maps every basin to samples for it, and on iterations chunks them by batch size.
    """

    def __init__(
        self,
        sample_index: SampleIndexer,
        batch_size: int,
        basins_indexes: np.typing.NDArray[np.integer] | None = None,
    ):
        super().__init__(
            SequentialSampler(range(len(sample_index))),
            batch_size,
            drop_last=False,
        )
        self._batch_size = batch_size

        col = sample_index.get_column('basin')

        # Binary search the already sorted indexes
        if basins_indexes is not None and len(basins_indexes):
            starts = np.searchsorted(col, basins_indexes, side='left')
            ends = np.searchsorted(col, basins_indexes, side='right')
            self._starts, self._counts = starts, ends - starts
        elif basins_indexes is not None:
            # Explicit empty basin selection yields zero batches.
            self._starts = np.array([], dtype=np.intp)
            self._counts = np.array([], dtype=np.intp)
        else:  # Find boundary changes eg for all [0,0,0,1,2,2,2,2,3,3]
            changes = np.flatnonzero(col[:-1] != col[1:]) + 1
            bounds = np.concatenate(([0], changes, [len(col)]))
            # Starts are bounds' left edges eg [0,3,4,8](,10)
            # Counts are ends - starts ie the distance (diff) eg [3,1,4,2]
            self._starts, self._counts = bounds[:-1], np.diff(bounds)
        # Array lengths are in terms of num basins eg len changes, len starts,
        # etc. Or bool masks that are 1 byte instead of 8 bytes (64 bit) so
        # the col's compare size is 1/8 of col.

        fulls, remainders = np.divmod(self._counts, batch_size)
        self._num_batches = int(fulls.sum() + np.count_nonzero(remainders))


    def __iter__(self):
        for start, count in zip(self._starts, self._counts, strict=True):
            end = start + count
            yield from itertools.batched(range(start, end), self._batch_size)

    def __len__(self):
        return self._num_batches


def get_samples_indexes(values: list[str], *, samples: list[str]):
    """Returns indexes of elements from samples that are in values."""
    return np.flatnonzero(np.isin(values, samples))
