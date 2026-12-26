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

import random
import shutil
from collections.abc import Callable, Mapping, Sequence
from math import ceil
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import get_type_hints
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
import zarr
from torch.utils.data import Dataset

from openhydronet.model.datasetzoo.multimet import Multimet, SampleIndexer
from openhydronet.model.evaluation import get_tester
from openhydronet.model.evaluation import metrics as eval_metrics
from openhydronet.model.evaluation.tester import BaseTester, RegressionTester
from openhydronet.model.evaluation.utils import (
    BasinBatchSampler,
    metrics_to_dataframe,
)
from openhydronet.model.training.basetrainer import BaseTrainer
from openhydronet.model.utils.config import Config, TesterSamplesReduction


@pytest.fixture
def fixture():
    sample_index = SampleIndexer(  # sample index -> basin metadata
        (
            (
                'basin',
                np.array(
                    [
                        # basin 101: 7 samples, 3 batches
                        *[101, 101, 101, 101, 101, 101, 101],
                        # basin 102: 6 samples, 2 batches
                        *[102, 102, 102, 102, 102, 102],
                        # basin 103: 2 samples, 1 batch
                        *[103, 103],
                    ]
                ),
            ),
            (
                'date',
                np.array(
                    [
                        # basin 101: 7 samples, 3 batches
                        *[1, 2, 3, 4, 5, 6, 7],
                        # basin 102: 6 samples, 2 batches
                        *[1, 2, 3, 4, 5, 6],
                        # basin 103: 2 samples, 1 batch
                        *[1, 2],
                    ]
                ),
            ),
        )
    )

    expected_groups = {  # basin id -> expected sample indexes
        101: [0, 1, 2, 3, 4, 5, 6],
        102: [7, 8, 9, 10, 11, 12],
        103: [13, 14],
    }

    return {
        'sample_index': sample_index,
        'expected_groups': expected_groups,
        'total_basins': 3,
        'total_samples': 15,
    }


def test_init_groups_basins(fixture):
    """Test grouping all sample indices by their basin id."""
    sampler = BasinBatchSampler(
        fixture['sample_index'], batch_size=3, basins_indexes=None
    )

    indices = np.concatenate(list(sampler))

    groups = fixture['expected_groups']
    expected_indices = groups[101] + groups[102] + groups[103]
    np.testing.assert_array_equal(indices, expected_indices)


def test_init_groups_basins_subset(fixture):
    """Test grouping all sample indices by their basin id."""
    sampler = BasinBatchSampler(
        fixture['sample_index'],
        batch_size=3,
        basins_indexes=np.array([102, 103]),
    )

    indices = np.concatenate(list(sampler))

    groups = fixture['expected_groups']
    expected_indices = groups[102] + groups[103]
    np.testing.assert_array_equal(indices, expected_indices)


def test_num_batches(fixture):
    """Test _num_batches is total num batches for an epoc (accounting for partial batch)."""
    sampler = BasinBatchSampler(
        fixture['sample_index'], batch_size=3, basins_indexes=None
    )

    expected_num_batches = ceil(7 / 3) + ceil(6 / 3) + ceil(2 / 3)

    assert sampler._num_batches == expected_num_batches


def test_len_returns_num_batches(fixture):
    """Test __len__ returns total num batches for an epoc (accounting for partial batch)."""
    sampler = BasinBatchSampler(
        fixture['sample_index'], batch_size=3, basins_indexes=None
    )

    expected_num_batches = ceil(7 / 3) + ceil(6 / 3) + ceil(2 / 3)

    assert len(sampler) == expected_num_batches


def test_iter_yields_all_samples_once(fixture):
    """Test iterating results in all sample indices once per epoc."""
    sampler = BasinBatchSampler(
        fixture['sample_index'], batch_size=3, basins_indexes=None
    )

    indices = {i for batch in sampler for i in batch}

    assert indices == set(fixture['sample_index'].keys())


def test_one_basin_per_batch(fixture):
    """Test every batch contains samples belonging to only one basin."""
    sampler = BasinBatchSampler(
        fixture['sample_index'], batch_size=3, basins_indexes=None
    )

    basinss = [
        {fixture['sample_index'][i]['basin'] for i in batch}
        for batch in sampler
    ]
    assert all(len(basins) == 1 for basins in basinss)


def test_sampler_with_single_basin(fixture):
    """Test that the sampler works with one basin."""
    sample_index = SampleIndexer(
        (
            ('basin', np.array([101, 101, 101, 101, 101, 101, 101])),
            ('date', np.array([1, 2, 3, 4, 5, 6, 7])),
        ),
    )
    sampler = BasinBatchSampler(
        sample_index, batch_size=3, basins_indexes=None
    )

    indices = {idx for batch in sampler for idx in batch}

    assert len(sampler) == ceil(7 / 3)
    assert indices == set(sample_index.keys())


def test_sampler_with_batch_size_larger_than_samples():
    """Test behavior when a basin has fewer samples than the batch size."""
    sample_index = SampleIndexer((('basin', np.array([201, 201])),))
    sampler = BasinBatchSampler(
        sample_index, batch_size=5, basins_indexes=None
    )
    batches = list(sampler)

    assert len(sampler) == 1
    assert len(batches) == 1
    assert batches[0] == (0, 1)


def test_empty_basins_indexes_yields_zero_batches(fixture):
    """Test behavior when basins_indexes is empty, yielding 0 batches."""
    sampler = BasinBatchSampler(
        fixture['sample_index'],
        batch_size=3,
        basins_indexes=np.array([], dtype=int),
    )
    assert len(sampler) == 0
    assert list(sampler) == []


def test_evaluate_synchronizes_configured_cuda_device():
    """_evaluate must synchronize `self.device`, not only the default GPU."""
    tester = object.__new__(RegressionTester)
    tester.device = torch.device('cuda:2')
    tester.cfg = MagicMock(
        predict_last_n=2,
        hot_start_path=None,
        save_state=False,
    )
    tester.period = 'test'
    tester.loss_obj = lambda preds, data: (
        torch.tensor(0.25),
        {'loss': torch.tensor(0.25)},
    )

    class _FakeDataset:
        _basins = ['basin_A']

    batch = {
        'basin_index': torch.tensor([0, 0]),
        'date': np.array(
            [
                ['2020-01-01', '2020-01-02'],
                ['2020-01-02', '2020-01-03'],
            ],
            dtype='datetime64[D]',
        ),
        'x_d': {'f1': torch.ones((2, 2, 1))},
        'y': torch.full((2, 2, 1), 3.0),
    }

    class _FakeLoader:
        dataset = _FakeDataset()

        def __iter__(self):
            return iter([batch])

    model = MagicMock()
    model.pre_model_hook.side_effect = lambda d, is_train: d
    model.return_value = {'y_hat': torch.full((2, 2, 1), 4.0)}

    with (
        patch.object(torch.Tensor, 'to', lambda self, *a, **kw: self),
        patch('openhydronet.model.evaluation.tester.autocast'),
        patch('torch.cuda.synchronize') as mock_sync,
    ):
        results = list(
            tester._evaluate(
                model=model,
                loader=_FakeLoader(),
                basins=['basin_A'],
            )
        )

    mock_sync.assert_called_once_with(torch.device('cuda:2'))
    assert len(results) == 1
    assert results[0]['basin'] == 'basin_A'
    torch.testing.assert_close(
        results[0]['preds'], torch.full((2, 2, 1), 4.0)
    )
    torch.testing.assert_close(
        results[0]['obs'], torch.full((2, 2, 1), 3.0)
    )


class _IdentityScaler:
    """No-op scaler for synthetic RegressionTester evaluation tests."""

    def unscale(self, dataset: xr.Dataset) -> xr.Dataset:
        """Return the dataset unchanged."""
        return dataset


class _SyntheticEvalDataset(Dataset):
    """Minimal Dataset compatible with RegressionTester and Multimet."""

    collate_fn = staticmethod(Multimet.collate_fn)

    def __init__(self, obs_by_basin: dict[str, np.ndarray]) -> None:
        self._basins = list(obs_by_basin)
        self.lead_time = 0
        self.scaler = _IdentityScaler()
        self._samples: list[dict[str, object]] = []

        basin_ids: list[int] = []
        date_ids: list[int] = []
        start_date = np.datetime64('2020-01-01', 'D')
        for basin_idx, basin in enumerate(self._basins):
            obs = np.asarray(obs_by_basin[basin], dtype=np.float32)
            for step, obs_val in enumerate(obs):
                basin_ids.append(basin_idx)
                date_ids.append(step)
                pair_dates = np.array(
                    [
                        start_date + np.timedelta64(step, 'D'),
                        start_date + np.timedelta64(step + 1, 'D'),
                    ],
                    dtype='datetime64[D]',
                )
                target = np.full((2, 1), obs_val, dtype=np.float32)
                self._samples.append(
                    {
                        'basin_index': np.array(basin_idx, dtype=np.int64),
                        'date': pair_dates,
                        'x_d': {'precip': np.ones((2, 1), dtype=np.float32)},
                        'y': target,
                    }
                )

        self._sample_index = SampleIndexer(
            (
                ('basin', np.array(basin_ids, dtype=np.int64)),
                ('date', np.array(date_ids, dtype=np.int64)),
            )
        )

    def __len__(self) -> int:
        """Return total number of synthetic samples."""
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        """Return a single synthetic sample."""
        return self._samples[idx]


class _AffineEvalModel(torch.nn.Module):
    """Deterministic model returning `scale * y + offset` or all-NaN outputs."""

    def __init__(
        self,
        *,
        scale: float = 0.9,
        offset: float = 0.3,
        all_nan: bool = False,
    ) -> None:
        super().__init__()
        self._scale = scale
        self._offset = offset
        self._all_nan = all_nan

    def reset_state(self) -> None:
        """No-op state reset matching BaseModel interface."""

    def pre_model_hook(
        self, data: dict[str, object], *, is_train: bool = False
    ) -> dict[str, object]:
        """Pass batch data through unchanged."""
        del is_train
        return data

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return deterministic predictions with the same shape as `y`."""
        y = data['y']
        if self._all_nan:
            return {'y_hat': torch.full_like(y, float('nan'))}
        return {'y_hat': y * self._scale + self._offset}


class _RecordingLogger:
    """Minimal experiment logger capturing step-level metric dicts."""

    def __init__(self) -> None:
        self.steps: list[dict[str, object]] = []

    def log_step(self, **kwargs: object) -> None:
        """Record each logged key-value dictionary."""
        self.steps.append(dict(kwargs))


def _make_regression_tester(
    tmp_path: Path,
    *,
    cfg_metrics: object,
    obs_by_basin: dict[str, np.ndarray] | None = None,
) -> tuple[RegressionTester, dict[str, np.ndarray]]:
    """Construct a real RegressionTester backed by a synthetic Dataset."""
    if obs_by_basin is None:
        obs_by_basin = {
            'basin_A': np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float32),
            'basin_B': np.array([2.0, 5.0, 3.0, 6.0], dtype=np.float32),
        }
    basin_file = tmp_path / 'test_basins.txt'
    basin_file.write_text('\n'.join(obs_by_basin) + '\n', encoding='utf-8')
    cfg = Config(
        {
            'device': 'cpu',
            'loss': 'MSE',
            'metrics': cfg_metrics,
            'target_variables': ['streamflow'],
            'test_basin_file': str(basin_file),
            'batch_size': 4,
            'predict_last_n': 1,
            'seq_length': 2,
            'inference_mode': False,
            'log_n_figures': 0,
            'verbose': 0,
            'lazy_load': False,
            'logging_level': 'WARNING',
            'clip_targets_to_zero': [],
            'validate_n_random_basins': len(obs_by_basin),
            'tester_skip_obs_all_nan': False,
        }
    )
    dataset = _SyntheticEvalDataset(obs_by_basin)
    with patch(
        'openhydronet.model.evaluation.tester.get_dataset', return_value=dataset
    ):
        tester = RegressionTester(
            cfg, run_dir=tmp_path, period='test', init_model=False
        )
    return tester, obs_by_basin


def _expected_metric_values(
    obs_by_basin: dict[str, np.ndarray],
    *,
    scale: float = 0.9,
    offset: float = 0.3,
) -> dict[str, dict[str, float]]:
    """Compute exact expected NSE and KGE for the affine synthetic model."""
    expected: dict[str, dict[str, float]] = {}
    for basin, obs_vals in obs_by_basin.items():
        sim_vals = obs_vals * np.float32(scale) + np.float32(offset)
        obs_da = xr.DataArray(obs_vals)
        sim_da = xr.DataArray(sim_vals)
        expected[basin] = {
            'NSE': float(eval_metrics.nse(obs_da, sim_da)),
            'KGE': float(eval_metrics.kge(obs_da, sim_da)),
        }
    return expected


@pytest.mark.unit
def test_metrics_to_dataframe_canonicalizes_list_str_all_and_generator() -> (
    None
):
    """Canonicalize lists, bare strings, 'all', and single-use generators."""
    nse_a, kge_a = 0.82, 0.74
    nse_b, kge_b = 0.65, 0.58
    results = {
        'basin_A': {'NSE': nse_a, 'KGE': kge_a},
        'basin_B': {'NSE': nse_b, 'KGE': kge_b},
    }

    df_list = metrics_to_dataframe(results, ['nse', 'kge', 'NSE'], ['q'])
    assert list(df_list.columns) == ['NSE', 'KGE']
    assert df_list.loc['basin_A', 'NSE'] == nse_a
    assert df_list.loc['basin_A', 'KGE'] == kge_a
    assert df_list.loc['basin_B', 'NSE'] == nse_b
    assert df_list.loc['basin_B', 'KGE'] == kge_b

    df_str = metrics_to_dataframe(results, 'nse', ['q'])
    assert list(df_str.columns) == ['NSE']
    assert df_str.loc['basin_A', 'NSE'] == nse_a
    assert df_str.loc['basin_B', 'NSE'] == nse_b

    all_names = eval_metrics.get_available_metrics()
    for all_spec in ('all', ['all']):
        df_all = metrics_to_dataframe(results, all_spec, ['q'])
        assert list(df_all.columns) == all_names
        assert 'all' not in df_all.columns
        assert df_all.loc['basin_A', 'NSE'] == nse_a
        assert df_all.loc['basin_B', 'KGE'] == kge_b
        assert pd.isna(df_all.loc['basin_A', 'RMSE'])

    df_gen = metrics_to_dataframe(
        results, (name for name in ['nse', 'kge']), ['q']
    )
    assert list(df_gen.columns) == ['NSE', 'KGE']
    assert df_gen.loc['basin_A', 'NSE'] == nse_a
    assert df_gen.loc['basin_B', 'KGE'] == kge_b


@pytest.mark.unit
def test_metrics_to_dataframe_multi_target_and_per_lead() -> None:
    """Case-insensitive names resolve cleanly across targets and extra per-lead keys."""
    q1_nse, q1_kge = 0.81, 0.72
    q2_nse, q2_kge = 0.63, 0.54

    multi_target = {
        'basin_A': {
            'q1_NSE': q1_nse,
            'q1_KGE': q1_kge,
            'q2_NSE': q2_nse,
            'q2_KGE': q2_kge,
            'q1_NSE_lead1': 0.80,
        }
    }
    df_mt = metrics_to_dataframe(multi_target, ['nse', 'Kge'], ['q1', 'q2'])
    assert list(df_mt.columns) == [
        'q1_NSE',
        'q1_KGE',
        'q2_NSE',
        'q2_KGE',
        'q1_NSE_lead1',
    ]
    assert df_mt.loc['basin_A', 'q1_NSE'] == q1_nse
    assert df_mt.loc['basin_A', 'q2_KGE'] == q2_kge
    assert df_mt.loc['basin_A', 'q1_NSE_lead1'] == 0.80

    single_results = {
        'basin_A': {'NSE': 0.85, 'RMSE': 1.2},
        'basin_B': {'NSE': 0.40},
    }
    df_single = metrics_to_dataframe(
        single_results, metrics=['NSE', 'RMSE'], targets=['streamflow']
    )
    assert df_single.index.name == 'basin'
    assert list(df_single.index) == ['basin_A', 'basin_B']
    assert df_single.loc['basin_A', 'NSE'] == pytest.approx(0.85)
    assert df_single.loc['basin_A', 'RMSE'] == pytest.approx(1.2)
    assert np.isnan(df_single.loc['basin_B', 'RMSE'])


@pytest.mark.unit
@pytest.mark.parametrize(
    ('bad_metrics', 'expected_error'),
    [
        (b'NSE', TypeError),
        (b'', TypeError),
        (bytearray(), TypeError),
        (['NSE', 123], TypeError),
        (None, TypeError),
        (42, TypeError),
        ('', RuntimeError),
        ('totally_bogus', RuntimeError),
        (['all', 'bogus'], RuntimeError),
    ],
)
def test_metrics_to_dataframe_rejects_invalid_inputs(
    bad_metrics: object,
    expected_error: type[Exception],
) -> None:
    """Invalid metric specs raise TypeError or RuntimeError without NaN cols."""
    results = {'basin_A': {'NSE': 0.8}}
    with pytest.raises(expected_error):
        metrics_to_dataframe(results, bad_metrics, ['q'])  # type: ignore[arg-type]


@pytest.mark.unit
def test_metrics_to_dataframe_mapping_selects_metrics_per_target() -> None:
    """A mapping yields only the requested (target, metric) columns."""
    q1_nse, q1_kge, q2_rmse = 0.81, 0.72, 1.5
    results = {
        'basin_A': {
            'q1_NSE': q1_nse,
            'q1_KGE': q1_kge,
            'q2_NSE': 0.6,
            'q2_KGE': 0.5,
            'q2_RMSE': q2_rmse,
        }
    }
    for spec in (
        {'q1': ['nse', 'KGE', 'NSE'], 'q2': 'rmse'},
        MappingProxyType({'q1': ['nse', 'KGE', 'NSE'], 'q2': 'rmse'}),
    ):
        df = metrics_to_dataframe(results, spec, ['q1', 'q2'])
        assert list(df.columns) == ['q1_NSE', 'q1_KGE', 'q2_RMSE']
        assert df.loc['basin_A', 'q1_NSE'] == q1_nse
        assert df.loc['basin_A', 'q1_KGE'] == q1_kge
        assert df.loc['basin_A', 'q2_RMSE'] == q2_rmse


@pytest.mark.unit
@pytest.mark.parametrize(
    ('cfg_metrics', 'eval_metrics', 'expected_cols'),
    [
        (['nse'], None, ['NSE']),
        (['nse'], [], None),
        (['nse'], ['kge'], ['KGE']),
        (['nse'], 'nse', ['NSE']),
        (['nse'], lambda: (n for n in ['nse', 'kge']), ['NSE', 'KGE']),
        (['nse'], lambda: (n for n in ()), None),
        (['nse'], MappingProxyType({'streamflow': 'nse'}), ['NSE']),
        (['nse'], {'streamflow': ['nse', 'kge']}, ['NSE', 'KGE']),
        ({'streamflow': ['nse', 'kge']}, None, ['NSE', 'KGE']),
        (None, None, None),
    ],
)
def test_evaluate_metric_spec_variants(
    tmp_path: Path,
    cfg_metrics: object,
    eval_metrics: object,
    expected_cols: list[str] | None,
) -> None:
    """BaseTester.evaluate handles None, [], lists, str, generators, and Mappings."""
    tester, obs_by_basin = _make_regression_tester(
        tmp_path, cfg_metrics=cfg_metrics
    )
    expected = _expected_metric_values(obs_by_basin)
    metrics_arg = eval_metrics() if callable(eval_metrics) else eval_metrics
    logger = _RecordingLogger()
    tester.evaluate(
        epoch=1,
        save_results=False,
        metrics=metrics_arg,  # type: ignore[arg-type]
        model=_AffineEvalModel(),
        experiment_logger=logger,
    )
    csv_path = tmp_path / 'test' / 'model_epoch001' / 'test_metrics.csv'
    if expected_cols is None:
        assert not csv_path.exists()
        assert all('NSE' not in step for step in logger.steps)
        return
    df = pd.read_csv(csv_path, index_col=0)
    assert list(df.columns) == expected_cols
    for basin in obs_by_basin:
        for col in expected_cols:
            assert df.loc[basin, col] == pytest.approx(
                expected[basin][col], rel=1e-6
            )


@pytest.mark.unit
def test_evaluate_rejects_mapping_missing_target_fast(tmp_path: Path) -> None:
    """A metrics mapping missing a configured target fails fast with KeyError."""
    tester, _ = _make_regression_tester(tmp_path, cfg_metrics=['nse'])
    with pytest.raises(KeyError, match='streamflow'):
        tester.evaluate(
            epoch=1,
            save_results=False,
            metrics={'other_target': ['nse']},
            model=_AffineEvalModel(),
        )


@pytest.mark.unit
def test_evaluate_all_nan_simulation_logs_and_saves_canonical_keys(
    tmp_path: Path,
) -> None:
    """AllNaNError fallback must log and save canonical metric keys."""
    tester, obs_by_basin = _make_regression_tester(
        tmp_path, cfg_metrics=['nse', 'kge']
    )
    logger = _RecordingLogger()
    tester.evaluate(
        epoch=1,
        save_results=False,
        metrics=['nse', 'kge'],
        model=_AffineEvalModel(all_nan=True),
        experiment_logger=logger,
    )
    metric_logs = [step for step in logger.steps if 'NSE' in step]
    assert len(metric_logs) == len(obs_by_basin)
    for step in metric_logs:
        assert list(step) == ['NSE', 'KGE']
        assert np.isnan(step['NSE'])
        assert np.isnan(step['KGE'])

    csv_path = tmp_path / 'test' / 'model_epoch001' / 'test_metrics.csv'
    df = pd.read_csv(csv_path, index_col=0)
    assert list(df.columns) == ['NSE', 'KGE']
    assert list(df.index) == list(obs_by_basin)
    assert df.isna().all().all()


@pytest.mark.unit
@pytest.mark.parametrize(
    ('bad_metrics', 'expected_error', 'expected_match'),
    [
        ('', RuntimeError, r'^Unknown metric \. Available metrics:'),
        (
            'totally_bogus',
            RuntimeError,
            r'^Unknown metric totally_bogus\. Available metrics:',
        ),
        (
            ['all', 'bogus'],
            RuntimeError,
            r'^Unknown metric bogus\. Available metrics:',
        ),
        (False, TypeError, r'metrics must be'),
        (0, TypeError, r'metrics must be'),
        (b'', TypeError, r'metrics must be'),
        (['NSE', 123], TypeError, r'Metric names must be strings'),
    ],
)
def test_evaluate_rejects_falsy_and_invalid_metrics_fast(
    tmp_path: Path,
    bad_metrics: object,
    expected_error: type[Exception],
    expected_match: str,
) -> None:
    """Invalid/falsy metrics fail before model checks or deleting prior CSVs."""
    tester, _ = _make_regression_tester(tmp_path, cfg_metrics=['nse'])
    sentinel_dir = tmp_path / 'test' / 'model_epoch001'
    sentinel_dir.mkdir(parents=True)
    sentinel_csv = sentinel_dir / 'test_metrics.csv'
    sentinel_csv.write_text('basin,NSE\nbasin_A,0.5\n', encoding='utf-8')

    with pytest.raises(expected_error, match=expected_match):
        tester.evaluate(
            epoch=1,
            save_results=False,
            metrics=bad_metrics,  # type: ignore[arg-type]
            model=None,
        )
    assert sentinel_csv.exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ('bad_mapping', 'expected_error', 'expected_match'),
    [
        (
            {'streamflow': 'totally_bogus'},
            RuntimeError,
            r'^Unknown metric totally_bogus\. Available metrics:',
        ),
        ({'streamflow': 123}, TypeError, r'metrics must be'),
        ({'streamflow': [123]}, TypeError, r'Metric names must be strings'),
    ],
)
def test_evaluate_rejects_invalid_mapping_values_when_obs_all_nan(
    tmp_path: Path,
    bad_mapping: dict[str, object],
    expected_error: type[Exception],
    expected_match: str,
) -> None:
    """Invalid mapping metric values fail loudly even when obs is all-NaN."""
    obs_all_nan = {'basin_A': np.full(4, np.nan, dtype=np.float32)}
    tester, _ = _make_regression_tester(
        tmp_path, cfg_metrics=['nse'], obs_by_basin=obs_all_nan
    )
    with pytest.raises(expected_error, match=expected_match):
        tester.evaluate(
            epoch=1,
            save_results=False,
            metrics=bad_mapping,  # type: ignore[arg-type]
            model=_AffineEvalModel(),
        )
    csv_path = tmp_path / 'test' / 'model_epoch001' / 'test_metrics.csv'
    assert not csv_path.exists()


@pytest.mark.unit
def test_config_metrics_type_hints_are_valid_and_consistent() -> None:
    """Config.metrics getter, setter, and BaseTester.evaluate carry hints."""
    expected_cfg = str | list[str] | dict[str, str | list[str]]
    getter_hints = get_type_hints(Config.metrics.fget)
    setter_hints = get_type_hints(Config.metrics.fset)
    assert getter_hints['return'] == expected_cfg
    assert setter_hints['metrics'] == expected_cfg
    assert setter_hints['return'] is type(None)

    eval_hints = get_type_hints(BaseTester.evaluate)
    expected_eval = (
        str | Sequence[str] | Mapping[str, str | Sequence[str]] | None
    )
    assert eval_hints['metrics'] == expected_eval


def _make_csv_tester(
    tmp_path: Path, *, metrics: object, target_variables: list[str]
) -> RegressionTester:
    """Build a tester with the state `_save_incremental_results` reads."""
    tester = object.__new__(RegressionTester)
    tester.cfg = Config(
        {
            'metrics': metrics,
            'target_variables': target_variables,
            'inference_mode': False,
        }
    )
    tester.run_dir = tmp_path
    tester.period = 'test'
    return tester


def _save_metrics(
    tester: RegressionTester,
    basin: str,
    results: dict,
    *,
    metrics: object = None,
) -> None:
    tester._save_incremental_results(
        basin,
        results=results,
        save_results=False,
        epoch=1,
        metrics=metrics,  # type: ignore[arg-type]
    )


@pytest.mark.unit
def test_save_incremental_results_handles_generator_and_aligns_columns(
    tmp_path: Path,
) -> None:
    """Single-use generators work and mismatched extra columns stay aligned."""
    tester = _make_csv_tester(
        tmp_path, metrics=['NSE'], target_variables=['streamflow']
    )
    _save_metrics(
        tester,
        'basin_A',
        {'NSE': 0.5, 'NSE_lead1': 0.4},
        metrics=(m for m in ['NSE']),
    )
    # Second basin omits NSE_lead1 and adds an unexpected extra column.
    _save_metrics(
        tester,
        'basin_B',
        {'NSE': 0.7, 'NSE_lead2': 0.6},
        metrics=['NSE'],
    )
    csv_path = tmp_path / 'test' / 'model_epoch001' / 'test_metrics.csv'
    df = pd.read_csv(csv_path, index_col=0)
    assert list(df.columns) == ['NSE', 'NSE_lead1']
    assert df.loc['basin_A', 'NSE_lead1'] == pytest.approx(0.4)
    assert df.loc['basin_B', 'NSE'] == pytest.approx(0.7)
    assert pd.isna(df.loc['basin_B', 'NSE_lead1'])


@pytest.mark.unit
def test_evaluate_isolates_caller_rng_state(tmp_path: Path) -> None:
    """BaseTester.evaluate restores Python, NumPy, and PyTorch RNG state."""
    tester, _ = _make_regression_tester(tmp_path, cfg_metrics=['NSE'])
    model = _AffineEvalModel()

    random.seed(777)
    np.random.seed(777)
    torch.manual_seed(777)
    expected_py = random.random()
    expected_np = float(np.random.rand())
    expected_torch = float(torch.rand(1).item())

    random.seed(777)
    np.random.seed(777)
    torch.manual_seed(777)
    tester.evaluate(epoch=1, save_results=False, metrics=['NSE'], model=model)
    assert random.random() == expected_py
    assert float(np.random.rand()) == expected_np
    assert float(torch.rand(1).item()) == expected_torch


@pytest.mark.unit
def test_tutorial_backend_metrics_handles_no_freq_dim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """tutorial.backend.calculate_metrics_for_run handles stores without freq dim."""
    repo_root = str(Path(__file__).resolve().parents[3])
    monkeypatch.syspath_prepend(repo_root)
    from tutorial.backend import calculate_metrics_for_run  # noqa: PLC0415

    dates = pd.date_range('2020-01-01', periods=10, freq='D')
    obs = xr.DataArray(
        np.arange(1.0, 21.0, dtype=np.float32).reshape(1, 2, 10),
        coords={'basin': ['b1'], 'time_step': [1, 2], 'date': dates},
        dims=['basin', 'time_step', 'date'],
    )
    sim = obs + 0.1
    df = calculate_metrics_for_run(sim, obs)
    assert ('b1', 1) in df.index
    assert np.isfinite(df.loc[('b1', 1), 'NSE'])


def test_get_tester_raises_not_implemented_for_unsupported_head(
    tmp_path: Path,
) -> None:
    """Unsupported head in get_tester raises NotImplementedError."""
    cfg = Config(
        {'head': 'unsupported_head_type'},
        dev_mode=True,
    )

    with pytest.raises(
        NotImplementedError,
        match='No evaluation method implemented for unsupported_head_type head',
    ):
        get_tester(cfg=cfg, run_dir=tmp_path, period='test', init_model=False)


def test_evaluate_seeds_rng_for_reproducible_cmal_sampling(
    make_minimal_config, tmp_path: Path
) -> None:
    """Consecutive UncertaintyTester.evaluate() calls produce bit-identical CMAL samples."""
    run_dir = tmp_path / 'cmal_seed_run'
    cfg = make_minimal_config(
        {
            'experiment_name': 'cmal_seed_test',
            'run_dir': run_dir,
            'base_run_dir': run_dir,
            'head': 'cmal',
            'loss': 'cmalloss',
            'n_distributions': 2,
            'n_samples': 25,
            'tester_sample_reduction': 'mean',
            'negative_sample_handling': 'clip',
            'epochs': 1,
            'save_weights_every': 1,
            'validate_every': 0,
            'metrics': ['NSE', 'KGE'],
            'seed': 123,
            'verbose': 0,
        }
    )

    trainer = BaseTrainer(cfg)
    trainer.initialize_training()
    trainer.train_and_validate()

    tester = get_tester(
        cfg=trainer.cfg,
        run_dir=trainer.cfg.run_dir,
        period='test',
        init_model=True,
    )
    eval_dir = trainer.cfg.run_dir / 'test' / 'model_epoch001'

    def _eval_and_read() -> tuple[pd.DataFrame, xr.Dataset]:
        tester.evaluate(save_results=True, metrics=['NSE', 'KGE'])
        return (
            pd.read_csv(eval_dir / 'test_metrics.csv', index_col='basin'),
            xr.open_zarr(
                eval_dir / 'test_results.zarr', consolidated=False
            ).load(),
        )

    metrics_1, ds_1 = _eval_and_read()
    shutil.rmtree(trainer.cfg.run_dir / 'test')
    torch.manual_seed(99999)
    np.random.seed(99999)
    metrics_2, ds_2 = _eval_and_read()

    np.testing.assert_array_equal(
        ds_1['streamflow_sim'].values,
        ds_2['streamflow_sim'].values,
    )
    pd.testing.assert_frame_equal(metrics_1, metrics_2)


@pytest.mark.unit
def test_calc_exclude_basins_across_periods_and_multi_windows() -> None:
    """_calc_exclude_basins excludes only basins all-NaN across the active window(s)."""
    dates = pd.date_range('2020-01-15', '2020-02-13', freq='D')
    basins = ['basin_01', 'basin_02', 'basin_03', 'basin_04', 'basin_05']
    q = xr.DataArray(
        np.ones((len(basins), len(dates)), dtype=np.float32),
        coords={'basin': basins, 'date': dates},
        dims=['basin', 'date'],
    )
    q.loc[{'basin': 'basin_01', 'date': slice('2020-02-04', '2020-02-13')}] = np.nan
    q.loc[{'basin': 'basin_02', 'date': slice('2020-01-25', '2020-02-03')}] = np.nan
    q.loc[{'basin': 'basin_03', 'date': slice('2020-01-15', '2020-01-24')}] = np.nan
    q.loc[{'basin': 'basin_04', 'date': slice('2020-01-25', '2020-02-13')}] = np.nan
    ds = xr.Dataset({'streamflow': q})

    def _excluded(period: str, **date_overrides: object) -> list[str]:
        tester = object.__new__(BaseTester)
        tester.period = period
        tester.basins = list(basins)
        tester.dataset = SimpleNamespace(_dataset=ds)
        tester.cfg = Config(
            {
                'target_variables': ['streamflow'],
                'tester_skip_obs_all_nan': True,
                'lazy_load': False,
                'train_start_date': '15/01/2020',
                'train_end_date': '24/01/2020',
                'validation_start_date': '25/01/2020',
                'validation_end_date': '03/02/2020',
                'test_start_date': '04/02/2020',
                'test_end_date': '13/02/2020',
                **date_overrides,
            }
        )
        return list(tester._calc_exclude_basins())  # noqa: SLF001

    assert _excluded('train') == ['basin_03']
    assert _excluded('validation') == ['basin_02', 'basin_04']
    assert _excluded('test') == ['basin_01', 'basin_04']
    assert _excluded(
        'test',
        test_start_date=['25/01/2020', '04/02/2020'],
        test_end_date=['03/02/2020', '13/02/2020'],
    ) == ['basin_04']


@pytest.mark.integration
def test_evaluate_scores_every_remaining_basin_after_all_nan_exclusion(
    make_minimal_config: Callable[..., Config],
    five_basin_dataset: Path,
    tmp_path: Path,
) -> None:
    """Excluding all-NaN basins keeps remaining basin indices and Zarr metadata valid."""
    data_dir = tmp_path / 'data'
    shutil.copytree(
        five_basin_dataset,
        data_dir,
        ignore=shutil.ignore_patterns('streamflow.zarr'),
    )
    targets = xr.open_zarr(five_basin_dataset / 'streamflow.zarr').load()
    targets['streamflow'].loc[
        {'basin': 'basin_01', 'date': slice('2020-02-04', '2020-02-13')}
    ] = np.nan
    targets.to_zarr(data_dir / 'streamflow.zarr', mode='w')

    run_dir = tmp_path / 'skip_all_nan_run'
    cfg = make_minimal_config(
        {
            'experiment_name': 'skip_all_nan_test',
            'run_dir': run_dir,
            'base_run_dir': run_dir,
            'data_dir': data_dir,
            'train_basin_file': data_dir / 'basins.txt',
            'validation_basin_file': data_dir / 'basins.txt',
            'test_basin_file': data_dir / 'basins.txt',
            'tester_skip_obs_all_nan': True,
            'metrics': ['NSE'],
        }
    )
    trainer = BaseTrainer(cfg)
    trainer.initialize_training()
    trainer.train_and_validate()

    tester = get_tester(
        cfg=trainer.cfg,
        run_dir=trainer.cfg.run_dir,
        period='test',
        init_model=True,
    )
    assert tester.basins == ['basin_02', 'basin_03', 'basin_04', 'basin_05']
    assert tester.dataset._basins == [f'basin_0{i}' for i in range(1, 6)]

    tester.evaluate(save_results=True, metrics=['NSE'])

    eval_dir = trainer.cfg.run_dir / 'test' / 'model_epoch001'
    metrics = pd.read_csv(eval_dir / 'test_metrics.csv', index_col='basin')
    assert list(metrics.index) == [
        'basin_02',
        'basin_03',
        'basin_04',
        'basin_05',
    ]
    assert np.isfinite(metrics['NSE']).all()

    result_file = eval_dir / 'test_results.zarr'
    group = zarr.open_group(str(result_file), mode='r', use_consolidated=True)
    consolidated_arrays = set(group.metadata.consolidated_metadata.metadata)
    assert {'streamflow_obs', 'streamflow_sim'} <= consolidated_arrays


def _ref_nse(obs: np.ndarray, sim: np.ndarray) -> float:
    return float(eval_metrics.nse(xr.DataArray(obs), xr.DataArray(sim)))


def _make_metric_tester(**cfg_overrides: object) -> RegressionTester:
    """Build a tester whose config only drives the metric computation."""
    tester = object.__new__(RegressionTester)
    cfg = {
        'target_variables': ['q'],
        'clip_targets_to_zero': [],
        'head': 'regression',
        'tester_sample_reduction': TesterSamplesReduction.MEAN,
    }
    cfg.update(cfg_overrides)
    tester.cfg = SimpleNamespace(**cfg)
    return tester


def _make_step_results(
    obs_vals: np.ndarray, sim_vals: np.ndarray, time_steps: list[int]
) -> tuple[xr.Dataset, pd.DatetimeIndex]:
    """Wrap `(date, time_step[, samples])` arrays like `evaluate()` does."""
    dates = pd.date_range('2020-01-01', periods=obs_vals.shape[0], freq='1D')
    sim_dims = ('date', 'time_step', 'samples')[: sim_vals.ndim]
    ds = xr.Dataset(
        data_vars={
            'q_obs': (('date', 'time_step'), obs_vals),
            'q_sim': (sim_dims, sim_vals),
        },
        coords={'date': dates, 'time_step': time_steps},
    )
    return ds, dates


@pytest.mark.unit
def test_evaluate_target_metrics_pools_all_steps_including_nowcast() -> None:
    """`NSE` pools every predicted step (nowcast included); steps get suffixes."""
    rng = np.random.default_rng(0)
    base = rng.gamma(shape=2.0, scale=5.0, size=90)
    obs_vals = base[:, None] + np.array([0.0, 0.5, 1.0])
    sim_vals = obs_vals + np.array([0.3, 2.0, 6.0]) * rng.normal(size=(90, 3))
    # Missing pairs must be masked out, not propagated.
    obs_vals[3, 1] = np.nan
    sim_vals[7, 2] = np.nan
    ds, dates = _make_step_results(obs_vals, sim_vals, time_steps=[0, 1, 2])

    results = _make_metric_tester()._evaluate_target_metrics(  # noqa: SLF001
        xr=ds,
        basin='basin_a',
        target_variable='q',
        var_metrics=['NSE', 'MSE'],
        date_range=dates,
    )

    assert set(results) == {
        'NSE',
        'MSE',
        'NSE_hindcast',
        'NSE_lead1',
        'NSE_lead2',
        'MSE_hindcast',
        'MSE_lead1',
        'MSE_lead2',
    }
    obs_flat = obs_vals.T.reshape(-1)
    sim_flat = sim_vals.T.reshape(-1)
    assert results['NSE'] == pytest.approx(_ref_nse(obs_flat, sim_flat))
    assert results['MSE'] == pytest.approx(
        np.nanmean((sim_flat - obs_flat) ** 2)
    )
    for step_idx, suffix in enumerate(['hindcast', 'lead1', 'lead2']):
        assert results[f'NSE_{suffix}'] == pytest.approx(
            _ref_nse(obs_vals[:, step_idx], sim_vals[:, step_idx])
        )
    assert results['NSE'] != pytest.approx(results['NSE_hindcast'])
    assert results['NSE'] != pytest.approx(results['NSE_lead2'])


@pytest.mark.unit
def test_evaluate_target_metrics_single_step_has_no_step_suffix() -> None:
    """With one predicted step the aggregate is that step; no suffixed keys."""
    obs_vals = np.linspace(1.0, 20.0, 20)[:, None]
    sim_vals = obs_vals * 1.1
    ds, dates = _make_step_results(obs_vals, sim_vals, time_steps=[2])

    results = _make_metric_tester()._evaluate_target_metrics(  # noqa: SLF001
        xr=ds,
        basin='basin_a',
        target_variable='q',
        var_metrics=['NSE'],
        date_range=dates,
    )

    assert set(results) == {'NSE'}
    assert results['NSE'] == pytest.approx(_ref_nse(obs_vals[:, 0], sim_vals[:, 0]))


@pytest.mark.unit
def test_evaluate_target_metrics_reduces_samples_and_clips() -> None:
    """Uncertainty samples are reduced and clipped before pooling."""
    obs_vals = np.tile(np.linspace(1.0, 10.0, 10)[:, None], (1, 2))
    samples = np.stack(
        [obs_vals - 3.0, obs_vals + 1.0, obs_vals + 2.0, obs_vals + 4.0],
        axis=-1,
    )
    ds, dates = _make_step_results(obs_vals, samples, time_steps=[1, 2])
    tester = _make_metric_tester(
        head='cmal',
        tester_sample_reduction=TesterSamplesReduction.MEDIAN,
        clip_targets_to_zero=['q'],
    )

    results = tester._evaluate_target_metrics(  # noqa: SLF001
        xr=ds,
        basin='basin_a',
        target_variable='q',
        var_metrics=['NSE'],
        date_range=dates,
    )

    reduced = np.clip(np.median(samples, axis=-1), 0, None)
    assert results['NSE'] == pytest.approx(
        _ref_nse(obs_vals.T.reshape(-1), reduced.T.reshape(-1))
    )
    assert results['NSE_lead1'] == pytest.approx(
        _ref_nse(obs_vals[:, 0], reduced[:, 0])
    )


@pytest.mark.unit
def test_save_incremental_results_with_per_target_metrics(
    tmp_path: Path,
) -> None:
    """Each target gets only its own metrics, in the order listed."""
    tester = _make_csv_tester(
        tmp_path,
        metrics={'q1': ['NSE', 'KGE'], 'q2': ['NSE', 'RMSE']},
        target_variables=['q1', 'q2'],
    )
    expected_a = {'q1_NSE': 0.5, 'q1_KGE': 0.4, 'q2_NSE': 0.3, 'q2_RMSE': 1.1}
    expected_b = {'q1_NSE': 0.7, 'q1_KGE': 0.6, 'q2_NSE': 0.8, 'q2_RMSE': 0.9}
    _save_metrics(tester, 'basin_A', expected_a)
    _save_metrics(tester, 'basin_B', expected_b)

    csv_path = tmp_path / 'test' / 'model_epoch001' / 'test_metrics.csv'
    df = pd.read_csv(csv_path, index_col=0)
    assert list(df.columns) == ['q1_NSE', 'q1_KGE', 'q2_NSE', 'q2_RMSE']
    assert list(df.index) == ['basin_A', 'basin_B']
    for col, val in expected_a.items():
        assert df.loc['basin_A', col] == val
    for col, val in expected_b.items():
        assert df.loc['basin_B', col] == val


@pytest.mark.unit
@pytest.mark.parametrize(
    ('metrics', 'target_variables', 'expected_columns'),
    [
        (
            {'q1': ['all'], 'q2': ['NSE']},
            ['q1', 'q2'],
            [f'q1_{m}' for m in eval_metrics.get_available_metrics()]
            + ['q2_NSE'],
        ),
        ({'q1': ['NSE'], 'other': ['KGE']}, ['q1'], ['NSE']),
        (
            {'streamflow': 'all'},
            ['streamflow'],
            eval_metrics.get_available_metrics(),
        ),
        (
            {'streamflow': ['all']},
            ['streamflow'],
            eval_metrics.get_available_metrics(),
        ),
    ],
)
def test_save_incremental_results_omits_unrequested_columns(
    tmp_path: Path,
    metrics: dict,
    target_variables: list[str],
    expected_columns: list[str],
) -> None:
    """'all' expands per target; keys that are not targets add no columns."""
    tester = _make_csv_tester(
        tmp_path, metrics=metrics, target_variables=target_variables
    )
    _save_metrics(tester, 'basin_A', {'NSE': 0.65})

    csv_path = tmp_path / 'test' / 'model_epoch001' / 'test_metrics.csv'
    df = pd.read_csv(csv_path, index_col=0)
    assert list(df.columns) == expected_columns


@pytest.mark.unit
@pytest.mark.parametrize('metrics', [{}, {'q1': [], 'q2': []}])
def test_save_incremental_results_skips_empty_per_target_metrics(
    tmp_path: Path, metrics: dict
) -> None:
    """An empty metrics dict or dict of empty lists writes no metrics CSV."""
    tester = _make_csv_tester(
        tmp_path, metrics=metrics, target_variables=['q1', 'q2']
    )
    _save_metrics(tester, 'basin_A', {})

    assert not (
        tmp_path / 'test' / 'model_epoch001' / 'test_metrics.csv'
    ).exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ('metrics', 'expected_error'),
    [
        ({'q1': None}, TypeError),
        ({'q1': ['NSE']}, KeyError),
    ],
)
def test_save_incremental_results_rejects_invalid_per_target_metrics(
    tmp_path: Path, metrics: dict, expected_error: type[Exception]
) -> None:
    """A non-iterable value or a missing target fails instead of writing NaN."""
    tester = _make_csv_tester(
        tmp_path, metrics=metrics, target_variables=['q1', 'q2']
    )
    with pytest.raises(expected_error):
        _save_metrics(tester, 'basin_A', {'q1_NSE': 0.5})


_VALIDATION_BASINS = ['basin_A', 'basin_B', 'basin_C']


def _validation_basins_evaluated(n_random: int) -> list[str]:
    """Return the basins evaluate() passes on for the validation period."""
    from unittest.mock import MagicMock, patch

    from openhydronet.model.evaluation.tester import RegressionTester

    class _StopError(Exception):
        pass

    tester = object.__new__(RegressionTester)
    tester.cfg = MagicMock(validate_n_random_basins=n_random, assimilate=False)
    tester.period = 'validation'
    tester.basins = list(_VALIDATION_BASINS)
    tester.dataset = MagicMock()
    tester.assimilation = None

    seen = {}

    def _capture(_all_basins: list[str], samples: list[str]) -> None:
        seen['samples'] = list(samples)
        raise _StopError

    with (
        patch(
            'openhydronet.model.evaluation.tester.get_samples_indexes',
            side_effect=_capture,
        ),
        pytest.raises(_StopError),
    ):
        tester.evaluate(model=MagicMock(), save_results=False)

    return seen['samples']


@pytest.mark.unit
@pytest.mark.parametrize('n_random', [0, -1])
def test_evaluate_validation_uses_all_basins_when_n_random_below_one(
    n_random: int,
) -> None:
    """validate_n_random_basins < 1 means the whole validation set."""
    samples = _validation_basins_evaluated(n_random)

    assert sorted(samples) == _VALIDATION_BASINS


@pytest.mark.unit
def test_evaluate_validation_samples_n_random_basins() -> None:
    """validate_n_random_basins >= 1 evaluates that many distinct basins."""
    n_random = 2
    samples = _validation_basins_evaluated(n_random)

    assert len(samples) == n_random
    assert len(set(samples)) == n_random
    assert set(samples) <= set(_VALIDATION_BASINS)


def _figure_sample_sizes(n_random: int, log_n_figures: int) -> list[int]:
    """Return the k of each random.sample() call made by evaluate()."""
    import random
    from unittest.mock import MagicMock, patch

    from openhydronet.model.evaluation.tester import RegressionTester

    class _StopError(Exception):
        pass

    tester = object.__new__(RegressionTester)
    tester.cfg = MagicMock(
        validate_n_random_basins=n_random,
        log_n_figures=log_n_figures,
        assimilate=False,
    )
    tester.period = 'validation'
    tester.basins = list(_VALIDATION_BASINS)
    tester.dataset = MagicMock()
    tester.assimilation = None
    tester._evaluate = MagicMock(side_effect=_StopError)

    sizes = []
    real_sample = random.sample

    def _record(population: list[str], k: int) -> list[str]:
        sizes.append(k)
        return real_sample(population, k=k)

    with (
        patch('openhydronet.model.evaluation.tester.get_samples_indexes'),
        patch('openhydronet.model.evaluation.tester.BasinBatchSampler'),
        patch('openhydronet.model.evaluation.tester.MultimetDataLoader'),
        patch('openhydronet.model.evaluation.tester.random.sample', _record),
        pytest.raises(_StopError),
    ):
        tester.evaluate(model=MagicMock(), save_results=False)

    return sizes


@pytest.mark.unit
def test_evaluate_figures_when_n_random_below_one() -> None:
    """validate_n_random_basins < 1 must not cap the number of figures."""
    sizes = _figure_sample_sizes(n_random=0, log_n_figures=2)

    assert sizes[-1] == 2


@pytest.mark.unit
def test_evaluate_figures_capped_by_n_random_basins() -> None:
    """validate_n_random_basins >= 1 still caps the number of figures."""
    sizes = _figure_sample_sizes(n_random=1, log_n_figures=2)

    assert sizes[-1] == 1


@pytest.mark.unit
@pytest.mark.parametrize('all_nan_variable', ['obs', 'sim'])
def test_evaluate_target_metrics_all_nan_sets_every_metric_to_nan(
    all_nan_variable: str, caplog: pytest.LogCaptureFixture
) -> None:
    """All-NaN obs or sim yields NaN metrics explicitly, without raising."""
    obs_vals = np.linspace(1.0, 10.0, 10)[:, None].repeat(2, axis=1)
    sim_vals = obs_vals.copy()
    if all_nan_variable == 'obs':
        obs_vals[:] = np.nan
    else:
        sim_vals[:] = np.nan
    ds, dates = _make_step_results(obs_vals, sim_vals, time_steps=[1, 2])

    with caplog.at_level(
        'WARNING', logger='openhydronet.model.evaluation.tester'
    ):
        results = _make_metric_tester()._evaluate_target_metrics(  # noqa: SLF001
            xr=ds,
            basin='basin_a',
            target_variable='q',
            var_metrics=['NSE', 'KGE'],
            date_range=dates,
        )

    assert set(results) == {
        'NSE',
        'KGE',
        'NSE_lead1',
        'NSE_lead2',
        'KGE_lead1',
        'KGE_lead2',
    }
    assert all(np.isnan(value) for value in results.values())
    assert 'Basin basin_a target q has all-NaN obs or sim' in caplog.text


@pytest.mark.integration
def test_evaluate_reports_pooled_and_per_lead_metrics_in_both_periods(
    make_minimal_config: Callable[..., Config], tmp_path: Path
) -> None:
    """Validation logs and test CSVs carry pooled and per-lead metrics."""
    run_dir = tmp_path / 'per_lead_run'
    cfg = make_minimal_config(
        {
            'experiment_name': 'per_lead_test',
            'run_dir': run_dir,
            'base_run_dir': run_dir,
            'predict_last_n': 3,
            'validate_every': 1,
            'validate_n_random_basins': 0,
            'metrics': ['NSE'],
        }
    )
    trainer = BaseTrainer(cfg)
    trainer.initialize_training()

    with patch.object(
        trainer.experiment_logger,
        'log_step',
        wraps=trainer.experiment_logger.log_step,
    ) as spy_log_step:
        trainer.train_and_validate()

    per_lead_keys = {'NSE', 'NSE_hindcast', 'NSE_lead1', 'NSE_lead2'}
    metric_steps = [
        call.kwargs
        for call in spy_log_step.call_args_list
        if 'NSE' in call.kwargs
    ]
    assert metric_steps, 'validation logged no metrics'
    assert all(set(step) == per_lead_keys for step in metric_steps)
    validation_csv = (
        trainer.cfg.run_dir
        / 'validation'
        / 'model_epoch001'
        / 'validation_metrics.csv'
    )
    validation_metrics = pd.read_csv(validation_csv, index_col='basin')
    assert set(validation_metrics.columns) == per_lead_keys

    tester = get_tester(
        cfg=trainer.cfg,
        run_dir=trainer.cfg.run_dir,
        period='test',
        init_model=True,
    )
    tester.evaluate(save_results=True, metrics=['NSE'])

    eval_dir = trainer.cfg.run_dir / 'test' / 'model_epoch001'
    test_metrics = pd.read_csv(eval_dir / 'test_metrics.csv', index_col='basin')
    assert set(test_metrics.columns) == per_lead_keys
    saved = xr.open_zarr(eval_dir / 'test_results.zarr', consolidated=False)
    assert list(saved['time_step'].to_numpy()) == [0, 1, 2]
    for basin in test_metrics.index:
        obs = saved['streamflow_obs'].sel(basin=basin).to_numpy()
        sim = saved['streamflow_sim'].sel(basin=basin).to_numpy()
        assert test_metrics.loc[basin, 'NSE'] == pytest.approx(
            _ref_nse(obs.reshape(-1), sim.reshape(-1)), rel=1e-5, abs=1e-5
        )
        for step_idx, suffix in enumerate(['hindcast', 'lead1', 'lead2']):
            assert test_metrics.loc[basin, f'NSE_{suffix}'] == pytest.approx(
                _ref_nse(obs[:, step_idx], sim[:, step_idx]),
                rel=1e-5,
                abs=1e-5,
            )
