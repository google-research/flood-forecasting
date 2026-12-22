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

"""Unit tests for deterministic CMAL negative handling and sample reduction."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from openhydronet.model.evaluation.tester import UncertaintyTester
from openhydronet.model.utils import samplingutils
from openhydronet.model.utils.config import Config, TesterSamplesReduction


def _make_cmal_det_model(
    handling: str | None,
    *,
    targets: list[str] | None = None,
    predict_last_n: int = 2,
) -> SimpleNamespace:
    cfg = SimpleNamespace(
        head='cmal_deterministic',
        target_variables=targets or ['streamflow'],
        predict_last_n=predict_last_n,
        negative_sample_handling=handling,
    )
    return SimpleNamespace(cfg=cfg)


def _make_scaler() -> SimpleNamespace:
    return SimpleNamespace(
        scaler={
            'streamflow': xr.DataArray(
                [5.0, 2.0],
                coords={'parameter': ['center', 'scale']},
                dims=['parameter'],
            )
        }
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ('handling', 'expected_min'),
    [('clip', -2.5), ('none', -4.0), (None, -4.0), ('truncate', -4.0)],
)
def test_deterministic_cmal_negative_handling(
    monkeypatch: pytest.MonkeyPatch,
    handling: str | None,
    expected_min: float,
) -> None:
    """Negative handling clips at normalized zero or leaves summary unclipped."""
    model = _make_cmal_det_model(handling)
    generated = torch.tensor(
        [
            [
                [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                [-4.0, -2.5, -1.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
            ]
        ]
    )
    seen_shapes: list[tuple[int, ...]] = []

    def _fake_gen(mu, b, tau, pi):
        seen_shapes.append(tuple(mu.shape))
        return generated.clone()

    monkeypatch.setattr(
        samplingutils.cmal_deterministic, 'generate_predictions', _fake_gen
    )

    # Pass a 10-step sequence with predict_last_n=2 to verify slicing before NR.
    outputs = {
        'mu': torch.zeros(1, 10, 3),
        'b': torch.ones(1, 10, 3),
        'tau': torch.full((1, 10, 3), 0.5),
        'pi': torch.full((1, 10, 3), 1.0 / 3),
    }
    samples = samplingutils.sample_pointpredictions(
        model,
        {'y': torch.zeros(1, 10, 1)},
        n_samples=10,
        scaler=_make_scaler(),
        outputs=outputs,
    )

    assert seen_shapes == [(1, 2, 3)]
    assert samples['y_hat'].shape == (1, 2, 1, 10)
    assert samples['y_hat'].min().item() == expected_min
    if handling == 'clip':
        assert samples['y_hat'][0, 0, 0, 1].item() == -2.0


@pytest.mark.unit
def test_deterministic_cmal_rejects_unknown_handling_and_multi_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unknown negative_sample_handling and >1 target variables."""
    outputs = {
        'mu': torch.zeros(1, 2, 3),
        'b': torch.ones(1, 2, 3),
        'tau': torch.full((1, 2, 3), 0.5),
        'pi': torch.full((1, 2, 3), 1.0 / 3),
    }
    monkeypatch.setattr(
        samplingutils.cmal_deterministic,
        'generate_predictions',
        lambda *args: torch.zeros(1, 2, 10),
    )

    with pytest.raises(NotImplementedError, match='bogus'):
        samplingutils.sample_pointpredictions(
            _make_cmal_det_model('bogus'),
            {'y': torch.zeros(1, 2, 1)},
            n_samples=10,
            scaler=_make_scaler(),
            outputs=outputs,
        )

    with pytest.raises(NotImplementedError, match='single target variable'):
        samplingutils.sample_pointpredictions(
            _make_cmal_det_model('none', targets=['q1', 'q2']),
            {'y': torch.zeros(1, 2, 2)},
            n_samples=10,
            scaler=_make_scaler(),
            outputs=outputs,
        )


def _score_reduction_mse(
    preds: torch.Tensor, obs: torch.Tensor, head: str, reduction: str
) -> float:
    """Run BaseTester._evaluate_target_metrics directly on a sample tensor."""
    tester = object.__new__(UncertaintyTester)
    tester.cfg = Config(
        {
            'head': head,
            'tester_sample_reduction': TesterSamplesReduction(reduction),
            'target_variables': ['streamflow'],
            'clip_targets_to_zero': [],
        }
    )
    dates = pd.date_range('2020-01-02', periods=preds.shape[0], freq='D')
    ds = xr.Dataset(
        {
            'streamflow_obs': (('date', 'time_step'), obs[:, :, 0].numpy()),
            'streamflow_sim': (
                ('date', 'time_step', 'samples'),
                preds[:, :, 0, :].numpy(),
            ),
        },
        coords={'date': dates, 'time_step': np.arange(preds.shape[1])},
    )
    results = tester._evaluate_target_metrics(  # noqa: SLF001
        xr=ds,
        basin='basin_A',
        target_variable='streamflow',
        var_metrics=['MSE'],
        date_range=dates,
    )
    return results['MSE']


@pytest.mark.unit
@pytest.mark.parametrize(
    ('reduction', 'target_sample_idx'),
    [('mean', 0), ('median', 5)],
)
def test_cmal_deterministic_evaluate_selects_mean_and_median_indices(
    reduction: str, target_sample_idx: int
) -> None:
    """cmal_deterministic selects index 0 (mean) or 5 (q50), not across-sample stats."""
    # Asymmetric CMAL (tau=0.2) where mixture mean > q60 and index 0/5 differ
    # from across-sample mean/median.
    mu = torch.tensor([[[10.0]]], dtype=torch.float32)
    b = torch.tensor([[[2.0]]], dtype=torch.float32)
    tau = torch.tensor([[[0.2]]], dtype=torch.float32)
    pi = torch.tensor([[[1.0]]], dtype=torch.float32)
    summary_stats = samplingutils.cmal_deterministic.generate_predictions(
        mu, b, tau, pi
    ).squeeze()

    sample_mean = float(np.mean(summary_stats.numpy()))
    sample_median = float(np.median(summary_stats.numpy()))
    assert abs(float(summary_stats[0]) - sample_mean) > 0.5
    assert abs(float(summary_stats[5]) - sample_median) > 0.1

    preds = summary_stats.view(1, 1, 1, 10).repeat(2, 2, 1, 1)
    expected_slice = preds[:, :, :, target_sample_idx]

    assert _score_reduction_mse(
        preds, expected_slice, 'cmal_deterministic', reduction
    ) == pytest.approx(0.0, abs=1e-6)
    assert (
        _score_reduction_mse(preds, expected_slice, 'cmal', reduction) > 0.01
    )

    mc_val = sample_mean if reduction == 'mean' else sample_median
    assert _score_reduction_mse(
        preds, torch.full_like(expected_slice, mc_val), 'cmal', reduction
    ) == pytest.approx(0.0, abs=1e-5)
