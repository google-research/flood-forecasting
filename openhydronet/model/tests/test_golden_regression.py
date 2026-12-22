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

"""5-basin end-to-end golden numerical regression test on CPU."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from openhydronet.model.evaluation import get_tester
from openhydronet.model.training.basetrainer import BaseTrainer
from openhydronet.model.utils.config import Config

EXPECTED_BASINS = ['basin_01', 'basin_02', 'basin_03', 'basin_04', 'basin_05']

# Un-suffixed metrics pool both predicted steps (`time_step` 1 and 2);
# `_lead1` covers `time_step == 1`.
EXPECTED_METRICS: dict[str, np.ndarray] = {
    'NSE': np.array(
        [
            -6.702047348022461,
            -0.1357424259185791,
            -0.5499886274337769,
            0.0705993771553039,
            -0.234846830368042,
        ],
        dtype=np.float64,
    ),
    'KGE': np.array(
        [
            -0.6549792903284366,
            -0.2786171075374277,
            -0.0298794395294601,
            0.0352776484085718,
            -0.4124736817195189,
        ],
        dtype=np.float64,
    ),
    'NSE_lead1': np.array(
        [
            -7.262215614318848,
            -0.2223786115646362,
            -0.3845325708389282,
            0.0677303075790405,
            -0.2977261543273926,
        ],
        dtype=np.float64,
    ),
    'KGE_lead1': np.array(
        [
            -0.6679253673048586,
            -0.209148931936286,
            -0.0266082219316117,
            0.0376948033576702,
            -0.4297055936408429,
        ],
        dtype=np.float64,
    ),
}

EXPECTED_FIRST_BATCH_Y_HAT = np.array(
    [
        [-0.43689650297164917, -0.43665313720703125],
        [-0.43727242946624756, -0.4370308518409729],
        [-0.4377673864364624, -0.4355616569519043],
        [-0.4376685619354248, -0.43466830253601074],
        [-0.4357684850692749, -0.433330774307251],
    ],
    dtype=np.float32,
)


@pytest.mark.integration
def test_five_basin_golden_numerical_regression(
    make_minimal_config: Callable[..., Config], tmp_path: Path
) -> None:
    """Verify deterministic 5-basin training + evaluation against golden values."""
    cfg = make_minimal_config(
        {
            'experiment_name': 'golden_regression',
            'run_dir': tmp_path / 'runs',
            'initial_learning_rate': 0.01,
            'epochs': 2,
            'save_weights_every': 2,
        }
    )

    trainer = BaseTrainer(cfg)
    trainer.initialize_training()
    trainer.train_and_validate()

    tester = get_tester(
        cfg, run_dir=cfg.run_dir, period='test', init_model=True
    )
    tester.evaluate(save_results=False, metrics=['NSE', 'KGE'])

    metrics_csv = cfg.run_dir / 'test' / 'model_epoch002' / 'test_metrics.csv'
    assert metrics_csv.exists()
    metrics_df = pd.read_csv(metrics_csv, index_col='basin').loc[
        EXPECTED_BASINS
    ]

    for col, expected in EXPECTED_METRICS.items():
        np.testing.assert_allclose(
            metrics_df[col].to_numpy(dtype=np.float64),
            expected,
            atol=1e-4,
            rtol=1e-4,
        )
    assert np.isfinite(metrics_df['NSE_lead2']).all()
    assert np.isfinite(metrics_df['KGE_lead2']).all()

    batch0 = tester.dataset.get_batch(list(range(5)))
    with torch.no_grad():
        batch0 = tester.model.pre_model_hook(batch0, is_train=False)
        y_hat0 = (
            tester.model(batch0)['y_hat'][:, -cfg.predict_last_n :, 0]
            .detach()
            .cpu()
            .numpy()
        )

    np.testing.assert_allclose(
        y_hat0, EXPECTED_FIRST_BATCH_Y_HAT, atol=1e-4, rtol=1e-4
    )
