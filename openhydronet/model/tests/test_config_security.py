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

"""Security regression tests for openhydronet.model.utils.config."""

from pathlib import Path
from typing import Any

import pytest

from openhydronet.model.utils.config import Config

_BASE_CFG: dict[str, Any] = {
    'run_dir': Path('.'),
    'batch_size': 64,
    'epochs': 4,
    'target_variables': ['streamflow'],
    'train_start_date': '01/01/2020',
}


@pytest.mark.unit
@pytest.mark.parametrize(
    ('template', 'expected_match'),
    [
        ('{run_dir.__class__.__init__.__globals__}', 'Invalid placeholder'),
        ('{batch_size.__class__}', 'Invalid placeholder'),
        ('{target_variables[0]}', 'Invalid placeholder'),
        ('{}', 'Invalid placeholder'),
        ('{0}', 'Invalid placeholder'),
        ('{batch_size!r}', 'format conversion flags'),
        ('{batch_size!s}', 'format conversion flags'),
        ('{batch_size!a}', 'format conversion flags'),
        ('{batch_size:{epochs}}', 'Nested format specifiers'),
        ('{batch_size:01000000d}', 'Invalid or overly wide format specifier'),
    ],
)
def test_experiment_name_rejects_unsafe_placeholders(
    template: str, expected_match: str
) -> None:
    """Block CWE-134 traversal, conversions, and unbounded format specs."""
    cfg = {**_BASE_CFG, 'experiment_name': template}
    with pytest.raises(ValueError, match=expected_match):
        Config(cfg)


@pytest.mark.unit
def test_experiment_name_substitutes_valid_placeholders() -> None:
    """Substitute valid top-level keys, dates, escaped braces, and random_name."""
    cfg = Config(
        {
            **_BASE_CFG,
            'experiment_name': (
                'run_{batch_size}_{epochs:02d}_{train_start_date}_'
                '{{train_start_date}}_{random_name}'
            ),
        }
    )
    assert cfg.experiment_name.startswith(
        'run_64_04_2020-01-01_(train_start_date)_'
    )


@pytest.mark.unit
def test_experiment_name_missing_key_raises_key_error() -> None:
    """Unknown top-level keys continue to raise KeyError."""
    with pytest.raises(KeyError, match='missing_key'):
        Config({'experiment_name': 'run_{missing_key}'})
