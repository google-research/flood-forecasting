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

"""Utilities for lstm setup."""

from collections.abc import Iterable

import torch
from torch import nn

from openhydronet.model.utils.config import WeightInitOpt

LSTM_IH_XAVIER = WeightInitOpt.LSTM_IH_XAVIER
LSTM_HH_ORTHOGONAL = WeightInitOpt.LSTM_HH_ORTHOGONAL
FC_XAVIER = WeightInitOpt.FC_XAVIER


def lstm_init(
    *,
    lstms: Iterable[nn.LSTM],
    forget_bias: float | None = None,
    weight_opts: Iterable[WeightInitOpt] = (),
) -> None:
    """Initialize LSTM weights."""
    with torch.no_grad():
        for lstm in lstms:
            for name, param in lstm.named_parameters():
                if forget_bias is not None and name.startswith('bias_hh_'):
                    param.data[_forget_gate_slice(lstm)] = forget_bias
                elif 'weight_ih' in name and LSTM_IH_XAVIER in weight_opts:
                    nn.init.xavier_uniform_(param)
                elif 'weight_hh' in name and LSTM_HH_ORTHOGONAL in weight_opts:
                    nn.init.orthogonal_(param)


def _forget_gate_slice(lstm: nn.LSTM) -> slice:
    """Return the slice to access an LGTM forget gate params.

    Gates' data lengths are the hidden size, and appear in order of:
      input, forget, cell, output
    """
    return slice(lstm.hidden_size, 2 * lstm.hidden_size)
