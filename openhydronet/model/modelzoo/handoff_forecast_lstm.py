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

from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar

import torch
import torch.nn as nn

from openhydronet.model.modelzoo.basemodel import BaseModel
from openhydronet.model.modelzoo.fc import FC
from openhydronet.model.modelzoo.head import get_head
from openhydronet.model.utils.config import Config, EmbeddingSpec, WeightInitOpt
from openhydronet.model.utils.configutils import flatten_feature_list
from openhydronet.model.utils.lstm_utils import lstm_init

FC_XAVIER = WeightInitOpt.FC_XAVIER


def _concat_dynamic_features(
    data: dict[str, torch.Tensor], *, keys: Iterable[str]
) -> torch.Tensor:
    """Concatenate dynamic features in the model-defined feature order."""
    feature_names = list(keys)
    missing = [name for name in feature_names if name not in data]
    if missing:
        raise KeyError(f'Missing dynamic features in batch: {missing}')
    return torch.cat([data[name] for name in feature_names], dim=-1)


class HandoffForecastLSTM(BaseModel):
    """
    An encoder/decoder LSTM model class used for forecasting.

    This is a forecasting model that uses a state-handoff to transition from a hindcast sequence (LSTM)
    model to a forecast sequence (LSTM) model. The hindcast model is run from the past up to present
    (the issue time of the forecast) and then passes the cell state and hidden state of the LSTM into
    a (nonlinear) handoff network, which is then used to initialize the cell state and hidden state of a
    new LSTM that rolls out over the forecast period. The handoff network is implemented as a custom FC
    network, which can have multiple layers. The handoff network is implemented using the
    ``state_handoff_network`` config parameter.

    The hindcast and forecast LSTMs have different weights and biases, different heads, and can have
    different embedding networks, as defined by ``hindcast_embedding`` and ``forecast_embedding`` in the
    config. The hidden size of the hindcast LSTM is set using the ``hindcast_hidden_size`` config parameter
    and the hidden size of the forecast LSTM is set using the ``forecast_hidden_size`` config parameter,
    which both default to ``hidden_size`` if not set explicitly.

    The handoff forecast LSTM model can implement a delayed handoff, such that the handoff between the
    hindcast and forecast LSTM occurs prior to the forecast issue time. This is controlled by the
    ``forecast_overlap`` parameter in the config file. The forecast and hindcast LSTMs run concurrently
    for the number of timesteps indicated by ``forecast_overlap``. We recommend using the
    ``ForecastOverlapMSERegularization`` regularization option to regularize the loss function by
    (dis)agreement between the overlapping portion of the hindcast and forecast LSTMs. This regularization
    term can be requested by setting  the ``regularization`` parameter list in the config file to include
    ``forecast_overlap``. The model architecture is based on [#]_.

    Parameters
    ----------
    cfg : Config
        The run configuration.

    References
    ----------
    .. [#] Nearing, G., Cohen, D., Dube, V., Gauch, M., Gilon, O., Harrigan, S., ... & Matias, Y. (2024).
       Global prediction of extreme floods in ungauged watersheds. Nature, 627(8004), 559-563.
       https://www.nature.com/articles/s41586-024-07145-1
    """
    # Specify submodules of the model that can later be used for finetuning. Names must match class attributes.
    module_parts: ClassVar[list[str]] = [
        'hindcast_embedding_net',
        'forecast_embedding_net',
        'statics_embedding_net',
        'hindcast_lstm',
        'forecast_lstm',
        'handoff_net',
        'handoff_linear',
        'hindcast_head',
        'forecast_head',
    ]

    def __init__(self, cfg: Config):
        super(HandoffForecastLSTM, self).__init__(cfg=cfg)

        self.overlap_output = False
        if any(
            (item if isinstance(item, str) else item[0]) == 'forecast_overlap'
            for item in cfg.regularization
        ):
            self.overlap_output = True
            if cfg.head not in ['regression']:
                raise ValueError('Forecast overlap regularization only works with a regression head.')
           
        self.hindcast_inputs = flatten_feature_list(cfg.hindcast_inputs)
        self.forecast_inputs = flatten_feature_list(cfg.forecast_inputs)
        
        # Determines whether there is an overlap between forecast and hindcast, which,
        # if present, is used for regularization.
        self.overlap = 0
        if cfg.forecast_overlap is not None:
            self.overlap = cfg.forecast_overlap

        # Data sizes for expanding features in the forward pass.
        self.seq_length = cfg.seq_length
        # TODO (future) :: Models assume that all lead times are present up to the longest `lead_time`.
        # Multimet does not require or enforce this assumption.
        self.lead_time = cfg.lead_time

        # Hidden sizes are necessary for setting initial forget gate biases.
        self.hindcast_hidden_size = cfg.hindcast_hidden_size
        self.forecast_hidden_size = cfg.forecast_hidden_size

        # Input embedding layers.
        self.hindcast_embedding_net, hindcast_embedding_output_size = (
            self._build_embedding_net(
                cfg.hindcast_embedding, len(self.hindcast_inputs)
            )
        )
        self.forecast_embedding_net, forecast_embedding_output_size = (
            self._build_embedding_net(
                cfg.forecast_embedding, len(self.forecast_inputs)
            )
        )
        self.statics_embedding_net, statics_embedding_output_size = (
            self._build_embedding_net(
                cfg.statics_embedding, len(cfg.static_attributes)
            )
        )

        # Time series layers.
        self.hindcast_lstm = nn.LSTM(
            input_size=hindcast_embedding_output_size + statics_embedding_output_size,
            hidden_size=cfg.hindcast_hidden_size,
            batch_first=True
        )
        self.forecast_lstm = nn.LSTM(
            input_size=forecast_embedding_output_size + statics_embedding_output_size,
            hidden_size=cfg.forecast_hidden_size,
            batch_first=True
        )

        # State handoff layer.
        self.handoff_net = FC(
            input_size=self.hindcast_hidden_size * 2,
            hidden_sizes=cfg.state_handoff_network.hiddens,
            activation=cfg.state_handoff_network.activation,
            dropout=cfg.state_handoff_network.dropout,
            xavier_init=FC_XAVIER in cfg.weight_init_opts,
        )
        self.handoff_linear = FC(
            input_size=cfg.state_handoff_network.hiddens[-1],
            hidden_sizes=[self.forecast_hidden_size * 2],
            activation='linear',
            dropout=0.0,
            xavier_init=FC_XAVIER in cfg.weight_init_opts,
        )

        # Head layers.
        self.dropout = nn.Dropout(p=cfg.output_dropout)
        self.hindcast_head = get_head(
            cfg=cfg, n_in=self.hindcast_hidden_size, n_out=self.output_size
        )
        self.forecast_head = get_head(
            cfg=cfg, n_in=self.forecast_hidden_size, n_out=self.output_size
        )

        lstm_init(
            lstms=[self.hindcast_lstm, self.forecast_lstm],
            forget_bias=cfg.initial_forget_bias,
            weight_opts=cfg.weight_init_opts,
        )

    def _build_embedding_net(
        self, embedding_spec: EmbeddingSpec | None, input_size: int
    ) -> tuple[nn.Module, int]:
        """Build an FC embedding layer or pass-through Identity layer."""
        if embedding_spec is not None:
            net = self._create_fc(
                embedding_spec=embedding_spec, input_size=input_size
            )
            return net, net.output_size
        return nn.Identity(input_size, input_size), input_size

    def _embed_inputs(
        self, data: dict[str, torch.Tensor | dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed dynamic and static inputs and concatenate static context."""
        hindcast_features = _concat_dynamic_features(
            data['x_d_hindcast'], keys=self.hindcast_inputs
        )
        forecast_features = _concat_dynamic_features(
            data['x_d_forecast'], keys=self.forecast_inputs
        )
        statics_embeddings = self.statics_embedding_net(data['x_s'])
        hindcast_embeddings = self.hindcast_embedding_net(hindcast_features)
        forecast_embeddings = self.forecast_embedding_net(forecast_features)

        def _with_statics(emb: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                [
                    emb,
                    statics_embeddings.unsqueeze(1).expand(-1, emb.size(1), -1),
                ],
                dim=-1,
            )

        return (
            _with_statics(hindcast_embeddings),
            _with_statics(forecast_embeddings),
        )

    def _run_hindcast_and_handoff(
        self,
        hindcast_embeddings: torch.Tensor,
        hindcast_initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]:
        """Run hindcast spinup/overlap LSTMs and state handoff safely."""
        if self.overlap > 0:
            spinup_embeddings = hindcast_embeddings[:, : -self.overlap]
            overlap_embeddings = hindcast_embeddings[:, -self.overlap :]
        else:
            spinup_embeddings = hindcast_embeddings
            overlap_embeddings = hindcast_embeddings[:, 0:0, :]

        batch_size = hindcast_embeddings.size(0)
        device = hindcast_embeddings.device
        dtype = hindcast_embeddings.dtype
        if spinup_embeddings.size(1) > 0:
            spinup, (h_hindcast, c_hindcast) = (
                self.hindcast_lstm(spinup_embeddings, hindcast_initial_state)
                if hindcast_initial_state is not None
                else self.hindcast_lstm(spinup_embeddings)
            )
        else:
            spinup = torch.empty(
                batch_size,
                0,
                self.hindcast_hidden_size,
                device=device,
                dtype=dtype,
            )
            if hindcast_initial_state is not None:
                h_hindcast, c_hindcast = hindcast_initial_state
            else:
                h_hindcast = torch.zeros(
                    1,
                    batch_size,
                    self.hindcast_hidden_size,
                    device=device,
                    dtype=dtype,
                )
                c_hindcast = torch.zeros(
                    1,
                    batch_size,
                    self.hindcast_hidden_size,
                    device=device,
                    dtype=dtype,
                )

        if overlap_embeddings.size(1) > 0:
            hindcast_overlap, (h_hind_final, c_hind_final) = self.hindcast_lstm(
                overlap_embeddings, (h_hindcast, c_hindcast)
            )
        else:
            hindcast_overlap = torch.empty(
                batch_size,
                0,
                self.hindcast_hidden_size,
                device=device,
                dtype=dtype,
            )
            h_hind_final, c_hind_final = h_hindcast, c_hindcast

        x = self.handoff_net(torch.cat([h_hindcast, c_hindcast], -1))
        h_handoff, c_handoff = self.handoff_linear(x).chunk(2, -1)
        handoff_state = (h_handoff.contiguous(), c_handoff.contiguous())
        return (
            spinup,
            hindcast_overlap,
            (h_hind_final, c_hind_final),
            handoff_state,
        )

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Perform a forward pass on the EncoderDecoderForecastLSTM model.

        Parameters
        ----------
        data : dict[str, torch.Tensor]
            Dictionary, containing input features as key-value pairs.

        Returns
        -------
        dict[str, torch.Tensor]
            Model outputs as a dictionary.
                - `y_hat`: model predictions of shape [batch size, sequence length, number of target variables]..
                - `y_hindcast_overlap`: Output sequence from hindcast model used for regularization
                    [batch size, overlap_sequence length, number of target variables].
                - `y_forecast_overlap`: Output sequence from forecast model used for regularization
                    [batch size, overlap_sequence length, number of target variables].
        """
        hindcast_embeddings, forecast_embeddings = self._embed_inputs(data)
        hindcast_initial_state, forecast_initial_state = (
            self._decode_preloaded_lstm_states(
                device=forecast_embeddings.device,
                dtype=forecast_embeddings.dtype,
            )
        )

        t_hind = hindcast_embeddings.size(1)
        if forecast_initial_state is not None and 0 < t_hind <= self.overlap:
            raise ValueError(
                'HandoffForecastLSTM with a preloaded hot-start state requires '
                'seq_length == 0 or seq_length > forecast_overlap '
                f'(got {t_hind} hindcast steps with '
                f'forecast_overlap={self.overlap}).'
            )

        # Even if overlap > 0, if seq_length == 0 on a hot start we have 0
        # hindcast elements and bypass spinup processing completely.
        if forecast_initial_state is not None and t_hind == 0:
            empty_hind = torch.empty(
                hindcast_embeddings.size(0),
                0,
                self.hindcast_hidden_size,
                device=hindcast_embeddings.device,
                dtype=hindcast_embeddings.dtype,
            )
            spinup = empty_hind
            hindcast_overlap = empty_hind
            h_handoff, c_handoff = forecast_initial_state
            if self.lead_time > 0:
                if forecast_embeddings.size(1) > self.lead_time:
                    forecast_embeddings = forecast_embeddings[
                        :, -self.lead_time :, :
                    ]
            else:
                forecast_embeddings = forecast_embeddings[:, 0:0, :]
        else:
            spinup, hindcast_overlap, _, (h_handoff, c_handoff) = (
                self._run_hindcast_and_handoff(
                    hindcast_embeddings, hindcast_initial_state
                )
            )

        # Run the forecast LSTM.
        # If hot start, forecast_embeddings is just the lead_time (no overlap),
        # so we just run it directly on the state.
        # But if it's cold start, forecast_embeddings has overlap + lead_time,
        # and runs from the h_handoff (which is from BEFORE overlap).
        if forecast_embeddings.size(1) > 0:
            forecast, _ = self.forecast_lstm(
                forecast_embeddings, (h_handoff, c_handoff)
            )
        else:
            forecast = torch.empty(
                forecast_embeddings.size(0),
                0,
                self.forecast_hidden_size,
                device=forecast_embeddings.device,
                dtype=forecast_embeddings.dtype,
            )

        # Run head layers.
        y_spinup = self.hindcast_head(self.dropout(spinup))
        y_hindcast_overlap = self.hindcast_head(self.dropout(hindcast_overlap))
        y_forecast = self.forecast_head(self.dropout(forecast))

        # Build the full sequence and pull the last `seq_length` timesteps.
        output = {
            key: torch.cat(
                [
                    y_spinup[key],
                    y_hindcast_overlap[key],
                    y_forecast[key][:, -self.lead_time :, :]
                    if self.lead_time > 0
                    else y_forecast[key][:, 0:0, :],
                ],
                dim=1,
            )[:, -self.seq_length :, :]
            for key in y_forecast
        }

        if self.overlap_output:
            y_forecast_overlap = (
                y_forecast['y_hat'][:, : -self.lead_time, :]
                if self.lead_time > 0
                else y_forecast['y_hat']
            )
            output.update(
                {
                    'y_hindcast_overlap': y_hindcast_overlap['y_hat'],
                    'y_forecast_overlap': y_forecast_overlap,
                }
            )

        return output

    @torch.no_grad()
    def save_state(
        self,
        data: dict[str, torch.Tensor | dict[str, torch.Tensor]],
        path: str | Path,
    ) -> None:
        """Perform a partial forward pass and save state for a hot start at path.

        Parameters
        ----------
        data : dict[str, torch.Tensor | dict[str, torch.Tensor]]
            Dictionary containing input features as key-value pairs.
        path : str | Path
            The file path where the state should be saved (.npz or .csv format).
        """
        hindcast_embeddings, forecast_embeddings = self._embed_inputs(data)
        device = forecast_embeddings.device
        dtype = forecast_embeddings.dtype
        hindcast_initial_state, forecast_initial_state = (
            self._decode_preloaded_lstm_states(device=device, dtype=dtype)
        )
        t_hind = hindcast_embeddings.size(1)
        if forecast_initial_state is not None and 0 < t_hind <= self.overlap:
            raise ValueError(
                'HandoffForecastLSTM with a preloaded hot-start state requires '
                'seq_length == 0 or seq_length > forecast_overlap '
                f'(got {t_hind} hindcast steps with '
                f'forecast_overlap={self.overlap}).'
            )
        if forecast_initial_state is not None and t_hind == 0:
            batch_size = forecast_embeddings.size(0)
            hind_final = hindcast_initial_state or (
                torch.zeros(
                    self.hindcast_lstm.num_layers,
                    batch_size,
                    self.hindcast_hidden_size,
                    device=device,
                    dtype=dtype,
                ),
                torch.zeros(
                    self.hindcast_lstm.num_layers,
                    batch_size,
                    self.hindcast_hidden_size,
                    device=device,
                    dtype=dtype,
                ),
            )
            self._save_lstm_state(hind_final, forecast_initial_state, path)
            return

        _, _, hind_final, handoff_state = self._run_hindcast_and_handoff(
            hindcast_embeddings, hindcast_initial_state
        )
        overlap_embeddings_forecast = (
            forecast_embeddings[:, : self.overlap, :]
            if self.overlap > 0
            else forecast_embeddings[:, 0:0, :]
        )
        if overlap_embeddings_forecast.size(1) > 0:
            _, fore_final = self.forecast_lstm(
                overlap_embeddings_forecast, handoff_state
            )
        else:
            fore_final = handoff_state

        self._save_lstm_state(hind_final, fore_final, path)

    def load_state_from_disk(self, path: str | Path) -> None:
        """Pre-load a hot start state file from disk into memory."""
        self._load_lstm_state_from_disk(path)
