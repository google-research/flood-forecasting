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

import numbers
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from openhydronet.model.datautils.scaler import Scaler
from openhydronet.model.utils import cmal_deterministic
from openhydronet.model.utils.config import Config

if TYPE_CHECKING:
    from openhydronet.model.modelzoo.basemodel import BaseModel

_SUPPORTED_SAMPLING_HEADS = ('cmal', 'cmal_deterministic')
_SUPPORTED_NEGATIVE_MODES = ('none', 'clip', 'truncate')


def _validate_predict_last_n(value: object) -> int:
    """Ensure ``predict_last_n`` is a positive integer before negative slicing."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(
            f'predict_last_n must be an integer >= 1, got {value!r}.'
        )
    if value < 1:
        raise ValueError(f'predict_last_n must be >= 1, got {value}.')
    return int(value)


def sample_pointpredictions(
    model: 'BaseModel',
    data: dict[str, torch.Tensor],
    n_samples: int,
    scaler: Scaler,
    *,
    outputs: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Point prediction samplers for the different uncertainty estimation approaches.

    This function provides different point sampling functions for the supported uncertainty estimation approaches
    (e.g. Countable Mixtures of Asymmetric Laplacians (CMAL)).

    There are also options to handle negative point prediction samples that arise while sampling from the uncertainty
    estimates. This functionality currently supports (a) 'clip' for directly clipping values at zero and
    (b) 'truncate' for resampling values that are below zero.

    Parameters
    ----------
    model : BaseModel
        The OpenHydroNet model to sample from.
    data : dict[str, torch.Tensor]
        Dictionary, containing input features as key-value pairs.
    n_samples : int
        The number of point prediction samples that should be created.
    scaler : Scaler
        Scaler of the run.
    outputs, optional
        Model forward result

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary, containing the sampled model outputs for the `predict_last_n` (config argument) time steps.
    """

    if model.cfg.head.lower() == 'cmal':
        samples = sample_cmal(model, data, n_samples, scaler, outputs=outputs)
    elif model.cfg.head.lower() == 'cmal_deterministic':
        samples = sample_cmal_deterministic(
            model, data, scaler, outputs=outputs
        )
    else:
        raise NotImplementedError(
            f'Sampling mode not supported for head {model.cfg.head!r}. '
            f'Supported heads: {list(_SUPPORTED_SAMPLING_HEADS)}.'
        )

    return samples


def _subset_target(
    parameter: torch.Tensor, n_target: int, steps: int
) -> torch.Tensor:
    """Return the slice of ``parameter`` corresponding to ``n_target``."""
    start = n_target * steps
    return parameter[:, :, start : start + steps]


def _check_head(cfg: Config, expected: str) -> None:
    """Validate that ``cfg.head`` matches ``expected`` (case-insensitive)."""
    if cfg.head.lower() != expected:
        raise NotImplementedError(
            f'{expected} sampling is not supported for head {cfg.head!r} '
            f'(expected {expected!r}).'
        )


def _calc_normalized_zero_thresholds(
    scaler: Scaler,
    targets: list[str],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Calculate the normalized zero value threshold for target vars.

    Extract 'center' and 'scale' params for each target var from scaler
    and return -center/scale via tensors (gpu).
    """
    parameter = ['center', 'scale']
    params = [scaler.scaler[e].sel(parameter=parameter).data for e in targets]
    centers, scales = zip(*params, strict=True)
    centers = torch.tensor(centers, device=device, dtype=dtype)
    scales = torch.tensor(scales, device=device, dtype=dtype)
    return -(centers / scales)


def _handle_negative_values(
    cfg: Config,
    values: torch.Tensor,
    sample_values: Callable | None,
    normalized_zero: torch.Tensor,
) -> torch.Tensor:
    """Apply ``cfg.negative_sample_handling`` ('none', 'clip', or 'truncate').

    See ``Config.negative_sample_handling`` for full clipping semantics.
    When ``sample_values`` is ``None`` (deterministic summaries), ``'truncate'``
    is a no-op because summary quantiles cannot be resampled.
    """
    match (cfg.negative_sample_handling or '').lower():
        case 'clip':
            return torch.clamp(values, min=normalized_zero)
        case 'truncate':
            if sample_values is None:
                return values
            values_smaller_zero = values < normalized_zero
            try_count = 0
            while torch.any(values_smaller_zero.flatten()):
                values[values_smaller_zero] = sample_values(values_smaller_zero)
                values_smaller_zero = values < normalized_zero
                try_count += 1
                if try_count >= cfg.negative_sample_max_retries:
                    break
            return values
        case '' | 'none':
            return values
        case _:
            raise NotImplementedError(
                f'Option {cfg.negative_sample_handling!r} is not supported '
                f'for handling negative samples. Supported modes: '
                f'{list(_SUPPORTED_NEGATIVE_MODES)}.'
            )


def _sample_asymmetric_laplacians(
    ids: torch.Tensor,
    m_sub: torch.Tensor,
    b_sub: torch.Tensor,
    t_sub: torch.Tensor,
) -> torch.Tensor:
    """Sample asymmetric Laplacians for entries selected by boolean mask ``ids``."""
    out_dtype = m_sub.dtype
    m_sub_ids = m_sub[ids]
    b_sub_ids = b_sub[ids]
    t_sub_ids = t_sub[ids]
    if out_dtype in (torch.float16, torch.bfloat16):
        m_sub_ids = m_sub_ids.float()
        b_sub_ids = b_sub_ids.float()
        t_sub_ids = t_sub_ids.float()
    finfo = torch.finfo(m_sub_ids.dtype)
    # Clamp away from 0 and 1 so log(prob / tau) and log((1 - prob) / (1 - tau))
    # never produce -inf even if rand_like draws exact 0.0.
    prob = torch.rand_like(m_sub_ids).clamp(
        min=finfo.tiny, max=1.0 - finfo.eps
    )
    tau_eps = max(1e-6, float(finfo.eps))
    t_sub_ids = torch.clamp(t_sub_ids, min=tau_eps, max=1.0 - tau_eps)
    t_sub_ids_c = 1.0 - t_sub_ids
    values = torch.where(
        prob < t_sub_ids,  # needs to be in accordance with the loss
        m_sub_ids + ((b_sub_ids * torch.log(prob / t_sub_ids)) / t_sub_ids_c),
        m_sub_ids
        - ((b_sub_ids * torch.log((1.0 - prob) / t_sub_ids_c)) / t_sub_ids),
    )
    if out_dtype in (torch.float16, torch.bfloat16):
        limit = torch.finfo(out_dtype).max
        values = values.clamp(min=-limit, max=limit).to(out_dtype)
    return values.flatten()


def sample_cmal_deterministic(
    model: 'BaseModel',
    data: dict[str, torch.Tensor],
    scaler: Scaler,
    *,
    outputs: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Generate 10 deterministic CMAL summary points (mean + 9 quantiles).

    Applies ``cfg.negative_sample_handling`` (``'clip'`` floors at physical
    zero; ``'truncate'`` is a no-op for deterministic summaries).

    Parameters
    ----------
    model : BaseModel
        A model with a ``cmal_deterministic`` head.
    data : dict[str, torch.Tensor]
        Dictionary containing input features as key-value pairs.
    scaler : Scaler
        Scaler of the run.
    outputs : dict[str, torch.Tensor] | None, optional
        Optional cached model forward result.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with ``'y_hat'`` of shape
        ``[batch_size, predict_last_n, 1, 10]``.
    """
    cfg = model.cfg
    _check_head(cfg, 'cmal_deterministic')
    if len(cfg.target_variables) != 1:
        raise NotImplementedError(
            'cmal_deterministic sampling currently supports only a single '
            f'target variable, got {len(cfg.target_variables)}.'
        )

    pred = outputs if outputs is not None else model(data)
    predict_last_n = _validate_predict_last_n(cfg.predict_last_n)
    mu, b, tau, pi = (
        pred[k][:, -predict_last_n:, :] for k in ('mu', 'b', 'tau', 'pi')
    )
    pi_sum = pi.sum(dim=-1, keepdim=True)
    pi = torch.where(pi_sum > 0, pi / pi_sum, pi)

    values = cmal_deterministic.generate_predictions(mu, b, tau, pi)

    normalized_zeros = _calc_normalized_zero_thresholds(
        scaler=scaler,
        targets=cfg.target_variables,
        device=mu.device,
        dtype=mu.dtype,
    )
    # Element 0 is the mixture mean; clipping floors E[X] at physical zero.
    values = _handle_negative_values(
        cfg,
        values,
        sample_values=None,
        normalized_zero=normalized_zeros[0],
    )
    return {'y_hat': values.unsqueeze(2)}


def sample_cmal(
    model: 'BaseModel',
    data: dict[str, torch.Tensor],
    n_samples: int,
    scaler: Scaler,
    *,
    outputs: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Sample point predictions from a CMAL head.

    Generates ``n_samples`` point draws per timestep from the predicted
    Countable Mixture of Asymmetric Laplacians [#]_. Supports ``'clip'`` and
    ``'truncate'`` via ``cfg.negative_sample_handling``.

    Parameters
    ----------
    model : BaseModel
        A model with a ``cmal`` head.
    data : dict[str, torch.Tensor]
        Dictionary containing input features as key-value pairs.
    n_samples : int
        Number of samples to generate per input sequence.
    scaler : Scaler
        Scaler of the run.
    outputs : dict[str, torch.Tensor] | None, optional
        Optional cached model forward result.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with ``'y_hat'`` of shape
        ``[batch_size, predict_last_n, n_targets, n_samples]``.

    References
    ----------
    .. [#] D. Klotz, F. Kratzert, M. Gauch, A. K. Sampson, G. Klambauer,
        S. Hochreiter, and G. Nearing: Uncertainty Estimation with Deep
        Learning for Rainfall-Runoff Modelling. arXiv:2012.14295, 2020.
    """
    cfg = model.cfg
    _check_head(cfg, 'cmal')
    pred = outputs if outputs is not None else model(data)

    predict_last_n = _validate_predict_last_n(cfg.predict_last_n)
    m, b, t, p = (
        pred[k][:, -predict_last_n:, :] for k in ('mu', 'b', 'tau', 'pi')
    )
    normalized_zeros = _calc_normalized_zero_thresholds(
        scaler=scaler,
        targets=cfg.target_variables,
        device=m.device,
        dtype=m.dtype,
    )

    sample_points = []
    for nth_target in range(len(cfg.target_variables)):
        m_target, b_target, t_target, p_target = (
            _subset_target(param, nth_target, cfg.n_distributions)
            for param in (m, b, t, p)
        )
        if not (
            m_target.shape
            == b_target.shape
            == t_target.shape
            == p_target.shape
        ):
            raise ValueError(
                'CMAL parameter shapes must match across mu, b, tau, and pi; '
                f'got {m_target.shape}, {b_target.shape}, {t_target.shape}, '
                f'{p_target.shape}.'
            )
        batch_size, time_steps, n_dist = m_target.shape

        # Expand to [batch, sample, time, dist] views without extra allocation.
        m_exp, b_exp, t_exp, p_exp = (
            param.unsqueeze(1).expand(-1, n_samples, -1, -1)
            for param in (m_target, b_target, t_target, p_target)
        )

        # Replace non-finite or non-positive mixture weight rows with uniform
        # weights for Categorical, then restore NaNs on those positions.
        p_invalid_row = (
            ~torch.isfinite(p_exp).all(dim=-1, keepdim=True)
            | (p_exp < 0).any(dim=-1, keepdim=True)
            | (p_exp.sum(dim=-1, keepdim=True) <= 0)
        )
        p_safe = torch.where(
            p_invalid_row, torch.ones_like(p_exp) / n_dist, p_exp
        )

        choices = torch.distributions.Categorical(probs=p_safe).sample()
        choice_idx = choices.unsqueeze(-1)
        m_sub, b_sub, t_sub = (
            torch.gather(param, dim=3, index=choice_idx).squeeze(-1)
            for param in (m_exp, b_exp, t_exp)
        )

        def sample_values(
            ids: torch.Tensor,
            m_s: torch.Tensor = m_sub,
            b_s: torch.Tensor = b_sub,
            t_s: torch.Tensor = t_sub,
        ) -> torch.Tensor:
            return _sample_asymmetric_laplacians(ids, m_s, b_s, t_s)

        values_unbound = sample_values(
            ids=torch.ones_like(m_sub, dtype=torch.bool)
        ).reshape(batch_size, n_samples, time_steps)
        values_unbound[p_invalid_row.squeeze(-1)] = torch.nan

        values = _handle_negative_values(
            cfg,
            values_unbound,
            sample_values=sample_values,
            normalized_zero=normalized_zeros[nth_target],
        )
        # Reorder [batch, sample, time] -> [batch, time, sample]
        sample_points.append(values.permute(0, 2, 1))

    # Stack targets at dim 2: [batch, time, target, sample].
    return {'y_hat': torch.stack(sample_points, dim=2)}
