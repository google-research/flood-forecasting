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

"""Utility helpers for OpenHydroNet."""

from __future__ import annotations

import contextlib
import numbers
import os
import re
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openhydronet.utils.safety import (
    assert_no_symlink_components,
    open_nofollow_regular_fd,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    import torch

__all__ = [
    'autocast_disabled',
    'move_batch_to_device',
    'resolve_checkpoint',
    'resolve_device',
    'safe_torch_load',
]

_CHECKPOINT_EPOCH_RE = re.compile(r'model_epoch(\d+)\.pt')


def resolve_device(device: str | None) -> torch.device:
    """Resolve a device string (or ``None`` for auto) to ``torch.device``."""
    import torch  # noqa: PLC0415

    if device is not None:
        if device == 'cuda':
            gpu_id = 0
            resolved = 'cuda:0'
        elif device.startswith('cuda:'):
            raw_id = device[len('cuda:') :]
            if not raw_id.isascii() or not raw_id.isdigit():
                raise ValueError(
                    f'Invalid CUDA device specification: {device!r}. '
                    'Expected "cuda" or "cuda:<non-negative int>".'
                )
            gpu_id = int(raw_id)
            resolved = f'cuda:{gpu_id}'
        elif device == 'mps':
            if torch.backends.mps.is_available():
                return torch.device('mps')
            raise RuntimeError('MPS device is not available.')
        elif device == 'cpu':
            return torch.device('cpu')
        else:
            raise ValueError(
                f'Unknown device {device!r}. '
                'Expected "cpu", "mps", "cuda", or "cuda:<index>".'
            )
        if gpu_id >= torch.cuda.device_count():
            raise RuntimeError(f'This machine does not have GPU #{gpu_id} ')
        return torch.device(resolved)

    if torch.cuda.is_available():
        return torch.device('cuda:0')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _validate_predict_last_n(value: object) -> int:
    """Return ``value`` as int if it is a non-bool integer ``>= 1``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        # Repo convention: ValueError also for type problems.
        raise ValueError(  # noqa: TRY004
            'predict_last_n must be an integer, got '
            f'{value!r} of type {type(value).__name__}.'
        )
    if value < 1:
        raise ValueError(f'predict_last_n must be >= 1, got {value}.')
    return int(value)


@contextlib.contextmanager
def autocast_disabled(device_type: str) -> Iterator[None]:
    """Disable AMP autocast when supported for ``device_type``."""
    import torch  # noqa: PLC0415

    if torch.amp.is_autocast_available(device_type):
        with torch.amp.autocast(device_type=device_type, enabled=False):
            yield
    else:
        yield


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> None:
    """Move all tensors (and nested tensor dicts) in ``batch`` to ``device``."""
    import torch  # noqa: PLC0415

    for key, val in batch.items():
        if isinstance(val, torch.Tensor):
            batch[key] = val.to(device)
        elif isinstance(val, dict):
            for sub_key, sub_val in val.items():
                if isinstance(sub_val, torch.Tensor):
                    val[sub_key] = sub_val.to(device)


def resolve_checkpoint(
    run_dir: Path,
    *,
    epoch: int | None = None,
    label: str = 'run_dir',
) -> tuple[int, Path, Path]:
    """Resolve ``(epoch, weight_path, optimizer_path)`` in ``run_dir``.

    Matches ``model_epoch<digits>.pt`` numerically so 4-digit epochs (e.g.
    ``model_epoch1000.pt``) sort after ``model_epoch999.pt`` and map to the
    exact matching ``optimizer_state_epoch<digits>.pt`` filename.
    """
    candidates: list[tuple[int, str, Path]] = []
    for path in run_dir.glob('model_epoch*.pt'):
        match = _CHECKPOINT_EPOCH_RE.fullmatch(path.name)
        if match:
            epoch_str = match.group(1)
            candidates.append((int(epoch_str), epoch_str, path))

    if epoch is not None:
        matched = [c for c in candidates if c[0] == epoch]
        if matched:
            ep, ep_str, weight_path = matched[-1]
        else:
            ep = epoch
            ep_str = f'{epoch:03d}'
            weight_path = run_dir / f'model_epoch{ep_str}.pt'
            if not weight_path.exists():
                raise FileNotFoundError(
                    f'No checkpoint for epoch {epoch} found at {weight_path}.'
                )
    else:
        if not candidates:
            raise FileNotFoundError(
                f"No 'model_epoch*.pt' checkpoint files found in {label} "
                f'({run_dir}). Verify {label} or set checkpoint_path '
                'explicitly.'
            )
        ep, ep_str, weight_path = max(candidates, key=lambda c: c[0])

    optimizer_path = run_dir / f'optimizer_state_epoch{ep_str}.pt'
    return ep, weight_path, optimizer_path


def safe_torch_load(
    path: str | Path,
    map_location: str | torch.device | None = None,
) -> Any:  # noqa: ANN401
    """Load a PyTorch checkpoint with ``weights_only=True``.

    This wrapper additionally rejects TorchScript archives before invoking
    ``torch.load``. On PyTorch <= 2.5.1, ``torch.load`` dispatches TorchScript
    zips to ``torch.jit.load`` before honouring ``weights_only=True``
    (CVE-2025-32434), allowing attacker-authored ``__setstate__`` code inside an
    untrusted checkpoint to execute. This project only saves plain
    ``state_dict`` checkpoints, so a TorchScript archive on a checkpoint path is
    always rejected.

    Parameters
    ----------
    path : str | Path
        Filesystem path to the checkpoint.
    map_location : str | torch.device | None, optional
        Passed through to ``torch.load``.

    Returns
    -------
    Any
        The loaded checkpoint state dict.

    Raises
    ------
    ValueError
        If ``path`` is a TorchScript archive.
    """
    checkpoint_path = assert_no_symlink_components(
        Path(path), label='checkpoint path'
    )
    fd = open_nofollow_regular_fd(checkpoint_path)
    try:
        fp = os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise
    with fp:
        if zipfile.is_zipfile(fp):
            fp.seek(0)
            with zipfile.ZipFile(fp) as zf:
                names = zf.namelist()
            if any(
                name == 'constants.pkl' or name.endswith('/constants.pkl')
                for name in names
            ):
                raise ValueError(
                    f'{checkpoint_path} is a TorchScript archive, not a '
                    'state_dict checkpoint. Refusing to load (CVE-2025-32434).'
                )
        fp.seek(0)
        import torch  # noqa: PLC0415

        return torch.load(fp, map_location=map_location, weights_only=True)
