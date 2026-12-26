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


import csv
import io
import math
import os
import re
import stat
import uuid
import zipfile
import zlib
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar, TextIO

import numpy as np
import torch
import torch.nn as nn

from openhydronet.model.datautils.scaler import Scaler, resolve_scaler_dir
from openhydronet.model.modelzoo.fc import FC
from openhydronet.model.utils.config import Config, EmbeddingSpec, WeightInitOpt
from openhydronet.model.utils.samplingutils import sample_pointpredictions
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    read_nofollow_regular_bytes,
)

_STATE_TENSOR_NDIM = 3
_MAX_STATE_FILE_BYTES = 64 * 1024 * 1024
_NPZ_CHUNK_BYTES = 65536
_MAX_FLOAT_ITEMSIZE = 8
_STATE_CSV_COLUMNS: tuple[str, ...] = (
    'state',
    'layer',
    'batch',
    'unit',
    'value',
)
_NON_NEG_INT_RE = re.compile(r'^[0-9]+\Z')
_FINITE_FLOAT_RE = re.compile(
    r'^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z'
)
_LSTM_STATE_KEY_PAIRS: tuple[
    tuple[str, tuple[str, str], tuple[str, str]], ...
] = (
    ('hindcast', ('h_hindcast', 'h_hind'), ('c_hindcast', 'c_hind')),
    ('forecast', ('h_forecast', 'h_fore'), ('c_forecast', 'c_fore')),
)
_ALLOWED_LSTM_STATE_KEYS: frozenset[str] = frozenset(
    key
    for _, h_keys, c_keys in _LSTM_STATE_KEY_PAIRS
    for key in (*h_keys, *c_keys)
)


def validate_local_static_attributes_support(
    cfg: Config, model_or_cls: object
) -> None:
    """Raise ValueError if ``local_static_attributes`` is set for an unsupported model."""
    if not cfg.local_static_attributes:
        return
    target = getattr(model_or_cls, '_orig_mod', model_or_cls)
    if not getattr(target, 'supports_local_static_attributes', False):
        cls_name = (
            target.__name__
            if isinstance(target, type)
            else type(target).__name__
        )
        raise ValueError(
            f"Model '{cfg.model}' ({cls_name}) does not support "
            "'local_static_attributes' (only 'mean_embedding_forecast_lstm' "
            'supports them).'
        )


def _read_bounded_zip_member(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    remaining: int,
    max_bytes: int,
    source: Path,
) -> bytes:
    """Read a zip member in bounded chunks enforcing actual decompressed cap."""
    buf = bytearray()
    with zf.open(info, 'r') as member:
        while True:
            chunk = member.read(min(_NPZ_CHUNK_BYTES, remaining - len(buf) + 1))
            if not chunk:
                break
            if len(buf) + len(chunk) > remaining:
                raise ValueError(
                    f'Hot-start state NPZ {source} uncompressed size '
                    f'exceeds maximum allowed size ({max_bytes} bytes).'
                )
            buf.extend(chunk)
    return bytes(buf)


def _read_validated_npy_bytes(
    member_bytes: bytes,
    *,
    member_name: str,
    max_bytes: int,
    source: Path,
) -> np.ndarray:
    """Parse and validate an ``.npy`` header before allocating the array."""
    bio = io.BytesIO(member_bytes)
    version = np.lib.format.read_magic(bio)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(bio)
    elif version == (2, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(bio)
    else:
        raise ValueError(
            f'Unsupported .npy format version {version} for member '
            f'{member_name!r} in {source}.'
        )
    if dtype.hasobject:
        raise ValueError(
            f'Object arrays are not allowed in hot-start NPZ {source} '
            f'(member {member_name!r}).'
        )
    if dtype.itemsize <= 0:
        raise ValueError(
            f'Unsupported zero-width dtype {dtype} for member '
            f'{member_name!r} in {source}.'
        )
    if not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0
        for dim in shape
    ):
        raise ValueError(
            f'Invalid array shape {shape!r} for member {member_name!r} '
            f'in {source}.'
        )
    payload_offset = bio.tell()
    actual_payload = len(member_bytes) - payload_offset
    expected_payload = math.prod(shape) * dtype.itemsize
    if expected_payload > max_bytes:
        raise ValueError(
            f'Hot-start state NPZ {source} array {member_name!r} declared '
            f'payload size ({expected_payload} bytes) exceeds maximum allowed '
            f'size ({max_bytes} bytes).'
        )
    if expected_payload != actual_payload:
        raise ValueError(
            f'Truncated or mismatched .npy payload for member {member_name!r} '
            f'in {source}: header expects {expected_payload} bytes for shape '
            f'{shape} and dtype {dtype}, got {actual_payload} bytes.'
        )
    order = 'F' if fortran_order else 'C'
    return (
        np.frombuffer(member_bytes, dtype=dtype, offset=payload_offset)
        .reshape(shape, order=order)
        .copy()
    )


def _validate_and_normalize_state_array(
    arr: np.ndarray, slot_name: str, path: str | Path
) -> np.ndarray:
    """Validate dtype/rank/finiteness and normalize byte order to native."""
    if not (
        np.issubdtype(arr.dtype, np.floating)
        or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(
            f'Hot-start state array {slot_name!r} in {path} must '
            f'have a real numeric dtype, got {arr.dtype}.'
        )
    if arr.dtype.kind == 'f' and arr.dtype.itemsize > _MAX_FLOAT_ITEMSIZE:
        raise ValueError(
            f'Hot-start state array {slot_name!r} in {path} uses unsupported '
            f'extended-precision float dtype {arr.dtype}.'
        )
    if not 1 <= arr.ndim <= _STATE_TENSOR_NDIM:
        raise ValueError(
            f'Hot-start state array {slot_name!r} in {path} must '
            f'have 1 to {_STATE_TENSOR_NDIM} dimensions, got '
            f'shape {arr.shape}.'
        )
    native = (
        arr
        if arr.dtype.isnative
        else arr.astype(arr.dtype.newbyteorder('='), copy=True)
    )
    with np.errstate(over='ignore'):
        arr_f32 = native.astype(np.float32, copy=False)
    if not (np.isfinite(native).all() and np.isfinite(arr_f32).all()):
        raise ValueError(
            f'Hot-start state array {slot_name!r} in {path} '
            'contains non-finite or float32-overflowing values.'
        )
    return native


def _read_npz_archive_members(
    zf: zipfile.ZipFile, *, max_bytes: int, source: Path
) -> dict[str, np.ndarray]:
    """Read and validate all ``.npy`` members of an open ``.npz`` archive."""
    infos = zf.infolist()
    total_uncompressed = sum(info.file_size for info in infos)
    if total_uncompressed > max_bytes:
        raise ValueError(
            f'Hot-start state NPZ {source} uncompressed size '
            f'({total_uncompressed} bytes) exceeds maximum allowed '
            f'size ({max_bytes} bytes).'
        )
    arrays: dict[str, np.ndarray] = {}
    total_read = 0
    for info in infos:
        if info.is_dir():
            raise ValueError(
                f'Unexpected directory entry {info.filename!r} in '
                f'hot-start NPZ {source}.'
            )
        key = info.filename.removesuffix('.npy')
        if key in arrays:
            raise ValueError(
                f'Duplicate array entry {key!r} in hot-start NPZ {source}.'
            )
        member_bytes = _read_bounded_zip_member(
            zf,
            info,
            remaining=max_bytes - total_read,
            max_bytes=max_bytes,
            source=source,
        )
        total_read += len(member_bytes)
        arrays[key] = _read_validated_npy_bytes(
            member_bytes,
            member_name=info.filename,
            max_bytes=max_bytes,
            source=source,
        )
    return arrays


def _read_state_bytes(source: Path) -> bytes:
    """Read a regular non-symlink hot-start state file with a size bound."""
    try:
        return read_nofollow_regular_bytes(
            source,
            max_bytes=_MAX_STATE_FILE_BYTES,
            label='hot-start state',
        )
    except FileNotFoundError:
        raise FileNotFoundError(
            f'Hot-start state file not found: {source}'
        ) from None
    except ValueError as exc:
        if 'symlink' in str(exc).lower():
            raise ValueError(
                f'Refusing to load hot-start state from symlink: {source}'
            ) from exc
        if not source.is_symlink() and source.is_dir():
            raise IsADirectoryError(
                f'Hot-start state path is a directory: {source}'
            ) from exc
        raise


class BaseModel(nn.Module):
    """Abstract base model class, don't use this class for model training.

    Use subclasses of this class for training/evaluating different models, e.g.
    ``HandoffForecastLSTM`` or ``MeanEmbeddingForecastLSTM``. Refer to
    :doc:`Documentation/Modelzoo </usage/models>` for a full list of available
    models and how to integrate a new model.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    """

    # specify submodules of the model that can later be used for finetuning. Names must match class attributes
    module_parts: ClassVar[list[str]] = []

    # Per-product ModuleDict attribute names that may gain new product keys
    # during fine-tuning.
    dynamic_embedding_modules: ClassVar[tuple[str, ...]] = ()

    # Names of internal tensors that a data assimilation (DA) procedure may
    # read from the forward output dict and override via the keyword argument
    # `assimilation_overrides={name: tensor}` of `forward`.
    # Models that do not support DA leave this empty.
    supported_assimilation_components: ClassVar[tuple[str, ...]] = ()

    # Whether the model can consume dynamic input tensors containing NaN values
    # (e.g. via masked mean embeddings), enabling training-time input dropout.
    # InputDropout guarantees that every timestep with at least one valid group
    # before dropout retains at least one valid group afterward in each active
    # pool (hindcast window, forecast overlap/horizon, and shared-only groups
    # over the forecast horizon when forecast-only groups also exist). Timesteps
    # that were already all-NaN in the source data remain NaN.
    supports_missing_inputs: ClassVar[bool] = False

    # Sample-filtering `nan_handling_method` values whose admitted NaN patterns
    # this model can safely consume (empty means only strict `None` / `'none'`).
    supported_nan_handling_methods: ClassVar[frozenset[str]] = frozenset()

    # Whether this model consumes `local_static_attributes`.
    supports_local_static_attributes: ClassVar[bool] = False

    def __init__(self, cfg: Config):
        super().__init__()
        validate_local_static_attributes_support(cfg, self)
        self.cfg = cfg
        self.output_size = len(cfg.target_variables)
        if cfg.head.lower() in ['cmal', 'cmal_deterministic']:
            self.output_size *= 4 * cfg.n_distributions
        scaler_dir = resolve_scaler_dir(cfg, is_train=False)
        self._scaler = Scaler(
            scaler_dir=scaler_dir,
            calculate_scaler=False,
        )
        self._preloaded_state = None
        self.newly_initialized_embeddings: set[tuple[str, str]] = set()

    def sample(
        self,
        data: dict[str, torch.Tensor],
        n_samples: int,
        *,
        outputs: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Provides point prediction samples from a probabilistic model.

        This function wraps the `sample_pointpredictions` function, which provides different point sampling functions
        for the different uncertainty estimation approaches. There are also options to handle negative point prediction
        samples that arise while sampling from the uncertainty estimates. They can be controlled via the configuration.


        Parameters
        ----------
        data : dict[str, torch.Tensor]
            Dictionary, containing input features as key-value pairs.
        n_samples : int
            Number of point predictions to sample from the model.
        outputs, optional
            Model forward result

        Returns
        -------
        dict[str, torch.Tensor]
            Sampled point predictions
        """
        return sample_pointpredictions(
            self, data, n_samples, self._scaler, outputs=outputs
        )

    def forward(
        self,
        data: dict[str, torch.Tensor | dict[str, torch.Tensor]],
        *,
        assimilation_overrides: dict[str, torch.Tensor] | None = None,
        assimilation_slice: tuple[int, int] | None = None,
        return_embeddings: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Perform a forward pass.

        Parameters
        ----------
        data : dict[str, torch.Tensor | dict[str, torch.Tensor]]
            Dictionary, containing input features as key-value pairs.
        assimilation_overrides : dict[str, torch.Tensor] | None, optional
            Optional data assimilation (DA) hook: tensors replacing the
            internal components named in `supported_assimilation_components`.
            Models that do not support DA may ignore this argument.
        assimilation_slice : tuple[int, int] | None, optional
            Optional DA hook: ``(start, end)`` time indices on the model time
            axis where a partial-length dynamic override is spliced in. Models
            that do not support DA may ignore this argument.
        return_embeddings : bool, optional
            Optional DA hook: if True, models that support DA additionally
            return their assimilable components in the output dict.

        Returns
        -------
        dict[str, torch.Tensor]
            Model output and potentially any intermediate states and activations as a dictionary.
        """
        raise NotImplementedError

    def validate_assimilation_components(self, names: Iterable[str]) -> None:
        """Raise ValueError for names not in supported_assimilation_components.

        Parameters
        ----------
        names : Iterable[str]
            Names of the components a data assimilation procedure intends to
            override via ``forward(assimilation_overrides=...)``.
        """
        unknown = sorted(
            set(names).difference(self.supported_assimilation_components)
        )
        if unknown:
            msg = (
                f'Model {self.cfg.model!r} does not support data assimilation '
                f'with the configured assimilation_components: '
                f'Unsupported assimilation components {unknown}; '
                f'supported: {list(self.supported_assimilation_components)}'
            )
            raise ValueError(msg)

    def point_prediction(
        self, outputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Deterministic prediction ``[B, T, n_targets]`` from forward outputs.

        Models delegate to their head (see ``BaseHead.point_prediction``).
        Used by data assimilation and other consumers that need a single value
        per time step irrespective of the head type.

        Parameters
        ----------
        outputs : dict[str, torch.Tensor]
            Output dict of ``forward``.

        Returns
        -------
        torch.Tensor
            Point prediction of shape ``[B, T, n_targets]``.
        """
        raise NotImplementedError

    def save_state(
        self,
        data: dict[str, torch.Tensor | dict[str, torch.Tensor]],
        path: str | Path,
    ) -> None:
        """Save the hot start state of the model.

        Default implementation is a no-op for models that do not support state persistence.

        Parameters
        ----------
        data : dict[str, torch.Tensor | dict[str, torch.Tensor]]
            Dictionary containing input features as key-value pairs.
        path : str | Path
            The file path where the state should be saved (.npz or .csv format).
        """
        pass

    def load_state_from_disk(self, path: str | Path) -> None:
        """Pre-load a hot start state file from disk into memory.

        Default implementation is a no-op for models that do not support state persistence.

        Parameters
        ----------
        path : str | Path
            Path to the state file to load (.npz or .csv format).
        """
        pass

    def reset_state(self) -> None:
        """Reset in-memory hot-start state between basins."""
        self._preloaded_state = None

    def _create_fc(self, embedding_spec: EmbeddingSpec, input_size: int) -> FC:
        """Create an FC embedding module from ``embedding_spec``."""
        assert input_size > 0, 'Cannot create embedding layer with input size 0'

        emb_type = embedding_spec.type.lower()
        assert emb_type == 'fc', f'{emb_type=} not supported'

        hiddens = embedding_spec.hiddens
        assert len(hiddens) > 0, 'hiddens must have at least one entry'

        activation = embedding_spec.activation
        assert len(activation) == len(hiddens), (
            'hiddens and activation layers must match'
        )

        return FC(
            input_size=input_size,
            hidden_sizes=hiddens,
            activation=activation,
            dropout=float(embedding_spec.dropout),
            xavier_init=WeightInitOpt.FC_XAVIER in self.cfg.weight_init_opts,
        )

    def _load_lstm_state_from_disk(self, path: str | Path) -> None:
        """Validate and pre-load a hot-start LSTM state file into memory."""
        self._preloaded_state = self._validate_lstm_hot_start_state(
            self._read_state_file(path), path
        )

    def _save_lstm_state(
        self,
        hindcast_state: tuple[torch.Tensor, torch.Tensor],
        forecast_state: tuple[torch.Tensor, torch.Tensor],
        path: str | Path,
    ) -> None:
        """Persist hindcast and forecast LSTM ``(h, c)`` pairs to ``path``."""
        h_hind, c_hind = hindcast_state
        h_fore, c_fore = forecast_state
        self._write_state_file(
            {
                'h_hindcast': h_hind.detach().cpu().numpy(),
                'c_hindcast': c_hind.detach().cpu().numpy(),
                'h_forecast': h_fore.detach().cpu().numpy(),
                'c_forecast': c_fore.detach().cpu().numpy(),
            },
            path,
        )

    def _decode_preloaded_lstm_states(
        self, *, device: torch.device, dtype: torch.dtype
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """Convert preloaded hot-start numpy arrays to 3D ``(h, c)`` tuples."""
        if getattr(self, '_preloaded_state', None) is None:
            return None, None
        return self._decode_preloaded_lstm_states_eager(
            device=device, dtype=dtype
        )

    @torch.compiler.disable
    def _decode_preloaded_lstm_states_eager(
        self, *, device: torch.device, dtype: torch.dtype
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """Read and decode ``_preloaded_state`` outside ``torch.compile``.

        Reading ``self._preloaded_state`` only inside this disabled helper
        prevents Dynamo from realizing the dict's numpy arrays across the graph
        break (which triggers ``from_numpy`` dispatch-key guard failures under
        ``torch.inference_mode()``), while keeping the non-hot-start path free
        of graph breaks.
        """
        state = getattr(self, '_preloaded_state', None)
        if state is None:
            return None, None

        def _to_3d(arr: np.ndarray) -> torch.Tensor:
            if (
                arr.dtype.kind == 'f'
                and arr.dtype.itemsize > _MAX_FLOAT_ITEMSIZE
            ):
                raise ValueError(
                    'Hot-start state array uses unsupported extended-precision '
                    f'float dtype {arr.dtype}.'
                )
            native = (
                arr
                if arr.dtype.isnative
                else arr.astype(arr.dtype.newbyteorder('='), copy=True)
            )
            if not native.flags.writeable:
                native = native.copy()
            tensor = torch.from_numpy(native).to(device=device, dtype=dtype)
            if not torch.isfinite(tensor).all():
                raise ValueError(
                    'Hot-start state array contains values that are non-finite '
                    f'or overflow target dtype {dtype}.'
                )
            while tensor.ndim < _STATE_TENSOR_NDIM:
                tensor = tensor.unsqueeze(0)
            return tensor

        def _pair(
            h_key: str, h_alias: str, c_key: str, c_alias: str
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            h_arr = state.get(h_key, state.get(h_alias))
            c_arr = state.get(c_key, state.get(c_alias))
            if h_arr is not None and c_arr is not None:
                return (_to_3d(h_arr), _to_3d(c_arr))
            return None

        return (
            _pair('h_hindcast', 'h_hind', 'c_hindcast', 'c_hind'),
            _pair('h_forecast', 'h_fore', 'c_forecast', 'c_fore'),
        )

    @staticmethod
    def _validate_csv_state_array(state_name: str, arr: np.ndarray) -> None:
        """Validate a single state array before CSV serialization."""
        if not state_name or state_name != state_name.strip():
            raise ValueError(
                'Hot-start CSV state name must be non-empty without '
                f'leading/trailing whitespace, got {state_name!r}.'
            )
        if not (
            np.issubdtype(arr.dtype, np.floating)
            or np.issubdtype(arr.dtype, np.integer)
        ):
            raise ValueError(
                f'Hot-start CSV state array {state_name!r} must have a real '
                f'numeric dtype, got {arr.dtype}.'
            )
        if arr.ndim != _STATE_TENSOR_NDIM:
            raise ValueError(
                f'Hot-start CSV state array {state_name!r} must be 3D '
                f'(layer, batch, unit), got shape {arr.shape}.'
            )
        if arr.size == 0:
            raise ValueError(
                f'Hot-start CSV state array {state_name!r} has an empty '
                f'dimension (shape {arr.shape}) and cannot be written to CSV.'
            )
        with np.errstate(over='ignore'):
            arr_f32 = arr.astype(np.float32, copy=False)
        if not (np.isfinite(arr).all() and np.isfinite(arr_f32).all()):
            raise ValueError(
                f'Hot-start state array {state_name!r} contains non-finite '
                'or float32-overflowing values and cannot be written to CSV.'
            )

    @classmethod
    def _validate_csv_state(
        cls, state: dict[str, np.ndarray], target: Path
    ) -> None:
        """Validate state arrays before serializing to CSV."""
        if not state:
            raise ValueError(
                'Hot-start CSV state dictionary is empty and cannot be '
                f'written to {target}.'
            )
        for state_name, arr in state.items():
            cls._validate_csv_state_array(state_name, arr)

    @staticmethod
    def _write_csv_rows(handle: TextIO, state: dict[str, np.ndarray]) -> None:
        """Write validated 3D state arrays to an open CSV text stream."""
        writer = csv.writer(handle)
        writer.writerow(_STATE_CSV_COLUMNS)
        for state_name, arr in state.items():
            n_layers, n_batch, n_units = arr.shape
            for layer_idx in range(n_layers):
                for batch_idx in range(n_batch):
                    row_values = arr[layer_idx, batch_idx]
                    for unit_idx in range(n_units):
                        writer.writerow(
                            [
                                state_name,
                                layer_idx,
                                batch_idx,
                                unit_idx,
                                repr(float(row_values[unit_idx])),
                            ]
                        )

    @classmethod
    def _write_state_file(
        cls, state: dict[str, np.ndarray], path: str | Path
    ) -> None:
        """Atomically write 3D LSTM state tensors to ``.npz`` or ``.csv``."""
        target = Path(path)
        suffix = target.suffix.lower()
        if suffix not in {'.npz', '.csv'}:
            raise ValueError(
                f'Unsupported hot-start state file extension {target.suffix!r} '
                f'for {target}. Expected ".npz" or ".csv".'
            )
        try:
            write_target = assert_no_symlink_components(
                target, label='hot-start state'
            )
        except ValueError as exc:
            if 'symlink' in str(exc).lower():
                raise ValueError(
                    'Refusing to write hot-start state through symlink: '
                    f'{target}'
                ) from exc
            raise
        if write_target.is_dir():
            raise IsADirectoryError(
                f'Hot-start state path is a directory: {target}'
            )
        if suffix == '.csv':
            cls._validate_csv_state(state, target)

        existing_mode: int | None = None
        if os.name == 'posix':
            try:
                st = write_target.lstat()
            except FileNotFoundError:
                st = None
            if st is not None:
                if stat.S_ISLNK(st.st_mode):
                    raise ValueError(
                        'Refusing to write hot-start state through symlink: '
                        f'{target}'
                    )
                if stat.S_ISREG(st.st_mode):
                    existing_mode = stat.S_IMODE(st.st_mode)
        tmp_path = write_target.with_name(
            f'.{write_target.name}.{uuid.uuid4().hex}.tmp'
        )
        try:
            if suffix == '.npz':
                with tmp_path.open('xb') as handle:
                    np.savez_compressed(handle, **state)
            else:
                with tmp_path.open('x', encoding='utf-8', newline='') as handle:
                    cls._write_csv_rows(handle, state)
            if existing_mode is not None:
                tmp_path.chmod(existing_mode)
            tmp_path.replace(write_target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _parse_csv_state_row(
        row: list[str], *, line_no: int, source: Path
    ) -> tuple[str, tuple[int, int, int], float]:
        """Validate and parse a single CSV state row."""
        if len(row) != len(_STATE_CSV_COLUMNS):
            raise ValueError(
                f'Invalid column count on line {line_no} of {source}: '
                f'expected {len(_STATE_CSV_COLUMNS)}, got {len(row)}.'
            )
        state_name = row[0].strip()
        if not state_name:
            raise ValueError(f'Empty state name on line {line_no} of {source}.')

        raw_indices = (
            ('layer', row[1].strip()),
            ('batch', row[2].strip()),
            ('unit', row[3].strip()),
        )
        parsed_indices: list[int] = []
        for col_name, raw_idx in raw_indices:
            if not _NON_NEG_INT_RE.match(raw_idx):
                raise ValueError(
                    f'Invalid non-negative integer for {col_name!r} '
                    f'on line {line_no} of {source}: {raw_idx!r}.'
                )
            try:
                parsed_indices.append(int(raw_idx))
            except ValueError as exc:
                raise ValueError(
                    f'Integer index out of range for {col_name!r} '
                    f'on line {line_no} of {source}: {exc}'
                ) from exc
        coord = (parsed_indices[0], parsed_indices[1], parsed_indices[2])

        value_s = row[4].strip()
        if not _FINITE_FLOAT_RE.match(value_s):
            raise ValueError(
                f'Invalid finite float value on line {line_no} of '
                f'{source}: {value_s!r}.'
            )
        val = float(value_s)
        if not math.isfinite(val):
            raise ValueError(
                f'Non-finite float value on line {line_no} of '
                f'{source}: {value_s!r}.'
            )
        return state_name, coord, val

    @staticmethod
    def _build_csv_state_arrays(
        entries: dict[str, dict[tuple[int, int, int], float]],
        max_dims: dict[str, list[int]],
        source: Path,
    ) -> dict[str, np.ndarray]:
        """Convert validated coordinate maps into dense 3D float32 arrays."""
        state: dict[str, np.ndarray] = {}
        for state_name, state_map in entries.items():
            shape = tuple(d + 1 for d in max_dims[state_name])
            expected_count = shape[0] * shape[1] * shape[2]
            if len(state_map) != expected_count:
                expected_str = (
                    str(expected_count) if expected_count < 10**18 else '>1e18'
                )
                raise ValueError(
                    f'Incomplete 3D grid for state {state_name!r} in {source}: '
                    f'expected {expected_str} entries for shape '
                    f'{shape}, got {len(state_map)}.'
                )
            arr = np.empty(shape, dtype=np.float32)
            with np.errstate(over='ignore'):
                for coord, val in state_map.items():
                    arr[coord] = val
            if not np.isfinite(arr).all():
                raise ValueError(
                    f'Overflow to non-finite float32 for state {state_name!r} '
                    f'in {source}.'
                )
            state[state_name] = arr
        return state

    @classmethod
    def _read_csv_state_file(cls, source: Path) -> dict[str, np.ndarray]:
        """Read and validate a tidy CSV hot-start state file."""
        raw_bytes = _read_state_bytes(source)
        entries: dict[str, dict[tuple[int, int, int], float]] = {}
        max_dims: dict[str, list[int]] = {}
        try:
            handle = io.StringIO(raw_bytes.decode('utf-8-sig'), newline='')
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise ValueError(
                    f'Hot-start state CSV file is empty: {source}'
                )
            if tuple(col.strip() for col in header) != _STATE_CSV_COLUMNS:
                raise ValueError(
                    f'Invalid header in hot-start state CSV {source}. '
                    f'Expected {list(_STATE_CSV_COLUMNS)!r}.'
                )
            for row in reader:
                if not row or (len(row) == 1 and not row[0].strip()):
                    continue
                line_no = reader.line_num
                state_name, coord, val = cls._parse_csv_state_row(
                    row, line_no=line_no, source=source
                )
                state_map = entries.setdefault(state_name, {})
                if coord in state_map:
                    raise ValueError(
                        f'Duplicate coordinate {coord} for state '
                        f'{state_name!r} on line {line_no} of {source}.'
                    )
                state_map[coord] = val
                dims = max_dims.setdefault(state_name, [0, 0, 0])
                dims[0] = max(dims[0], coord[0])
                dims[1] = max(dims[1], coord[1])
                dims[2] = max(dims[2], coord[2])
        except csv.Error as exc:
            raise ValueError(
                f'Malformed hot-start state CSV {source}: {exc}'
            ) from exc

        if not entries:
            raise ValueError(
                f'Hot-start state CSV file contains no data rows: {source}'
            )

        return cls._build_csv_state_arrays(entries, max_dims, source)

    @staticmethod
    def _read_npz_state_file(source: Path) -> dict[str, np.ndarray]:
        """Read and validate a ``.npz`` hot-start state archive."""
        raw_bytes = _read_state_bytes(source)
        if raw_bytes.startswith(np.lib.format.MAGIC_PREFIX):
            raise ValueError(
                f'Hot-start state file {source} is not a valid NPZ archive '
                '(got a standalone .npy array).'
            )
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes), 'r') as zf:
                arrays = _read_npz_archive_members(
                    zf, max_bytes=_MAX_STATE_FILE_BYTES, source=source
                )
        except (
            zipfile.BadZipFile,
            zlib.error,
            EOFError,
            OSError,
            ValueError,
        ) as exc:
            raise ValueError(
                f'Invalid or corrupted hot-start NPZ file {source}: {exc}'
            ) from exc
        if not arrays:
            raise ValueError(
                f'Hot-start state NPZ file contains no arrays: {source}'
            )
        return arrays

    @classmethod
    def _read_state_file(cls, path: str | Path) -> dict[str, np.ndarray]:
        """Load hot-start state arrays from a ``.npz`` or ``.csv`` file."""
        source = Path(path)
        suffix = source.suffix.lower()
        if suffix == '.npz':
            return cls._read_npz_state_file(source)
        if suffix == '.csv':
            return cls._read_csv_state_file(source)
        if source.is_symlink() or source.parent.is_symlink():
            raise ValueError(
                f'Refusing to load hot-start state from symlink: {source}'
            )
        if source.is_dir():
            raise IsADirectoryError(
                f'Hot-start state path is a directory: {source}'
            )
        if not source.is_file():
            raise FileNotFoundError(f'Hot-start state file not found: {source}')
        raise ValueError(
            f'Unsupported hot-start state file extension {source.suffix!r} '
            f'for {source}. Expected ".npz" or ".csv".'
        )

    @staticmethod
    def _get_state_slot(
        state: dict[str, np.ndarray],
        canonical: str,
        alias: str,
        path: str | Path,
    ) -> np.ndarray | None:
        """Fetch a canonical state array or its legacy alias, rejecting both."""
        if canonical in state and alias in state:
            raise ValueError(
                f'Ambiguous hot-start state in {path}: both {canonical!r} and '
                f'legacy alias {alias!r} are present.'
            )
        if canonical in state:
            return state[canonical]
        return state.get(alias)

    @classmethod
    def _validate_lstm_hot_start_state(
        cls, state: dict[str, np.ndarray], path: str | Path
    ) -> dict[str, np.ndarray]:
        """Validate hindcast/forecast LSTM state keys and paired shapes."""
        unknown = sorted(set(state) - _ALLOWED_LSTM_STATE_KEYS)
        if unknown:
            raise ValueError(
                f'Unrecognized hot-start state key(s) {unknown} in {path}. '
                'Expected hindcast/forecast h and c states '
                '(h_hindcast, c_hindcast, h_forecast, c_forecast).'
            )
        normalized = dict(state)
        for group, (h_canon, h_alias), (
            c_canon,
            c_alias,
        ) in _LSTM_STATE_KEY_PAIRS:
            h_arr = cls._get_state_slot(state, h_canon, h_alias, path)
            c_arr = cls._get_state_slot(state, c_canon, c_alias, path)
            if h_arr is None or c_arr is None:
                raise ValueError(
                    f'Missing required {group} hot-start state in {path}: '
                    f'expected both {h_canon!r} and {c_canon!r}.'
                )
            h_key = h_canon if h_canon in state else h_alias
            c_key = c_canon if c_canon in state else c_alias
            h_norm = _validate_and_normalize_state_array(h_arr, h_canon, path)
            c_norm = _validate_and_normalize_state_array(c_arr, c_canon, path)
            if h_norm.shape != c_norm.shape:
                raise ValueError(
                    f'Mismatched shapes for {group} hot-start state in {path}: '
                    f'{h_canon!r} has shape {h_norm.shape}, '
                    f'{c_canon!r} has shape {c_norm.shape}.'
                )
            normalized[h_key] = h_norm
            normalized[c_key] = c_norm
        return normalized

    def pre_model_hook(
        self, data: dict[str, torch.Tensor], is_train: bool
    ) -> dict[str, torch.Tensor]:
        """A function to execute before the model in training, validation and test.

        The behavior can be adapted depending on the run configuration and the
        provided arguments.

        Parameters
        ----------
        data : dict[str, torch.Tensor]
            Dictionary, containing input features as key-value pairs and labels y.
        is_train : bool
            Defines if the hook is executed in train mode or in validation/test mode.

        Returns
        -------
        data : dict[str, torch.Tensor]
            The modified (or unmodified) data that are used for the training or evaluation.
        """
        # here one can implement additional pre model hooks e.g. based on head
        return data
