# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Interactive per-basin model fine-tuning service for OpenHydroNet."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import io
import logging
import math
import os
import re
import shutil
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import dask
import numpy as np
import pandas as pd
import torch
import xarray as xr

from frontend._common import (
    KeyedLockPool,
    atomic_write_json,
    atomic_write_text,
    clean_float,
    lru_set,
    normalize_user_key,
    read_json_nofollow,
    require_finite_float,
)
from frontend._model_catalog import (
    CSV_NA_STRINGS,
    DEFAULT_PRETRAINED_MODELS_DIR,
    RESERVED_USER_MODEL_NAMES,
    ProgressStore,
    extract_area_from_props,
    find_latest_checkpoint,
    iter_catalog_model_dirs,
    model_label_from_meta,
    read_model_meta,
    read_profile_static_csv_attributes,
    resolve_basin_area_km2,
    resolve_model_run_dir,
)
from frontend._zarr_common import (
    atomic_swap_directory,
    atomic_write_zarr_v2,
    decode_coord,
    sanitize_preview_list,
    to_naive_utc_index,
    validate_and_open_zarr,
    zarr_path_lock,
)
from frontend.jobs import JobCancelledError, check_current_job_cancelled
from frontend.profile_manager import (
    get_profile_manager,
    invalidate_zarr_inspect_cache,
    zarr_cache_signature,
)
from openhydronet.maas.config import validate_positive_int
from openhydronet.model.datasetzoo import get_dataset
from openhydronet.model.datasetzoo.multimet import MultimetDataLoader
from openhydronet.model.datautils.scaler import Scaler
from openhydronet.model.modelzoo import (
    BaseModel,
    apply_finetune_freeze_spec,
    get_model,
    get_model_class,
    load_model_weights,
)
from openhydronet.model.training import (
    create_lr_scheduler,
    get_loss_obj,
    get_optimizer,
    get_regularization_obj,
)
from openhydronet.model.utils import resolve_checkpoint, safe_torch_load
from openhydronet.model.utils.config import Config
from openhydronet.model.utils.configutils import group_features_list
from openhydronet.model.utils.errors import (
    AllNaNError,
    NoEvaluationDataError,
    NoTrainDataError,
)
from openhydronet.utils.file_paths import (
    atomic_write_path,
    is_zarr_dir,
    validate_safe_path_segment,
)
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    safe_rmtree,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from openhydronet.model.datasetzoo.multimet import Multimet as BaseDataset
    from openhydronet.model.training.loss import BaseLoss

type _DateMatrix = tuple[pd.DatetimeIndex, np.ndarray]
type _RtResult = tuple[pd.DatetimeIndex, np.ndarray, str]
type _LoadedArrays = dict[str, _DateMatrix]
type _Scheduler = (
    torch.optim.lr_scheduler.LRScheduler
    | torch.optim.lr_scheduler.ReduceLROnPlateau
)

LOGGER = logging.getLogger(__name__)

_METRIC_EPS = 1e-12
_MIN_CSV_COLUMNS = 2
_MIN_SAMPLE_DAYS = 4
_MIN_METRIC_POINTS = 2
_MAX_EPOCHS_PER_STEP = 200
_MAX_BATCH_SIZE = 512
_MAX_LEARNING_RATE = 1.0
_MIN_SEQ_LENGTH = 8
_MIN_SPLIT_RATIO = 0.2
_MAX_SPLIT_RATIO = 0.9
_M3S_TO_MM_DAY_FACTOR = 86.4
_DEFAULT_INTERACTIVE_STEP_LR_EPOCHS = 5
_DEFAULT_INTERACTIVE_PLATEAU_PATIENCE = 3
_MAX_CSV_BYTES = 20 * 1024 * 1024
_MAX_CSV_ROWS = 100_000
_MAX_CSV_COLS = 64
_MAX_CSV_BASINS = 500
_MAX_CSV_SPAN_DAYS = 36_525
_MAX_RECOMMENDED_LOOKBACK_DAYS = 18_250
_MAX_MODEL_NAME_LEN = 120
_MAX_PROGRESS_ENTRIES = 128
_MAX_MODEL_INSPECTION_CACHE = 64
_CORE_KEYS: tuple[str, str, str] = ('precip', 'temp', 'streamflow')
_LOCAL_FORCING_SUBKEY = 'shared_embeddings_fc.local_forcing'
_LOCAL_FORCING_VARS: tuple[str, str] = (
    'local_precipitation',
    'local_temperature',
)
_BASIN_COORD_CANDIDATES: tuple[str, ...] = (
    'basin',
    'basin_id',
    'catchment_id',
    'gauge_id',
)
_DYNAMIC_EMBEDDING_PREFIXES: tuple[str, ...] = (
    'shared_embeddings_fc.local_forcing.',
    'hindcast_embeddings_fc.local_forcing.',
    'forecast_embeddings_fc.local_forcing.',
)

_DATE_COLUMN_ALIASES = frozenset(
    {'date', 'time', 'datetime', 'timestamp', 'issue_date'}
)
_BASIN_COLUMN_ALIASES = frozenset(
    {'basin', 'basin_id', 'catchment_id', 'gauge_id', 'site_no', 'station_id'}
)
SUPPORTED_FORCING_MODES: tuple[str, ...] = (
    'global_only',
    'global_and_local',
    'local_only',
)
_SUPPORTED_DATA_TYPES = frozenset(
    {
        'precip',
        'precipitation',
        'temp',
        'temperature',
        'streamflow',
        'q',
        'discharge',
    }
)
_PRECIP_UNITS = frozenset({'mm/day', 'mm/d', 'mm'})
_TEMP_UNITS = frozenset({'degc', '°c', 'c', 'celsius'})
_STREAMFLOW_MM_UNITS = frozenset({'mm/day', 'mm/d', 'mm'})
_STREAMFLOW_CMS_UNITS = frozenset({'m3/s', 'cms', 'm³/s'})

PRETRAINED_MODEL_DIRS: tuple[tuple[str, str, Path], ...] = (
    (
        'google-floodhub-settings-110-epochs',
        'Google FloodHub Pretrained (110 Epochs)',
        DEFAULT_PRETRAINED_MODELS_DIR / 'google-floodhub-settings-110-epochs',
    ),
)

SUPPORTED_LR_STRATEGIES: tuple[str, ...] = (
    'ConstantLR',
    'StepLR',
    'ReduceLROnPlateau',
)

_SAFE_SLUG_RE = re.compile(r'[^a-zA-Z0-9._-]+')
_LEAD_COL_RE = re.compile(
    r'^(?:lead[_\s-]*|t\+|d\+|day[_\s-]*|\+)?([1-9]\d*)(?:d|day|days)?$',
    re.IGNORECASE,
)
_LEAD_LIKE_PREFIX_RE = re.compile(
    r'^(?:lead|t\+|d\+|day|\+|-?\d)', re.IGNORECASE
)
_STRICT_ISO_DATE_RE = re.compile(
    r'^(\d{4}-\d{2}-\d{2})'
    r'(?:[T ](\d{2}:\d{2}:\d{2}(?:\.\d+)?)'
    r'(Z|\+00:00|\+0000|[+-]\d{2}:?\d{2})?)?$'
)
_MIDNIGHT_TIME_RE = re.compile(r'^00:00:00(?:\.0+)?$')
_UTC_TZ_TOKENS = frozenset({'Z', '+00:00', '+0000'})
_CATCHMENT_PREFIX_STRIP_RE = re.compile(
    r'^catchment_(?:hydroatlas|merit(?:_hydro)?)_[^\s—-]+\s*[—-]\s*',
    re.IGNORECASE,
)
_CATCHMENT_ID_PREFIX_RE = re.compile(
    r'^catchment_(?:hydroatlas|merit_hydro|merit)_',
    re.IGNORECASE,
)
_AUTO_WRAPPER_NAME_RE = re.compile(
    r'^(?:Delineated Catchment|Uploaded Watershed)\s*\((catchment_.*)\)$',
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class _ProductSpec:
    """Canonical metadata, folder aliases, and variable names for a product."""

    product: str
    label: str
    role: str
    model_keys: tuple[str, ...]
    folders: tuple[str, ...]
    precip_vars: tuple[str, ...] = ()
    temp_vars: tuple[str, ...] = ()
    rt_priority: int | None = None


def _toks(spec: str, sep: str | None = None) -> tuple[str, ...]:
    return tuple(spec.split(sep)) if spec else ()


def _pspec(  # noqa: PLR0913
    product: str,
    label: str,
    role: str,
    model_keys: str,
    folders: str,
    *,
    p: str = '',
    t: str = '',
    prio: int | None = None,
) -> _ProductSpec:
    return _ProductSpec(
        product,
        label,
        role,
        _toks(model_keys, '|'),
        _toks(folders, '|'),
        _toks(p, '|'),
        _toks(t, '|'),
        prio,
    )


_FINETUNE_INPUT_PRODUCT_SPECS: tuple[_ProductSpec, ...] = (
    _pspec(
        'IMERG',
        'IMERG',
        'hindcast',
        'imerg',
        'IMERG|DYNAMICAL_IMERG',
        p='imerg_precipitation|precipitation',
        prio=4,
    ),
    _pspec(
        'CPC',
        'CPC',
        'hindcast',
        'cpc',
        'CPC',
        p='cpc_precipitation|cpc_precip|precipitation',
        prio=5,
    ),
    _pspec(
        'ERA5_LAND',
        'ERA5-Land',
        'hindcast',
        'era5|era5_land|era5land',
        'ERA5_LAND|ERA5',
        p=(
            'era5land_total_precipitation_sum|era5land_total_precipitation|'
            'era5_total_precipitation|total_precipitation_sum'
        ),
        t='era5land_temperature_2m|era5_temperature_2m|temperature_2m',
        prio=6,
    ),
    _pspec(
        'HRES',
        'ECMWF HRES',
        'forecast',
        'hres|ecmwf_hres',
        'HRES|ECMWF_HRES',
        p='hres_total_precipitation|hres_tp',
        t='hres_temperature_2m|hres_2t',
        prio=1,
    ),
    _pspec(
        'GRAPHCAST',
        'GraphCast',
        'forecast',
        'graphcast',
        'GRAPHCAST',
        p='graphcast_total_precipitation|graphcast_tp|total_precipitation',
        t='graphcast_temperature_2m|graphcast_2t|temperature_2m',
    ),
    _pspec(
        'AIFS',
        'ECMWF AIFS',
        'forecast',
        'aifs|ecmwf_aifs',
        'AIFS|ECMWF_AIFS',
        p='aifs_total_precipitation|aifs_tp',
        t='aifs_temperature_2m|aifs_2t',
        prio=3,
    ),
    _pspec(
        'GFS',
        'NOAA GFS',
        'forecast',
        'gfs|noaa_gfs',
        'GFS|NOAA_GFS',
        p='gfs_total_precipitation|gfs_tp',
        t='gfs_temperature_2m|gfs_2t',
        prio=2,
    ),
)
_PRODUCT_DIR_ALIASES: dict[str, tuple[str, ...]] = {
    (a := alias.upper()): (
        (a, *(f for f in s.folders if f != a)) if a in s.folders else s.folders
    )
    for s in _FINETUNE_INPUT_PRODUCT_SPECS
    for alias in (s.product, *s.model_keys)
}
_REALTIME_PRODUCT_SPECS: tuple[_ProductSpec, ...] = tuple(
    sorted(
        (s for s in _FINETUNE_INPUT_PRODUCT_SPECS if s.rt_priority is not None),
        key=lambda s: int(s.rt_priority or 0),
    )
)
_REALTIME_PRECIP_CANDIDATES = tuple(
    (f, v)
    for s in _REALTIME_PRODUCT_SPECS
    for f in s.folders
    for v in s.precip_vars
)
_REALTIME_TEMP_CANDIDATES = tuple(
    (f, v)
    for s in _REALTIME_PRODUCT_SPECS
    for f in s.folders
    for v in s.temp_vars
)

_UNAVAILABLE_MODEL_DEFAULTS: dict[str, object] = {
    'available': False,
    'supported_lr_strategies': list(SUPPORTED_LR_STRATEGIES),
    **dict.fromkeys(
        _toks(
            'architecture architecture_class head default_loss '
            'default_learning_rate default_lr_strategy default_batch_size '
            'seq_length lead_time forecast_overlap predict_last_n '
            'hidden_size total_parameters'
        )
    ),
    **{
        k: []
        for k in _toks(
            'allowed_losses tunable_component_names tunable_components '
            'base_hindcast_products base_forecast_products static_attributes '
            'target_variables'
        )
    },
}
_IDLE_PROGRESS_DEFAULTS: dict[str, object] = {
    'active': False,
    'status': 'idle',
    'phase': 'idle',
    'percent': 0.0,
    'message': 'Idle',
    **dict.fromkeys(
        _toks(
            'step_epoch completed_step_epochs total_step_epochs '
            'current_epoch start_epoch target_total_epoch'
        ),
        0,
    ),
}


@dataclasses.dataclass(frozen=True)
class _PreparedRunBundle:
    """Prepared Zarr stores, partition, config, and scaler for a run."""

    base_run_dir: Path
    base_ckpt: Path
    base_cfg: Config
    ft_cfg: Config
    partition: dict[str, object]
    common_dates: pd.DatetimeIndex
    resolved_forcing_mode: str
    include_local: bool
    has_native_global: bool
    base_has_local_weights: bool
    input_data_digest: str


@dataclasses.dataclass(frozen=True)
class _EpochEvalContext:
    """Context bundle for evaluating train/validation hydrograph metrics."""

    model: torch.nn.Module
    train_eval_ds: BaseDataset
    val_ds: BaseDataset
    loss_obj: BaseLoss
    scaler: Scaler
    common_dates: pd.DatetimeIndex
    obs_series: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    lead_time: int
    unfrozen_parts: list[str]
    clip_targets_to_zero: bool = False
    mask_untrained_local_at_epoch0: bool = False
    tracker: _RunProgressTracker | None = None


@dataclasses.dataclass(frozen=True)
class _RunOptions:
    """Validated interactive fine-tuning hyperparameters."""

    epochs: int
    lr_val: float
    lr_explicit: bool
    loss_val: str
    lr_strat_val: str
    bs_val: int
    finetune_modules: list[str] | dict[str, object] | None
    split_ratio: float | None
    forcing_mode: str | None


_clean_user = normalize_user_key
_WORKSPACE_LOCKS = KeyedLockPool()


@contextlib.contextmanager
def _workspace_lock(
    username: str, basin_id: str, model_id: str = '*'
) -> Iterator[None]:
    """Acquire consistent per-(user, basin) and optional model locks."""
    prefix = f'{_clean_user(username)}\x00{(basin_id or "").strip()}\x00'
    clean_model = (model_id or '*').strip() or '*'
    with _WORKSPACE_LOCKS.get(f'{prefix}*'):
        if clean_model == '*':
            yield
        else:
            with _WORKSPACE_LOCKS.get(f'{prefix}{clean_model}'):
                yield


def _resolve_default_basin_id(
    username: str, basin_id: str, *, load_all: bool = False
) -> tuple[str, list[dict[str, object]]]:
    clean = (basin_id or '').strip()
    needs_default = not clean or clean == 'custom_basin_01'
    user_basins = (
        list_user_clipped_basins(username)
        if (load_all or needs_default)
        else []
    )
    if needs_default and user_basins:
        clean = str(user_basins[0]['basin_id'])
    return clean or 'custom_basin_01', user_basins


_FINETUNE_PROGRESS: ProgressStore[tuple[str, str, str]] = ProgressStore(
    _MAX_PROGRESS_ENTRIES
)


class _RunProgressTracker:
    """Emit structured progress snapshots for a single fine-tuning run."""

    def __init__(
        self,
        key: tuple[str, str, str] | None,
        total_epochs: int,
        start_epoch: int = 0,
    ) -> None:
        self.key = key
        self.total_epochs = total_epochs
        self.start_epoch = start_epoch

    def _write(self, fields: Mapping[str, object]) -> None:
        if self.key is None or not (basin := (self.key[1] or '').strip()):
            return
        model = (self.key[2] or '*').strip() or '*'
        _FINETUNE_PROGRESS.merge(
            (_clean_user(self.key[0]), basin, model),
            {
                **fields,
                'basin_id': basin,
                'model_id': model,
                'updated_at': datetime.now(UTC).isoformat(),
            },
        )

    def emit(  # noqa: PLR0913
        self,
        phase: str,
        step_epoch: int,
        percent: float,
        message: str,
        *,
        completed: int | None = None,
        status: str = 'running',
    ) -> None:
        """Publish an updated progress record for ``self.key``."""
        self._write(
            {
                'active': status == 'running',
                'status': status,
                'phase': phase,
                'step_epoch': step_epoch,
                'completed_step_epochs': (
                    step_epoch if completed is None else completed
                ),
                'total_step_epochs': self.total_epochs,
                'current_epoch': self.start_epoch + step_epoch,
                'start_epoch': self.start_epoch,
                'target_total_epoch': self.start_epoch + self.total_epochs,
                'percent': percent,
                'message': message,
            }
        )

    def fail(self, status: str, exc: Exception) -> None:
        """Record a terminal ``cancelled`` or ``error`` state."""
        self._write(
            {
                'active': False,
                'status': status,
                'phase': status,
                'message': str(exc),
            }
        )


def _clear_finetune_run_progress(
    username: str,
    basin_id: str,
    model_id: str | None = None,
) -> None:
    clean_user, clean_basin = _clean_user(username), (basin_id or '').strip()
    if clean_model := (model_id or '').strip():
        _FINETUNE_PROGRESS.pop((clean_user, clean_basin, clean_model))
    else:
        _FINETUNE_PROGRESS.clear_matching(
            lambda k: k[0] == clean_user and k[1] == clean_basin
        )


def get_finetune_run_progress(
    username: str,
    basin_id: str,
    model_id: str | None = None,
) -> dict[str, object]:
    """Return live epoch progress for an active or completed fine-tuning run."""
    clean_user = _clean_user(username)
    clean_basin, _ = _resolve_default_basin_id(clean_user, basin_id)
    clean_model = (model_id or '').strip() or None
    idle = {
        **_IDLE_PROGRESS_DEFAULTS,
        'basin_id': clean_basin,
        'model_id': clean_model,
    }
    if clean_model is not None:
        return _FINETUNE_PROGRESS.snapshot(
            (clean_user, clean_basin, clean_model), idle
        )
    with _FINETUNE_PROGRESS.lock:
        found = next(
            (
                _FINETUNE_PROGRESS.by_user[k]
                for k in reversed(_FINETUNE_PROGRESS.by_user)
                if k[0] == clean_user and k[1] == clean_basin
            ),
            None,
        )
        return copy.deepcopy(found) if found is not None else idle


def _read_json_dict(path: Path) -> dict[str, object]:
    """Read a regular non-symlink JSON object, returning ``{}`` on error."""
    try:
        raw = read_json_nofollow(path, missing_ok=True, reject_non_finite=True)
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _atomic_write_json(path: Path, payload: object) -> None:
    """Atomically write strict RFC 8259 JSON (rejecting NaN/Infinity)."""
    atomic_write_json(
        path, payload, sanitize_non_finite=False, suffix='.json.tmp'
    )


def _atomic_torch_save(payload: object, target: Path) -> None:
    """Atomically save a PyTorch artifact to ``target``."""
    with atomic_write_path(target, suffix='.pt.tmp') as tmp_path:
        torch.save(payload, tmp_path)


def _fmt_date(ts: pd.Timestamp) -> str:
    return ts.strftime('%Y-%m-%d')


def _check_allowed_options(
    options: Mapping[str, object], allowed: set[str]
) -> None:
    unknown = set(options) - allowed
    if unknown:
        raise TypeError(f'Unexpected keyword argument(s): {sorted(unknown)}')


def _saved_epoch(state: Mapping[str, object]) -> int:
    val = state.get('current_epoch', 0)
    return val if isinstance(val, int) and not isinstance(val, bool) else 0


def _clamp_split_ratio(ratio: float) -> float:
    return min(_MAX_SPLIT_RATIO, max(_MIN_SPLIT_RATIO, ratio))


def _saved_split_ratio(state: Mapping[str, object]) -> float | None:
    fval = clean_float(state.get('split_ratio'), decimals=None)
    return _clamp_split_ratio(fval) if fval is not None else None


def _saved_forcing_mode(state: Mapping[str, object]) -> str | None:
    raw = str(state.get('forcing_mode') or '').strip().lower()
    return raw if raw in SUPPORTED_FORCING_MODES else None


@contextlib.contextmanager
def _isolated_torch_seed(seed: int) -> Iterator[None]:
    """Temporarily seed PyTorch CPU RNG and restore prior global state."""
    prev_state = torch.random.get_rng_state()
    torch.manual_seed(int(seed))
    try:
        yield
    finally:
        torch.random.set_rng_state(prev_state)


def _require_safe_id(value: str, field_name: str) -> str:
    raw = (value or '').strip()
    if not raw:
        raise ValueError(f'{field_name} must be a non-empty string.')
    return validate_safe_path_segment(raw, label=field_name)


def _validate_finite_float(
    value: object,
    field_name: str,
    *,
    strictly_positive: bool = False,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.number)
    ):
        raise TypeError(f'{field_name} must be a finite number.')
    fval = require_finite_float(value, name=field_name)
    if strictly_positive and fval <= 0.0:
        raise ValueError(f'{field_name} must be > 0 (got {fval}).')
    if min_val is not None and fval < min_val:
        raise ValueError(f'{field_name} must be >= {min_val} (got {fval}).')
    if max_val is not None and fval > max_val:
        raise ValueError(f'{field_name} must be <= {max_val} (got {fval}).')
    return fval


def _validate_positive_int(
    value: object,
    field_name: str,
    *,
    min_val: int = 1,
    max_val: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'{field_name} must be an integer.')
    return validate_positive_int(
        value, label=field_name, min_val=min_val, max_val=max_val
    )


def _session_root(
    username: str, basin_id: str, model_id: str, *, create: bool = True
) -> Path:
    profile_dir = get_profile_manager().get_profile_dir(username, create=create)
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    safe_model = _require_safe_id(model_id, 'model_id')
    return profile_dir / 'finetune_workspace' / safe_basin / safe_model


def _basin_data_root(
    username: str, basin_id: str, *, create: bool = True
) -> Path:
    profile_dir = get_profile_manager().get_profile_dir(username, create=create)
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    return profile_dir / 'finetune_data' / safe_basin


def _state_dict_has_local_forcing(state_dict: Mapping[str, object]) -> bool:
    for raw_key in state_dict:
        clean_key = str(raw_key).removeprefix('_orig_mod.')
        if clean_key.startswith(_DYNAMIC_EMBEDDING_PREFIXES):
            return True
    return False


def _checkpoint_has_local_forcing(ckpt_path: Path) -> bool:
    safe_ckpt = assert_no_symlink_components(ckpt_path, label='checkpoint')
    loaded = safe_torch_load(safe_ckpt, map_location='cpu')
    return isinstance(loaded, dict) and _state_dict_has_local_forcing(loaded)


def _input_groups(inputs_cfg: object) -> dict[str, list[str]]:
    if isinstance(inputs_cfg, (dict, list)):
        return group_features_list(inputs_cfg)
    return {}


def _allowed_losses_for_head(head: object) -> tuple[str, ...]:
    if str(head).lower() in ('cmal', 'cmal_deterministic'):
        return ('CMALLoss',)
    return ('MSE', 'NSE', 'RMSE')


def _normalize_lr_strategy_name(raw_strategy: object) -> str:
    text = str(raw_strategy or '').strip().lower()
    if text and text != 'constant':
        for canonical in SUPPORTED_LR_STRATEGIES:
            if text == canonical.lower():
                return canonical
    return 'ConstantLR'


def _default_head_component_name(component_names: Sequence[str]) -> str:
    for candidate in ('head', 'forecast_head'):
        if candidate in component_names:
            return candidate
    return component_names[-1] if component_names else 'head'


_MODEL_INSPECTION_CACHE_LOCK = threading.Lock()
_MODEL_INSPECTION_CACHE: dict[tuple[object, ...], dict[str, object]] = {}


def _evict_model_inspection_cache(
    *, model_id: str | None = None, run_dir: Path | None = None
) -> None:
    target_dir_str = str(run_dir.resolve()) if run_dir is not None else None
    with _MODEL_INSPECTION_CACHE_LOCK:
        if model_id is None and target_dir_str is None:
            _MODEL_INSPECTION_CACHE.clear()
            return
        for key in [
            k
            for k in _MODEL_INSPECTION_CACHE
            if (model_id is not None and k[0] == model_id)
            or (target_dir_str is not None and k[2] == target_dir_str)
        ]:
            _MODEL_INSPECTION_CACHE.pop(key, None)


def _describe_tunable_components(model: BaseModel) -> list[dict[str, object]]:
    """Inspect tunable components and dynamic embeddings on a model."""
    newly_init = set(model.newly_initialized_embeddings)
    dynamic_groups = set(model.dynamic_embedding_modules)

    def _entry(
        part: str,
        mod: torch.nn.Module,
        *,
        sub: str | None = None,
        is_new: bool = False,
    ) -> dict[str, object]:
        return {
            'id': part if sub is None else f'{part}.{sub}',
            'name': part if sub is None else sub,
            'group': part,
            'is_subkey': sub is not None,
            'num_parameters': int(sum(p.numel() for p in mod.parameters())),
            'newly_initialized': is_new,
            'required': is_new,
        }

    components: list[dict[str, object]] = []
    for part in model.module_parts:
        mod = getattr(model, part)
        is_md = isinstance(mod, torch.nn.ModuleDict)
        subs = (
            [
                _entry(part, m, sub=k, is_new=(part, k) in newly_init)
                for k, m in mod.items()
            ]
            if is_md
            else []
        )
        components.append(
            {
                **_entry(part, mod),
                'is_dynamic_embedding_group': part in dynamic_groups or is_md,
                'subcomponents': subs,
            }
        )
    return components


def _inspect_model_from_run_dir(
    model_id: str,
    label: str,
    run_dir: Path,
    *,
    extra_local_products: dict[str, list[str]] | None = None,
) -> dict[str, object]:
    safe_run_dir = assert_no_symlink_components(run_dir, label='model run_dir')
    cfg_path = assert_no_symlink_components(
        safe_run_dir / 'config.yml', label='model config.yml'
    )
    ckpt_path, ckpt_epoch = find_latest_checkpoint(safe_run_dir)
    if not cfg_path.is_file() or ckpt_path is None:
        raise FileNotFoundError(
            f'Model directory {run_dir} is missing config.yml or checkpoint.'
        )

    cache_key = (
        model_id,
        label,
        str(safe_run_dir),
        str(ckpt_path),
        cfg_path.stat().st_mtime_ns,
        ckpt_path.stat().st_mtime_ns,
        tuple(
            sorted((k, tuple(v)) for k, v in extra_local_products.items())
            if extra_local_products
            else ()
        ),
    )
    with _MODEL_INSPECTION_CACHE_LOCK:
        cached_info = _MODEL_INSPECTION_CACHE.get(cache_key)
        if cached_info is not None:
            lru_set(
                _MODEL_INSPECTION_CACHE,
                cache_key,
                cached_info,
                _MAX_MODEL_INSPECTION_CACHE,
            )
            return copy.deepcopy(cached_info)

    cfg = Config(cfg_path, dev_mode=True)
    cfg_dict = {
        **cfg.as_dict(),
        'compile': False,
        'device': 'cpu',
        'run_dir': str(safe_run_dir),
        'base_run_dir': str(safe_run_dir),
        'is_finetuning': False,
    }

    model_cls = get_model_class(cfg.model)
    newly_init: set[tuple[str, str]] = set()
    if (
        extra_local_products
        and 'shared_embeddings_fc'
        in getattr(model_cls, 'dynamic_embedding_modules', ())
        and isinstance(cfg_dict.get('hindcast_inputs'), dict)
    ):
        hindcast_in = dict(cfg_dict['hindcast_inputs'])
        forecast_in = (
            dict(cfg_dict['forecast_inputs'])
            if isinstance(cfg_dict.get('forecast_inputs'), dict)
            else {}
        )
        for prod_key, bands in extra_local_products.items():
            if prod_key not in hindcast_in or prod_key not in forecast_in:
                newly_init.add(('shared_embeddings_fc', prod_key))
            hindcast_in[prod_key] = list(bands)
            forecast_in[prod_key] = list(bands)
        cfg_dict['hindcast_inputs'] = hindcast_in
        cfg_dict['forecast_inputs'] = forecast_in

    model = get_model(Config(cfg_dict, dev_mode=True))
    if isinstance(model, BaseModel) and newly_init:
        model.newly_initialized_embeddings = set(newly_init)

    result: dict[str, object] = {
        'model_id': model_id,
        'label': label,
        'available': True,
        'run_dir': str(safe_run_dir),
        'checkpoint_path': str(ckpt_path),
        'checkpoint_epoch': ckpt_epoch,
        'architecture': str(cfg.model),
        'architecture_class': model_cls.__name__,
        'head': str(cfg.head),
        'default_loss': _resolve_and_validate_loss(None, cfg),
        'allowed_losses': list(_allowed_losses_for_head(cfg.head)),
        'supported_lr_strategies': list(SUPPORTED_LR_STRATEGIES),
        'default_learning_rate': float(cfg.initial_learning_rate or 5e-4),
        'default_lr_strategy': _normalize_lr_strategy_name(
            getattr(cfg, 'learning_rate_strategy', None)
        ),
        'default_batch_size': int(cfg.batch_size or 32),
        'seq_length': int(cfg.seq_length),
        'lead_time': int(cfg.lead_time),
        'forecast_overlap': (
            int(cfg.forecast_overlap)
            if cfg.forecast_overlap is not None
            else int(cfg.seq_length)
        ),
        'predict_last_n': int(cfg.predict_last_n or cfg.lead_time),
        'hidden_size': int(cfg.hidden_size),
        'total_parameters': int(sum(p.numel() for p in model.parameters())),
        'tunable_component_names': list(model_cls.module_parts),
        'tunable_components': (
            _describe_tunable_components(model)
            if isinstance(model, BaseModel)
            else []
        ),
        'base_hindcast_products': list(_input_groups(cfg.hindcast_inputs)),
        'base_forecast_products': list(_input_groups(cfg.forecast_inputs)),
        'static_attributes': list(cfg.static_attributes or []),
        'target_variables': list(cfg.target_variables or ['streamflow']),
    }
    with _MODEL_INSPECTION_CACHE_LOCK:
        lru_set(
            _MODEL_INSPECTION_CACHE,
            cache_key,
            copy.deepcopy(result),
            _MAX_MODEL_INSPECTION_CACHE,
        )
    return result


def _safe_inspect_model_from_run_dir(
    model_id: str,
    label: str,
    run_dir: Path,
    *,
    extra_local_products: dict[str, list[str]] | None = None,
) -> dict[str, object] | None:
    """Inspect a model run directory; log and mark unavailable on failure."""
    ckpt_path, ckpt_epoch = find_latest_checkpoint(run_dir)
    if not (run_dir / 'config.yml').is_file() or ckpt_path is None:
        return None
    try:
        return _inspect_model_from_run_dir(
            model_id,
            label,
            run_dir,
            extra_local_products=extra_local_products,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        TypeError,
        AttributeError,
        NotImplementedError,
    ) as exc:
        LOGGER.warning(
            'Failed to inspect fine-tuning model %r at %s: %s',
            model_id,
            run_dir,
            exc,
        )
        return {
            **copy.deepcopy(_UNAVAILABLE_MODEL_DEFAULTS),
            'model_id': model_id,
            'label': label,
            'inspection_error': str(exc),
            'run_dir': str(run_dir),
            'checkpoint_path': str(ckpt_path),
            'checkpoint_epoch': ckpt_epoch,
        }


def _attach_user_model_meta(
    info: dict[str, object], meta: Mapping[str, object]
) -> None:
    if isinstance(meta.get('name'), str) and meta['name'].strip():
        info['saved_name'] = meta['name'].strip()
    for key in (
        'source_basin_id',
        'source_model_id',
        'saved_at',
        'forcing_mode',
    ):
        if isinstance(meta.get(key), str):
            info[key] = meta[key]
    if isinstance(meta.get('uses_local_forcing'), bool):
        info['uses_local_forcing'] = meta['uses_local_forcing']
    if isinstance(meta.get('source_epoch'), int) and not isinstance(
        meta.get('source_epoch'), bool
    ):
        info['source_epoch'] = meta['source_epoch']


def list_finetune_models(
    username: str = 'guest',
) -> list[dict[str, object]]:
    """Return inventory of global models and unique user-saved models."""
    inventory: list[dict[str, object]] = []
    local_override = {'local_forcing': list(_LOCAL_FORCING_VARS)}
    for rec in iter_catalog_model_dirs(
        username,
        pretrained_entries=PRETRAINED_MODEL_DIRS,
        pm=get_profile_manager(),
    ):
        info = _safe_inspect_model_from_run_dir(
            rec.model_id,
            rec.label,
            rec.run_dir,
            extra_local_products=local_override,
        )
        if info is None:
            continue
        is_user = rec.source == 'user'
        info.update({'is_user_model': is_user, 'is_global_model': not is_user})
        if is_user:
            _attach_user_model_meta(info, rec.meta)
        inventory.append(info)
    return inventory


def _resolve_model_dir(
    model_id: str, username: str = 'guest'
) -> tuple[str, Path]:
    resolved = resolve_model_run_dir(
        model_id,
        username=username,
        pretrained_entries=PRETRAINED_MODEL_DIRS,
        include_pretrained_root=False,
        require_config=True,
        require_checkpoint=True,
        require_user_checkpoint=False,
        pm=get_profile_manager(),
    )
    clean_id = (model_id or '').strip()
    for mid, label, p_dir in PRETRAINED_MODEL_DIRS:
        if (
            mid == clean_id
            and p_dir.exists()
            and not is_link_or_junction(p_dir)
            and p_dir.resolve() == resolved
        ):
            return label, resolved
    prefix = 'User Model' if clean_id.startswith('user_') else 'Global Model'
    label = model_label_from_meta(
        read_model_meta(resolved), f'{prefix}: {resolved.name}'
    )
    return label, resolved


def _parse_raw_csv(csv_content: str) -> pd.DataFrame:
    """Parse raw CSV string once with strict size caps and string dtypes."""
    if not isinstance(csv_content, str):
        raise TypeError('CSV content must be a string.')
    if len(csv_content.encode('utf-8')) > _MAX_CSV_BYTES:
        raise ValueError(
            f'Uploaded CSV exceeds maximum allowed size '
            f'({_MAX_CSV_BYTES // (1024 * 1024)} MiB).'
        )
    text = csv_content.strip()
    if not text:
        raise ValueError('Uploaded CSV content is empty.')
    try:
        df = pd.read_csv(
            io.StringIO(text),
            dtype=str,
            keep_default_na=False,
            nrows=_MAX_CSV_ROWS + 1,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise ValueError(f'Malformed CSV content: {exc}') from exc
    if len(df) > _MAX_CSV_ROWS:
        raise ValueError(
            f'Uploaded CSV exceeds maximum allowed row count ({_MAX_CSV_ROWS}).'
        )
    if len(df.columns) > _MAX_CSV_COLS:
        raise ValueError(
            f'Uploaded CSV exceeds maximum allowed column count '
            f'({_MAX_CSV_COLS}).'
        )
    if df.empty or len(df.columns) < _MIN_CSV_COLUMNS:
        raise ValueError(
            'CSV must contain a date/time column and at least one data column.'
        )
    return df


def _identify_date_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        if str(col).strip().lower() in _DATE_COLUMN_ALIASES:
            return str(col)
    raise ValueError(
        'CSV must contain an explicit date column named one of '
        f'{sorted(_DATE_COLUMN_ALIASES)}.'
    )


def _identify_basin_column(df: pd.DataFrame, date_col: str) -> str | None:
    for col in df.columns:
        if col == date_col:
            continue
        if str(col).strip().lower() in _BASIN_COLUMN_ALIASES:
            return str(col)
    return None


def _extract_unique_basins_from_df(
    df: pd.DataFrame, basin_col: str
) -> list[str]:
    basin_series = df[basin_col].astype(str).str.strip()
    unique = [
        b
        for b in dict.fromkeys(basin_series.tolist())
        if b and b.lower() not in CSV_NA_STRINGS
    ]
    if len(unique) > _MAX_CSV_BASINS:
        raise ValueError(
            f'Multi-basin CSV contains {len(unique)} basins, exceeding '
            f'maximum allowed ({_MAX_CSV_BASINS}).'
        )
    return unique


def _validate_numeric_column(series: pd.Series, col_name: str) -> None:
    str_vals = series.astype(str).str.strip()
    non_empty = str_vals.loc[~str_vals.str.lower().isin(CSV_NA_STRINGS)]
    if non_empty.empty:
        return
    coerced = pd.to_numeric(non_empty, errors='coerce')
    arr = coerced.to_numpy(dtype=np.float64)
    checks = (
        (coerced.isna().to_numpy(), 'contains non-numeric value {!r}.'),
        (~np.isfinite(arr), 'contains non-finite value {!r}.'),
        (
            np.abs(arr) > float(np.finfo(np.float32).max),
            'value {!r} exceeds float32 range.',
        ),
    )
    for bad_mask, msg in checks:
        if bad_mask.any():
            sample = str(non_empty.iloc[int(np.flatnonzero(bad_mask)[0])])
            raise ValueError(f"Column '{col_name}' " + msg.format(sample))


def _filter_dataframe_by_basin(
    df: pd.DataFrame, basin_col: str, basin_id: str | None
) -> pd.DataFrame:
    basin_series = df[basin_col].astype(str).str.strip()
    unique_basins = _extract_unique_basins_from_df(df, basin_col)
    target_b = (basin_id or '').strip()
    if target_b:
        if target_b in unique_basins:
            return df.loc[basin_series == target_b].copy()
        raise ValueError(
            f"Basin '{target_b}' was not found in CSV column "
            f"'{basin_col}'. Available basins: {unique_basins[:10]}"
        )
    if len(unique_basins) == 1:
        return df.loc[basin_series == unique_basins[0]].copy()
    if len(unique_basins) > 1:
        raise ValueError(
            f'Multi-basin CSV contains {len(unique_basins)} basins '
            f'({unique_basins[:5]}); specify basin_id to select one.'
        )
    return df


def _parse_and_validate_daily_dates(
    df: pd.DataFrame, date_col: str
) -> pd.Series:
    def _check_dates(series: pd.Series) -> None:
        if (bad := int(series.isna().sum())) > 0:
            raise ValueError(
                f"Column '{date_col}' contains {bad} unparseable date "
                'row(s). Expected strict ISO dates (YYYY-MM-DD).'
            )

    date_strs = df[date_col].astype(str).str.strip()
    extracted = date_strs.str.extract(_STRICT_ISO_DATE_RE)
    iso_dates, time_parts, tz_parts = extracted[0], extracted[1], extracted[2]
    _check_dates(iso_dates)

    non_null_tz = tz_parts.dropna()
    if not non_null_tz.empty and (~non_null_tz.isin(_UTC_TZ_TOKENS)).any():
        bad_tz = str(
            date_strs.loc[
                non_null_tz.loc[~non_null_tz.isin(_UTC_TZ_TOKENS)].index[0]
            ]
        )
        raise ValueError(
            f'Non-UTC timezone suffix {bad_tz!r} is not supported; '
            'expected daily UTC ISO dates (YYYY-MM-DD).'
        )

    non_null_times = time_parts.dropna()
    if (
        not non_null_times.empty
        and (~non_null_times.str.match(_MIDNIGHT_TIME_RE, na=False)).any()
    ):
        raise ValueError(
            'Sub-daily timestamps are not supported; expected daily dates '
            '(YYYY-MM-DD).'
        )

    raw_dates = pd.to_datetime(iso_dates, format='%Y-%m-%d', errors='coerce')
    _check_dates(raw_dates)
    if raw_dates.duplicated().any():
        raise ValueError(
            'CSV contains duplicate dates; each daily timestamp must be unique.'
        )
    span_days = int((raw_dates.max() - raw_dates.min()).days)
    if span_days > _MAX_CSV_SPAN_DAYS:
        raise ValueError(
            f'CSV date span ({span_days} days) exceeds maximum allowed '
            f'({_MAX_CSV_SPAN_DAYS} days / ~100 years).'
        )
    return raw_dates


def _extract_daily_dataframe_from_df(
    df: pd.DataFrame,
    *,
    date_col: str | None = None,
    basin_col: str | None = None,
    basin_id: str | None = None,
    already_filtered: bool = False,
) -> tuple[pd.DataFrame, pd.DatetimeIndex, list[str]]:
    resolved_date_col = date_col or _identify_date_column(df)
    resolved_basin_col = (
        basin_col
        if date_col is not None
        else _identify_basin_column(df, resolved_date_col)
    )
    work_df = df
    if resolved_basin_col is not None and not already_filtered:
        work_df = _filter_dataframe_by_basin(
            work_df, resolved_basin_col, basin_id
        )

    raw_dates = _parse_and_validate_daily_dates(work_df, resolved_date_col)

    excluded_cols = {resolved_date_col, '__parsed_date__'}
    if resolved_basin_col is not None:
        excluded_cols.add(resolved_basin_col)
    data_cols = [str(c) for c in work_df.columns if c not in excluded_cols]
    if not data_cols:
        raise ValueError('CSV contains no numeric data columns.')
    for col in data_cols:
        _validate_numeric_column(work_df[col], col)

    work_df = work_df.copy()
    work_df['__parsed_date__'] = raw_dates
    work_df = work_df.sort_values('__parsed_date__')

    min_date = work_df['__parsed_date__'].iloc[0]
    max_date = work_df['__parsed_date__'].iloc[-1]
    full_dates = pd.date_range(min_date, max_date, freq='D')
    work_df = work_df.set_index('__parsed_date__').reindex(full_dates)
    return work_df, full_dates, data_cols


def _extract_lead_columns(
    df: pd.DataFrame, data_cols: list[str]
) -> dict[int, np.ndarray]:
    lead_map: dict[int, np.ndarray] = {}
    unmatched: list[str] = []
    single_col = len(data_cols) == 1
    for col in data_cols:
        col_str = str(col).strip()
        match = _LEAD_COL_RE.match(col_str)
        if match:
            lead_idx = int(match.group(1))
        elif single_col and not _LEAD_LIKE_PREFIX_RE.match(col_str):
            lead_idx = 1
        elif single_col:
            raise ValueError(
                f"Invalid lead column name '{col_str}'. Expected 'lead_1' .. "
                "'lead_N' with positive daily lead indices."
            )
        else:
            unmatched.append(col_str)
            continue
        if lead_idx in lead_map:
            raise ValueError(
                f'Duplicate column for lead_{lead_idx} in uploaded CSV.'
            )
        lead_map[lead_idx] = pd.to_numeric(df[col], errors='coerce').to_numpy(
            dtype=np.float32
        )
    if unmatched:
        raise ValueError(
            f'Unrecognized lead column names {unmatched} in multi-column CSV. '
            "Expected 'lead_1', 'lead_2', ..."
        )
    return lead_map


def _parse_time_by_lead_df(
    df: pd.DataFrame,
    *,
    target_lead_time: int,
    columns: tuple[str, str | None] | None = None,
    basin_id: str | None = None,
    already_filtered: bool = False,
) -> tuple[pd.DatetimeIndex, np.ndarray, list[int]]:
    date_col, basin_col = columns if columns is not None else (None, None)
    daily_df, full_dates, data_cols = _extract_daily_dataframe_from_df(
        df,
        date_col=date_col,
        basin_col=basin_col,
        basin_id=basin_id,
        already_filtered=already_filtered,
    )
    lead_map = _extract_lead_columns(daily_df, data_cols)
    num_dates = len(full_dates)
    matrix = np.full((num_dates, target_lead_time), np.nan, dtype=np.float32)
    parsed_leads = sorted(lead_map.keys())
    for k in parsed_leads:
        if 1 <= k <= target_lead_time:
            matrix[:, k - 1] = lead_map[k]
    return full_dates, matrix, parsed_leads


def parse_time_by_lead_csv(
    csv_content: str,
    *,
    target_lead_time: int = 7,
    basin_id: str | None = None,
) -> tuple[pd.DatetimeIndex, np.ndarray, list[int]]:
    """Parse a CSV file structured as ``time`` by ``lead_time``."""
    target_leads = _validate_positive_int(
        target_lead_time, 'target_lead_time', min_val=1
    )
    raw_df = _parse_raw_csv(csv_content)
    return _parse_time_by_lead_df(
        raw_df,
        target_lead_time=target_leads,
        basin_id=basin_id,
    )


def _convert_streamflow_units(
    matrix: np.ndarray,
    units: str | None,
    u_clean: str,
    area_km2: float | None,
) -> tuple[str, np.ndarray, str]:
    if np.nanmin(matrix) < 0.0:
        raise ValueError('Streamflow values cannot be negative.')
    if not u_clean or u_clean in _STREAMFLOW_MM_UNITS:
        return 'streamflow', matrix, 'mm/day'
    if u_clean not in _STREAMFLOW_CMS_UNITS:
        raise ValueError(
            f"Unsupported streamflow units '{units}'. "
            "Expected 'mm/day' or 'm3/s'."
        )
    if area_km2 is None:
        raise ValueError(
            'Basin area_km2 (> 0) is required to convert streamflow '
            'from m³/s to mm/day.'
        )
    valid_area = _validate_finite_float(
        area_km2, 'area_km2', strictly_positive=True
    )
    with np.errstate(over='ignore'):
        converted = (
            matrix.astype(np.float64) * (_M3S_TO_MM_DAY_FACTOR / valid_area)
        ).astype(np.float32)
    if not np.isfinite(converted[np.isfinite(matrix)]).all():
        raise ValueError('Streamflow unit conversion overflowed float32 range.')
    return 'streamflow', converted, 'mm/day'


def _resolve_upload_key_and_units(
    dtype_clean: str,
    matrix: np.ndarray,
    units: str | None,
    area_km2: float | None,
) -> tuple[str, np.ndarray, str]:
    u_clean = (units or '').strip().lower()
    if dtype_clean in ('precip', 'precipitation'):
        if u_clean and u_clean not in _PRECIP_UNITS:
            raise ValueError(
                f"Unsupported precipitation units '{units}'. Expected 'mm/day'."
            )
        if np.nanmin(matrix) < 0.0:
            raise ValueError('Precipitation values cannot be negative.')
        return 'precip', matrix, 'mm/day'

    if dtype_clean in ('temp', 'temperature'):
        if u_clean and u_clean not in _TEMP_UNITS:
            raise ValueError(
                f"Unsupported temperature units '{units}'. Expected 'degC'."
            )
        return 'temp', matrix, 'degC'

    return _convert_streamflow_units(matrix, units, u_clean, area_km2)


def _save_single_basin_finetune_df(  # noqa: PLR0913
    username: str,
    basin_id: str,
    data_type: str,
    dtype_clean: str,
    df_slice: pd.DataFrame,
    *,
    date_col: str,
    basin_col: str | None,
    filename: str,
    units: str | None,
    area_km2: float | None,
    target_lead_time: int,
) -> dict[str, object]:
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    dates, matrix, parsed_leads = _parse_time_by_lead_df(
        df_slice,
        target_lead_time=target_lead_time,
        columns=(date_col, basin_col),
        basin_id=safe_basin,
        already_filtered=True,
    )
    if not np.isfinite(matrix[:, 0]).any():
        raise ValueError(
            f'Uploaded {data_type} CSV contains no finite values '
            'in the primary lead_1 column.'
        )

    key, matrix, canonical_units = _resolve_upload_key_and_units(
        dtype_clean, matrix, units, area_km2
    )

    with _workspace_lock(username, safe_basin):
        # Validate date overlap BEFORE persisting raw .npz or upload_meta.json.
        candidate_loaded = _load_raw_uploaded_arrays(username, safe_basin)
        candidate_loaded[key] = (dates, matrix)
        _attach_overlapping_realtime_forcing(
            candidate_loaded, username, safe_basin, target_lead_time
        )
        if all(k in candidate_loaded for k in _CORE_KEYS):
            _common_date_bounds(candidate_loaded, require_overlap=True)

        lead1 = matrix[:, 0]
        stats = {
            name: require_finite_float(val, name=f'{data_type} {name}')
            for name, val in (
                ('min_val', float(np.nanmin(lead1))),
                ('max_val', float(np.nanmax(lead1))),
                ('mean_val', float(np.nanmean(lead1, dtype=np.float64))),
            )
        }
        entry_meta: dict[str, object] = {
            'basin_id': safe_basin,
            'filename': filename or f'{key}.csv',
            'uploaded_at': datetime.now(UTC).isoformat(),
            'start_date': _fmt_date(dates[0]),
            'end_date': _fmt_date(dates[-1]),
            'num_days': len(dates),
            'num_valid_days': int(np.isfinite(lead1).sum()),
            'num_lead_columns': len(parsed_leads),
            'parsed_leads': parsed_leads,
            'units': canonical_units,
            'original_units': units or canonical_units,
            'area_km2': area_km2,
            **stats,
        }

        data_root = _basin_data_root(username, safe_basin)
        raw_dir = data_root / 'raw_arrays'
        raw_dir.mkdir(parents=True, exist_ok=True)
        meta_path = assert_no_symlink_components(
            data_root / 'upload_meta.json', label='upload_meta.json'
        )
        npz_path = assert_no_symlink_components(
            raw_dir / f'{key}.npz', label='raw array'
        )
        meta = _read_json_dict(meta_path)
        meta[key] = entry_meta
        meta['basin_id'] = safe_basin

        with (
            atomic_write_path(npz_path, suffix='.npz.tmp') as tmp_npz,
            tmp_npz.open('wb') as handle,
        ):
            np.savez(
                handle,
                dates=dates.strftime('%Y-%m-%d').to_numpy(dtype='U10'),
                matrix=matrix,
                parsed_leads=np.array(parsed_leads, dtype=np.int32),
            )
        _atomic_write_json(meta_path, meta)

        _rebuild_local_zarr_stores(
            username,
            safe_basin,
            target_lead_time=target_lead_time,
            preloaded=candidate_loaded,
        )
        _invalidate_basin_sessions_for_upload(
            username, safe_basin, uploaded_key=key
        )
        return entry_meta


def _wipe_session_artifacts(
    sess_dir: Path,
    progress_key: tuple[str, str, str] | None = None,
) -> None:
    """Remove session ``run/`` and ``session_state.json`` without symlinks."""
    if sess_dir.is_dir() and not is_link_or_junction(sess_dir):
        safe_sess = assert_no_symlink_components(
            sess_dir, label='finetune session directory'
        )
        run_sub = safe_sess / 'run'
        if run_sub.exists() and not is_link_or_junction(run_sub):
            safe_rmtree(
                run_sub,
                root=safe_sess,
                direct_child_only=True,
                label='finetune session run_dir',
            )
        state_path = safe_sess / 'session_state.json'
        if state_path.exists() and not is_link_or_junction(state_path):
            state_path.unlink(missing_ok=True)
    if progress_key is not None:
        _clear_finetune_run_progress(*progress_key)


def _invalidate_basin_sessions_for_upload(
    username: str,
    basin_id: str,
    *,
    uploaded_key: str,
) -> None:
    """Clear stale sessions for ``basin_id`` under the basin workspace lock."""
    ws_basin_dir = (
        get_profile_manager().get_profile_dir(username)
        / 'finetune_workspace'
        / basin_id
    )
    if not ws_basin_dir.is_dir() or is_link_or_junction(ws_basin_dir):
        return
    safe_ws_dir = assert_no_symlink_components(
        ws_basin_dir, label='finetune_workspace'
    )
    for sess_dir in sorted(safe_ws_dir.iterdir()):
        if not sess_dir.is_dir() or is_link_or_junction(sess_dir):
            continue
        saved_mode = _saved_forcing_mode(
            _read_json_dict(sess_dir / 'session_state.json')
        )
        if uploaded_key in ('precip', 'temp') and saved_mode == 'global_only':
            continue
        _wipe_session_artifacts(sess_dir, (username, basin_id, sess_dir.name))


def upload_finetune_csv(
    username: str,
    basin_id: str,
    data_type: str,
    csv_content: str,
    **options: object,
) -> dict[str, object]:
    """Parse and store per-basin local CSV data (precip, temp, streamflow)."""
    _check_allowed_options(
        options, {'filename', 'units', 'area_km2', 'target_lead_time'}
    )
    filename = str(options.get('filename') or '')
    raw_units = options.get('units')
    units = str(raw_units) if raw_units is not None else None
    raw_area = options.get('area_km2')
    target_lead_time = _validate_positive_int(
        options.get('target_lead_time', 7), 'target_lead_time', min_val=1
    )

    dtype_clean = (data_type or '').strip().lower()
    if dtype_clean not in _SUPPORTED_DATA_TYPES:
        raise ValueError(
            f"Unsupported data_type '{data_type}'. "
            "Must be 'precip', 'temp', or 'streamflow'."
        )

    raw_df = _parse_raw_csv(csv_content)
    date_col = _identify_date_column(raw_df)
    basin_col = _identify_basin_column(raw_df, date_col)
    csv_basins = (
        _extract_unique_basins_from_df(raw_df, basin_col)
        if basin_col is not None
        else []
    )
    clipped_ids = {
        str(b['basin_id']) for b in list_user_clipped_basins(username)
    }

    if basin_col is not None and len(csv_basins) > 1:
        target_basins = [
            b for b in csv_basins if b in clipped_ids or b == basin_id
        ]
        if not target_basins:
            raise ValueError(
                f"Requested basin '{basin_id}' was not found in CSV column "
                f"'{basin_col}'. Available basins: {csv_basins[:10]}"
            )
    elif basin_col is not None and len(csv_basins) == 1:
        csv_basin = csv_basins[0]
        if csv_basin != basin_id:
            if csv_basin not in clipped_ids:
                raise ValueError(
                    f"CSV basin '{csv_basin}' does not match target basin "
                    f"'{basin_id}' and is not among the user's clipped "
                    'watersheds.'
                )
            basin_id, raw_area = csv_basin, None
        target_basins = [basin_id]
    else:
        target_basins = [basin_id]

    basin_series = (
        raw_df[basin_col].astype(str).str.strip()
        if basin_col is not None and csv_basins
        else None
    )
    results: dict[str, dict[str, object]] = {}
    for b_id in target_basins:
        df_slice = (
            raw_df.loc[basin_series == b_id]
            if basin_series is not None
            else raw_df
        )
        b_area = (
            _validate_finite_float(raw_area, 'area_km2', strictly_positive=True)
            if (raw_area is not None and b_id == basin_id)
            else _resolve_basin_area_km2(username, b_id)
        )
        results[b_id] = _save_single_basin_finetune_df(
            username,
            b_id,
            data_type,
            dtype_clean,
            df_slice,
            date_col=date_col,
            basin_col=basin_col,
            filename=filename,
            units=units,
            area_km2=b_area,
            target_lead_time=target_lead_time,
        )
    primary_b = basin_id if basin_id in results else target_basins[0]
    return {**results[primary_b], 'basins_uploaded': target_basins}


def clear_finetune_data(username: str, basin_id: str) -> dict[str, object]:
    """Delete uploaded local CSVs and fine-tuning sessions for ``basin_id``."""
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    profile_dir = get_profile_manager().get_profile_dir(username)
    with _workspace_lock(username, safe_basin):
        for raw_path, label in (
            (_basin_data_root(username, safe_basin), 'finetune_data'),
            (
                profile_dir / 'finetune_workspace' / safe_basin,
                'finetune_workspace',
            ),
        ):
            safe_path = assert_no_symlink_components(raw_path, label=label)
            if safe_path.exists():
                safe_rmtree(safe_path, label=label)
        _clear_finetune_run_progress(username, safe_basin)
    return {'status': 'cleared', 'basin_id': safe_basin}


def _find_basin_index(
    ds: xr.Dataset, basin_id: str
) -> tuple[str | None, int | None]:
    basin_coord = next(
        (c for c in _BASIN_COORD_CANDIDATES if c in ds.coords),
        None,
    )
    if basin_coord is None:
        return None, None
    for idx, raw_val in enumerate(ds.coords[basin_coord].to_numpy()):
        if decode_coord(raw_val) == basin_id:
            return basin_coord, idx
    return basin_coord, None


def _extract_var_lead_matrix(
    ds: xr.Dataset,
    basin_coord: str,
    b_idx: int,
    var_name: str,
    target_lead_time: int,
) -> _DateMatrix | None:
    if var_name not in ds.data_vars:
        return None
    sub = ds[var_name].isel({basin_coord: b_idx}).load()
    if sub.ndim == 2 and 'date' in sub.dims and 'lead_time' in sub.dims:  # noqa: PLR2004
        sub = sub.transpose('date', 'lead_time')
    dates = to_naive_utc_index(sub.coords['date'].to_numpy()).floor('D')
    if len(dates) == 0:
        return None
    vals = np.asarray(sub.to_numpy(), dtype=np.float32)
    mat = np.full((len(dates), target_lead_time), np.nan, dtype=np.float32)
    if vals.ndim == 2:  # noqa: PLR2004
        cols = min(vals.shape[1], target_lead_time)
        mat[:, :cols] = vals[:, :cols]
    elif vals.ndim == 1:
        mat[:, 0] = vals
    if not np.isfinite(mat[:, 0]).any():
        return None
    # Preserve NaNs for missing leads; never backfill from future observations.
    return dates, mat


def _read_zarr_basin_lead_matrix(
    zpath: Path,
    basin_id: str,
    var_name: str,
    target_lead_time: int,
) -> _DateMatrix | None:
    if not is_zarr_dir(zpath) or is_link_or_junction(zpath):
        return None
    with validate_and_open_zarr(zpath) as ds:
        if 'date' not in ds.coords:
            return None
        basin_coord, b_idx = _find_basin_index(ds, basin_id)
        if basin_coord is None or b_idx is None:
            return None
        return _extract_var_lead_matrix(
            ds, basin_coord, b_idx, var_name, target_lead_time
        )


def _profile_dynamics_dirs(username: str) -> tuple[Path, ...]:
    pm = get_profile_manager()
    return tuple(
        dict.fromkeys(
            (
                pm.get_realtime_dir(username, create=False) / 'dynamics',
                pm.get_realtime_dynamics_dir(username, create=False),
                pm.get_dynamics_dir(username, create=False),
            )
        )
    )


def _iter_product_zarrs(
    username: str, folders: Sequence[str]
) -> Iterator[tuple[str, Path]]:
    dirs = [
        base_dir
        for base_dir in _profile_dynamics_dirs(username)
        if not is_link_or_junction(base_dir) and base_dir.is_dir()
    ]
    for folder in folders:
        for base_dir in dirs:
            zpath = base_dir / folder / 'timeseries.zarr'
            if is_zarr_dir(zpath) and not is_link_or_junction(zpath):
                yield folder, zpath


def _scan_product_zarrs(
    username: str,
    basin_id: str,
    folder_groups: Mapping[str, Mapping[str, Sequence[str]]],
    target_lead_time: int,
) -> dict[str, _RtResult]:
    """Open each candidate product Zarr once to resolve pending var groups."""
    pending = {
        k for groups in folder_groups.values() for k, vs in groups.items() if vs
    }
    found: dict[str, _RtResult] = {}
    if not pending:
        return found
    for folder, zpath in _iter_product_zarrs(username, tuple(folder_groups)):
        groups = folder_groups[folder]
        wanted = [k for k in pending if groups.get(k)]
        if not wanted:
            continue
        with validate_and_open_zarr(zpath) as ds:
            if 'date' not in ds.coords:
                continue
            basin_coord, b_idx = _find_basin_index(ds, basin_id)
            if basin_coord is None or b_idx is None:
                continue
            for key in wanted:
                res = next(
                    (
                        r
                        for var in groups[key]
                        if (
                            r := _extract_var_lead_matrix(
                                ds, basin_coord, b_idx, var, target_lead_time
                            )
                        )
                        is not None
                    ),
                    None,
                )
                if res is not None:
                    found[key] = (res[0], res[1], folder)
                    pending.remove(key)
        if not pending:
            break
    return found


def _read_product_vars(
    username: str,
    basin_id: str,
    folders: Sequence[str],
    var_groups: Mapping[str, Sequence[str]],
    target_lead_time: int,
) -> dict[str, _RtResult]:
    return _scan_product_zarrs(
        username, basin_id, dict.fromkeys(folders, var_groups), target_lead_time
    )


def _extract_realtime_forcing_pair(
    username: str,
    basin_id: str,
    target_lead_time: int = 7,
    *,
    need_keys: Sequence[str] = ('precip', 'temp'),
) -> dict[str, _RtResult | None]:
    by_folder: dict[str, dict[str, list[str]]] = {}
    for key, cands in (
        ('precip', _REALTIME_PRECIP_CANDIDATES),
        ('temp', _REALTIME_TEMP_CANDIDATES),
    ):
        if key in need_keys:
            for folder, var in cands:
                by_folder.setdefault(folder, {}).setdefault(key, []).append(var)
    found = _scan_product_zarrs(username, basin_id, by_folder, target_lead_time)
    return {k: found.get(k) for k in need_keys}


def _attach_overlapping_realtime_forcing(
    loaded: _LoadedArrays,
    username: str,
    basin_id: str,
    target_lead_time: int,
    *,
    precomputed_rt: tuple[_RtResult | None, _RtResult | None] | None = None,
) -> None:
    if 'streamflow' not in loaded:
        return
    missing = [k for k in ('precip', 'temp') if k not in loaded]
    if not missing:
        return
    rt_map = (
        {'precip': precomputed_rt[0], 'temp': precomputed_rt[1]}
        if precomputed_rt is not None
        else _extract_realtime_forcing_pair(
            username, basin_id, target_lead_time, need_keys=missing
        )
    )
    sf_dates = loaded['streamflow'][0]
    sf_start, sf_end = sf_dates[0], sf_dates[-1]
    for key in missing:
        rt = rt_map.get(key)
        if rt is not None and max(sf_start, rt[0][0]) < min(sf_end, rt[0][-1]):
            loaded[key] = (rt[0], rt[1])


def _load_raw_uploaded_arrays(username: str, basin_id: str) -> _LoadedArrays:
    raw_dir = _basin_data_root(username, basin_id, create=False) / 'raw_arrays'
    loaded: _LoadedArrays = {}
    if not raw_dir.is_dir() or is_link_or_junction(raw_dir):
        return loaded
    for key in _CORE_KEYS:
        p = raw_dir / f'{key}.npz'
        if p.is_file() and not is_link_or_junction(p):
            with np.load(p, allow_pickle=False) as archive:
                dates = pd.to_datetime(archive['dates'], format='%Y-%m-%d')
                loaded[key] = (
                    pd.DatetimeIndex(dates),
                    archive['matrix'].astype(np.float32),
                )
    return loaded


def _resolve_forcing_mode(
    requested_mode: str | None,
    *,
    has_local_forcing: bool,
    has_global_forcing: bool,
) -> str:
    clean = (requested_mode or '').strip().lower()
    if clean in SUPPORTED_FORCING_MODES:
        if clean == 'local_only' and not has_local_forcing:
            return 'global_only'
        return clean
    if has_local_forcing and has_global_forcing:
        return 'global_and_local'
    if has_local_forcing:
        return 'local_only'
    return 'global_only'


def _load_uploaded_arrays(  # noqa: PLR0913
    username: str,
    basin_id: str,
    *,
    target_lead_time: int = 7,
    forcing_mode: str | None = None,
    raw_uploaded: _LoadedArrays | None = None,
    precomputed_rt: tuple[_RtResult | None, _RtResult | None] | None = None,
) -> _LoadedArrays:
    raw = (
        dict(raw_uploaded)
        if raw_uploaded is not None
        else _load_raw_uploaded_arrays(username, basin_id)
    )
    mode_clean = (forcing_mode or '').strip().lower()
    if mode_clean == 'local_only':
        return raw
    loaded = (
        {'streamflow': raw['streamflow']}
        if mode_clean == 'global_only' and 'streamflow' in raw
        else ({} if mode_clean == 'global_only' else dict(raw))
    )
    _attach_overlapping_realtime_forcing(
        loaded,
        username,
        basin_id,
        target_lead_time,
        precomputed_rt=precomputed_rt,
    )
    return loaded


def _common_date_bounds(
    loaded: Mapping[str, _DateMatrix],
    keys: Sequence[str] = _CORE_KEYS,
    *,
    require_overlap: bool = False,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_d = max(loaded[k][0][0] for k in keys)
    end_d = min(loaded[k][0][-1] for k in keys)
    if require_overlap and start_d >= end_d:
        raise ValueError(
            'Uploaded CSVs have no overlapping date range '
            f'(max start {start_d.date()} >= min end {end_d.date()}).'
        )
    return start_d, end_d


def _align_matrix_to_dates(
    pair: _DateMatrix | None,
    target_dates: pd.DatetimeIndex,
    num_cols: int,
) -> np.ndarray:
    out = np.full((len(target_dates), num_cols), np.nan, dtype=np.float32)
    if pair is not None:
        src_dates, src_mat = pair
        idx = src_dates.get_indexer(target_dates)
        valid = idx >= 0
        cols = min(src_mat.shape[1], num_cols)
        out[valid, :cols] = src_mat[idx[valid], :cols]
    return out


def _rebuild_local_zarr_stores(
    username: str,
    basin_id: str,
    *,
    target_lead_time: int = 7,
    forcing_mode: str | None = None,
    preloaded: _LoadedArrays | None = None,
) -> dict[str, object] | None:
    """Write ``LOCAL_FORCING/timeseries.zarr`` and ``streamflow.zarr``."""
    loaded = (
        preloaded
        if preloaded is not None
        else _load_uploaded_arrays(
            username,
            basin_id,
            target_lead_time=target_lead_time,
            forcing_mode=forcing_mode,
        )
    )
    if not all(k in loaded for k in _CORE_KEYS):
        return None

    start_date, end_date = _common_date_bounds(loaded, require_overlap=True)
    common_dates = pd.date_range(start_date, end_date, freq='D')
    precip_mat = _align_matrix_to_dates(
        loaded['precip'], common_dates, target_lead_time
    )
    temp_mat = _align_matrix_to_dates(
        loaded['temp'], common_dates, target_lead_time
    )
    sf_series = _align_matrix_to_dates(loaded['streamflow'], common_dates, 1)[
        :, 0
    ]

    zarr_root = _basin_data_root(username, basin_id) / 'zarr_store'
    local_dyn_dir = zarr_root / 'local_dyn' / 'LOCAL_FORCING'
    local_dyn_dir.mkdir(parents=True, exist_ok=True)
    basin_coord = np.array([basin_id], dtype=object)

    forcing_ds = xr.Dataset(
        {
            'local_precipitation': (
                ('basin', 'date', 'lead_time'),
                precip_mat[np.newaxis, :, :],
            ),
            'local_temperature': (
                ('basin', 'date', 'lead_time'),
                temp_mat[np.newaxis, :, :],
            ),
        },
        coords={
            'basin': basin_coord,
            'date': common_dates,
            'lead_time': pd.timedelta_range(
                start='1D', periods=target_lead_time, freq='D'
            ),
        },
    )
    atomic_write_zarr_v2(
        forcing_ds,
        local_dyn_dir / 'timeseries.zarr',
        chunk_spec={'basin': 1, 'date': 365, 'lead_time': target_lead_time},
        coerce_string_coords=True,
    )
    sf_ds = xr.Dataset(
        {'streamflow': (('basin', 'date'), sf_series[np.newaxis, :])},
        coords={'basin': basin_coord, 'date': common_dates},
    )
    atomic_write_zarr_v2(
        sf_ds,
        zarr_root / 'streamflow.zarr',
        chunk_spec={'basin': 1, 'date': 365},
        coerce_string_coords=True,
    )
    atomic_write_text(
        zarr_root / 'basin.txt', f'{basin_id}\n', suffix='.txt.tmp'
    )
    return {
        'start_date': _fmt_date(common_dates[0]),
        'end_date': _fmt_date(common_dates[-1]),
        'num_days': len(common_dates),
    }


def _read_statics_zarr_for_basin(
    statics_zarr: Path, basin_id: str
) -> dict[str, float]:
    if not is_zarr_dir(statics_zarr) or is_link_or_junction(statics_zarr):
        return {}
    with validate_and_open_zarr(statics_zarr) as ds:
        basin_coord, b_idx = _find_basin_index(ds, basin_id)
        if basin_coord is None or b_idx is None:
            return {}
        sub = ds.isel({basin_coord: b_idx}).load()

    out: dict[str, float] = {}
    for var_name in sub.data_vars:
        if (
            val := clean_float(sub[var_name].values, decimals=None)
        ) is not None:
            out[str(var_name)] = val
    return out


def _load_profile_static_attributes_for_basin(
    username: str, basin_id: str
) -> dict[str, float]:
    """Load real static attributes for ``basin_id`` from the user profile."""
    pm = get_profile_manager()
    found = _read_statics_zarr_for_basin(
        pm.get_statics_zarr_path(username, create=False), basin_id
    )
    found.update(
        read_profile_static_csv_attributes(
            (
                pm.get_caravan_attributes_dir(username, create=False),
                pm.get_attributes_dir(username, create=False),
            ),
            basin_id,
            numeric_only=True,
        )
    )
    return found


def clean_basin_display_name(
    raw_name: object,
    reach_attrs: object,
    basin_id: str,
) -> str:
    """Return a clean human-readable basin name without internal prefixes."""
    if isinstance(raw_name, str) and raw_name.strip():
        stripped = _CATCHMENT_PREFIX_STRIP_RE.sub('', raw_name.strip()).strip()
        if stripped and not _AUTO_WRAPPER_NAME_RE.match(stripped):
            return _CATCHMENT_ID_PREFIX_RE.sub('', stripped)
    if isinstance(reach_attrs, dict):
        river_name = reach_attrs.get('river_name')
        if isinstance(river_name, str) and river_name.strip():
            return river_name.strip()
    return _CATCHMENT_ID_PREFIX_RE.sub('', str(basin_id or '').strip()) or str(
        basin_id
    )


def list_user_clipped_basins(username: str) -> list[dict[str, object]]:
    """Return clipped/delineated watersheds in the user's account."""
    basins: list[dict[str, object]] = []
    seen: set[str] = set()
    for feat in get_profile_manager().load_watersheds(username, create=False):
        if not isinstance(feat, dict):
            continue
        raw_props = feat.get('properties')
        props = raw_props if isinstance(raw_props, dict) else {}
        cid = str(props.get('catchment_id') or feat.get('id') or '').strip()
        if not cid or cid in seen:
            continue
        seen.add(cid)
        area_km2 = extract_area_from_props(
            props, cid, include_extended_keys=True
        )
        if area_km2 is None:
            area_km2 = extract_area_from_props(
                _load_profile_static_attributes_for_basin(username, cid), cid
            )
        basins.append(
            {
                'basin_id': cid,
                'name': clean_basin_display_name(
                    props.get('name'), props.get('reach_attributes'), cid
                ),
                'area_km2': area_km2,
                'source': str(props.get('source') or 'delineated'),
            }
        )
    return basins


def _resolve_basin_area_km2(username: str, basin_id: str) -> float | None:
    """Resolve drainage area in km² from clipped polygons or static attrs."""
    clean_id = (basin_id or '').strip()
    return resolve_basin_area_km2(
        username,
        clean_id,
        fallback_loader=lambda: _load_profile_static_attributes_for_basin(
            username, clean_id
        ),
        allow_missing=True,
        include_extended_keys=True,
        pm=get_profile_manager(),
    )


def _build_product_dataset_for_finetune(
    user_basin: tuple[str, str],
    prod_bands: tuple[str, list[str]],
    time_coords: tuple[pd.DatetimeIndex, pd.TimedeltaIndex],
    *,
    is_forecast: bool,
    use_global_data: bool,
) -> xr.Dataset:
    username, basin_id = user_basin
    prod, bands = prod_bands
    dates, lead_coords = time_coords
    prod_upper = prod.upper()
    num_cols = len(lead_coords) if is_forecast else 1
    found = (
        _read_product_vars(
            username,
            basin_id,
            _PRODUCT_DIR_ALIASES.get(prod_upper, (prod_upper,)),
            {v: (v,) for v in bands},
            num_cols,
        )
        if use_global_data
        else {}
    )
    dims: tuple[str, ...] = (
        ('basin', 'date', 'lead_time') if is_forecast else ('basin', 'date')
    )
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for var_name in bands:
        res = found.get(var_name)
        aligned = _align_matrix_to_dates(
            (res[0], res[1]) if res is not None else None, dates, num_cols
        )
        arr = aligned[np.newaxis, :, :] if is_forecast else aligned[None, :, 0]
        data_vars[var_name] = (dims, arr)

    coords: dict[str, object] = {
        'basin': np.array([basin_id], dtype=object),
        'date': dates,
    }
    if is_forecast:
        coords['lead_time'] = lead_coords
    return xr.Dataset(data_vars, coords=coords)


def _has_any_valid_group(
    global_dyn_dir: Path, input_groups: Mapping[str, Sequence[str]]
) -> bool:
    for prod, bands in input_groups.items():
        if not bands or prod == 'local_forcing':
            continue
        zpath = global_dyn_dir / prod.upper() / 'timeseries.zarr'
        if not is_zarr_dir(zpath) or is_link_or_junction(zpath):
            continue
        with validate_and_open_zarr(zpath) as ds:
            if all(
                b in ds.data_vars and bool(np.isfinite(ds[b].to_numpy()).any())
                for b in bands
            ):
                return True
    return False


def _has_native_global_inputs(global_dyn_dir: Path, base_cfg: Config) -> bool:
    return _has_any_valid_group(
        global_dyn_dir, _input_groups(base_cfg.hindcast_inputs)
    ) and _has_any_valid_group(
        global_dyn_dir, _input_groups(base_cfg.forecast_inputs)
    )


def _prepare_finetune_zarr_stores(
    username: str,
    base_cfg: Config,
    basin_id: str,
    dates: pd.DatetimeIndex,
    *,
    use_global_data: bool = True,
) -> tuple[Path, Path]:
    """Write global product Zarr stores and real basin static attributes."""
    zarr_root = _basin_data_root(username, basin_id) / 'zarr_store'
    global_dyn_dir = zarr_root / 'global_dyn_placeholders'
    lead_time = int(base_cfg.lead_time)
    lead_coords = pd.timedelta_range(start='1D', periods=lead_time, freq='D')

    hindcast_in = _input_groups(base_cfg.hindcast_inputs)
    forecast_in = _input_groups(base_cfg.forecast_inputs)
    for prod in sorted(
        (set(hindcast_in) | set(forecast_in)) - {'local_forcing'}
    ):
        pdir = global_dyn_dir / prod.upper() / 'timeseries.zarr'
        pdir.parent.mkdir(parents=True, exist_ok=True)
        bands = sorted(
            set(hindcast_in.get(prod, [])) | set(forecast_in.get(prod, []))
        )
        is_fc = prod in forecast_in
        ds = _build_product_dataset_for_finetune(
            (username, basin_id),
            (prod, bands),
            (dates, lead_coords),
            is_forecast=is_fc,
            use_global_data=use_global_data,
        )
        chunk_spec = (
            {'basin': 1, 'date': 365, 'lead_time': lead_time}
            if is_fc
            else {'basin': 1, 'date': 365}
        )
        atomic_write_zarr_v2(
            ds, pdir, chunk_spec=chunk_spec, coerce_string_coords=True
        )

    attr_path = zarr_root / 'attributes.zarr'
    required_attrs = list(base_cfg.static_attributes or [])
    basin_attrs = _load_profile_static_attributes_for_basin(username, basin_id)
    if not basin_attrs and required_attrs:
        raise FileNotFoundError(
            f"Static attributes for basin '{basin_id}' were not found in "
            f"profile '{username}'. Extract or upload catchment static "
            'attributes before fine-tuning.'
        )

    missing_attrs = [a for a in required_attrs if a not in basin_attrs]
    if missing_attrs:
        raise KeyError(
            f"Basin '{basin_id}' is missing required static attribute(s): "
            f'{missing_attrs}'
        )

    attr_ds = xr.Dataset(
        {
            attr: (('basin',), np.array([basin_attrs[attr]], dtype=np.float32))
            for attr in required_attrs
        },
        coords={'basin': np.array([basin_id], dtype=object)},
    )
    atomic_write_zarr_v2(
        attr_ds, attr_path, chunk_spec={'basin': 1}, coerce_string_coords=True
    )
    return global_dyn_dir, attr_path


def _min_required_days(lead_time: int, predict_last_n: int) -> int:
    target_horizon = max(lead_time, predict_last_n)
    min_seq = max(_MIN_SEQ_LENGTH, target_horizon)
    return min_seq + lead_time + target_horizon + (_MIN_SAMPLE_DAYS - 2)


def compute_partition_dates(
    dates: pd.DatetimeIndex,
    *,
    base_seq_length: int,
    lead_time: int,
    split_ratio: float = 0.7,
    predict_last_n: int | None = None,
) -> dict[str, object]:
    """Compute effective sequence length and disjoint train/val date bounds."""
    ratio_val = _validate_finite_float(
        split_ratio,
        'split_ratio',
        min_val=_MIN_SPLIT_RATIO,
        max_val=_MAX_SPLIT_RATIO,
    )
    lead_val = _validate_positive_int(lead_time, 'lead_time', min_val=1)
    base_seq_val = _validate_positive_int(
        base_seq_length, 'base_seq_length', min_val=1
    )
    pred_last = (
        _validate_positive_int(predict_last_n, 'predict_last_n', min_val=1)
        if predict_last_n is not None
        else lead_val
    )
    target_horizon = max(lead_val, pred_last)
    min_seq = max(_MIN_SEQ_LENGTH, target_horizon)
    num_days = len(dates)
    min_required = _min_required_days(lead_val, pred_last)
    if num_days < min_required:
        raise ValueError(
            f'Uploaded record has {num_days} overlapping days, but at least '
            f'{min_required} days are required for lead_time={lead_val} and '
            f'disjoint train/validation windows.'
        )

    max_allowed_seq = max(
        min_seq, (num_days - lead_val - target_horizon - 4) // 2
    )
    eff_seq_length = min(base_seq_val, max_allowed_seq)

    first_sample_idx = eff_seq_length
    last_sample_idx = num_days - lead_val
    usable_sample_days = (last_sample_idx - first_sample_idx + 1) - (
        target_horizon - 1
    )
    if usable_sample_days < _MIN_SAMPLE_DAYS:
        raise ValueError(
            f'Insufficient valid sample dates ({usable_sample_days}) after '
            f'accounting for seq_length={eff_seq_length} and '
            f'lead_time={lead_val}.'
        )

    train_count = max(
        2,
        min(
            usable_sample_days - 2,
            round(usable_sample_days * ratio_val),
        ),
    )
    split_sample_idx = first_sample_idx + train_count - 1
    val_start_idx = split_sample_idx + target_horizon
    val_count = last_sample_idx - val_start_idx + 1

    return {
        'effective_seq_length': eff_seq_length,
        'base_seq_length': base_seq_val,
        'seq_length_shortened': eff_seq_length < base_seq_val,
        'lead_time': lead_val,
        'split_ratio': round(train_count / usable_sample_days, 3),
        'record_start_date': _fmt_date(dates[0]),
        'record_end_date': _fmt_date(dates[-1]),
        'train_start_date': _fmt_date(dates[first_sample_idx]),
        'train_end_date': _fmt_date(dates[split_sample_idx]),
        'validation_start_date': _fmt_date(dates[val_start_idx]),
        'validation_end_date': _fmt_date(dates[last_sample_idx]),
        'split_date': _fmt_date(dates[split_sample_idx]),
        'train_sample_days': int(train_count),
        'validation_sample_days': int(val_count),
        'total_days': int(num_days),
    }


def _compute_metrics(
    obs: np.ndarray, sim: np.ndarray
) -> dict[str, float | None]:
    mask = np.isfinite(obs) & np.isfinite(sim)
    if int(mask.sum()) < _MIN_METRIC_POINTS:
        return {'nse': None, 'kge': None, 'rmse': None}
    o = obs[mask].astype(np.float64)
    s = sim[mask].astype(np.float64)
    diff = s - o
    rmse = float(np.sqrt(np.mean(diff * diff)))

    std_o = float(np.std(o))
    std_s = float(np.std(s))
    mean_o = float(np.mean(o))
    mean_s = float(np.mean(s))

    denom = float(np.sum((o - mean_o) ** 2))
    nse = (
        float(1.0 - np.sum(diff * diff) / denom)
        if std_o > _METRIC_EPS and denom > 0.0
        else None
    )

    if (
        std_o > _METRIC_EPS
        and std_s > _METRIC_EPS
        and abs(mean_o) > _METRIC_EPS
    ):
        r = float(np.corrcoef(o, s)[0, 1])
        alpha = std_s / std_o
        beta = mean_s / mean_o
        kge = float(
            1.0
            - math.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
        )
    else:
        kge = None
    return {
        'nse': clean_float(nse),
        'kge': clean_float(kge),
        'rmse': clean_float(rmse),
    }


def _append_subkey_to_spec(spec: dict[str, object], grp: str, sub: str) -> None:
    existing = spec.get(grp)
    if existing is True:
        return
    sub_list = [str(x) for x in existing] if isinstance(existing, list) else []
    if sub not in sub_list:
        sub_list.append(sub)
    spec[grp] = sub_list


def _prune_missing_local_forcing_from_spec(
    spec: dict[str, object],
    target_model: torch.nn.Module,
) -> None:
    for grp, subspec in list(spec.items()):
        if not (isinstance(subspec, list) and 'local_forcing' in subspec):
            continue
        grp_mod = getattr(target_model, grp, None)
        if grp_mod is None or (
            isinstance(grp_mod, torch.nn.ModuleDict)
            and 'local_forcing' not in grp_mod
        ):
            filtered = [k for k in subspec if k != 'local_forcing']
            if filtered:
                spec[grp] = filtered
            else:
                del spec[grp]


def _build_finetune_modules_spec(
    selected_components: list[str] | dict[str, object] | None,
    model: torch.nn.Module,
) -> dict[str, object]:
    """Convert UI component selections into ``Config.finetune_modules``."""
    target_model = getattr(model, '_orig_mod', model)
    newly_init: set[tuple[str, str]] = (
        set(target_model.newly_initialized_embeddings)
        if isinstance(target_model, BaseModel)
        else set()
    )

    spec: dict[str, object] = {}
    if isinstance(selected_components, dict):
        for k, v in selected_components.items():
            spec[str(k)] = v
    elif isinstance(selected_components, list):
        for item in selected_components:
            token = str(item).strip()
            if not token:
                continue
            if '.' in token:
                grp, sub = token.split('.', 1)
                _append_subkey_to_spec(spec, grp, sub)
            else:
                spec[token] = True

    _prune_missing_local_forcing_from_spec(spec, target_model)

    if not spec:
        module_parts = list(getattr(target_model, 'module_parts', []))
        default_head = _default_head_component_name(module_parts)
        spec[default_head] = True

    for grp, prod in sorted(newly_init):
        _append_subkey_to_spec(spec, grp, prod)

    return spec


def _apply_freeze_spec(
    model: torch.nn.Module, finetune_modules: dict[str, object]
) -> list[str]:
    """Freeze all parameters except those enabled in ``finetune_modules``."""
    try:
        return apply_finetune_freeze_spec(
            model, finetune_modules, unknown_exc=KeyError
        )
    except KeyError as exc:
        if 'Unresolved module name' in str(exc):
            raise KeyError(f'Unknown finetune module: {exc}') from exc
        raise


def _mask_batch_features(
    xs_raw: dict[str, object], feature_names: frozenset[str]
) -> dict[str, object]:
    """Return shallow batch copy with ``feature_names`` masked where safe."""
    masked_batch = dict(xs_raw)
    for group_key in ('x_d_hindcast', 'x_d_forecast'):
        feat_dict = xs_raw.get(group_key)
        if not isinstance(feat_dict, dict):
            continue
        other_tensors = [
            t
            for k, t in feat_dict.items()
            if k not in feature_names
            and k not in {'hindcast_counter', 'forecast_counter'}
            and isinstance(t, torch.Tensor)
        ]
        if not other_tensors:
            continue
        any_other_finite: torch.Tensor | None = None
        for tensor in other_tensors:
            finite = torch.isfinite(tensor).all(dim=-1, keepdim=True)
            any_other_finite = (
                finite
                if any_other_finite is None
                else (any_other_finite | finite)
            )
        new_dict = dict(feat_dict)
        for fname in feature_names:
            val = feat_dict.get(fname)
            if isinstance(val, torch.Tensor) and any_other_finite is not None:
                nan_fill = torch.full_like(val, float('nan'))
                new_dict[fname] = torch.where(any_other_finite, nan_fill, val)
        masked_batch[group_key] = new_dict
    return masked_batch


def _make_loader(
    dataset: BaseDataset,
    batch_size: int,
    *,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
) -> MultimetDataLoader:
    return MultimetDataLoader(
        dataset,
        lazy_load=False,
        logging_level=logging.INFO,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=dataset.collate_fn,
        generator=generator,
    )


def _evaluate_dataset_predictions(
    ctx: _EpochEvalContext,
    dataset: BaseDataset,
    *,
    mask_features: frozenset[str] | None = None,
) -> tuple[float, list[float | None], list[float | None]]:
    """Evaluate loss and unscaled streamflow predictions across a dataset."""
    model = ctx.model
    model.eval()
    lead_time = int(getattr(dataset, 'lead_time', 1))
    loader = _make_loader(dataset, 64)

    sf_var = ctx.scaler.scaler['streamflow']
    sf_center = float(sf_var.sel(parameter='center').values)
    sf_scale = float(sf_var.sel(parameter='scale').values)

    loss_sum = 0.0
    loss_count = 0
    full_dates = ctx.common_dates
    sim_lead1: list[float | None] = [None] * len(full_dates)
    sim_lead_last: list[float | None] = [None] * len(full_dates)
    date_to_pos = {d: i for i, d in enumerate(full_dates)}

    with torch.no_grad():
        for xs_raw in loader:
            check_current_job_cancelled()
            xs_in = (
                _mask_batch_features(xs_raw, mask_features)
                if mask_features
                else xs_raw
            )
            xs = model.pre_model_hook(xs_in, is_train=False)
            output = model(xs)
            loss_val, _ = ctx.loss_obj(output, xs)
            forecast_slice = model.point_prediction(output)[:, -lead_time:, 0]
            fallback_n = int(forecast_slice.shape[0])
            gt_keys = getattr(ctx.loss_obj, '_ground_truth_keys', None) or (
                'y',
                'y_forecast',
            )
            pred_n = int(getattr(ctx.loss_obj, '_predict_last_n', 0) or 0)
            target_n = 0
            saw_target = False
            for key in gt_keys:
                val = xs.get(key)
                if isinstance(val, torch.Tensor):
                    saw_target = True
                    sliced = (
                        val[:, -pred_n:] if pred_n > 0 and val.ndim > 1 else val
                    )
                    target_n += int(torch.isfinite(sliced).sum().item())
            batch_n = target_n if saw_target else fallback_n
            if torch.isfinite(loss_val) and batch_n > 0:
                loss_sum += float(loss_val.item()) * batch_n
                loss_count += batch_n
            unscaled = (
                forecast_slice.detach().cpu().numpy() * sf_scale + sf_center
            )
            if ctx.clip_targets_to_zero:
                unscaled = np.clip(unscaled, a_min=0.0, a_max=None)
            batch_dates = np.asarray(xs_raw['date'])
            for row_idx in range(unscaled.shape[0]):
                pos1 = date_to_pos.get(
                    pd.Timestamp(batch_dates[row_idx, -lead_time])
                )
                if pos1 is not None and np.isfinite(unscaled[row_idx, 0]):
                    sim_lead1[pos1] = round(float(unscaled[row_idx, 0]), 4)
                pos_last = date_to_pos.get(
                    pd.Timestamp(batch_dates[row_idx, -1])
                )
                if pos_last is not None and np.isfinite(unscaled[row_idx, -1]):
                    sim_lead_last[pos_last] = round(
                        float(unscaled[row_idx, -1]), 4
                    )

    mean_loss = loss_sum / loss_count if loss_count > 0 else float('nan')
    return mean_loss, sim_lead1, sim_lead_last


def _populate_realtime_upload_meta(
    loaded: _LoadedArrays,
    upload_meta: dict[str, object],
) -> None:
    if 'streamflow' not in loaded:
        return
    for k_name, unit_str in (('precip', 'mm/day'), ('temp', 'degC')):
        if k_name in loaded and k_name not in upload_meta:
            d_idx, mat = loaded[k_name]
            upload_meta[k_name] = {
                'filename': 'Profile Forcing',
                'source': 'realtime_dynamics',
                'start_date': _fmt_date(d_idx[0]),
                'end_date': _fmt_date(d_idx[-1]),
                'num_days': len(d_idx),
                'num_valid_days': int(np.isfinite(mat[:, 0]).sum()),
                'num_lead_columns': int(mat.shape[1]),
                'units': unit_str,
            }


def _align_lead1_series(
    pair: _DateMatrix | None, common_dates: pd.DatetimeIndex
) -> list[float | None] | None:
    if pair is None:
        return None
    return sanitize_preview_list(
        _align_matrix_to_dates(pair, common_dates, 1)[:, 0]
    )


def _product_has_basin_in_zarr(
    username: str, basin_id: str, prod_upper: str
) -> bool:
    aliases = _PRODUCT_DIR_ALIASES.get(prod_upper, (prod_upper,))
    for _, zpath in _iter_product_zarrs(username, aliases):
        with validate_and_open_zarr(zpath) as ds:
            if _find_basin_index(ds, basin_id)[1] is not None:
                return True
    return False


def _scan_single_product_spec(
    username: str,
    basin_id: str,
    spec: _ProductSpec,
    model_prods_lower: set[str],
    target_lead_time: int,
) -> tuple[
    dict[str, object],
    dict[str, object] | None,
    _RtResult | None,
    _RtResult | None,
]:
    found = _read_product_vars(
        username,
        basin_id,
        spec.folders,
        {'precip': spec.precip_vars, 'temp': spec.temp_vars},
        target_lead_time,
    )
    p_res = found.get('precip')
    t_res = found.get('temp')
    d_list = [r[0] for r in (p_res, t_res) if r is not None]
    if d_list:
        p_start, p_end = min(d[0] for d in d_list), max(d[-1] for d in d_list)
        p_days = max(0, int((p_end - p_start).days) + 1)
        start_str: str | None = _fmt_date(p_start)
        end_str: str | None = _fmt_date(p_end)
        extracted: dict[str, object] | None = {
            'product': spec.product,
            'label': spec.label,
            'role': spec.role,
            'precip': (p_res[0], p_res[1]) if p_res is not None else None,
            'temp': (t_res[0], t_res[1]) if t_res is not None else None,
        }
    else:
        p_days, start_str, end_str, extracted = 0, None, None, None

    detail: dict[str, object] = {
        'product': spec.product,
        'label': spec.label,
        'role': spec.role,
        'required_by_model': any(
            k in model_prods_lower for k in spec.model_keys
        ),
        'available': bool(d_list),
        'has_precip': p_res is not None,
        'has_temp': t_res is not None,
        'start_date': start_str,
        'end_date': end_str,
        'num_days': p_days,
    }
    return detail, extracted, p_res, t_res


def _scan_global_products_single_pass(
    username: str,
    basin_id: str,
    selected_model: dict[str, object],
    target_lead_time: int,
) -> tuple[
    list[dict[str, object]],
    dict[str, dict[str, object]],
    list[str],
    list[str],
    _RtResult | None,
    _RtResult | None,
]:
    """Read profile global dynamics once for coverage, previews, and checks."""
    hc_groups = selected_model.get('base_hindcast_products')
    fc_groups = selected_model.get('base_forecast_products')
    model_prods = sorted(
        (
            set(hc_groups if isinstance(hc_groups, list) else [])
            | set(fc_groups if isinstance(fc_groups, list) else [])
        )
        - {'local_forcing'}
    )
    model_prods_lower = {str(x).strip().lower() for x in model_prods}

    product_details: list[dict[str, object]] = []
    extracted_products: dict[str, dict[str, object]] = {}
    found_keys_lower: set[str] = set()
    by_prod_p: dict[str, _RtResult] = {}
    by_prod_t: dict[str, _RtResult] = {}

    for spec in _FINETUNE_INPUT_PRODUCT_SPECS:
        detail, extracted, p_res, t_res = _scan_single_product_spec(
            username, basin_id, spec, model_prods_lower, target_lead_time
        )
        product_details.append(detail)
        if extracted is not None:
            extracted_products[spec.product] = extracted
            found_keys_lower.update(k.lower() for k in spec.model_keys)
            if p_res is not None:
                by_prod_p[spec.product] = p_res
            if t_res is not None:
                by_prod_t[spec.product] = t_res

    rt_precip = next(
        (
            by_prod_p[s.product]
            for s in _REALTIME_PRODUCT_SPECS
            if s.product in by_prod_p
        ),
        None,
    )
    rt_temp = next(
        (
            by_prod_t[s.product]
            for s in _REALTIME_PRODUCT_SPECS
            if s.product in by_prod_t
        ),
        None,
    )

    products_found: list[str] = []
    products_missing: list[str] = []
    for prod in model_prods:
        prod_str = str(prod)
        target_list = (
            products_found
            if prod_str.lower() in found_keys_lower
            or _product_has_basin_in_zarr(username, basin_id, prod_str.upper())
            else products_missing
        )
        target_list.append(prod_str)

    return (
        product_details,
        extracted_products,
        products_found,
        products_missing,
        rt_precip,
        rt_temp,
    )


def _inspect_global_forcing_coverage(
    username: str,
    basin_id: str,
    selected_model: dict[str, object],
    raw_uploaded: _LoadedArrays,
) -> tuple[
    dict[str, object],
    _RtResult | None,
    _RtResult | None,
    dict[str, dict[str, object]],
]:
    lead_val = int(str(selected_model['lead_time']))
    min_req_days = _min_required_days(
        lead_val, int(str(selected_model['predict_last_n']))
    )
    (
        product_details,
        extracted_products,
        products_found,
        products_missing,
        rt_precip,
        rt_temp,
    ) = _scan_global_products_single_pass(
        username, basin_id, selected_model, lead_val
    )

    archive_exists = rt_precip is not None and rt_temp is not None
    if rt_precip is not None and rt_temp is not None:
        g_start = max(rt_precip[0][0], rt_temp[0][0])
        g_end = min(rt_precip[0][-1], rt_temp[0][-1])
        g_days = max(0, int((g_end - g_start).days) + 1)
        g_start_str, g_end_str = _fmt_date(g_start), _fmt_date(g_end)
    else:
        g_start = g_end = pd.Timestamp.min
        g_days, g_start_str, g_end_str = 0, None, None

    if 'streamflow' in raw_uploaded:
        sf_dates = raw_uploaded['streamflow'][0]
        sf_start, sf_end, sf_days = sf_dates[0], sf_dates[-1], len(sf_dates)
        sf_start_str: str | None = _fmt_date(sf_start)
        sf_end_str: str | None = _fmt_date(sf_end)
        ov_start, ov_end = max(sf_start, g_start), min(sf_end, g_end)
        overlap_days = (
            max(0, int((ov_end - ov_start).days) + 1)
            if archive_exists and ov_start <= ov_end
            else 0
        )
        coverage_ratio = (
            round(min(1.0, overlap_days / max(1, sf_days)), 3)
            if sf_days > 0
            else 0.0
        )
        has_sufficient_overlap = overlap_days >= min_req_days
        full_coverage = archive_exists and overlap_days >= max(1, sf_days - 3)
        today_utc = pd.Timestamp.now('UTC').tz_localize(None).floor('D')
        recommended_lookback_days = min(
            _MAX_RECOMMENDED_LOOKBACK_DAYS,
            max(365, int((today_utc - sf_start).days) + 14),
        )
    else:
        sf_start_str = sf_end_str = None
        sf_days, overlap_days = 0, g_days
        coverage_ratio = 1.0 if archive_exists else 0.0
        has_sufficient_overlap = archive_exists and g_days >= min_req_days
        full_coverage = has_sufficient_overlap
        recommended_lookback_days = 365

    status_info: dict[str, object] = {
        'archive_exists_for_basin': archive_exists,
        'has_basin_archive': archive_exists,
        'has_sufficient_overlap': has_sufficient_overlap,
        'full_coverage': full_coverage,
        'fully_covers_streamflow': full_coverage,
        'needs_extraction': not (archive_exists and has_sufficient_overlap),
        'precip_product': rt_precip[2] if rt_precip is not None else None,
        'temp_product': rt_temp[2] if rt_temp is not None else None,
        'global_start_date': g_start_str,
        'global_end_date': g_end_str,
        'global_days': g_days,
        'streamflow_start_date': sf_start_str,
        'streamflow_end_date': sf_end_str,
        'streamflow_days': sf_days,
        'overlap_days': overlap_days,
        'min_required_days': min_req_days,
        'coverage_ratio': coverage_ratio,
        'products_found': products_found,
        'products_missing': products_missing,
        'product_details': product_details,
        'available_global_products': [
            str(d['product']) for d in product_details if d.get('available')
        ],
        'missing_global_products': [
            str(d['product']) for d in product_details if not d.get('available')
        ],
        'recommended_lookback_days': recommended_lookback_days,
    }
    return status_info, rt_precip, rt_temp, extracted_products


def _make_input_product_entry(  # noqa: PLR0913
    product: str,
    label: str,
    role: str,
    common_dates: pd.DatetimeIndex,
    *,
    p_pair: _DateMatrix | None,
    t_pair: _DateMatrix | None,
) -> dict[str, object]:
    p_aligned = _align_lead1_series(p_pair, common_dates) or []
    t_aligned = _align_lead1_series(t_pair, common_dates) or []
    return {
        'product': product,
        'label': label,
        'role': role,
        'has_precip': any(x is not None for x in p_aligned),
        'has_temp': any(x is not None for x in t_aligned),
        'precip': p_aligned,
        'temp': t_aligned,
    }


def _build_input_products_payload(
    common_dates: pd.DatetimeIndex,
    extracted_products: dict[str, dict[str, object]] | None,
    raw_local_precip: _DateMatrix | None,
    raw_local_temp: _DateMatrix | None,
) -> dict[str, dict[str, object]]:
    input_products: dict[str, dict[str, object]] = {}
    for prod_code, pdata in (extracted_products or {}).items():
        p_pair, t_pair = pdata.get('precip'), pdata.get('temp')
        input_products[prod_code] = _make_input_product_entry(
            prod_code,
            str(pdata.get('label', prod_code)),
            str(pdata.get('role', 'forecast')),
            common_dates,
            p_pair=p_pair if isinstance(p_pair, tuple) else None,
            t_pair=t_pair if isinstance(t_pair, tuple) else None,
        )
    local_entry = _make_input_product_entry(
        'LOCAL_CSV',
        'LOCAL CSV',
        'hindcast',
        common_dates,
        p_pair=raw_local_precip,
        t_pair=raw_local_temp,
    )
    if local_entry['has_precip'] or local_entry['has_temp']:
        input_products['LOCAL_CSV'] = local_entry
    return input_products


def _build_workspace_timeseries_and_partition(  # noqa: PLR0913
    loaded: _LoadedArrays,
    selected_model: dict[str, object],
    *,
    data_ready: bool,
    active_split: float,
    raw_local_precip: _DateMatrix | None = None,
    rt_precip: _RtResult | None = None,
    raw_local_temp: _DateMatrix | None = None,
    extracted_products: dict[str, dict[str, object]] | None = None,
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    if not loaded:
        return None, None
    active_keys = (
        _CORE_KEYS
        if data_ready
        else tuple(k for k in _CORE_KEYS if k in loaded)
    )
    start_d, end_d = _common_date_bounds(loaded, active_keys)
    if start_d > end_d:
        return None, None

    common_dates = pd.date_range(start_d, end_d, freq='D')

    def _extract_lead1(key: str) -> list[float | None]:
        res = _align_lead1_series(loaded.get(key), common_dates)
        return res if res is not None else [None] * len(common_dates)

    try:
        partition_info: dict[str, object] | None = compute_partition_dates(
            common_dates,
            base_seq_length=int(str(selected_model['seq_length'])),
            lead_time=int(str(selected_model['lead_time'])),
            split_ratio=active_split,
            predict_last_n=int(str(selected_model['predict_last_n'])),
        )
    except ValueError:
        partition_info = None

    precip_global = (
        _align_lead1_series((rt_precip[0], rt_precip[1]), common_dates)
        if rt_precip is not None
        else None
    )
    return {
        'dates': [_fmt_date(d) for d in common_dates],
        'precip': _extract_lead1('precip'),
        'precip_local': _align_lead1_series(raw_local_precip, common_dates)
        or [],
        'precip_global': precip_global or [],
        'precip_global_product': (
            rt_precip[2] if rt_precip is not None else None
        ),
        'temp': _extract_lead1('temp'),
        'input_products': _build_input_products_payload(
            common_dates, extracted_products, raw_local_precip, raw_local_temp
        ),
        'streamflow_obs': _extract_lead1('streamflow'),
    }, partition_info


def _latest_mtime_ns(paths: Sequence[Path]) -> int:
    latest = 0
    for path in paths:
        if is_link_or_junction(path) or not path.exists():
            continue
        with contextlib.suppress(OSError):
            latest = max(latest, path.stat().st_mtime_ns)
            if path.is_dir():
                for child in path.iterdir():
                    if not is_link_or_junction(child):
                        with contextlib.suppress(OSError):
                            latest = max(latest, child.stat().st_mtime_ns)
    return latest


def _compute_baseline_cache_signature(
    target: tuple[str, str, str],
    resolved_forcing_mode: str,
    partition_info: dict[str, object],
    *,
    loss_name: str = '',
) -> str:
    username, basin_id, model_id = target
    upload_meta = _read_json_dict(
        _basin_data_root(username, basin_id, create=False) / 'upload_meta.json'
    )
    up_stamps = [
        str(upload_meta[k].get('uploaded_at', ''))
        if isinstance(upload_meta.get(k), dict)
        else ''
        for k in ('streamflow', 'precip', 'temp')
    ]

    ckpt_mtime = 0
    cfg_mtime = 0
    eff_loss = loss_name
    with contextlib.suppress(FileNotFoundError, ValueError, OSError):
        _, base_run_dir = _resolve_model_dir(model_id, username)
        base_ckpt, _ = find_latest_checkpoint(base_run_dir)
        if base_ckpt is not None:
            ckpt_mtime = base_ckpt.stat().st_mtime_ns
        cfg_file = base_run_dir / 'config.yml'
        if cfg_file.is_file():
            cfg_mtime = cfg_file.stat().st_mtime_ns
            if not eff_loss:
                base_cfg = Config(cfg_file, dev_mode=True)
                eff_loss = _resolve_and_validate_loss(None, base_cfg)

    pm = get_profile_manager()
    dyn_sigs = [
        str(zarr_cache_signature(zpath))
        for base_dir in _profile_dynamics_dirs(username)
        if base_dir.is_dir() and not is_link_or_junction(base_dir)
        for child in sorted(base_dir.iterdir())
        if not is_link_or_junction(child)
        and is_zarr_dir(zpath := child / 'timeseries.zarr')
        and not is_link_or_junction(zpath)
    ]
    statics_zarr = pm.get_statics_zarr_path(username, create=False)
    statics_sig = (
        str(zarr_cache_signature(statics_zarr))
        if is_zarr_dir(statics_zarr) and not is_link_or_junction(statics_zarr)
        else ''
    )
    attr_csv_mtime = _latest_mtime_ns(
        (
            pm.get_caravan_attributes_dir(username, create=False),
            pm.get_attributes_dir(username, create=False),
        )
    )
    part_keys = (
        'record_start_date',
        'record_end_date',
        'split_date',
        'effective_seq_length',
    )
    return '|'.join(
        [
            model_id,
            basin_id,
            resolved_forcing_mode,
            eff_loss,
            *(str(partition_info.get(k)) for k in part_keys),
            *up_stamps,
            str(ckpt_mtime),
            str(cfg_mtime),
            ';'.join(dyn_sigs),
            statics_sig,
            str(attr_csv_mtime),
        ]
    )


def _compute_input_data_digest(
    resolved_forcing_mode: str,
    loaded: Mapping[str, _DateMatrix],
    static_attrs: Mapping[str, float],
) -> str:
    hasher = hashlib.sha256(resolved_forcing_mode.encode('utf-8'))
    for key in _CORE_KEYS:
        hasher.update(f'|{key}:'.encode())
        pair = loaded.get(key)
        if pair is None:
            hasher.update(b'NONE')
            continue
        dates, mat = pair
        hasher.update(
            f'{len(dates)}:{_fmt_date(dates[0])}:{_fmt_date(dates[-1])}:{mat.shape}:'.encode()
        )
        hasher.update(np.ascontiguousarray(mat, dtype=np.float32).tobytes())
    for k in sorted(static_attrs):
        hasher.update(f'|{k}={static_attrs[k]:.8g}'.encode())
    return hasher.hexdigest()


def _prepare_leak_free_scaler(
    ft_cfg: Config,
    zarr_root: Path,
    partition: dict[str, object],
    *,
    include_local_forcing: bool,
    reuse_existing: bool = False,
) -> Path:
    """Write a leak-free Zarr v2 ``scaler.zarr`` into ``ft_cfg.run_dir``.

    Any newly fitted ``local_forcing`` variables (``local_precipitation``,
    ``local_temperature``) are computed strictly on training valid times
    satisfying ``issue_date + (lead - 1) <= train_end_date`` and
    ``issue_date < validation_start_date``, preventing any leakage from
    validation-window forcing or ``Multimet``'s extended training window.
    """
    run_dir = Path(str(ft_cfg.run_dir))
    base_run_dir = Path(str(ft_cfg.base_run_dir))
    dst_scaler = run_dir / 'scaler.zarr'
    if reuse_existing and is_zarr_dir(dst_scaler):
        with validate_and_open_zarr(dst_scaler) as existing_ds:
            existing_vars = set(existing_ds.data_vars)
        if not include_local_forcing or all(
            v in existing_vars for v in _LOCAL_FORCING_VARS
        ):
            return dst_scaler

    base_scaler = Scaler(
        scaler_dir=base_run_dir,
        calculate_scaler=False,
        custom_normalization=ft_cfg.custom_normalization or {},
    )
    if base_scaler.scaler is None:
        raise ValueError(f'Failed to load base scaler from {base_run_dir}.')

    missing_local = (
        [
            v
            for v in _LOCAL_FORCING_VARS
            if v not in base_scaler.scaler.data_vars
        ]
        if include_local_forcing
        else []
    )

    if missing_local:
        local_zarr = (
            zarr_root / 'local_dyn' / 'LOCAL_FORCING' / 'timeseries.zarr'
        )
        with validate_and_open_zarr(local_zarr) as local_ds:
            local_loaded = local_ds[missing_local].load()

        issue_dates = to_naive_utc_index(local_loaded.coords['date'].to_numpy())
        raw_leads = local_loaded.coords['lead_time'].to_numpy()
        if np.issubdtype(raw_leads.dtype, np.timedelta64):
            lead_days = (raw_leads / np.timedelta64(1, 'D')).astype(np.int64)
        else:
            lead_days = raw_leads.astype(np.int64)

        train_end_d = np.datetime64(
            _fmt_date(pd.Timestamp(str(partition['train_end_date']))), 'D'
        )
        val_start_d = np.datetime64(
            _fmt_date(pd.Timestamp(str(partition['validation_start_date']))),
            'D',
        )
        issue_d = issue_dates.to_numpy(dtype='datetime64[D]')[:, np.newaxis]
        lead_offsets = (lead_days - 1).astype('timedelta64[D]')[np.newaxis, :]
        mask_da = xr.DataArray(
            (issue_d < val_start_d) & (issue_d + lead_offsets <= train_end_d),
            dims=('date', 'lead_time'),
            coords={
                'date': local_loaded.coords['date'],
                'lead_time': local_loaded.coords['lead_time'],
            },
        )
        base_scaler.calculate(local_loaded.where(mask_da))
        (base_scaler.scaler,) = dask.compute(base_scaler.scaler)
        base_scaler.check_zero_scale()

    atomic_write_zarr_v2(
        base_scaler.scaler, dst_scaler, chunk_spec={}, coerce_string_coords=True
    )
    return dst_scaler


def _load_multimet_dataset(
    ft_cfg: Config,
    *,
    is_train: bool,
    period: str,
) -> BaseDataset:
    """Load ``Multimet`` using the pre-written leak-free ``run_dir/scaler``."""
    prev_flag = ft_cfg.is_finetuning
    if is_train:
        ft_cfg.is_finetuning = False
    try:
        return get_dataset(
            cfg=ft_cfg,
            is_train=is_train,
            period=period,
            compute_scaler=False,
        )
    finally:
        ft_cfg.is_finetuning = prev_flag


def _default_hyperparams(
    base_cfg: Config,
    *,
    lr_val: float | None = None,
    loss_val: object = None,
    lr_strat_val: object = None,
    bs_val: int | None = None,
) -> tuple[float, str, str, int]:
    return (
        float(base_cfg.initial_learning_rate or 5e-4)
        if lr_val is None
        else lr_val,
        _resolve_and_validate_loss(loss_val, base_cfg),
        _resolve_and_validate_lr_strategy(lr_strat_val, base_cfg),
        min(_MAX_BATCH_SIZE, int(base_cfg.batch_size or 16))
        if bs_val is None
        else bs_val,
    )


def _load_and_rebuild_forcing_inputs(
    target: tuple[str, str],
    lead_time: int,
    forcing_mode: str,
    raw_uploaded: _LoadedArrays,
    rt_pair: tuple[_RtResult | None, _RtResult | None],
) -> _LoadedArrays:
    """Load forcing arrays for ``forcing_mode`` and rebuild local Zarr."""
    username, basin_id = target
    loaded = _load_uploaded_arrays(
        username,
        basin_id,
        target_lead_time=lead_time,
        forcing_mode=forcing_mode,
        raw_uploaded=raw_uploaded,
        precomputed_rt=rt_pair,
    )
    if (
        _rebuild_local_zarr_stores(
            username,
            basin_id,
            target_lead_time=lead_time,
            forcing_mode=forcing_mode,
            preloaded=loaded,
        )
        is None
    ):
        raise ValueError(
            'Streamflow and input forcing data (global archive or uploaded '
            'local precipitation/temperature CSVs) are required before '
            'fine-tuning. Extract global forcings for this catchment or '
            'upload local CSVs.'
        )
    return loaded


def _resolve_common_dates_and_partition(
    loaded: Mapping[str, _DateMatrix],
    base_cfg: Config,
    *,
    split_ratio: float | None,
    partition_override: dict[str, object] | None,
) -> tuple[pd.DatetimeIndex, dict[str, object]]:
    """Resolve ``common_dates`` and the train/validation partition mapping."""
    if partition_override is not None:
        partition = dict(partition_override)
        return (
            pd.date_range(
                str(partition['record_start_date']),
                str(partition['record_end_date']),
                freq='D',
            ),
            partition,
        )
    lead_time = int(base_cfg.lead_time)
    start_d, end_d = _common_date_bounds(loaded)
    common_dates = pd.date_range(start_d, end_d, freq='D')
    partition = compute_partition_dates(
        common_dates,
        base_seq_length=int(base_cfg.seq_length),
        lead_time=lead_time,
        split_ratio=0.7 if split_ratio is None else split_ratio,
        predict_last_n=int(base_cfg.predict_last_n or lead_time),
    )
    return common_dates, partition


def _prepare_finetune_run_config(  # noqa: PLR0913
    username: str,
    basin_id: str,
    model_id: str,
    run_dir: Path,
    *,
    lr_val: float | None = None,
    loss_val: str | None = None,
    lr_strat_val: str | None = None,
    bs_val: int | None = None,
    split_ratio: float | None = None,
    forcing_mode: str | None = None,
    partition_override: dict[str, object] | None = None,
    is_baseline_eval: bool = False,
    reuse_existing_scaler: bool = False,
) -> _PreparedRunBundle:
    """Shared Zarr/partition/config/scaler builder for baseline & training."""
    _, base_run_dir = _resolve_model_dir(model_id, username)
    base_ckpt, _ = find_latest_checkpoint(base_run_dir)
    if base_ckpt is None:
        raise FileNotFoundError(f'No checkpoint found in {base_run_dir}.')

    base_cfg = Config(base_run_dir / 'config.yml', dev_mode=True)
    lead_time = int(base_cfg.lead_time)
    raw_uploaded = _load_raw_uploaded_arrays(username, basin_id)
    rt_pair = _extract_realtime_forcing_pair(username, basin_id, lead_time)
    rt_p, rt_t = rt_pair['precip'], rt_pair['temp']
    resolved_forcing_mode = _resolve_forcing_mode(
        forcing_mode,
        has_local_forcing='precip' in raw_uploaded and 'temp' in raw_uploaded,
        has_global_forcing=rt_p is not None and rt_t is not None,
    )

    loaded = _load_and_rebuild_forcing_inputs(
        (username, basin_id),
        lead_time,
        resolved_forcing_mode,
        raw_uploaded,
        (rt_p, rt_t),
    )
    common_dates, partition = _resolve_common_dates_and_partition(
        loaded,
        base_cfg,
        split_ratio=split_ratio,
        partition_override=partition_override,
    )

    zarr_root = _basin_data_root(username, basin_id) / 'zarr_store'
    use_global = resolved_forcing_mode != 'local_only'
    global_dyn_dir, attr_path = _prepare_finetune_zarr_stores(
        username, base_cfg, basin_id, common_dates, use_global_data=use_global
    )
    has_native_global = use_global and _has_native_global_inputs(
        global_dyn_dir, base_cfg
    )
    base_has_local_weights = _checkpoint_has_local_forcing(base_ckpt)
    model_cls = get_model_class(base_cfg.model)
    supports_local_forcing = 'shared_embeddings_fc' in getattr(
        model_cls, 'dynamic_embedding_modules', ()
    )
    want_local = (resolved_forcing_mode != 'global_only') or (
        not has_native_global
    )
    if is_baseline_eval and has_native_global and not base_has_local_weights:
        # Exclude untrained local_forcing from pretrained Epoch 0 baseline.
        want_local = False
    if want_local and not supports_local_forcing:
        if resolved_forcing_mode == 'local_only' or not has_native_global:
            raise ValueError(
                f'Model architecture {base_cfg.model!r} does not support '
                'local forcing inputs.'
            )
        include_local = False
        resolved_forcing_mode = 'global_only'
        loaded = _load_and_rebuild_forcing_inputs(
            (username, basin_id),
            lead_time,
            'global_only',
            raw_uploaded,
            (rt_p, rt_t),
        )
        if partition_override is None:
            new_dates, partition = _resolve_common_dates_and_partition(
                loaded,
                base_cfg,
                split_ratio=split_ratio,
                partition_override=None,
            )
            if not new_dates.equals(common_dates):
                common_dates = new_dates
                global_dyn_dir, attr_path = _prepare_finetune_zarr_stores(
                    username,
                    base_cfg,
                    basin_id,
                    common_dates,
                    use_global_data=True,
                )
                has_native_global = _has_native_global_inputs(
                    global_dyn_dir, base_cfg
                )
                if not has_native_global:
                    raise ValueError(
                        f'Model architecture {base_cfg.model!r} does not '
                        'support local forcing inputs.'
                    )
    else:
        include_local = want_local

    if include_local and not is_baseline_eval:
        _validate_uploaded_forecast_leads(loaded, lead_time)

    run_dir.mkdir(parents=True, exist_ok=True)
    eff_lr, eff_loss, eff_strat, eff_bs = _default_hyperparams(
        base_cfg,
        lr_val=lr_val,
        loss_val=loss_val,
        lr_strat_val=lr_strat_val,
        bs_val=bs_val,
    )
    ft_cfg = _build_finetune_config(
        base_cfg,
        base_run_dir=base_run_dir,
        run_dir=run_dir,
        zarr_root=zarr_root,
        global_dyn_dir=global_dyn_dir,
        attr_path=attr_path,
        partition=partition,
        lead_time=lead_time,
        lr_val=eff_lr,
        loss_val=eff_loss,
        lr_strat_val=eff_strat,
        bs_val=eff_bs,
        include_local_forcing=include_local,
    )
    _prepare_leak_free_scaler(
        ft_cfg,
        zarr_root,
        partition,
        include_local_forcing=include_local,
        reuse_existing=reuse_existing_scaler,
    )
    data_digest = _compute_input_data_digest(
        resolved_forcing_mode,
        loaded,
        _load_profile_static_attributes_for_basin(username, basin_id),
    )
    return _PreparedRunBundle(
        base_run_dir=base_run_dir,
        base_ckpt=base_ckpt,
        base_cfg=base_cfg,
        ft_cfg=ft_cfg,
        partition=partition,
        common_dates=common_dates,
        resolved_forcing_mode=resolved_forcing_mode,
        include_local=include_local,
        has_native_global=has_native_global,
        base_has_local_weights=base_has_local_weights,
        input_data_digest=data_digest,
    )


def _load_baseline_cache(
    sess_dir: Path,
    signature: str,
    num_dates: int,
) -> tuple[Path, dict[str, object] | None]:
    cache_path = sess_dir / 'baseline_eval_cache.json'
    cached = _read_json_dict(cache_path)
    rec = cached.get('record')
    if (
        cached.get('signature') == signature
        and isinstance(rec, dict)
        and isinstance(rec.get('streamflow_sim_lead1'), list)
        and len(rec['streamflow_sim_lead1']) == num_dates
    ):
        return cache_path, rec
    return cache_path, None


def _get_or_compute_baseline_eval(
    target: tuple[str, str, str],
    partition_info: dict[str, object],
    resolved_forcing_mode: str,
) -> dict[str, object] | None:
    username, basin_id, model_id = target
    common_dates = pd.date_range(
        str(partition_info['record_start_date']),
        str(partition_info['record_end_date']),
        freq='D',
    )
    sess_dir = _session_root(username, basin_id, model_id)
    pre_lock_signature = _compute_baseline_cache_signature(
        target,
        resolved_forcing_mode,
        partition_info,
    )
    cache_path, cached_rec = _load_baseline_cache(
        sess_dir, pre_lock_signature, len(common_dates)
    )
    if cached_rec is not None:
        return cached_rec

    with _workspace_lock(username, basin_id, model_id):
        locked_signature = _compute_baseline_cache_signature(
            target,
            resolved_forcing_mode,
            partition_info,
        )
        if locked_signature != pre_lock_signature:
            # Underlying uploads/dynamics changed after the caller built its
            # snapshot; abort rather than writing stale data or cache entries.
            return None
        cache_path, cached_rec = _load_baseline_cache(
            sess_dir, locked_signature, len(common_dates)
        )
        if cached_rec is not None:
            return cached_rec

        eval_run_dir = sess_dir / 'baseline_eval_run'
        bundle = _prepare_finetune_run_config(
            username,
            basin_id,
            model_id,
            eval_run_dir,
            forcing_mode=resolved_forcing_mode,
            partition_override=partition_info,
            is_baseline_eval=True,
        )
        train_ds = _load_multimet_dataset(
            bundle.ft_cfg,
            is_train=False,
            period='train',
        )
        with _isolated_torch_seed(int(bundle.ft_cfg.seed or 42)):
            model = get_model(bundle.ft_cfg).to(torch.device('cpu'))
        load_model_weights(
            model, bundle.base_ckpt, device='cpu', allow_new_embeddings=True
        )
        eval_ctx = _build_epoch_eval_context(
            model, bundle.ft_cfg, train_ds, partition_info, []
        )
        rec0, _ = _evaluate_and_build_epoch_record(
            eval_ctx,
            0,
            'Epoch 0 (Pretrained Initial)',
            float(bundle.ft_cfg.initial_learning_rate or 5e-4),
        )
        sess_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            cache_path, {'signature': locked_signature, 'record': rec0}
        )
        return rec0


def _session_digest_differs(
    username: str,
    basin_id: str,
    state: Mapping[str, object],
    resolved_forcing_mode: str,
    loaded: Mapping[str, _DateMatrix] | None,
) -> bool:
    saved_digest = state.get('input_data_digest')
    if (
        not isinstance(saved_digest, str)
        or not saved_digest
        or state.get('forcing_mode') != resolved_forcing_mode
        or loaded is None
        or not all(k in loaded for k in _CORE_KEYS)
    ):
        return False
    cur_digest = _compute_input_data_digest(
        resolved_forcing_mode,
        loaded,
        _load_profile_static_attributes_for_basin(username, basin_id),
    )
    return saved_digest != cur_digest


def _reset_stale_session_if_digest_changed(
    target: tuple[str, str, str],
    session_state: dict[str, object],
    resolved_forcing_mode: str,
    loaded: Mapping[str, _DateMatrix],
    *,
    target_lead_time: int,
) -> dict[str, object]:
    """Reset stale session artifacts if underlying input data changed.

    Previewing a different ``forcing_mode`` in a read-only status call never
    deletes a trained session; ``run_finetune_epochs`` handles mode resets when
    training actually starts.
    """
    username, basin_id, model_id = target
    if not _session_digest_differs(
        username, basin_id, session_state, resolved_forcing_mode, loaded
    ):
        return session_state
    sess_dir = _session_root(username, basin_id, model_id)
    with _workspace_lock(username, basin_id, model_id):
        fresh_state = _read_json_dict(sess_dir / 'session_state.json')
        fresh_loaded = _load_uploaded_arrays(
            username,
            basin_id,
            target_lead_time=target_lead_time,
            forcing_mode=resolved_forcing_mode,
        )
        if not _session_digest_differs(
            username, basin_id, fresh_state, resolved_forcing_mode, fresh_loaded
        ):
            return fresh_state
        _wipe_session_artifacts(sess_dir, target)
        return {}


_BASELINE_EVAL_ERRORS = (
    FileNotFoundError,
    KeyError,
    ValueError,
    RuntimeError,
    NoTrainDataError,
    NoEvaluationDataError,
    AllNaNError,
    OSError,
)
_BASELINE_METRIC_KEYS = _toks(
    'epoch label train_loss val_loss train_nse val_nse '
    'train_kge val_kge train_rmse val_rmse'
)


def _attach_workspace_baseline_metrics(
    target: tuple[str, str, str],
    partition_info: dict[str, object],
    resolved_forcing_mode: str,
    timeseries_payload: dict[str, object],
) -> dict[str, object] | None:
    try:
        rec0 = _get_or_compute_baseline_eval(
            target, partition_info, resolved_forcing_mode
        )
    except _BASELINE_EVAL_ERRORS:
        return None
    if rec0 is None:
        return None
    timeseries_payload['streamflow_sim_base'] = rec0.get('streamflow_sim_lead1')
    timeseries_payload['streamflow_sim_base_lead_last'] = rec0.get(
        'streamflow_sim_lead_last'
    )
    return {k: rec0.get(k) for k in _BASELINE_METRIC_KEYS}


def _default_finetune_modules_for_model(
    selected_model: Mapping[str, object],
) -> list[str]:
    comp_names = selected_model.get('tunable_component_names')
    default_head = _default_head_component_name(
        comp_names if isinstance(comp_names, list) else ['head']
    )
    comps = selected_model.get('tunable_components')
    has_local_subkey = any(
        isinstance(sub, dict) and sub.get('id') == _LOCAL_FORCING_SUBKEY
        for comp in (comps if isinstance(comps, list) else ())
        if isinstance(comp, dict)
        for sub in (
            comp.get('subcomponents')
            if isinstance(comp.get('subcomponents'), list)
            else ()
        )
    )
    return (
        [_LOCAL_FORCING_SUBKEY, default_head]
        if has_local_subkey
        else [default_head]
    )


def get_finetune_workspace_status(
    username: str,
    basin_id: str,
    model_id: str = 'google-floodhub-settings-110-epochs',
    *,
    split_ratio: float | None = None,
    forcing_mode: str | None = None,
) -> dict[str, object]:
    """Return full status of the per-basin fine-tuning workspace."""
    _resolve_model_dir(model_id, username)
    models = list_finetune_models(username)
    selected_model = next(
        (m for m in models if m['model_id'] == model_id), None
    )
    if selected_model is None:
        raise FileNotFoundError(f'Unknown model_id: {model_id}')
    if not selected_model.get('available', True):
        raise ValueError(
            f'Model {model_id!r} could not be inspected: '
            f'{selected_model.get("inspection_error")}'
        )

    basin_id, user_basins = _resolve_default_basin_id(
        username, basin_id, load_all=True
    )
    matched_basin = next(
        (b for b in user_basins if b['basin_id'] == basin_id), None
    )
    basin_name = (
        str(matched_basin['name'])
        if matched_basin is not None
        else clean_basin_display_name(None, None, basin_id)
    )
    basin_area_km2 = (
        float(matched_basin['area_km2'])
        if matched_basin is not None
        and isinstance(matched_basin.get('area_km2'), (int, float))
        else _resolve_basin_area_km2(username, basin_id)
    )

    lead_val = int(str(selected_model['lead_time']))
    selected_model_id = str(selected_model['model_id'])
    upload_meta = _read_json_dict(
        _basin_data_root(username, basin_id, create=False) / 'upload_meta.json'
    )
    raw_uploaded = _load_raw_uploaded_arrays(username, basin_id)
    (
        global_forcing_status,
        rt_precip,
        rt_temp,
        extracted_products,
    ) = _inspect_global_forcing_coverage(
        username, basin_id, selected_model, raw_uploaded
    )
    has_local_forcing = 'precip' in raw_uploaded and 'temp' in raw_uploaded
    sess_dir = _session_root(
        username, basin_id, selected_model_id, create=False
    )
    session_state = _read_json_dict(sess_dir / 'session_state.json')
    resolved_forcing_mode = _resolve_forcing_mode(
        forcing_mode or _saved_forcing_mode(session_state),
        has_local_forcing=has_local_forcing,
        has_global_forcing=bool(
            global_forcing_status.get('archive_exists_for_basin')
        ),
    )

    loaded = _load_uploaded_arrays(
        username,
        basin_id,
        target_lead_time=lead_val,
        forcing_mode=resolved_forcing_mode,
        raw_uploaded=raw_uploaded,
        precomputed_rt=(rt_precip, rt_temp),
    )
    data_ready = all(k in loaded for k in _CORE_KEYS)
    _populate_realtime_upload_meta(loaded, upload_meta)
    if data_ready:
        session_state = _reset_stale_session_if_digest_changed(
            (username, basin_id, selected_model_id),
            session_state,
            resolved_forcing_mode,
            loaded,
            target_lead_time=lead_val,
        )

    default_split = _saved_split_ratio(session_state)
    active_split = (
        _validate_finite_float(
            split_ratio,
            'split_ratio',
            min_val=_MIN_SPLIT_RATIO,
            max_val=_MAX_SPLIT_RATIO,
        )
        if split_ratio is not None
        else (0.7 if default_split is None else default_split)
    )

    timeseries_payload, partition_info = (
        _build_workspace_timeseries_and_partition(
            loaded,
            selected_model,
            data_ready=data_ready,
            active_split=active_split,
            raw_local_precip=raw_uploaded.get('precip'),
            rt_precip=rt_precip,
            raw_local_temp=raw_uploaded.get('temp'),
            extracted_products=extracted_products,
        )
    )
    if partition_info is None:
        data_ready = False

    baseline_metrics = (
        _attach_workspace_baseline_metrics(
            (username, basin_id, selected_model_id),
            partition_info,
            resolved_forcing_mode,
            timeseries_payload,
        )
        if data_ready
        and partition_info is not None
        and timeseries_payload is not None
        else None
    )
    raw_history = session_state.get('epoch_history')
    epoch_history = raw_history if isinstance(raw_history, list) else []

    return {
        'basin_id': basin_id,
        'basin_name': basin_name,
        'basin_area_km2': basin_area_km2,
        'user_basins': user_basins,
        'model_id': selected_model_id,
        'selected_model': selected_model,
        'models': models,
        'upload_meta': upload_meta,
        'has_local_forcing': has_local_forcing,
        'forcing_mode': resolved_forcing_mode,
        'global_forcing_status': global_forcing_status,
        'data_ready': data_ready,
        'partition': partition_info,
        'timeseries': timeseries_payload,
        'baseline_metrics': baseline_metrics,
        'session': {
            'current_epoch': _saved_epoch(session_state),
            'status': session_state.get(
                'status', 'ready' if data_ready else 'awaiting_data'
            ),
            'split_ratio': (
                partition_info['split_ratio']
                if partition_info
                else active_split
            ),
            'forcing_mode': (
                session_state.get('forcing_mode') or resolved_forcing_mode
            ),
            'best_epoch': session_state.get('best_epoch'),
            'best_val_loss': session_state.get('best_val_loss'),
            'epoch_history': epoch_history,
            'last_hyperparameters': session_state.get(
                'last_hyperparameters',
                {
                    'epochs_per_step': 5,
                    'learning_rate': selected_model['default_learning_rate'],
                    'loss': selected_model['default_loss'],
                    'learning_rate_strategy': selected_model[
                        'default_lr_strategy'
                    ],
                    'batch_size': selected_model['default_batch_size'],
                    'finetune_modules': _default_finetune_modules_for_model(
                        selected_model
                    ),
                },
            ),
        },
    }


def reset_finetune_session(
    username: str,
    basin_id: str,
    model_id: str = 'google-floodhub-settings-110-epochs',
    *,
    split_ratio: float | None = None,
    forcing_mode: str | None = None,
) -> dict[str, object]:
    """Reset the interactive fine-tuning session back to Epoch 0."""
    _resolve_model_dir(model_id, username)
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    with _workspace_lock(username, safe_basin, model_id):
        sess_dir = assert_no_symlink_components(
            _session_root(username, safe_basin, model_id),
            label='finetune session directory',
        )
        st = _read_json_dict(sess_dir / 'session_state.json')
        saved_split = (
            _saved_split_ratio(st) if split_ratio is None else split_ratio
        )
        saved_mode = forcing_mode or _saved_forcing_mode(st)
        _wipe_session_artifacts(sess_dir, (username, safe_basin, model_id))
    return get_finetune_workspace_status(
        username,
        safe_basin,
        model_id,
        split_ratio=saved_split,
        forcing_mode=saved_mode,
    )


def _create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_strat_val: str,
    ft_cfg: Config,
) -> _Scheduler:
    if lr_strat_val not in SUPPORTED_LR_STRATEGIES:
        raise ValueError(
            f'Unsupported learning_rate_strategy: {lr_strat_val!r}'
        )
    scheduler, _ = create_lr_scheduler(
        optimizer,
        ft_cfg,
        default_step_size=_DEFAULT_INTERACTIVE_STEP_LR_EPOCHS,
        default_gamma=0.5,
        default_patience=_DEFAULT_INTERACTIVE_PLATEAU_PATIENCE,
        default_factor=0.5,
        default_min_lr=0.0,
    )
    return scheduler


def _build_finetune_config(  # noqa: PLR0913
    base_cfg: Config,
    *,
    base_run_dir: Path,
    run_dir: Path,
    zarr_root: Path,
    global_dyn_dir: Path,
    attr_path: Path,
    partition: dict[str, object],
    lead_time: int,
    lr_val: float,
    loss_val: str,
    lr_strat_val: str,
    bs_val: int,
    include_local_forcing: bool = True,
) -> Config:
    eff_seq = int(str(partition['effective_seq_length']))
    basin_file = str(zarr_root / 'basin.txt')
    part_dates = {
        key: pd.Timestamp(str(partition[key])).strftime('%d/%m/%Y')
        for key in (
            'train_start_date',
            'train_end_date',
            'validation_start_date',
            'validation_end_date',
        )
    }
    base_dict = base_cfg.as_dict()
    raw_overlap = base_dict.get('forecast_overlap')
    eff_overlap = (
        eff_seq
        if raw_overlap is None
        else max(0, min(eff_seq, int(raw_overlap)))
    )
    cfg_dict: dict[str, object] = {
        **base_dict,
        **part_dates,
        'is_finetuning': True,
        'base_run_dir': str(base_run_dir),
        'run_dir': str(run_dir),
        'compile': False,
        'device': 'cpu',
        'num_workers': 0,
        'lazy_load': False,
        'seq_length': eff_seq,
        'forecast_overlap': eff_overlap,
        'lead_time': lead_time,
        'predict_last_n': min(
            eff_seq, int(base_cfg.predict_last_n or lead_time)
        ),
        'initial_learning_rate': lr_val,
        'loss': loss_val,
        'learning_rate_strategy': lr_strat_val,
        'batch_size': bs_val,
        'union_mapping': {},
        'train_basin_file': basin_file,
        'validation_basin_file': basin_file,
        'test_basin_file': basin_file,
        'test_start_date': part_dates['validation_start_date'],
        'test_end_date': part_dates['validation_end_date'],
        'statics_data_dir': str(attr_path),
        'targets_data_dir': str(zarr_root / 'streamflow.zarr'),
        'dynamics_data_dir': (
            [str(global_dyn_dir), str(zarr_root / 'local_dyn')]
            if include_local_forcing
            else [str(global_dyn_dir)]
        ),
    }
    model_cls = get_model_class(base_cfg.model)
    if include_local_forcing and 'shared_embeddings_fc' not in getattr(
        model_cls, 'dynamic_embedding_modules', ()
    ):
        raise ValueError(
            f'Model architecture {base_cfg.model!r} does not support '
            'local forcing inputs.'
        )
    if 'masked_mean' in getattr(
        model_cls, 'supported_nan_handling_methods', ()
    ):
        cfg_dict['nan_handling_method'] = 'masked_mean'
    if lr_strat_val in ('StepLR', 'ReduceLROnPlateau'):
        cap_drop = (
            _DEFAULT_INTERACTIVE_STEP_LR_EPOCHS
            if lr_strat_val == 'StepLR'
            else _DEFAULT_INTERACTIVE_PLATEAU_PATIENCE
        )
        raw_drop = int(
            str(cfg_dict.get('learning_rate_epochs_drop') or cap_drop)
        )
        cfg_dict['learning_rate_epochs_drop'] = min(max(1, raw_drop), cap_drop)
        cfg_dict['learning_rate_drop_factor'] = float(
            str(cfg_dict.get('learning_rate_drop_factor') or 0.5)
        )
    for field in ('hindcast_inputs', 'forecast_inputs'):
        raw_field = cfg_dict.get(field)
        if (
            not include_local_forcing
            and isinstance(raw_field, list)
            and all(isinstance(item, str) for item in raw_field)
        ):
            cfg_dict[field] = list(raw_field)
            continue
        grouped = _input_groups(raw_field)
        if include_local_forcing:
            grouped['local_forcing'] = list(_LOCAL_FORCING_VARS)
        else:
            grouped.pop('local_forcing', None)
        cfg_dict[field] = grouped
    return Config(cfg_dict, dev_mode=True)


def _evaluate_and_build_epoch_record(
    ctx: _EpochEvalContext,
    epoch: int,
    label: str,
    learning_rate: float,
    *,
    mask_features: frozenset[str] | None = None,
) -> tuple[dict[str, object], float]:
    tr_loss, tr_sim1, tr_sim_last = _evaluate_dataset_predictions(
        ctx,
        ctx.train_eval_ds,
        mask_features=mask_features,
    )
    val_loss, val_sim1, val_sim_last = _evaluate_dataset_predictions(
        ctx,
        ctx.val_ds,
        mask_features=mask_features,
    )

    combined_sim1, combined_sim_last = (
        [v if v is not None else t for t, v in zip(tr, va, strict=True)]
        for tr, va in ((tr_sim1, val_sim1), (tr_sim_last, val_sim_last))
    )
    sim_arr = np.array(
        [np.nan if x is None else x for x in combined_sim1], dtype=np.float32
    )
    tr_m = _compute_metrics(
        ctx.obs_series[ctx.train_mask], sim_arr[ctx.train_mask]
    )
    va_m = _compute_metrics(ctx.obs_series[ctx.val_mask], sim_arr[ctx.val_mask])
    record: dict[str, object] = {
        'epoch': epoch,
        'label': label,
        'train_loss': clean_float(tr_loss, decimals=5),
        'val_loss': clean_float(val_loss, decimals=5),
        **{f'train_{k}': tr_m[k] for k in ('nse', 'kge', 'rmse')},
        **{f'val_{k}': va_m[k] for k in ('nse', 'kge', 'rmse')},
        'learning_rate': learning_rate,
        'unfrozen_components': ctx.unfrozen_parts,
        'streamflow_sim_lead1': combined_sim1,
        'streamflow_sim_lead_last': combined_sim_last,
    }
    return record, val_loss


def _train_single_epoch(
    model: torch.nn.Module,
    train_loader: MultimetDataLoader,
    optimizer: torch.optim.Optimizer,
    loss_obj: BaseLoss,
    ft_cfg: Config,
) -> float:
    model.train()
    clip_grad_norm = ft_cfg.clip_gradient_norm
    allow_nan = int(ft_cfg.allow_subsequent_nan_losses or 0)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    nan_count = 0
    batch_losses: list[float] = []

    def _bump_nan(kind: str) -> None:
        nonlocal nan_count
        nan_count += 1
        if nan_count > allow_nan:
            raise RuntimeError(
                f'{kind} was non-finite for {nan_count} consecutive batch '
                'step(s). Stopped fine-tuning.'
            )

    for xs_raw in train_loader:
        check_current_job_cancelled()
        xs = model.pre_model_hook(xs_raw, is_train=True)
        loss_tensor, _ = loss_obj(model(xs), xs)
        if not torch.isfinite(loss_tensor):
            _bump_nan('Loss')
            continue
        optimizer.zero_grad()
        loss_tensor.backward()
        if clip_grad_norm is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_params, clip_grad_norm
            )
        else:
            grads = [p.grad for p in trainable_params if p.grad is not None]
            grad_norm = (
                torch.linalg.vector_norm(
                    torch.stack(
                        [torch.linalg.vector_norm(g.detach()) for g in grads]
                    )
                )
                if grads
                else torch.tensor(0.0)
            )
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            _bump_nan('Gradient norm')
            continue
        nan_count = 0
        optimizer.step()
        batch_losses.append(float(loss_tensor.item()))

    if not batch_losses:
        raise RuntimeError('All training batches produced non-finite loss.')
    return float(np.mean(batch_losses))


def _step_lr_scheduler(lr_scheduler: _Scheduler, val_loss: float) -> None:
    if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        if math.isfinite(val_loss):
            lr_scheduler.step(val_loss)
    else:
        lr_scheduler.step()


def _resolve_and_validate_loss(requested_loss: object, base_cfg: Config) -> str:
    allowed = _allowed_losses_for_head(base_cfg.head)
    raw = '' if requested_loss is None else str(requested_loss).strip()
    if not raw:
        if len(allowed) == 1:
            return allowed[0]
        base_loss = str(base_cfg.loss).upper()
        return base_loss if base_loss in allowed else allowed[0]
    for candidate in allowed:
        if raw.lower() == candidate.lower():
            return candidate
    raise ValueError(
        f"Loss '{raw}' is not compatible with model head '{base_cfg.head}'. "
        f'Allowed losses: {list(allowed)}'
    )


def _resolve_and_validate_lr_strategy(
    requested_strategy: object, base_cfg: Config
) -> str:
    if requested_strategy is None or str(requested_strategy).strip() == '':
        return _normalize_lr_strategy_name(
            getattr(base_cfg, 'learning_rate_strategy', None)
        )
    raw = str(requested_strategy).strip()
    for canonical in SUPPORTED_LR_STRATEGIES:
        if raw.lower() == canonical.lower():
            return canonical
    raise ValueError(
        f"Unsupported learning_rate_strategy '{raw}'. "
        f'Supported strategies: {list(SUPPORTED_LR_STRATEGIES)}'
    )


def _validate_uploaded_forecast_leads(
    loaded: dict[str, tuple[pd.DatetimeIndex, np.ndarray]],
    lead_time: int,
) -> None:
    for key in ('precip', 'temp'):
        _, mat = loaded[key]
        missing_leads = [
            k + 1
            for k in range(lead_time)
            if k >= mat.shape[1] or not np.isfinite(mat[:, k]).any()
        ]
        if missing_leads:
            raise ValueError(
                f"Uploaded '{key}' CSV is missing finite values for forecast "
                f'lead column(s) {missing_leads} required by model '
                f'lead_time={lead_time}.'
            )


def _save_optimizer_state(
    opt_path: Path,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: _Scheduler,
    *,
    unfrozen_parts: list[str],
    requested_lr: float,
) -> None:
    _atomic_torch_save(
        {
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'unfrozen_parts': list(unfrozen_parts),
            'lr_scheduler_cls': type(lr_scheduler).__name__,
            'requested_lr': float(requested_lr),
            'post_step_lr': float(optimizer.param_groups[0]['lr']),
        },
        opt_path,
    )


def _sync_restored_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_scheduler: _Scheduler,
    saved: Mapping[str, object],
    *,
    requested_lr: float,
    lr_explicit: bool,
) -> None:
    """Sync restored optimizer LRs and scheduler state on resume."""
    lr_changed = lr_explicit and not any(
        isinstance(val := saved.get(k), (int, float))
        and not isinstance(val, bool)
        and math.isclose(requested_lr, float(val), rel_tol=1e-9, abs_tol=1e-12)
        for k in ('requested_lr', 'post_step_lr')
    )
    if lr_changed:
        for group in optimizer.param_groups:
            group['lr'] = float(requested_lr)
        if hasattr(lr_scheduler, 'base_lrs'):
            lr_scheduler.base_lrs = [float(requested_lr)] * len(
                optimizer.param_groups
            )
    elif saved.get('lr_scheduler_cls') == type(lr_scheduler).__name__:
        if isinstance(sched_state := saved.get('lr_scheduler'), dict):
            lr_scheduler.load_state_dict(sched_state)
    elif hasattr(lr_scheduler, 'base_lrs'):
        lr_scheduler.base_lrs = [
            float(group['lr']) for group in optimizer.param_groups
        ]


def _restore_optimizer_state(  # noqa: PLR0913
    run_dir: Path,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: _Scheduler,
    unfrozen_parts: list[str],
    *,
    requested_lr: float,
    lr_explicit: bool,
) -> None:
    opt_path = run_dir / f'optimizer_state_epoch{epoch:03d}.pt'
    if not opt_path.is_file():
        return
    safe_opt = assert_no_symlink_components(opt_path, label='optimizer_state')
    saved = safe_torch_load(safe_opt, map_location='cpu')
    if (
        not isinstance(saved, dict)
        or saved.get('unfrozen_parts') != list(unfrozen_parts)
        or not isinstance(opt_state := saved.get('optimizer'), dict)
    ):
        return
    optimizer.load_state_dict(opt_state)
    _sync_restored_lr_scheduler(
        optimizer,
        lr_scheduler,
        saved,
        requested_lr=requested_lr,
        lr_explicit=lr_explicit,
    )


def _parse_run_options(
    options: dict[str, object], base_cfg: Config
) -> _RunOptions:
    _check_allowed_options(
        options,
        {
            'epochs',
            'learning_rate',
            'loss',
            'learning_rate_strategy',
            'batch_size',
            'finetune_modules',
            'split_ratio',
            'forcing_mode',
        },
    )
    raw_epochs = options.get('epochs')
    epochs = _validate_positive_int(
        5 if raw_epochs is None else raw_epochs,
        'epochs',
        min_val=1,
        max_val=_MAX_EPOCHS_PER_STEP,
    )
    raw_lr = options.get('learning_rate')
    parsed_lr = (
        _validate_finite_float(
            raw_lr,
            'learning_rate',
            strictly_positive=True,
            max_val=_MAX_LEARNING_RATE,
        )
        if raw_lr is not None
        else None
    )
    raw_bs = options.get('batch_size')
    parsed_bs = (
        _validate_positive_int(
            raw_bs, 'batch_size', min_val=1, max_val=_MAX_BATCH_SIZE
        )
        if raw_bs is not None
        else None
    )
    lr_val, loss_val, lr_strat_val, bs_val = _default_hyperparams(
        base_cfg,
        lr_val=parsed_lr,
        loss_val=options.get('loss'),
        lr_strat_val=options.get('learning_rate_strategy'),
        bs_val=parsed_bs,
    )
    raw_modules = options.get('finetune_modules')
    if raw_modules is not None and not isinstance(raw_modules, (list, dict)):
        raise TypeError('finetune_modules must be a list or dict.')
    ft_modules: list[str] | dict[str, object] | None = (
        [str(x) for x in raw_modules]
        if isinstance(raw_modules, list)
        else (dict(raw_modules) if isinstance(raw_modules, dict) else None)
    )
    raw_split = options.get('split_ratio')
    split_ratio = (
        _validate_finite_float(
            raw_split,
            'split_ratio',
            min_val=_MIN_SPLIT_RATIO,
            max_val=_MAX_SPLIT_RATIO,
        )
        if raw_split is not None
        else None
    )
    raw_fmode = options.get('forcing_mode')
    forcing_mode = (
        str(raw_fmode).strip().lower()
        if raw_fmode is not None and str(raw_fmode).strip()
        else None
    )
    if forcing_mode not in (None, 'auto', *SUPPORTED_FORCING_MODES):
        raise ValueError(
            f"Unsupported forcing_mode '{forcing_mode}'. "
            f'Supported modes: {list(SUPPORTED_FORCING_MODES)}'
        )
    return _RunOptions(
        epochs=epochs,
        lr_val=lr_val,
        lr_explicit=raw_lr is not None,
        loss_val=loss_val,
        lr_strat_val=lr_strat_val,
        bs_val=bs_val,
        finetune_modules=ft_modules,
        split_ratio=split_ratio,
        forcing_mode=forcing_mode,
    )


def _compute_best_epoch(
    epoch_history: Sequence[dict[str, object]],
) -> tuple[int | None, float | None]:
    best_ep: int | None = None
    best_val: float | None = None
    for rec in epoch_history:
        fval = clean_float(rec.get('val_loss'), decimals=None)
        ep = rec.get('epoch')
        if (
            fval is not None
            and isinstance(ep, int)
            and not isinstance(ep, bool)
            and (best_val is None or fval < best_val)
        ):
            best_val, best_ep = fval, ep
    return best_ep, best_val


def _persist_session_state(
    state_path: Path,
    base_state: Mapping[str, object],
    epoch_state: tuple[int, str, float],
    unfrozen_parts: list[str],
    epoch_history: list[dict[str, object]],
) -> None:
    current_epoch, status, active_lr = epoch_state
    best_ep, best_val = _compute_best_epoch(epoch_history)
    base_hp = base_state['last_hyperparameters']
    hp = dict(base_hp) if isinstance(base_hp, dict) else {}
    _atomic_write_json(
        state_path,
        {
            **base_state,
            'current_epoch': current_epoch,
            'status': status,
            'best_epoch': best_ep,
            'best_val_loss': best_val,
            'updated_at': datetime.now(UTC).isoformat(),
            'last_hyperparameters': {
                **hp,
                'active_learning_rate': active_lr,
                'finetune_modules': unfrozen_parts,
            },
            'epoch_history': epoch_history,
        },
    )


def _execute_epoch_training_steps(  # noqa: PLR0913
    eval_ctx: _EpochEvalContext,
    train_ds: BaseDataset,
    ft_cfg: Config,
    current_epoch: int,
    epoch_history: list[dict[str, object]],
    *,
    lr_explicit: bool,
    state_path: Path,
    state_seed: Mapping[str, object],
) -> list[dict[str, object]]:
    run_dir = Path(str(ft_cfg.run_dir))
    lr_val = float(ft_cfg.initial_learning_rate)
    bs_val, epochs, base_seed = (
        int(ft_cfg.batch_size),
        int(ft_cfg.epochs),
        int(ft_cfg.seed or 42),
    )
    trainable_params = [
        p for p in eval_ctx.model.parameters() if p.requires_grad
    ]
    optimizer = get_optimizer(trainable_params, ft_cfg)
    lr_scheduler = _create_lr_scheduler(
        optimizer, str(ft_cfg.learning_rate_strategy), ft_cfg
    )
    if current_epoch > 0:
        _restore_optimizer_state(
            run_dir,
            current_epoch,
            optimizer,
            lr_scheduler,
            eval_ctx.unfrozen_parts,
            requested_lr=lr_val,
            lr_explicit=lr_explicit,
        )

    tracker = eval_ctx.tracker or _RunProgressTracker(None, epochs)
    tracker.start_epoch = current_epoch

    def _pct(step_offset: float) -> float:
        return round((step_offset / max(1, epochs)) * 90.0 + 6.0, 1)

    if current_epoch == 0 and not epoch_history:
        check_current_job_cancelled()
        tracker.emit(
            'evaluating_baseline',
            0,
            4.0,
            f'Evaluating pretrained baseline (Epoch 0 of {epochs})...',
            completed=0,
        )
        epoch0_mask = (
            frozenset(_LOCAL_FORCING_VARS)
            if eval_ctx.mask_untrained_local_at_epoch0
            else None
        )
        rec0, _ = _evaluate_and_build_epoch_record(
            eval_ctx,
            0,
            'Epoch 0 (Pretrained Initial)',
            float(optimizer.param_groups[0]['lr']),
            mask_features=epoch0_mask,
        )
        epoch_history.append(rec0)

    for step_idx in range(1, epochs + 1):
        check_current_job_cancelled()
        target_epoch = current_epoch + step_idx
        step_label = (
            f'Epoch {step_idx} of {epochs} (Total Epoch {target_epoch})'
        )
        tracker.emit(
            'training',
            step_idx,
            _pct(step_idx - 1),
            f'Training {step_label}...',
            completed=step_idx - 1,
        )

        epoch_seed = base_seed + target_epoch
        train_loader = _make_loader(
            train_ds,
            bs_val,
            shuffle=True,
            generator=torch.Generator().manual_seed(epoch_seed),
        )
        active_lr = float(optimizer.param_groups[0]['lr'])
        with _isolated_torch_seed(epoch_seed):
            _train_single_epoch(
                eval_ctx.model,
                train_loader,
                optimizer,
                eval_ctx.loss_obj,
                ft_cfg,
            )

        check_current_job_cancelled()
        tracker.emit(
            'evaluating',
            step_idx,
            _pct(step_idx - 0.35),
            f'Evaluating {step_label}...',
            completed=step_idx - 1,
        )

        rec_ep, val_loss = _evaluate_and_build_epoch_record(
            eval_ctx, target_epoch, f'Epoch {target_epoch}', active_lr
        )
        _step_lr_scheduler(lr_scheduler, val_loss)
        post_step_lr = float(optimizer.param_groups[0]['lr'])
        rec_ep['next_learning_rate'] = post_step_lr

        # Persist checkpoint, optimizer state, and session state atomically
        # AFTER evaluation completes so failed/cancelled steps leave no orphans.
        _atomic_torch_save(
            eval_ctx.model.state_dict(),
            run_dir / f'model_epoch{target_epoch:03d}.pt',
        )
        _save_optimizer_state(
            run_dir / f'optimizer_state_epoch{target_epoch:03d}.pt',
            optimizer,
            lr_scheduler,
            unfrozen_parts=eval_ctx.unfrozen_parts,
            requested_lr=lr_val,
        )
        epoch_history.append(rec_ep)
        _persist_session_state(
            state_path,
            state_seed,
            (target_epoch, 'paused', post_step_lr),
            eval_ctx.unfrozen_parts,
            epoch_history,
        )
        tracker.emit(
            'training', step_idx, _pct(step_idx), f'Completed {step_label}'
        )

    return epoch_history


def _load_or_init_finetune_model(
    ft_cfg: Config,
    run_dir: Path,
    base_ckpt: Path,
    finetune_modules: list[str] | dict[str, object] | None,
) -> tuple[torch.nn.Module, int, list[str]]:
    with _isolated_torch_seed(int(ft_cfg.seed or 42)):
        model = get_model(ft_cfg).to(torch.device('cpu'))
    latest_sess_ckpt, current_epoch = find_latest_checkpoint(run_dir)
    if latest_sess_ckpt is not None and current_epoch > 0:
        load_model_weights(
            model, latest_sess_ckpt, device='cpu', allow_new_embeddings=False
        )
    else:
        current_epoch = 0
        load_model_weights(
            model, base_ckpt, device='cpu', allow_new_embeddings=True
        )

    ft_spec = _build_finetune_modules_spec(finetune_modules, model)
    unfrozen_parts = _apply_freeze_spec(model, ft_spec)
    ft_cfg.update_config({'finetune_modules': ft_spec})
    cfg_yml_path = run_dir / 'config.yml'
    if cfg_yml_path.exists():
        cfg_yml_path.unlink()
    ft_cfg.dump_config(folder=run_dir)
    return model, current_epoch, unfrozen_parts


def _build_epoch_eval_context(
    model: torch.nn.Module,
    ft_cfg: Config,
    train_ds: BaseDataset,
    partition: dict[str, object],
    unfrozen_parts: list[str],
) -> _EpochEvalContext:
    val_ds = _load_multimet_dataset(ft_cfg, is_train=False, period='validation')
    train_eval_ds = (
        train_ds
        if not getattr(train_ds, 'is_train', True)
        else _load_multimet_dataset(ft_cfg, is_train=False, period='train')
    )
    loss_obj = get_loss_obj(ft_cfg)
    if ft_cfg.regularization:
        loss_obj.set_regularization_terms(get_regularization_obj(cfg=ft_cfg))

    with validate_and_open_zarr(Path(str(ft_cfg.targets_data_dir))) as sf_ds:
        common_dates = to_naive_utc_index(sf_ds.coords['date'].to_numpy())
        obs_series = np.asarray(
            sf_ds['streamflow'].to_numpy()[0], dtype=np.float32
        )

    train_mask, val_mask = (
        (common_dates >= pd.Timestamp(str(partition[f'{p}_start_date'])))
        & (common_dates <= pd.Timestamp(str(partition[f'{p}_end_date'])))
        for p in ('train', 'validation')
    )

    clip_targets = set(ft_cfg.clip_targets_to_zero or [])
    target_vars = set(ft_cfg.target_variables or ['streamflow'])
    clip_sf = bool(clip_targets & target_vars)

    return _EpochEvalContext(
        model=model,
        train_eval_ds=train_eval_ds,
        val_ds=val_ds,
        loss_obj=loss_obj,
        scaler=train_ds.scaler,
        common_dates=common_dates,
        obs_series=obs_series,
        train_mask=train_mask,
        val_mask=val_mask,
        lead_time=int(ft_cfg.lead_time),
        unfrozen_parts=unfrozen_parts,
        clip_targets_to_zero=clip_sf,
    )


def _run_finetune_training_phase(  # noqa: PLR0913
    prog_key: tuple[str, str, str],
    bundle: _PreparedRunBundle,
    run_opts: _RunOptions,
    *,
    state_path: Path,
    state_seed: Mapping[str, object],
    prior_epoch_history: list[dict[str, object]],
) -> tuple[int, list[str], list[dict[str, object]]]:
    ft_cfg = bundle.ft_cfg
    epochs = int(ft_cfg.epochs)
    tracker = _RunProgressTracker(prog_key, epochs)
    tracker.emit(
        'preparing',
        0,
        2.0,
        f'Preparing dataset & model for {epochs} epoch(s)...',
        completed=0,
    )
    try:
        train_ds = _load_multimet_dataset(ft_cfg, is_train=True, period='train')
        model, current_epoch, unfrozen_parts = _load_or_init_finetune_model(
            ft_cfg,
            Path(str(ft_cfg.run_dir)),
            bundle.base_ckpt,
            run_opts.finetune_modules,
        )
        eval_ctx = dataclasses.replace(
            _build_epoch_eval_context(
                model, ft_cfg, train_ds, bundle.partition, unfrozen_parts
            ),
            mask_untrained_local_at_epoch0=(
                bundle.include_local
                and bundle.has_native_global
                and not bundle.base_has_local_weights
            ),
            tracker=tracker,
        )
        epoch_history = _execute_epoch_training_steps(
            eval_ctx,
            train_ds,
            ft_cfg,
            current_epoch,
            list(prior_epoch_history),
            lr_explicit=run_opts.lr_explicit,
            state_path=state_path,
            state_seed=state_seed,
        )
    except Exception as exc:
        tracker.fail(
            'cancelled' if isinstance(exc, JobCancelledError) else 'error', exc
        )
        if isinstance(
            exc, (NoTrainDataError, NoEvaluationDataError, AllNaNError)
        ):
            raise ValueError(  # noqa: TRY004
                'No valid training or validation sequences found in the '
                f'selected date partition for basin {prog_key[1]!r} ({exc}). '
                'Ensure forcing and streamflow data have sufficient non-NaN '
                'coverage across both train and validation windows.'
            ) from exc
        raise

    tracker.start_epoch = current_epoch
    tracker.emit(
        'completed',
        epochs,
        100.0,
        f'Completed {epochs} of {epochs} tuning epoch(s) '
        f'(Total Epoch {current_epoch + epochs})',
        status='completed',
    )
    return current_epoch, unfrozen_parts, epoch_history


def run_finetune_epochs(
    username: str,
    basin_id: str,
    model_id: str,
    **options: object,
) -> dict[str, object]:
    """Run ``epochs`` of interactive per-basin fine-tuning and pause."""
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    _, base_run_dir = _resolve_model_dir(model_id, username)
    base_cfg = Config(base_run_dir / 'config.yml', dev_mode=True)
    run_opts = _parse_run_options(options, base_cfg)

    with _workspace_lock(username, safe_basin, model_id):
        sess_dir = _session_root(username, safe_basin, model_id)
        run_dir = sess_dir / 'run'
        state_path = sess_dir / 'session_state.json'
        session_state = _read_json_dict(state_path)
        has_existing_run = (
            _saved_epoch(session_state) > 0
            and run_dir.is_dir()
            and not is_link_or_junction(run_dir)
        )
        saved_split = _saved_split_ratio(session_state)
        eff_split = (
            run_opts.split_ratio
            if run_opts.split_ratio is not None
            else (0.7 if saved_split is None else saved_split)
        )
        eff_forcing_mode = (
            _saved_forcing_mode(session_state)
            if run_opts.forcing_mode is None
            else run_opts.forcing_mode
        )

        bundle = _prepare_finetune_run_config(
            username,
            safe_basin,
            model_id,
            run_dir,
            lr_val=run_opts.lr_val,
            loss_val=run_opts.loss_val,
            lr_strat_val=run_opts.lr_strat_val,
            bs_val=run_opts.bs_val,
            split_ratio=eff_split,
            forcing_mode=eff_forcing_mode,
            reuse_existing_scaler=has_existing_run,
        )

        state_stale = any(
            (prev := session_state.get(key)) is not None and prev != cur
            for key, cur in (
                ('split_date', bundle.partition['split_date']),
                ('forcing_mode', bundle.resolved_forcing_mode),
                ('input_data_digest', bundle.input_data_digest),
            )
        )
        if state_stale:
            _wipe_session_artifacts(sess_dir, (username, safe_basin, model_id))
            run_dir.mkdir(parents=True, exist_ok=True)
            session_state = {}
            _prepare_leak_free_scaler(
                bundle.ft_cfg,
                _basin_data_root(username, safe_basin) / 'zarr_store',
                bundle.partition,
                include_local_forcing=bundle.include_local,
                reuse_existing=False,
            )

        bundle.ft_cfg.update_config({'epochs': run_opts.epochs})
        state_seed: dict[str, object] = {
            'basin_id': safe_basin,
            'model_id': model_id,
            'split_ratio': float(str(bundle.partition['split_ratio'])),
            'split_date': bundle.partition['split_date'],
            'forcing_mode': bundle.resolved_forcing_mode,
            'input_data_digest': bundle.input_data_digest,
            'last_hyperparameters': {
                'epochs_per_step': run_opts.epochs,
                'learning_rate': run_opts.lr_val,
                'loss': run_opts.loss_val,
                'learning_rate_strategy': run_opts.lr_strat_val,
                'batch_size': run_opts.bs_val,
            },
        }
        raw_prior = session_state.get('epoch_history')
        prior_history = list(raw_prior) if isinstance(raw_prior, list) else []
        _, _, epoch_history = _run_finetune_training_phase(
            (username, safe_basin, model_id),
            bundle,
            run_opts,
            state_path=state_path,
            state_seed=state_seed,
            prior_epoch_history=prior_history,
        )
        if (
            epoch_history
            and isinstance(epoch_history[0], dict)
            and epoch_history[0].get('epoch') == 0
        ):
            sig = _compute_baseline_cache_signature(
                (username, safe_basin, model_id),
                bundle.resolved_forcing_mode,
                bundle.partition,
                loss_name=run_opts.loss_val,
            )
            _atomic_write_json(
                sess_dir / 'baseline_eval_cache.json',
                {'signature': sig, 'record': epoch_history[0]},
            )

    return get_finetune_workspace_status(
        username,
        safe_basin,
        model_id,
        split_ratio=_clamp_split_ratio(
            float(str(bundle.partition['split_ratio']))
        ),
        forcing_mode=bundle.resolved_forcing_mode,
    )


def _select_scaler_source_for_save(
    base_run_dir: Path,
    sess_dir: Path,
    *,
    has_local_weights: bool,
    prefer_base: bool = False,
) -> Path:
    """Select a valid ``scaler.zarr`` consistent with exported model weights."""
    run_scaler = sess_dir / 'run' / 'scaler.zarr'
    base_scaler = base_run_dir / 'scaler.zarr'
    eval_scaler = sess_dir / 'baseline_eval_run' / 'scaler.zarr'
    candidates = (
        (run_scaler, base_scaler, eval_scaler)
        if has_local_weights and not prefer_base
        else (base_scaler, run_scaler, eval_scaler)
    )
    for candidate in candidates:
        if not is_zarr_dir(candidate) or is_link_or_junction(candidate):
            continue
        safe_cand = assert_no_symlink_components(candidate, label='scaler.zarr')
        if has_local_weights:
            with validate_and_open_zarr(safe_cand) as ds:
                if not all(v in ds.data_vars for v in _LOCAL_FORCING_VARS):
                    continue
        return safe_cand
    raise FileNotFoundError(
        'No consistent scaler.zarr found for saved model export '
        f'(uses_local_forcing={has_local_weights}).'
    )


def _write_saved_model_config(  # noqa: PLR0913
    source_cfg: Config,
    base_run_dir: Path,
    stage_dir: Path,
    final_target_dir: Path,
    run_slug: str,
    *,
    preserve_local_forcing: bool,
) -> tuple[list[str], list[str]]:
    """Write ``config.yml`` into ``stage_dir`` consistent with state_dict."""
    cfg_dict: dict[str, object] = {
        **source_cfg.as_dict(),
        'is_finetuning': False,
        'compile': False,
        'device': 'cpu',
        'run_dir': str(final_target_dir),
        'base_run_dir': str(base_run_dir),
        'experiment_name': run_slug,
    }
    for field in ('hindcast_inputs', 'forecast_inputs'):
        raw_in = cfg_dict.get(field)
        if isinstance(raw_in, dict):
            updated = dict(raw_in)
            if preserve_local_forcing:
                updated.setdefault('local_forcing', list(_LOCAL_FORCING_VARS))
            else:
                updated.pop('local_forcing', None)
            cfg_dict[field] = updated

    Config(cfg_dict, dev_mode=True).dump_config(folder=stage_dir)
    fc_prods, hc_prods = (
        [
            p.upper()
            for p in _input_groups(cfg_dict.get(field))
            if p.lower() != 'local_forcing'
        ]
        for field in ('forecast_inputs', 'hindcast_inputs')
    )
    return fc_prods, hc_prods


def _resolve_checkpoint_for_save(
    base_ckpt: Path, sess_dir: Path, epoch_val: int
) -> tuple[Path, bool]:
    if epoch_val == 0:
        src_ckpt = base_ckpt
    else:
        sess_run_dir = assert_no_symlink_components(
            sess_dir / 'run', label='session run_dir'
        )
        try:
            _, src_ckpt, _ = resolve_checkpoint(
                sess_run_dir, epoch=epoch_val, label='session run_dir'
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f'Checkpoint for epoch {epoch_val} was not found in '
                f'{sess_run_dir}. Run fine-tuning to reach epoch '
                f'{epoch_val} first.'
            ) from exc
    src_ckpt = assert_no_symlink_components(src_ckpt, label='checkpoint')
    loaded_sd = safe_torch_load(src_ckpt, map_location='cpu')
    has_local = isinstance(loaded_sd, dict) and _state_dict_has_local_forcing(
        loaded_sd
    )
    return src_ckpt, has_local


def _stage_and_swap_saved_model(  # noqa: PLR0913
    *,
    src_ckpt: Path,
    source_cfg: Config,
    scaler_src: Path,
    effective_base_dir: Path,
    target_dir: Path,
    run_slug: str,
    epoch_val: int,
    has_local_weights: bool,
    meta_seed: dict[str, object],
) -> dict[str, object]:
    """Stage all export files in a sibling dir and atomically swap in."""
    token = uuid.uuid4().hex[:12]
    stage_dir = target_dir.with_name(f'.{target_dir.name}.{token}.tmp')
    try:
        stage_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(src_ckpt, stage_dir / f'model_epoch{epoch_val:03d}.pt')
        fc_prods, hc_prods = _write_saved_model_config(
            source_cfg,
            effective_base_dir,
            stage_dir,
            target_dir,
            run_slug,
            preserve_local_forcing=has_local_weights,
        )
        safe_scaler_src = assert_no_symlink_components(
            scaler_src, label='scaler directory'
        )
        for walk_root, walk_dirs, walk_files in os.walk(
            safe_scaler_src, followlinks=False
        ):
            root_path = Path(walk_root)
            for name in (*walk_dirs, *walk_files):
                entry = root_path / name
                if is_link_or_junction(entry):
                    raise ValueError(
                        f'Refusing symlink inside scaler directory: {entry}'
                    )
        shutil.copytree(safe_scaler_src, stage_dir / 'scaler.zarr')
        meta_payload = {
            **meta_seed,
            'forecast_products': fc_prods,
            'hindcast_products': hc_prods,
            'saved_at': datetime.now(UTC).isoformat(),
        }
        _atomic_write_json(stage_dir / 'model_meta.json', meta_payload)
        atomic_swap_directory(stage_dir, target_dir, lock_path=target_dir)
    finally:
        if stage_dir.exists() and not is_link_or_junction(stage_dir):
            with contextlib.suppress(OSError, ValueError):
                safe_rmtree(
                    stage_dir,
                    root=target_dir.parent,
                    direct_child_only=True,
                    label='model staging directory',
                )
    return meta_payload


def _resolve_legacy_model_run_dir(
    raw_runs_dir: Path, run_slug: str
) -> tuple[Path, Path] | None:
    """Resolve a non-symlink legacy ``models/runs/<slug>`` and its root."""
    raw_legacy_dir = raw_runs_dir / run_slug
    if is_link_or_junction(raw_runs_dir) or is_link_or_junction(raw_legacy_dir):
        return None
    return (
        assert_no_symlink_components(raw_runs_dir, label='legacy models root'),
        assert_no_symlink_components(
            raw_legacy_dir, label='legacy model directory'
        ),
    )


def _normalize_saved_model_slug(model_name: str) -> tuple[str, str]:
    """Validate ``model_name`` and derive a safe directory slug."""
    clean_name = (model_name or '').strip()
    if not clean_name:
        raise ValueError('model_name must be a non-empty string.')
    if len(clean_name) > _MAX_MODEL_NAME_LEN:
        raise ValueError(
            f'model_name must be {_MAX_MODEL_NAME_LEN} characters or fewer.'
        )
    run_slug = _SAFE_SLUG_RE.sub('_', clean_name.lower()).lstrip('._-')
    while run_slug.startswith('user_'):
        run_slug = run_slug.removeprefix('user_').lstrip('._-')
    run_slug = run_slug.strip('._-')
    if not run_slug:
        raise ValueError(
            'model_name must contain at least one alphanumeric character.'
        )
    run_slug = validate_safe_path_segment(run_slug, label='model_name')
    if run_slug.lower() in RESERVED_USER_MODEL_NAMES:
        raise ValueError(
            f'Invalid model_name {model_name!r}: reserved directory name.'
        )
    return clean_name, run_slug


def save_finetune_checkpoint_to_inventory(
    username: str,
    basin_id: str,
    model_id: str,
    epoch: int,
    model_name: str,
) -> dict[str, object]:
    """Atomically export an epoch checkpoint to the user's model inventory."""
    clean_user = _clean_user(username)
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    epoch_val = _validate_positive_int(epoch, 'epoch', min_val=0)
    clean_name, run_slug = _normalize_saved_model_slug(model_name)

    with _workspace_lock(clean_user, safe_basin, model_id):
        base_label, base_run_dir = _resolve_model_dir(model_id, clean_user)
        base_ckpt, _ = find_latest_checkpoint(base_run_dir)
        if base_ckpt is None:
            raise FileNotFoundError(f'No checkpoint found in {base_run_dir}.')

        sess_dir = _session_root(clean_user, safe_basin, model_id)
        src_ckpt, has_local_weights = _resolve_checkpoint_for_save(
            base_ckpt, sess_dir, epoch_val
        )
        sess_state = _read_json_dict(sess_dir / 'session_state.json')
        if epoch_val == 0:
            if has_local_weights:
                base_meta_mode = str(
                    read_model_meta(base_run_dir).get('forcing_mode') or ''
                ).strip()
                saved_forcing_mode = base_meta_mode or 'global_and_local'
            else:
                saved_forcing_mode = 'global_only'
        else:
            saved_forcing_mode = str(
                sess_state.get('forcing_mode')
                or ('global_and_local' if has_local_weights else 'global_only')
            )
        source_cfg_path = assert_no_symlink_components(
            sess_dir / 'run' / 'config.yml'
            if epoch_val > 0 and (sess_dir / 'run' / 'config.yml').is_file()
            else base_run_dir / 'config.yml',
            label='model config.yml',
        )
        source_cfg = Config(source_cfg_path, dev_mode=True)
        scaler_src = _select_scaler_source_for_save(
            base_run_dir,
            sess_dir,
            has_local_weights=has_local_weights,
            prefer_base=epoch_val == 0,
        )

        pm = get_profile_manager()
        profile_root = assert_no_symlink_components(
            pm.get_profile_dir(clean_user), label='user profile directory'
        )
        global_root = assert_no_symlink_components(
            pm.get_global_models_dir(), label='global models directory'
        )
        target_dir = assert_no_symlink_components(
            pm.get_user_model_dir(run_slug, clean_user),
            label='saved model directory',
        )
        if not target_dir.is_relative_to(
            profile_root
        ) or target_dir.is_relative_to(global_root):
            raise ValueError(
                'Saved user model must reside inside user account: '
                f'{model_name!r}'
            )
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        legacy_pair = _resolve_legacy_model_run_dir(
            pm.get_model_runs_dir(clean_user), run_slug
        )
        resolved_legacy_dir = (
            legacy_pair[1] if legacy_pair is not None else None
        )

        saved_model_id = f'user_{run_slug}'
        effective_base_dir = (
            target_dir
            if (
                resolved_legacy_dir is not None
                and base_run_dir.resolve() == resolved_legacy_dir
            )
            else base_run_dir
        )
        with zarr_path_lock(target_dir):
            meta_payload = _stage_and_swap_saved_model(
                src_ckpt=src_ckpt,
                source_cfg=source_cfg,
                scaler_src=scaler_src,
                effective_base_dir=effective_base_dir,
                target_dir=target_dir,
                run_slug=run_slug,
                epoch_val=epoch_val,
                has_local_weights=has_local_weights,
                meta_seed={
                    'model_id': saved_model_id,
                    'name': clean_name,
                    'label': f'{clean_name} (Epoch {epoch_val})',
                    'short_label': clean_name,
                    'source_model_id': model_id,
                    'source_model_label': base_label,
                    'source_basin_id': safe_basin,
                    'source_epoch': epoch_val,
                    'checkpoint_epoch': epoch_val,
                    'forcing_mode': saved_forcing_mode,
                    'uses_local_forcing': has_local_weights,
                },
            )
            # Only clean up legacy_run_dir AFTER the atomic swap succeeds.
            if (
                legacy_pair is not None
                and legacy_pair[1].exists()
                and legacy_pair[1] != target_dir
                and legacy_pair[1].parent == legacy_pair[0]
            ):
                safe_rmtree(
                    legacy_pair[1],
                    root=legacy_pair[0],
                    direct_child_only=True,
                    label='legacy model directory',
                )
            invalidate_zarr_inspect_cache(target_dir / 'scaler.zarr')
            _evict_model_inspection_cache(
                model_id=saved_model_id, run_dir=target_dir
            )
            if resolved_legacy_dir is not None:
                _evict_model_inspection_cache(
                    model_id=saved_model_id, run_dir=resolved_legacy_dir
                )

    models = list_finetune_models(clean_user)
    saved_entry = next(
        (m for m in models if m.get('model_id') == saved_model_id),
        meta_payload,
    )
    return {
        'status': 'saved',
        'saved_model_id': saved_model_id,
        'saved_model': saved_entry,
        'meta': meta_payload,
        'models': models,
    }
