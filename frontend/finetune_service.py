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
import json
import logging
import math
import re
import shutil
import threading
import uuid
import weakref
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import dask
import numpy as np
import pandas as pd
import torch
import xarray as xr

from frontend._safety import assert_no_symlink_components, is_link_or_junction
from frontend._zarr_common import (
    atomic_write_zarr_v2,
    decode_coord,
    to_naive_utc_index,
    validate_and_open_zarr,
    validate_positive_area_km2,
    zarr_path_lock,
)
from frontend.config import FLOOD_FORECASTING_REPO_DIR
from frontend.jobs import JobCancelledError, check_current_job_cancelled
from frontend.profile_manager import (
    get_profile_manager,
    invalidate_zarr_inspect_cache,
    zarr_cache_signature,
)
from openhydronet.model.datasetzoo import get_dataset
from openhydronet.model.datasetzoo.multimet import MultimetDataLoader
from openhydronet.model.datautils.scaler import Scaler
from openhydronet.model.modelzoo import (
    BaseModel,
    get_model,
    get_model_class,
    load_model_weights,
)
from openhydronet.model.training import (
    get_loss_obj,
    get_optimizer,
    get_regularization_obj,
)
from openhydronet.model.utils import resolve_checkpoint, safe_torch_load
from openhydronet.model.utils.config import Config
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

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from openhydronet.model.datasetzoo.multimet import Multimet as BaseDataset
    from openhydronet.model.training.loss import BaseLoss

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
_RESERVED_USER_MODEL_NAMES = frozenset({'hot_start', 'runs'})
_MAX_PROGRESS_ENTRIES = 128
_MAX_MODEL_INSPECTION_CACHE = 64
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
_REALTIME_PRECIP_CANDIDATES: tuple[tuple[str, str], ...] = (
    ('HRES', 'hres_total_precipitation'),
    ('HRES', 'hres_tp'),
    ('GFS', 'gfs_total_precipitation'),
    ('GFS', 'gfs_tp'),
    ('NOAA_GFS', 'gfs_total_precipitation'),
    ('NOAA_GFS', 'gfs_tp'),
    ('AIFS', 'aifs_total_precipitation'),
    ('AIFS', 'aifs_tp'),
    ('ECMWF_AIFS', 'aifs_total_precipitation'),
    ('ECMWF_AIFS', 'aifs_tp'),
    ('IMERG', 'imerg_precipitation'),
    ('DYNAMICAL_IMERG', 'imerg_precipitation'),
    ('CPC', 'cpc_precipitation'),
    ('CPC', 'cpc_precip'),
    ('ERA5_LAND', 'era5land_total_precipitation_sum'),
    ('ERA5', 'era5_total_precipitation'),
)
_REALTIME_TEMP_CANDIDATES: tuple[tuple[str, str], ...] = (
    ('HRES', 'hres_temperature_2m'),
    ('HRES', 'hres_2t'),
    ('GFS', 'gfs_temperature_2m'),
    ('GFS', 'gfs_2t'),
    ('NOAA_GFS', 'gfs_temperature_2m'),
    ('NOAA_GFS', 'gfs_2t'),
    ('AIFS', 'aifs_temperature_2m'),
    ('AIFS', 'aifs_2t'),
    ('ECMWF_AIFS', 'aifs_temperature_2m'),
    ('ECMWF_AIFS', 'aifs_2t'),
    ('ERA5_LAND', 'era5land_temperature_2m'),
    ('ERA5', 'era5_temperature_2m'),
)
SUPPORTED_FORCING_MODES: tuple[str, ...] = (
    'global_only',
    'global_and_local',
    'local_only',
)
_NA_STRINGS = frozenset({'', 'nan', 'null', 'none', 'na', 'n/a'})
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
        FLOOD_FORECASTING_REPO_DIR
        / 'pretrained-models'
        / 'google-floodhub-settings-110-epochs',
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
_PRODUCT_DIR_ALIASES: dict[str, tuple[str, ...]] = {
    'HRES': ('HRES', 'ECMWF_HRES'),
    'AIFS': ('AIFS', 'ECMWF_AIFS'),
    'IMERG': ('IMERG', 'DYNAMICAL_IMERG'),
    'CPC': ('CPC',),
    'GFS': ('GFS', 'NOAA_GFS'),
    'ERA5': ('ERA5', 'ERA5_LAND'),
    'GRAPHCAST': ('GRAPHCAST',),
}
_FINETUNE_INPUT_PRODUCT_SPECS: tuple[dict[str, object], ...] = (
    {
        'product': 'IMERG',
        'label': 'IMERG',
        'role': 'hindcast',
        'model_keys': ('imerg',),
        'folders': ('IMERG', 'DYNAMICAL_IMERG'),
        'precip_vars': ('imerg_precipitation', 'precipitation'),
        'temp_vars': (),
    },
    {
        'product': 'CPC',
        'label': 'CPC',
        'role': 'hindcast',
        'model_keys': ('cpc',),
        'folders': ('CPC',),
        'precip_vars': ('cpc_precipitation', 'cpc_precip', 'precipitation'),
        'temp_vars': (),
    },
    {
        'product': 'ERA5_LAND',
        'label': 'ERA5-Land',
        'role': 'hindcast',
        'model_keys': ('era5', 'era5_land', 'era5land'),
        'folders': ('ERA5_LAND', 'ERA5'),
        'precip_vars': (
            'era5land_total_precipitation_sum',
            'era5_total_precipitation',
            'total_precipitation_sum',
        ),
        'temp_vars': (
            'era5land_temperature_2m',
            'era5_temperature_2m',
            'temperature_2m',
        ),
    },
    {
        'product': 'HRES',
        'label': 'ECMWF HRES',
        'role': 'forecast',
        'model_keys': ('hres', 'ecmwf_hres'),
        'folders': ('HRES', 'ECMWF_HRES'),
        'precip_vars': ('hres_total_precipitation', 'hres_tp'),
        'temp_vars': ('hres_temperature_2m', 'hres_2t'),
    },
    {
        'product': 'GRAPHCAST',
        'label': 'GraphCast',
        'role': 'forecast',
        'model_keys': ('graphcast',),
        'folders': ('GRAPHCAST',),
        'precip_vars': (
            'graphcast_total_precipitation',
            'graphcast_tp',
            'total_precipitation',
        ),
        'temp_vars': (
            'graphcast_temperature_2m',
            'graphcast_2t',
            'temperature_2m',
        ),
    },
    {
        'product': 'AIFS',
        'label': 'ECMWF AIFS',
        'role': 'forecast',
        'model_keys': ('aifs', 'ecmwf_aifs'),
        'folders': ('AIFS', 'ECMWF_AIFS'),
        'precip_vars': ('aifs_total_precipitation', 'aifs_tp'),
        'temp_vars': ('aifs_temperature_2m', 'aifs_2t'),
    },
    {
        'product': 'GFS',
        'label': 'NOAA GFS',
        'role': 'forecast',
        'model_keys': ('gfs', 'noaa_gfs'),
        'folders': ('GFS', 'NOAA_GFS'),
        'precip_vars': ('gfs_total_precipitation', 'gfs_tp'),
        'temp_vars': ('gfs_temperature_2m', 'gfs_2t'),
    },
)


@dataclasses.dataclass(frozen=True)
class _FinetuneConfigParams:
    """Parameters used to construct a per-basin fine-tuning ``Config``."""

    base_cfg: Config
    base_run_dir: Path
    run_dir: Path
    zarr_root: Path
    global_dyn_dir: Path
    attr_path: Path
    partition: dict[str, object]
    lead_time: int
    lr_val: float
    loss_val: str
    lr_strat_val: str
    bs_val: int
    include_local_forcing: bool = True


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
    progress_key: tuple[str, str, str] | None = None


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
    split_ratio: float
    forcing_mode: str | None


@dataclasses.dataclass(frozen=True)
class _SessionPersistMeta:
    """Metadata needed to persist ``session_state.json`` after each epoch."""

    state_path: Path
    basin_id: str
    model_id: str
    partition: dict[str, object]
    resolved_forcing_mode: str
    input_data_digest: str
    epochs_per_step: int
    requested_lr: float
    loss_val: str
    lr_strat_val: str
    bs_val: int


_WORKSPACE_LOCKS_GUARD = threading.Lock()
_WORKSPACE_LOCKS: weakref.WeakValueDictionary[
    tuple[str, str, str], threading.RLock
] = weakref.WeakValueDictionary()


def _get_workspace_lock(key: tuple[str, str, str]) -> threading.RLock:
    with _WORKSPACE_LOCKS_GUARD:
        lock = _WORKSPACE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _WORKSPACE_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _workspace_lock(
    username: str, basin_id: str, model_id: str = '*'
) -> Iterator[None]:
    """Acquire consistent per-(user, basin) and optional model locks."""
    clean_user = (username or 'guest').strip() or 'guest'
    clean_basin = (basin_id or '').strip()
    clean_model = (model_id or '*').strip() or '*'
    basin_lock = _get_workspace_lock((clean_user, clean_basin, '*'))
    if clean_model == '*':
        with basin_lock:
            yield
        return
    model_lock = _get_workspace_lock((clean_user, clean_basin, clean_model))
    with basin_lock, model_lock:
        yield


_FINETUNE_RUN_PROGRESS_LOCK = threading.Lock()
_FINETUNE_RUN_PROGRESS: OrderedDict[tuple[str, str, str], dict[str, object]] = (
    OrderedDict()
)


def _update_finetune_run_progress(
    progress_key: tuple[str, str, str] | None,
    **fields: object,
) -> None:
    if progress_key is None:
        return
    clean_user = (progress_key[0] or 'guest').strip() or 'guest'
    clean_basin = (progress_key[1] or '').strip()
    clean_model = (progress_key[2] or '*').strip() or '*'
    if not clean_basin:
        return
    key = (clean_user, clean_basin, clean_model)
    with _FINETUNE_RUN_PROGRESS_LOCK:
        cur = dict(_FINETUNE_RUN_PROGRESS.get(key, {}))
        cur.update(fields)
        cur['basin_id'] = clean_basin
        cur['model_id'] = clean_model
        cur['updated_at'] = datetime.now(UTC).isoformat()
        _FINETUNE_RUN_PROGRESS[key] = cur
        _FINETUNE_RUN_PROGRESS.move_to_end(key)
        while len(_FINETUNE_RUN_PROGRESS) > _MAX_PROGRESS_ENTRIES:
            _FINETUNE_RUN_PROGRESS.popitem(last=False)


def _clear_finetune_run_progress(
    username: str,
    basin_id: str,
    model_id: str | None = None,
) -> None:
    clean_user = (username or 'guest').strip() or 'guest'
    clean_basin = (basin_id or '').strip()
    clean_model = (model_id or '').strip() or None
    with _FINETUNE_RUN_PROGRESS_LOCK:
        if clean_model is not None:
            _FINETUNE_RUN_PROGRESS.pop(
                (clean_user, clean_basin, clean_model), None
            )
            return
        to_delete = [
            k
            for k in _FINETUNE_RUN_PROGRESS
            if k[0] == clean_user and k[1] == clean_basin
        ]
        for key in to_delete:
            _FINETUNE_RUN_PROGRESS.pop(key, None)


def get_finetune_run_progress(
    username: str,
    basin_id: str,
    model_id: str | None = None,
) -> dict[str, object]:
    """Return live epoch progress for an active or completed fine-tuning run."""
    clean_user = (username or 'guest').strip() or 'guest'
    clean_basin = (basin_id or '').strip()
    if not clean_basin or clean_basin == 'custom_basin_01':
        user_basins = list_user_clipped_basins(clean_user)
        if user_basins:
            clean_basin = str(user_basins[0]['basin_id'])
    clean_basin = clean_basin or 'custom_basin_01'
    clean_model = (model_id or '').strip() or None
    with _FINETUNE_RUN_PROGRESS_LOCK:
        state: dict[str, object] | None = None
        if clean_model is not None:
            found = _FINETUNE_RUN_PROGRESS.get(
                (clean_user, clean_basin, clean_model)
            )
            if found is not None:
                state = copy.deepcopy(found)
        else:
            for key in reversed(_FINETUNE_RUN_PROGRESS):
                if key[0] == clean_user and key[1] == clean_basin:
                    state = copy.deepcopy(_FINETUNE_RUN_PROGRESS[key])
                    break
    if not state:
        return {
            'basin_id': clean_basin,
            'model_id': clean_model,
            'active': False,
            'status': 'idle',
            'phase': 'idle',
            'step_epoch': 0,
            'completed_step_epochs': 0,
            'total_step_epochs': 0,
            'current_epoch': 0,
            'start_epoch': 0,
            'target_total_epoch': 0,
            'percent': 0.0,
            'message': 'Idle',
        }
    return state


def _atomic_write_json(path: Path, payload: object) -> None:
    """Atomically write strict RFC 8259 JSON (rejecting NaN/Infinity)."""
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    with atomic_write_path(path, suffix='.json.tmp') as tmp_path:
        tmp_path.write_text(serialized, encoding='utf-8')


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``path``."""
    with atomic_write_path(path, suffix='.txt.tmp') as tmp_path:
        tmp_path.write_text(content, encoding='utf-8')


def _atomic_torch_save(payload: object, target: Path) -> None:
    """Atomically save a PyTorch artifact to ``target``."""
    with atomic_write_path(target, suffix='.pt.tmp') as tmp_path:
        torch.save(payload, tmp_path)


def _write_zarr_v2_clean(
    ds: xr.Dataset,
    target_path: Path,
    *,
    chunk_spec: Mapping[str, int],
) -> None:
    """Write ``ds`` as consolidated Zarr v2 with object-typed string coords."""
    coord_updates: dict[str, object] = {}
    for coord_name, coord_var in ds.coords.items():
        dtype = coord_var.dtype
        is_string_like = (
            dtype.kind in ('U', 'S', 'T')
            or str(dtype) in ('str', 'string')
            or isinstance(dtype, pd.StringDtype)
        )
        if is_string_like:
            decoded = np.asarray(
                [decode_coord(v) for v in coord_var.to_numpy()],
                dtype=object,
            )
            coord_updates[str(coord_name)] = (coord_var.dims, decoded)
    clean_ds = ds.assign_coords(coord_updates) if coord_updates else ds
    atomic_write_zarr_v2(clean_ds, target_path, chunk_spec=chunk_spec)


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
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f'{field_name} must be a finite number (got {value}).')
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
    if value < min_val:
        raise ValueError(f'{field_name} must be >= {min_val} (got {value}).')
    if max_val is not None and value > max_val:
        raise ValueError(f'{field_name} must be <= {max_val} (got {value}).')
    return value


def _session_root(username: str, basin_id: str, model_id: str) -> Path:
    profile_dir = get_profile_manager().get_profile_dir(username)
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    safe_model = _require_safe_id(model_id, 'model_id')
    return profile_dir / 'finetune_workspace' / safe_basin / safe_model


def _basin_data_root(username: str, basin_id: str) -> Path:
    profile_dir = get_profile_manager().get_profile_dir(username)
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    return profile_dir / 'finetune_data' / safe_basin


def _find_latest_checkpoint(run_dir: Path) -> tuple[Path | None, int]:
    if not run_dir.is_dir() or is_link_or_junction(run_dir):
        return None, 0
    try:
        safe_dir = assert_no_symlink_components(run_dir, label='run_dir')
        epoch, ckpt_path, _ = resolve_checkpoint(safe_dir, label='run_dir')
        assert_no_symlink_components(ckpt_path, label='checkpoint')
    except (FileNotFoundError, ValueError, OSError):
        return None, 0
    return ckpt_path, epoch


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


def _extract_product_groups(
    inputs_cfg: dict[str, list[str]] | list[str] | list[list[str]] | None,
) -> list[str]:
    if isinstance(inputs_cfg, dict):
        return list(inputs_cfg.keys())
    if isinstance(inputs_cfg, list):
        groups: list[str] = []
        for entry in inputs_cfg:
            items = entry if isinstance(entry, list) else [entry]
            for feat in items:
                prefix = str(feat).split('_', 1)[0]
                if prefix and prefix not in groups:
                    groups.append(prefix)
        return groups
    return []


def _normalize_lr_strategy_name(raw_strategy: object) -> str:
    text = str(raw_strategy or '').strip()
    if not text or text.lower() == 'constant':
        return 'ConstantLR'
    for canonical in SUPPORTED_LR_STRATEGIES:
        if text.lower() == canonical.lower():
            return canonical
    return 'ConstantLR'


def _default_head_component_name(component_names: Sequence[str]) -> str:
    if 'head' in component_names:
        return 'head'
    if 'forecast_head' in component_names:
        return 'forecast_head'
    return component_names[-1] if component_names else 'head'


_MODEL_INSPECTION_CACHE_LOCK = threading.Lock()
_MODEL_INSPECTION_CACHE: OrderedDict[tuple[object, ...], dict[str, object]] = (
    OrderedDict()
)


def _evict_model_inspection_cache(
    *, model_id: str | None = None, run_dir: Path | None = None
) -> None:
    target_dir_str = str(run_dir.resolve()) if run_dir is not None else None
    with _MODEL_INSPECTION_CACHE_LOCK:
        if model_id is None and target_dir_str is None:
            _MODEL_INSPECTION_CACHE.clear()
            return
        to_remove = [
            key
            for key in _MODEL_INSPECTION_CACHE
            if (model_id is not None and key[0] == model_id)
            or (target_dir_str is not None and key[2] == target_dir_str)
        ]
        for key in to_remove:
            _MODEL_INSPECTION_CACHE.pop(key, None)


def _describe_tunable_components(
    model: BaseModel,
) -> list[dict[str, object]]:
    """Inspect tunable components and dynamic embeddings on a model."""
    newly_init = set(model.newly_initialized_embeddings)
    dynamic_groups = set(model.dynamic_embedding_modules)
    components: list[dict[str, object]] = []
    for part_name in model.module_parts:
        module = getattr(model, part_name)
        total_params = sum(p.numel() for p in module.parameters())
        is_module_dict = isinstance(module, torch.nn.ModuleDict)
        subcomponents: list[dict[str, object]] = []
        if is_module_dict:
            for sub_key, sub_mod in module.items():
                sub_params = sum(p.numel() for p in sub_mod.parameters())
                is_new = (part_name, sub_key) in newly_init
                subcomponents.append(
                    {
                        'id': f'{part_name}.{sub_key}',
                        'name': sub_key,
                        'group': part_name,
                        'is_subkey': True,
                        'num_parameters': int(sub_params),
                        'newly_initialized': bool(is_new),
                        'required': bool(is_new),
                    }
                )
        components.append(
            {
                'id': part_name,
                'name': part_name,
                'group': part_name,
                'is_subkey': False,
                'is_dynamic_embedding_group': (
                    part_name in dynamic_groups or is_module_dict
                ),
                'num_parameters': int(total_params),
                'newly_initialized': False,
                'required': False,
                'subcomponents': subcomponents,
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
    ckpt_path, ckpt_epoch = _find_latest_checkpoint(safe_run_dir)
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
            _MODEL_INSPECTION_CACHE.move_to_end(cache_key)
            return copy.deepcopy(cached_info)

    cfg = Config(cfg_path, dev_mode=True)
    cfg_dict = cfg.as_dict().copy()
    cfg_dict['compile'] = False
    cfg_dict['device'] = 'cpu'
    cfg_dict['run_dir'] = str(safe_run_dir)
    cfg_dict['base_run_dir'] = str(safe_run_dir)
    cfg_dict['is_finetuning'] = False

    newly_init: set[tuple[str, str]] = set()
    if extra_local_products and isinstance(
        cfg_dict.get('hindcast_inputs'), dict
    ):
        hindcast_in = dict(cfg_dict.get('hindcast_inputs', {}))
        forecast_in = (
            dict(cfg_dict.get('forecast_inputs', {}))
            if isinstance(cfg_dict.get('forecast_inputs'), dict)
            else {}
        )
        for prod_key, bands in extra_local_products.items():
            already_present = (
                prod_key in hindcast_in and prod_key in forecast_in
            )
            hindcast_in[prod_key] = list(bands)
            forecast_in[prod_key] = list(bands)
            if not already_present:
                newly_init.add(('shared_embeddings_fc', prod_key))
        cfg_dict['hindcast_inputs'] = hindcast_in
        cfg_dict['forecast_inputs'] = forecast_in

    inspect_cfg = Config(cfg_dict, dev_mode=True)
    model_cls = get_model_class(inspect_cfg.model)
    model = get_model(inspect_cfg)
    if isinstance(model, BaseModel) and newly_init:
        model.newly_initialized_embeddings = set(newly_init)

    components = (
        _describe_tunable_components(model)
        if isinstance(model, BaseModel)
        else []
    )
    total_params = sum(p.numel() for p in model.parameters())

    head_name = str(cfg.head).lower()
    allowed_losses = (
        ['CMALLoss']
        if head_name in ('cmal', 'cmal_deterministic')
        else ['MSE', 'NSE', 'RMSE']
    )
    default_loss = (
        'CMALLoss'
        if head_name in ('cmal', 'cmal_deterministic')
        else str(cfg.loss).upper()
    )
    if default_loss not in allowed_losses:
        default_loss = allowed_losses[0]
    tunable_names = list(model_cls.module_parts)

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
        'default_loss': default_loss,
        'allowed_losses': allowed_losses,
        'supported_lr_strategies': list(SUPPORTED_LR_STRATEGIES),
        'default_learning_rate': float(cfg.initial_learning_rate or 5e-4),
        'default_lr_strategy': _normalize_lr_strategy_name(
            getattr(cfg, 'learning_rate_strategy', None)
        ),
        'default_batch_size': int(cfg.batch_size or 32),
        'seq_length': int(cfg.seq_length),
        'lead_time': int(cfg.lead_time),
        'forecast_overlap': int(cfg.forecast_overlap or cfg.seq_length),
        'predict_last_n': int(cfg.predict_last_n or cfg.lead_time),
        'hidden_size': int(cfg.hidden_size),
        'total_parameters': int(total_params),
        'tunable_component_names': tunable_names,
        'tunable_components': components,
        'base_hindcast_products': _extract_product_groups(cfg.hindcast_inputs),
        'base_forecast_products': _extract_product_groups(cfg.forecast_inputs),
        'static_attributes': list(cfg.static_attributes or []),
        'target_variables': list(cfg.target_variables or ['streamflow']),
    }
    with _MODEL_INSPECTION_CACHE_LOCK:
        _MODEL_INSPECTION_CACHE[cache_key] = copy.deepcopy(result)
        _MODEL_INSPECTION_CACHE.move_to_end(cache_key)
        while len(_MODEL_INSPECTION_CACHE) > _MAX_MODEL_INSPECTION_CACHE:
            _MODEL_INSPECTION_CACHE.popitem(last=False)
    return result


def _read_user_model_meta(run_dir: Path) -> dict[str, object]:
    """Read optional ``model_meta.json`` from a user-saved model directory."""
    meta_path = run_dir / 'model_meta.json'
    if not meta_path.is_file() or is_link_or_junction(meta_path):
        return {}
    try:
        raw = json.loads(meta_path.read_text(encoding='utf-8'))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _safe_inspect_model_from_run_dir(
    model_id: str,
    label: str,
    run_dir: Path,
    *,
    extra_local_products: dict[str, list[str]] | None = None,
) -> dict[str, object] | None:
    """Inspect a model run directory; log and mark unavailable on failure."""
    ckpt_path, ckpt_epoch = _find_latest_checkpoint(run_dir)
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
            'model_id': model_id,
            'label': label,
            'available': False,
            'inspection_error': str(exc),
            'run_dir': str(run_dir),
            'checkpoint_path': str(ckpt_path),
            'checkpoint_epoch': ckpt_epoch,
            'architecture': None,
            'architecture_class': None,
            'head': None,
            'default_loss': None,
            'allowed_losses': [],
            'supported_lr_strategies': list(SUPPORTED_LR_STRATEGIES),
            'default_learning_rate': None,
            'default_lr_strategy': None,
            'default_batch_size': None,
            'seq_length': None,
            'lead_time': None,
            'forecast_overlap': None,
            'predict_last_n': None,
            'hidden_size': None,
            'total_parameters': None,
            'tunable_component_names': [],
            'tunable_components': [],
            'base_hindcast_products': [],
            'base_forecast_products': [],
            'static_attributes': [],
            'target_variables': [],
        }


def _build_user_finetune_model_entry(
    run_dir: Path,
    local_override: dict[str, list[str]],
) -> dict[str, object] | None:
    """Inspect a user model directory and attach optional metadata."""
    if not run_dir.is_dir() or is_link_or_junction(run_dir):
        return None
    slug = run_dir.name
    model_id = slug if slug.startswith('user_') else f'user_{slug}'
    meta = _read_user_model_meta(run_dir)
    custom_label = str(
        meta.get('label') or meta.get('name') or f'User Model: {slug}'
    ).strip()
    info = _safe_inspect_model_from_run_dir(
        model_id,
        custom_label,
        run_dir,
        extra_local_products=local_override,
    )
    if info is None:
        return None
    info['is_user_model'] = True
    info['is_global_model'] = False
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
    if isinstance(meta.get('source_epoch'), int):
        info['source_epoch'] = meta['source_epoch']
    return info


def _collect_shared_global_finetune_models(
    global_dir: Path,
    local_override: dict[str, list[str]],
    seen_model_ids: set[str],
) -> list[dict[str, object]]:
    """Collect global models from the shared global models directory."""
    if not global_dir.is_dir() or is_link_or_junction(global_dir):
        return []
    shared_models: list[dict[str, object]] = []
    for g_dir in sorted(global_dir.iterdir()):
        if (
            not g_dir.is_dir()
            or g_dir.name.startswith('.')
            or is_link_or_junction(g_dir)
        ):
            continue
        meta = _read_user_model_meta(g_dir)
        gid = str(meta.get('model_id') or g_dir.name).strip()
        if (
            gid.lower() in seen_model_ids
            or g_dir.name.lower() in seen_model_ids
        ):
            continue
        glabel = str(
            meta.get('label')
            or meta.get('name')
            or f'Global Model: {g_dir.name}'
        ).strip()
        info = _safe_inspect_model_from_run_dir(
            gid,
            glabel,
            g_dir,
            extra_local_products=local_override,
        )
        if info is None:
            continue
        info['is_user_model'] = False
        info['is_global_model'] = True
        seen_model_ids.add(gid.lower())
        seen_model_ids.add(g_dir.name.lower())
        shared_models.append(info)
    return shared_models


def list_finetune_models(
    username: str = 'guest',
) -> list[dict[str, object]]:
    """Return inventory of global models and unique user-saved models."""
    inventory: list[dict[str, object]] = []
    local_override = {'local_forcing': list(_LOCAL_FORCING_VARS)}
    seen_model_ids: set[str] = set()

    for model_id, label, run_dir in PRETRAINED_MODEL_DIRS:
        ckpt_path, _ = _find_latest_checkpoint(run_dir)
        if (run_dir / 'config.yml').is_file() and ckpt_path is not None:
            info = _safe_inspect_model_from_run_dir(
                model_id,
                label,
                run_dir,
                extra_local_products=local_override,
            )
            if info is not None:
                info['is_user_model'] = False
                info['is_global_model'] = True
                seen_model_ids.add(model_id.lower())
                seen_model_ids.add(run_dir.name.lower())
                inventory.append(info)

    pm = get_profile_manager()
    inventory.extend(
        _collect_shared_global_finetune_models(
            pm.get_global_models_dir(),
            local_override,
            seen_model_ids,
        )
    )

    for run_dir in pm.iter_user_model_dirs(username):
        entry = _build_user_finetune_model_entry(run_dir, local_override)
        if entry is not None:
            mid_key = str(entry['model_id']).lower()
            if mid_key not in seen_model_ids:
                seen_model_ids.add(mid_key)
                inventory.append(entry)

    return inventory


def _resolve_user_finetune_model_dir(
    model_id: str,
    clean_id: str,
    username: str,
) -> tuple[str, Path] | None:
    """Resolve a ``user_*`` fine-tuning model ID within ``username``."""
    run_name = clean_id.removeprefix('user_')
    try:
        validate_safe_path_segment(run_name, label='user model_id')
    except ValueError as exc:
        raise ValueError(f'Invalid user model_id: {model_id!r}') from exc
    if run_name.lower() in _RESERVED_USER_MODEL_NAMES:
        raise ValueError(f'Invalid user model_id: {model_id!r}')
    pm = get_profile_manager()
    for raw_root, root_label in (
        (pm.get_models_dir(username), 'user models directory'),
        (pm.get_model_runs_dir(username), 'user model runs directory'),
    ):
        base_root = assert_no_symlink_components(raw_root, label=root_label)
        raw_candidate = raw_root / run_name
        candidate = assert_no_symlink_components(
            raw_candidate, label='user model directory'
        )
        if not candidate.is_relative_to(base_root) or (
            candidate.parent != base_root
        ):
            raise ValueError(f'Invalid user model_id: {model_id!r}')
        cfg_file = candidate / 'config.yml'
        if cfg_file.is_file():
            assert_no_symlink_components(cfg_file, label='model config.yml')
            meta = _read_user_model_meta(candidate)
            custom_label = str(
                meta.get('label')
                or meta.get('name')
                or f'User Model: {run_name}'
            ).strip()
            return custom_label, candidate
    return None


def _resolve_model_dir(
    model_id: str, username: str = 'guest'
) -> tuple[str, Path]:
    clean_id = (model_id or '').strip()
    if not clean_id:
        raise ValueError('model_id must be a non-empty string.')

    for mid, label, run_dir in PRETRAINED_MODEL_DIRS:
        ckpt_path, _ = _find_latest_checkpoint(run_dir)
        if (
            mid == clean_id
            and (run_dir / 'config.yml').is_file()
            and ckpt_path is not None
        ):
            return label, run_dir

    if clean_id.startswith('user_'):
        user_resolved = _resolve_user_finetune_model_dir(
            model_id, clean_id, username
        )
        if user_resolved is not None:
            return user_resolved
    else:
        validate_safe_path_segment(clean_id, label='model_id')
        pm = get_profile_manager()
        raw_global_root = pm.get_global_models_dir()
        global_root = assert_no_symlink_components(
            raw_global_root, label='global models directory'
        )
        g_cand = assert_no_symlink_components(
            raw_global_root / clean_id, label='global model directory'
        )
        if not g_cand.is_relative_to(global_root) or (
            g_cand.parent != global_root
        ):
            raise ValueError(f'Invalid model_id: {model_id!r}')
        ckpt_path, _ = (
            _find_latest_checkpoint(g_cand) if g_cand.is_dir() else (None, 0)
        )
        cfg_file = g_cand / 'config.yml'
        if cfg_file.is_file() and ckpt_path is not None:
            assert_no_symlink_components(cfg_file, label='model config.yml')
            meta = _read_user_model_meta(g_cand)
            glabel = str(
                meta.get('label')
                or meta.get('name')
                or f'Global Model: {clean_id}'
            ).strip()
            return glabel, g_cand

    raise FileNotFoundError(f'Unknown model_id: {model_id}')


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
        if b and b.lower() not in _NA_STRINGS
    ]
    if len(unique) > _MAX_CSV_BASINS:
        raise ValueError(
            f'Multi-basin CSV contains {len(unique)} basins, exceeding '
            f'maximum allowed ({_MAX_CSV_BASINS}).'
        )
    return unique


def _validate_numeric_column(series: pd.Series, col_name: str) -> None:
    str_vals = series.astype(str).str.strip()
    non_empty_mask = ~str_vals.str.lower().isin(_NA_STRINGS)
    non_empty_vals = str_vals.loc[non_empty_mask]
    if non_empty_vals.empty:
        return
    coerced = pd.to_numeric(non_empty_vals, errors='coerce')
    if coerced.isna().any():
        bad_sample = str(non_empty_vals.loc[coerced.isna()].iloc[0])
        raise ValueError(
            f"Column '{col_name}' contains non-numeric value {bad_sample!r}."
        )
    arr = coerced.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        bad_idx = int(np.flatnonzero(~np.isfinite(arr))[0])
        bad_sample = str(non_empty_vals.iloc[bad_idx])
        raise ValueError(
            f"Column '{col_name}' contains non-finite value {bad_sample!r}."
        )
    max_f32 = float(np.finfo(np.float32).max)
    if (np.abs(arr) > max_f32).any():
        bad_idx = int(np.flatnonzero(np.abs(arr) > max_f32)[0])
        bad_sample = str(non_empty_vals.iloc[bad_idx])
        raise ValueError(
            f"Column '{col_name}' value {bad_sample!r} exceeds float32 range."
        )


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
    date_strs = df[date_col].astype(str).str.strip()
    extracted = date_strs.str.extract(_STRICT_ISO_DATE_RE)
    iso_dates = extracted[0]
    time_parts = extracted[1]
    tz_parts = extracted[2]

    if iso_dates.isna().any():
        bad_count = int(iso_dates.isna().sum())
        raise ValueError(
            f"Column '{date_col}' contains {bad_count} unparseable date "
            'row(s). Expected strict ISO dates (YYYY-MM-DD).'
        )

    non_null_tz = tz_parts.dropna()
    if not non_null_tz.empty and (~non_null_tz.isin(_UTC_TZ_TOKENS)).any():
        bad_idx = non_null_tz.loc[~non_null_tz.isin(_UTC_TZ_TOKENS)].index[0]
        bad_tz = str(date_strs.loc[bad_idx])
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
    if raw_dates.isna().any():
        bad_count = int(raw_dates.isna().sum())
        raise ValueError(
            f"Column '{date_col}' contains {bad_count} unparseable date "
            'row(s). Expected strict ISO dates (YYYY-MM-DD).'
        )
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
    def _to_f32(series: pd.Series) -> np.ndarray:
        return pd.to_numeric(series, errors='coerce').to_numpy(dtype=np.float32)

    lead_map: dict[int, np.ndarray] = {}
    if len(data_cols) == 1:
        col = data_cols[0]
        col_str = str(col).strip()
        match = _LEAD_COL_RE.match(col_str)
        if match:
            lead_idx = int(match.group(1))
        elif _LEAD_LIKE_PREFIX_RE.match(col_str):
            raise ValueError(
                f"Invalid lead column name '{col_str}'. Expected 'lead_1' .. "
                "'lead_N' with positive daily lead indices."
            )
        else:
            lead_idx = 1
        lead_map[lead_idx] = _to_f32(df[col])
        return lead_map

    unmatched: list[str] = []
    for col in data_cols:
        col_str = str(col).strip()
        match = _LEAD_COL_RE.match(col_str)
        if not match:
            unmatched.append(col_str)
            continue
        lead_idx = int(match.group(1))
        if lead_idx in lead_map:
            raise ValueError(
                f'Duplicate column for lead_{lead_idx} in uploaded CSV.'
            )
        lead_map[lead_idx] = _to_f32(df[col])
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
        if all(k in candidate_loaded for k in ('precip', 'temp', 'streamflow')):
            cand_start = max(
                candidate_loaded[k][0][0]
                for k in ('precip', 'temp', 'streamflow')
            )
            cand_end = min(
                candidate_loaded[k][0][-1]
                for k in ('precip', 'temp', 'streamflow')
            )
            if cand_start >= cand_end:
                raise ValueError(
                    f'Uploaded CSVs have no overlapping date range '
                    f'(max start {cand_start.date()} >= '
                    f'min end {cand_end.date()}).'
                )

        finite_mask = np.isfinite(matrix[:, 0])
        min_val = float(np.nanmin(matrix[:, 0]))
        max_val = float(np.nanmax(matrix[:, 0]))
        mean_val = float(np.nanmean(matrix[:, 0], dtype=np.float64))
        for stat_name, stat_val in (
            ('min_val', min_val),
            ('max_val', max_val),
            ('mean_val', mean_val),
        ):
            if not math.isfinite(stat_val):
                raise ValueError(
                    f'Uploaded {data_type} CSV produced non-finite '
                    f'{stat_name}: {stat_val}'
                )

        entry_meta: dict[str, object] = {
            'basin_id': safe_basin,
            'filename': filename or f'{key}.csv',
            'uploaded_at': datetime.now(UTC).isoformat(),
            'start_date': str(dates[0].strftime('%Y-%m-%d')),
            'end_date': str(dates[-1].strftime('%Y-%m-%d')),
            'num_days': len(dates),
            'num_valid_days': int(finite_mask.sum()),
            'num_lead_columns': len(parsed_leads),
            'parsed_leads': parsed_leads,
            'units': canonical_units,
            'original_units': units or canonical_units,
            'area_km2': area_km2,
            'min_val': min_val,
            'max_val': max_val,
            'mean_val': mean_val,
        }

        data_root = _basin_data_root(username, safe_basin)
        raw_dir = data_root / 'raw_arrays'
        raw_dir.mkdir(parents=True, exist_ok=True)
        meta_path = data_root / 'upload_meta.json'
        meta: dict[str, object] = (
            json.loads(meta_path.read_text(encoding='utf-8'))
            if meta_path.is_file() and not is_link_or_junction(meta_path)
            else {}
        )
        meta[key] = entry_meta
        meta['basin_id'] = safe_basin
        json.dumps(meta, allow_nan=False)

        npz_path = raw_dir / f'{key}.npz'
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
            username,
            safe_basin,
            uploaded_key=key,
        )
        return entry_meta


def _invalidate_basin_sessions_for_upload(
    username: str,
    basin_id: str,
    *,
    uploaded_key: str,
) -> None:
    """Clear stale sessions for ``basin_id`` under the basin workspace lock."""
    profile_dir = get_profile_manager().get_profile_dir(username)
    ws_basin_dir = profile_dir / 'finetune_workspace' / basin_id
    if not ws_basin_dir.is_dir() or is_link_or_junction(ws_basin_dir):
        return
    safe_ws_basin_dir = assert_no_symlink_components(
        ws_basin_dir, label='finetune_workspace'
    )
    for sess_dir in sorted(safe_ws_basin_dir.iterdir()):
        if not sess_dir.is_dir() or is_link_or_junction(sess_dir):
            continue
        state_path = sess_dir / 'session_state.json'
        saved_mode: str | None = None
        if state_path.is_file() and not is_link_or_junction(state_path):
            with contextlib.suppress(OSError, ValueError, TypeError):
                loaded_state = json.loads(
                    state_path.read_text(encoding='utf-8')
                )
                if isinstance(loaded_state, dict) and loaded_state.get(
                    'forcing_mode'
                ):
                    saved_mode = str(loaded_state['forcing_mode'])
        if uploaded_key in ('precip', 'temp') and saved_mode == 'global_only':
            continue
        run_sub = sess_dir / 'run'
        if run_sub.exists() and not is_link_or_junction(run_sub):
            safe_run_sub = assert_no_symlink_components(
                run_sub, label='finetune session run_dir'
            )
            shutil.rmtree(safe_run_sub, ignore_errors=True)
        if state_path.exists() and not is_link_or_junction(state_path):
            state_path.unlink(missing_ok=True)
        _clear_finetune_run_progress(username, basin_id, sess_dir.name)


def upload_finetune_csv(
    username: str,
    basin_id: str,
    data_type: str,
    csv_content: str,
    **options: object,
) -> dict[str, object]:
    """Parse and store per-basin local CSV data (precip, temp, streamflow)."""
    allowed_opts = {'filename', 'units', 'area_km2', 'target_lead_time'}
    unknown_opts = set(options) - allowed_opts
    if unknown_opts:
        raise TypeError(
            f'Unexpected keyword argument(s): {sorted(unknown_opts)}'
        )

    filename = str(options.get('filename') or '')
    raw_units = options.get('units')
    units = str(raw_units) if raw_units is not None else None
    raw_area = options.get('area_km2')
    raw_lead = options.get('target_lead_time', 7)
    target_lead_time = _validate_positive_int(
        raw_lead, 'target_lead_time', min_val=1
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
        basin_series = raw_df[basin_col].astype(str).str.strip()
        grouped = {
            b_id: raw_df.loc[basin_series == b_id] for b_id in target_basins
        }
        results_by_basin: dict[str, dict[str, object]] = {}
        for b_id in target_basins:
            b_area = (
                _validate_finite_float(
                    raw_area, 'area_km2', strictly_positive=True
                )
                if (raw_area is not None and b_id == basin_id)
                else _resolve_basin_area_km2(username, b_id)
            )
            results_by_basin[b_id] = _save_single_basin_finetune_df(
                username,
                b_id,
                data_type,
                dtype_clean,
                grouped[b_id],
                date_col=date_col,
                basin_col=basin_col,
                filename=filename,
                units=units,
                area_km2=b_area,
                target_lead_time=target_lead_time,
            )
        primary_b = (
            basin_id if basin_id in results_by_basin else target_basins[0]
        )
        primary_meta = dict(results_by_basin[primary_b])
        primary_meta['basins_uploaded'] = target_basins
        return primary_meta

    if basin_col is not None and len(csv_basins) == 1:
        csv_basin = csv_basins[0]
        if csv_basin != basin_id:
            if csv_basin in clipped_ids:
                basin_id = csv_basin
                raw_area = None
            else:
                raise ValueError(
                    f"CSV basin '{csv_basin}' does not match target basin "
                    f"'{basin_id}' and is not among the user's clipped "
                    'watersheds.'
                )
        basin_series = raw_df[basin_col].astype(str).str.strip()
        single_df = raw_df.loc[basin_series == basin_id]
    else:
        single_df = raw_df

    area_km2 = (
        _validate_finite_float(raw_area, 'area_km2', strictly_positive=True)
        if raw_area is not None
        else _resolve_basin_area_km2(username, basin_id)
    )
    entry_meta = _save_single_basin_finetune_df(
        username,
        basin_id,
        data_type,
        dtype_clean,
        single_df,
        date_col=date_col,
        basin_col=basin_col,
        filename=filename,
        units=units,
        area_km2=area_km2,
        target_lead_time=target_lead_time,
    )
    entry_meta['basins_uploaded'] = [basin_id]
    return entry_meta


def clear_finetune_data(username: str, basin_id: str) -> dict[str, object]:
    """Delete uploaded local CSVs and fine-tuning sessions for ``basin_id``."""
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    with _workspace_lock(username, safe_basin):
        data_root = assert_no_symlink_components(
            _basin_data_root(username, safe_basin), label='finetune_data'
        )
        if data_root.exists():
            shutil.rmtree(data_root)
        profile_dir = get_profile_manager().get_profile_dir(username)
        ws_dir = assert_no_symlink_components(
            profile_dir / 'finetune_workspace' / safe_basin,
            label='finetune_workspace',
        )
        if ws_dir.exists():
            shutil.rmtree(ws_dir)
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


def _read_zarr_basin_lead_matrix(
    zpath: Path,
    basin_id: str,
    var_name: str,
    target_lead_time: int,
) -> tuple[pd.DatetimeIndex, np.ndarray] | None:
    if not is_zarr_dir(zpath) or is_link_or_junction(zpath):
        return None
    with validate_and_open_zarr(zpath) as ds:
        if 'date' not in ds.coords or var_name not in ds.data_vars:
            return None
        basin_coord, b_idx = _find_basin_index(ds, basin_id)
        if basin_coord is None or b_idx is None:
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


def _profile_dynamics_dirs(username: str) -> tuple[Path, ...]:
    pm = get_profile_manager()
    raw_dirs = (
        pm.get_realtime_dir(username) / 'dynamics',
        pm.get_realtime_dynamics_dir(username),
        pm.get_dynamics_dir(username),
    )
    seen: set[Path] = set()
    unique: list[Path] = []
    for d in raw_dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return tuple(unique)


def _extract_realtime_forcing_matrix(
    username: str,
    basin_id: str,
    candidates: Sequence[tuple[str, str]],
    target_lead_time: int = 7,
) -> tuple[pd.DatetimeIndex, np.ndarray, str] | None:
    for base_dir in _profile_dynamics_dirs(username):
        if not base_dir.is_dir():
            continue
        for prod_name, var_name in candidates:
            zpath = base_dir / prod_name / 'timeseries.zarr'
            res = _read_zarr_basin_lead_matrix(
                zpath, basin_id, var_name, target_lead_time
            )
            if res is not None:
                return res[0], res[1], prod_name
    return None


def _attach_overlapping_realtime_forcing(
    loaded: dict[str, tuple[pd.DatetimeIndex, np.ndarray]],
    username: str,
    basin_id: str,
    target_lead_time: int,
    *,
    precomputed_rt: tuple[
        tuple[pd.DatetimeIndex, np.ndarray, str] | None,
        tuple[pd.DatetimeIndex, np.ndarray, str] | None,
    ]
    | None = None,
) -> None:
    if 'streamflow' not in loaded:
        return
    sf_dates = loaded['streamflow'][0]
    sf_start, sf_end = sf_dates[0], sf_dates[-1]
    precomputed_map = (
        {'precip': precomputed_rt[0], 'temp': precomputed_rt[1]}
        if precomputed_rt is not None
        else None
    )
    for key, candidates in (
        ('precip', _REALTIME_PRECIP_CANDIDATES),
        ('temp', _REALTIME_TEMP_CANDIDATES),
    ):
        if key in loaded:
            continue
        rt = (
            precomputed_map[key]
            if precomputed_map is not None
            else _extract_realtime_forcing_matrix(
                username,
                basin_id,
                candidates,
                target_lead_time=target_lead_time,
            )
        )
        if rt is not None and max(sf_start, rt[0][0]) < min(sf_end, rt[0][-1]):
            loaded[key] = (rt[0], rt[1])


def _load_raw_uploaded_arrays(
    username: str,
    basin_id: str,
) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray]]:
    raw_dir = _basin_data_root(username, basin_id) / 'raw_arrays'
    loaded: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] = {}
    if not raw_dir.is_dir():
        return loaded
    for key in ('precip', 'temp', 'streamflow'):
        p = raw_dir / f'{key}.npz'
        if p.is_file() and not is_link_or_junction(p):
            with np.load(p, allow_pickle=False) as archive:
                dates = pd.to_datetime(archive['dates'], format='%Y-%m-%d')
                matrix = archive['matrix'].astype(np.float32)
                loaded[key] = (pd.DatetimeIndex(dates), matrix)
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


def _load_uploaded_arrays(
    username: str,
    basin_id: str,
    *,
    target_lead_time: int = 7,
    forcing_mode: str | None = None,
    preloaded: tuple[
        dict[str, tuple[pd.DatetimeIndex, np.ndarray]] | None,
        tuple[
            tuple[pd.DatetimeIndex, np.ndarray, str] | None,
            tuple[pd.DatetimeIndex, np.ndarray, str] | None,
        ]
        | None,
    ]
    | None = None,
) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray]]:
    raw_uploaded, precomputed_rt = (
        preloaded if preloaded is not None else (None, None)
    )
    raw = (
        dict(raw_uploaded)
        if raw_uploaded is not None
        else _load_raw_uploaded_arrays(username, basin_id)
    )
    mode_clean = (forcing_mode or '').strip().lower()
    if mode_clean == 'local_only':
        return raw
    if mode_clean == 'global_only':
        loaded: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] = {}
        if 'streamflow' in raw:
            loaded['streamflow'] = raw['streamflow']
        _attach_overlapping_realtime_forcing(
            loaded,
            username,
            basin_id,
            target_lead_time,
            precomputed_rt=precomputed_rt,
        )
        return loaded
    loaded = dict(raw)
    _attach_overlapping_realtime_forcing(
        loaded,
        username,
        basin_id,
        target_lead_time,
        precomputed_rt=precomputed_rt,
    )
    return loaded


def _rebuild_local_zarr_stores(
    username: str,
    basin_id: str,
    *,
    target_lead_time: int = 7,
    forcing_mode: str | None = None,
    preloaded: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] | None = None,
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
    if not all(k in loaded for k in ('precip', 'temp', 'streamflow')):
        return None

    start_date = max(loaded[k][0][0] for k in ('precip', 'temp', 'streamflow'))
    end_date = min(loaded[k][0][-1] for k in ('precip', 'temp', 'streamflow'))
    if start_date >= end_date:
        raise ValueError(
            f'Uploaded CSVs have no overlapping date range '
            f'(max start {start_date.date()} >= min end {end_date.date()}).'
        )

    common_dates = pd.date_range(start_date, end_date, freq='D')
    num_dates = len(common_dates)

    def _align(key: str) -> np.ndarray:
        dates, mat = loaded[key]
        cols = min(mat.shape[1], target_lead_time)
        out = np.full((num_dates, target_lead_time), np.nan, dtype=np.float32)
        idx = dates.get_indexer(common_dates)
        valid = idx >= 0
        out[valid, :cols] = mat[idx[valid], :cols]
        return out

    precip_mat = _align('precip')
    temp_mat = _align('temp')
    sf_dates, sf_mat = loaded['streamflow']
    sf_idx = sf_dates.get_indexer(common_dates)
    sf_series = np.full(num_dates, np.nan, dtype=np.float32)
    valid_sf = sf_idx >= 0
    sf_series[valid_sf] = sf_mat[sf_idx[valid_sf], 0]

    data_root = _basin_data_root(username, basin_id)
    zarr_root = data_root / 'zarr_store'
    local_dyn_dir = zarr_root / 'local_dyn' / 'LOCAL_FORCING'
    local_dyn_dir.mkdir(parents=True, exist_ok=True)

    lead_coords = pd.timedelta_range(
        start='1D', periods=target_lead_time, freq='D'
    )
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
            'lead_time': lead_coords,
        },
    )
    _write_zarr_v2_clean(
        forcing_ds,
        local_dyn_dir / 'timeseries.zarr',
        chunk_spec={'basin': 1, 'date': 365, 'lead_time': target_lead_time},
    )

    sf_zarr_path = zarr_root / 'streamflow.zarr'
    sf_ds = xr.Dataset(
        {
            'streamflow': (
                ('basin', 'date'),
                sf_series[np.newaxis, :],
            )
        },
        coords={'basin': basin_coord, 'date': common_dates},
    )
    _write_zarr_v2_clean(
        sf_ds,
        sf_zarr_path,
        chunk_spec={'basin': 1, 'date': 365},
    )

    _atomic_write_text(zarr_root / 'basin.txt', f'{basin_id}\n')
    return {
        'start_date': common_dates[0].strftime('%Y-%m-%d'),
        'end_date': common_dates[-1].strftime('%Y-%m-%d'),
        'num_days': num_dates,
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
        arr = np.asarray(sub[var_name].values)
        if arr.size != 1 or not (
            np.issubdtype(arr.dtype, np.number)
            and not np.issubdtype(arr.dtype, np.bool_)
        ):
            continue
        val = float(arr.item())
        if math.isfinite(val):
            out[str(var_name)] = val
    return out


def _read_statics_csv_for_basin(
    csv_path: Path, basin_id: str
) -> dict[str, float]:
    if (
        not csv_path.is_file()
        or is_link_or_junction(csv_path)
        or csv_path.stat().st_size == 0
    ):
        return {}
    df_csv = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    id_col = next(
        (
            c
            for c in ('gauge_id', 'basin_id', 'catchment_id', 'basin', 'id')
            if c in df_csv.columns
        ),
        None,
    )
    if id_col is None:
        return {}
    matches = df_csv[df_csv[id_col].astype(str).str.strip() == basin_id]
    if matches.empty:
        return {}
    row = matches.iloc[-1]
    out: dict[str, float] = {}
    for col in df_csv.columns:
        if col == id_col:
            continue
        raw_val = str(row[col]).strip()
        if not raw_val or raw_val.lower() in _NA_STRINGS:
            continue
        val_num = pd.to_numeric(raw_val, errors='coerce')
        if pd.notna(val_num):
            fval = float(val_num)
            if math.isfinite(fval):
                out[str(col)] = fval
    return out


def _load_profile_static_attributes_for_basin(
    username: str, basin_id: str
) -> dict[str, float]:
    """Load real static attributes for ``basin_id`` from the user profile."""
    pm = get_profile_manager()
    found = _read_statics_zarr_for_basin(
        pm.get_statics_zarr_path(username), basin_id
    )
    for csv_dir in (
        pm.get_caravan_attributes_dir(username),
        pm.get_attributes_dir(username),
    ):
        if csv_dir.is_dir():
            for csv_path in sorted(csv_dir.glob('*.csv')):
                found.update(_read_statics_csv_for_basin(csv_path, basin_id))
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
    clean_id = _CATCHMENT_ID_PREFIX_RE.sub('', str(basin_id or '').strip())
    return clean_id or str(basin_id)


def _extract_polygon_area_km2(props: dict[str, object]) -> float | None:
    try:
        return validate_positive_area_km2(props)
    except ValueError:
        pass
    for key in ('AREA', 'upstream_area_km2'):
        val = props.get(key)
        if val is not None:
            try:
                return validate_positive_area_km2({'area_km2': val})
            except ValueError:
                pass
    reach_attrs = props.get('reach_attributes')
    if isinstance(reach_attrs, dict):
        r_area = reach_attrs.get('upstream_area_km2')
        if r_area is not None:
            try:
                return validate_positive_area_km2({'area_km2': r_area})
            except ValueError:
                pass
    return None


def list_user_clipped_basins(username: str) -> list[dict[str, object]]:
    """Return clipped/delineated watersheds in the user's account."""
    pm = get_profile_manager()
    features = pm.load_watersheds(username)
    basins: list[dict[str, object]] = []
    seen: set[str] = set()
    for feat in features:
        if not isinstance(feat, dict):
            continue
        raw_props = feat.get('properties')
        props = raw_props if isinstance(raw_props, dict) else {}
        cid = str(props.get('catchment_id') or feat.get('id') or '').strip()
        if not cid or cid in seen:
            continue
        seen.add(cid)
        area_km2 = _extract_polygon_area_km2(props)
        if area_km2 is None:
            static_attrs = _load_profile_static_attributes_for_basin(
                username, cid
            )
            stat_area = static_attrs.get('area')
            if (
                stat_area is not None
                and math.isfinite(stat_area)
                and stat_area > 0.0
            ):
                area_km2 = float(stat_area)
        clean_name = clean_basin_display_name(
            props.get('name'),
            props.get('reach_attributes'),
            cid,
        )
        basins.append(
            {
                'basin_id': cid,
                'name': clean_name,
                'area_km2': area_km2,
                'source': str(props.get('source') or 'delineated'),
            }
        )
    return basins


def _resolve_basin_area_km2(username: str, basin_id: str) -> float | None:
    """Resolve drainage area in km² from clipped polygons or static attrs."""
    clean_id = (basin_id or '').strip()
    if not clean_id:
        return None
    for b in list_user_clipped_basins(username):
        if b['basin_id'] == clean_id and isinstance(
            b.get('area_km2'), (int, float)
        ):
            return float(b['area_km2'])
    static_attrs = _load_profile_static_attributes_for_basin(username, clean_id)
    stat_area = static_attrs.get('area')
    if stat_area is not None and math.isfinite(stat_area) and stat_area > 0.0:
        return float(stat_area)
    return None


def _read_profile_product_band(
    username: str,
    prod_upper: str,
    basin_id: str,
    var_name: str,
    target_lead_time: int,
) -> tuple[pd.DatetimeIndex, np.ndarray] | None:
    aliases = _PRODUCT_DIR_ALIASES.get(prod_upper, (prod_upper,))
    for base_dir in _profile_dynamics_dirs(username):
        if not base_dir.is_dir():
            continue
        for folder_name in aliases:
            zpath = base_dir / folder_name / 'timeseries.zarr'
            res = _read_zarr_basin_lead_matrix(
                zpath, basin_id, var_name, target_lead_time
            )
            if res is not None:
                return res
    return None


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
    lead_time = len(lead_coords)
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for var_name in bands:
        band_res = (
            _read_profile_product_band(
                username,
                prod_upper,
                basin_id,
                var_name,
                lead_time if is_forecast else 1,
            )
            if use_global_data
            else None
        )
        if is_forecast:
            arr_3d = np.full(
                (1, len(dates), lead_time), np.nan, dtype=np.float32
            )
            if band_res is not None:
                src_dates, src_mat = band_res
                idx = src_dates.get_indexer(dates)
                valid = idx >= 0
                cols = min(src_mat.shape[1], lead_time)
                arr_3d[0, valid, :cols] = src_mat[idx[valid], :cols]
            data_vars[var_name] = (('basin', 'date', 'lead_time'), arr_3d)
        else:
            arr_2d = np.full((1, len(dates)), np.nan, dtype=np.float32)
            if band_res is not None:
                src_dates, src_mat = band_res
                idx = src_dates.get_indexer(dates)
                valid = idx >= 0
                arr_2d[0, valid] = src_mat[idx[valid], 0]
            data_vars[var_name] = (('basin', 'date'), arr_2d)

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
    hindcast_in = (
        base_cfg.hindcast_inputs
        if isinstance(base_cfg.hindcast_inputs, dict)
        else {}
    )
    forecast_in = (
        base_cfg.forecast_inputs
        if isinstance(base_cfg.forecast_inputs, dict)
        else {}
    )
    return _has_any_valid_group(
        global_dyn_dir, hindcast_in
    ) and _has_any_valid_group(global_dyn_dir, forecast_in)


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

    hindcast_in = (
        base_cfg.hindcast_inputs
        if isinstance(base_cfg.hindcast_inputs, dict)
        else {}
    )
    forecast_in = (
        base_cfg.forecast_inputs
        if isinstance(base_cfg.forecast_inputs, dict)
        else {}
    )
    all_products = (set(hindcast_in) | set(forecast_in)) - {'local_forcing'}

    for prod in sorted(all_products):
        prod_upper = prod.upper()
        pdir = global_dyn_dir / prod_upper / 'timeseries.zarr'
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
        _write_zarr_v2_clean(ds, pdir, chunk_spec=chunk_spec)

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

    static_vars: dict[str, tuple[tuple[str], np.ndarray]] = {
        attr_name: (
            ('basin',),
            np.array([basin_attrs[attr_name]], dtype=np.float32),
        )
        for attr_name in required_attrs
    }
    attr_ds = xr.Dataset(
        static_vars,
        coords={'basin': np.array([basin_id], dtype=object)},
    )
    _write_zarr_v2_clean(attr_ds, attr_path, chunk_spec={'basin': 1})
    return global_dyn_dir, attr_path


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
    min_required = min_seq + lead_val + target_horizon + (_MIN_SAMPLE_DAYS - 2)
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
        'record_start_date': dates[0].strftime('%Y-%m-%d'),
        'record_end_date': dates[-1].strftime('%Y-%m-%d'),
        'train_start_date': dates[first_sample_idx].strftime('%Y-%m-%d'),
        'train_end_date': dates[split_sample_idx].strftime('%Y-%m-%d'),
        'validation_start_date': dates[val_start_idx].strftime('%Y-%m-%d'),
        'validation_end_date': dates[last_sample_idx].strftime('%Y-%m-%d'),
        'split_date': dates[split_sample_idx].strftime('%Y-%m-%d'),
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
        'nse': (
            round(nse, 4) if nse is not None and math.isfinite(nse) else None
        ),
        'kge': (
            round(kge, 4) if kge is not None and math.isfinite(kge) else None
        ),
        'rmse': round(rmse, 4) if math.isfinite(rmse) else None,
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
        grp_mod = getattr(target_model, grp, None)
        if (
            isinstance(grp_mod, torch.nn.ModuleDict)
            and isinstance(subspec, list)
            and 'local_forcing' in subspec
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


def _unfreeze_module_dict(
    module: torch.nn.ModuleDict,
    module_name: str,
    subspec: object,
) -> list[str]:
    if isinstance(subspec, bool):
        if not subspec:
            return []
        keys_to_unfreeze = list(module.keys())
    elif isinstance(subspec, str):
        keys_to_unfreeze = [subspec]
    elif isinstance(subspec, list) and all(isinstance(k, str) for k in subspec):
        keys_to_unfreeze = [str(k) for k in subspec]
    else:
        raise ValueError(
            f'Invalid value {subspec!r} for ModuleDict {module_name!r} in '
            "'finetune_modules'; expected bool, str, or list[str]."
        )

    unfrozen: list[str] = []
    for sub_key in keys_to_unfreeze:
        if sub_key not in module:
            raise KeyError(
                f"Submodule '{sub_key}' not found in '{module_name}'. "
                f'Available keys: {list(module.keys())}'
            )
        for p in module[sub_key].parameters():
            p.requires_grad = True
        unfrozen.append(f'{module_name}.{sub_key}')
    return unfrozen


def _validate_newly_init_unfrozen(target_model: torch.nn.Module) -> None:
    if not isinstance(target_model, BaseModel):
        return
    for grp, prod in sorted(target_model.newly_initialized_embeddings):
        group_obj = getattr(target_model, grp, None)
        if (
            isinstance(group_obj, torch.nn.ModuleDict)
            and prod in group_obj
            and not any(p.requires_grad for p in group_obj[prod].parameters())
        ):
            raise ValueError(
                f"Newly initialized embedding '{grp}.{prod}' must be "
                "unfrozen in 'finetune_modules'."
            )


def _apply_freeze_spec(
    model: torch.nn.Module, finetune_modules: dict[str, object]
) -> list[str]:
    """Freeze all parameters except those enabled in ``finetune_modules``."""
    target_model = getattr(model, '_orig_mod', model)
    allowed_parts = set(getattr(target_model, 'module_parts', []))
    for param in target_model.parameters():
        param.requires_grad = False

    unfrozen: list[str] = []
    for module_name, subspec in finetune_modules.items():
        if module_name not in allowed_parts:
            raise KeyError(
                f"Unknown finetune module '{module_name}'. "
                f'Available module_parts: {sorted(allowed_parts)}'
            )
        module = getattr(target_model, module_name)
        if isinstance(module, torch.nn.ModuleDict):
            unfrozen.extend(_unfreeze_module_dict(module, module_name, subspec))
        else:
            if not isinstance(subspec, bool):
                raise TypeError(
                    f'Invalid value {subspec!r} for non-ModuleDict module '
                    f"'{module_name}'; expected bool."
                )
            if subspec:
                for p in module.parameters():
                    p.requires_grad = True
                unfrozen.append(module_name)

    _validate_newly_init_unfrozen(target_model)
    if not any(p.requires_grad for p in target_model.parameters()):
        raise ValueError(
            'At least one model component must be unfrozen for fine-tuning.'
        )
    return unfrozen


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
    loader = MultimetDataLoader(
        dataset,
        lazy_load=False,
        logging_level=logging.INFO,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=dataset.collate_fn,
    )

    sf_var = ctx.scaler.scaler['streamflow']
    sf_center = float(sf_var.sel(parameter='center').values)
    sf_scale = float(sf_var.sel(parameter='scale').values)

    losses: list[float] = []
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
            if torch.isfinite(loss_val):
                losses.append(float(loss_val.item()))
            point_pred = model.point_prediction(output)
            forecast_slice = point_pred[:, -lead_time:, 0]
            unscaled = (
                forecast_slice.detach().cpu().numpy() * sf_scale + sf_center
            )
            if ctx.clip_targets_to_zero:
                unscaled = np.clip(unscaled, a_min=0.0, a_max=None)
            batch_dates = np.asarray(xs_raw['date'])
            for row_idx in range(unscaled.shape[0]):
                issue_date = pd.Timestamp(batch_dates[row_idx, -lead_time])
                last_date = pd.Timestamp(batch_dates[row_idx, -1])
                pos1 = date_to_pos.get(issue_date)
                if pos1 is not None and np.isfinite(unscaled[row_idx, 0]):
                    sim_lead1[pos1] = round(float(unscaled[row_idx, 0]), 4)
                pos_last = date_to_pos.get(last_date)
                if pos_last is not None and np.isfinite(unscaled[row_idx, -1]):
                    sim_lead_last[pos_last] = round(
                        float(unscaled[row_idx, -1]), 4
                    )

    mean_loss = float(np.mean(losses)) if losses else float('nan')
    return mean_loss, sim_lead1, sim_lead_last


def _populate_realtime_upload_meta(
    loaded: dict[str, tuple[pd.DatetimeIndex, np.ndarray]],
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
                'start_date': d_idx[0].strftime('%Y-%m-%d'),
                'end_date': d_idx[-1].strftime('%Y-%m-%d'),
                'num_days': len(d_idx),
                'num_valid_days': int(np.isfinite(mat[:, 0]).sum()),
                'num_lead_columns': int(mat.shape[1]),
                'units': unit_str,
            }


def _align_lead1_series(
    pair: tuple[pd.DatetimeIndex, np.ndarray] | None,
    common_dates: pd.DatetimeIndex,
) -> list[float | None] | None:
    if pair is None:
        return None
    d_idx, mat = pair
    indexer = d_idx.get_indexer(common_dates)
    return [
        round(float(mat[pos, 0]), 4)
        if pos >= 0 and np.isfinite(mat[pos, 0])
        else None
        for pos in indexer
    ]


def _product_has_basin_in_zarr(
    username: str, basin_id: str, prod_upper: str
) -> bool:
    aliases = _PRODUCT_DIR_ALIASES.get(prod_upper, (prod_upper,))
    for base_dir in _profile_dynamics_dirs(username):
        if not base_dir.is_dir():
            continue
        for folder_name in aliases:
            zpath = base_dir / folder_name / 'timeseries.zarr'
            if not is_zarr_dir(zpath) or is_link_or_junction(zpath):
                continue
            with validate_and_open_zarr(zpath) as ds:
                _, b_idx = _find_basin_index(ds, basin_id)
                if b_idx is not None:
                    return True
    return False


def _scan_single_product_spec(
    username: str,
    basin_id: str,
    spec: Mapping[str, object],
    model_prods_lower: set[str],
    target_lead_time: int,
) -> tuple[
    dict[str, object],
    dict[str, object] | None,
    tuple[str, ...],
    tuple[pd.DatetimeIndex, np.ndarray, str] | None,
    tuple[pd.DatetimeIndex, np.ndarray, str] | None,
]:
    prod_code = str(spec['product'])
    label = str(spec['label'])
    role = str(spec['role'])
    m_keys = spec['model_keys']
    folders = spec['folders']
    p_vars = spec['precip_vars']
    t_vars = spec['temp_vars']
    if not (
        isinstance(m_keys, tuple)
        and isinstance(folders, tuple)
        and isinstance(p_vars, tuple)
        and isinstance(t_vars, tuple)
    ):
        raise TypeError(f'Invalid product spec tuple fields for {prod_code!r}.')

    p_cands = [(str(f), str(v)) for f in folders for v in p_vars]
    t_cands = [(str(f), str(v)) for f in folders for v in t_vars]
    p_res = (
        _extract_realtime_forcing_matrix(
            username, basin_id, p_cands, target_lead_time=target_lead_time
        )
        if p_cands
        else None
    )
    t_res = (
        _extract_realtime_forcing_matrix(
            username, basin_id, t_cands, target_lead_time=target_lead_time
        )
        if t_cands
        else None
    )
    available = p_res is not None or t_res is not None
    extracted: dict[str, object] | None = None
    if available:
        d_list = [r[0] for r in (p_res, t_res) if r is not None]
        p_start = min(d[0] for d in d_list)
        p_end = max(d[-1] for d in d_list)
        p_days = max(0, int((p_end - p_start).days) + 1)
        start_str: str | None = p_start.strftime('%Y-%m-%d')
        end_str: str | None = p_end.strftime('%Y-%m-%d')
        extracted = {
            'product': prod_code,
            'label': label,
            'role': role,
            'precip': (p_res[0], p_res[1]) if p_res is not None else None,
            'temp': (t_res[0], t_res[1]) if t_res is not None else None,
        }
    else:
        p_days = 0
        start_str = None
        end_str = None

    detail: dict[str, object] = {
        'product': prod_code,
        'label': label,
        'role': role,
        'required_by_model': any(str(k) in model_prods_lower for k in m_keys),
        'available': available,
        'has_precip': p_res is not None,
        'has_temp': t_res is not None,
        'start_date': start_str,
        'end_date': end_str,
        'num_days': p_days,
    }
    return detail, extracted, tuple(str(f) for f in folders), p_res, t_res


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
    tuple[pd.DatetimeIndex, np.ndarray, str] | None,
    tuple[pd.DatetimeIndex, np.ndarray, str] | None,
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
    by_folder_precip: dict[str, tuple[pd.DatetimeIndex, np.ndarray, str]] = {}
    by_folder_temp: dict[str, tuple[pd.DatetimeIndex, np.ndarray, str]] = {}

    for spec in _FINETUNE_INPUT_PRODUCT_SPECS:
        detail, extracted, folders, p_res, t_res = _scan_single_product_spec(
            username, basin_id, spec, model_prods_lower, target_lead_time
        )
        product_details.append(detail)
        if extracted is not None:
            extracted_products[str(spec['product'])] = extracted
            m_keys = spec['model_keys']
            if isinstance(m_keys, tuple):
                found_keys_lower.update(str(k).lower() for k in m_keys)
            if p_res is not None:
                for f in folders:
                    by_folder_precip[f] = p_res
            if t_res is not None:
                for f in folders:
                    by_folder_temp[f] = t_res

    rt_precip = next(
        (
            by_folder_precip[folder]
            for folder, _ in _REALTIME_PRECIP_CANDIDATES
            if folder in by_folder_precip
        ),
        None,
    )
    rt_temp = next(
        (
            by_folder_temp[folder]
            for folder, _ in _REALTIME_TEMP_CANDIDATES
            if folder in by_folder_temp
        ),
        None,
    )

    products_found: list[str] = []
    products_missing: list[str] = []
    for prod in model_prods:
        prod_str = str(prod)
        if prod_str.lower() in found_keys_lower or _product_has_basin_in_zarr(
            username, basin_id, prod_str.upper()
        ):
            products_found.append(prod_str)
        else:
            products_missing.append(prod_str)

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
    raw_uploaded: dict[str, tuple[pd.DatetimeIndex, np.ndarray]],
) -> tuple[
    dict[str, object],
    tuple[pd.DatetimeIndex, np.ndarray, str] | None,
    tuple[pd.DatetimeIndex, np.ndarray, str] | None,
    dict[str, dict[str, object]],
]:
    lead_val = int(str(selected_model['lead_time']))
    pred_last_val = int(str(selected_model['predict_last_n']))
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
    if archive_exists and rt_precip is not None and rt_temp is not None:
        g_start = max(rt_precip[0][0], rt_temp[0][0])
        g_end = min(rt_precip[0][-1], rt_temp[0][-1])
        g_days = max(0, int((g_end - g_start).days) + 1)
        g_start_str: str | None = g_start.strftime('%Y-%m-%d')
        g_end_str: str | None = g_end.strftime('%Y-%m-%d')
    else:
        g_start = pd.Timestamp.min
        g_end = pd.Timestamp.min
        g_days = 0
        g_start_str = None
        g_end_str = None

    target_horizon = max(lead_val, pred_last_val)
    min_seq = max(_MIN_SEQ_LENGTH, target_horizon)
    min_req_days = min_seq + lead_val + target_horizon + (_MIN_SAMPLE_DAYS - 2)
    today_utc = pd.Timestamp.now('UTC').tz_localize(None).floor('D')

    if 'streamflow' in raw_uploaded:
        sf_dates = raw_uploaded['streamflow'][0]
        sf_start, sf_end = sf_dates[0], sf_dates[-1]
        sf_days = len(sf_dates)
        sf_start_str: str | None = sf_start.strftime('%Y-%m-%d')
        sf_end_str: str | None = sf_end.strftime('%Y-%m-%d')
        ov_start = max(sf_start, g_start)
        ov_end = min(sf_end, g_end)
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
        recommended_lookback_days = min(
            _MAX_RECOMMENDED_LOOKBACK_DAYS,
            max(365, int((today_utc - sf_start).days) + 14),
        )
    else:
        sf_start_str = None
        sf_end_str = None
        sf_days = 0
        overlap_days = g_days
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


def _build_input_products_payload(
    common_dates: pd.DatetimeIndex,
    extracted_products: dict[str, dict[str, object]] | None,
    raw_local_precip: tuple[pd.DatetimeIndex, np.ndarray] | None,
    raw_local_temp: tuple[pd.DatetimeIndex, np.ndarray] | None,
) -> dict[str, dict[str, object]]:
    input_products: dict[str, dict[str, object]] = {}
    for prod_code, pdata in (extracted_products or {}).items():
        p_pair = pdata.get('precip')
        t_pair = pdata.get('temp')
        p_aligned = (
            _align_lead1_series(p_pair, common_dates)
            if isinstance(p_pair, tuple)
            else None
        )
        t_aligned = (
            _align_lead1_series(t_pair, common_dates)
            if isinstance(t_pair, tuple)
            else None
        )
        has_p = p_aligned is not None and any(x is not None for x in p_aligned)
        has_t = t_aligned is not None and any(x is not None for x in t_aligned)
        input_products[prod_code] = {
            'product': prod_code,
            'label': str(pdata.get('label', prod_code)),
            'role': str(pdata.get('role', 'forecast')),
            'has_precip': has_p,
            'has_temp': has_t,
            'precip': p_aligned if p_aligned is not None else [],
            'temp': t_aligned if t_aligned is not None else [],
        }

    p_loc = _align_lead1_series(raw_local_precip, common_dates)
    t_loc = _align_lead1_series(raw_local_temp, common_dates)
    has_p_loc = p_loc is not None and any(x is not None for x in p_loc)
    has_t_loc = t_loc is not None and any(x is not None for x in t_loc)
    if has_p_loc or has_t_loc:
        input_products['LOCAL_CSV'] = {
            'product': 'LOCAL_CSV',
            'label': 'LOCAL CSV',
            'role': 'hindcast',
            'has_precip': has_p_loc,
            'has_temp': has_t_loc,
            'precip': p_loc if p_loc is not None else [],
            'temp': t_loc if t_loc is not None else [],
        }
    return input_products


def _build_workspace_timeseries_and_partition(
    loaded: dict[str, tuple[pd.DatetimeIndex, np.ndarray]],
    selected_model: dict[str, object],
    *,
    data_ready: bool,
    active_split: float,
    extra_precip: tuple[
        tuple[pd.DatetimeIndex, np.ndarray] | None,
        tuple[pd.DatetimeIndex, np.ndarray, str] | None,
        tuple[pd.DatetimeIndex, np.ndarray] | None,
        dict[str, dict[str, object]] | None,
    ]
    | None = None,
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    if not loaded:
        return None, None
    seq_len_val = int(str(selected_model['seq_length']))
    lead_val = int(str(selected_model['lead_time']))
    pred_last_val = int(str(selected_model['predict_last_n']))
    active_keys = (
        ('precip', 'temp', 'streamflow')
        if data_ready
        else tuple(k for k in ('precip', 'temp', 'streamflow') if k in loaded)
    )
    start_d = max(loaded[k][0][0] for k in active_keys)
    end_d = min(loaded[k][0][-1] for k in active_keys)
    if start_d > end_d:
        return None, None

    common_dates = pd.date_range(start_d, end_d, freq='D')

    def _extract_lead1(key: str) -> list[float | None]:
        res = _align_lead1_series(loaded.get(key), common_dates)
        return res if res is not None else [None] * len(common_dates)

    try:
        partition_info: dict[str, object] | None = compute_partition_dates(
            common_dates,
            base_seq_length=seq_len_val,
            lead_time=lead_val,
            split_ratio=active_split,
            predict_last_n=pred_last_val,
        )
    except ValueError:
        partition_info = None

    (
        raw_local_precip,
        rt_precip,
        raw_local_temp,
        extracted_products,
    ) = extra_precip if extra_precip is not None else (None, None, None, None)
    precip_local = _align_lead1_series(raw_local_precip, common_dates)
    precip_global = (
        _align_lead1_series((rt_precip[0], rt_precip[1]), common_dates)
        if rt_precip is not None
        else None
    )
    input_products = _build_input_products_payload(
        common_dates,
        extracted_products,
        raw_local_precip,
        raw_local_temp,
    )

    timeseries_payload: dict[str, object] = {
        'dates': [d.strftime('%Y-%m-%d') for d in common_dates],
        'precip': _extract_lead1('precip'),
        'precip_local': precip_local if precip_local is not None else [],
        'precip_global': precip_global if precip_global is not None else [],
        'precip_global_product': (
            rt_precip[2] if rt_precip is not None else None
        ),
        'temp': _extract_lead1('temp'),
        'input_products': input_products,
        'streamflow_obs': _extract_lead1('streamflow'),
    }
    return timeseries_payload, partition_info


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
    meta_path = _basin_data_root(username, basin_id) / 'upload_meta.json'
    upload_meta: dict[str, object] = (
        json.loads(meta_path.read_text(encoding='utf-8'))
        if meta_path.is_file()
        else {}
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
        base_ckpt, _ = _find_latest_checkpoint(base_run_dir)
        if base_ckpt is not None:
            ckpt_mtime = base_ckpt.stat().st_mtime_ns
        cfg_file = base_run_dir / 'config.yml'
        if cfg_file.is_file():
            cfg_mtime = cfg_file.stat().st_mtime_ns
            if not eff_loss:
                base_cfg = Config(cfg_file, dev_mode=True)
                eff_loss = _resolve_and_validate_loss(None, base_cfg)

    pm = get_profile_manager()
    dyn_sigs: list[str] = []
    for base_dir in _profile_dynamics_dirs(username):
        if base_dir.is_dir() and not is_link_or_junction(base_dir):
            for child in sorted(base_dir.iterdir()):
                if is_link_or_junction(child):
                    continue
                zpath = child / 'timeseries.zarr'
                if is_zarr_dir(zpath) and not is_link_or_junction(zpath):
                    dyn_sigs.append(str(zarr_cache_signature(zpath)))
    dyn_sig = ';'.join(dyn_sigs)

    statics_zarr = pm.get_statics_zarr_path(username)
    statics_sig = (
        str(zarr_cache_signature(statics_zarr))
        if is_zarr_dir(statics_zarr) and not is_link_or_junction(statics_zarr)
        else ''
    )
    attr_csv_mtime = _latest_mtime_ns(
        [
            pm.get_caravan_attributes_dir(username),
            pm.get_attributes_dir(username),
        ]
    )

    return '|'.join(
        [
            model_id,
            basin_id,
            resolved_forcing_mode,
            eff_loss,
            str(partition_info.get('record_start_date')),
            str(partition_info.get('record_end_date')),
            str(partition_info.get('split_date')),
            str(partition_info.get('effective_seq_length')),
            *up_stamps,
            str(ckpt_mtime),
            str(cfg_mtime),
            dyn_sig,
            statics_sig,
            str(attr_csv_mtime),
        ]
    )


def _compute_input_data_digest(
    resolved_forcing_mode: str,
    loaded: Mapping[str, tuple[pd.DatetimeIndex, np.ndarray]],
    static_attrs: Mapping[str, float],
) -> str:
    hasher = hashlib.sha256()
    hasher.update(resolved_forcing_mode.encode('utf-8'))
    for key in ('precip', 'temp', 'streamflow'):
        hasher.update(b'|' + key.encode('utf-8') + b':')
        pair = loaded.get(key)
        if pair is None:
            hasher.update(b'NONE')
            continue
        dates, mat = pair
        hasher.update(
            f'{len(dates)}:{dates[0].strftime("%Y-%m-%d")}:'
            f'{dates[-1].strftime("%Y-%m-%d")}:{mat.shape}:'.encode()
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
            pd.Timestamp(str(partition['train_end_date'])).strftime('%Y-%m-%d'),
            'D',
        )
        val_start_d = np.datetime64(
            pd.Timestamp(str(partition['validation_start_date'])).strftime(
                '%Y-%m-%d'
            ),
            'D',
        )
        issue_d = issue_dates.to_numpy(dtype='datetime64[D]')[:, np.newaxis]
        lead_offsets = (lead_days - 1).astype('timedelta64[D]')[np.newaxis, :]
        valid_d = issue_d + lead_offsets
        keep_mask = (issue_d < val_start_d) & (valid_d <= train_end_d)

        mask_da = xr.DataArray(
            keep_mask,
            dims=('date', 'lead_time'),
            coords={
                'date': local_loaded.coords['date'],
                'lead_time': local_loaded.coords['lead_time'],
            },
        )
        masked_local = local_loaded.where(mask_da)
        base_scaler.calculate(masked_local)
        (computed_scaler,) = dask.compute(base_scaler.scaler)
        base_scaler.scaler = computed_scaler
        base_scaler.check_zero_scale()

    _write_zarr_v2_clean(base_scaler.scaler, dst_scaler, chunk_spec={})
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
    preloaded_raw: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] | None = None,
    preloaded_rt: tuple[
        tuple[pd.DatetimeIndex, np.ndarray, str] | None,
        tuple[pd.DatetimeIndex, np.ndarray, str] | None,
    ]
    | None = None,
    reuse_existing_scaler: bool = False,
) -> _PreparedRunBundle:
    """Shared Zarr/partition/config/scaler builder for baseline & training."""
    _, base_run_dir = _resolve_model_dir(model_id, username)
    base_ckpt, _ = _find_latest_checkpoint(base_run_dir)
    if base_ckpt is None:
        raise FileNotFoundError(f'No checkpoint found in {base_run_dir}.')

    base_cfg = Config(base_run_dir / 'config.yml', dev_mode=True)
    lead_time = int(base_cfg.lead_time)

    raw_uploaded = (
        dict(preloaded_raw)
        if preloaded_raw is not None
        else _load_raw_uploaded_arrays(username, basin_id)
    )
    has_local_forcing = 'precip' in raw_uploaded and 'temp' in raw_uploaded
    if preloaded_rt is not None:
        rt_p, rt_t = preloaded_rt
    else:
        rt_p = _extract_realtime_forcing_matrix(
            username,
            basin_id,
            _REALTIME_PRECIP_CANDIDATES,
            target_lead_time=lead_time,
        )
        rt_t = _extract_realtime_forcing_matrix(
            username,
            basin_id,
            _REALTIME_TEMP_CANDIDATES,
            target_lead_time=lead_time,
        )
    has_global_forcing = rt_p is not None and rt_t is not None
    resolved_forcing_mode = _resolve_forcing_mode(
        forcing_mode,
        has_local_forcing=has_local_forcing,
        has_global_forcing=has_global_forcing,
    )

    loaded = _load_uploaded_arrays(
        username,
        basin_id,
        target_lead_time=lead_time,
        forcing_mode=resolved_forcing_mode,
        preloaded=(raw_uploaded, (rt_p, rt_t)),
    )
    if (
        _rebuild_local_zarr_stores(
            username,
            basin_id,
            target_lead_time=lead_time,
            forcing_mode=resolved_forcing_mode,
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

    if partition_override is not None:
        partition = dict(partition_override)
        common_dates = pd.date_range(
            str(partition['record_start_date']),
            str(partition['record_end_date']),
            freq='D',
        )
    else:
        start_d = max(loaded[k][0][0] for k in ('precip', 'temp', 'streamflow'))
        end_d = min(loaded[k][0][-1] for k in ('precip', 'temp', 'streamflow'))
        common_dates = pd.date_range(start_d, end_d, freq='D')
        partition = compute_partition_dates(
            common_dates,
            base_seq_length=int(base_cfg.seq_length),
            lead_time=lead_time,
            split_ratio=0.7 if split_ratio is None else split_ratio,
            predict_last_n=int(base_cfg.predict_last_n or lead_time),
        )

    zarr_root = _basin_data_root(username, basin_id) / 'zarr_store'
    use_global = resolved_forcing_mode != 'local_only'
    global_dyn_dir, attr_path = _prepare_finetune_zarr_stores(
        username,
        base_cfg,
        basin_id,
        common_dates,
        use_global_data=use_global,
    )
    has_native_global = use_global and _has_native_global_inputs(
        global_dyn_dir, base_cfg
    )
    base_has_local_weights = _checkpoint_has_local_forcing(base_ckpt)
    include_local = (resolved_forcing_mode != 'global_only') or (
        not has_native_global
    )
    if is_baseline_eval and has_native_global and not base_has_local_weights:
        # Exclude untrained local_forcing from pretrained Epoch 0 baseline.
        include_local = False

    if include_local and not is_baseline_eval:
        _validate_uploaded_forecast_leads(loaded, lead_time)

    run_dir.mkdir(parents=True, exist_ok=True)
    eff_lr = (
        lr_val
        if lr_val is not None
        else float(base_cfg.initial_learning_rate or 5e-4)
    )
    eff_loss = (
        loss_val
        if loss_val is not None
        else _resolve_and_validate_loss(None, base_cfg)
    )
    eff_strat = (
        lr_strat_val
        if lr_strat_val is not None
        else _resolve_and_validate_lr_strategy(None, base_cfg)
    )
    eff_bs = bs_val if bs_val is not None else int(base_cfg.batch_size or 16)

    ft_cfg = _build_finetune_config(
        _FinetuneConfigParams(
            base_cfg=base_cfg,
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
    )
    _prepare_leak_free_scaler(
        ft_cfg,
        zarr_root,
        partition,
        include_local_forcing=include_local,
        reuse_existing=reuse_existing_scaler,
    )
    basin_attrs = _load_profile_static_attributes_for_basin(username, basin_id)
    data_digest = _compute_input_data_digest(
        resolved_forcing_mode, loaded, basin_attrs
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
    if cache_path.is_file() and not is_link_or_junction(cache_path):
        try:
            cached = json.loads(cache_path.read_text(encoding='utf-8'))
            rec = cached.get('record') if isinstance(cached, dict) else None
            if (
                isinstance(cached, dict)
                and cached.get('signature') == signature
                and isinstance(rec, dict)
                and isinstance(rec.get('streamflow_sim_lead1'), list)
                and len(rec['streamflow_sim_lead1']) == num_dates
            ):
                return cache_path, rec
        except (OSError, ValueError, TypeError):
            pass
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
            preloaded_raw=None,
            preloaded_rt=None,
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


def _read_session_state_json(state_path: Path) -> dict[str, object]:
    """Read ``session_state.json`` safely, returning ``{}`` if absent/bad."""
    if not state_path.is_file() or is_link_or_junction(state_path):
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _recheck_and_reset_locked_session(
    target: tuple[str, str, str],
    sess_dir: Path,
    resolved_forcing_mode: str,
    target_lead_time: int,
) -> dict[str, object]:
    """Re-read state and reset stale session under ``_workspace_lock``."""
    username, basin_id, model_id = target
    state_path = sess_dir / 'session_state.json'
    fresh_state = _read_session_state_json(state_path)
    fresh_digest = fresh_state.get('input_data_digest')
    if (
        not isinstance(fresh_digest, str)
        or not fresh_digest
        or fresh_state.get('forcing_mode') != resolved_forcing_mode
    ):
        return fresh_state
    fresh_loaded = _load_uploaded_arrays(
        username,
        basin_id,
        target_lead_time=target_lead_time,
        forcing_mode=resolved_forcing_mode,
    )
    if not all(k in fresh_loaded for k in ('precip', 'temp', 'streamflow')):
        return fresh_state
    fresh_cur_digest = _compute_input_data_digest(
        resolved_forcing_mode,
        fresh_loaded,
        _load_profile_static_attributes_for_basin(username, basin_id),
    )
    if fresh_digest == fresh_cur_digest:
        return fresh_state
    run_sub = sess_dir / 'run'
    if run_sub.exists() and not is_link_or_junction(run_sub):
        safe_run_sub = assert_no_symlink_components(
            run_sub, label='finetune session run_dir'
        )
        shutil.rmtree(safe_run_sub, ignore_errors=True)
    if state_path.exists() and not is_link_or_junction(state_path):
        state_path.unlink(missing_ok=True)
    _clear_finetune_run_progress(username, basin_id, model_id)
    return {}


def _reset_stale_session_if_digest_changed(
    target: tuple[str, str, str],
    session_state: dict[str, object],
    resolved_forcing_mode: str,
    loaded: Mapping[str, tuple[pd.DatetimeIndex, np.ndarray]],
    *,
    target_lead_time: int,
) -> dict[str, object]:
    """Reset stale session artifacts if underlying input data changed.

    Previewing a different ``forcing_mode`` in a read-only status call never
    deletes a trained session; ``run_finetune_epochs`` handles mode resets when
    training actually starts.
    """
    saved_digest = session_state.get('input_data_digest')
    if (
        not isinstance(saved_digest, str)
        or not saved_digest
        or session_state.get('forcing_mode') != resolved_forcing_mode
    ):
        return session_state
    username, basin_id, model_id = target
    cur_digest = _compute_input_data_digest(
        resolved_forcing_mode,
        loaded,
        _load_profile_static_attributes_for_basin(username, basin_id),
    )
    if saved_digest == cur_digest:
        return session_state
    sess_dir = _session_root(username, basin_id, model_id)
    with _workspace_lock(username, basin_id, model_id):
        return _recheck_and_reset_locked_session(
            target,
            sess_dir,
            resolved_forcing_mode,
            target_lead_time,
        )


def _attach_workspace_baseline_metrics(
    target: tuple[str, str, str],
    partition_info: dict[str, object],
    resolved_forcing_mode: str,
    timeseries_payload: dict[str, object],
) -> dict[str, object] | None:
    try:
        rec0 = _get_or_compute_baseline_eval(
            target,
            partition_info,
            resolved_forcing_mode,
        )
    except (
        FileNotFoundError,
        KeyError,
        ValueError,
        RuntimeError,
        NoTrainDataError,
        NoEvaluationDataError,
        AllNaNError,
        OSError,
    ):
        return None
    if rec0 is None:
        return None
    timeseries_payload['streamflow_sim_base'] = rec0.get('streamflow_sim_lead1')
    timeseries_payload['streamflow_sim_base_lead_last'] = rec0.get(
        'streamflow_sim_lead_last'
    )
    return {
        k: rec0.get(k)
        for k in (
            'epoch',
            'label',
            'train_loss',
            'val_loss',
            'train_nse',
            'val_nse',
            'train_kge',
            'val_kge',
            'train_rmse',
            'val_rmse',
        )
    }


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
        (m for m in models if m['model_id'] == model_id),
        None,
    )
    if selected_model is None:
        raise FileNotFoundError(f'Unknown model_id: {model_id}')
    if not selected_model.get('available', True):
        raise ValueError(
            f'Model {model_id!r} could not be inspected: '
            f'{selected_model.get("inspection_error")}'
        )

    user_basins = list_user_clipped_basins(username)
    clean_basin_id = (basin_id or '').strip()
    if (
        not clean_basin_id or clean_basin_id == 'custom_basin_01'
    ) and user_basins:
        clean_basin_id = str(user_basins[0]['basin_id'])
    basin_id = clean_basin_id or 'custom_basin_01'

    matched_basin = next(
        (b for b in user_basins if b['basin_id'] == basin_id),
        None,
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
    meta_path = _basin_data_root(username, basin_id) / 'upload_meta.json'
    upload_meta = (
        json.loads(meta_path.read_text(encoding='utf-8'))
        if meta_path.is_file()
        else {}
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
    has_global_forcing = bool(
        global_forcing_status.get('archive_exists_for_basin')
    )

    sess_dir = _session_root(username, basin_id, selected_model_id)
    state_path = sess_dir / 'session_state.json'
    session_state: dict[str, object] = (
        json.loads(state_path.read_text(encoding='utf-8'))
        if state_path.is_file() and not is_link_or_junction(state_path)
        else {}
    )
    saved_mode = (
        str(session_state['forcing_mode'])
        if session_state.get('forcing_mode')
        else None
    )
    resolved_forcing_mode = _resolve_forcing_mode(
        forcing_mode or saved_mode,
        has_local_forcing=has_local_forcing,
        has_global_forcing=has_global_forcing,
    )

    loaded = _load_uploaded_arrays(
        username,
        basin_id,
        target_lead_time=lead_val,
        forcing_mode=resolved_forcing_mode,
        preloaded=(raw_uploaded, (rt_precip, rt_temp)),
    )
    data_ready = all(k in loaded for k in ('precip', 'temp', 'streamflow'))
    _populate_realtime_upload_meta(loaded, upload_meta)
    if data_ready:
        session_state = _reset_stale_session_if_digest_changed(
            (username, basin_id, selected_model_id),
            session_state,
            resolved_forcing_mode,
            loaded,
            target_lead_time=lead_val,
        )

    raw_saved_split = session_state.get('split_ratio')
    default_split = (
        float(raw_saved_split)
        if isinstance(raw_saved_split, (int, float))
        and not isinstance(raw_saved_split, bool)
        and math.isfinite(float(raw_saved_split))
        else 0.7
    )
    active_split = (
        _validate_finite_float(
            split_ratio,
            'split_ratio',
            min_val=_MIN_SPLIT_RATIO,
            max_val=_MAX_SPLIT_RATIO,
        )
        if split_ratio is not None
        else default_split
    )

    timeseries_payload, partition_info = (
        _build_workspace_timeseries_and_partition(
            loaded,
            selected_model,
            data_ready=data_ready,
            active_split=active_split,
            extra_precip=(
                raw_uploaded.get('precip'),
                rt_precip,
                raw_uploaded.get('temp'),
                extracted_products,
            ),
        )
    )
    if partition_info is None:
        data_ready = False

    baseline_metrics: dict[str, object] | None = None
    if (
        data_ready
        and partition_info is not None
        and timeseries_payload is not None
    ):
        baseline_metrics = _attach_workspace_baseline_metrics(
            (username, basin_id, selected_model_id),
            partition_info,
            resolved_forcing_mode,
            timeseries_payload,
        )

    comp_names = selected_model.get('tunable_component_names')
    default_head = _default_head_component_name(
        comp_names if isinstance(comp_names, list) else ['head']
    )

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
            'current_epoch': int(str(session_state.get('current_epoch', 0))),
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
            'epoch_history': session_state.get('epoch_history', []),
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
                    'finetune_modules': [
                        'shared_embeddings_fc.local_forcing',
                        default_head,
                    ],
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
        saved_split = split_ratio
        saved_mode = forcing_mode
        if sess_dir.exists():
            state_path = sess_dir / 'session_state.json'
            if state_path.is_file() and not is_link_or_junction(state_path):
                try:
                    st = json.loads(state_path.read_text(encoding='utf-8'))
                    if saved_split is None and isinstance(
                        st.get('split_ratio'), (int, float)
                    ):
                        saved_split = float(st['split_ratio'])
                    if not saved_mode and st.get('forcing_mode'):
                        saved_mode = str(st['forcing_mode'])
                except (OSError, ValueError, TypeError):
                    pass
            run_sub = sess_dir / 'run'
            if run_sub.exists() and not is_link_or_junction(run_sub):
                safe_run_sub = assert_no_symlink_components(
                    run_sub, label='finetune session run_dir'
                )
                shutil.rmtree(safe_run_sub, ignore_errors=True)
            if state_path.exists() and not is_link_or_junction(state_path):
                state_path.unlink(missing_ok=True)
        _clear_finetune_run_progress(username, safe_basin, model_id)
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
) -> (
    torch.optim.lr_scheduler.LRScheduler
    | torch.optim.lr_scheduler.ReduceLROnPlateau
):
    if lr_strat_val == 'ConstantLR':
        return torch.optim.lr_scheduler.ConstantLR(
            optimizer,
            factor=1.0,
            total_iters=1,
        )
    if lr_strat_val == 'StepLR':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=max(
                1,
                int(
                    ft_cfg.learning_rate_epochs_drop
                    or _DEFAULT_INTERACTIVE_STEP_LR_EPOCHS
                ),
            ),
            gamma=float(ft_cfg.learning_rate_drop_factor or 0.5),
        )
    if lr_strat_val == 'ReduceLROnPlateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=float(ft_cfg.learning_rate_drop_factor or 0.5),
            patience=max(
                1,
                int(
                    ft_cfg.learning_rate_epochs_drop
                    or _DEFAULT_INTERACTIVE_PLATEAU_PATIENCE
                ),
            ),
        )
    raise ValueError(f'Unsupported learning_rate_strategy: {lr_strat_val!r}')


def _build_finetune_config(params: _FinetuneConfigParams) -> Config:
    eff_seq = int(str(params.partition['effective_seq_length']))
    cfg_dict = params.base_cfg.as_dict().copy()
    cfg_dict['is_finetuning'] = True
    cfg_dict['base_run_dir'] = str(params.base_run_dir)
    cfg_dict['run_dir'] = str(params.run_dir)
    cfg_dict['compile'] = False
    cfg_dict['device'] = 'cpu'
    cfg_dict['num_workers'] = 0
    cfg_dict['lazy_load'] = False
    cfg_dict['seq_length'] = eff_seq
    cfg_dict['forecast_overlap'] = eff_seq
    cfg_dict['lead_time'] = params.lead_time
    base_pred_last = int(params.base_cfg.predict_last_n or params.lead_time)
    cfg_dict['predict_last_n'] = min(eff_seq, base_pred_last)
    cfg_dict['initial_learning_rate'] = params.lr_val
    cfg_dict['loss'] = params.loss_val
    cfg_dict['learning_rate_strategy'] = params.lr_strat_val
    if params.lr_strat_val in ('StepLR', 'ReduceLROnPlateau'):
        cap_drop = (
            _DEFAULT_INTERACTIVE_STEP_LR_EPOCHS
            if params.lr_strat_val == 'StepLR'
            else _DEFAULT_INTERACTIVE_PLATEAU_PATIENCE
        )
        raw_drop = int(cfg_dict.get('learning_rate_epochs_drop') or cap_drop)
        cfg_dict['learning_rate_epochs_drop'] = min(max(1, raw_drop), cap_drop)
        cfg_dict['learning_rate_drop_factor'] = float(
            cfg_dict.get('learning_rate_drop_factor') or 0.5
        )
    cfg_dict['batch_size'] = params.bs_val
    cfg_dict['nan_handling_method'] = 'masked_mean'
    cfg_dict['union_mapping'] = {}

    basin_file = params.zarr_root / 'basin.txt'
    cfg_dict['train_basin_file'] = str(basin_file)
    cfg_dict['validation_basin_file'] = str(basin_file)
    cfg_dict['test_basin_file'] = str(basin_file)

    fmt = '%d/%m/%Y'
    cfg_dict['train_start_date'] = pd.Timestamp(
        str(params.partition['train_start_date'])
    ).strftime(fmt)
    cfg_dict['train_end_date'] = pd.Timestamp(
        str(params.partition['train_end_date'])
    ).strftime(fmt)
    cfg_dict['validation_start_date'] = pd.Timestamp(
        str(params.partition['validation_start_date'])
    ).strftime(fmt)
    cfg_dict['validation_end_date'] = pd.Timestamp(
        str(params.partition['validation_end_date'])
    ).strftime(fmt)
    cfg_dict['test_start_date'] = cfg_dict['validation_start_date']
    cfg_dict['test_end_date'] = cfg_dict['validation_end_date']

    cfg_dict['statics_data_dir'] = str(params.attr_path)
    cfg_dict['targets_data_dir'] = str(params.zarr_root / 'streamflow.zarr')
    hindcast_in = dict(cfg_dict.get('hindcast_inputs', {}))
    forecast_in = dict(cfg_dict.get('forecast_inputs', {}))
    if params.include_local_forcing:
        cfg_dict['dynamics_data_dir'] = [
            str(params.global_dyn_dir),
            str(params.zarr_root / 'local_dyn'),
        ]
        hindcast_in['local_forcing'] = list(_LOCAL_FORCING_VARS)
        forecast_in['local_forcing'] = list(_LOCAL_FORCING_VARS)
    else:
        cfg_dict['dynamics_data_dir'] = [str(params.global_dyn_dir)]
        hindcast_in.pop('local_forcing', None)
        forecast_in.pop('local_forcing', None)
    cfg_dict['hindcast_inputs'] = hindcast_in
    cfg_dict['forecast_inputs'] = forecast_in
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

    combined_sim1 = [
        v if v is not None else t
        for t, v in zip(tr_sim1, val_sim1, strict=True)
    ]
    combined_sim_last = [
        v if v is not None else t
        for t, v in zip(tr_sim_last, val_sim_last, strict=True)
    ]
    sim_arr = np.array(
        [np.nan if x is None else x for x in combined_sim1],
        dtype=np.float32,
    )
    tr_metrics = _compute_metrics(
        ctx.obs_series[ctx.train_mask], sim_arr[ctx.train_mask]
    )
    val_metrics = _compute_metrics(
        ctx.obs_series[ctx.val_mask], sim_arr[ctx.val_mask]
    )
    record: dict[str, object] = {
        'epoch': epoch,
        'label': label,
        'train_loss': round(tr_loss, 5) if math.isfinite(tr_loss) else None,
        'val_loss': round(val_loss, 5) if math.isfinite(val_loss) else None,
        'train_nse': tr_metrics['nse'],
        'val_nse': val_metrics['nse'],
        'train_kge': tr_metrics['kge'],
        'val_kge': val_metrics['kge'],
        'train_rmse': tr_metrics['rmse'],
        'val_rmse': val_metrics['rmse'],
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

    for xs_raw in train_loader:
        check_current_job_cancelled()
        xs = model.pre_model_hook(xs_raw, is_train=True)
        output = model(xs)
        loss_tensor, _ = loss_obj(output, xs)
        if not torch.isfinite(loss_tensor):
            nan_count += 1
            if nan_count > allow_nan:
                raise RuntimeError(
                    f'Loss was non-finite for {nan_count} consecutive batch '
                    'step(s). Stopped fine-tuning.'
                )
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
            nan_count += 1
            optimizer.zero_grad(set_to_none=True)
            if nan_count > allow_nan:
                raise RuntimeError(
                    f'Gradient norm was non-finite for {nan_count} '
                    'consecutive batch step(s). Stopped fine-tuning.'
                )
            continue
        nan_count = 0
        optimizer.step()
        batch_losses.append(float(loss_tensor.item()))

    if not batch_losses:
        raise RuntimeError('All training batches produced non-finite loss.')
    return float(np.mean(batch_losses))


def _step_lr_scheduler(
    lr_scheduler: (
        torch.optim.lr_scheduler.LRScheduler
        | torch.optim.lr_scheduler.ReduceLROnPlateau
    ),
    val_loss: float,
) -> None:
    if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        if math.isfinite(val_loss):
            lr_scheduler.step(val_loss)
    else:
        lr_scheduler.step()


def _resolve_and_validate_loss(requested_loss: object, base_cfg: Config) -> str:
    head_name = str(base_cfg.head).lower()
    allowed = (
        ('CMALLoss',)
        if head_name in ('cmal', 'cmal_deterministic')
        else ('MSE', 'NSE', 'RMSE')
    )
    if requested_loss is None or str(requested_loss).strip() == '':
        if len(allowed) == 1:
            return allowed[0]
        base_loss = str(base_cfg.loss).upper()
        return base_loss if base_loss in allowed else allowed[0]
    raw = str(requested_loss).strip()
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
    lr_scheduler: (
        torch.optim.lr_scheduler.LRScheduler
        | torch.optim.lr_scheduler.ReduceLROnPlateau
    ),
    *,
    unfrozen_parts: list[str],
    requested_lr: float,
) -> None:
    payload = {
        'optimizer': optimizer.state_dict(),
        'lr_scheduler': lr_scheduler.state_dict(),
        'unfrozen_parts': list(unfrozen_parts),
        'lr_scheduler_cls': type(lr_scheduler).__name__,
        'requested_lr': float(requested_lr),
        'post_step_lr': float(optimizer.param_groups[0]['lr']),
    }
    _atomic_torch_save(payload, opt_path)


def _was_requested_lr_changed(
    saved: Mapping[str, object],
    requested_lr: float,
    *,
    lr_explicit: bool,
) -> bool:
    """Return True when caller explicitly supplied a different learning rate."""
    if not lr_explicit:
        return False
    for key in ('requested_lr', 'post_step_lr'):
        val = saved.get(key)
        if isinstance(val, (int, float)) and math.isclose(
            requested_lr, float(val), rel_tol=1e-9, abs_tol=1e-12
        ):
            return False
    return True


def _sync_restored_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_scheduler: (
        torch.optim.lr_scheduler.LRScheduler
        | torch.optim.lr_scheduler.ReduceLROnPlateau
    ),
    saved: Mapping[str, object],
    *,
    requested_lr: float,
    lr_explicit: bool,
) -> None:
    """Sync restored optimizer LRs and scheduler state on resume."""
    if _was_requested_lr_changed(saved, requested_lr, lr_explicit=lr_explicit):
        for group in optimizer.param_groups:
            group['lr'] = float(requested_lr)
        if hasattr(lr_scheduler, 'base_lrs'):
            lr_scheduler.base_lrs = [float(requested_lr)] * len(
                optimizer.param_groups
            )
        return
    if saved.get('lr_scheduler_cls') == type(lr_scheduler).__name__:
        sched_state = saved.get('lr_scheduler')
        if isinstance(sched_state, dict):
            lr_scheduler.load_state_dict(sched_state)
        return
    if hasattr(lr_scheduler, 'base_lrs'):
        lr_scheduler.base_lrs = [
            float(group['lr']) for group in optimizer.param_groups
        ]


def _restore_optimizer_state(  # noqa: PLR0913
    run_dir: Path,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: (
        torch.optim.lr_scheduler.LRScheduler
        | torch.optim.lr_scheduler.ReduceLROnPlateau
    ),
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
    if not isinstance(saved, dict):
        return
    if saved.get('unfrozen_parts') != list(unfrozen_parts):
        return

    opt_state = saved.get('optimizer')
    if not isinstance(opt_state, dict):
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
    allowed_opts = {
        'epochs',
        'learning_rate',
        'loss',
        'learning_rate_strategy',
        'batch_size',
        'finetune_modules',
        'split_ratio',
        'forcing_mode',
    }
    unknown = set(options) - allowed_opts
    if unknown:
        raise TypeError(f'Unexpected keyword argument(s): {sorted(unknown)}')

    raw_epochs = options.get('epochs')
    epochs = _validate_positive_int(
        5 if raw_epochs is None else raw_epochs,
        'epochs',
        min_val=1,
        max_val=_MAX_EPOCHS_PER_STEP,
    )
    raw_lr = options.get('learning_rate')
    lr_explicit = raw_lr is not None
    lr_val = (
        _validate_finite_float(
            raw_lr,
            'learning_rate',
            strictly_positive=True,
            max_val=_MAX_LEARNING_RATE,
        )
        if raw_lr is not None
        else float(base_cfg.initial_learning_rate or 5e-4)
    )
    loss_val = _resolve_and_validate_loss(options.get('loss'), base_cfg)
    lr_strat_val = _resolve_and_validate_lr_strategy(
        options.get('learning_rate_strategy'), base_cfg
    )
    raw_bs = options.get('batch_size')
    bs_val = (
        _validate_positive_int(
            raw_bs, 'batch_size', min_val=1, max_val=_MAX_BATCH_SIZE
        )
        if raw_bs is not None
        else min(_MAX_BATCH_SIZE, int(base_cfg.batch_size or 16))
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
        else 0.7
    )
    raw_fmode = options.get('forcing_mode')
    forcing_mode = (
        str(raw_fmode).strip().lower()
        if raw_fmode is not None and str(raw_fmode).strip()
        else None
    )
    if (
        forcing_mode is not None
        and forcing_mode != 'auto'
        and forcing_mode not in SUPPORTED_FORCING_MODES
    ):
        raise ValueError(
            f"Unsupported forcing_mode '{forcing_mode}'. "
            f'Supported modes: {list(SUPPORTED_FORCING_MODES)}'
        )
    return _RunOptions(
        epochs=epochs,
        lr_val=lr_val,
        lr_explicit=lr_explicit,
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
        val_loss = rec.get('val_loss')
        ep = rec.get('epoch')
        if (
            isinstance(val_loss, (int, float))
            and not isinstance(val_loss, bool)
            and math.isfinite(float(val_loss))
            and isinstance(ep, int)
        ):
            fval = float(val_loss)
            if best_val is None or fval < best_val:
                best_val = fval
                best_ep = ep
    return best_ep, best_val


def _persist_session_state(
    meta: _SessionPersistMeta,
    epoch_state: tuple[int, str, float],
    unfrozen_parts: list[str],
    epoch_history: list[dict[str, object]],
) -> None:
    current_epoch, status, active_lr = epoch_state
    best_ep, best_val = _compute_best_epoch(epoch_history)
    payload: dict[str, object] = {
        'basin_id': meta.basin_id,
        'model_id': meta.model_id,
        'current_epoch': current_epoch,
        'status': status,
        'split_ratio': float(str(meta.partition['split_ratio'])),
        'split_date': meta.partition['split_date'],
        'forcing_mode': meta.resolved_forcing_mode,
        'input_data_digest': meta.input_data_digest,
        'best_epoch': best_ep,
        'best_val_loss': best_val,
        'updated_at': datetime.now(UTC).isoformat(),
        'last_hyperparameters': {
            'epochs_per_step': meta.epochs_per_step,
            'learning_rate': meta.requested_lr,
            'active_learning_rate': active_lr,
            'loss': meta.loss_val,
            'learning_rate_strategy': meta.lr_strat_val,
            'batch_size': meta.bs_val,
            'finetune_modules': unfrozen_parts,
        },
        'epoch_history': epoch_history,
    }
    _atomic_write_json(meta.state_path, payload)


def _execute_epoch_training_steps(  # noqa: PLR0913
    eval_ctx: _EpochEvalContext,
    train_ds: BaseDataset,
    ft_cfg: Config,
    current_epoch: int,
    epoch_history: list[dict[str, object]],
    *,
    lr_explicit: bool,
    persist_meta: _SessionPersistMeta,
) -> list[dict[str, object]]:
    run_dir = Path(str(ft_cfg.run_dir))
    lr_val = float(ft_cfg.initial_learning_rate)
    lr_strat_val = str(ft_cfg.learning_rate_strategy)
    bs_val = int(ft_cfg.batch_size)
    epochs = int(ft_cfg.epochs)
    base_seed = int(ft_cfg.seed or 42)

    trainable_params = [
        p for p in eval_ctx.model.parameters() if p.requires_grad
    ]
    optimizer = get_optimizer(trainable_params, ft_cfg)
    lr_scheduler = _create_lr_scheduler(optimizer, lr_strat_val, ft_cfg)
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

    def _emit_progress(
        phase: str,
        step_epoch: int,
        percent: float,
        message: str,
        *,
        completed: int,
    ) -> None:
        _update_finetune_run_progress(
            eval_ctx.progress_key,
            active=True,
            status='running',
            phase=phase,
            step_epoch=step_epoch,
            completed_step_epochs=completed,
            total_step_epochs=epochs,
            current_epoch=current_epoch + step_epoch,
            start_epoch=current_epoch,
            target_total_epoch=current_epoch + epochs,
            percent=percent,
            message=message,
        )

    if current_epoch == 0 and not epoch_history:
        check_current_job_cancelled()
        _emit_progress(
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
        pct_start = round(((step_idx - 1) / max(1, epochs)) * 90.0 + 6.0, 1)
        _emit_progress(
            'training',
            step_idx,
            pct_start,
            f'Training Epoch {step_idx} of {epochs} '
            f'(Total Epoch {target_epoch})...',
            completed=step_idx - 1,
        )

        epoch_seed = base_seed + target_epoch
        epoch_gen = torch.Generator()
        epoch_gen.manual_seed(epoch_seed)
        train_loader = MultimetDataLoader(
            train_ds,
            lazy_load=False,
            logging_level=logging.INFO,
            batch_size=bs_val,
            shuffle=True,
            num_workers=0,
            collate_fn=train_ds.collate_fn,
            generator=epoch_gen,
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
        pct_eval = round(((step_idx - 0.35) / max(1, epochs)) * 90.0 + 6.0, 1)
        _emit_progress(
            'evaluating',
            step_idx,
            pct_eval,
            f'Evaluating Epoch {step_idx} of {epochs} '
            f'(Total Epoch {target_epoch})...',
            completed=step_idx - 1,
        )

        rec_ep, val_loss = _evaluate_and_build_epoch_record(
            eval_ctx,
            target_epoch,
            f'Epoch {target_epoch}',
            active_lr,
        )
        _step_lr_scheduler(lr_scheduler, val_loss)
        post_step_lr = float(optimizer.param_groups[0]['lr'])
        rec_ep['next_learning_rate'] = post_step_lr

        # Persist checkpoint, optimizer state, and session state atomically
        # AFTER evaluation completes so failed/cancelled steps leave no orphans.
        ckpt_out = run_dir / f'model_epoch{target_epoch:03d}.pt'
        _atomic_torch_save(eval_ctx.model.state_dict(), ckpt_out)
        _save_optimizer_state(
            run_dir / f'optimizer_state_epoch{target_epoch:03d}.pt',
            optimizer,
            lr_scheduler,
            unfrozen_parts=eval_ctx.unfrozen_parts,
            requested_lr=lr_val,
        )
        epoch_history.append(rec_ep)
        _persist_session_state(
            persist_meta,
            (
                target_epoch,
                'paused',
                post_step_lr,
            ),
            eval_ctx.unfrozen_parts,
            epoch_history,
        )

        pct_done = round((step_idx / max(1, epochs)) * 90.0 + 6.0, 1)
        _emit_progress(
            'training',
            step_idx,
            pct_done,
            f'Completed Epoch {step_idx} of {epochs} '
            f'(Total Epoch {target_epoch})',
            completed=step_idx,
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
    latest_sess_ckpt, current_epoch = _find_latest_checkpoint(run_dir)
    if latest_sess_ckpt is not None and current_epoch > 0:
        load_model_weights(
            model, latest_sess_ckpt, device='cpu', allow_new_embeddings=False
        )
    else:
        current_epoch = 0
        load_model_weights(
            model, base_ckpt, device='cpu', allow_new_embeddings=True
        )
    shared_fc = getattr(model, 'shared_embeddings_fc', None)
    if (
        isinstance(model, BaseModel)
        and isinstance(shared_fc, torch.nn.ModuleDict)
        and 'local_forcing' in shared_fc
        and (
            current_epoch == 0 and not _checkpoint_has_local_forcing(base_ckpt)
        )
    ):
        existing_new = set(model.newly_initialized_embeddings)
        existing_new.add(('shared_embeddings_fc', 'local_forcing'))
        model.newly_initialized_embeddings = existing_new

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

    train_mask = (
        common_dates >= pd.Timestamp(str(partition['train_start_date']))
    ) & (common_dates <= pd.Timestamp(str(partition['train_end_date'])))
    val_mask = (
        common_dates >= pd.Timestamp(str(partition['validation_start_date']))
    ) & (common_dates <= pd.Timestamp(str(partition['validation_end_date'])))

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


def _run_finetune_training_phase(
    prog_key: tuple[str, str, str],
    bundle: _PreparedRunBundle,
    run_opts: _RunOptions,
    persist_meta: _SessionPersistMeta,
    prior_epoch_history: list[dict[str, object]],
) -> tuple[int, list[str], list[dict[str, object]]]:
    ft_cfg = bundle.ft_cfg
    epochs = int(ft_cfg.epochs)
    run_dir = Path(str(ft_cfg.run_dir))

    _update_finetune_run_progress(
        prog_key,
        active=True,
        status='running',
        phase='preparing',
        step_epoch=0,
        completed_step_epochs=0,
        total_step_epochs=epochs,
        current_epoch=0,
        start_epoch=0,
        target_total_epoch=epochs,
        percent=2.0,
        message=f'Preparing dataset & model for {epochs} epoch(s)...',
    )
    try:
        train_ds = _load_multimet_dataset(ft_cfg, is_train=True, period='train')
        model, current_epoch, unfrozen_parts = _load_or_init_finetune_model(
            ft_cfg, run_dir, bundle.base_ckpt, run_opts.finetune_modules
        )
        mask_local_ep0 = (
            bundle.include_local
            and bundle.has_native_global
            and not bundle.base_has_local_weights
        )
        eval_ctx = dataclasses.replace(
            _build_epoch_eval_context(
                model,
                ft_cfg,
                train_ds,
                bundle.partition,
                unfrozen_parts,
            ),
            mask_untrained_local_at_epoch0=mask_local_ep0,
            progress_key=prog_key,
        )
        epoch_history = _execute_epoch_training_steps(
            eval_ctx,
            train_ds,
            ft_cfg,
            current_epoch,
            list(prior_epoch_history),
            lr_explicit=run_opts.lr_explicit,
            persist_meta=persist_meta,
        )
    except JobCancelledError as exc:
        _update_finetune_run_progress(
            prog_key,
            active=False,
            status='cancelled',
            phase='cancelled',
            message=str(exc),
        )
        raise
    except (NoTrainDataError, NoEvaluationDataError, AllNaNError) as exc:
        _update_finetune_run_progress(
            prog_key,
            active=False,
            status='error',
            phase='error',
            message=str(exc),
        )
        raise ValueError(
            'No valid training or validation sequences found in the selected '
            f'date partition for basin {prog_key[1]!r} ({exc}). Ensure forcing '
            'and streamflow data have sufficient non-NaN coverage across both '
            'train and validation windows.'
        ) from exc
    except Exception as exc:
        _update_finetune_run_progress(
            prog_key,
            active=False,
            status='error',
            phase='error',
            message=str(exc),
        )
        raise

    _update_finetune_run_progress(
        prog_key,
        active=False,
        status='completed',
        phase='completed',
        step_epoch=epochs,
        completed_step_epochs=epochs,
        total_step_epochs=epochs,
        current_epoch=current_epoch + epochs,
        start_epoch=current_epoch,
        target_total_epoch=current_epoch + epochs,
        percent=100.0,
        message=(
            f'Completed {epochs} of {epochs} tuning epoch(s) '
            f'(Total Epoch {current_epoch + epochs})'
        ),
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
        session_state: dict[str, object] = (
            json.loads(state_path.read_text(encoding='utf-8'))
            if state_path.is_file()
            else {}
        )
        has_existing_run = (
            int(str(session_state.get('current_epoch', 0))) > 0
            and run_dir.is_dir()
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
            split_ratio=run_opts.split_ratio,
            forcing_mode=run_opts.forcing_mode,
            reuse_existing_scaler=has_existing_run,
        )

        prev_split = session_state.get('split_date')
        prev_mode = session_state.get('forcing_mode')
        prev_digest = session_state.get('input_data_digest')
        state_stale = (
            (
                prev_split is not None
                and prev_split != bundle.partition['split_date']
            )
            or (
                prev_mode is not None
                and prev_mode != bundle.resolved_forcing_mode
            )
            or (
                prev_digest is not None
                and prev_digest != bundle.input_data_digest
            )
        )
        if state_stale:
            if run_dir.exists() and not is_link_or_junction(run_dir):
                safe_run_dir = assert_no_symlink_components(
                    run_dir, label='finetune session run_dir'
                )
                shutil.rmtree(safe_run_dir)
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
        persist_meta = _SessionPersistMeta(
            state_path=state_path,
            basin_id=safe_basin,
            model_id=model_id,
            partition=bundle.partition,
            resolved_forcing_mode=bundle.resolved_forcing_mode,
            input_data_digest=bundle.input_data_digest,
            epochs_per_step=run_opts.epochs,
            requested_lr=run_opts.lr_val,
            loss_val=run_opts.loss_val,
            lr_strat_val=run_opts.lr_strat_val,
            bs_val=run_opts.bs_val,
        )
        _, _, epoch_history = _run_finetune_training_phase(
            (username, safe_basin, model_id),
            bundle,
            run_opts,
            persist_meta,
            list(session_state.get('epoch_history') or []),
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
        split_ratio=float(str(bundle.partition['split_ratio'])),
        forcing_mode=bundle.resolved_forcing_mode,
    )


def _select_scaler_source_for_save(
    base_run_dir: Path,
    sess_dir: Path,
    *,
    has_local_weights: bool,
) -> Path:
    """Select a valid ``scaler.zarr`` consistent with exported model weights."""
    candidates = (
        (
            sess_dir / 'run' / 'scaler.zarr',
            base_run_dir / 'scaler.zarr',
            sess_dir / 'baseline_eval_run' / 'scaler.zarr',
        )
        if has_local_weights
        else (
            base_run_dir / 'scaler.zarr',
            sess_dir / 'run' / 'scaler.zarr',
            sess_dir / 'baseline_eval_run' / 'scaler.zarr',
        )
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
    cfg_dict = source_cfg.as_dict().copy()
    if isinstance(cfg_dict.get('hindcast_inputs'), dict):
        hc_in = dict(cfg_dict['hindcast_inputs'])
        if preserve_local_forcing:
            hc_in.setdefault('local_forcing', list(_LOCAL_FORCING_VARS))
        else:
            hc_in.pop('local_forcing', None)
        cfg_dict['hindcast_inputs'] = hc_in
    if isinstance(cfg_dict.get('forecast_inputs'), dict):
        fc_in = dict(cfg_dict['forecast_inputs'])
        if preserve_local_forcing:
            fc_in.setdefault('local_forcing', list(_LOCAL_FORCING_VARS))
        else:
            fc_in.pop('local_forcing', None)
        cfg_dict['forecast_inputs'] = fc_in

    cfg_dict['is_finetuning'] = False
    cfg_dict['compile'] = False
    cfg_dict['device'] = 'cpu'
    cfg_dict['run_dir'] = str(final_target_dir)
    cfg_dict['base_run_dir'] = str(base_run_dir)
    cfg_dict['experiment_name'] = run_slug

    Config(cfg_dict, dev_mode=True).dump_config(folder=stage_dir)

    fc_prods = [
        p.upper()
        for p in _extract_product_groups(cfg_dict.get('forecast_inputs'))
        if p.lower() != 'local_forcing'
    ]
    hc_prods = [
        p.upper()
        for p in _extract_product_groups(cfg_dict.get('hindcast_inputs'))
        if p.lower() != 'local_forcing'
    ]
    return fc_prods, hc_prods


def _atomic_swap_directory(
    stage_dir: Path,
    target_dir: Path,
    *,
    token: str,
) -> None:
    """Atomically swap ``stage_dir`` into ``target_dir`` with 3-way rollback."""
    bak_dir = target_dir.with_name(f'.{target_dir.name}.{token}.bak')
    had_existing = target_dir.exists()
    if had_existing:
        target_dir.replace(bak_dir)
    try:
        stage_dir.replace(target_dir)
    except BaseException:
        if had_existing and not target_dir.exists() and bak_dir.exists():
            bak_dir.replace(target_dir)
        raise
    if had_existing and bak_dir.exists():
        shutil.rmtree(bak_dir, ignore_errors=True)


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
        shutil.copytree(scaler_src, stage_dir / 'scaler.zarr')
        meta_payload = {
            **meta_seed,
            'forecast_products': fc_prods,
            'hindcast_products': hc_prods,
            'saved_at': datetime.now(UTC).isoformat(),
        }
        _atomic_write_json(stage_dir / 'model_meta.json', meta_payload)
        _atomic_swap_directory(stage_dir, target_dir, token=token)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
    return meta_payload


def _cleanup_legacy_model_run_dir(
    raw_runs_dir: Path,
    raw_legacy_dir: Path,
    target_dir: Path,
) -> Path | None:
    """Safely remove a real legacy ``models/runs/<slug>`` directory."""
    if is_link_or_junction(raw_legacy_dir) or is_link_or_junction(raw_runs_dir):
        return None
    safe_legacy = assert_no_symlink_components(
        raw_legacy_dir, label='legacy model directory'
    )
    safe_runs_root = assert_no_symlink_components(
        raw_runs_dir, label='legacy models root'
    )
    if (
        safe_legacy.exists()
        and safe_legacy != target_dir
        and safe_legacy.parent == safe_runs_root
    ):
        shutil.rmtree(safe_legacy, ignore_errors=True)
    return safe_legacy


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
    if run_slug.lower() in _RESERVED_USER_MODEL_NAMES:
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
    clean_user = (username or 'guest').strip() or 'guest'
    safe_basin = _require_safe_id(basin_id, 'basin_id')
    epoch_val = _validate_positive_int(epoch, 'epoch', min_val=0)
    clean_name, run_slug = _normalize_saved_model_slug(model_name)

    with _workspace_lock(clean_user, safe_basin, model_id):
        base_label, base_run_dir = _resolve_model_dir(model_id, clean_user)
        base_ckpt, _ = _find_latest_checkpoint(base_run_dir)
        if base_ckpt is None:
            raise FileNotFoundError(f'No checkpoint found in {base_run_dir}.')

        sess_dir = _session_root(clean_user, safe_basin, model_id)
        src_ckpt, has_local_weights = _resolve_checkpoint_for_save(
            base_ckpt, sess_dir, epoch_val
        )
        state_path = sess_dir / 'session_state.json'
        sess_state: dict[str, object] = (
            json.loads(state_path.read_text(encoding='utf-8'))
            if state_path.is_file() and not is_link_or_junction(state_path)
            else {}
        )
        if epoch_val == 0 and not has_local_weights:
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
            base_run_dir, sess_dir, has_local_weights=has_local_weights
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
        raw_runs_dir = pm.get_model_runs_dir(clean_user)
        raw_legacy_dir = raw_runs_dir / run_slug
        resolved_legacy_dir: Path | None = (
            None
            if (
                is_link_or_junction(raw_legacy_dir)
                or is_link_or_junction(raw_runs_dir)
            )
            else assert_no_symlink_components(
                raw_legacy_dir, label='legacy model directory'
            )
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
            cleaned_legacy = _cleanup_legacy_model_run_dir(
                raw_runs_dir, raw_legacy_dir, target_dir
            )

            invalidate_zarr_inspect_cache(target_dir / 'scaler.zarr')
            _evict_model_inspection_cache(
                model_id=saved_model_id, run_dir=target_dir
            )
            if cleaned_legacy is not None:
                _evict_model_inspection_cache(
                    model_id=saved_model_id, run_dir=cleaned_legacy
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
