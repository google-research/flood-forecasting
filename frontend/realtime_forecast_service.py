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
"""Real-Time Forecasting & Hot-Start Service for OpenHydroNet.

Connects the Forecasting and Data Assimilation UI tab directly to:
1. ``multimet.timeseries_extractors.realtime.fetch_realtime_multimet``
   (Cold-Start 365-day spin-up fetch and Hot-Start incremental catch-up across
   CPC, IMERG, HRES, ECMWF AIFS, ECMWF AIFS-ENS, NOAA GFS, NOAA GEFS,
   ECMWF IFS-ENS, and Dynamical IMERG).
2. ``model`` (``MeanEmbeddingForecastLSTM``) for Cold-Start (single-pass
   forward + atomic state persistence) and Hot-Start (loading prior state +
   incremental hindcast state advancement + forecast rollout) inference.
3. Strict state-date validation (``t0 - seq_length <= state_date <= t0 - 1``)
   and strict ``NaN`` preservation for real-time meteorological latency gaps.
"""

from __future__ import annotations

import calendar
import contextlib
import copy
import dataclasses
import enum
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
import time
import weakref
import zipfile
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
import tqdm as tqdm_mod
import xarray as xr
from dask.callbacks import Callback as DaskCallback

from frontend import profile_manager
from frontend._safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    open_nofollow_regular_fd,
)
from frontend._zarr_common import (
    atomic_write_zarr_v2,
    decode_coord,
    validate_and_open_zarr,
    validate_positive_area_km2,
)
from frontend.config import FLOOD_FORECASTING_REPO_DIR
from frontend.jobs import check_current_job_cancelled
from openhydronet.model.datasetzoo.caravan import load_caravan_attributes
from openhydronet.model.datautils.scaler import Scaler
from openhydronet.model.modelzoo import get_model, load_model_weights
from openhydronet.model.modelzoo.mean_embedding_forecast_lstm import (
    ForwardData,
    MeanEmbeddingForecastLSTM,
)
from openhydronet.model.training import (
    get_loss_obj,
    get_optimizer,
    get_regularization_obj,
)
from openhydronet.model.utils import autocast_disabled, resolve_checkpoint
from openhydronet.model.utils.assimilationconfig import AssimilationConfig
from openhydronet.model.utils.config import Config
from openhydronet.model.utils.configutils import (
    flatten_feature_list,
    group_features_list,
    product_name_from_feature,
)
from openhydronet.multimet.timeseries_extractors import config as mm_config
from openhydronet.multimet.timeseries_extractors import realtime as mm_realtime
from openhydronet.multimet.timeseries_extractors.hres import (
    find_latest_hres_open_data_date,
)
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    repair_zarr_basin_dimension_mismatch,
)
from openhydronet.utils.file_paths import (
    atomic_write_path,
    is_zarr_dir,
    validate_safe_path_segment,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

logger = logging.getLogger(__name__)

_CLIP_EPS: float = 1e-6


def _lru_set[K, V](
    cache: dict[K, V],
    key: K,
    value: V,
    max_entries: int,
) -> None:
    """Insert or refresh ``key`` in ``cache`` with bounded LRU eviction."""
    cache.pop(key, None)
    while len(cache) >= max_entries:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _read_text_nofollow(path: Path) -> str:
    """Read a UTF-8 regular file without following symlinks or FIFOs."""
    fd = open_nofollow_regular_fd(path)
    with os.fdopen(fd, 'r', encoding='utf-8') as fh:
        return fh.read()


def _atomic_save_npz(state_path: Path, arrays: dict[str, Any]) -> None:
    """Atomically write compressed ``.npz`` state arrays without symlinks."""
    resolved = assert_no_symlink_components(state_path, label='state file')
    with (
        atomic_write_path(resolved, suffix='.npz.tmp') as tmp_path,
        tmp_path.open('wb') as fh,
    ):
        np.savez_compressed(fh, **arrays)


def _sanitize_json_payload(value: object) -> object:
    """Recursively replace non-finite floats with ``None`` for RFC 8259."""
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, np.integer) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, dict):
        return {k: _sanitize_json_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_payload(v) for v in value]
    return value


@contextlib.contextmanager
def frozen_model(model: torch.nn.Module) -> Iterator[None]:
    """Freeze weights and disable dropout; restore everything on exit."""
    batch_norms = [
        type(m).__name__
        for m in model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)  # noqa: SLF001
    ]
    if batch_norms:
        raise ValueError(
            f'Data assimilation does not support models with {batch_norms} '
            'modules.'
        )
    requires_grad = {p: p.requires_grad for p in model.parameters()}
    dropout_p = {
        m: m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)
    }
    rnns = {
        m: (m.training, m.dropout)
        for m in model.modules()
        if isinstance(m, torch.nn.RNNBase)
    }
    try:
        for p in requires_grad:
            p.requires_grad_(requires_grad=False)
        for m in dropout_p:
            m.p = 0.0
        for m in rnns:
            m.dropout = 0.0
            m.train(mode=True)
        yield
    finally:
        for p, flag in requires_grad.items():
            p.requires_grad_(flag)
        for m, p in dropout_p.items():
            m.p = p
        for m, (training, dropout) in rnns.items():
            m.dropout = dropout
            m.train(training)


def converged_sequences(
    pred: torch.Tensor,
    obs: torch.Tensor,
    y_full: torch.Tensor,
    tolerance: float,
) -> torch.Tensor:
    """Return which sequences meet the early-stopping relative error check."""
    y_zero = y_full.nan_to_num(nan=float('inf')).amin(dim=1, keepdim=True)
    y_zero = torch.where(torch.isinf(y_zero), torch.zeros_like(y_zero), y_zero)
    valid = ~torch.isnan(obs) & ~torch.isnan(pred)
    rel_err = (pred - obs).abs() / (obs - y_zero).clamp(min=0.05)
    window_err = torch.where(valid, rel_err, torch.zeros_like(rel_err))
    err = torch.where(valid[:, -1], rel_err[:, -1], window_err.amax(dim=1))
    err = torch.where(valid.any(dim=1), err, torch.full_like(err, torch.inf))
    return (err <= tolerance).all(dim=-1)


def clip_per_sequence_grad_norm(
    tensors: Iterable[torch.Tensor],
    max_norm: float,
) -> None:
    """Clip the gradient norm of every sequence (batch row) independently."""
    active = [t for t in tensors if t.grad is not None]
    if not active:
        return
    sq_norm = sum(t.grad.flatten(1).pow(2).sum(dim=1) for t in active)
    eps = max(_CLIP_EPS, float(torch.finfo(sq_norm.dtype).eps))
    scale = (max_norm / (sq_norm.sqrt() + eps)).clamp(max=1.0)
    for t in active:
        t.grad.mul_(scale.view(-1, *([1] * (t.grad.ndim - 1))))


_DEFAULT_MODEL_ID = 'google-floodhub-settings-110-epochs'
DEFAULT_MODEL_RUN_DIR = (
    FLOOD_FORECASTING_REPO_DIR / 'pretrained-models' / _DEFAULT_MODEL_ID
)
_RESERVED_USER_MODEL_NAMES: frozenset[str] = frozenset({'hot_start', 'runs'})

PRETRAINED_FORECAST_MODELS: tuple[Mapping[str, Any], ...] = (
    MappingProxyType(
        {
            'id': 'google-floodhub-settings-110-epochs',
            'label': 'FloodHub Settings (Pretrained · 110 Epochs)',
            'short_label': 'Pretrained · 110 Epochs',
            'forecast_products': ('HRES', 'GRAPHCAST'),
            'hindcast_products': ('HRES', 'GRAPHCAST', 'IMERG', 'CPC'),
            'run_dir': (
                FLOOD_FORECASTING_REPO_DIR
                / 'pretrained-models'
                / 'google-floodhub-settings-110-epochs'
            ),
        }
    ),
)


def _has_valid_checkpoint(run_dir: Path) -> bool:
    """Return True if ``run_dir`` contains a valid numeric epoch checkpoint."""
    if not run_dir.is_dir():
        return False
    try:
        resolve_checkpoint(run_dir, label='model run_dir')
    except FileNotFoundError:
        return False
    return True


def _extract_forecast_and_hindcast_products_from_config(
    config_path: Path,
) -> tuple[list[str], list[str]]:
    """Extract upper-case global forecast and hindcast product names."""
    fc_prods: list[str] = []
    hc_prods: list[str] = []
    if config_path.is_file():
        try:
            cfg = Config(config_path, dev_mode=True)
            if cfg.forecast_inputs:
                fc_prods = [
                    str(k).upper()
                    for k in group_features_list(cfg.forecast_inputs)
                    if str(k).lower() != 'local_forcing'
                ]
            if cfg.hindcast_inputs:
                hc_prods = [
                    str(k).upper()
                    for k in group_features_list(cfg.hindcast_inputs)
                    if str(k).lower() != 'local_forcing'
                ]
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                'Could not read products from %s: %s', config_path, exc
            )
    if not fc_prods:
        fc_prods = ['HRES']
    if not hc_prods:
        hc_prods = ['HRES', 'IMERG', 'CPC']
    return fc_prods, hc_prods


def _read_user_forecast_model_meta(run_dir: Path) -> dict[str, Any]:
    """Read optional ``model_meta.json`` from a user model directory."""
    meta_path = run_dir / 'model_meta.json'
    if not meta_path.is_file() or is_link_or_junction(meta_path):
        return {}
    try:
        loaded = json.loads(_read_text_nofollow(meta_path))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _collect_shared_global_forecast_models(
    global_dir: Path,
    seen_ids: set[str],
) -> list[dict[str, Any]]:
    """Collect global forecast models from the shared global models folder."""
    if not global_dir.is_dir():
        return []
    shared: list[dict[str, Any]] = []
    for g_dir in sorted(global_dir.iterdir()):
        if (
            is_link_or_junction(g_dir)
            or not g_dir.is_dir()
            or g_dir.name.startswith('.')
        ):
            continue
        if not (g_dir / 'config.yml').is_file() or not _has_valid_checkpoint(
            g_dir
        ):
            continue
        meta = _read_user_forecast_model_meta(g_dir)
        gid = str(meta.get('model_id') or meta.get('id') or g_dir.name).strip()
        if gid.lower() in seen_ids or g_dir.name.lower() in seen_ids:
            continue
        seen_ids.add(gid.lower())
        seen_ids.add(g_dir.name.lower())
        fc_prods, hc_prods = (
            _extract_forecast_and_hindcast_products_from_config(
                g_dir / 'config.yml'
            )
        )
        custom_name = str(
            meta.get('name') or meta.get('label') or g_dir.name
        ).strip()
        shared.append(
            {
                'id': gid,
                'name': custom_name,
                'label': str(meta.get('label') or custom_name).strip(),
                'short_label': str(
                    meta.get('short_label') or custom_name
                ).strip(),
                'forecast_products': fc_prods,
                'hindcast_products': hc_prods,
                'available': True,
                'status': 'ready',
                'is_pretrained': True,
                'is_global_model': True,
                'is_user_model': False,
            }
        )
    return shared


def _build_user_forecast_model_entry(
    run_dir: Path,
) -> dict[str, Any] | None:
    """Inspect a user model directory for the realtime forecast catalog."""
    if (
        is_link_or_junction(run_dir)
        or not (run_dir / 'config.yml').is_file()
        or not _has_valid_checkpoint(run_dir)
    ):
        return None
    meta = _read_user_forecast_model_meta(run_dir)
    custom_name = str(meta.get('name') or meta.get('label') or '').strip()
    label = (
        str(meta.get('label') or custom_name).strip()
        if custom_name
        else f'User Fine-Tuned: {run_dir.name}'
    )
    short_label = (
        str(meta.get('short_label') or custom_name).strip()
        if custom_name
        else run_dir.name
    )
    raw_fc = meta.get('forecast_products')
    raw_hc = meta.get('hindcast_products')
    if (
        isinstance(raw_fc, list)
        and raw_fc
        and isinstance(raw_hc, list)
        and raw_hc
    ):
        fc_prods = [str(p).upper() for p in raw_fc if p]
        hc_prods = [str(p).upper() for p in raw_hc if p]
    else:
        fc_prods, hc_prods = (
            _extract_forecast_and_hindcast_products_from_config(
                run_dir / 'config.yml'
            )
        )
    slug = run_dir.name
    uid = slug if slug.startswith('user_') else f'user_{slug}'
    return {
        'id': uid,
        'name': custom_name or slug,
        'label': label,
        'short_label': short_label,
        'forecast_products': fc_prods,
        'hindcast_products': hc_prods,
        'available': True,
        'status': 'ready',
        'is_pretrained': False,
        'is_global_model': False,
        'is_user_model': True,
        'saved_from_epoch': meta.get('saved_from_epoch')
        or meta.get('source_epoch'),
        'source_basin_id': meta.get('source_basin_id'),
        'source_model_id': meta.get('source_model_id'),
    }


def list_forecast_models(
    username: str | None = None,
) -> list[dict[str, Any]]:
    """Return available global and user-saved forecast models."""
    models: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for entry in PRETRAINED_FORECAST_MODELS:
        run_dir = Path(entry['run_dir'])
        if not (
            (run_dir / 'config.yml').is_file()
            and _has_valid_checkpoint(run_dir)
        ):
            continue
        seen_ids.add(str(entry['id']).lower())
        seen_ids.add(run_dir.name.lower())
        models.append(
            {
                'id': entry['id'],
                'label': entry['label'],
                'short_label': entry['short_label'],
                'forecast_products': list(entry['forecast_products']),
                'hindcast_products': list(entry['hindcast_products']),
                'available': True,
                'status': 'ready',
                'is_pretrained': True,
                'is_global_model': True,
                'is_user_model': False,
            }
        )

    pm = profile_manager.get_profile_manager()
    models.extend(
        _collect_shared_global_forecast_models(
            pm.get_global_models_dir(), seen_ids
        )
    )

    user_key = _normalize_user_key(username)
    for run_dir in pm.iter_user_model_dirs(user_key):
        user_entry = _build_user_forecast_model_entry(run_dir)
        if user_entry is not None:
            uid_key = str(user_entry['id']).lower()
            if uid_key not in seen_ids:
                seen_ids.add(uid_key)
                models.append(user_entry)
    return models


def _resolve_safe_model_subdir(
    root: Path,
    segment: str,
    *,
    label: str,
) -> Path | None:
    """Resolve ``root / segment`` strictly inside ``root`` without symlinks."""
    safe_seg = validate_safe_path_segment(segment, label=label)
    resolved_root = assert_no_symlink_components(root, label=f'{label} root')
    candidate = root / safe_seg
    if not candidate.exists() and not is_link_or_junction(candidate):
        return None
    resolved_cand = assert_no_symlink_components(candidate, label=label)
    if resolved_cand == resolved_root or not resolved_cand.is_relative_to(
        resolved_root
    ):
        raise ValueError(f'Invalid {label}: {segment!r}')
    return resolved_cand if resolved_cand.is_dir() else None


def _resolve_user_forecast_model_run_dir(
    model_id: str | None,
    clean_id: str,
    username: str | None,
) -> Path:
    """Resolve a ``user_*`` forecast model ID inside ``username``'s account."""
    raw_slug = clean_id.removeprefix('user_')
    if not raw_slug or raw_slug.lower() in _RESERVED_USER_MODEL_NAMES:
        raise ValueError(f'Invalid user model_id: {model_id!r}')
    candidate_segments = (
        validate_safe_path_segment(raw_slug, label='user model_id'),
        validate_safe_path_segment(clean_id, label='user model_id'),
    )
    pm = profile_manager.get_profile_manager()
    user_key = _normalize_user_key(username)
    for base_root in (
        pm.get_models_dir(user_key),
        pm.get_model_runs_dir(user_key),
    ):
        for seg in candidate_segments:
            resolved = _resolve_safe_model_subdir(
                base_root, seg, label='user model_id'
            )
            if resolved is not None:
                return resolved
    raise FileNotFoundError(f'Unknown forecast model_id: {clean_id!r}')


def resolve_forecast_model_run_dir(
    model_id: str | None = _DEFAULT_MODEL_ID,
    *,
    username: str | None = None,
    run_dir: Path | str | None = None,
) -> Path:
    """Resolve a ``model_id`` or explicit ``run_dir`` to a model directory."""
    if run_dir is not None:
        return assert_no_symlink_components(run_dir, label='model run_dir')
    clean_id = (model_id or _DEFAULT_MODEL_ID).strip() or _DEFAULT_MODEL_ID
    validate_safe_path_segment(clean_id, label='model_id')

    for entry in PRETRAINED_FORECAST_MODELS:
        if entry['id'] == clean_id:
            resolved_pretrained = assert_no_symlink_components(
                Path(entry['run_dir']), label='pretrained model_id'
            )
            if resolved_pretrained.is_dir():
                return resolved_pretrained

    if clean_id.startswith('user_'):
        return _resolve_user_forecast_model_run_dir(
            model_id, clean_id, username
        )

    pretrained_root = FLOOD_FORECASTING_REPO_DIR / 'pretrained-models'
    if pretrained_root.is_dir():
        pretrained_match = _resolve_safe_model_subdir(
            pretrained_root, clean_id, label='pretrained model_id'
        )
        if pretrained_match is not None:
            return pretrained_match

    pm = profile_manager.get_profile_manager()
    global_match = _resolve_safe_model_subdir(
        pm.get_global_models_dir(), clean_id, label='global model_id'
    )
    if global_match is not None:
        return global_match

    raise FileNotFoundError(f'Unknown forecast model_id: {clean_id!r}')


_MIN_FORECAST_LEAD_STEPS = 2
_SECONDS_PER_DAY = 86400.0
_CMS_PER_MM_DAY_KM2 = 1000.0 / _SECONDS_PER_DAY
_DEFAULT_SPINUP_DAYS = 365
_DEFAULT_LOOKBACK_DAYS = 14
_DEFAULT_LEAD_TIME_DAYS = 7
_HINDCAST_TAIL_DAYS = 14
_NDIM_2D = 2
_NDIM_3D = 3
_MAX_NOWCAST_LAG_DAYS = 5

NOWCAST_PRODUCTS_METADATA: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        'IMERG': MappingProxyType(
            {
                'id': 'IMERG',
                'label': 'NASA GPM IMERG Final/Late Run',
                'var_name': 'imerg_precipitation',
                'typical_latency_days': 1,
            }
        ),
        'DYNAMICAL_IMERG': MappingProxyType(
            {
                'id': 'DYNAMICAL_IMERG',
                'label': 'NASA GPM IMERG Early (Dynamical)',
                'var_name': 'dynamical_imerg_precipitation',
                'typical_latency_days': 1,
            }
        ),
        'CPC': MappingProxyType(
            {
                'id': 'CPC',
                'label': 'NOAA CPC Unified Gauge-Based Analysis',
                'var_name': 'cpc_precipitation',
                'typical_latency_days': 2,
            }
        ),
        'ERA5_LAND': MappingProxyType(
            {
                'id': 'ERA5_LAND',
                'label': 'ECMWF ERA5-Land Nowcast',
                'var_name': 'era5land_total_precipitation',
                'typical_latency_days': 5,
            }
        ),
    }
)

FORECAST_PRODUCTS_METADATA: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        'HRES': MappingProxyType(
            {
                'id': 'HRES',
                'label': 'ECMWF IFS HRES (0.25° Open Data)',
                'precip_var': 'hres_total_precipitation',
                'temp_var': 'hres_temperature_2m',
            }
        ),
        'ECMWF_AIFS': MappingProxyType(
            {
                'id': 'ECMWF_AIFS',
                'label': 'ECMWF AIFS Single (AI Weather Model)',
                'precip_var': 'aifs_total_precipitation',
                'temp_var': 'aifs_temperature_2m',
            }
        ),
        'AIFS': MappingProxyType(
            {
                'id': 'AIFS',
                'label': 'ECMWF AIFS Single (AI Weather Model)',
                'precip_var': 'aifs_total_precipitation',
                'temp_var': 'aifs_temperature_2m',
            }
        ),
        'ECMWF_AIFS_ENS': MappingProxyType(
            {
                'id': 'ECMWF_AIFS_ENS',
                'label': 'ECMWF AIFS Ensemble Mean (51-Member)',
                'precip_var': 'aifs_ens_total_precipitation_mean',
                'temp_var': 'aifs_ens_temperature_2m_mean',
            }
        ),
        'AIFS_ENS': MappingProxyType(
            {
                'id': 'AIFS_ENS',
                'label': 'ECMWF AIFS Ensemble Mean (51-Member)',
                'precip_var': 'aifs_ens_total_precipitation_mean',
                'temp_var': 'aifs_ens_temperature_2m_mean',
            }
        ),
        'NOAA_GFS': MappingProxyType(
            {
                'id': 'NOAA_GFS',
                'label': 'NOAA GFS (Global Forecast System)',
                'precip_var': 'gfs_total_precipitation',
                'temp_var': 'gfs_temperature_2m',
            }
        ),
        'GFS': MappingProxyType(
            {
                'id': 'GFS',
                'label': 'NOAA GFS (Global Forecast System)',
                'precip_var': 'gfs_total_precipitation',
                'temp_var': 'gfs_temperature_2m',
            }
        ),
        'NOAA_GEFS': MappingProxyType(
            {
                'id': 'NOAA_GEFS',
                'label': 'NOAA GEFS Ensemble Mean (31-Member)',
                'precip_var': 'gefs_total_precipitation_mean',
                'temp_var': 'gefs_temperature_2m_mean',
            }
        ),
        'GEFS': MappingProxyType(
            {
                'id': 'GEFS',
                'label': 'NOAA GEFS Ensemble Mean (31-Member)',
                'precip_var': 'gefs_total_precipitation_mean',
                'temp_var': 'gefs_temperature_2m_mean',
            }
        ),
        'ECMWF_IFS_ENS': MappingProxyType(
            {
                'id': 'ECMWF_IFS_ENS',
                'label': 'ECMWF IFS Ensemble Mean (51-Member)',
                'precip_var': 'ifs_ens_total_precipitation_mean',
                'temp_var': 'ifs_ens_temperature_2m_mean',
            }
        ),
        'IFS_ENS': MappingProxyType(
            {
                'id': 'IFS_ENS',
                'label': 'ECMWF IFS Ensemble Mean (51-Member)',
                'precip_var': 'ifs_ens_total_precipitation_mean',
                'temp_var': 'ifs_ens_temperature_2m_mean',
            }
        ),
    }
)

_CANONICAL_PRODUCT_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        'aifs': 'aifs',
        'ecmwf_aifs': 'aifs',
        'ecmwfaifs': 'aifs',
        'aifs_ens': 'aifs_ens',
        'ecmwf_aifs_ens': 'aifs_ens',
        'ecmwfaifsens': 'aifs_ens',
        'gfs': 'gfs',
        'noaa_gfs': 'gfs',
        'noaagfs': 'gfs',
        'gefs': 'gefs',
        'noaa_gefs': 'gefs',
        'noaagefs': 'gefs',
        'ifs_ens': 'ifs_ens',
        'ecmwf_ifs_ens': 'ifs_ens',
        'ecmwfifsens': 'ifs_ens',
        'dynamical_imerg': 'dynamical_imerg',
        'dynamicalimerg': 'dynamical_imerg',
        'era5_land': 'era5_land',
        'era5land': 'era5_land',
        'hres': 'hres',
        'graphcast': 'graphcast',
        'imerg': 'imerg',
        'cpc': 'cpc',
    }
)

# Longest-first so compound prefixes match before shorter prefixes.
_KNOWN_PRODUCT_PREFIXES: tuple[str, ...] = (
    'dynamical_imerg_',
    'graphcast_',
    'era5land_',
    'era5_land_',
    'aifs_ens_',
    'ifs_ens_',
    'imerg_',
    'hres_',
    'aifs_',
    'gefs_',
    'gfs_',
    'cpc_',
)

_EXCLUDED_FALLBACK_SUFFIXES: tuple[str, ...] = (
    '_std',
    '_min',
    '_max',
    '_min_mean',
    '_max_mean',
    '_p10',
    '_p50',
    '_p90',
    '_ensemble',
)
_EXCLUDED_MISSING_SUFFIXES: tuple[str, ...] = (
    '_missing_fraction',
    '_missing_fraction_ensemble',
)


def _normalize_product_name(name: str) -> str:
    """Return canonical lowercase product key using the unified alias table."""
    raw = str(name or '').strip().lower().replace('-', '_')
    if raw in _CANONICAL_PRODUCT_ALIASES:
        return _CANONICAL_PRODUCT_ALIASES[raw]
    compact = raw.replace('_', '')
    return _CANONICAL_PRODUCT_ALIASES.get(compact, raw)


def _is_compatible_summary_var(
    da: xr.DataArray,
    var_name: str,
    *,
    has_basin_dim: bool,
) -> bool:
    """Return True if ``da`` is a non-4D, non-missing-fraction summary array."""
    lower = var_name.lower()
    if lower.endswith(_EXCLUDED_MISSING_SUFFIXES):
        return False
    if 'ensemble_member' in da.dims or lower.endswith('_ensemble'):
        return False
    eff_ndim = (
        da.ndim - 1 if (has_basin_dim and 'basin' in da.dims) else da.ndim
    )
    return eff_ndim <= _NDIM_2D


def _pick_fallback_var(
    var_names: Sequence[str],
    *,
    kind: str,
) -> str | None:
    """Pick preferred precip or temp variable, excluding stats/dewpoint."""
    candidates: list[str] = []
    for var_name in var_names:
        lower = var_name.lower()
        if 'dewpoint' in lower or lower.endswith(_EXCLUDED_FALLBACK_SUFFIXES):
            continue
        is_match = (
            kind == 'precip' and ('precipitation' in lower or 'precip' in lower)
        ) or (
            kind == 'temp'
            and ('temperature' in lower or lower.endswith('_temp'))
        )
        if is_match:
            candidates.append(var_name)
    if not candidates:
        return None
    mean_cand = next(
        (v for v in candidates if v.lower().endswith('_mean')), None
    )
    return mean_cand if mean_cand is not None else candidates[0]


_VARIABLE_DESCRIPTORS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        'precip',
        'precipitation',
        'mm/day',
        'Total Precipitation (mm/day)',
        'bar',
    ),
    ('dewpoint', 'dewpoint', '°C', '2m Dewpoint Temperature (°C)', 'line'),
    ('temperature', 'temperature', '°C', '2m Air Temperature (°C)', 'line'),
    (
        'solar_radiation',
        'solar_radiation',
        'W/m²',
        'Surface Net Solar Radiation (W/m²)',
        'line',
    ),
    (
        'thermal_radiation',
        'thermal_radiation',
        'W/m²',
        'Surface Net Thermal Radiation (W/m²)',
        'line',
    ),
    ('pressure', 'pressure', 'kPa', 'Surface Pressure (kPa)', 'line'),
    ('humidity', 'humidity', 'kg/kg', 'Specific Humidity (kg/kg)', 'line'),
    (
        'u_component_of_wind',
        'wind_u',
        'm/s',
        '10m U-Wind Component (m/s)',
        'line',
    ),
    (
        'v_component_of_wind',
        'wind_v',
        'm/s',
        '10m V-Wind Component (m/s)',
        'line',
    ),
    (
        'num_stations',
        'stations',
        'count',
        'Reporting Gauge Stations (count)',
        'bar',
    ),
)

_MODEL_CACHE_LOCK = threading.Lock()
_MAX_MODEL_CACHE_ENTRIES = 8
_MODEL_CACHE: dict[str, dict[str, Any]] = {}
_ZARR_CACHE_LOCK = threading.Lock()
_ZARR_META_CACHE: dict[tuple[str, int, int, int], dict[str, Any]] = {}
_ZARR_WINDOW_CACHE: dict[
    tuple[tuple[str, int, int, int], str, str, int], xr.Dataset
] = {}
_MAX_ZARR_CACHE_ENTRIES = 64
_MAX_USER_STATE_ENTRIES = 64
_ASSIMILATION_SYNC_LOCK = threading.Lock()
_OBSERVED_STREAMFLOW_FORECAST_PAD_DAYS = 7

_ALL_REALTIME_PRODUCTS: tuple[str, ...] = (
    'HRES',
    'IMERG',
    'CPC',
    'AIFS',
    'AIFS_ENS',
    'GFS',
    'GEFS',
    'IFS_ENS',
    'DYNAMICAL_IMERG',
)
_FETCH_PROGRESS_LOCK = threading.Lock()
_FETCH_PROGRESS_BY_USER: dict[str, dict[str, Any]] = {}
_FETCH_CANCEL_EVENTS: dict[str, threading.Event] = {}
_RUN_PROGRESS_LOCK = threading.Lock()
_RUN_PROGRESS_BY_USER: dict[str, dict[str, Any]] = {}
_DA_PROGRESS_LOCK = threading.Lock()
_DA_PROGRESS_BY_USER: dict[str, dict[str, Any]] = {}
_DA_CANCEL_EVENTS: dict[str, threading.Event] = {}
_DA_SESSION_LOCK = threading.Lock()
_DA_SESSIONS_BY_KEY: dict[tuple[str, str, str, str], dict[str, Any]] = {}
# Most recent (user, basin, model, issue date) Variational DA sessions kept
# in memory for Continue / branch-from-step; the oldest is evicted first.
_MAX_DA_SESSIONS = 16
_FETCH_THREAD_LOCAL = threading.local()
_TQDM_PATCH_LOCK = threading.Lock()
_TQDM_PATCH_REFCOUNT = 0
_ORIG_TQDM_CLASS: Any = tqdm_mod.std.tqdm
_ORIG_TQDM_TOP: Any = tqdm_mod.tqdm
_ORIG_TQDM_STD: Any = tqdm_mod.std.tqdm


class _WeakLockHolder:
    """Weak-referenceable container wrapping a per-user ``threading.Lock``."""

    __slots__ = ('__weakref__', 'lock')

    def __init__(self) -> None:
        self.lock = threading.Lock()


_USER_FETCH_LOCKS_GUARD = threading.Lock()
_USER_FETCH_LOCKS: weakref.WeakValueDictionary[str, _WeakLockHolder] = (
    weakref.WeakValueDictionary()
)


@contextlib.contextmanager
def _user_fetch_lock(user_key: str) -> Iterator[None]:
    """Serialize concurrent real-time forcing fetches for the same user."""
    with _USER_FETCH_LOCKS_GUARD:
        holder = _USER_FETCH_LOCKS.get(user_key)
        if holder is None:
            holder = _WeakLockHolder()
            _USER_FETCH_LOCKS[user_key] = holder
    with holder.lock:
        yield


class RealtimeFetchCancelledError(RuntimeError):
    """Raised when an active real-time forcing download is stopped."""


@dataclasses.dataclass(frozen=True)
class OverrideConfig:
    """Normalized What-If override configuration."""

    precip_overrides: dict[str, float] = dataclasses.field(default_factory=dict)
    temp_overrides: dict[str, float] = dataclasses.field(default_factory=dict)
    product_overrides: dict[str, dict[str, dict[str, float]]] = (
        dataclasses.field(default_factory=dict)
    )
    is_what_if: bool = False

    @property
    def has_any(self) -> bool:
        """Return True if any precip, temp, or product override is present."""
        return bool(
            self.precip_overrides
            or self.temp_overrides
            or self.product_overrides
        )


@dataclasses.dataclass(frozen=True)
class ProductSliceContext:
    """Context for extracting nowcast/forecast series from a Zarr dataset."""

    prod_name: str
    store_path: Path
    sub: xr.Dataset
    all_vars: list[str]
    variables_meta: list[dict[str, Any]]
    nowcast_dates: pd.DatetimeIndex
    t0: pd.Timestamp


@dataclasses.dataclass(frozen=True)
class TensorBuildContext:
    """Context for building scaled PyTorch feature tensors for one catchment."""

    catchment_id: str
    hindcast_dates: pd.DatetimeIndex
    forecast_dates: pd.DatetimeIndex
    t0: pd.Timestamp
    scaler: Scaler
    overrides: OverrideConfig


@dataclasses.dataclass(frozen=True)
class VariationalDAParams:
    """Validated, immutable hyperparameters for latent variational DA."""

    window_days: int
    regularization_weight: float
    initial_learning_rate: float
    epochs: int
    loss: str
    assimilation_components: list[str] | dict[str, dict[str, float]]
    component_names: tuple[str, ...]
    clip_gradient_norm: float | None
    early_stopping_tolerance: float | None
    continue_session: bool
    reset: bool
    from_step: int | None


def _clean_float(val: object) -> float | None:
    """Convert a numeric value to a Python float, turning NaN/Inf into None."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, np.ndarray):
        if val.size != 1:
            return None
        val = val.item()
    if not isinstance(val, (int, float, np.number)):
        return None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    return round(fval, 4)


def _format_date_str(ts: str | pd.Timestamp | np.datetime64) -> str:
    """Format a timestamp-like object as ``YYYY-MM-DD``."""
    return pd.Timestamp(ts).strftime('%Y-%m-%d')


def get_state_file_path(
    username: str | None,
    catchment_id: str,
    model_id: str = _DEFAULT_MODEL_ID,
) -> Path:
    """Return the canonical ``.npz`` state file path for a catchment."""
    pm = profile_manager.get_profile_manager()
    safe_cid = _sanitize_catchment_filename_token(catchment_id)
    safe_mid = _sanitize_catchment_filename_token(model_id)
    states_dir = pm.get_model_states_dir(username)
    return states_dir / f'{safe_cid}_{safe_mid}_state.npz'


def inspect_saved_state(
    username: str | None,
    catchment_id: str,
    model_id: str = _DEFAULT_MODEL_ID,
) -> dict[str, Any]:
    """Read metadata (including ``date``) from a saved ``.npz`` state file."""
    state_path = get_state_file_path(username, catchment_id, model_id=model_id)
    empty: dict[str, Any] = {
        'exists': False,
        'state_path': str(state_path),
        'state_date': None,
        'hidden_shape': None,
    }
    if (
        is_link_or_junction(state_path)
        or not state_path.is_file()
        or state_path.stat().st_size == 0
    ):
        return empty
    try:
        resolved = assert_no_symlink_components(state_path, label='state file')
        fd = open_nofollow_regular_fd(resolved)
        with (
            os.fdopen(fd, 'rb') as fh,
            np.load(fh, allow_pickle=False) as data,
        ):
            files = set(data.files)
            state_date = str(data['date'].item()) if 'date' in files else None
            h_key = (
                'h_n'
                if 'h_n' in files
                else ('h_hindcast' if 'h_hindcast' in files else None)
            )
            h_shape = list(data[h_key].shape) if h_key is not None else None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        logger.warning(
            'Ignoring unreadable or corrupt saved state file %s: %s',
            state_path,
            exc,
        )
        return empty
    return {
        'exists': True,
        'state_path': str(state_path),
        'state_date': state_date,
        'hidden_shape': h_shape,
    }


_DAILY_FORECAST_TTL_SECONDS: float = 4 * 3600.0


def get_daily_forecast_cache_path(
    username: str | None,
    catchment_id: str,
    model_id: str = _DEFAULT_MODEL_ID,
) -> Path:
    """Return the per-basin cached daily forecast JSON path."""
    pm = profile_manager.get_profile_manager()
    safe_cid = _sanitize_catchment_filename_token(catchment_id)
    safe_mid = _sanitize_catchment_filename_token(model_id)
    cache_dir = pm.get_profile_dir(username) / 'forecasts' / 'daily_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f'{safe_cid}_{safe_mid}_forecast.json'


def load_cached_daily_forecast(  # noqa: PLR0911
    username: str | None,
    catchment_id: str,
    model_id: str = _DEFAULT_MODEL_ID,
    *,
    ttl_seconds: float = _DAILY_FORECAST_TTL_SECONDS,
) -> dict[str, Any] | None:
    """Load cached daily forecast for ``catchment_id``, clearing if expired."""
    if not catchment_id:
        return None
    cache_path = get_daily_forecast_cache_path(
        username=username, catchment_id=catchment_id, model_id=model_id
    )
    if (
        is_link_or_junction(cache_path)
        or not cache_path.is_file()
        or cache_path.stat().st_size == 0
    ):
        return None
    try:
        resolved = assert_no_symlink_components(
            cache_path, label='forecast cache'
        )
        payload = json.loads(_read_text_nofollow(resolved))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    now = time.time()
    cached_at = _clean_float(payload.get('cached_at_unix'))
    if cached_at is None:
        try:
            cached_at = float(cache_path.stat().st_mtime)
        except OSError:
            return None
    if ttl_seconds <= 0.0 or (now - cached_at) > float(ttl_seconds):
        with contextlib.suppress(OSError):
            cache_path.unlink(missing_ok=True)
        return None

    payload['cached_at_unix'] = round(cached_at, 3)
    payload['expires_at_unix'] = round(cached_at + float(ttl_seconds), 3)
    payload['ttl_seconds'] = round(float(ttl_seconds), 1)
    return payload


def save_cached_daily_forecast(
    username: str | None,
    catchment_id: str,
    result_payload: dict[str, Any],
    model_id: str = _DEFAULT_MODEL_ID,
    *,
    ttl_seconds: float = _DAILY_FORECAST_TTL_SECONDS,
) -> dict[str, Any]:
    """Persist daily forecast result with TTL for browser refresh restore."""
    now = time.time()
    existing = load_cached_daily_forecast(
        username=username,
        catchment_id=catchment_id,
        model_id=model_id,
        ttl_seconds=ttl_seconds,
    )
    if (
        existing is not None
        and not result_payload.get('hindcast_tail')
        and isinstance(existing.get('hindcast_tail'), list)
        and len(existing['hindcast_tail']) > 0
        and existing.get('issue_date') == result_payload.get('issue_date')
    ):
        result_payload['hindcast_tail'] = existing['hindcast_tail']

    result_payload['cached_at_unix'] = round(now, 3)
    result_payload['expires_at_unix'] = round(now + float(ttl_seconds), 3)
    result_payload['ttl_seconds'] = round(float(ttl_seconds), 1)

    cache_path = get_daily_forecast_cache_path(
        username=username, catchment_id=catchment_id, model_id=model_id
    )
    resolved_cache = assert_no_symlink_components(
        cache_path, label='forecast cache'
    )
    sanitized = _sanitize_json_payload(result_payload)
    encoded = json.dumps(sanitized, allow_nan=False)
    with atomic_write_path(resolved_cache) as tmp_path:
        tmp_path.write_text(encoded, encoding='utf-8')
    return result_payload


_MAX_SHORT_UPLOAD_POINTS = 90
_MIN_CSV_COLUMNS = 2
_MAX_CSV_COLS: int = 64
_MAX_CSV_ERR_COLS: int = 12
_MAX_CSV_ERR_COL_LEN: int = 40
_MAX_CSV_BYTES: int = 20 * 1024 * 1024
_MAX_CSV_ROWS: int = 100_000
_MAX_CSV_BASINS: int = 500
_MAX_CSV_DATE_SPAN_DAYS: int = 36_525
_ACCEPTED_BASIN_COLUMNS: tuple[str, ...] = (
    'basin',
    'basin_id',
    'catchment_id',
    'gauge_id',
    'site_no',
    'station_id',
)
_ACCEPTED_DATE_COLUMNS: tuple[str, ...] = (
    'date',
    'datetime',
    'timestamp',
    'time',
    'valid_time',
    'day',
)
_ACCEPTED_FLOW_COLUMNS: tuple[str, ...] = (
    'streamflow',
    'discharge_cms',
    'streamflow_cms',
    'discharge',
    'q_cms',
    'flow_cms',
    'q',
    'flow',
    'obs',
    'value',
)
_MISSING_VALUE_TOKENS: frozenset[str] = frozenset(
    {
        '',
        'na',
        'nan',
        'null',
        'none',
        '-999',
        '-999.0',
        '-9999',
        '-9999.0',
        '-99999',
        '-99999.0',
    }
)
_SENTINEL_NEGATIVE_TOKENS: frozenset[str] = frozenset(
    {'-999', '-999.0', '-9999', '-9999.0', '-99999', '-99999.0'}
)
_ISO_DATE_PREFIX_RE = re.compile(
    r'^(\d{4})[-/](\d{2})[-/](\d{2})'
    r'(?:[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$'
)
_FLOAT_TOKEN_RE = re.compile(
    r'^[+-]?(?:(?:\d+\.?\d*)|(?:\.\d+))(?:[eE][+-]?\d+)?$'
)
_MONTHS_PER_YEAR = 12


def _sanitize_catchment_filename_token(catchment_id: str) -> str:
    """Sanitize ``catchment_id`` into a collision-free filename stem."""
    raw = str(catchment_id).strip()
    cleaned = ''.join(c for c in raw if c.isalnum() or c in ('_', '-'))
    stem = cleaned or 'basin'
    if cleaned == raw and raw:
        return stem
    digest = hashlib.sha256(raw.encode('utf-8')).hexdigest()[:8]
    return f'{stem}_{digest}'


def get_assimilation_csv_path(
    username: str | None,
    catchment_id: str,
) -> Path:
    """Return the per-basin uploaded real-time streamflow CSV path.

    Args:
        username: Target profile username (or None for active profile).
        catchment_id: Basin identifier.

    Returns:
        Filesystem ``Path`` under ``assimilation/uploads/``.
    """
    pm = profile_manager.get_profile_manager()
    safe_cid = _sanitize_catchment_filename_token(catchment_id)
    uploads_dir = pm.get_assimilation_dir(username) / 'uploads'
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return uploads_dir / f'{safe_cid}.csv'


def _clean_streamflow_value(val: object) -> float | None:
    """Validate and clean a single streamflow observation (m^3/s).

    Preserves missing/negative/non-finite values as ``None`` (``NaN``).
    """
    cleaned = _clean_float(val)
    if cleaned is None or cleaned < 0.0:
        return None
    return round(cleaned, 3)


def _parse_iso_calendar_date(raw_val: object) -> pd.Timestamp | None:
    """Parse an ISO calendar date string into a naive daily Timestamp.

    Preserves the local calendar date ``YYYY-MM-DD`` for timezone-qualified
    ISO timestamps and returns ``None`` if ``raw_val`` is not a valid ISO date.
    """
    if isinstance(raw_val, pd.Timestamp):
        ts = raw_val
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        return ts.floor('D')
    text = str(raw_val or '').strip()
    if not text:
        return None
    m = _ISO_DATE_PREFIX_RE.match(text)
    if m is None:
        return None
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= month <= _MONTHS_PER_YEAR):
        return None
    max_day = calendar.monthrange(year, month)[1]
    if not (1 <= day <= max_day):
        return None
    return pd.Timestamp(year=year, month=month, day=day)


def _normalize_iso_date_str(raw_val: object) -> str | None:
    """Normalize an ISO date or timestamp string to ``YYYY-MM-DD``."""
    ts = _parse_iso_calendar_date(raw_val)
    return _format_date_str(ts) if ts is not None else None


def is_valid_issue_date_str(requested_issue_date: str | None) -> bool:
    """Return True if ``requested_issue_date`` is None, ``'latest'``, or ISO."""
    if requested_issue_date is None:
        return True
    cleaned = str(requested_issue_date).strip()
    if not cleaned or cleaned.lower() == 'latest':
        return True
    return _parse_iso_calendar_date(cleaned) is not None


def _parse_uploaded_csv_df_points(
    df: pd.DataFrame,
    val_col: str,
) -> list[dict[str, Any]]:
    """Convert raw CSV date and discharge columns into sorted daily points."""
    points: list[dict[str, Any]] = []
    for raw_d, raw_q in zip(df['date'], df[val_col], strict=False):
        ts = _parse_iso_calendar_date(raw_d)
        if ts is None:
            continue
        q_str = str(raw_q).strip()
        q_val: float | None = None
        if q_str.lower() not in _MISSING_VALUE_TOKENS and _FLOAT_TOKEN_RE.match(
            q_str
        ):
            q_val = _clean_streamflow_value(float(q_str))
        points.append(
            {
                'date': _format_date_str(ts),
                'discharge_cms': q_val,
            }
        )
    points.sort(key=lambda item: item['date'])
    return points


def _read_uploaded_csv_points(
    csv_path: Path,
    expected_catchment_id: str | None = None,
) -> tuple[str, list[dict[str, Any]]] | None:
    """Read a normalized per-basin upload CSV into ``(basin_id, points)``."""
    if (
        is_link_or_junction(csv_path)
        or not csv_path.is_file()
        or csv_path.stat().st_size == 0
    ):
        return None
    try:
        resolved = assert_no_symlink_components(csv_path, label='upload CSV')
        raw_text = _read_text_nofollow(resolved)
    except (OSError, ValueError):
        return None
    df = pd.read_csv(io.StringIO(raw_text), dtype=str, keep_default_na=False)
    val_col = (
        next(
            (c for c in ('streamflow', 'discharge_cms') if c in df.columns),
            None,
        )
        if (not df.empty and 'date' in df.columns)
        else None
    )
    if val_col is None:
        return None
    if 'basin' in df.columns:
        basins = [str(b).strip() for b in df['basin'] if str(b).strip()]
        cid = basins[0] if basins else csv_path.stem
        if (
            expected_catchment_id is not None
            and cid != str(expected_catchment_id).strip()
        ):
            return None
    else:
        cid = (
            str(expected_catchment_id).strip()
            if expected_catchment_id
            else csv_path.stem
        )
    points = _parse_uploaded_csv_df_points(df, val_col)
    return (cid, points) if points else None


def _can_modify_assimilation_zarr(zarr_path: Path) -> bool:
    """Return True if ``zarr_path`` is missing or owned by CSV uploads."""
    if is_link_or_junction(zarr_path):
        return False
    if not zarr_path.exists():
        return True
    if not is_zarr_dir(zarr_path):
        return False
    with validate_and_open_zarr(zarr_path) as ds:
        src = ds.attrs.get('source_dataset')
        return src in (None, 'User CSV Upload')


def _sync_assimilation_zarr_from_uploads(username: str | None) -> Path | None:
    """Rebuild ``streamflow_realtime.zarr`` atomically from upload CSVs."""
    pm = profile_manager.get_profile_manager()
    uploads_dir = pm.get_assimilation_dir(username) / 'uploads'
    zarr_path = pm.get_assimilation_zarr_path(username)

    with _ASSIMILATION_SYNC_LOCK:
        if not _can_modify_assimilation_zarr(zarr_path):
            return zarr_path

        basin_frames: dict[str, pd.Series] = {}
        if uploads_dir.is_dir():
            for csv_path in sorted(uploads_dir.glob('*.csv')):
                parsed = _read_uploaded_csv_points(csv_path)
                if parsed is not None:
                    cid, pts = parsed
                    s = pd.Series(
                        [
                            np.nan
                            if pt['discharge_cms'] is None
                            else float(pt['discharge_cms'])
                            for pt in pts
                        ],
                        index=pd.DatetimeIndex([pt['date'] for pt in pts]),
                        dtype=np.float32,
                    )
                    basin_frames[cid] = s[~s.index.duplicated(keep='last')]

        if not basin_frames:
            if zarr_path.exists() and not is_link_or_junction(zarr_path):
                resolved_z = assert_no_symlink_components(
                    zarr_path, label='assimilation Zarr'
                )
                shutil.rmtree(resolved_z)
                profile_manager.invalidate_zarr_inspect_cache(resolved_z)
            return None

        all_basins = sorted(basin_frames.keys())
        min_dt = min(s.index.min() for s in basin_frames.values())
        max_dt = max(s.index.max() for s in basin_frames.values())
        if int((max_dt - min_dt).days) > _MAX_CSV_DATE_SPAN_DAYS:
            raise ValueError(
                'Uploaded streamflow date span exceeds maximum allowed range '
                '(100 years).'
            )
        date_index = pd.date_range(min_dt, max_dt, freq='D')
        arr = np.full(
            (len(all_basins), len(date_index)),
            np.nan,
            dtype=np.float32,
        )
        for b_idx, cid in enumerate(all_basins):
            s_reindexed = basin_frames[cid].reindex(date_index)
            arr[b_idx, :] = s_reindexed.to_numpy(dtype=np.float32)

        ds = xr.Dataset(
            {'streamflow': (('basin', 'date'), arr)},
            coords={'basin': all_basins, 'date': date_index.to_numpy()},
            attrs={
                'title': 'Uploaded Real-Time Streamflow Observations',
                'source_dataset': 'User CSV Upload',
                'temporal_resolution': '1D',
                'units': 'm^3/s',
            },
        )
        atomic_write_zarr_v2(
            ds,
            zarr_path,
            chunk_spec={
                'basin': len(all_basins),
                'date': min(_DEFAULT_SPINUP_DAYS, len(date_index)),
            },
        )
        return zarr_path


def _load_points_from_zarr(
    username: str | None, catchment_id: str
) -> list[dict[str, Any]]:
    """Read uploaded streamflow points from Zarr store fallback."""
    pm = profile_manager.get_profile_manager()
    zarr_path = pm.get_assimilation_zarr_path(username)
    if is_link_or_junction(zarr_path) or not is_zarr_dir(zarr_path):
        return []
    with validate_and_open_zarr(zarr_path) as ds:
        bkey = _find_basin_key_in_ds(ds, catchment_id)
        if bkey is None or 'date' not in ds.coords:
            return []
        sub = ds.sel(basin=bkey)
        v_name = next(
            (
                str(v)
                for v in ('streamflow', 'discharge_cms', 'q_cms')
                if v in sub.data_vars
            ),
            None,
        )
        if v_name is None:
            return []
        s_dates = pd.to_datetime(sub['date'].to_numpy()).floor('D')
        s_vals = sub[v_name].to_numpy()
    return [
        {
            'date': _format_date_str(d_val),
            'discharge_cms': _clean_streamflow_value(q_val),
        }
        for d_val, q_val in zip(s_dates, s_vals, strict=False)
    ]


def load_realtime_streamflow_series(
    username: str | None,
    catchment_id: str,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    *,
    max_points: int | None = _MAX_SHORT_UPLOAD_POINTS,
) -> list[dict[str, Any]]:
    """Load uploaded real-time streamflow observations for ``catchment_id``.

    Args:
        username: Target profile username (or None for active profile).
        catchment_id: Basin identifier to load.
        start_date: Optional inclusive lower date bound (``YYYY-MM-DD``).
        end_date: Optional inclusive upper date bound (``YYYY-MM-DD``).
        max_points: Maximum trailing points returned when no date window is
            specified (pass ``None`` to return all points).

    Returns:
        Sorted list of ``{'date': str, 'discharge_cms': float | None}``.
    """
    if not catchment_id:
        return []
    cid_clean = str(catchment_id).strip()
    csv_path = get_assimilation_csv_path(username, cid_clean)
    parsed = _read_uploaded_csv_points(
        csv_path,
        expected_catchment_id=cid_clean,
    )
    if parsed is not None:
        points = parsed[1]
    else:
        points = _load_points_from_zarr(username, cid_clean)

    points.sort(key=lambda item: item['date'])
    if not points:
        return []

    if start_date is not None or end_date is not None:
        start_str = _format_date_str(start_date) if start_date else None
        end_str = _format_date_str(end_date) if end_date else None
        return [
            pt
            for pt in points
            if (start_str is None or pt['date'] >= start_str)
            and (end_str is None or pt['date'] <= end_str)
        ]

    if max_points is not None and max_points > 0:
        return points[-max_points:]
    return points


def _format_csv_cols_preview(cols: Sequence[str]) -> str:
    """Format a bounded, length-capped preview of uploaded CSV headers."""
    shown = [
        c
        if len(c) <= _MAX_CSV_ERR_COL_LEN
        else f'{c[: _MAX_CSV_ERR_COL_LEN - 3]}...'
        for c in cols[:_MAX_CSV_ERR_COLS]
    ]
    suffix = (
        f' (+{len(cols) - _MAX_CSV_ERR_COLS} more)'
        if len(cols) > _MAX_CSV_ERR_COLS
        else ''
    )
    return f'{shown}{suffix}'


def _detect_csv_columns_result(
    df: pd.DataFrame,
) -> tuple[tuple[str | None, str, str] | None, str | None]:
    """Identify ``(basin_col, date_col, flow_col)`` from header names."""
    cols = [str(c) for c in df.columns]
    if len(cols) < _MIN_CSV_COLUMNS:
        msg = (
            'Uploaded CSV must contain at least 2 columns (date and '
            'streamflow).'
        )
        return None, msg
    if len(cols) > _MAX_CSV_COLS:
        msg = (
            'Uploaded CSV exceeds maximum allowed column count '
            f'({_MAX_CSV_COLS} columns).'
        )
        return None, msg

    lower_to_col = {c.strip().lower(): c for c in cols}

    basin_col = next(
        (
            lower_to_col[cand]
            for cand in _ACCEPTED_BASIN_COLUMNS
            if cand in lower_to_col
        ),
        None,
    )

    date_col = next(
        (
            lower_to_col[cand]
            for cand in _ACCEPTED_DATE_COLUMNS
            if cand in lower_to_col and lower_to_col[cand] != basin_col
        ),
        None,
    )
    if date_col is None:
        msg = (
            'Could not find a recognized date column in '
            f'{_format_csv_cols_preview(cols)}. '
            f'Accepted date headers: {list(_ACCEPTED_DATE_COLUMNS)}.'
        )
        return None, msg

    flow_col = next(
        (
            lower_to_col[cand]
            for cand in _ACCEPTED_FLOW_COLUMNS
            if cand in lower_to_col
            and lower_to_col[cand] not in (basin_col, date_col)
        ),
        None,
    )
    if flow_col is None:
        msg = (
            'Could not find a recognized streamflow column in '
            f'{_format_csv_cols_preview(cols)}. '
            f'Accepted streamflow headers: {list(_ACCEPTED_FLOW_COLUMNS)}.'
        )
        return None, msg

    return (basin_col, date_col, flow_col), None


def _parse_flow_token(
    raw_flow_str: str,
    row_idx: int,
    flow_col: str,
) -> tuple[float, str, str | None]:
    """Parse a single CSV streamflow token into ``(val, kind, err_msg)``."""
    lower_flow = raw_flow_str.lower()
    if lower_flow in _MISSING_VALUE_TOKENS:
        kind = (
            'negative'
            if lower_flow in _SENTINEL_NEGATIVE_TOKENS
            else 'nonfinite'
        )
        return np.nan, kind, None
    if not _FLOAT_TOKEN_RE.match(raw_flow_str):
        msg = (
            f'Invalid numeric streamflow value {raw_flow_str!r} at row '
            f"{row_idx + 1} in column '{flow_col}'."
        )
        return np.nan, 'error', msg
    parsed_float = float(raw_flow_str)
    if not math.isfinite(parsed_float):
        return np.nan, 'nonfinite', None
    if parsed_float < 0.0:
        return np.nan, 'negative', None
    return round(parsed_float, 3), 'valid', None


def _validate_csv_row_id_and_date(  # noqa: PLR0913
    *,
    row_idx: int,
    cid_val: str,
    basin_col: str | None,
    raw_date_str: str,
    date_col: str,
    rows_by_basin: Mapping[str, Any],
    min_ts: pd.Timestamp | None,
    max_ts: pd.Timestamp | None,
) -> tuple[
    pd.Timestamp | None,
    pd.Timestamp | None,
    pd.Timestamp | None,
    str | None,
]:
    """Validate one row's basin ID, ISO date, basin cap, and date-span cap."""
    if not cid_val:
        err = (
            f'Missing basin identifier at row {row_idx + 1} in '
            f"column '{basin_col}'."
        )
        return None, min_ts, max_ts, err
    if cid_val not in rows_by_basin and len(rows_by_basin) >= _MAX_CSV_BASINS:
        err = (
            'Uploaded CSV exceeds maximum allowed basin count '
            f'({_MAX_CSV_BASINS} basins).'
        )
        return None, min_ts, max_ts, err
    ts = _parse_iso_calendar_date(raw_date_str)
    if ts is None:
        err = (
            f'Could not parse date {raw_date_str!r} at row {row_idx + 1} '
            f"in column '{date_col}'. Expected YYYY-MM-DD."
        )
        return None, min_ts, max_ts, err
    new_min = ts if min_ts is None or ts < min_ts else min_ts
    new_max = ts if max_ts is None or ts > max_ts else max_ts
    if int((new_max - new_min).days) > _MAX_CSV_DATE_SPAN_DAYS:
        err = (
            'Uploaded CSV date span exceeds maximum allowed range (100 years).'
        )
        return None, new_min, new_max, err
    return ts, new_min, new_max, None


def _parse_streamflow_rows(
    df: pd.DataFrame,
    basin_col: str | None,
    date_col: str,
    flow_col: str,
    fallback_cid: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse validated CSV rows into per-basin ``(date, flow)`` lists."""
    rows_by_basin: dict[str, list[tuple[str, float]]] = {}
    seen_dates_by_basin: dict[str, set[str]] = {}
    dup_dates_by_basin: dict[str, list[str]] = {}
    counts = {'nonfinite': 0, 'negative': 0, 'valid': 0}
    min_ts: pd.Timestamp | None = None
    max_ts: pd.Timestamp | None = None

    for row_idx in range(len(df)):
        cid_val = (
            str(df[basin_col].iloc[row_idx]).strip()
            if basin_col is not None
            else fallback_cid
        )
        raw_date_str = str(df[date_col].iloc[row_idx]).strip()
        ts, min_ts, max_ts, row_err = _validate_csv_row_id_and_date(
            row_idx=row_idx,
            cid_val=cid_val,
            basin_col=basin_col,
            raw_date_str=raw_date_str,
            date_col=date_col,
            rows_by_basin=rows_by_basin,
            min_ts=min_ts,
            max_ts=max_ts,
        )
        if row_err is not None or ts is None:
            return None, row_err
        date_str = _format_date_str(ts)

        seen_set = seen_dates_by_basin.setdefault(cid_val, set())
        if date_str in seen_set:
            dups = dup_dates_by_basin.setdefault(cid_val, [])
            if date_str not in dups:
                dups.append(date_str)
        seen_set.add(date_str)

        raw_flow_str = str(df[flow_col].iloc[row_idx]).strip()
        flow_val, kind, flow_err = _parse_flow_token(
            raw_flow_str,
            row_idx,
            flow_col,
        )
        if flow_err is not None:
            return None, flow_err
        counts[kind] += 1
        rows_by_basin.setdefault(cid_val, []).append((date_str, flow_val))

    if dup_dates_by_basin:
        first_cid, dup_list = next(iter(dup_dates_by_basin.items()))
        err = (
            f"Uploaded CSV contains duplicate dates for basin '{first_cid}': "
            f'{dup_list}. Provide one daily observation per date.'
        )
        return None, err

    if counts['valid'] == 0:
        err = (
            f"Uploaded CSV column '{flow_col}' contains no valid non-negative "
            'streamflow observations.'
        )
        return None, err

    return (
        {
            'basin_col': basin_col,
            'date_col': date_col,
            'flow_col': flow_col,
            'rows_by_basin': rows_by_basin,
            'n_rows_in': len(df),
            'n_dropped_dates': 0,
            'n_nonfinite': counts['nonfinite'],
            'n_negative': counts['negative'],
        },
        None,
    )


def _read_bounded_streamflow_csv_df(
    csv_content: str,
) -> tuple[pd.DataFrame | None, str | None]:
    """Validate raw CSV byte/row caps and parse into a string DataFrame."""
    err_msg: str | None = None
    raw_text = (csv_content or '').strip()
    if len((csv_content or '').encode('utf-8')) > _MAX_CSV_BYTES:
        err_msg = 'Uploaded CSV exceeds maximum allowed size (20 MiB).'
    elif not raw_text:
        err_msg = 'Uploaded CSV file is empty.'
    else:
        non_empty_lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        if len(non_empty_lines) < _MIN_CSV_COLUMNS:
            err_msg = 'Uploaded CSV contains no data rows.'
        elif len(non_empty_lines) - 1 > _MAX_CSV_ROWS:
            err_msg = (
                'Uploaded CSV exceeds maximum allowed row count '
                f'({_MAX_CSV_ROWS:,} rows).'
            )
    if err_msg is not None:
        return None, err_msg
    try:
        df = pd.read_csv(
            io.StringIO(raw_text),
            dtype=str,
            keep_default_na=False,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        return None, f'Could not parse uploaded CSV: {exc}'
    if df.empty or len(df) > _MAX_CSV_ROWS:
        msg = (
            'Uploaded CSV contains no data rows.'
            if df.empty
            else (
                'Uploaded CSV exceeds maximum allowed row count '
                f'({_MAX_CSV_ROWS:,} rows).'
            )
        )
        return None, msg
    return df, None


def _parse_and_validate_streamflow_csv(
    csv_content: str,
    catchment_id: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate and parse raw CSV text into per-basin streamflow tables."""
    df, read_err = _read_bounded_streamflow_csv_df(csv_content)
    if read_err is not None or df is None:
        return None, read_err

    cols_res, cols_err = _detect_csv_columns_result(df)
    if cols_err is not None or cols_res is None:
        return None, cols_err
    basin_col, date_col, flow_col = cols_res

    fallback_cid = str(catchment_id or '').strip()
    if basin_col is None and not fallback_cid:
        err = (
            'A catchment_id is required when the CSV does not include a '
            'basin column.'
        )
        return None, err

    return _parse_streamflow_rows(
        df=df,
        basin_col=basin_col,
        date_col=date_col,
        flow_col=flow_col,
        fallback_cid=fallback_cid,
    )


def validate_streamflow_csv_request(
    csv_content: str,
    catchment_id: str | None = None,
) -> str | None:
    """Validate CSV upload parameters and return an error message or None."""
    _, err = _parse_and_validate_streamflow_csv(csv_content, catchment_id)
    return err


def upload_realtime_streamflow_csv(
    username: str | None,
    catchment_id: str | None,
    csv_content: str,
    filename: str = 'streamflow.csv',
) -> dict[str, Any]:
    """Parse, validate, and store an uploaded real-time streamflow CSV.

    Args:
        username: Target profile username (or None for active profile).
        catchment_id: Default catchment ID when the CSV has no ``basin`` column.
        csv_content: Raw UTF-8 CSV content string.
        filename: Original uploaded filename.

    Returns:
        Dictionary summarizing uploaded rows, date bounds, and updated status.

    Raises:
        ValueError: If the CSV is empty, missing required headers, contains
            unparseable dates/numbers, duplicate dates, or no valid values.
    """
    parsed, err = _parse_and_validate_streamflow_csv(csv_content, catchment_id)
    if err is not None or parsed is None:
        raise ValueError(err or 'Invalid streamflow CSV.')

    date_col: str = parsed['date_col']
    flow_col: str = parsed['flow_col']
    rows_by_basin: dict[str, list[tuple[str, float]]] = parsed['rows_by_basin']

    updated_basins: list[str] = []
    for cid_str in sorted(rows_by_basin.keys()):
        sorted_rows = sorted(rows_by_basin[cid_str], key=lambda item: item[0])
        daily = pd.DataFrame(
            {
                'basin': [cid_str] * len(sorted_rows),
                'date': [r[0] for r in sorted_rows],
                'streamflow': [r[1] for r in sorted_rows],
            }
        )
        out_csv = assert_no_symlink_components(
            get_assimilation_csv_path(username, cid_str),
            label='upload CSV',
        )
        with atomic_write_path(out_csv) as tmp_csv:
            daily.to_csv(tmp_csv, index=False)
        updated_basins.append(cid_str)

    zarr_path = _sync_assimilation_zarr_from_uploads(username)
    with _DA_SESSION_LOCK:
        _DA_SESSIONS_BY_KEY.clear()
    target_cid = (
        str(catchment_id).strip()
        if (catchment_id and str(catchment_id).strip() in updated_basins)
        else updated_basins[0]
    )
    full_series = load_realtime_streamflow_series(
        username,
        target_cid,
        max_points=None,
    )
    series_for_target = full_series[-_MAX_SHORT_UPLOAD_POINTS:]
    truncated = len(full_series) > len(series_for_target)
    valid_count = sum(
        1 for pt in full_series if pt['discharge_cms'] is not None
    )
    observed_by_id = {
        cid: load_realtime_streamflow_series(username, cid)
        for cid in updated_basins
    }

    status_payload = get_realtime_status(
        username=username,
        catchment_id=target_cid,
    )
    start_date_str = full_series[0]['date'] if full_series else None
    end_date_str = full_series[-1]['date'] if full_series else None
    return {
        'status': 'success',
        'username': username,
        'catchment_id': target_cid,
        'basins_updated': updated_basins,
        'filename': str(filename or 'streamflow.csv'),
        'date_column': date_col,
        'streamflow_column': flow_col,
        'row_count': len(full_series),
        'total_points': len(full_series),
        'returned_points': len(series_for_target),
        'truncated': truncated,
        'valid_count': valid_count,
        'n_rows_in': parsed['n_rows_in'],
        'n_dropped_dates': parsed['n_dropped_dates'],
        'n_nonfinite': parsed['n_nonfinite'],
        'n_negative': parsed['n_negative'],
        'start_date': start_date_str,
        'end_date': end_date_str,
        'message': (
            f'Loaded {valid_count}/{len(full_series)} valid obs '
            f'({start_date_str} → {end_date_str})'
        ),
        'observed_streamflow': series_for_target,
        'observed_by_id': observed_by_id,
        'zarr_path': str(zarr_path) if zarr_path else None,
        'forecast_status': status_payload,
    }


def clear_realtime_streamflow_csv(
    username: str | None,
    catchment_id: str,
) -> dict[str, Any]:
    """Delete uploaded real-time streamflow CSV for ``catchment_id``.

    Args:
        username: Target profile username (or None for active profile).
        catchment_id: Basin identifier whose uploaded CSV should be removed.

    Returns:
        Dictionary with cleared ``observed_streamflow`` and refreshed status.

    Raises:
        ValueError: If ``catchment_id`` is empty.
    """
    cid_str = str(catchment_id or '').strip()
    if not cid_str:
        raise ValueError('catchment_id is required to clear streamflow data.')
    csv_path = get_assimilation_csv_path(username, cid_str)
    if csv_path.exists():
        csv_path.unlink()
    _sync_assimilation_zarr_from_uploads(username)
    with _DA_SESSION_LOCK:
        _DA_SESSIONS_BY_KEY.clear()
    status_payload = get_realtime_status(
        username=username,
        catchment_id=cid_str,
    )
    return {
        'status': 'success',
        'username': username,
        'catchment_id': cid_str,
        'observed_streamflow': [],
        'forecast_status': status_payload,
    }


_RETURN_PERIOD_KEY_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        'return_period_2',
        ('return_period_2', 'rp_2', 'rp2', 'q2', '2', '2yr', 'warning_2yr'),
    ),
    (
        'return_period_5',
        ('return_period_5', 'rp_5', 'rp5', 'q5', '5', '5yr', 'danger_5yr'),
    ),
    (
        'return_period_10',
        ('return_period_10', 'rp_10', 'rp10', 'q10', '10', '10yr'),
    ),
    (
        'return_period_20',
        (
            'return_period_20',
            'rp_20',
            'rp20',
            'q20',
            '20',
            '20yr',
            'extreme_20yr',
        ),
    ),
    (
        'return_period_25',
        ('return_period_25', 'rp_25', 'rp25', 'q25', '25', '25yr'),
    ),
    (
        'return_period_50',
        ('return_period_50', 'rp_50', 'rp50', 'q50', '50', '50yr'),
    ),
    (
        'return_period_100',
        ('return_period_100', 'rp_100', 'rp100', 'q100', '100', '100yr'),
    ),
)
_BARE_NUMERIC_RP_ALIASES: frozenset[str] = frozenset(
    {'2', '5', '10', '20', '25', '50', '100'}
)


def _extract_normalized_return_periods(
    raw_dict: dict[str, Any],
    *,
    allow_bare_numeric_keys: bool = True,
) -> dict[str, float]:
    """Normalize return period threshold keys into ``return_period_<yr>``."""
    nested = raw_dict.get('return_periods_cms') or raw_dict.get(
        'return_periods'
    )
    top_lower = {
        str(k).strip().lower(): v
        for k, v in raw_dict.items()
        if allow_bare_numeric_keys
        or str(k).strip().lower() not in _BARE_NUMERIC_RP_ALIASES
    }
    if isinstance(nested, dict):
        for k, v in nested.items():
            top_lower[str(k).strip().lower()] = v
    normalized: dict[str, float] = {}
    for canonical_key, aliases in _RETURN_PERIOD_KEY_ALIASES:
        for alias in aliases:
            if alias in top_lower:
                cleaned = _clean_float(top_lower[alias])
                if cleaned is not None and cleaned > 0.0:
                    normalized[canonical_key] = round(cleaned, 3)
                    break
    return normalized


def load_basin_return_periods(
    username: str | None,
    catchment_id: str,
) -> dict[str, float]:
    """Load return period thresholds (m^3/s) for ``catchment_id`` if present.

    Args:
        username: Target profile username (or None for active profile).
        catchment_id: Basin identifier.

    Returns:
        Dictionary mapping canonical ``return_period_<yr>`` keys to thresholds
        in m^3/s.
    """
    if not catchment_id:
        return {}
    pm = profile_manager.get_profile_manager()
    rp_path = pm.get_return_periods_path(username)
    if (
        not is_link_or_junction(rp_path)
        and rp_path.is_file()
        and rp_path.stat().st_size > 0
    ):
        try:
            resolved_rp = assert_no_symlink_components(
                rp_path, label='return periods file'
            )
            rp_data = json.loads(_read_text_nofollow(resolved_rp))
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning(
                'Ignoring unreadable or corrupt return periods file %s: %s',
                rp_path,
                exc,
            )
            rp_data = None
        if isinstance(rp_data, dict):
            entry = rp_data.get(catchment_id)
            if isinstance(entry, dict):
                normalized = _extract_normalized_return_periods(
                    entry,
                    allow_bare_numeric_keys=True,
                )
                if normalized:
                    return normalized

    for feat in pm.load_watersheds(username):
        props = feat.get('properties') or {}
        cid = str(props.get('catchment_id') or feat.get('id') or '').strip()
        if cid == catchment_id and isinstance(props, dict):
            normalized = _extract_normalized_return_periods(
                props,
                allow_bare_numeric_keys=False,
            )
            if normalized:
                return normalized
    return {}


def _discover_zarr_stores(username: str | None) -> dict[str, Path]:
    """Find all ``<PRODUCT>/timeseries.zarr`` stores in user dynamics dirs."""
    pm = profile_manager.get_profile_manager()
    stores: dict[str, Path] = {}
    for base_dir in (
        pm.get_realtime_dynamics_dir(username),
        pm.get_dynamics_dir(username),
    ):
        if not base_dir.exists() or is_link_or_junction(base_dir):
            continue
        for child in sorted(base_dir.iterdir()):
            if is_link_or_junction(child) or not child.is_dir():
                continue
            zarr_cand = child / 'timeseries.zarr'
            if (
                not is_link_or_junction(zarr_cand)
                and is_zarr_dir(zarr_cand)
                and child.name not in stores
            ):
                stores[child.name] = zarr_cand
            elif is_zarr_dir(child) and child.stem not in stores:
                stores[child.stem] = child
    return stores


@contextlib.contextmanager
def _open_zarr_self_healing(store_path: Path) -> Iterator[xr.Dataset]:
    """Validate and open ``store_path``, repairing basin dim mismatches."""
    local_path = assert_no_symlink_components(store_path, label='Zarr store')
    repair_zarr_basin_dimension_mismatch(local_path)
    with validate_and_open_zarr(local_path) as ds:
        yield ds


def _get_cached_store_meta(store_path: Path) -> dict[str, Any]:
    """Return cached basin list and issue date map for ``store_path``."""
    mkey = profile_manager.zarr_cache_signature(store_path)
    with _ZARR_CACHE_LOCK:
        cached = _ZARR_META_CACHE.get(mkey)
        if cached is not None:
            return cached
    basins: list[str] = []
    last_date_str: str | None = None
    has_lead_time = False
    try:
        with _open_zarr_self_healing(store_path) as ds:
            basins = (
                [decode_coord(b) for b in ds.coords['basin'].to_numpy()]
                if 'basin' in ds.coords
                else []
            )
            has_lead_time = 'lead_time' in ds.dims
            if 'date' in ds.coords and int(ds.sizes.get('date', 0)) > 0:
                last_raw = ds.coords['date'].to_numpy()[-1]
                if pd.isna(last_raw):
                    logger.warning(
                        'Zarr store %s ends with a NaT date coordinate; '
                        'its freshness cannot be determined.',
                        store_path,
                    )
                else:
                    last_date_str = _format_date_str(
                        pd.Timestamp(last_raw).floor('D')
                    )
    except Exception:
        logger.warning(
            'Could not read Zarr store metadata at %s',
            store_path,
            exc_info=True,
        )
        # Never cache failed opens so transient errors or repairs recover.
        return {
            'basins': [],
            'lower_map': {},
            'latest_issue_by_basin': {},
            'last_date': None,
            'has_lead_time': False,
        }
    post_mkey = profile_manager.zarr_cache_signature(store_path)
    entry: dict[str, Any] = {
        'basins': basins,
        'lower_map': {b.lower(): b for b in basins},
        'latest_issue_by_basin': {},
        'last_date': last_date_str,
        'has_lead_time': has_lead_time,
    }
    with _ZARR_CACHE_LOCK:
        existing = _ZARR_META_CACHE.get(post_mkey)
        if existing is not None:
            return existing
        _lru_set(_ZARR_META_CACHE, post_mkey, entry, _MAX_ZARR_CACHE_ENTRIES)
        return entry


def _open_cached_zarr_window(
    store_path: Path,
    nowcast_dates: pd.DatetimeIndex,
    t0: pd.Timestamp,
) -> xr.Dataset:
    """Return an in-memory Zarr Dataset sliced to ``nowcast_dates`` + ``t0``."""
    mkey = profile_manager.zarr_cache_signature(store_path)
    nc_start = _format_date_str(nowcast_dates[0]) if len(nowcast_dates) else ''
    t0_str = _format_date_str(t0)
    wkey = (mkey, nc_start, t0_str, len(nowcast_dates))
    with _ZARR_CACHE_LOCK:
        cached = _ZARR_WINDOW_CACHE.get(wkey)
        if cached is not None:
            return cached
    with _open_zarr_self_healing(store_path) as raw_ds:
        drop_vars = [
            v
            for v in raw_ds.data_vars
            if not _is_compatible_summary_var(
                raw_ds[v], str(v), has_basin_dim=True
            )
        ]
        ds = raw_ds.drop_vars(drop_vars) if drop_vars else raw_ds
        if 'date' in ds.coords:
            store_dates = pd.to_datetime(ds['date'].to_numpy()).floor('D')
            target_dates = set(pd.to_datetime(nowcast_dates).floor('D')) | {t0}
            keep_idx = [
                i for i, d in enumerate(store_dates) if d in target_dates
            ]
            ds_win = (
                ds.isel(date=keep_idx).load()
                if keep_idx
                else ds.isel(date=slice(0, 0)).load()
            )
        else:
            ds_win = ds.load()
    post_mkey = profile_manager.zarr_cache_signature(store_path)
    post_wkey = (post_mkey, nc_start, t0_str, len(nowcast_dates))
    with _ZARR_CACHE_LOCK:
        _lru_set(_ZARR_WINDOW_CACHE, post_wkey, ds_win, _MAX_ZARR_CACHE_ENTRIES)
    return ds_win


def _find_basin_key_in_ds(ds: xr.Dataset, catchment_id: str) -> str | None:
    """Match ``catchment_id`` against ``basin`` coordinate without guessing."""
    if 'basin' not in ds.coords:
        return None
    raw_coords = ds.coords['basin'].to_numpy()
    decoded = [decode_coord(b) for b in raw_coords]
    for raw_val, text_val in zip(raw_coords, decoded, strict=True):
        if text_val == catchment_id:
            return raw_val
    lower_target = catchment_id.lower()
    for raw_val, text_val in zip(raw_coords, decoded, strict=True):
        if text_val.lower() == lower_target:
            return raw_val
    return None


_LEAD_TIME_UNIT_DIVISORS: Mapping[str, float] = MappingProxyType(
    {
        'nanoseconds': _SECONDS_PER_DAY * 1e9,
        'nanosecond': _SECONDS_PER_DAY * 1e9,
        'ns': _SECONDS_PER_DAY * 1e9,
        'microseconds': _SECONDS_PER_DAY * 1e6,
        'microsecond': _SECONDS_PER_DAY * 1e6,
        'us': _SECONDS_PER_DAY * 1e6,
        'milliseconds': _SECONDS_PER_DAY * 1e3,
        'millisecond': _SECONDS_PER_DAY * 1e3,
        'ms': _SECONDS_PER_DAY * 1e3,
        'seconds': _SECONDS_PER_DAY,
        'second': _SECONDS_PER_DAY,
        'sec': _SECONDS_PER_DAY,
        's': _SECONDS_PER_DAY,
        'minutes': 1440.0,
        'minute': 1440.0,
        'min': 1440.0,
        'm': 1440.0,
        'hours': 24.0,
        'hour': 24.0,
        'hr': 24.0,
        'h': 24.0,
    }
)


def _extract_sorted_lead_time_days(
    ds: xr.Dataset,
) -> tuple[list[int], list[int]]:
    """Return sorted ``(positions, lead_days)`` for 1-indexed lead times."""
    if 'lead_time' not in ds.coords:
        n_lt = int(ds.sizes.get('lead_time', 0))
        return list(range(n_lt)), list(range(1, n_lt + 1))
    lt_coord = ds['lead_time']
    units = str(lt_coord.attrs.get('units') or '').strip().lower()
    divisor = _LEAD_TIME_UNIT_DIVISORS.get(units, 1.0)
    pairs: list[tuple[int, int]] = []
    for pos, raw_lt in enumerate(lt_coord.to_numpy()):
        if isinstance(raw_lt, (np.timedelta64, pd.Timedelta)):
            if pd.isna(raw_lt):
                continue
            lt_days = round(
                pd.Timedelta(raw_lt).total_seconds() / _SECONDS_PER_DAY
            )
        else:
            fval = float(raw_lt)
            if not math.isfinite(fval):
                continue
            lt_days = round(fval / divisor)
        if lt_days >= 1:
            pairs.append((lt_days, pos))
    pairs.sort(key=lambda item: item[0])
    return [pos for _, pos in pairs], [lt_d for lt_d, _ in pairs]


def _resolve_day1_lead_index(ds: xr.Dataset) -> int:
    """Return the integer index along ``lead_time`` corresponding to lead 1."""
    positions, lead_days = _extract_sorted_lead_time_days(ds)
    for pos, lt_day in zip(positions, lead_days, strict=True):
        if lt_day == 1:
            return pos
    return positions[0] if positions else 0


def _resolve_basin_latest_issue(
    sub: xr.Dataset,
    precip_var: str | None,
    *,
    fallback_to_last_date: bool = True,
) -> pd.Timestamp | None:
    """Resolve the latest valid forecast issue date for a single-basin slice."""
    if precip_var and 'lead_time' in sub.dims and precip_var in sub.data_vars:
        da = sub[precip_var]
        if (
            _is_compatible_summary_var(da, precip_var, has_basin_dim=False)
            and 'lead_time' in da.dims
        ):
            sorted_pos, _ = _extract_sorted_lead_time_days(sub)
            if len(sorted_pos) >= _MIN_FORECAST_LEAD_STEPS:
                fc_positions = sorted_pos[1:]
                tail_da = da.isel(date=slice(-_DEFAULT_LOOKBACK_DAYS, None))
                fc_vals = tail_da.isel(lead_time=fc_positions).to_numpy()
                valid_dates = tail_da['date'].to_numpy()[
                    (~np.isnan(fc_vals)).any(axis=-1)
                ]
                if (
                    len(valid_dates) == 0
                    and da.shape[0] > _DEFAULT_LOOKBACK_DAYS
                ):
                    fc_vals = da.isel(lead_time=fc_positions).to_numpy()
                    valid_dates = sub['date'].to_numpy()[
                        (~np.isnan(fc_vals)).any(axis=-1)
                    ]
                if len(valid_dates) > 0:
                    return (
                        pd.Timestamp(valid_dates[-1])
                        .floor('D')
                        .tz_localize(None)
                    )
                if not fallback_to_last_date:
                    return None
    dates = sub['date'].to_numpy()
    valid_dates = [d for d in dates if not pd.isna(d)]
    if valid_dates:
        return pd.Timestamp(valid_dates[-1]).floor('D').tz_localize(None)
    return None


def _extract_latest_issue_from_store(
    store_path: Path, catchment_id: str
) -> pd.Timestamp | None:
    """Return latest valid issue date for ``catchment_id`` in ``store_path``."""
    if is_link_or_junction(store_path) or not is_zarr_dir(store_path):
        return None
    meta = _get_cached_store_meta(store_path)
    bkey = (
        catchment_id
        if catchment_id in meta['basins']
        else meta['lower_map'].get(catchment_id.lower())
    )
    if bkey is None:
        return None
    latest_map: dict[str, pd.Timestamp | None] = meta['latest_issue_by_basin']
    with _ZARR_CACHE_LOCK:
        if bkey in latest_map:
            return latest_map[bkey]
    with _open_zarr_self_healing(store_path) as ds:
        if 'date' not in ds.coords:
            with _ZARR_CACHE_LOCK:
                latest_map[bkey] = None
            return None
        compatible_vars = [
            str(v)
            for v in ds.data_vars
            if _is_compatible_summary_var(ds[v], str(v), has_basin_dim=True)
        ]
        precip_var = _pick_fallback_var(compatible_vars, kind='precip')
        tail_ds = ds.isel(date=slice(-_DEFAULT_LOOKBACK_DAYS, None))
        if precip_var:
            tail_ds = tail_ds[[precip_var]].load()
        computed: dict[str, pd.Timestamp | None] = {}
        for bk in meta['basins']:
            raw_bk = _find_basin_key_in_ds(ds, bk)
            if raw_bk is None:
                continue
            res_ts = _resolve_basin_latest_issue(
                tail_ds.sel(basin=raw_bk)
                if precip_var
                else ds.sel(basin=raw_bk),
                precip_var,
                fallback_to_last_date=False,
            )
            if res_ts is None:
                res_ts = _resolve_basin_latest_issue(
                    ds.sel(basin=raw_bk),
                    precip_var,
                    fallback_to_last_date=True,
                )
            computed[bk] = res_ts
    with _ZARR_CACHE_LOCK:
        latest_map.update(computed)
        return latest_map.get(bkey)


def _find_latest_issue_date(
    username: str | None,
    catchment_id: str,
    *,
    probe_ecmwf: bool = False,
) -> pd.Timestamp | None:
    """Search forecast Zarr stores (and optionally ECMWF) for issue date."""
    stores = _discover_zarr_stores(username)
    for prod_key in (
        'HRES',
        'ECMWF_AIFS',
        'AIFS',
        'ECMWF_AIFS_ENS',
        'AIFS_ENS',
        'NOAA_GFS',
        'GFS',
        'NOAA_GEFS',
        'GEFS',
        'ECMWF_IFS_ENS',
        'IFS_ENS',
        'GRAPHCAST',
    ):
        if prod_key not in stores:
            continue
        found = _extract_latest_issue_from_store(stores[prod_key], catchment_id)
        if found is not None:
            return found

    if probe_ecmwf:
        now_utc = pd.Timestamp.now('UTC').floor('D').tz_localize(None)
        latest = find_latest_hres_open_data_date(now_utc)
        if latest is not None:
            return pd.Timestamp(latest).floor('D').tz_localize(None)
    return None


def resolve_issue_date(
    username: str | None,
    catchment_id: str,
    requested_issue_date: str | None = None,
    *,
    probe_ecmwf: bool = False,
) -> pd.Timestamp:
    """Determine the forecast issue date ``t0``.

    Raises:
        ValueError: When ``requested_issue_date`` is malformed or no valid
            forecast issue date can be resolved.
    """
    if (
        requested_issue_date
        and str(requested_issue_date).strip().lower() != 'latest'
    ):
        parsed = _parse_iso_calendar_date(requested_issue_date)
        if parsed is None:
            raise ValueError(
                f'Invalid issue_date {requested_issue_date!r}; '
                'expected YYYY-MM-DD.'
            )
        return parsed

    found = _find_latest_issue_date(
        username=username,
        catchment_id=catchment_id,
        probe_ecmwf=probe_ecmwf,
    )
    if found is not None:
        return found

    raise ValueError(
        f"No valid forecast issue date found for catchment '{catchment_id}'. "
        'Populate a forecast Zarr store or provide an explicit issue_date.'
    )


def _describe_variable(var_name: str) -> dict[str, Any]:
    """Build UI metadata (label, unit, kind, chart_type) for a Zarr variable."""
    short_name = str(var_name)
    for prefix in _KNOWN_PRODUCT_PREFIXES:
        if short_name.lower().startswith(prefix):
            short_name = short_name[len(prefix) :]
            break

    lower = short_name.lower()
    for keyword, kind, unit, label, chart_type in _VARIABLE_DESCRIPTORS:
        if keyword in lower or (
            keyword == 'temperature' and lower.startswith('temp')
        ):
            return {
                'name': var_name,
                'short_name': short_name,
                'kind': kind,
                'unit': unit,
                'label': label,
                'chart_type': chart_type,
            }
    if 'snow_depth' in lower:
        return {
            'name': var_name,
            'short_name': short_name,
            'kind': 'snow',
            'unit': 'mm',
            'label': f'{short_name.replace("_", " ").title()} (mm)',
            'chart_type': 'line',
        }
    if 'potential_evaporation' in lower:
        return {
            'name': var_name,
            'short_name': short_name,
            'kind': 'pet',
            'unit': 'mm/day',
            'label': f'{short_name.replace("_", " ").title()} (mm/day)',
            'chart_type': 'line',
        }
    return {
        'name': var_name,
        'short_name': short_name,
        'kind': 'other',
        'unit': '',
        'label': short_name.replace('_', ' ').title(),
        'chart_type': 'line',
    }


def _slice_window_var_maps(
    sub: xr.Dataset,
    var_names: Sequence[str],
    target_dates: pd.DatetimeIndex,
    *,
    lead_index: int | None = None,
) -> tuple[pd.DatetimeIndex, dict[str, dict[str, float | None]]]:
    """Slice ``sub`` on ``target_dates`` and return ``(dates, var_maps)``."""
    store_dates = pd.to_datetime(sub['date'].to_numpy()).floor('D')
    target_dates_set = set(pd.to_datetime(target_dates).floor('D'))
    keep_indices = [
        i for i, d in enumerate(store_dates) if d in target_dates_set
    ]
    if lead_index is not None:
        sub_window = (
            sub.isel(date=keep_indices, lead_time=lead_index)
            if keep_indices
            else sub.isel(date=slice(0, 0), lead_time=lead_index)
        )
    else:
        sub_window = (
            sub.isel(date=keep_indices)
            if keep_indices
            else sub.isel(date=slice(0, 0))
        )
    date_strs = [_format_date_str(store_dates[i]) for i in keep_indices]
    var_maps: dict[str, dict[str, float | None]] = {}
    for v_name in var_names:
        vals_1d = sub_window[v_name].to_numpy()
        var_maps[v_name] = {
            d_s: _clean_float(val)
            for d_s, val in zip(date_strs, vals_1d, strict=False)
        }
    return store_dates, var_maps


def _extract_nowcast_product_entry(ctx: ProductSliceContext) -> dict[str, Any]:
    """Extract nowcast series entry from a 2D ``(basin, date)`` Zarr dataset."""
    compatible_vars = [
        v
        for v in ctx.all_vars
        if v in ctx.sub.data_vars
        and _is_compatible_summary_var(ctx.sub[v], v, has_basin_dim=False)
    ]
    meta = NOWCAST_PRODUCTS_METADATA.get(ctx.prod_name, MappingProxyType({}))
    meta_var = _resolve_var_in_ds(ctx.sub, str(meta.get('var_name') or ''))
    var_name = (
        meta_var
        if meta_var in compatible_vars
        else (
            _pick_fallback_var(compatible_vars, kind='precip')
            or compatible_vars[0]
        )
    )
    t_var = _pick_fallback_var(compatible_vars, kind='temp')

    _, var_maps = _slice_window_var_maps(
        ctx.sub, compatible_vars, ctx.nowcast_dates
    )

    series_points: list[dict[str, Any]] = []
    latest_valid_date = None
    for d in ctx.nowcast_dates:
        d_str = _format_date_str(d)
        p_val = var_maps.get(var_name, {}).get(d_str)
        t_val = var_maps.get(t_var, {}).get(d_str) if t_var else None
        pt_values = {
            v_name: var_maps[v_name].get(d_str) for v_name in compatible_vars
        }
        series_points.append(
            {
                'date': d_str,
                'is_issue_date': False,
                'precip_mm': p_val,
                'temp_c': t_val,
                'temperature_c': t_val,
                'values': pt_values,
            }
        )
        if p_val is not None:
            latest_valid_date = d_str

    missing_recent_days = 0
    for pt in reversed(series_points):
        if pt['precip_mm'] is None:
            missing_recent_days += 1
        else:
            break

    return {
        'id': ctx.prod_name,
        'product': ctx.prod_name,
        'kind': 'nowcast',
        'label': meta.get('label', ctx.prod_name),
        'variable': var_name,
        'precip_var': var_name,
        'temp_var': t_var,
        'has_precip': any(pt['precip_mm'] is not None for pt in series_points),
        'has_temp': any(
            pt['temperature_c'] is not None for pt in series_points
        ),
        'variables': [
            v for v in ctx.variables_meta if v['name'] in compatible_vars
        ],
        'default_variable_mode': 'precip_and_temp',
        'zarr_path': str(ctx.store_path),
        'issue_date': _format_date_str(ctx.t0),
        'latest_valid_date': latest_valid_date,
        'trailing_latency_gap_days': missing_recent_days,
        'series': series_points,
    }


def _extract_forecast_product_entries(
    ctx: ProductSliceContext,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract day-1 hindcast and ``t0`` forecast entries from a Zarr store."""
    compatible_vars = [
        v
        for v in ctx.all_vars
        if v in ctx.sub.data_vars
        and _is_compatible_summary_var(ctx.sub[v], v, has_basin_dim=False)
    ]
    if not compatible_vars:
        return None, None
    meta = FORECAST_PRODUCTS_METADATA.get(ctx.prod_name, MappingProxyType({}))
    meta_p = _resolve_var_in_ds(ctx.sub, str(meta.get('precip_var') or ''))
    p_var = (
        meta_p
        if meta_p in compatible_vars
        else _pick_fallback_var(compatible_vars, kind='precip')
    )
    meta_t = _resolve_var_in_ds(ctx.sub, str(meta.get('temp_var') or ''))
    t_var = (
        meta_t
        if meta_t in compatible_vars
        else _pick_fallback_var(compatible_vars, kind='temp')
    )
    if not p_var or p_var not in ctx.sub.data_vars:
        return None, None

    day1_pos = _resolve_day1_lead_index(ctx.sub)
    store_dates, hc_var_maps = _slice_window_var_maps(
        ctx.sub,
        compatible_vars,
        ctx.nowcast_dates,
        lead_index=day1_pos,
    )
    variables_meta = [
        v for v in ctx.variables_meta if v['name'] in compatible_vars
    ]

    hc_points: list[dict[str, Any]] = []
    for d in ctx.nowcast_dates:
        d_str = _format_date_str(d)
        p_val = hc_var_maps.get(p_var, {}).get(d_str)
        t_val = hc_var_maps.get(t_var, {}).get(d_str) if t_var else None
        hc_points.append(
            {
                'date': d_str,
                'lead_time_days': 1,
                'is_issue_date': False,
                'precip_mm': p_val,
                'temp_c': t_val,
                'temperature_c': t_val,
                'values': {
                    v_name: hc_var_maps[v_name].get(d_str)
                    for v_name in compatible_vars
                },
            }
        )

    hc_entry: dict[str, Any] | None = None
    if any(
        pt['precip_mm'] is not None or pt['temperature_c'] is not None
        for pt in hc_points
    ):
        hc_key = f'{ctx.prod_name}_1D'
        hc_entry = {
            'id': hc_key,
            'product': hc_key,
            'kind': 'nowcast_hindcast',
            'label': f'{meta.get("label", ctx.prod_name)} (Day-1 Hindcast)',
            'variable': p_var,
            'precip_var': p_var,
            'temp_var': t_var,
            'has_precip': any(pt['precip_mm'] is not None for pt in hc_points),
            'has_temp': any(
                pt['temperature_c'] is not None for pt in hc_points
            ),
            'variables': variables_meta,
            'default_variable_mode': 'precip_and_temp',
            'zarr_path': str(ctx.store_path),
            'latest_valid_date': next(
                (
                    pt['date']
                    for pt in reversed(hc_points)
                    if pt['precip_mm'] is not None
                ),
                None,
            ),
            'trailing_latency_gap_days': 0,
            'series': hc_points,
        }

    # Match exact floored calendar issue date by integer position (safe even
    # when stored timestamps carry a non-midnight UTC hour).
    t0_matches = np.where(store_dates == ctx.t0)[0]
    if len(t0_matches) == 0:
        return hc_entry, None

    fc_slice = ctx.sub.isel(date=int(t0_matches[-1]))
    sorted_pos, sorted_lead_days = _extract_sorted_lead_time_days(fc_slice)
    fc_var_arrays: dict[str, np.ndarray] = {
        v_name: fc_slice[v_name].to_numpy() for v_name in compatible_vars
    }

    fc_points: list[dict[str, Any]] = []
    for pos, lt_days in zip(sorted_pos, sorted_lead_days, strict=True):
        valid_date = ctx.t0 + pd.Timedelta(days=lt_days - 1)
        valid_date_str = _format_date_str(valid_date)
        p_val = (
            _clean_float(fc_var_arrays[p_var][pos])
            if p_var in fc_var_arrays
            else None
        )
        t_val = (
            _clean_float(fc_var_arrays[t_var][pos])
            if (t_var and t_var in fc_var_arrays)
            else None
        )
        pt_values = {
            v_name: _clean_float(fc_var_arrays[v_name][pos])
            for v_name in compatible_vars
        }
        fc_points.append(
            {
                'lead_time_days': lt_days,
                'date': valid_date_str,
                'is_issue_date': bool(lt_days == 1),
                'precip_mm': p_val,
                'temp_c': t_val,
                'temperature_c': t_val,
                'values': pt_values,
            }
        )

    fc_entry = {
        'id': ctx.prod_name,
        'product': ctx.prod_name,
        'kind': 'forecast',
        'label': meta.get('label', ctx.prod_name),
        'variable': p_var,
        'precip_var': p_var,
        'temp_var': t_var,
        'has_precip': any(pt['precip_mm'] is not None for pt in fc_points),
        'has_temp': any(pt['temperature_c'] is not None for pt in fc_points),
        'variables': variables_meta,
        'default_variable_mode': 'precip_and_temp',
        'zarr_path': str(ctx.store_path),
        'issue_date': _format_date_str(ctx.t0),
        'horizon_days': len(fc_points),
        'lead_times_days': [pt['lead_time_days'] for pt in fc_points],
        'series': fc_points,
        'hindcast_series': hc_points,
    }
    return hc_entry, fc_entry


def extract_multi_stream_precipitation_series(
    username: str | None,
    catchment_id: str,
    issue_date: pd.Timestamp,
    lookback_days: int = _DEFAULT_LOOKBACK_DAYS,
) -> dict[str, Any]:
    """Read real nowcast and forecast meteorological series from user stores."""
    t0 = pd.Timestamp(issue_date).floor('D').tz_localize(None)
    expected_state_date = t0 - pd.Timedelta(days=1)
    nowcast_start = t0 - pd.Timedelta(days=lookback_days)
    nowcast_dates = pd.date_range(nowcast_start, expected_state_date, freq='D')

    stores = _discover_zarr_stores(username)
    nowcast_streams: dict[str, dict[str, Any]] = {}
    forecast_streams: dict[str, dict[str, Any]] = {}
    input_products: dict[str, dict[str, Any]] = {}

    for prod_name, store_path in stores.items():
        if is_link_or_junction(store_path) or not is_zarr_dir(store_path):
            continue
        meta = _get_cached_store_meta(store_path)
        bkey = (
            catchment_id
            if catchment_id in meta['basins']
            else meta['lower_map'].get(catchment_id.lower())
        )
        if bkey is None:
            continue
        ds = _open_cached_zarr_window(store_path, nowcast_dates, t0)
        raw_bkey = _find_basin_key_in_ds(ds, bkey)
        if raw_bkey is None:
            continue
        sub = ds.sel(basin=raw_bkey)
        all_vars = [
            str(v)
            for v in sub.data_vars
            if _is_compatible_summary_var(sub[v], str(v), has_basin_dim=False)
        ]
        if not all_vars:
            continue
        ctx = ProductSliceContext(
            prod_name=prod_name,
            store_path=store_path,
            sub=sub,
            all_vars=all_vars,
            variables_meta=[_describe_variable(v) for v in all_vars],
            nowcast_dates=nowcast_dates,
            t0=t0,
        )
        if 'lead_time' not in sub.dims and 'date' in sub.coords:
            nc_entry = _extract_nowcast_product_entry(ctx)
            nowcast_streams[prod_name] = nc_entry
            input_products[prod_name] = nc_entry
        elif 'lead_time' in sub.dims and 'date' in sub.coords:
            hc_entry, fc_entry = _extract_forecast_product_entries(ctx)
            if hc_entry is not None:
                nowcast_streams[hc_entry['id']] = hc_entry
            if fc_entry is not None:
                forecast_streams[prod_name] = fc_entry
                input_products[prod_name] = fc_entry

    return {
        'issue_date': _format_date_str(t0),
        'expected_state_date': _format_date_str(expected_state_date),
        'nowcast_dates': [_format_date_str(d) for d in nowcast_dates],
        'nowcast_products': nowcast_streams,
        'forecast_products': forecast_streams,
        'input_products': input_products,
    }


def _normalize_catchment_id_list(
    catchment_id: str | None = None,
    catchment_ids: Sequence[str] | None = None,
) -> list[str]:
    """Normalize ``catchment_id`` and ``catchment_ids`` into a unique list."""
    ids: list[str] = []
    if catchment_ids:
        for raw in catchment_ids:
            if raw is None:
                continue
            for part in str(raw).split(','):
                cleaned = part.strip()
                if cleaned and cleaned not in ids:
                    ids.append(cleaned)
    if catchment_id:
        cleaned_single = str(catchment_id).strip()
        if cleaned_single and cleaned_single not in ids:
            ids.insert(0, cleaned_single)
    return ids


def _collect_basins_with_realtime_data(
    stores: dict[str, Path],
) -> set[str]:
    """Return lower-cased set of basin IDs present in any valid Zarr store."""
    present: set[str] = set()
    for store_path in stores.values():
        if is_link_or_junction(store_path) or not is_zarr_dir(store_path):
            continue
        meta = _get_cached_store_meta(store_path)
        present.update(meta['lower_map'].keys())
    return present


def _is_state_date_valid_for_hotstart(
    saved_state_date: str | None,
    expected_state_ts: pd.Timestamp,
    max_spinup_days: int = _DEFAULT_SPINUP_DAYS,
) -> bool:
    """Return True if ``saved_state_date`` is within the hindcast window."""
    if not saved_state_date:
        return False
    state_ts = pd.Timestamp(saved_state_date).floor('D').tz_localize(None)
    delta_days = int((expected_state_ts - state_ts).days)
    return 0 <= delta_days <= max_spinup_days


def _build_catchments_status_map(
    username: str | None,
    selected_ids: list[str],
    t0: pd.Timestamp,
    model_id: str,
) -> dict[str, dict[str, Any]]:
    """Build per-catchment status map for all known and selected catchments."""
    expected_state_ts = t0 - pd.Timedelta(days=1)
    expected_state_date = _format_date_str(expected_state_ts)
    issue_date_str = _format_date_str(t0)

    pm = profile_manager.get_profile_manager()
    watersheds = pm.load_watersheds(username)
    all_known_ids: list[str] = list(selected_ids)
    for feat in watersheds:
        props = feat.get('properties', {})
        cid = str(props.get('catchment_id') or feat.get('id') or '').strip()
        if cid and cid not in all_known_ids:
            all_known_ids.append(cid)

    stores = _discover_zarr_stores(username)
    basins_with_data = _collect_basins_with_realtime_data(stores)
    catchments_status: dict[str, dict[str, Any]] = {}
    for cid in all_known_ids:
        c_state = inspect_saved_state(
            username=username, catchment_id=cid, model_id=model_id
        )
        c_has_data = cid.lower() in basins_with_data
        c_prev = bool(
            c_state.get('exists')
            and c_state.get('state_date') == expected_state_date
        )
        c_valid_hs = bool(
            c_state.get('exists')
            and _is_state_date_valid_for_hotstart(
                c_state.get('state_date'), expected_state_ts
            )
        )
        c_obs = load_realtime_streamflow_series(
            username=username, catchment_id=cid, max_points=None
        )
        c_has_obs = any(pt['discharge_cms'] is not None for pt in c_obs)
        catchments_status[cid] = {
            'catchment_id': cid,
            'issue_date': issue_date_str,
            'expected_state_date': expected_state_date,
            'saved_state': c_state,
            'is_state_from_previous_day': c_prev,
            'is_state_valid_for_hotstart': c_valid_hs,
            'has_realtime_data': c_has_data,
            'has_observed_streamflow': c_has_obs,
            'can_fetch_hotstart': c_valid_hs,
            'can_run_hotstart': bool(c_valid_hs and c_has_data),
            'can_run_coldstart': bool(c_has_data),
        }
    return catchments_status


def _resolve_status_issue_date(
    username: str | None,
    primary_id: str,
    requested_issue_date: str | None,
    *,
    probe_ecmwf: bool,
) -> tuple[pd.Timestamp, str]:
    """Resolve ``(t0, issue_date_source)`` for status payloads."""
    if (
        requested_issue_date
        and str(requested_issue_date).strip().lower() != 'latest'
    ):
        parsed = _parse_iso_calendar_date(requested_issue_date)
        if parsed is None:
            raise ValueError(
                f'Invalid issue_date {requested_issue_date!r}; '
                'expected YYYY-MM-DD.'
            )
        return parsed, 'requested'

    found = _find_latest_issue_date(
        username=username,
        catchment_id=primary_id,
        probe_ecmwf=probe_ecmwf,
    )
    if found is not None:
        return found, 'forecast_store'

    obs_pts = load_realtime_streamflow_series(
        username=username, catchment_id=primary_id, max_points=None
    )
    if obs_pts:
        return (
            pd.Timestamp(obs_pts[-1]['date']).floor('D').tz_localize(None)
            + pd.Timedelta(days=1),
            'observed_streamflow',
        )
    return pd.Timestamp.now('UTC').floor('D').tz_localize(None), 'today'


def get_realtime_status(  # noqa: PLR0913
    username: str | None,
    catchment_id: str,
    requested_issue_date: str | None = None,
    model_id: str = _DEFAULT_MODEL_ID,
    lookback_days: int = _DEFAULT_LOOKBACK_DAYS,
    *,
    probe_ecmwf: bool = False,
    catchment_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return full status for the Forecasting tab."""
    selected_ids = _normalize_catchment_id_list(catchment_id, catchment_ids)
    primary_id = (
        str(catchment_id).strip()
        if catchment_id
        else (selected_ids[0] if selected_ids else '')
    )

    t0, issue_date_source = _resolve_status_issue_date(
        username=username,
        primary_id=primary_id,
        requested_issue_date=requested_issue_date,
        probe_ecmwf=probe_ecmwf,
    )
    expected_state_ts = t0 - pd.Timedelta(days=1)
    expected_state_date = _format_date_str(expected_state_ts)
    issue_date_str = _format_date_str(t0)

    state_info = inspect_saved_state(
        username=username, catchment_id=primary_id, model_id=model_id
    )
    is_state_from_previous_day = bool(
        state_info.get('exists')
        and state_info.get('state_date') == expected_state_date
    )

    streams = extract_multi_stream_precipitation_series(
        username=username,
        catchment_id=primary_id,
        issue_date=t0,
        lookback_days=int(lookback_days),
    )
    has_realtime_data = bool(
        streams['nowcast_products'] or streams['forecast_products']
    )

    catchments_status = _build_catchments_status_map(
        username=username,
        selected_ids=selected_ids,
        t0=t0,
        model_id=model_id,
    )
    if primary_id in catchments_status:
        catchments_status[primary_id]['has_realtime_data'] = has_realtime_data
        catchments_status[primary_id]['can_run_coldstart'] = has_realtime_data
        catchments_status[primary_id]['can_run_hotstart'] = bool(
            catchments_status[primary_id]['is_state_valid_for_hotstart']
            and has_realtime_data
        )

    eval_ids = selected_ids or ([primary_id] if primary_id else [])
    missing_or_stale: list[dict[str, Any]] = []
    for cid in eval_ids:
        cs = catchments_status.get(cid, {})
        st = cs.get('saved_state', {})
        if not cs.get('is_state_valid_for_hotstart'):
            st_date = st.get('state_date')
            reason = (
                f'No saved state file (requires state <= {expected_state_date})'
                if not st.get('exists') or not st_date
                else (
                    f'Saved state is from {st_date}, outside valid hindcast '
                    f'window ending {expected_state_date}'
                )
            )
            missing_or_stale.append(
                {
                    'catchment_id': cid,
                    'state_exists': bool(st.get('exists')),
                    'state_date': st_date,
                    'expected_state_date': expected_state_date,
                    'reason': reason,
                }
            )

    all_selected_have_valid_state = bool(
        eval_ids and len(missing_or_stale) == 0
    )
    all_selected_have_previous_day_state = bool(
        eval_ids
        and all(
            catchments_status.get(cid, {}).get(
                'is_state_from_previous_day', False
            )
            for cid in eval_ids
        )
    )
    all_selected_have_realtime_data = bool(
        eval_ids
        and all(
            catchments_status.get(cid, {}).get('has_realtime_data', False)
            for cid in eval_ids
        )
    )
    can_run_hotstart = bool(
        all_selected_have_valid_state and all_selected_have_realtime_data
    )
    can_run_coldstart = bool(all_selected_have_realtime_data)

    if not all_selected_have_valid_state:
        bad_summary = '; '.join(
            f'{item["catchment_id"]} ({item["state_date"] or "no state"})'
            for item in missing_or_stale
        )
        hotstart_msg = (
            'Hot-Start requires a saved state within the hindcast window up to '
            f'{expected_state_date}. Unavailable for: {bad_summary}. '
            'Run Cold-Start first.'
        )
    elif not all_selected_have_realtime_data:
        hotstart_msg = (
            f'Saved state ({expected_state_date}) is valid, but real-time '
            'forcing data has not been fetched for all selected catchments yet.'
        )
    else:
        hotstart_msg = (
            f'Hot-Start ready for {len(eval_ids)} catchment(s) '
            f'(target state date {expected_state_date}).'
        )

    coldstart_msg = (
        f'Cold-Start ready for {len(eval_ids)} selected catchment(s).'
        if can_run_coldstart
        else (
            'Fetch real-time data for the selected catchment(s) before '
            'running the model.'
        )
    )

    observed_streamflow = load_realtime_streamflow_series(
        username=username,
        catchment_id=primary_id,
        start_date=(
            t0 - pd.Timedelta(days=int(lookback_days))
            if has_realtime_data
            else None
        ),
        end_date=(
            t0
            + pd.Timedelta(
                days=_DEFAULT_LEAD_TIME_DAYS
                + _OBSERVED_STREAMFLOW_FORECAST_PAD_DAYS
            )
            if has_realtime_data
            else None
        ),
        max_points=None if not has_realtime_data else _MAX_SHORT_UPLOAD_POINTS,
    )
    all_obs_for_coverage = (
        observed_streamflow
        if not has_realtime_data
        else load_realtime_streamflow_series(
            username=username, catchment_id=primary_id, max_points=None
        )
    )
    has_observed_streamflow = any(
        pt['discharge_cms'] is not None for pt in all_obs_for_coverage
    )
    return_periods = load_basin_return_periods(
        username=username, catchment_id=primary_id
    )
    fetch_progress = get_realtime_fetch_progress(
        username=username,
        catchment_id=primary_id,
        catchment_ids=eval_ids,
    )
    run_progress = get_realtime_run_progress(
        username=username,
        catchment_id=primary_id,
        catchment_ids=eval_ids,
    )
    cached_forecasts_by_id: dict[str, dict[str, Any]] = {}
    for cid in catchments_status:
        cf = load_cached_daily_forecast(
            username=username, catchment_id=cid, model_id=model_id
        )
        if cf is not None:
            cached_forecasts_by_id[cid] = cf
    cached_forecast = cached_forecasts_by_id.get(primary_id)

    return {
        'status': 'success',
        'username': username,
        'basin_id': primary_id,
        'catchment_id': primary_id,
        'selected_catchment_ids': eval_ids,
        'catchments_status': catchments_status,
        'missing_or_stale_state_catchments': missing_or_stale,
        'all_selected_have_previous_day_state': (
            all_selected_have_previous_day_state
        ),
        'all_selected_have_realtime_data': all_selected_have_realtime_data,
        'can_fetch_hotstart': all_selected_have_valid_state,
        'model_id': model_id,
        'available_models': list_forecast_models(username),
        'issue_date': issue_date_str,
        'issue_date_source': issue_date_source,
        'expected_state_date': expected_state_date,
        'saved_state': state_info,
        'is_state_from_previous_day': is_state_from_previous_day,
        'can_run_hotstart': can_run_hotstart,
        'can_run_coldstart': can_run_coldstart,
        'has_realtime_data': has_realtime_data,
        'has_observed_streamflow': has_observed_streamflow,
        'observed_streamflow': observed_streamflow,
        'return_periods': return_periods,
        'hotstart_status_message': hotstart_msg,
        'coldstart_status_message': coldstart_msg,
        'nowcast_dates': streams['nowcast_dates'],
        'nowcast_products': streams['nowcast_products'],
        'forecast_products': streams['forecast_products'],
        'input_products': streams['input_products'],
        'fetch_progress': fetch_progress,
        'run_progress': run_progress,
        'products_disk_status': fetch_progress.get('products_disk_status', {}),
        'cached_forecast': cached_forecast,
        'cached_forecasts_by_id': cached_forecasts_by_id,
        'forecast_cache_ttl_seconds': _DAILY_FORECAST_TTL_SECONDS,
    }


def _validate_hotstart_fetch_states(
    username: str | None,
    target_ids: list[str],
    t0_check: pd.Timestamp,
    model_id: str,
    spinup_days: int,
) -> int:
    """Validate Hot-Start states before fetching and return lookback days."""
    expected_state_ts = t0_check - pd.Timedelta(days=1)
    expected_state_date = _format_date_str(expected_state_ts)
    issue_date_str = _format_date_str(t0_check)
    hotstart_lookback = 1

    for cid in target_ids:
        st_info = inspect_saved_state(
            username=username, catchment_id=cid, model_id=model_id
        )
        if not st_info.get('exists'):
            raise ValueError(
                'Cannot fetch in Hot-Start mode: no saved LSTM state file '
                f"exists for catchment '{cid}'. Hot-Start requires a saved "
                f'state up to {expected_state_date}. Please run Cold-Start '
                'first.'
            )
        st_date_str = st_info.get('state_date')
        if not _is_state_date_valid_for_hotstart(
            st_date_str, expected_state_ts, spinup_days
        ):
            raise ValueError(
                'Cannot fetch in Hot-Start mode: saved LSTM state for '
                f"catchment '{cid}' is stamped '{st_date_str}', which is "
                'outside the valid hindcast window ending '
                f"'{expected_state_date}' for issue date '{issue_date_str}'."
            )
        st_ts = pd.Timestamp(st_date_str).floor('D').tz_localize(None)
        delta_days = int((expected_state_ts - st_ts).days)
        hotstart_lookback = max(hotstart_lookback, delta_days + 1)

    return hotstart_lookback


def _resolve_product_enums(
    products: list[str] | None,
) -> list[mm_config.Product] | None:
    """Resolve user-supplied product names into ``mm_config.Product`` enums."""
    if not products:
        return None
    selected_enums: list[mm_config.Product] = []
    product_members = mm_config.Product.__members__
    for p_str in products:
        key = _normalize_product_name(p_str).upper()
        if key not in product_members:
            raise ValueError(
                f"Unsupported multimet product '{p_str}'. "
                f'Supported: {sorted(product_members.keys())}'
            )
        selected_enums.append(product_members[key])
    return selected_enums


def _invalidate_zarr_caches() -> None:
    """Clear in-memory Zarr metadata and window caches after store writes."""
    with _ZARR_CACHE_LOCK:
        _ZARR_META_CACHE.clear()
        _ZARR_WINDOW_CACHE.clear()
    with _DA_SESSION_LOCK:
        _DA_SESSIONS_BY_KEY.clear()


def _normalize_user_key(username: str | None) -> str:
    """Return canonical lowercase profile username key."""
    pm = profile_manager.get_profile_manager()
    raw = (username or pm.active_username or 'guest').strip().lower()
    return raw or 'guest'


def _is_product_store_current(
    meta: Mapping[str, Any],
    last_date: str | None,
    ref_last_date: str | None,
) -> bool:
    """Return True if a dated product Zarr store is within acceptable lag."""
    if last_date is None:
        return False
    if ref_last_date is None:
        return True
    if meta.get('has_lead_time'):
        return str(last_date) >= str(ref_last_date)
    delta_days = int(
        (pd.Timestamp(ref_last_date) - pd.Timestamp(last_date)).days
    )
    return delta_days <= _MAX_NOWCAST_LAG_DAYS


def _inspect_products_disk_readiness(
    username: str | None,
    catchment_id: str | None = None,
    catchment_ids: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Inspect per-product Zarr store existence and basin coverage on disk."""
    stores = _discover_zarr_stores(username)
    eval_ids = _normalize_catchment_id_list(catchment_id, catchment_ids)
    all_prods = list(_ALL_REALTIME_PRODUCTS)
    for k in stores:
        if k not in all_prods:
            all_prods.append(k)

    metas_by_prod = {
        prod_name: _get_cached_store_meta(store_path)
        for prod_name in all_prods
        if (store_path := stores.get(prod_name)) is not None
        and not is_link_or_junction(store_path)
        and is_zarr_dir(store_path)
    }
    all_last_dates = [
        str(m['last_date'])
        for m in metas_by_prod.values()
        if m.get('last_date')
    ]
    ref_last_date = max(all_last_dates) if all_last_dates else None

    readiness: dict[str, dict[str, Any]] = {}
    for prod_name in all_prods:
        store_path = stores.get(prod_name)
        meta = metas_by_prod.get(prod_name)
        valid_store = meta is not None and store_path is not None
        last_date = meta.get('last_date') if meta is not None else None
        basins_count = len(meta['basins']) if meta is not None else 0
        if not valid_store or meta is None:
            has_basins = False
        elif eval_ids:
            has_basins = all(
                cid in meta['basins'] or cid.lower() in meta['lower_map']
                for cid in eval_ids
            )
        else:
            has_basins = basins_count > 0
        is_current = (
            _is_product_store_current(meta, last_date, ref_last_date)
            if (valid_store and meta is not None)
            else False
        )
        stale_on_disk = bool(
            has_basins and last_date is not None and not is_current
        )
        readiness[prod_name] = {
            'product': prod_name,
            'store_exists': bool(valid_store),
            'ready_on_disk': bool(has_basins and is_current),
            'stale_on_disk': stale_on_disk,
            'last_date': last_date,
            'basins_count': basins_count,
            'zarr_path': str(store_path) if valid_store else None,
        }
    return readiness


class _TrackedTqdm(_ORIG_TQDM_CLASS):  # type: ignore[misc]
    """Thread-local progress-reporting subclass of ``tqdm.std.tqdm``."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self._oh_handler = getattr(
            _FETCH_THREAD_LOCAL, 'progress_handler', None
        )
        self._oh_closed = False
        super().__init__(*args, **kwargs)
        if self._oh_handler is not None:
            self._oh_emit(int(self.n or 0), event='bar_init')

    def _oh_emit(self, current_val: int, *, event: str = 'bar_step') -> None:
        check_current_job_cancelled()
        handler = getattr(self, '_oh_handler', None)
        if handler is None:
            return
        total_val = int(self.total) if getattr(self, 'total', None) else 0
        start_t = float(getattr(self, 'start_t', time.time()))
        elapsed = max(0.0, time.time() - start_t)
        rate = (
            current_val / elapsed
            if elapsed > 0.05 and current_val > 0  # noqa: PLR2004
            else None
        )
        if rate and rate > 0 and total_val > current_val:
            eta: float | None = max(0.0, (total_val - current_val) / rate)
        elif total_val > 0 and current_val >= total_val:
            eta = 0.0
        else:
            eta = None
        handler(
            {
                'event': event,
                'source': 'tqdm',
                'current': int(current_val),
                'total': total_val,
                'unit': str(getattr(self, 'unit', 'day') or 'day'),
                'desc': str(getattr(self, 'desc', '') or ''),
                'elapsed_seconds': round(elapsed, 2),
                'rate': round(rate, 3) if rate is not None else None,
                'eta_seconds': round(eta, 1) if eta is not None else None,
                'bar_id': id(self),
            }
        )

    def __iter__(self) -> Iterator[Any]:
        for idx, obj in enumerate(super().__iter__(), 1):
            yield obj
            self._oh_emit(max(int(self.n or 0), idx), event='bar_step')

    def update(self, n: float = 1) -> bool | None:
        res = super().update(n)
        self._oh_emit(int(self.n or 0), event='bar_step')
        return res

    def close(self) -> None:
        if getattr(self, '_oh_handler', None) is not None and not getattr(
            self, '_oh_closed', False
        ):
            self._oh_closed = True
            self._oh_emit(int(self.n or 0), event='bar_close')
        super().close()


@contextlib.contextmanager
def _tqdm_progress_hook() -> Iterator[None]:
    """Install ``_TrackedTqdm`` under a thread-safe refcounted guard."""
    global _TQDM_PATCH_REFCOUNT, _ORIG_TQDM_TOP, _ORIG_TQDM_STD  # noqa: PLW0603
    with _TQDM_PATCH_LOCK:
        if _TQDM_PATCH_REFCOUNT == 0:
            _ORIG_TQDM_TOP = tqdm_mod.tqdm
            _ORIG_TQDM_STD = tqdm_mod.std.tqdm
            tqdm_mod.tqdm = _TrackedTqdm
            tqdm_mod.std.tqdm = _TrackedTqdm
        _TQDM_PATCH_REFCOUNT += 1
    try:
        yield
    finally:
        with _TQDM_PATCH_LOCK:
            _TQDM_PATCH_REFCOUNT -= 1
            if _TQDM_PATCH_REFCOUNT == 0:
                tqdm_mod.tqdm = _ORIG_TQDM_TOP
                tqdm_mod.std.tqdm = _ORIG_TQDM_STD


class _DaskFetchProgressCallback(DaskCallback):
    """Dask task callback that forwards chunk completion to ``handler``."""

    def __init__(self, handler: Callable[[dict[str, Any]], None]) -> None:
        super().__init__()
        self._handler = handler
        self._start_t = time.time()

    def _start_state(
        self,
        dsk: dict[Any, Any],
        state: dict[str, Any],
    ) -> None:
        del dsk
        self._start_t = time.time()
        total = (
            len(state.get('ready', ()))
            + len(state.get('waiting', ()))
            + len(state.get('running', ()))
            + len(state.get('finished', ()))
        )
        if total > 0:
            self._handler(
                {
                    'event': 'dask_start',
                    'source': 'dask',
                    'current': 0,
                    'total': total,
                    'unit': 'chunks',
                }
            )

    def _posttask(
        self,
        key: object,
        result: object,
        dsk: dict[Any, Any],
        state: dict[str, Any],
        worker_id: object,
    ) -> None:
        del key, result, dsk, worker_id
        done = len(state.get('finished', ()))
        total = (
            done
            + len(state.get('ready', ()))
            + len(state.get('waiting', ()))
            + len(state.get('running', ()))
        )
        elapsed = max(0.0, time.time() - self._start_t)
        rate = (
            done / elapsed
            if elapsed > 0.05 and done > 0  # noqa: PLR2004
            else None
        )
        eta = (
            max(0.0, (total - done) / rate)
            if rate and rate > 0 and total > done
            else None
        )
        if total > 0:
            self._handler(
                {
                    'event': 'dask_step',
                    'source': 'dask',
                    'current': done,
                    'total': total,
                    'unit': 'chunks',
                    'elapsed_seconds': round(elapsed, 2),
                    'rate': round(rate, 3) if rate is not None else None,
                    'eta_seconds': round(eta, 1) if eta is not None else None,
                }
            )


def _init_user_fetch_progress(
    user_key: str,
    target_ids: list[str],
    norm_mode: str,
    requested_products: list[str],
    spinup_days: int,
) -> dict[str, Any]:
    """Initialize and register the in-memory fetch progress state for a user."""
    now = time.time()
    est_days = int(spinup_days) + 1 if norm_mode == 'coldstart' else 7
    products_map: dict[str, dict[str, Any]] = {}
    for idx, prod_name in enumerate(requested_products):
        products_map[prod_name] = {
            'product': prod_name,
            'index': idx,
            'status': 'queued',
            'stage': 'queued',
            'percent': 0.0,
            'current': 0,
            'total': est_days,
            'unit': 'day',
            'desc': 'Queued',
            'window': None,
            'started_at': None,
            'elapsed_seconds': 0.0,
            'rate': None,
            'eta_seconds': None,
            'ready_on_disk': False,
            '_window_days': est_days,
            '_cum_offset': 0,
            '_bar_id': None,
            '_bar_last': 0,
            '_has_tqdm': False,
        }
    state: dict[str, Any] = {
        'active': True,
        'status': 'running',
        'username': user_key,
        'mode': norm_mode,
        'catchment_id': target_ids[0] if target_ids else None,
        'catchment_ids': list(target_ids),
        'reference_date': None,
        'started_at': now,
        'updated_at': now,
        'elapsed_seconds': 0.0,
        'current_product': (
            requested_products[0] if requested_products else None
        ),
        'completed_products_count': 0,
        'completed_products': [],
        'total_products_count': len(requested_products),
        'overall_percent': 0.0,
        'message': (
            f'Preparing to fetch {", ".join(requested_products)}...'
            if requested_products
            else 'Preparing real-time fetch...'
        ),
        'error': None,
        'products_order': list(requested_products),
        'products': products_map,
    }
    with _FETCH_PROGRESS_LOCK:
        _lru_set(
            _FETCH_PROGRESS_BY_USER, user_key, state, _MAX_USER_STATE_ENTRIES
        )
    return state


def _recompute_overall_fetch_progress(state: dict[str, Any]) -> None:
    """Recompute aggregate progress fields on ``state`` in-place."""
    now = time.time()
    state['updated_at'] = now
    state['elapsed_seconds'] = round(
        max(0.0, now - float(state.get('started_at') or now)), 1
    )
    order: list[str] = state.get('products_order', [])
    prods: dict[str, dict[str, Any]] = state.get('products', {})
    completed = [
        p for p in order if prods.get(p, {}).get('status') == 'completed'
    ]
    state['completed_products'] = completed
    state['completed_products_count'] = len(completed)
    state['total_products_count'] = len(order)
    if order:
        total_pct = sum(
            float(prods.get(p, {}).get('percent') or 0.0) for p in order
        )
        state['overall_percent'] = round(
            min(100.0, max(0.0, total_pct / len(order))), 1
        )
    else:
        state['overall_percent'] = 0.0


def _apply_product_lifecycle_event(
    state: dict[str, Any],
    ev: dict[str, Any],
    event_type: str,
) -> None:
    """Update ``state`` for ``init`` and ``product_*`` lifecycle events."""
    prods = state['products']
    if event_type == 'init':
        state['reference_date'] = ev.get('reference_date')
        return
    prod_name = str(ev.get('product') or state.get('current_product') or '')
    p_entry = prods.get(prod_name)
    if p_entry is None:
        return
    if event_type == 'product_start':
        state['current_product'] = prod_name
        win_days = max(1, int(ev.get('window_days') or p_entry['total'] or 1))
        p_entry.update(
            {
                'status': 'downloading',
                'stage': 'downloading',
                'percent': 0.0,
                'current': 0,
                'total': win_days,
                'window': [ev.get('start_date'), ev.get('end_date')],
                'started_at': time.time(),
                'desc': (
                    f'{prod_name} [{ev.get("start_date")} .. '
                    f'{ev.get("end_date")}]'
                ),
                '_window_days': win_days,
                '_cum_offset': 0,
                '_bar_id': None,
                '_bar_last': 0,
                '_has_tqdm': False,
            }
        )
        state['message'] = f'Downloading {prod_name} (0 / {win_days} days · 0%)'
    elif event_type == 'product_writing':
        p_entry['status'] = 'writing_zarr'
        p_entry['stage'] = 'writing_zarr'
        p_entry['percent'] = max(float(p_entry.get('percent') or 0.0), 99.0)
        p_entry['current'] = int(p_entry.get('total') or p_entry['current'])
        p_entry['eta_seconds'] = 0.0
        state['message'] = f'Writing {prod_name} Zarr store to disk...'
    elif event_type == 'product_complete':
        started = float(p_entry.get('started_at') or time.time())
        p_entry.update(
            {
                'status': 'completed',
                'stage': 'completed',
                'percent': 100.0,
                'current': int(p_entry.get('total') or 1),
                'eta_seconds': 0.0,
                'elapsed_seconds': round(max(0.0, time.time() - started), 1),
                'ready_on_disk': True,
            }
        )
        _invalidate_zarr_caches()
        state['message'] = f'Completed {prod_name} Zarr store.'


_TQDM_REALTIME_PRODUCTS = frozenset({'HRES', 'IMERG', 'CPC'})


def _apply_step_progress_event(
    state: dict[str, Any],
    ev: dict[str, Any],
    event_type: str,
) -> None:
    """Update active product progress for ``bar_*`` and ``dask_*`` events."""
    active_prod = str(state.get('current_product') or '')
    p_entry = state['products'].get(active_prod)
    if p_entry is None:
        return
    started = float(p_entry.get('started_at') or time.time())
    p_entry['elapsed_seconds'] = round(max(0.0, time.time() - started), 1)

    if event_type in ('bar_init', 'bar_step', 'bar_close'):
        p_entry['_has_tqdm'] = True
        bar_id = ev.get('bar_id')
        bar_cur = max(0, int(ev.get('current') or 0))
        bar_tot = max(0, int(ev.get('total') or 0))
        win_days = max(1, int(p_entry.get('_window_days') or bar_tot or 1))
        if p_entry['_bar_id'] is not None and bar_id != p_entry['_bar_id']:
            p_entry['_cum_offset'] += int(p_entry.get('_bar_last') or 0)
            p_entry['_bar_last'] = 0
        p_entry['_bar_id'] = bar_id
        p_entry['_bar_last'] = max(int(p_entry.get('_bar_last') or 0), bar_cur)
        eff_cur = int(p_entry['_cum_offset']) + bar_cur
        eff_tot = max(win_days, int(p_entry['_cum_offset']) + bar_tot, eff_cur)
        pct = round(min(99.5, (100.0 * eff_cur) / max(1, eff_tot)), 1)
        unit = str(ev.get('unit') or 'day')
        p_entry.update(
            {
                'status': 'downloading',
                'stage': 'downloading',
                'current': eff_cur,
                'total': eff_tot,
                'unit': unit,
                'percent': pct,
                'desc': str(ev.get('desc') or p_entry.get('desc') or ''),
                'rate': ev.get('rate'),
                'eta_seconds': ev.get('eta_seconds'),
            }
        )
        state['message'] = (
            f'Downloading {active_prod}: {eff_cur} / {eff_tot} {unit}s '
            f'({p_entry["percent"]:.1f}%)'
        )
    elif (
        event_type in ('dask_start', 'dask_step')
        and not p_entry.get('_has_tqdm')
        and active_prod not in _TQDM_REALTIME_PRODUCTS
    ):
        d_cur = max(0, int(ev.get('current') or 0))
        d_tot = max(1, int(ev.get('total') or 1))
        pct = round(min(99.5, (100.0 * d_cur) / d_tot), 1)
        p_entry.update(
            {
                'status': 'downloading',
                'stage': 'downloading',
                'current': d_cur,
                'total': d_tot,
                'unit': 'chunks',
                'percent': pct,
                'rate': ev.get('rate'),
                'eta_seconds': ev.get('eta_seconds'),
            }
        )
        state['message'] = (
            f'Downloading {active_prod}: {d_cur} / {d_tot} chunks '
            f'({p_entry["percent"]:.1f}%)'
        )


def _handle_fetch_progress_event(user_key: str, ev: dict[str, Any]) -> None:
    """Process a single progress event from ``RealtimeForcingFetcher``."""
    event_type = str(ev.get('event') or '')
    with _FETCH_PROGRESS_LOCK:
        state = _FETCH_PROGRESS_BY_USER.get(user_key)
        if state is None:
            return
        if event_type in (
            'init',
            'product_start',
            'product_writing',
            'product_complete',
        ):
            _apply_product_lifecycle_event(state, ev, event_type)
        elif event_type in (
            'bar_init',
            'bar_step',
            'bar_close',
            'dask_start',
            'dask_step',
        ):
            _apply_step_progress_event(state, ev, event_type)
        elif event_type == 'complete':
            state['active'] = False
            state['status'] = 'completed'
            state['current_product'] = None
            for p_entry in state['products'].values():
                if p_entry.get('status') != 'error':
                    p_entry['status'] = 'completed'
                    p_entry['stage'] = 'completed'
                    p_entry['percent'] = 100.0
                    p_entry['ready_on_disk'] = True
            _invalidate_zarr_caches()
            state['message'] = (
                f'Completed fetching {len(state.get("products_order", []))} '
                'product(s).'
            )
        _recompute_overall_fetch_progress(state)


def get_realtime_fetch_progress(
    username: str | None,
    catchment_id: str | None = None,
    catchment_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return live per-product download progress and disk readiness."""
    user_key = _normalize_user_key(username)
    disk_status = _inspect_products_disk_readiness(
        username=user_key,
        catchment_id=catchment_id,
        catchment_ids=catchment_ids,
    )
    with _FETCH_PROGRESS_LOCK:
        raw_state = _FETCH_PROGRESS_BY_USER.get(user_key)
        snapshot = copy.deepcopy(raw_state) if raw_state is not None else None

    if snapshot is None:
        ready_prods = [
            p for p, info in disk_status.items() if info.get('ready_on_disk')
        ]
        return {
            'status': 'idle',
            'active': False,
            'username': user_key,
            'mode': None,
            'catchment_id': catchment_id,
            'catchment_ids': _normalize_catchment_id_list(
                catchment_id, catchment_ids
            ),
            'reference_date': None,
            'started_at': None,
            'updated_at': None,
            'elapsed_seconds': 0.0,
            'current_product': None,
            'completed_products_count': len(ready_prods),
            'completed_products': ready_prods,
            'total_products_count': 0,
            'overall_percent': 0.0,
            'message': None,
            'error': None,
            'products_order': [],
            'products': {},
            'products_disk_status': disk_status,
        }

    if snapshot.get('active') and snapshot.get('started_at'):
        snapshot['elapsed_seconds'] = round(
            max(0.0, time.time() - float(snapshot['started_at'])), 1
        )
    cleaned_products: dict[str, dict[str, Any]] = {}
    for prod_name, p_info in snapshot.get('products', {}).items():
        pub = {k: v for k, v in p_info.items() if not str(k).startswith('_')}
        disk_ready = bool(
            disk_status.get(prod_name, {}).get('ready_on_disk', False)
        )
        pub['ready_on_disk'] = bool(pub.get('ready_on_disk') or disk_ready)
        cleaned_products[prod_name] = pub
    snapshot['products'] = cleaned_products
    snapshot['products_disk_status'] = disk_status
    return snapshot


def cancel_realtime_fetch(
    username: str | None = None,
) -> dict[str, Any]:
    """Request immediate cancellation of any active real-time forcing fetch."""
    user_key = _normalize_user_key(username)
    with _FETCH_PROGRESS_LOCK:
        cancel_ev = _FETCH_CANCEL_EVENTS.get(user_key)
        if cancel_ev is None:
            cancel_ev = threading.Event()
            _lru_set(
                _FETCH_CANCEL_EVENTS,
                user_key,
                cancel_ev,
                _MAX_USER_STATE_ENTRIES,
            )
        cancel_ev.set()

        state = _FETCH_PROGRESS_BY_USER.get(user_key)
        was_active = bool(state and state.get('active'))
        if state is None:
            state = {
                'status': 'cancelled',
                'active': False,
                'cancel_requested': True,
                'username': user_key,
                'mode': None,
                'catchment_id': None,
                'catchment_ids': [],
                'reference_date': None,
                'started_at': None,
                'updated_at': time.time(),
                'elapsed_seconds': 0.0,
                'current_product': None,
                'completed_products_count': 0,
                'completed_products': [],
                'total_products_count': 0,
                'overall_percent': 0.0,
                'message': 'Download stopped by user.',
                'error': None,
                'products_order': [],
                'products': {},
            }
            _lru_set(
                _FETCH_PROGRESS_BY_USER,
                user_key,
                state,
                _MAX_USER_STATE_ENTRIES,
            )
        else:
            state['active'] = False
            state['status'] = 'cancelled'
            state['cancel_requested'] = True
            state['current_product'] = None
            state['message'] = 'Download stopped by user.'
            for p_entry in state.get('products', {}).values():
                if p_entry.get('status') in (
                    'downloading',
                    'writing_zarr',
                    'queued',
                ):
                    p_entry['status'] = 'cancelled'
                    p_entry['stage'] = 'cancelled'
                    p_entry['eta_seconds'] = 0.0
            _recompute_overall_fetch_progress(state)

    prog_snapshot = get_realtime_fetch_progress(username=user_key)
    return {
        'status': 'cancelled',
        'cancelled': True,
        'was_active': was_active,
        'username': user_key,
        'message': 'Download stopped by user.',
        'progress': prog_snapshot,
    }


def _record_completed_fetch_summary(
    user_key: str,
    target_ids: Sequence[str],
    summary: mm_realtime.RealtimeFetchResult,
) -> None:
    """Attach completed ``fetch_summary`` metadata to user progress state."""
    ref_ts = pd.Timestamp(summary.reference_date).floor('D').tz_localize(None)
    with _FETCH_PROGRESS_LOCK:
        done_state = _FETCH_PROGRESS_BY_USER.get(user_key)
        if done_state is not None:
            done_state['reference_date'] = _format_date_str(ref_ts)
            done_state['fetch_summary'] = {
                'mode': summary.mode,
                'reference_date': _format_date_str(ref_ts),
                'catchment_ids': list(target_ids),
                'basin_count': len(target_ids),
                'elapsed_seconds': round(float(summary.elapsed_seconds), 2),
                'products_written': {
                    str(k): str(v) for k, v in summary.stores.items()
                },
                'windows': {
                    str(k): [_format_date_str(w[0]), _format_date_str(w[1])]
                    for k, w in summary.product_windows.items()
                },
            }


def _mark_user_fetch_cancelled(user_key: str) -> None:
    """Update user fetch progress state when a download is cancelled."""
    with _FETCH_PROGRESS_LOCK:
        c_state = _FETCH_PROGRESS_BY_USER.get(user_key)
        if c_state is not None:
            c_state['active'] = False
            c_state['status'] = 'cancelled'
            c_state['message'] = 'Download stopped by user.'
            for p_entry in c_state.get('products', {}).values():
                if p_entry.get('status') in (
                    'downloading',
                    'writing_zarr',
                    'queued',
                ):
                    p_entry['status'] = 'cancelled'
                    p_entry['stage'] = 'cancelled'
                    p_entry['eta_seconds'] = 0.0


def _execute_tracked_multimet_fetch(  # noqa: PLR0913
    user_key: str,
    target_ids: list[str],
    catchment_geojson_path: Path,
    output_dir: Path,
    *,
    norm_mode: str,
    eff_lookback: int,
    norm_ref_date: str | None,
    products: list[str] | None,
    overwrite: bool,
) -> mm_realtime.RealtimeFetchResult:
    """Run ``fetch_realtime_multimet`` with live per-product progress hooks."""
    resolved_enums = _resolve_product_enums(products)
    requested_prod_names = (
        [p.value for p in resolved_enums]
        if resolved_enums
        else list(mm_realtime.DEFAULT_REALTIME_PRODUCTS)
    )
    cancel_ev = threading.Event()
    with _FETCH_PROGRESS_LOCK:
        _lru_set(
            _FETCH_CANCEL_EVENTS, user_key, cancel_ev, _MAX_USER_STATE_ENTRIES
        )
    _init_user_fetch_progress(
        user_key=user_key,
        target_ids=target_ids,
        norm_mode=norm_mode,
        requested_products=requested_prod_names,
        spinup_days=eff_lookback,
    )

    def _on_progress(ev: dict[str, Any]) -> None:
        if cancel_ev.is_set():
            raise RealtimeFetchCancelledError('Download stopped by user.')
        _handle_fetch_progress_event(user_key, ev)

    _FETCH_THREAD_LOCAL.progress_handler = _on_progress
    try:
        with _tqdm_progress_hook(), _DaskFetchProgressCallback(_on_progress):
            summary = mm_realtime.fetch_realtime_multimet(
                basins=catchment_geojson_path,
                output_dir=output_dir,
                mode=norm_mode,
                lookback_days=eff_lookback,
                reference_date=norm_ref_date,
                id_column='catchment_id',
                products=resolved_enums,
                overwrite=bool(overwrite),
                progress_callback=_on_progress,
            )
        _record_completed_fetch_summary(user_key, target_ids, summary)
        _on_progress({'event': 'complete'})
    except RealtimeFetchCancelledError:
        _mark_user_fetch_cancelled(user_key)
        raise
    except Exception as exc:
        with _FETCH_PROGRESS_LOCK:
            err_state = _FETCH_PROGRESS_BY_USER.get(user_key)
            if err_state is not None:
                err_state['active'] = False
                err_state['status'] = 'error'
                err_state['error'] = str(exc)
                err_state['message'] = f'Fetch failed: {exc}'
                cur_p = err_state.get('current_product')
                if cur_p and cur_p in err_state.get('products', {}):
                    err_state['products'][cur_p]['status'] = 'error'
                    err_state['products'][cur_p]['stage'] = 'error'
        raise
    else:
        return summary
    finally:
        _FETCH_THREAD_LOCAL.progress_handler = None
        _invalidate_zarr_caches()


def _write_catchment_fetch_geojsons(
    shapes_dir: Path,
    target_ids: Sequence[str],
    target_feats: Sequence[dict[str, Any]],
) -> tuple[Path, Path | None]:
    """Write sanitized per-basin GeoJSONs and optional temp batch GeoJSON."""
    resolved_dir = assert_no_symlink_components(
        shapes_dir, label='catchment shapes dir'
    )
    resolved_dir.mkdir(parents=True, exist_ok=True)
    safe_single_paths: list[Path] = []
    for cid, feat in zip(target_ids, target_feats, strict=True):
        safe_cid = _sanitize_catchment_filename_token(cid)
        single_path = assert_no_symlink_components(
            resolved_dir / f'{safe_cid}.geojson', label='catchment GeoJSON'
        )
        if not single_path.is_relative_to(resolved_dir):
            raise ValueError(f'Unsafe catchment_id path: {cid!r}')
        with atomic_write_path(single_path) as tmp_geo:
            tmp_geo.write_text(
                json.dumps({'type': 'FeatureCollection', 'features': [feat]}),
                encoding='utf-8',
            )
        safe_single_paths.append(single_path)

    if len(target_ids) == 1:
        return safe_single_paths[0], None
    with tempfile.NamedTemporaryFile(
        dir=resolved_dir,
        prefix='.selected_catchments_batch_',
        suffix='.geojson',
        mode='w',
        encoding='utf-8',
        delete=False,
    ) as batch_fh:
        json.dump(
            {'type': 'FeatureCollection', 'features': list(target_feats)},
            batch_fh,
        )
        batch_temp_path = Path(batch_fh.name)
    return batch_temp_path, batch_temp_path


def fetch_realtime_forcing_for_catchment(  # noqa: PLR0913
    username: str | None,
    catchment_id: str | None = None,
    mode: str = 'coldstart',
    reference_date: str | None = None,
    spinup_days: int = _DEFAULT_SPINUP_DAYS,
    *,
    products: list[str] | None = None,
    catchment_ids: Sequence[str] | None = None,
    model_id: str = _DEFAULT_MODEL_ID,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fetch real-time multimet forcings for the selected catchment(s)."""
    norm_mode = mode.lower().strip().replace('-', '').replace('_', '')
    if norm_mode not in ('coldstart', 'hotstart'):
        raise ValueError(
            f"Invalid mode {mode!r}; expected 'coldstart' or 'hotstart'."
        )

    target_ids = _normalize_catchment_id_list(catchment_id, catchment_ids)
    if not target_ids:
        raise ValueError(
            'At least one catchment_id must be selected to fetch real-time '
            'data.'
        )
    primary_id = str(catchment_id).strip() if catchment_id else target_ids[0]

    pm = profile_manager.get_profile_manager()
    ws_by_id = {
        cid: feat
        for feat in pm.load_watersheds(username)
        if (
            cid := str(
                feat.get('properties', {}).get('catchment_id')
                or feat.get('id')
                or ''
            ).strip()
        )
    }
    missing_cids = [cid for cid in target_ids if cid not in ws_by_id]
    if missing_cids:
        raise ValueError(
            f'Catchment(s) {missing_cids!r} not found in active profile '
            'watersheds.'
        )
    target_feats = [ws_by_id[cid] for cid in target_ids]

    norm_ref_date = (
        None
        if (
            not reference_date
            or str(reference_date).strip().lower() == 'latest'
        )
        else str(reference_date).strip()
    )

    hotstart_lookback = 1
    if norm_mode == 'hotstart':
        t0_check = resolve_issue_date(
            username=username,
            catchment_id=primary_id,
            requested_issue_date=norm_ref_date,
            probe_ecmwf=False,
        )
        hotstart_lookback = _validate_hotstart_fetch_states(
            username=username,
            target_ids=target_ids,
            t0_check=t0_check,
            model_id=model_id,
            spinup_days=int(spinup_days),
        )

    catchment_geojson_path, batch_temp_path = _write_catchment_fetch_geojsons(
        pm.get_catchment_shapes_dir(username),
        target_ids,
        target_feats,
    )
    output_dir = pm.get_realtime_dynamics_dir(username)
    output_dir.mkdir(parents=True, exist_ok=True)

    user_key = _normalize_user_key(username)
    eff_lookback = (
        int(spinup_days) if norm_mode == 'coldstart' else hotstart_lookback
    )
    try:
        with _user_fetch_lock(user_key):
            summary = _execute_tracked_multimet_fetch(
                user_key=user_key,
                target_ids=target_ids,
                catchment_geojson_path=catchment_geojson_path,
                output_dir=output_dir,
                norm_mode=norm_mode,
                eff_lookback=eff_lookback,
                norm_ref_date=norm_ref_date,
                products=products,
                overwrite=bool(overwrite),
            )
    except RealtimeFetchCancelledError:
        status_payload = get_realtime_status(
            username=username,
            catchment_id=primary_id,
            requested_issue_date=norm_ref_date,
            model_id=model_id,
            catchment_ids=target_ids,
        )
        status_payload['status'] = 'cancelled'
        status_payload['cancelled'] = True
        status_payload['message'] = 'Download stopped by user.'
        return status_payload
    finally:
        if batch_temp_path is not None:
            with contextlib.suppress(OSError):
                batch_temp_path.unlink(missing_ok=True)

    ref_ts = pd.Timestamp(summary.reference_date).floor('D').tz_localize(None)
    status_payload = get_realtime_status(
        username=username,
        catchment_id=primary_id,
        requested_issue_date=_format_date_str(ref_ts),
        model_id=model_id,
        catchment_ids=target_ids,
    )
    status_payload['fetch_summary'] = {
        'mode': summary.mode,
        'reference_date': _format_date_str(ref_ts),
        'catchment_ids': target_ids,
        'basin_count': len(target_ids),
        'elapsed_seconds': round(float(summary.elapsed_seconds), 2),
        'products_written': {str(k): str(v) for k, v in summary.stores.items()},
        'windows': {
            str(k): [_format_date_str(w[0]), _format_date_str(w[1])]
            for k, w in summary.product_windows.items()
        },
    }
    return status_payload


def evict_forecast_model_cache(run_dir: Path | None = None) -> None:
    """Evict cached forecast model bundle(s) when a model is saved."""
    with _MODEL_CACHE_LOCK:
        if run_dir is None:
            _MODEL_CACHE.clear()
            return
        cache_key = str(run_dir.resolve())
        _MODEL_CACHE.pop(cache_key, None)


def _load_forecast_model_bundle(
    run_dir: Path | None = None,
    *,
    model_id: str | None = _DEFAULT_MODEL_ID,
    username: str | None = None,
) -> dict[str, Any]:
    """Load the trained ``MeanEmbeddingForecastLSTM`` and ``Scaler`` on CPU.

    Args:
        run_dir: Model run directory containing ``config.yml``, a
            ``model_epoch*.pt`` checkpoint, and ``scaler.zarr``. Defaults to
            resolving ``model_id`` via ``resolve_forecast_model_run_dir``.
        model_id: Identifier of the pretrained or user fine-tuned model.
        username: Active profile username when resolving ``user_*`` models.

    Raises:
        FileNotFoundError: If ``run_dir`` has no ``config.yml`` or no
            ``model_epoch*.pt`` checkpoint.
        ValueError: If the configured model architecture is not
            ``MeanEmbeddingForecastLSTM``.
    """
    target_dir = resolve_forecast_model_run_dir(
        model_id=model_id,
        username=username,
        run_dir=run_dir,
    )
    cache_key = str(target_dir.resolve())
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            _lru_set(_MODEL_CACHE, cache_key, cached, _MAX_MODEL_CACHE_ENTRIES)
            return cached

    config_path = assert_no_symlink_components(
        target_dir / 'config.yml', label='model config'
    )
    if not config_path.is_file():
        raise FileNotFoundError(
            f'Model run directory {target_dir} has no config.yml.'
        )

    cfg = Config(config_path, dev_mode=True)
    cfg.update_config(
        {
            'device': 'cpu',
            'compile': False,
            'run_dir': target_dir,
            'data_dir': target_dir,
        }
    )

    model = get_model(cfg).to(torch.device('cpu'))
    if not isinstance(model, MeanEmbeddingForecastLSTM):
        raise ValueError(  # noqa: TRY004
            'Real-time forecasting currently supports only '
            'MeanEmbeddingForecastLSTM models; got '
            f'{type(model).__name__}.'
        )
    _epoch, ckpt_path, _opt_path = resolve_checkpoint(
        target_dir, label='model run_dir'
    )
    ckpt_path = assert_no_symlink_components(
        ckpt_path, label='model checkpoint'
    )
    load_model_weights(
        model, ckpt_path, torch.device('cpu'), allow_new_embeddings=True
    )
    model.eval()

    scaler = Scaler(scaler_dir=target_dir, calculate_scaler=False)

    bundle = {
        'cfg': cfg,
        'model': model,
        'scaler': scaler,
        'head': model.head,
        'lock': threading.RLock(),
        'checkpoint_path': str(ckpt_path),
        'flatten_feature_list': flatten_feature_list,
        'product_name_from_feature': product_name_from_feature,
        'load_caravan_attributes': load_caravan_attributes,
    }
    with _MODEL_CACHE_LOCK:
        existing = _MODEL_CACHE.get(cache_key)
        if existing is not None:
            _lru_set(
                _MODEL_CACHE, cache_key, existing, _MAX_MODEL_CACHE_ENTRIES
            )
            return existing
        _lru_set(_MODEL_CACHE, cache_key, bundle, _MAX_MODEL_CACHE_ENTRIES)
        return bundle


def _to_attr_dataframe(res: object) -> pd.DataFrame | None:
    """Convert ``load_caravan_attributes`` output to a ``pandas.DataFrame``."""
    if res is None:
        return None
    if isinstance(res, pd.DataFrame):
        return res
    if isinstance(res, xr.Dataset):
        return res.to_dataframe()
    return None


def _read_profile_csv_attributes(
    csv_dirs: Sequence[Path],
    catchment_id: str,
) -> pd.Series | None:
    """Search flat CSV files in ``csv_dirs`` for ``catchment_id`` attributes."""
    merged: dict[str, Any] = {}
    for csv_dir in csv_dirs:
        if not csv_dir.is_dir() or is_link_or_junction(csv_dir):
            continue
        for csv_path in sorted(csv_dir.glob('*.csv')):
            if (
                is_link_or_junction(csv_path)
                or not csv_path.is_file()
                or csv_path.stat().st_size == 0
            ):
                continue
            try:
                resolved_csv = assert_no_symlink_components(
                    csv_path, label='attributes CSV'
                )
                df_csv = pd.read_csv(
                    io.StringIO(_read_text_nofollow(resolved_csv))
                )
            except (OSError, ValueError, pd.errors.ParserError):
                continue
            id_col = next(
                (
                    c
                    for c in ('gauge_id', 'basin', 'catchment_id', 'id')
                    if c in df_csv.columns
                ),
                None,
            )
            if id_col is None:
                continue
            matches = df_csv[df_csv[id_col].astype(str) == catchment_id]
            if not matches.empty:
                row = matches.iloc[-1]
                for col in df_csv.columns:
                    if col != id_col and pd.notna(row[col]):
                        merged[col] = row[col]
    return pd.Series(merged) if merged else None


def _lookup_row_in_df(
    df: pd.DataFrame | None, catchment_id: str
) -> pd.Series | None:
    """Extract a single ``pd.Series`` row for ``catchment_id`` from ``df``."""
    if df is None or catchment_id not in df.index:
        return None
    loc_res = df.loc[catchment_id]
    return loc_res.iloc[-1] if isinstance(loc_res, pd.DataFrame) else loc_res


_AREA_LOOKUP_KEYS: tuple[str, ...] = (
    'area_km2',
    'area',
    'basin_area',
    'SUB_AREA',
    'sub_area',
)


def _resolve_basin_area_km2(
    username: str | None,
    catchment_id: str,
    row: pd.Series,
) -> float:
    """Resolve positive finite drainage area (``km^2``) for ``catchment_id``."""
    pm = profile_manager.get_profile_manager()
    for feat in pm.load_watersheds(username):
        props = feat.get('properties', {})
        cid = props.get('catchment_id') or feat.get('id')
        if cid == catchment_id and isinstance(props, dict):
            if any(props.get(k) is not None for k in _AREA_LOOKUP_KEYS):
                return validate_positive_area_km2(props, basin_id=catchment_id)
            break

    return validate_positive_area_km2(row.to_dict(), basin_id=catchment_id)


def _extract_local_static_values(
    row: pd.Series,
    local_attr_features: Sequence[str],
) -> dict[str, float]:
    """Extract optional local static values from ``row`` (NaN if missing)."""
    local_vals: dict[str, float] = {}
    for feat in local_attr_features:
        raw_v = row.get(feat, np.nan)
        try:
            fval = float(raw_v)
        except (TypeError, ValueError):
            fval = float('nan')
        local_vals[feat] = fval if math.isfinite(fval) else float('nan')
    return local_vals


def _load_static_attributes_for_basin(
    username: str | None,
    catchment_id: str,
    attr_features: list[str],
    load_caravan_attributes_fn: Callable[..., Any],
    *,
    local_attr_features: Sequence[str] = (),
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Load global and optional local static attributes for ``catchment_id``.

    Raises:
        KeyError: If the catchment or any required global attribute is missing.
        ValueError: If any required global attribute is non-finite or a
            positive finite ``area_km2`` cannot be found.
    """
    pm = profile_manager.get_profile_manager()
    row: pd.Series | None = None

    statics_zarr = pm.get_statics_zarr_path(username)
    if not is_link_or_junction(statics_zarr) and is_zarr_dir(statics_zarr):
        loaded_attrs = load_caravan_attributes_fn(
            data_dir=pm.get_statics_dir(username)
        )
        try:
            row = _lookup_row_in_df(
                _to_attr_dataframe(loaded_attrs), catchment_id
            )
        finally:
            close_fn = getattr(loaded_attrs, 'close', None)
            if callable(close_fn):
                close_fn()

    csv_row = _read_profile_csv_attributes(
        [
            pm.get_caravan_attributes_dir(username),
            pm.get_attributes_dir(username),
        ],
        catchment_id,
    )
    if row is None:
        row = csv_row
    elif csv_row is not None:
        merged = row.to_dict()
        merged.update({k: v for k, v in csv_row.items() if pd.notna(v)})
        row = pd.Series(merged)

    if row is None:
        raise KeyError(
            f"Static attributes for catchment '{catchment_id}' were not found "
            'in the active user profile attribute stores.'
        )

    missing_cols = [f for f in attr_features if f not in row.index]
    if missing_cols:
        raise KeyError(
            f"Catchment '{catchment_id}' is missing required static "
            f'attributes: {missing_cols}'
        )

    area_km2 = _resolve_basin_area_km2(username, catchment_id, row)
    vals = np.array([float(row[f]) for f in attr_features], dtype=np.float32)
    non_finite_cols = [
        f
        for f, v in zip(attr_features, vals, strict=True)
        if not np.isfinite(v)
    ]
    if non_finite_cols:
        raise ValueError(
            f"Catchment '{catchment_id}' has non-finite required static "
            f'attributes: {non_finite_cols}'
        )

    local_vals = _extract_local_static_values(row, local_attr_features)
    return vals, area_km2, local_vals


def _resolve_var_in_ds(ds: xr.Dataset | None, feat: str) -> str | None:
    """Find matching variable name in ``ds`` without cross-model fallback."""
    if ds is None:
        return None
    candidates = [
        feat,
        feat.replace('_precipitation', '_precip'),
        feat.replace('_precip', '_precipitation'),
    ]
    for cand in candidates:
        if cand in ds.data_vars:
            return cand
    return None


def _scale_feature_array(
    scaler: Scaler, feat_name: str, arr: np.ndarray
) -> np.ndarray:
    """Scale ``arr`` using ``scaler.scaler[feat_name]``."""
    scaler_ds = scaler.scaler
    var_key = _resolve_var_in_ds(scaler_ds, feat_name)
    if var_key is None:
        raise KeyError(f"Feature '{feat_name}' is missing from scaler dataset.")
    center = float(scaler_ds[var_key].sel(parameter='center').to_numpy())
    scale = float(scaler_ds[var_key].sel(parameter='scale').to_numpy())
    if not math.isfinite(center) or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"Invalid scaler parameters for feature '{feat_name}': "
            f'center={center}, scale={scale}.'
        )
    return ((arr - center) / scale).astype(np.float32)


def _unpack_override_payloads(
    precip_overrides: dict[str, Any] | None,
    temp_overrides: dict[str, float] | None = None,
    product_overrides: dict[str, dict[str, dict[str, float]]] | None = None,
    *,
    is_what_if: bool = False,
) -> OverrideConfig:
    """Normalize precip, temp, and per-product override dictionaries."""
    clean_precip: dict[str, float] = {}
    clean_temp: dict[str, float] = dict(temp_overrides or {})
    clean_prod: dict[str, dict[str, dict[str, float]]] = dict(
        product_overrides or {}
    )
    what_if_flag = bool(is_what_if)

    if isinstance(precip_overrides, dict):
        if '__temp_overrides__' in precip_overrides and not clean_temp:
            raw_t = precip_overrides.get('__temp_overrides__')
            if isinstance(raw_t, dict):
                clean_temp = {
                    str(k): float(v) for k, v in raw_t.items() if v is not None
                }
        if '__product_overrides__' in precip_overrides and not clean_prod:
            raw_p = precip_overrides.get('__product_overrides__')
            if isinstance(raw_p, dict):
                clean_prod = raw_p
        if '__is_what_if__' in precip_overrides:
            what_if_flag = what_if_flag or bool(
                precip_overrides.get('__is_what_if__')
            )
        for k, v in precip_overrides.items():
            if (
                not str(k).startswith('__')
                and isinstance(v, (int, float, np.number))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            ):
                clean_precip[str(k)] = float(v)

    if clean_precip or clean_temp or clean_prod:
        what_if_flag = True

    return OverrideConfig(
        precip_overrides=clean_precip,
        temp_overrides=clean_temp,
        product_overrides=clean_prod,
        is_what_if=what_if_flag,
    )


def _classify_override_var_kind(feat: str) -> str | None:
    """Classify a feature as ``'precip'``, ``'temp'``, or ``None``."""
    lower = feat.lower()
    if 'dewpoint' in lower or lower.endswith(_EXCLUDED_FALLBACK_SUFFIXES):
        return None
    if 'precip' in lower:
        return 'precip'
    if 'temperature' in lower or lower.endswith('_temp'):
        return 'temp'
    return None


def _lookup_feature_override(
    prod: str,
    var_kind: str | None,
    d_str: str,
    overrides: OverrideConfig,
) -> float | None:
    """Resolve an override value for ``(prod, var_kind, d_str)``."""
    if var_kind not in ('precip', 'temp'):
        return None

    canon_prod = _normalize_product_name(prod)
    for raw_key, p_dict in overrides.product_overrides.items():
        if _normalize_product_name(str(raw_key)) == canon_prod and isinstance(
            p_dict, dict
        ):
            v_dict = p_dict.get(var_kind)
            if (
                isinstance(v_dict, dict)
                and d_str in v_dict
                and v_dict[d_str] is not None
            ):
                val = float(v_dict[d_str])
                if math.isfinite(val):
                    return max(0.0, val) if var_kind == 'precip' else val

    fallback_map = (
        overrides.precip_overrides
        if var_kind == 'precip'
        else overrides.temp_overrides
    )
    if d_str in fallback_map and fallback_map[d_str] is not None:
        val = float(fallback_map[d_str])
        if math.isfinite(val):
            return max(0.0, val) if var_kind == 'precip' else val

    return None


def _apply_date_overrides(
    arr: np.ndarray,
    dates: pd.DatetimeIndex,
    prod: str,
    var_kind: str | None,
    overrides: OverrideConfig,
) -> None:
    """In-place apply any matching date overrides to ``arr``."""
    if var_kind is None or not overrides.has_any:
        return
    for idx, d in enumerate(dates):
        ov = _lookup_feature_override(
            prod, var_kind, _format_date_str(d), overrides
        )
        if ov is not None:
            arr[idx] = ov


def _fill_forecast_lead_slice(
    sub: xr.Dataset,
    da: xr.DataArray,
    s_dates: pd.DatetimeIndex,
    t0: pd.Timestamp,
    fc_arr: np.ndarray,
) -> None:
    """Populate 1-indexed lead-time forecast values at ``t0``."""
    t0_matches = np.where(s_dates == t0)[0]
    if len(t0_matches) == 0:
        return
    fc_slice = da.isel(date=int(t0_matches[-1])).to_numpy()
    sorted_pos, sorted_days = _extract_sorted_lead_time_days(sub)
    lead_time = len(fc_arr)
    for pos, lt_day in zip(sorted_pos, sorted_days, strict=True):
        if 1 <= lt_day <= lead_time:
            fc_arr[lt_day - 1] = float(fc_slice[pos])


def _build_dynamic_feature_tensor(
    feat: str,
    prod: str,
    ds: xr.Dataset | None,
    tctx: TensorBuildContext,
    *,
    include_forecast: bool,
) -> torch.Tensor:
    """Assemble and scale a dynamic feature tensor ``[1, T, 1]``."""
    seq_len = len(tctx.hindcast_dates)
    lead_time = len(tctx.forecast_dates)
    var_name = _resolve_var_in_ds(ds, feat)
    hc_arr = np.full(seq_len, np.nan, dtype=np.float32)
    fc_arr = np.full(lead_time, np.nan, dtype=np.float32)
    var_kind = _classify_override_var_kind(feat)

    bkey = (
        _find_basin_key_in_ds(ds, tctx.catchment_id)
        if (ds is not None and var_name is not None)
        else None
    )
    if ds is not None and var_name is not None and bkey is not None:
        sub = ds.sel(basin=bkey)
        da = sub[var_name]
        if _is_compatible_summary_var(da, var_name, has_basin_dim=False):
            s_dates = pd.to_datetime(sub['date'].to_numpy()).floor('D')
            da_hc = (
                da.isel(lead_time=_resolve_day1_lead_index(sub))
                if 'lead_time' in da.dims
                else da
            )
            v_map = dict(zip(s_dates, da_hc.to_numpy(), strict=False))
            for i, d in enumerate(tctx.hindcast_dates):
                if d in v_map:
                    hc_arr[i] = float(v_map[d])
            if include_forecast and 'lead_time' in da.dims:
                _fill_forecast_lead_slice(sub, da, s_dates, tctx.t0, fc_arr)

    _apply_date_overrides(
        hc_arr, tctx.hindcast_dates, prod, var_kind, tctx.overrides
    )
    if include_forecast:
        _apply_date_overrides(
            fc_arr, tctx.forecast_dates, prod, var_kind, tctx.overrides
        )
    full_arr = _scale_feature_array(
        tctx.scaler, feat, np.concatenate([hc_arr, fc_arr])
    )
    return torch.from_numpy(full_arr.reshape(1, seq_len + lead_time, 1)).to(
        torch.float32
    )


def _resolve_feature_product_key(
    feat: str,
    group_key: str | None,
    open_datasets: Mapping[str, xr.Dataset],
    prod_from_feat: Callable[[str], str],
) -> str:
    """Resolve canonical product key using longest prefix and store match."""
    lower_feat = feat.lower()
    for prefix in _KNOWN_PRODUCT_PREFIXES:
        if lower_feat.startswith(prefix):
            return _normalize_product_name(prefix.rstrip('_'))
    if group_key:
        norm_group = _normalize_product_name(group_key)
        if (
            norm_group in open_datasets
            and _resolve_var_in_ds(open_datasets[norm_group], feat) is not None
        ):
            return norm_group
    fallback_prod = _normalize_product_name(str(prod_from_feat(feat)))
    if (
        fallback_prod in open_datasets
        and _resolve_var_in_ds(open_datasets[fallback_prod], feat) is not None
    ):
        return fallback_prod
    if group_key:
        return _normalize_product_name(group_key)
    return fallback_prod


def _build_grouped_dynamic_tensors(
    groups: Mapping[str, Sequence[str]],
    open_datasets: Mapping[str, xr.Dataset],
    prod_from_feat: Callable[[str], str],
    tctx: TensorBuildContext,
    *,
    include_forecast: bool,
) -> dict[str, torch.Tensor]:
    """Assemble scaled dynamic tensors for all feature groups."""
    tensors: dict[str, torch.Tensor] = {}
    for grp_key, feats in groups.items():
        for feat in feats:
            prod = _resolve_feature_product_key(
                feat, grp_key, open_datasets, prod_from_feat
            )
            tensors[feat] = _build_dynamic_feature_tensor(
                feat=feat,
                prod=prod,
                ds=open_datasets.get(prod),
                tctx=tctx,
                include_forecast=include_forecast,
            )
    return tensors


def _scale_local_static_tensors(
    scaler: Scaler,
    local_attr_features: Sequence[str],
    local_attr_vals: Mapping[str, float],
) -> dict[str, torch.Tensor]:
    """Scale optional local static attribute values into ``[1, 1]`` tensors."""
    x_s_local: dict[str, torch.Tensor] = {}
    for feat in local_attr_features:
        raw_v = local_attr_vals.get(feat, float('nan'))
        if math.isfinite(raw_v):
            scaled_v = float(
                _scale_feature_array(
                    scaler, feat, np.array([raw_v], dtype=np.float32)
                )[0]
            )
        else:
            scaled_v = float('nan')
        x_s_local[feat] = torch.tensor([[scaled_v]], dtype=torch.float32)
    return x_s_local


def _assemble_inference_tensors(
    username: str | None,
    catchment_id: str,
    issue_date: pd.Timestamp,
    bundle: dict[str, Any],
    overrides: OverrideConfig,
) -> tuple[dict[str, Any], pd.DatetimeIndex, pd.DatetimeIndex, float]:
    """Build scaled PyTorch inputs for ``MeanEmbeddingForecastLSTM``."""
    cfg = bundle['cfg']
    scaler: Scaler = bundle['scaler']
    flatten_fn = bundle['flatten_feature_list']
    prod_from_feat = bundle['product_name_from_feature']

    seq_len = int(cfg.seq_length or _DEFAULT_SPINUP_DAYS)
    lead_time = int(cfg.lead_time or _DEFAULT_LEAD_TIME_DAYS)

    t0 = pd.Timestamp(issue_date).floor('D').tz_localize(None)
    hindcast_dates = pd.date_range(
        t0 - pd.Timedelta(days=seq_len), t0 - pd.Timedelta(days=1), freq='D'
    )
    forecast_dates = pd.date_range(
        t0, t0 + pd.Timedelta(days=lead_time - 1), freq='D'
    )

    hc_groups = (
        group_features_list(cfg.hindcast_inputs) if cfg.hindcast_inputs else {}
    )
    fc_groups = (
        group_features_list(cfg.forecast_inputs) if cfg.forecast_inputs else {}
    )
    attr_features = flatten_fn(cfg.static_attributes)
    local_attr_features = (
        flatten_fn(cfg.local_static_attributes)
        if getattr(cfg, 'local_static_attributes', None)
        else []
    )

    open_datasets: dict[str, xr.Dataset] = {}
    for p_name, s_path in _discover_zarr_stores(username).items():
        if is_link_or_junction(s_path) or not is_zarr_dir(s_path):
            continue
        ds_obj = _open_cached_zarr_window(s_path, hindcast_dates, t0)
        open_datasets.setdefault(_normalize_product_name(p_name), ds_obj)
        open_datasets.setdefault(p_name.lower(), ds_obj)

    tctx = TensorBuildContext(
        catchment_id=catchment_id,
        hindcast_dates=hindcast_dates,
        forecast_dates=forecast_dates,
        t0=t0,
        scaler=scaler,
        overrides=overrides,
    )
    model_x_d_hindcast = _build_grouped_dynamic_tensors(
        hc_groups, open_datasets, prod_from_feat, tctx, include_forecast=False
    )
    model_x_d_forecast = _build_grouped_dynamic_tensors(
        fc_groups, open_datasets, prod_from_feat, tctx, include_forecast=True
    )

    attr_vals, area_km2, local_attr_vals = _load_static_attributes_for_basin(
        username,
        catchment_id,
        attr_features,
        bundle['load_caravan_attributes'],
        local_attr_features=local_attr_features,
    )
    scaled_attrs = np.array(
        [
            float(
                _scale_feature_array(
                    scaler, a_name, np.array([val], dtype=np.float32)
                )[0]
            )
            for a_name, val in zip(attr_features, attr_vals, strict=True)
        ],
        dtype=np.float32,
    )
    model_x_s = torch.from_numpy(scaled_attrs.reshape(1, -1)).to(torch.float32)

    model_input: dict[str, Any] = {
        'x_d_hindcast': model_x_d_hindcast,
        'x_d_forecast': model_x_d_forecast,
        'x_s': model_x_s,
    }
    if local_attr_features:
        model_input['x_s_local'] = _scale_local_static_tensors(
            scaler, local_attr_features, local_attr_vals
        )

    return model_input, hindcast_dates, forecast_dates, area_km2


def _to_3d_state_tensor(arr: np.ndarray) -> torch.Tensor:
    """Convert a saved numpy LSTM state array to a 3D float32 tensor."""
    t = torch.from_numpy(arr).to(dtype=torch.float32)
    while t.ndim < _NDIM_3D:
        t = t.unsqueeze(0)
    return t


def _save_lstm_state_if_finite(  # noqa: PLR0913
    *,
    state_path: Path,
    state_date: str,
    static_emb: torch.Tensor,
    hc_point: torch.Tensor,
    states: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    context_label: str = 'saved state write',
) -> None:
    """Persist hindcast/forecast LSTM states atomically if all values finite."""
    h_hind, c_hind, h_fore, c_fore = states
    if not (
        bool(torch.isfinite(static_emb).all())
        and bool(torch.isfinite(hc_point).all())
        and all(bool(torch.isfinite(t).all()) for t in states)
    ):
        logger.warning(
            'Skipping %s for %s because hindcast predictions or hidden '
            'states are non-finite.',
            context_label,
            state_path,
        )
        return
    h_hind_np = h_hind.detach().cpu().numpy()
    c_hind_np = c_hind.detach().cpu().numpy()
    _atomic_save_npz(
        state_path,
        {
            'h_hindcast': h_hind_np,
            'c_hindcast': c_hind_np,
            'h_forecast': h_fore.detach().cpu().numpy(),
            'c_forecast': c_fore.detach().cpu().numpy(),
            'h_n': h_hind_np,
            'c_n': c_hind_np,
            'date': np.array(state_date, dtype='U10'),
        },
    )


def _execute_coldstart_forward_and_save(
    model: MeanEmbeddingForecastLSTM,
    model_input: dict[str, Any],
    state_path: Path,
    expected_state_date: str,
    *,
    is_what_if: bool,
) -> dict[str, torch.Tensor]:
    """Run Cold-Start forward + state save in a single LSTM pass."""
    full_seq_len = int(model.cfg.seq_length or _DEFAULT_SPINUP_DAYS)
    orig_seq_length = model.seq_length
    try:
        model.seq_length = full_seq_len
        model.__dict__.pop('_preloaded_state', None)
        if is_what_if:
            return model(model_input)

        forward_data = ForwardData.from_forward_data(
            model_input, model.config_data
        )
        static_emb = model._calc_static_embedding(forward_data)  # noqa: SLF001
        hc_emb, fc_emb = model._calc_mean_embeddings(  # noqa: SLF001
            forward_data, static_emb
        )
        hc_missing = model._missing_steps(hc_emb)  # noqa: SLF001
        fc_missing = hc_missing | model._missing_steps(fc_emb)  # noqa: SLF001

        hc_hind_out, (h_hind, c_hind) = model._calc_lstm(  # noqa: SLF001
            lstm=model.hindcast_lstm,
            masked_mean_embeddings=hc_emb[:, :full_seq_len, :],
            static_embedding=static_emb,
            return_state=True,
        )
        fc_hind_out, (h_fore, c_fore) = model._calc_lstm(  # noqa: SLF001
            lstm=model.forecast_lstm,
            masked_mean_embeddings=fc_emb[:, :full_seq_len, :],
            static_embedding=static_emb,
            other_inputs=hc_hind_out,
            return_state=True,
        )
        hc_lead_out = model._calc_lstm(  # noqa: SLF001
            lstm=model.hindcast_lstm,
            masked_mean_embeddings=hc_emb[:, full_seq_len:, :],
            static_embedding=static_emb,
            initial_state=(h_hind, c_hind),
        )
        fc_lead_out = model._calc_lstm(  # noqa: SLF001
            lstm=model.forecast_lstm,
            masked_mean_embeddings=fc_emb[:, full_seq_len:, :],
            static_embedding=static_emb,
            other_inputs=hc_lead_out,
            initial_state=(h_fore, c_fore),
        )
        forecast_state = torch.cat([fc_hind_out, fc_lead_out], dim=1)
        pred_dict = {
            key: value.masked_fill(fc_missing, float('nan'))
            for key, value in model._calc_head(forecast_state).items()  # noqa: SLF001
        }
        _save_lstm_state_if_finite(
            state_path=state_path,
            state_date=expected_state_date,
            static_emb=static_emb,
            hc_point=model.point_prediction(pred_dict)[:, :full_seq_len],
            states=(h_hind, c_hind, h_fore, c_fore),
            context_label='saved state write',
        )
        return pred_dict
    finally:
        model.seq_length = orig_seq_length
        model.__dict__.pop('_preloaded_state', None)


def _load_saved_state_arrays(
    state_path: Path,
) -> tuple[str, dict[str, np.ndarray]]:
    """Read saved LSTM hidden/cell arrays and date stamp without symlinks."""
    resolved_state = assert_no_symlink_components(
        state_path, label='state file'
    )
    fd = open_nofollow_regular_fd(resolved_state)
    with os.fdopen(fd, 'rb') as fh, np.load(fh, allow_pickle=False) as st_npz:
        files = set(st_npz.files)
        state_date_str = str(st_npz['date'].item()) if 'date' in files else ''
        h_hind = (
            st_npz['h_hindcast'] if 'h_hindcast' in files else st_npz['h_n']
        ).copy()
        c_hind = (
            st_npz['c_hindcast'] if 'c_hindcast' in files else st_npz['c_n']
        ).copy()
        h_fore = (
            st_npz['h_forecast'].copy()
            if 'h_forecast' in files
            else h_hind.copy()
        )
        c_fore = (
            st_npz['c_forecast'].copy()
            if 'c_forecast' in files
            else c_hind.copy()
        )
    return state_date_str, {
        'h_hindcast': h_hind,
        'c_hindcast': c_hind,
        'h_forecast': h_fore,
        'c_forecast': c_fore,
    }


def _advance_and_save_hotstart_state(  # noqa: PLR0913
    *,
    model: MeanEmbeddingForecastLSTM,
    pred_dict: dict[str, torch.Tensor],
    state_arrays: Mapping[str, np.ndarray],
    delta_days: int,
    state_path: Path,
    expected_state_ts: pd.Timestamp,
) -> None:
    """Advance saved LSTM state across ``delta_days`` and persist atomically."""
    h_hind_init = (
        _to_3d_state_tensor(state_arrays['h_hindcast']),
        _to_3d_state_tensor(state_arrays['c_hindcast']),
    )
    h_fore_init = (
        _to_3d_state_tensor(state_arrays['h_forecast']),
        _to_3d_state_tensor(state_arrays['c_forecast']),
    )
    static_rep = (
        pred_dict['static_embedding'].unsqueeze(1).repeat(1, delta_days, 1)
    )
    hind_in = torch.cat(
        [pred_dict['hindcast_embedding'][:, :delta_days, :], static_rep],
        dim=-1,
    ).nan_to_num(nan=0.0)
    hind_step_out, (h_hind_new, c_hind_new) = model.hindcast_lstm(
        input=hind_in, hx=h_hind_init
    )
    fore_in = torch.cat(
        [
            pred_dict['forecast_embedding'][:, :delta_days, :],
            hind_step_out,
            static_rep,
        ],
        dim=-1,
    ).nan_to_num(nan=0.0)
    _, (h_fore_new, c_fore_new) = model.forecast_lstm(
        input=fore_in, hx=h_fore_init
    )
    _save_lstm_state_if_finite(
        state_path=state_path,
        state_date=_format_date_str(expected_state_ts),
        static_emb=pred_dict['static_embedding'],
        hc_point=model.point_prediction(pred_dict)[:, :delta_days],
        states=(h_hind_new, c_hind_new, h_fore_new, c_fore_new),
        context_label='Hot-Start state advance',
    )


def _execute_hotstart_forward_and_advance(
    model: MeanEmbeddingForecastLSTM,
    model_input: dict[str, Any],
    state_path: Path,
    expected_state_ts: pd.Timestamp,
    *,
    is_what_if: bool,
) -> dict[str, torch.Tensor]:
    """Run Hot-Start inference and advance state if ``state_date < t0 - 1``."""
    full_seq_len = int(model.cfg.seq_length or _DEFAULT_SPINUP_DAYS)
    lead_time = int(model.cfg.lead_time or _DEFAULT_LEAD_TIME_DAYS)

    state_date_str, state_arrays = _load_saved_state_arrays(state_path)
    state_ts = pd.Timestamp(state_date_str).floor('D').tz_localize(None)
    delta_days = int((expected_state_ts - state_ts).days)
    if delta_days < 0 or delta_days > full_seq_len:
        raise ValueError(
            f"Saved state date '{state_date_str}' cannot be used for target "
            f"state date '{_format_date_str(expected_state_ts)}' "
            f'(delta_days={delta_days}, seq_length={full_seq_len}).'
        )

    orig_seq_length = model.seq_length
    try:
        with tempfile.TemporaryDirectory() as tmp_state_dir:
            canonical_state_path = Path(tmp_state_dir) / 'state.npz'
            np.savez(canonical_state_path, **state_arrays)
            model.load_state_from_disk(canonical_state_path)
        preloaded = model.__dict__.get('_preloaded_state')
        if isinstance(preloaded, dict):
            for k, arr in state_arrays.items():
                preloaded.setdefault(k, arr)

        model.seq_length = delta_days
        tail_steps = delta_days + lead_time
        hot_input: dict[str, Any] = {
            'x_d_hindcast': {
                k: v[:, -tail_steps:, :]
                for k, v in model_input['x_d_hindcast'].items()
            },
            'x_d_forecast': {
                k: v[:, -tail_steps:, :]
                for k, v in model_input['x_d_forecast'].items()
            },
            'x_s': model_input['x_s'],
        }
        if 'x_s_local' in model_input:
            hot_input['x_s_local'] = model_input['x_s_local']

        need_advance = delta_days > 0 and not is_what_if
        pred_dict = model(hot_input, return_embeddings=need_advance)
        if need_advance:
            _advance_and_save_hotstart_state(
                model=model,
                pred_dict=pred_dict,
                state_arrays=state_arrays,
                delta_days=delta_days,
                state_path=state_path,
                expected_state_ts=expected_state_ts,
            )
        return pred_dict
    finally:
        model.seq_length = orig_seq_length
        model.__dict__.pop('_preloaded_state', None)


_CMAL_QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)
_CMAL_NR_ITERATIONS = 20


def _compute_cmal_quantiles(
    mu: torch.Tensor,
    b: torch.Tensor,
    tau: torch.Tensor,
    pi: torch.Tensor,
    *,
    quantile_levels: tuple[float, ...] = _CMAL_QUANTILE_LEVELS,
) -> torch.Tensor:
    """Invert CMAL mixture CDF via safeguarded Newton-Raphson.

    Args:
        mu: Component locations ``[B, T, K]``.
        b: Component scales ``[B, T, K]``.
        tau: Component asymmetries ``[B, T, K]``.
        pi: Component weights ``[B, T, K]`` (normalized internally).
        quantile_levels: Target probability levels in ``(0, 1)``.

    Returns:
        Quantile tensor of shape ``[B, T, len(quantile_levels)]`` in float32.
    """
    with autocast_disabled(mu.device.type), torch.no_grad():
        mu_f = mu.detach().float()
        b_f = b.detach().float()
        tau_f = tau.detach().float()
        pi_f = pi.detach().float()
        eps = 1e-6

        invalid_step = (
            (~torch.isfinite(mu_f)).any(dim=2, keepdim=True)
            | (~torch.isfinite(b_f)).any(dim=2, keepdim=True)
            | (~torch.isfinite(tau_f)).any(dim=2, keepdim=True)
            | (~torch.isfinite(pi_f)).any(dim=2, keepdim=True)
        )
        pi_sum = pi_f.sum(dim=-1, keepdim=True).clamp(min=eps)
        pi_norm = pi_f / pi_sum

        tau_c_in = torch.clamp(tau_f, min=eps, max=1.0 - eps)
        b_in = torch.clamp(b_f, min=eps)

        mu_e = mu_f.unsqueeze(3)
        b_e = b_in.unsqueeze(3)
        tau_e = tau_c_in.unsqueeze(3)
        tau_comp = 1.0 - tau_e
        pi_e = pi_norm.unsqueeze(3)

        q = torch.tensor(
            quantile_levels, device=mu_f.device, dtype=torch.float32
        ).view(1, 1, 1, -1)

        ppfs = torch.where(
            q <= tau_e,
            mu_e + (b_e / tau_comp) * torch.log(q / tau_e),
            mu_e - (b_e / tau_e) * torch.log((1.0 - q) / tau_comp),
        )
        low = torch.amin(ppfs, dim=2, keepdim=True)
        high = torch.amax(ppfs, dim=2, keepdim=True)
        k = torch.mean(ppfs, dim=2, keepdim=True).clamp(low, high)

        for _ in range(_CMAL_NR_ITERATIONS):
            indicator = k > mu_e
            z = (k - mu_e) / b_e
            cdf = torch.where(
                indicator,
                1.0 - tau_comp * torch.exp(-tau_e * z),
                tau_e * torch.exp(z * tau_comp),
            )
            exponent = torch.where(indicator, -tau_e * z, tau_comp * z)
            pdf = (tau_e * tau_comp / b_e) * torch.exp(exponent)
            mix_cdf = torch.sum(cdf * pi_e, dim=2, keepdim=True)
            mix_pdf = torch.sum(pdf * pi_e, dim=2, keepdim=True)
            low = torch.where(mix_cdf <= q, k, low)
            high = torch.where(mix_cdf >= q, k, high)
            proposal = k - (mix_cdf - q) / (mix_pdf + eps)
            inside = (proposal > low) & (proposal < high)
            k = torch.where(
                inside | (proposal == k), proposal, 0.5 * (low + high)
            )

        out = k.squeeze(2)
        return out.masked_fill(invalid_step, float('nan'))


def _unscale_predictions(
    pred_dict: dict[str, torch.Tensor],
    bundle: dict[str, Any],
    area_km2: float,
    lead_time: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Unscale model predictions to ``mm/day`` and ``m^3/s`` (CMS)."""
    cfg = bundle['cfg']
    model = bundle['model']
    scaler: Scaler = bundle['scaler']
    target_var = cfg.target_variables[0]

    scaler_ds = scaler.scaler
    if target_var not in scaler_ds.data_vars:
        raise KeyError(
            f"Target variable '{target_var}' is missing from scaler dataset."
        )
    y_center = float(scaler_ds[target_var].sel(parameter='center').to_numpy())
    y_scale = float(scaler_ds[target_var].sel(parameter='scale').to_numpy())
    if (
        not math.isfinite(y_center)
        or not math.isfinite(y_scale)
        or y_scale <= 0.0
    ):
        raise ValueError(
            f"Invalid scaler parameters for target '{target_var}': "
            f'center={y_center}, scale={y_scale}.'
        )

    cms_factor = float(area_km2) * _CMS_PER_MM_DAY_KM2
    head_name = str(getattr(cfg, 'head', '') or '').strip().lower()
    neg_handling = (
        str(getattr(cfg, 'negative_sample_handling', '') or '').strip().lower()
    )
    clip_targets = tuple(getattr(cfg, 'clip_targets_to_zero', ()) or ())
    should_clip_zero = neg_handling == 'clip' or target_var in clip_targets

    prob_quantiles_cms: dict[str, np.ndarray] = {}
    if head_name in ('cmal', 'cmal_deterministic') and {
        'mu',
        'b',
        'tau',
        'pi',
    }.issubset(pred_dict):
        n_dist = (
            getattr(model.head, 'n_distributions', None)
            or getattr(cfg, 'n_distributions', None)
            or pred_dict['mu'].shape[-1]
        )
        mu, b, tau, pi = (
            pred_dict[k][:, :, :n_dist] for k in ('mu', 'b', 'tau', 'pi')
        )
        q_scaled = _compute_cmal_quantiles(mu, b, tau, pi)
        q_unscaled = q_scaled.squeeze(0).cpu().numpy() * y_scale + y_center
        q_mm_all = (
            np.where(np.isnan(q_unscaled), np.nan, np.maximum(0.0, q_unscaled))
            if should_clip_zero
            else q_unscaled
        )
        prob_quantiles_cms = {
            'q05': (q_mm_all[:, 0] * cms_factor)[-lead_time:],
            'q25': (q_mm_all[:, 1] * cms_factor)[-lead_time:],
            'q75': (q_mm_all[:, 3] * cms_factor)[-lead_time:],
            'q95': (q_mm_all[:, 4] * cms_factor)[-lead_time:],
        }
        raw_red = getattr(cfg, 'tester_sample_reduction', 'mean')
        red_val = (
            (
                raw_red.value
                if isinstance(raw_red, enum.Enum)
                else str(raw_red or 'mean')
            )
            .strip()
            .lower()
        )
        if red_val == 'median':
            mm_per_day = q_mm_all[:, 2]
        else:
            y_hat_scaled = model.point_prediction(pred_dict)
            raw_mm = (
                (y_hat_scaled * y_scale + y_center)
                .squeeze(0)
                .squeeze(-1)
                .cpu()
                .numpy()
            )
            mm_per_day = (
                np.where(np.isnan(raw_mm), np.nan, np.maximum(0.0, raw_mm))
                if should_clip_zero
                else raw_mm
            )
        return mm_per_day, mm_per_day * cms_factor, prob_quantiles_cms

    y_hat_scaled = model.point_prediction(pred_dict)
    unscaled_y = y_hat_scaled * y_scale + y_center
    raw_mm = unscaled_y.squeeze(0).squeeze(-1).cpu().numpy()
    mm_per_day = np.where(np.isnan(raw_mm), np.nan, np.maximum(0.0, raw_mm))
    q_cms = mm_per_day * cms_factor

    for q_key in ('q05', 'q25', 'q75', 'q95'):
        if q_key in pred_dict and isinstance(pred_dict[q_key], torch.Tensor):
            q_raw = (
                (pred_dict[q_key] * y_scale + y_center)
                .squeeze(0)
                .squeeze(-1)
                .cpu()
                .numpy()
            )
            q_mm = np.where(np.isnan(q_raw), np.nan, np.maximum(0.0, q_raw))
            prob_quantiles_cms[q_key] = (q_mm * cms_factor)[-lead_time:]

    return mm_per_day, q_cms, prob_quantiles_cms


def _format_forecast_and_hindcast_series(
    mm_per_day: np.ndarray,
    q_cms: np.ndarray,
    prob_quantiles_cms: dict[str, np.ndarray],
    hindcast_dates: pd.DatetimeIndex,
    forecast_dates: pd.DatetimeIndex,
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], float | None, str | None
]:
    """Format unscaled arrays into forecast and hindcast point lists."""
    lead_time = len(forecast_dates)
    fc_mm = mm_per_day[-lead_time:]
    fc_cms = q_cms[-lead_time:]

    forecast_series: list[dict[str, Any]] = []
    peak_q: float | None = None
    peak_date: str | None = None
    for idx, d in enumerate(forecast_dates):
        q_val = _clean_float(fc_cms[idx])
        mm_val = _clean_float(fc_mm[idx])
        d_str = _format_date_str(d)
        if q_val is not None and (peak_q is None or q_val >= peak_q):
            peak_q = q_val
            peak_date = d_str

        def _get_quantile(q_name: str, step_idx: int) -> float | None:
            if q_name not in prob_quantiles_cms:
                return None
            val = _clean_float(prob_quantiles_cms[q_name][step_idx])
            return round(val, 3) if val is not None else None

        forecast_series.append(
            {
                'lead_time_days': idx + 1,
                'date': d_str,
                'discharge_cms': round(q_val, 3) if q_val is not None else None,
                'discharge_mm_day': (
                    round(mm_val, 4) if mm_val is not None else None
                ),
                'q05_cms': _get_quantile('q05', idx),
                'q25_cms': _get_quantile('q25', idx),
                'q75_cms': _get_quantile('q75', idx),
                'q95_cms': _get_quantile('q95', idx),
            }
        )

    hindcast_series: list[dict[str, Any]] = []
    if len(q_cms) > lead_time:
        hc_cms = q_cms[:-lead_time]
        hc_mm = mm_per_day[:-lead_time]
        tail_len = min(_HINDCAST_TAIL_DAYS, len(hc_cms))
        for d, q_v, m_v in zip(
            hindcast_dates[-tail_len:],
            hc_cms[-tail_len:],
            hc_mm[-tail_len:],
            strict=False,
        ):
            q_clean = _clean_float(q_v)
            m_clean = _clean_float(m_v)
            hindcast_series.append(
                {
                    'date': _format_date_str(d),
                    'discharge_cms': (
                        round(q_clean, 3) if q_clean is not None else None
                    ),
                    'discharge_mm_day': (
                        round(m_clean, 4) if m_clean is not None else None
                    ),
                }
            )
    return forecast_series, hindcast_series, peak_q, peak_date


def _resolve_effective_model_id(
    model_id: str | None,
    model_run_dir: Path | str | None,
) -> str:
    """Derive a collision-free model ID for a custom ``model_run_dir``."""
    clean_id = (model_id or _DEFAULT_MODEL_ID).strip() or _DEFAULT_MODEL_ID
    if model_run_dir is not None and clean_id == _DEFAULT_MODEL_ID:
        return Path(model_run_dir).name or clean_id
    return clean_id


def _run_forecast_model_single(
    username: str | None,
    catchment_id: str,
    t0: pd.Timestamp,
    bundle: dict[str, Any],
    overrides: OverrideConfig,
) -> dict[str, Any]:
    """Run ``MeanEmbeddingForecastLSTM`` for a single catchment."""
    norm_mode = bundle['active_mode']
    model_id = bundle['active_model_id']
    issue_date_str = _format_date_str(t0)
    expected_state_ts = t0 - pd.Timedelta(days=1)
    expected_state_date = _format_date_str(expected_state_ts)
    state_path = get_state_file_path(
        username=username, catchment_id=catchment_id, model_id=model_id
    )

    cfg = bundle['cfg']
    model: MeanEmbeddingForecastLSTM = bundle['model']
    lead_time = int(cfg.lead_time or _DEFAULT_LEAD_TIME_DAYS)

    model_input, hindcast_dates, forecast_dates, area_km2 = (
        _assemble_inference_tensors(
            username=username,
            catchment_id=catchment_id,
            issue_date=t0,
            bundle=bundle,
            overrides=overrides,
        )
    )

    with bundle['lock'], torch.no_grad():
        if norm_mode == 'coldstart':
            pred_dict = _execute_coldstart_forward_and_save(
                model=model,
                model_input=model_input,
                state_path=state_path,
                expected_state_date=expected_state_date,
                is_what_if=overrides.is_what_if,
            )
        else:
            pred_dict = _execute_hotstart_forward_and_advance(
                model=model,
                model_input=model_input,
                state_path=state_path,
                expected_state_ts=expected_state_ts,
                is_what_if=overrides.is_what_if,
            )

        mm_per_day, q_cms, prob_quantiles_cms = _unscale_predictions(
            pred_dict=pred_dict,
            bundle=bundle,
            area_km2=area_km2,
            lead_time=lead_time,
        )

    forecast_series, hindcast_series, peak_q, peak_date = (
        _format_forecast_and_hindcast_series(
            mm_per_day=mm_per_day,
            q_cms=q_cms,
            prob_quantiles_cms=prob_quantiles_cms,
            hindcast_dates=hindcast_dates,
            forecast_dates=forecast_dates,
        )
    )
    saved_state = inspect_saved_state(
        username=username, catchment_id=catchment_id, model_id=model_id
    )
    window_start = (
        hindcast_series[0]['date']
        if hindcast_series
        else _format_date_str(t0 - pd.Timedelta(days=_HINDCAST_TAIL_DAYS))
    )
    window_end = (
        forecast_series[-1]['date']
        if forecast_series
        else _format_date_str(t0 + pd.Timedelta(days=lead_time - 1))
    )
    observed_streamflow = load_realtime_streamflow_series(
        username=username,
        catchment_id=catchment_id,
        start_date=window_start,
        end_date=window_end,
    )
    return_periods = load_basin_return_periods(
        username=username, catchment_id=catchment_id
    )

    result_payload = {
        'status': 'success',
        'mode': norm_mode,
        'is_what_if': overrides.is_what_if,
        'basin_id': catchment_id,
        'catchment_id': catchment_id,
        'model_id': model_id,
        'checkpoint_path': bundle['checkpoint_path'],
        'issue_date': issue_date_str,
        'expected_state_date': expected_state_date,
        'area_km2': round(float(area_km2), 2),
        'lead_time_days': lead_time,
        'peak_discharge_cms': round(peak_q, 3) if peak_q is not None else None,
        'peak_date': peak_date,
        'hindcast_tail': hindcast_series,
        'forecast': forecast_series,
        'has_observed_streamflow': any(
            pt['discharge_cms'] is not None for pt in observed_streamflow
        ),
        'observed_streamflow': observed_streamflow,
        'return_periods': return_periods,
        'saved_state': saved_state,
    }
    if not overrides.is_what_if:
        result_payload = save_cached_daily_forecast(
            username=username,
            catchment_id=catchment_id,
            result_payload=result_payload,
            model_id=model_id,
        )
    return result_payload


def _init_user_run_progress(  # noqa: PLR0913
    user_key: str,
    target_ids: list[str],
    norm_mode: str,
    model_id: str,
    issue_date_str: str,
    *,
    is_what_if: bool = False,
) -> dict[str, Any]:
    """Initialize per-basin model inference progress for a user."""
    now = time.time()
    basins_map: dict[str, dict[str, Any]] = {}
    for idx, cid in enumerate(target_ids):
        basins_map[cid] = {
            'catchment_id': cid,
            'index': idx,
            'status': 'queued',
            'percent': 0.0,
            'started_at': None,
            'elapsed_seconds': 0.0,
            'peak_discharge_cms': None,
            'peak_date': None,
        }
    mode_label = 'Hot Start' if norm_mode == 'hotstart' else 'Cold Start'
    first_basin = target_ids[0] if target_ids else None
    state: dict[str, Any] = {
        'active': True,
        'status': 'running',
        'username': user_key,
        'mode': norm_mode,
        'is_what_if': bool(is_what_if),
        'model_id': model_id,
        'issue_date': issue_date_str,
        'catchment_id': first_basin,
        'catchment_ids': list(target_ids),
        'basins_order': list(target_ids),
        'started_at': now,
        'updated_at': now,
        'elapsed_seconds': 0.0,
        'current_basin': first_basin,
        'current_basin_index': 0,
        'completed_basins_count': 0,
        'completed_basins': [],
        'total_basins_count': len(target_ids),
        'overall_percent': 0.0,
        'message': (
            f'Running {mode_label} inference (1/{len(target_ids)}): '
            f'{first_basin}...'
            if first_basin
            else f'Preparing {mode_label} inference...'
        ),
        'error': None,
        'basins': basins_map,
    }
    with _RUN_PROGRESS_LOCK:
        _lru_set(
            _RUN_PROGRESS_BY_USER, user_key, state, _MAX_USER_STATE_ENTRIES
        )
    return state


def _update_user_run_progress_step(  # noqa: C901, PLR0913, PLR0915
    user_key: str,
    *,
    event: str,
    basin_id: str | None = None,
    basin_index: int = 0,
    basin_elapsed: float = 0.0,
    peak_discharge_cms: float | None = None,
    peak_date: str | None = None,
    error: str | None = None,
) -> None:
    """Update per-basin model inference progress state in a thread-safe way."""
    now = time.time()
    with _RUN_PROGRESS_LOCK:
        state = _RUN_PROGRESS_BY_USER.get(user_key)
        if state is None:
            return
        state['updated_at'] = now
        state['elapsed_seconds'] = round(
            max(0.0, now - float(state.get('started_at') or now)), 2
        )
        total = max(1, int(state.get('total_basins_count') or 1))
        mode_label = (
            'Hot Start' if state.get('mode') == 'hotstart' else 'Cold Start'
        )
        basins_map: dict[str, dict[str, Any]] = state.get('basins', {})
        order: list[str] = state.get('basins_order', [])

        if event == 'basin_start' and basin_id:
            state['current_basin'] = basin_id
            state['current_basin_index'] = basin_index
            b_entry = basins_map.get(basin_id)
            if b_entry is not None:
                b_entry['status'] = 'running'
                b_entry['percent'] = 50.0
                b_entry['started_at'] = now
            done_cnt = int(state.get('completed_basins_count') or 0)
            state['overall_percent'] = round(
                min(99.0, 100.0 * (done_cnt + 0.25) / total), 1
            )
            state['message'] = (
                f'Running {mode_label} ({basin_index + 1}/{total}): '
                f'{basin_id}...'
            )
        elif event == 'basin_complete' and basin_id:
            b_entry = basins_map.get(basin_id)
            if b_entry is not None:
                b_entry['status'] = 'completed'
                b_entry['percent'] = 100.0
                b_entry['elapsed_seconds'] = round(basin_elapsed, 2)
                b_entry['peak_discharge_cms'] = peak_discharge_cms
                b_entry['peak_date'] = peak_date
            completed = [
                cid
                for cid in order
                if basins_map.get(cid, {}).get('status') == 'completed'
            ]
            state['completed_basins'] = completed
            state['completed_basins_count'] = len(completed)
            state['overall_percent'] = round(
                min(100.0, 100.0 * len(completed) / total), 1
            )
            state['message'] = (
                f'Completed {len(completed)}/{total} basin(s) '
                f'({basin_id} in {basin_elapsed:.2f}s)'
            )
        elif event == 'complete':
            for cid in order:
                b_entry = basins_map.get(cid)
                if b_entry is not None and b_entry.get('status') != 'completed':
                    b_entry['status'] = 'completed'
                    b_entry['percent'] = 100.0
            state['active'] = False
            state['status'] = 'completed'
            state['current_basin'] = None
            state['completed_basins'] = list(order)
            state['completed_basins_count'] = len(order)
            state['overall_percent'] = 100.0
            state['message'] = (
                f'{mode_label} inference complete for {len(order)} '
                f'basin{"s" if len(order) != 1 else ""} '
                f'({state["elapsed_seconds"]:.2f}s)'
            )
        elif event == 'error':
            state['active'] = False
            state['status'] = 'error'
            state['error'] = error or 'Model execution failed'
            state['message'] = f'Model run failed: {state["error"]}'
            cur_b = state.get('current_basin')
            if cur_b and cur_b in basins_map:
                basins_map[cur_b]['status'] = 'error'


def get_realtime_run_progress(
    username: str | None,
    catchment_id: str | None = None,
    catchment_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return live per-basin model inference progress for a user."""
    user_key = _normalize_user_key(username)
    with _RUN_PROGRESS_LOCK:
        raw_state = _RUN_PROGRESS_BY_USER.get(user_key)
        snapshot = copy.deepcopy(raw_state) if raw_state is not None else None

    if snapshot is None:
        eval_ids = _normalize_catchment_id_list(catchment_id, catchment_ids)
        return {
            'status': 'idle',
            'active': False,
            'username': user_key,
            'mode': None,
            'is_what_if': False,
            'model_id': _DEFAULT_MODEL_ID,
            'issue_date': None,
            'catchment_id': catchment_id,
            'catchment_ids': eval_ids,
            'basins_order': eval_ids,
            'started_at': None,
            'updated_at': None,
            'elapsed_seconds': 0.0,
            'current_basin': None,
            'current_basin_index': 0,
            'completed_basins_count': 0,
            'completed_basins': [],
            'total_basins_count': len(eval_ids),
            'overall_percent': 0.0,
            'message': None,
            'error': None,
            'basins': {},
        }

    if snapshot.get('active') and snapshot.get('started_at'):
        now = time.time()
        snapshot['elapsed_seconds'] = round(
            max(0.0, now - float(snapshot['started_at'])), 2
        )
        cur_b = snapshot.get('current_basin')
        basins_map = snapshot.get('basins', {})
        if cur_b and cur_b in basins_map:
            b_start = basins_map[cur_b].get('started_at')
            if b_start:
                basins_map[cur_b]['elapsed_seconds'] = round(
                    max(0.0, now - float(b_start)), 2
                )
    return snapshot


def run_forecast_model(  # noqa: PLR0913
    username: str | None,
    catchment_id: str | None = None,
    mode: str = 'coldstart',
    requested_issue_date: str | None = None,
    precip_overrides: dict[str, Any] | None = None,
    *,
    model_id: str = _DEFAULT_MODEL_ID,
    model_run_dir: Path | None = None,
    catchment_ids: Sequence[str] | None = None,
    temp_overrides: dict[str, float] | None = None,
    product_overrides: dict[str, dict[str, dict[str, float]]] | None = None,
    is_what_if: bool = False,
) -> dict[str, Any]:
    """Execute Cold-Start or Hot-Start inference on the forecast LSTM."""
    norm_mode = mode.lower().strip().replace('-', '').replace('_', '')
    if norm_mode not in ('coldstart', 'hotstart'):
        raise ValueError(
            f"Invalid mode {mode!r}; expected 'coldstart' or 'hotstart'."
        )

    target_ids = _normalize_catchment_id_list(catchment_id, catchment_ids)
    if not target_ids:
        raise ValueError(
            'At least one catchment_id must be selected to run the forecast '
            'model.'
        )
    primary_id = str(catchment_id).strip() if catchment_id else target_ids[0]

    t0 = resolve_issue_date(
        username=username,
        catchment_id=primary_id,
        requested_issue_date=requested_issue_date,
        probe_ecmwf=False,
    )
    issue_date_str = _format_date_str(t0)
    expected_state_ts = t0 - pd.Timedelta(days=1)
    expected_state_date = _format_date_str(expected_state_ts)

    effective_model_id = _resolve_effective_model_id(model_id, model_run_dir)
    bundle = {
        **_load_forecast_model_bundle(
            run_dir=model_run_dir,
            model_id=model_id,
            username=username,
        ),
        'active_mode': norm_mode,
        'active_model_id': effective_model_id,
    }
    full_seq_len = int(bundle['cfg'].seq_length or _DEFAULT_SPINUP_DAYS)

    if norm_mode == 'hotstart':
        for cid in target_ids:
            state_info = inspect_saved_state(
                username=username,
                catchment_id=cid,
                model_id=effective_model_id,
            )
            if not state_info.get('exists'):
                raise ValueError(
                    'Cannot run model in Hot-Start mode: no saved LSTM state '
                    f"file exists for catchment '{cid}'. Please run Cold-Start "
                    'first to initialize the basin state for '
                    f'{expected_state_date}.'
                )
            st_date = state_info.get('state_date')
            if not _is_state_date_valid_for_hotstart(
                st_date, expected_state_ts, full_seq_len
            ):
                raise ValueError(
                    'Cannot run model in Hot-Start mode: saved LSTM state for '
                    f"catchment '{cid}' is stamped '{st_date}', which is "
                    'outside the valid hindcast window ending '
                    f"'{expected_state_date}' for forecast issue date "
                    f"'{issue_date_str}'. Please run Cold-Start first."
                )

    overrides = _unpack_override_payloads(
        precip_overrides,
        temp_overrides,
        product_overrides,
        is_what_if=is_what_if,
    )

    user_key = _normalize_user_key(username)
    _init_user_run_progress(
        user_key=user_key,
        target_ids=target_ids,
        norm_mode=norm_mode,
        model_id=effective_model_id,
        issue_date_str=issue_date_str,
        is_what_if=overrides.is_what_if,
    )

    results_by_id: dict[str, dict[str, Any]] = {}
    try:
        for idx, cid in enumerate(target_ids):
            _update_user_run_progress_step(
                user_key,
                event='basin_start',
                basin_id=cid,
                basin_index=idx,
            )
            t_basin_start = time.time()
            single_res = _run_forecast_model_single(
                username=username,
                catchment_id=cid,
                t0=t0,
                bundle=bundle,
                overrides=overrides,
            )
            basin_elapsed = max(0.0, time.time() - t_basin_start)
            single_res['elapsed_seconds'] = round(basin_elapsed, 2)
            results_by_id[cid] = single_res
            _update_user_run_progress_step(
                user_key,
                event='basin_complete',
                basin_id=cid,
                basin_index=idx,
                basin_elapsed=basin_elapsed,
                peak_discharge_cms=single_res.get('peak_discharge_cms'),
                peak_date=single_res.get('peak_date'),
            )
        _update_user_run_progress_step(user_key, event='complete')
    except Exception as exc:
        _update_user_run_progress_step(user_key, event='error', error=str(exc))
        raise

    primary_res = results_by_id[primary_id]
    updated_status = get_realtime_status(
        username=username,
        catchment_id=primary_id,
        requested_issue_date=issue_date_str,
        model_id=effective_model_id,
        catchment_ids=target_ids,
    )
    run_progress = get_realtime_run_progress(
        username=username,
        catchment_id=primary_id,
        catchment_ids=target_ids,
    )

    return {
        **primary_res,
        'batch': len(target_ids) > 1,
        'basin_count': len(target_ids),
        'catchment_ids': target_ids,
        'results_by_id': results_by_id,
        'saved_state': updated_status['saved_state'],
        'post_run_status': updated_status,
        'run_progress': run_progress,
    }


def inspect_realtime_stores_for_basin(  # noqa: PLR0913
    username: str | None,
    basin_id: str,
    nowcast_lookback_days: int = _DEFAULT_LOOKBACK_DAYS,
    *,
    query_upstream_if_empty: bool = False,
    basin_ids: Sequence[str] | None = None,
    requested_issue_date: str | None = None,
    model_id: str = _DEFAULT_MODEL_ID,
) -> dict[str, Any]:
    """Server endpoint wrapper for ``GET /api/forecast/status``."""
    del query_upstream_if_empty
    return get_realtime_status(
        username=username,
        catchment_id=str(basin_id),
        requested_issue_date=requested_issue_date,
        model_id=model_id or _DEFAULT_MODEL_ID,
        lookback_days=int(nowcast_lookback_days or _DEFAULT_LOOKBACK_DAYS),
        probe_ecmwf=False,
        catchment_ids=basin_ids,
    )


def fetch_realtime_for_basin(  # noqa: PLR0913
    username: str | None,
    basin_id: str | None = None,
    mode: str = 'coldstart',
    reference_date: str | None = None,
    products: list[str] | None = None,
    *,
    lookback_days: int | None = None,
    overwrite: bool = False,
    basin_ids: Sequence[str] | None = None,
    model_id: str = _DEFAULT_MODEL_ID,
) -> dict[str, Any]:
    """Server endpoint wrapper for ``POST /api/forecast/fetch-realtime``."""
    spinup = int(lookback_days) if lookback_days else _DEFAULT_SPINUP_DAYS
    return fetch_realtime_forcing_for_catchment(
        username=username,
        catchment_id=str(basin_id) if basin_id else None,
        mode=mode,
        reference_date=reference_date,
        spinup_days=spinup,
        products=products,
        catchment_ids=basin_ids,
        model_id=model_id or _DEFAULT_MODEL_ID,
        overwrite=overwrite,
    )


def run_hydrological_model_for_basin(  # noqa: PLR0913
    username: str | None,
    basin_id: str | None = None,
    mode: str = 'coldstart',
    model_run_dir: str | Path | None = None,
    requested_issue_date: str | None = None,
    *,
    model_id: str = _DEFAULT_MODEL_ID,
    precip_overrides: dict[str, Any] | None = None,
    basin_ids: Sequence[str] | None = None,
    temp_overrides: dict[str, float] | None = None,
    product_overrides: dict[str, dict[str, dict[str, float]]] | None = None,
    is_what_if: bool = False,
) -> dict[str, Any]:
    """Server endpoint wrapper for ``POST /api/forecast/run-model``."""
    return run_forecast_model(
        username=username,
        catchment_id=str(basin_id) if basin_id else None,
        mode=mode,
        requested_issue_date=requested_issue_date,
        precip_overrides=precip_overrides,
        model_id=model_id or _DEFAULT_MODEL_ID,
        model_run_dir=Path(model_run_dir) if model_run_dir else None,
        catchment_ids=basin_ids,
        temp_overrides=temp_overrides,
        product_overrides=product_overrides,
        is_what_if=is_what_if,
    )


_DEFAULT_NUDGING_RHO = 0.65
_DEFAULT_NUDGING_ALPHA = 1.0
_DEFAULT_NUDGING_WINDOW_DAYS = 1
_MAX_NUDGING_WINDOW_DAYS = 14
_MIN_POSITIVE_DISCHARGE_CMS = 1e-6


def _require_finite_float(val: object, *, name: str) -> float:
    """Convert ``val`` to a finite float or raise ``ValueError``."""
    if isinstance(val, bool):
        raise ValueError(  # noqa: TRY004
            f'{name} must be a finite number, got {val!r}.'
        )
    try:
        fval = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f'{name} must be a finite number, got {val!r}.'
        ) from exc
    if not math.isfinite(fval):
        raise ValueError(f'{name} must be a finite number, got {val!r}.')
    return fval


def _derive_mm_per_cms_ratio(
    hc_list: Sequence[dict[str, Any]],
    fc_list: Sequence[dict[str, Any]],
    *,
    area_km2: float | None = None,
) -> float | None:
    """Derive a basin ``(mm/day) / (m^3/s)`` conversion factor."""
    if area_km2 is not None and math.isfinite(area_km2) and area_km2 > 0.0:
        return 1.0 / (float(area_km2) * _CMS_PER_MM_DAY_KM2)
    for pt in (*hc_list, *fc_list):
        q_val = _clean_float(pt.get('discharge_cms'))
        mm_val = _clean_float(pt.get('discharge_mm_day'))
        if (
            q_val is not None
            and q_val > _MIN_POSITIVE_DISCHARGE_CMS
            and mm_val is not None
            and mm_val > 0.0
        ):
            return mm_val / q_val
    return None


def compute_nudging_postprocessing(  # noqa: C901, PLR0912, PLR0913, PLR0915
    forecast_series: Sequence[dict[str, Any]],
    hindcast_series: Sequence[dict[str, Any]] | None = None,
    observed_series: Sequence[dict[str, Any]] | None = None,
    *,
    issue_date: str | None = None,
    rho: float = _DEFAULT_NUDGING_RHO,
    alpha: float = _DEFAULT_NUDGING_ALPHA,
    window_days: int = _DEFAULT_NUDGING_WINDOW_DAYS,
    area_km2: float | None = None,
) -> dict[str, Any]:
    """Apply AR(1) residual-persistence nudging post-processing.

    Computes the residual error ``e = Q_obs - Q_base`` at the latest valid
    causal observation date ``t_anchor < issue_date`` (optionally averaged over
    a ``window_days`` lookback window ending at ``t_anchor``) and updates
    subsequent discharge steps ``k = (d - t_anchor).days >= 0`` via::

        Q_pp(d) = max(0.0, Q_base(d) + alpha * (rho ** k) * e)

    Observations on or after ``issue_date`` are strictly excluded to prevent
    future streamflow leakage into forecast lead steps.
    """
    rho_val = _require_finite_float(rho, name='rho')
    alpha_val = _require_finite_float(alpha, name='alpha')
    win_val = _require_finite_float(
        window_days if window_days is not None else 1, name='window_days'
    )
    rho_clamped = float(np.clip(rho_val, 0.0, 1.0))
    alpha_clamped = float(np.clip(alpha_val, 0.0, 1.0))
    win_clamped = int(np.clip(round(win_val), 1, _MAX_NUDGING_WINDOW_DAYS))

    hc_list = list(hindcast_series or [])
    fc_list = list(forecast_series or [])
    obs_list = list(observed_series or [])
    mm_per_cms = _derive_mm_per_cms_ratio(hc_list, fc_list, area_km2=area_km2)

    base_by_date: dict[str, float] = {}
    for pt in hc_list:
        d_str = _normalize_iso_date_str(pt.get('date'))
        q_val = _clean_float(pt.get('discharge_cms'))
        if d_str and q_val is not None:
            base_by_date[d_str] = q_val
    fc_dates: list[str] = []
    for pt in fc_list:
        d_str = _normalize_iso_date_str(pt.get('date'))
        if d_str:
            fc_dates.append(d_str)
        q_val = _clean_float(pt.get('discharge_cms'))
        if d_str and q_val is not None:
            base_by_date[d_str] = q_val

    obs_by_date: dict[str, float] = {}
    for pt in obs_list:
        d_str = _normalize_iso_date_str(pt.get('date'))
        q_val = _clean_float(pt.get('discharge_cms'))
        if d_str and q_val is not None and q_val >= 0.0:
            obs_by_date[d_str] = q_val

    norm_issue: str | None = None
    if issue_date is not None:
        raw_issue = str(issue_date).strip()
        if raw_issue and raw_issue.lower() != 'latest':
            norm_issue = _normalize_iso_date_str(raw_issue)
            if norm_issue is None:
                raise ValueError(
                    f'Invalid issue_date {issue_date!r}; expected YYYY-MM-DD.'
                )
    if norm_issue is None and fc_dates:
        norm_issue = min(fc_dates)

    overlap_dates = sorted(d for d in obs_by_date if d in base_by_date)
    if norm_issue is not None:
        overlap_dates = [d for d in overlap_dates if d < norm_issue]

    if not overlap_dates:
        return {
            'status': 'success',
            'method': 'nudging',
            'applied': False,
            'rho': round(rho_clamped, 4),
            'alpha': round(alpha_clamped, 4),
            'window_days': win_clamped,
            'anchor_date': None,
            'residual_cms': 0.0,
            'obs_at_anchor_cms': None,
            'base_at_anchor_cms': None,
            'half_life_days': None,
            'nudged_series': [],
            'forecast': [dict(pt) for pt in fc_list],
            'peak_discharge_cms': None,
            'peak_date': None,
        }

    anchor_date = overlap_dates[-1]
    anchor_ts = pd.Timestamp(anchor_date)
    win_start_str = _format_date_str(
        anchor_ts - pd.Timedelta(days=win_clamped - 1)
    )
    window_dates = [
        d for d in overlap_dates if win_start_str <= d <= anchor_date
    ] or [anchor_date]

    residuals = [obs_by_date[d] - base_by_date[d] for d in window_dates]
    residual_cms = float(np.mean(residuals))
    obs_at_anchor = obs_by_date[anchor_date]
    base_at_anchor = base_by_date[anchor_date]

    if 0.0 < rho_clamped < 1.0:
        half_life: float | None = round(
            float(-np.log(2.0) / np.log(rho_clamped)), 2
        )
    else:
        half_life = None

    all_ordered_dates = sorted(base_by_date.keys())
    nudged_series: list[dict[str, Any]] = []
    nudged_by_date: dict[str, float] = {}
    delta_by_date: dict[str, float] = {}

    for d_str in all_ordered_dates:
        if d_str < anchor_date:
            continue
        step_k = max(0, int((pd.Timestamp(d_str) - anchor_ts).days))
        weight_k = alpha_clamped * (rho_clamped**step_k)
        delta_q = weight_k * residual_cms
        base_q = base_by_date[d_str]
        nudged_q = max(0.0, base_q + delta_q)
        nudged_by_date[d_str] = round(nudged_q, 3)
        delta_by_date[d_str] = round(delta_q, 3)
        nudged_series.append(
            {
                'date': d_str,
                'step_from_anchor': step_k,
                'discharge_cms': round(nudged_q, 3),
                'baseline_cms': round(base_q, 3),
                'delta_cms': round(delta_q, 3),
                'weight': round(weight_k, 4),
            }
        )

    nudged_forecast: list[dict[str, Any]] = []
    peak_q: float | None = None
    peak_date: str | None = None
    for pt in fc_list:
        item = dict(pt)
        d_str = (
            _normalize_iso_date_str(item.get('date'))
            or str(item.get('date') or '').strip()
        )
        base_q = _clean_float(item.get('discharge_cms'))
        if d_str in nudged_by_date and base_q is not None:
            new_q = nudged_by_date[d_str]
            delta_q = delta_by_date[d_str]
            item['discharge_cms'] = new_q
            if 'discharge_mm_day' in item:
                base_mm = _clean_float(item.get('discharge_mm_day'))
                ratio = (
                    base_mm / base_q
                    if (
                        base_mm is not None
                        and base_q > _MIN_POSITIVE_DISCHARGE_CMS
                    )
                    else mm_per_cms
                )
                if ratio is not None:
                    item['discharge_mm_day'] = round(max(0.0, new_q * ratio), 4)
                elif new_q == 0.0:
                    item['discharge_mm_day'] = 0.0
                else:
                    item['discharge_mm_day'] = None
            for q_key in ('q05_cms', 'q25_cms', 'q75_cms', 'q95_cms'):
                q_orig = _clean_float(item.get(q_key))
                if q_orig is not None:
                    item[q_key] = round(max(0.0, q_orig + delta_q), 3)
        q_cur = _clean_float(item.get('discharge_cms'))
        if q_cur is not None and (peak_q is None or q_cur >= peak_q):
            peak_q = q_cur
            peak_date = d_str
        nudged_forecast.append(item)

    return {
        'status': 'success',
        'method': 'nudging',
        'applied': True,
        'rho': round(rho_clamped, 4),
        'alpha': round(alpha_clamped, 4),
        'window_days': win_clamped,
        'anchor_date': anchor_date,
        'window_dates': window_dates,
        'residual_cms': round(residual_cms, 3),
        'obs_at_anchor_cms': round(obs_at_anchor, 3),
        'base_at_anchor_cms': round(base_at_anchor, 3),
        'half_life_days': half_life,
        'nudged_series': nudged_series,
        'forecast': nudged_forecast,
        'peak_discharge_cms': round(peak_q, 3) if peak_q is not None else None,
        'peak_date': peak_date,
    }


_DEFAULT_VARIATIONAL_WINDOW_DAYS = 14
_MAX_VARIATIONAL_WINDOW_DAYS = 180
_DEFAULT_VARIATIONAL_REG_WEIGHT = 0.5
_DEFAULT_VARIATIONAL_LR = 0.01
_DEFAULT_VARIATIONAL_EPOCHS = 5
_MAX_VARIATIONAL_EPOCHS = 200
_DEFAULT_VARIATIONAL_LOSS = 'MSE'
_DEFAULT_VARIATIONAL_CLIP_NORM = 1.0
_DEFAULT_VARIATIONAL_TOLERANCE: float | None = None
_ALL_ASSIMILATION_COMPONENTS = (
    'static_embedding',
    'hindcast_embedding',
    'forecast_embedding',
)
_DYNAMIC_ASSIMILATION_COMPONENTS = (
    'hindcast_embedding',
    'forecast_embedding',
)


def _init_user_da_progress(  # noqa: PLR0913
    user_key: str,
    catchment_id: str,
    model_id: str,
    issue_date_str: str,
    *,
    base_step: int,
    total_steps: int,
    prior_rmse: float | None,
    message: str | None = None,
) -> dict[str, Any]:
    """Initialize live per-iteration variational DA progress for user."""
    now = time.time()
    target_step = base_step + total_steps
    if message is None:
        message = (
            f'Starting Variational DA backprop '
            f'(Step {base_step} → {target_step})...'
            if total_steps > 0
            else 'Evaluating Step 0 (Prior)...'
        )
    state: dict[str, Any] = {
        'active': True,
        'status': 'running',
        'username': user_key,
        'catchment_id': catchment_id,
        'model_id': model_id,
        'issue_date': issue_date_str,
        'started_at': now,
        'updated_at': now,
        'elapsed_seconds': 0.0,
        'base_step': base_step,
        'current_step': base_step,
        'target_step': target_step,
        'steps_completed': 0,
        'total_steps': total_steps,
        'overall_percent': 0.0,
        'total_loss': None,
        'obs_loss': None,
        'reg_loss': None,
        'window_rmse_cms': prior_rmse,
        'prior_window_rmse_cms': prior_rmse,
        'message': message,
        'error': None,
    }
    with _DA_PROGRESS_LOCK:
        _lru_set(_DA_PROGRESS_BY_USER, user_key, state, _MAX_USER_STATE_ENTRIES)
    return state


def _update_user_da_progress(  # noqa: C901, PLR0912, PLR0913
    user_key: str,
    *,
    event: str,
    current_step: int | None = None,
    steps_completed: int | None = None,
    total_loss: float | None = None,
    obs_loss: float | None = None,
    reg_loss: float | None = None,
    window_rmse_cms: float | None = None,
    error: str | None = None,
    stop_reason: str | None = None,
) -> None:
    """Update live variational DA progress state in a thread-safe way."""
    now = time.time()
    with _DA_PROGRESS_LOCK:
        state = _DA_PROGRESS_BY_USER.get(user_key)
        if state is None:
            return
        state['updated_at'] = now
        state['elapsed_seconds'] = round(
            max(0.0, now - float(state.get('started_at') or now)), 2
        )
        tot = max(1, int(state.get('total_steps') or 1))
        if current_step is not None:
            state['current_step'] = int(current_step)
        if steps_completed is not None:
            state['steps_completed'] = int(steps_completed)
        if total_loss is not None:
            state['total_loss'] = round(float(total_loss), 6)
        if obs_loss is not None:
            state['obs_loss'] = round(float(obs_loss), 6)
        if reg_loss is not None:
            state['reg_loss'] = round(float(reg_loss), 6)
        if window_rmse_cms is not None:
            state['window_rmse_cms'] = round(float(window_rmse_cms), 3)
        if stop_reason is not None:
            state['stop_reason'] = stop_reason

        done = int(state.get('steps_completed') or 0)
        cur_s = int(state.get('current_step') or 0)
        tgt_s = int(state.get('target_step') or tot)
        if event == 'step':
            state['overall_percent'] = round(
                min(99.5, 100.0 * done / tot),
                1,
            )
            loss_txt = (
                f' · Loss {state["total_loss"]:.4f}'
                if state.get('total_loss') is not None
                else ''
            )
            rmse_txt = (
                f' · RMSE {state["window_rmse_cms"]:.1f} m³/s'
                if state.get('window_rmse_cms') is not None
                else ''
            )
            state['message'] = (
                f'Step {cur_s}/{tgt_s} ({done}/{tot}){loss_txt}{rmse_txt}'
            )
        elif event == 'complete':
            state['active'] = False
            state['status'] = 'completed'
            state['overall_percent'] = 100.0
            rmse_txt = (
                f' · RMSE {state["window_rmse_cms"]:.1f} m³/s'
                if state.get('window_rmse_cms') is not None
                else ''
            )
            stop_txt = (
                f' · stopped early: {stop_reason.replace("_", " ")}'
                if stop_reason
                else ''
            )
            state['message'] = (
                f'Completed Step {cur_s}{rmse_txt} '
                f'({state["elapsed_seconds"]:.2f}s){stop_txt}'
            )
        elif event == 'cancelled':
            state['active'] = False
            state['status'] = 'cancelled'
            state['message'] = f'Stopped at Step {cur_s} by user.'
        elif event == 'skipped':
            state['active'] = False
            state['status'] = 'skipped'
            state['message'] = (
                'No gauge observation overlaps the model hindcast; '
                'prior returned unchanged.'
            )
        elif event == 'error':
            state['active'] = False
            state['status'] = 'error'
            state['error'] = error or 'Variational DA failed'
            state['message'] = f'Variational DA failed: {state["error"]}'


def _fail_active_da_progress(username: str | None, *, error: str) -> None:
    """Mark the user's variational DA progress as failed if a run is active."""
    user_key = _normalize_user_key(username)
    with _DA_PROGRESS_LOCK:
        state = _DA_PROGRESS_BY_USER.get(user_key)
        is_active = bool(state is not None and state.get('active'))
    if is_active:
        _update_user_da_progress(user_key, event='error', error=error)


def get_variational_assimilation_progress(
    username: str | None,
    catchment_id: str | None = None,
) -> dict[str, Any]:
    """Return live per-iteration variational DA progress for ``username``."""
    user_key = _normalize_user_key(username)
    with _DA_PROGRESS_LOCK:
        raw_state = _DA_PROGRESS_BY_USER.get(user_key)
        snapshot = copy.deepcopy(raw_state) if raw_state is not None else None
    if snapshot is None:
        return {
            'status': 'idle',
            'active': False,
            'username': user_key,
            'catchment_id': catchment_id,
            'model_id': _DEFAULT_MODEL_ID,
            'issue_date': None,
            'started_at': None,
            'updated_at': None,
            'elapsed_seconds': 0.0,
            'base_step': 0,
            'current_step': 0,
            'target_step': 0,
            'steps_completed': 0,
            'total_steps': 0,
            'overall_percent': 0.0,
            'total_loss': None,
            'obs_loss': None,
            'reg_loss': None,
            'window_rmse_cms': None,
            'prior_window_rmse_cms': None,
            'message': None,
            'error': None,
            'stop_reason': None,
        }
    if snapshot.get('active') and snapshot.get('started_at'):
        snapshot['elapsed_seconds'] = round(
            max(0.0, time.time() - float(snapshot['started_at'])),
            2,
        )
    return snapshot


def cancel_variational_assimilation(
    username: str | None = None,
) -> dict[str, Any]:
    """Cooperatively stop an active variational DA optimization loop."""
    user_key = _normalize_user_key(username)
    was_active = False
    with _DA_PROGRESS_LOCK:
        ev = _DA_CANCEL_EVENTS.get(user_key)
        if ev is not None:
            ev.set()
        state = _DA_PROGRESS_BY_USER.get(user_key)
        if state is not None and state.get('active'):
            was_active = True
            state['active'] = False
            state['status'] = 'cancelled'
            state['updated_at'] = time.time()
            state['message'] = (
                f'Stopped at Step {state.get("current_step", 0)} by user.'
            )
    return {
        'status': 'cancelled',
        'username': user_key,
        'was_active': was_active,
        'progress': get_variational_assimilation_progress(user_key),
    }


@dataclasses.dataclass(frozen=True)
class _VariationalEditState:
    """Tracks which components and hindcast indices have been edited."""

    components: frozenset[str]
    time_masks: Mapping[str, torch.Tensor]


def _empty_variational_edit_state(seq_len: int) -> _VariationalEditState:
    """Return an empty edit state with no edited components or time steps."""
    return _VariationalEditState(
        components=frozenset(),
        time_masks={
            c: torch.zeros(seq_len, dtype=torch.bool)
            for c in _DYNAMIC_ASSIMILATION_COMPONENTS
        },
    )


def _merge_variational_edit_state(
    prev: _VariationalEditState,
    active_components: Iterable[str],
    win_start_idx: int,
    win_end_idx: int,
) -> _VariationalEditState:
    """Return a new edit state merging ``active_components`` on ``window``."""
    active_set = frozenset(active_components)
    new_masks: dict[str, torch.Tensor] = {}
    for c_name in _DYNAMIC_ASSIMILATION_COMPONENTS:
        mask = prev.time_masks[c_name].clone()
        if c_name in active_set:
            mask[win_start_idx:win_end_idx] = True
        new_masks[c_name] = mask
    return _VariationalEditState(
        components=prev.components | active_set,
        time_masks=new_masks,
    )


def _splice_dynamic_override(
    base_full: torch.Tensor,
    active_tensor: torch.Tensor | None,
    slice_bounds: tuple[int, int],
    win_bounds: tuple[int, int],
) -> torch.Tensor:
    """Slice or splice one dynamic embedding override onto ``slice_bounds``."""
    slice_start, slice_end = slice_bounds
    win_start, win_end = win_bounds
    if active_tensor is None:
        return base_full[:, slice_start:slice_end]
    if slice_bounds == win_bounds:
        return active_tensor
    parts = [
        p
        for p in (
            base_full[:, slice_start:win_start]
            if slice_start < win_start
            else None,
            active_tensor,
            base_full[:, win_end:slice_end] if win_end < slice_end else None,
        )
        if p is not None
    ]
    return torch.cat(parts, dim=1)


def _build_observed_overrides(
    ctx: _VariationalStepContext,
    cur_full_embeddings: Mapping[str, torch.Tensor],
    active_window_tensors: Mapping[str, torch.Tensor],
    prior_edits: _VariationalEditState,
) -> tuple[dict[str, torch.Tensor], tuple[int, int] | None]:
    """Assemble minimal embedding overrides and slice for ``model.forward()``.

    Only includes a dynamic component if it is currently active or has prior
    edits in the session, and scopes ``assimilation_slice`` to the exact span
    of active/prior edits so un-selected dynamic components and unedited
    prefixes ``[0, slice_start)`` are recomputed from the updated
    ``static_embedding``.
    """
    overrides: dict[str, torch.Tensor] = {}
    if 'static_embedding' in active_window_tensors:
        overrides['static_embedding'] = active_window_tensors[
            'static_embedding'
        ]
    elif 'static_embedding' in prior_edits.components:
        overrides['static_embedding'] = cur_full_embeddings['static_embedding']

    included_dynamic: list[str] = []
    union_mask = torch.zeros(ctx.seq_len, dtype=torch.bool)
    for c_name in _DYNAMIC_ASSIMILATION_COMPONENTS:
        is_active = c_name in active_window_tensors
        prior_mask = prior_edits.time_masks.get(c_name)
        has_prior = (
            c_name in prior_edits.components
            and prior_mask is not None
            and bool(prior_mask[: ctx.seq_len].any())
        )
        if is_active or has_prior:
            included_dynamic.append(c_name)
            if has_prior and prior_mask is not None:
                union_mask |= prior_mask[: ctx.seq_len]
            if is_active:
                union_mask[ctx.win_start_idx : ctx.win_end_idx] = True

    if not included_dynamic:
        return overrides, None

    nonzero_idx = torch.nonzero(union_mask, as_tuple=False).flatten()
    slice_bounds = (
        int(nonzero_idx[0].item()),
        int(nonzero_idx[-1].item()) + 1,
    )
    win_bounds = (ctx.win_start_idx, ctx.win_end_idx)
    for c_name in included_dynamic:
        overrides[c_name] = _splice_dynamic_override(
            cur_full_embeddings[c_name],
            active_window_tensors.get(c_name),
            slice_bounds,
            win_bounds,
        )
    return overrides, slice_bounds


def _compute_component_shifts(
    prior_embeddings: dict[str, torch.Tensor],
    current_embeddings: dict[str, torch.Tensor],
    win_start_idx: int,
    win_end_idx: int,
) -> dict[str, float]:
    """Compute relative L2 embedding shifts vs Step 0 prior in ``window``."""
    shifts: dict[str, float] = {}
    for c_name in _ALL_ASSIMILATION_COMPONENTS:
        if c_name in prior_embeddings and c_name in current_embeddings:
            p_t = prior_embeddings[c_name].detach().float()
            a_t = current_embeddings[c_name].detach().float()
            if p_t.ndim >= _NDIM_3D:
                p_t = p_t[:, win_start_idx:win_end_idx]
                a_t = a_t[:, win_start_idx:win_end_idx]
            v_mask = torch.isfinite(p_t) & torch.isfinite(a_t)
            if bool(v_mask.any()):
                diff_norm = float(
                    torch.linalg.vector_norm((a_t - p_t)[v_mask]).item()
                )
                base_norm = float(torch.linalg.vector_norm(p_t[v_mask]).item())
                shifts[c_name] = round(diff_norm / max(base_norm, 1e-6), 4)
            else:
                shifts[c_name] = 0.0
    return shifts


def _build_assimilated_series_points(  # noqa: PLR0913, PLR0917
    step_q_cms: np.ndarray,
    prior_q_cms: np.ndarray,
    hindcast_dates: pd.DatetimeIndex,
    forecast_dates: pd.DatetimeIndex,
    win_start_idx: int,
    win_end_idx: int,
    seq_len: int,
    lead_time: int,
) -> list[dict[str, Any]]:
    """Build continuous assimilated series over visible hindcast + forecast."""
    all_dates_ts = list(hindcast_dates) + list(forecast_dates)
    tail_start_idx = max(0, min(win_start_idx, seq_len - _HINDCAST_TAIL_DAYS))
    series: list[dict[str, Any]] = []
    for idx in range(tail_start_idx, seq_len + lead_time):
        d_str = _format_date_str(all_dates_ts[idx])
        a_q = _clean_float(step_q_cms[idx])
        b_q = _clean_float(prior_q_cms[idx])
        if a_q is None or b_q is None:
            continue
        series.append(
            {
                'date': d_str,
                'discharge_cms': round(a_q, 3),
                'baseline_cms': round(b_q, 3),
                'delta_cms': round(a_q - b_q, 3),
                'in_window': bool(win_start_idx <= idx < win_end_idx),
                'is_forecast': bool(idx >= seq_len),
            }
        )
    return series


def _normalize_assimilation_components(  # noqa: C901, PLR0912
    raw_components: Any,  # noqa: ANN401
) -> list[str] | dict[str, dict[str, float]]:
    """Normalize user-specified latent embedding component selection."""
    if raw_components is None:
        return list(_ALL_ASSIMILATION_COMPONENTS)
    if isinstance(raw_components, str):
        key = raw_components.strip().lower().replace('-', '_')
        alias_map: dict[str, list[str]] = {
            'all': list(_ALL_ASSIMILATION_COMPONENTS),
            'embedded_all': list(_ALL_ASSIMILATION_COMPONENTS),
            'dynamic': ['hindcast_embedding', 'forecast_embedding'],
            'embedded_both_dynamic': [
                'hindcast_embedding',
                'forecast_embedding',
            ],
            'static': ['static_embedding'],
            'static_only': ['static_embedding'],
            'static_embedding': ['static_embedding'],
            'hindcast_embedding': ['hindcast_embedding'],
            'forecast_embedding': ['forecast_embedding'],
            'static_hindcast': ['static_embedding', 'hindcast_embedding'],
            'embedded_both': ['static_embedding', 'hindcast_embedding'],
        }
        if key in alias_map:
            return alias_map[key]
        raw_components = [
            c.strip() for c in raw_components.split(',') if c.strip()
        ]

    if isinstance(raw_components, dict):
        cleaned_dict: dict[str, dict[str, float]] = {}
        for name, spec in raw_components.items():
            c_name = str(name).strip()
            if c_name not in _ALL_ASSIMILATION_COMPONENTS:
                raise ValueError(
                    f'Unsupported assimilation component {c_name!r}; '
                    f'supported: {list(_ALL_ASSIMILATION_COMPONENTS)}.'
                )
            sub: dict[str, float] = {}
            if isinstance(spec, dict):
                rw = _clean_float(spec.get('regularization_weight'))
                lr = _clean_float(spec.get('initial_learning_rate'))
                if rw is not None and rw >= 0.0:
                    sub['regularization_weight'] = float(rw)
                if lr is not None and lr > 0.0:
                    sub['initial_learning_rate'] = float(lr)
            cleaned_dict[c_name] = sub
        return cleaned_dict or list(_ALL_ASSIMILATION_COMPONENTS)

    if isinstance(raw_components, (list, tuple, set)):
        names: list[str] = []
        for item in raw_components:
            c_name = str(item).strip()
            if not c_name:
                continue
            if c_name not in _ALL_ASSIMILATION_COMPONENTS:
                raise ValueError(
                    f'Unsupported assimilation component {c_name!r}; '
                    f'supported: {list(_ALL_ASSIMILATION_COMPONENTS)}.'
                )
            if c_name not in names:
                names.append(c_name)
        return names or list(_ALL_ASSIMILATION_COMPONENTS)

    return list(_ALL_ASSIMILATION_COMPONENTS)


@dataclasses.dataclass(frozen=True)
class _VariationalStepContext:
    """Immutable per-run context shared by variational DA step builders."""

    model: MeanEmbeddingForecastLSTM
    bundle: dict[str, Any]
    batch_for_da: dict[str, Any]
    assim_cfg: AssimilationConfig
    loss_obj: Any
    loss_data: dict[str, torch.Tensor]
    weights_map: dict[str, float]
    fits_head_outputs: bool
    prior_full_embeddings: dict[str, torch.Tensor]
    prior_window_refs: dict[str, torch.Tensor]
    prior_q_cms: np.ndarray
    y_cms_arr: np.ndarray
    area_km2: float
    hindcast_dates: pd.DatetimeIndex
    forecast_dates: pd.DatetimeIndex
    win_start_idx: int
    win_end_idx: int
    seq_len: int
    lead_time: int
    params: VariationalDAParams


def _eval_da_loss_tensors(
    ctx: _VariationalStepContext,
    output: dict[str, torch.Tensor],
    active_window_tensors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, float, float, float]:
    """Evaluate Variational DA objective (obs + prior reg) on window slice."""
    point = ctx.model.point_prediction(output)[
        :, ctx.win_start_idx : ctx.win_end_idx
    ]
    if not ctx.fits_head_outputs:
        prediction: dict[str, torch.Tensor] = {'y_hat': point}
    else:
        prediction = {
            k: v[:, ctx.win_start_idx : ctx.win_end_idx]
            for k, v in output.items()
            if isinstance(v, torch.Tensor)
            and v.ndim >= _NDIM_3D
            and v.shape[1] >= ctx.win_end_idx
        }
    n_win = max(1, ctx.win_end_idx - ctx.win_start_idx)
    total_loss_t, all_losses_t = ctx.loss_obj(
        prediction,
        ctx.loss_data,
        predict_last_n=n_win,
        other_model_data={
            'optimized_components': active_window_tensors,
            'baseline_components': ctx.prior_window_refs,
            'component_weights': ctx.weights_map,
        },
    )
    obs_loss_t = all_losses_t.get('loss', total_loss_t)
    reg_loss_t = total_loss_t - obs_loss_t
    return (
        total_loss_t,
        float(total_loss_t.detach().item()),
        float(obs_loss_t.detach().item()),
        float(reg_loss_t.detach().item()),
    )


def _build_da_step_entry(
    ctx: _VariationalStepContext,
    step_num: int,
    pred_dict: dict[str, torch.Tensor],
    cur_full_embeddings: dict[str, torch.Tensor],
    losses: tuple[float, float, float],
) -> tuple[dict[str, Any], np.ndarray]:
    """Build per-iteration history entry with hydrograph, RMSE, and shifts."""
    total_loss_val, obs_loss_val, reg_loss_val = losses
    with torch.no_grad():
        step_mm, step_q_cms, step_quantiles = _unscale_predictions(
            pred_dict=pred_dict,
            bundle=ctx.bundle,
            area_km2=ctx.area_km2,
            lead_time=ctx.lead_time,
        )
    step_fc, step_hc, step_peak_q, step_peak_date = (
        _format_forecast_and_hindcast_series(
            mm_per_day=step_mm,
            q_cms=step_q_cms,
            prob_quantiles_cms=step_quantiles,
            hindcast_dates=ctx.hindcast_dates,
            forecast_dates=ctx.forecast_dates,
        )
    )
    win_obs = ctx.y_cms_arr[ctx.win_start_idx : ctx.win_end_idx]
    win_step = step_q_cms[ctx.win_start_idx : ctx.win_end_idx]
    valid_win = np.isfinite(win_obs) & np.isfinite(win_step)
    if bool(np.any(valid_win)):
        diff = win_step[valid_win] - win_obs[valid_win]
        step_rmse: float | None = round(
            float(np.sqrt(np.mean(diff**2))),
            3,
        )
    else:
        step_rmse = None

    step_shifts = _compute_component_shifts(
        ctx.prior_full_embeddings,
        cur_full_embeddings,
        ctx.win_start_idx,
        ctx.win_end_idx,
    )
    step_assim_series = _build_assimilated_series_points(
        step_q_cms=step_q_cms,
        prior_q_cms=ctx.prior_q_cms,
        hindcast_dates=ctx.hindcast_dates,
        forecast_dates=ctx.forecast_dates,
        win_start_idx=ctx.win_start_idx,
        win_end_idx=ctx.win_end_idx,
        seq_len=ctx.seq_len,
        lead_time=ctx.lead_time,
    )
    entry = {
        'step': int(step_num),
        'total_loss': (
            round(float(total_loss_val), 6)
            if np.isfinite(total_loss_val)
            else None
        ),
        'obs_loss': (
            round(float(obs_loss_val), 6) if np.isfinite(obs_loss_val) else None
        ),
        'reg_loss': (
            round(float(reg_loss_val), 6) if np.isfinite(reg_loss_val) else None
        ),
        'window_rmse_cms': step_rmse,
        'component_shifts': step_shifts,
        'peak_discharge_cms': (
            round(step_peak_q, 3) if step_peak_q is not None else None
        ),
        'peak_date': step_peak_date,
        'learning_rate': round(float(ctx.params.initial_learning_rate), 5),
        'regularization_weight': round(
            float(ctx.params.regularization_weight), 4
        ),
        'window_days': int(ctx.params.window_days),
        'loss': str(ctx.params.loss),
        'assimilation_components': list(ctx.params.component_names),
        'hindcast_tail': step_hc,
        'forecast': step_fc,
        'assimilated_series': step_assim_series,
        'nudged_series': step_assim_series,
    }
    return entry, step_q_cms


def _validate_variational_params(  # noqa: PLR0913
    *,
    seq_len: int,
    head_name: str,
    window_days: int,
    regularization_weight: float,
    initial_learning_rate: float,
    epochs: int,
    loss: str,
    assimilation_components: Any,  # noqa: ANN401
    clip_gradient_norm: float | None,
    early_stopping_tolerance: float | None,
    continue_session: bool,
    reset: bool,
    from_step: int | None,
) -> VariationalDAParams:
    """Validate and clamp all variational DA hyperparameters."""
    win_f = _require_finite_float(
        _DEFAULT_VARIATIONAL_WINDOW_DAYS
        if window_days is None
        else window_days,
        name='window_days',
    )
    reg_f = _require_finite_float(
        regularization_weight, name='regularization_weight'
    )
    lr_f = _require_finite_float(
        initial_learning_rate, name='initial_learning_rate'
    )
    epochs_f = _require_finite_float(epochs, name='epochs')

    clip_val: float | None = None
    if clip_gradient_norm is not None:
        clip_f = _require_finite_float(
            clip_gradient_norm, name='clip_gradient_norm'
        )
        if clip_f > 0.0:
            clip_val = clip_f

    tol_val: float | None = None
    if early_stopping_tolerance is not None:
        tol_f = _require_finite_float(
            early_stopping_tolerance, name='early_stopping_tolerance'
        )
        if tol_f > 0.0:
            tol_val = tol_f

    win_clamped = int(
        np.clip(round(win_f), 1, min(_MAX_VARIATIONAL_WINDOW_DAYS, seq_len))
    )
    reg_clamped = float(np.clip(reg_f, 0.0, 100.0))
    lr_clamped = float(np.clip(lr_f, 1e-5, 1.0))
    epochs_clamped = int(np.clip(round(epochs_f), 0, _MAX_VARIATIONAL_EPOCHS))

    req_loss = str(loss or _DEFAULT_VARIATIONAL_LOSS).strip().upper()
    if req_loss not in ('MSE', 'NSE', 'CMAL'):
        req_loss = 'MSE'
    if req_loss == 'CMAL' and head_name not in ('cmal', 'cmal_deterministic'):
        req_loss = 'MSE'

    comp_spec = _normalize_assimilation_components(assimilation_components)
    comp_names = tuple(
        comp_spec.keys() if isinstance(comp_spec, dict) else comp_spec
    )
    return VariationalDAParams(
        window_days=win_clamped,
        regularization_weight=reg_clamped,
        initial_learning_rate=lr_clamped,
        epochs=epochs_clamped,
        loss=req_loss,
        assimilation_components=comp_spec,
        component_names=comp_names,
        clip_gradient_norm=clip_val,
        early_stopping_tolerance=tol_val,
        continue_session=bool(continue_session),
        reset=bool(reset),
        from_step=from_step,
    )


def _build_variational_result(  # noqa: PLR0913
    *,
    applied: bool,
    cid_str: str,
    model_id: str,
    issue_date_str: str,
    params: VariationalDAParams,
    window_end_date: str,
    prior_hc_series: list[dict[str, Any]],
    prior_fc_series: list[dict[str, Any]],
    prior_peak_q: float | None,
    prior_peak_date: str | None,
    effective_window: int | None = None,
    window_start_date: str | None = None,
    anchor_date: str | None = None,
    base_step: int = 0,
    current_step: int = 0,
    steps_ran: int = 0,
    cancelled: bool = False,
    stop_reason: str | None = None,
    n_valid_obs: int = 0,
    prior_rmse: float | None = None,
    history_list: list[dict[str, Any]] | None = None,
    elapsed_sec: float = 0.0,
) -> dict[str, Any]:
    """Build the standardized variational DA response payload."""
    comp_names = list(params.component_names)
    history = history_list or []
    latest = history[-1] if history else None
    prior_peak_rounded = (
        round(prior_peak_q, 3) if prior_peak_q is not None else None
    )
    return {
        'status': 'success',
        'method': 'variational',
        'applied': applied,
        'catchment_id': cid_str,
        'basin_id': cid_str,
        'model_id': model_id,
        'issue_date': issue_date_str,
        'window_days': params.window_days,
        'effective_window_days': (
            params.window_days if effective_window is None else effective_window
        ),
        'window_start_date': window_start_date,
        'window_end_date': window_end_date,
        'anchor_date': anchor_date,
        'regularization_weight': round(params.regularization_weight, 4),
        'initial_learning_rate': round(params.initial_learning_rate, 5),
        'epochs': params.epochs,
        'base_step': base_step,
        'current_step': current_step,
        'steps_ran': steps_ran,
        'cancelled': cancelled,
        'stop_reason': stop_reason,
        'loss': params.loss,
        'assimilation_components': comp_names,
        'component_shifts': (
            latest['component_shifts']
            if latest is not None
            else dict.fromkeys(comp_names, 0.0)
        ),
        'n_valid_obs': n_valid_obs,
        'prior_window_rmse_cms': prior_rmse,
        'assimilated_window_rmse_cms': (
            latest['window_rmse_cms'] if latest is not None else None
        ),
        'total_loss': latest['total_loss'] if latest is not None else None,
        'obs_loss': latest['obs_loss'] if latest is not None else None,
        'reg_loss': latest['reg_loss'] if latest is not None else None,
        'epoch_history': history,
        'hindcast_tail': (
            latest['hindcast_tail'] if latest is not None else prior_hc_series
        ),
        'forecast': (
            latest['forecast'] if latest is not None else prior_fc_series
        ),
        'baseline_hindcast_tail': prior_hc_series,
        'baseline_forecast': prior_fc_series,
        'nudged_series': (
            latest['assimilated_series'] if latest is not None else []
        ),
        'assimilated_series': (
            latest['assimilated_series'] if latest is not None else []
        ),
        'peak_discharge_cms': (
            latest['peak_discharge_cms']
            if latest is not None
            else prior_peak_rounded
        ),
        'peak_date': (
            latest['peak_date'] if latest is not None else prior_peak_date
        ),
        'baseline_peak_discharge_cms': prior_peak_rounded,
        'elapsed_sec': round(elapsed_sec, 3),
    }


def _prepare_variational_loss_and_batch(  # noqa: PLR0913
    *,
    cfg: Config,
    scaler: Scaler,
    model_input: dict[str, Any],
    y_cms_arr: np.ndarray,
    area_km2: float,
    seq_len: int,
    lead_time: int,
    win_start_idx: int,
    win_end_idx: int,
    effective_window: int,
    params: VariationalDAParams,
) -> tuple[
    dict[str, Any],
    AssimilationConfig,
    Any,
    dict[str, torch.Tensor],
    dict[str, float],
    bool,
]:
    """Scale causal observations and construct variational DA loss objects."""
    target_var = cfg.target_variables[0]
    scaler_ds = scaler.scaler
    y_center = float(scaler_ds[target_var].sel(parameter='center').to_numpy())
    y_scale = float(scaler_ds[target_var].sel(parameter='scale').to_numpy())
    cms_factor = float(area_km2) * _CMS_PER_MM_DAY_KM2
    y_scaled_arr = (((y_cms_arr / cms_factor) - y_center) / y_scale).astype(
        np.float32
    )

    batch_for_da: dict[str, Any] = {
        'x_d_hindcast': model_input['x_d_hindcast'],
        'x_d_forecast': model_input['x_d_forecast'],
        'x_s': model_input['x_s'],
        'y': torch.from_numpy(
            y_scaled_arr.reshape(1, seq_len + lead_time, 1)
        ).to(torch.float32),
    }
    if 'x_s_local' in model_input:
        batch_for_da['x_s_local'] = model_input['x_s_local']

    if params.loss == 'NSE':
        valid_scaled = y_scaled_arr[:seq_len][
            np.isfinite(y_scaled_arr[:seq_len])
        ]
        std_val = (
            float(np.std(valid_scaled)) if len(valid_scaled) >= 2 else 1.0  # noqa: PLR2004
        )
        # 3D [batch=1, seq=1, targets=1] required by MaskedNSELoss.expand_as
        batch_for_da['per_basin_target_stds'] = torch.tensor(
            [[[max(std_val, 1e-3)]]], dtype=torch.float32
        )

    da_block: dict[str, Any] = {
        'assimilation_components': params.assimilation_components,
        'assimilation_window': int(effective_window),
        'regularization_weight': float(params.regularization_weight),
        'initial_learning_rate': float(params.initial_learning_rate),
        'epochs': max(1, int(params.epochs)),
        'optimizer': 'Adam',
        'loss': params.loss,
    }
    if params.clip_gradient_norm is not None:
        da_block['clip_gradient_norm'] = float(params.clip_gradient_norm)
    if params.early_stopping_tolerance is not None:
        da_block['early_stopping_tolerance'] = float(
            params.early_stopping_tolerance
        )

    parent_dict = dict(cfg.as_dict())
    parent_dict['seq_length'] = int(seq_len + lead_time)
    parent_dict['lead_time'] = int(lead_time)
    assim_cfg = AssimilationConfig(da_block, parent_cfg=parent_dict)

    loss_obj = get_loss_obj(assim_cfg, per_sequence=True)
    loss_obj.set_regularization_terms(get_regularization_obj(assim_cfg))
    fits_head_outputs = params.loss == 'CMAL'
    loss_data: dict[str, torch.Tensor] = {
        'y': batch_for_da['y'][:, win_start_idx:win_end_idx],
    }
    if 'per_basin_target_stds' in batch_for_da:
        loss_data['per_basin_target_stds'] = batch_for_da[
            'per_basin_target_stds'
        ]
    weights_map = {
        name: float(spec['regularization_weight'])
        for name, spec in assim_cfg.assimilation_components.items()
    }
    return (
        batch_for_da,
        assim_cfg,
        loss_obj,
        loss_data,
        weights_map,
        fits_head_outputs,
    )


def _init_or_resume_variational_session(
    *,
    session_key: tuple[str, str, str, str],
    cid_str: str,
    issue_date_str: str,
    prior_dict: dict[str, torch.Tensor],
    ctx: _VariationalStepContext,
) -> tuple[
    int,
    dict[str, torch.Tensor],
    list[dict[str, Any]],
    dict[int, dict[str, torch.Tensor]],
    _VariationalEditState,
    dict[int, _VariationalEditState],
]:
    """Initialize Step 0 or resume/branch an existing variational DA session."""
    session_state: dict[str, Any] | None = None
    if ctx.params.continue_session and not ctx.params.reset:
        with _DA_SESSION_LOCK:
            session_state = _DA_SESSIONS_BY_KEY.get(session_key)
        if session_state is None:
            raise ValueError(
                'No Variational DA session exists on the server for '
                f'{cid_str} at issue date {issue_date_str} (sessions are '
                'cleared when forcing or gauge data change or the server '
                'restarts). Click Start to begin a new session.'
            )

    if session_state is not None:
        step_embs_map: dict[int, dict[str, torch.Tensor]] = session_state[
            'step_embeddings'
        ]
        step_edits_raw: dict[int, _VariationalEditState] = session_state.get(
            'step_edits', {}
        )
        history_list: list[dict[str, Any]] = list(session_state['history'])
        target_from = (
            int(ctx.params.from_step)
            if ctx.params.from_step is not None
            else int(session_state['current_step'])
        )
        if target_from not in step_embs_map:
            raise ValueError(
                f'Step {target_from} is not available in the current '
                'Variational DA session (available steps: 0..'
                f'{max(step_embs_map)}).'
            )
        cur_full_embeddings = {
            k: v.detach().float().clone()
            for k, v in step_embs_map[target_from].items()
        }
        history_list = [
            h for h in history_list if int(h.get('step', 0)) <= target_from
        ]
        step_embs_map = {
            s: embs for s, embs in step_embs_map.items() if s <= target_from
        }
        step_edits_map: dict[int, _VariationalEditState] = {
            s: edits for s, edits in step_edits_raw.items() if s <= target_from
        }
        prior_edits = step_edits_map.get(
            target_from, _empty_variational_edit_state(ctx.seq_len)
        )
        return (
            target_from,
            cur_full_embeddings,
            history_list,
            step_embs_map,
            prior_edits,
            step_edits_map,
        )

    cur_full_embeddings = {
        k: v.detach().float().clone()
        for k, v in ctx.prior_full_embeddings.items()
    }
    with torch.no_grad():
        _, prior_tot_l, prior_obs_l, prior_reg_l = _eval_da_loss_tensors(
            ctx, prior_dict, ctx.prior_window_refs
        )
    step0_entry, _ = _build_da_step_entry(
        ctx,
        0,
        prior_dict,
        ctx.prior_full_embeddings,
        (prior_tot_l, prior_obs_l, prior_reg_l),
    )
    step_embs_map = {
        0: {
            k: v.detach().float().clone()
            for k, v in ctx.prior_full_embeddings.items()
        }
    }
    empty_edits = _empty_variational_edit_state(ctx.seq_len)
    return (
        0,
        cur_full_embeddings,
        [step0_entry],
        step_embs_map,
        empty_edits,
        {0: empty_edits},
    )


def _run_variational_optimization_loop(  # noqa: C901, PLR0912, PLR0913, PLR0915
    *,
    user_key: str,
    base_step: int,
    cur_full_embeddings: dict[str, torch.Tensor],
    history_list: list[dict[str, Any]],
    step_embs_map: dict[int, dict[str, torch.Tensor]],
    prior_edits: _VariationalEditState,
    step_edits_map: dict[int, _VariationalEditState],
    cancel_ev: threading.Event,
    ctx: _VariationalStepContext,
) -> tuple[dict[str, torch.Tensor], int, int, bool, str | None]:
    """Execute gradient-based latent variational optimization steps."""
    cancelled = False
    stop_reason: str | None = None
    steps_ran = 0
    cur_step = base_step
    tolerance = ctx.assim_cfg.early_stopping_tolerance
    comp_names = list(ctx.params.component_names)

    if ctx.params.epochs <= 0:
        return cur_full_embeddings, cur_step, steps_ran, cancelled, stop_reason

    active_window_tensors: dict[str, torch.Tensor] = {
        c_name: (
            cur_full_embeddings[c_name]
            .detach()
            .float()
            .clone()
            .requires_grad_(requires_grad=True)
            if c_name == 'static_embedding'
            else cur_full_embeddings[c_name][
                :, ctx.win_start_idx : ctx.win_end_idx
            ]
            .detach()
            .float()
            .clone()
            .requires_grad_(requires_grad=True)
        )
        for c_name in comp_names
    }
    param_groups: list[dict[str, Any]] = []
    for c_name, tensor in active_window_tensors.items():
        group: dict[str, Any] = {'params': [tensor]}
        c_lr = ctx.assim_cfg.assimilation_components[c_name][
            'initial_learning_rate'
        ]
        if c_lr is not None:
            group['lr'] = float(c_lr)
        param_groups.append(group)
    optimizer = get_optimizer(param_groups, ctx.assim_cfg)

    merged_edits = _merge_variational_edit_state(
        prior_edits, comp_names, ctx.win_start_idx, ctx.win_end_idx
    )
    device_type = ctx.batch_for_da['y'].device.type

    try:
        with autocast_disabled(device_type), frozen_model(ctx.model):
            for step_idx in range(1, ctx.params.epochs + 1):
                if cancel_ev.is_set():
                    cancelled = True
                    break

                last_finite_win = {
                    k: v.detach().clone()
                    for k, v in active_window_tensors.items()
                }
                optimizer.zero_grad()

                fwd_overrides, fwd_slice = _build_observed_overrides(
                    ctx,
                    cur_full_embeddings,
                    active_window_tensors,
                    prior_edits,
                )

                out_step = ctx.model(
                    ctx.batch_for_da,
                    assimilation_overrides=fwd_overrides,
                    assimilation_slice=fwd_slice,
                )
                if tolerance is not None:
                    point_win = ctx.model.point_prediction(out_step)[
                        :, ctx.win_start_idx : ctx.win_end_idx
                    ]
                    converged = converged_sequences(
                        point_win.detach(),
                        ctx.loss_data['y'],
                        ctx.batch_for_da['y'],
                        float(tolerance),
                    )
                    if bool(converged.all()):
                        stop_reason = 'converged'
                        break

                loss_t, _, _, _ = _eval_da_loss_tensors(
                    ctx, out_step, active_window_tensors
                )
                if not bool(torch.isfinite(loss_t)):
                    stop_reason = 'non_finite_loss'
                    break
                loss_t.backward()
                if any(
                    t.grad is not None
                    and not bool(torch.isfinite(t.grad).all())
                    for t in active_window_tensors.values()
                ):
                    stop_reason = 'non_finite_gradient'
                    break
                if ctx.assim_cfg.clip_gradient_norm is not None:
                    clip_per_sequence_grad_norm(
                        active_window_tensors.values(),
                        float(ctx.assim_cfg.clip_gradient_norm),
                    )
                optimizer.step()
                if any(
                    not bool(torch.isfinite(t.detach()).all())
                    for t in active_window_tensors.values()
                ):
                    for k, v in last_finite_win.items():
                        active_window_tensors[k].data.copy_(v)
                    stop_reason = 'non_finite_update'
                    break

                with torch.no_grad():
                    detached_active = {
                        k: v.detach().clone()
                        for k, v in active_window_tensors.items()
                    }
                    eval_overrides, eval_slice = _build_observed_overrides(
                        ctx,
                        cur_full_embeddings,
                        detached_active,
                        prior_edits,
                    )
                    post_dict = ctx.model(
                        ctx.batch_for_da,
                        assimilation_overrides=eval_overrides,
                        assimilation_slice=eval_slice,
                        return_embeddings=True,
                    )
                    cur_full_embeddings = {
                        c_name: (
                            post_dict[c_name].detach().float().clone()
                            if c_name == 'static_embedding'
                            else post_dict[c_name][:, : ctx.seq_len]
                            .detach()
                            .float()
                            .clone()
                        )
                        for c_name in _ALL_ASSIMILATION_COMPONENTS
                    }
                    _, step_tot_l, step_obs_l, step_reg_l = (
                        _eval_da_loss_tensors(ctx, post_dict, detached_active)
                    )

                cur_step = base_step + step_idx
                steps_ran = step_idx
                step_entry, _ = _build_da_step_entry(
                    ctx,
                    cur_step,
                    post_dict,
                    cur_full_embeddings,
                    (step_tot_l, step_obs_l, step_reg_l),
                )
                history_list.append(step_entry)
                step_embs_map[cur_step] = {
                    k: v.detach().float().clone()
                    for k, v in cur_full_embeddings.items()
                }
                step_edits_map[cur_step] = merged_edits
                _update_user_da_progress(
                    user_key,
                    event='step',
                    current_step=cur_step,
                    steps_completed=steps_ran,
                    total_loss=step_tot_l,
                    obs_loss=step_obs_l,
                    reg_loss=step_reg_l,
                    window_rmse_cms=step_entry['window_rmse_cms'],
                )
    except Exception as exc:
        _update_user_da_progress(user_key, event='error', error=str(exc))
        raise

    return cur_full_embeddings, cur_step, steps_ran, cancelled, stop_reason


def run_variational_assimilation_for_basin(  # noqa: PLR0913, PLR0915
    username: str | None,
    catchment_id: str,
    *,
    issue_date: str | None = None,
    window_days: int = _DEFAULT_VARIATIONAL_WINDOW_DAYS,
    regularization_weight: float = _DEFAULT_VARIATIONAL_REG_WEIGHT,
    initial_learning_rate: float = _DEFAULT_VARIATIONAL_LR,
    epochs: int = _DEFAULT_VARIATIONAL_EPOCHS,
    loss: str = _DEFAULT_VARIATIONAL_LOSS,
    assimilation_components: Any = None,  # noqa: ANN401
    clip_gradient_norm: float | None = _DEFAULT_VARIATIONAL_CLIP_NORM,
    early_stopping_tolerance: float | None = _DEFAULT_VARIATIONAL_TOLERANCE,
    continue_session: bool = False,
    reset: bool = False,
    from_step: int | None = None,
    observed_series: Sequence[dict[str, Any]] | None = None,
    model_id: str = _DEFAULT_MODEL_ID,
    model_run_dir: Path | None = None,
    precip_overrides: dict[str, Any] | None = None,
    temp_overrides: dict[str, float] | None = None,
    product_overrides: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """Run iterative variational latent-embedding DA with step-by-step history.

    Optimizes the selected latent embeddings of ``MeanEmbeddingForecastLSTM``
    (``static_embedding``, ``hindcast_embedding``, ``forecast_embedding``)
    over a causal observation window strictly preceding ``issue_date`` while
    keeping all neural network weights frozen. Supports continuing from the
    current or any previously inspected step with updated learning parameters,
    live progress polling, and per-iteration visual inspection
    (``epoch_history``).

    Raises:
        ValueError: If ``continue_session`` is requested without a server-side
            session for this basin and issue date, ``from_step`` is not a
            step of that session, or numeric parameters are non-finite.
        RuntimeError: If the loss, gradient, or update is not finite at the
            first requested step, so that no latent update can be applied.
    """
    cid_str = str(catchment_id or '').strip()
    if not cid_str:
        raise ValueError('catchment_id is required for data assimilation.')
    user_key = _normalize_user_key(username)
    effective_model_id = _resolve_effective_model_id(model_id, model_run_dir)

    t0 = resolve_issue_date(
        username=username,
        catchment_id=cid_str,
        requested_issue_date=issue_date,
        probe_ecmwf=False,
    )
    issue_date_str = _format_date_str(t0)
    session_key = (user_key, cid_str, effective_model_id, issue_date_str)
    if reset:
        with _DA_SESSION_LOCK:
            _DA_SESSIONS_BY_KEY.pop(session_key, None)

    epochs_preview = int(
        np.clip(
            round(_require_finite_float(epochs, name='epochs')),
            0,
            _MAX_VARIATIONAL_EPOCHS,
        )
    )
    cancel_ev = threading.Event()
    with _DA_PROGRESS_LOCK:
        _lru_set(
            _DA_CANCEL_EVENTS, user_key, cancel_ev, _MAX_USER_STATE_ENTRIES
        )
    _init_user_da_progress(
        user_key=user_key,
        catchment_id=cid_str,
        model_id=effective_model_id,
        issue_date_str=issue_date_str,
        base_step=0,
        total_steps=epochs_preview,
        prior_rmse=None,
        message='Preparing model inputs for Variational DA...',
    )

    bundle = {
        **_load_forecast_model_bundle(
            run_dir=model_run_dir,
            model_id=model_id,
            username=username,
        ),
        'active_mode': 'coldstart',
        'active_model_id': effective_model_id,
    }
    cfg: Config = bundle['cfg']
    model: MeanEmbeddingForecastLSTM = bundle['model']
    scaler: Scaler = bundle['scaler']
    seq_len = int(cfg.seq_length or _DEFAULT_SPINUP_DAYS)
    lead_time = int(cfg.lead_time or _DEFAULT_LEAD_TIME_DAYS)

    params = _validate_variational_params(
        seq_len=seq_len,
        head_name=str(cfg.head or '').strip().lower(),
        window_days=window_days,
        regularization_weight=regularization_weight,
        initial_learning_rate=initial_learning_rate,
        epochs=epochs,
        loss=loss,
        assimilation_components=assimilation_components,
        clip_gradient_norm=clip_gradient_norm,
        early_stopping_tolerance=early_stopping_tolerance,
        continue_session=continue_session,
        reset=reset,
        from_step=from_step,
    )

    overrides = _unpack_override_payloads(
        precip_overrides,
        temp_overrides,
        product_overrides,
        is_what_if=False,
    )
    model_input, hindcast_dates, forecast_dates, area_km2 = (
        _assemble_inference_tensors(
            username=username,
            catchment_id=cid_str,
            issue_date=t0,
            bundle=bundle,
            overrides=overrides,
        )
    )

    obs_list = (
        list(observed_series)
        if observed_series is not None
        else load_realtime_streamflow_series(username, cid_str, max_points=None)
    )
    obs_by_date: dict[str, float] = {}
    for pt in obs_list:
        d_str = str(pt.get('date') or '').strip()
        q_val = _clean_float(pt.get('discharge_cms'))
        if d_str and q_val is not None and q_val >= 0.0:
            obs_by_date[d_str] = q_val

    # Strictly causal: populate only hindcast dates [t0 - seq_len, t0 - 1].
    y_cms_arr = np.full(seq_len + lead_time, np.nan, dtype=np.float32)
    for idx, d_ts in enumerate(hindcast_dates):
        d_str = _format_date_str(d_ts)
        if d_str in obs_by_date:
            y_cms_arr[idx] = obs_by_date[d_str]

    with bundle['lock']:
        orig_seq_length = model.seq_length
        try:
            model.seq_length = seq_len
            model.__dict__.pop('_preloaded_state', None)
            with torch.no_grad():
                prior_dict = model(model_input, return_embeddings=True)
                prior_mm, prior_q_cms, prior_quantiles = _unscale_predictions(
                    pred_dict=prior_dict,
                    bundle=bundle,
                    area_km2=area_km2,
                    lead_time=lead_time,
                )

            prior_fc_series, prior_hc_series, prior_peak_q, prior_peak_date = (
                _format_forecast_and_hindcast_series(
                    mm_per_day=prior_mm,
                    q_cms=prior_q_cms,
                    prob_quantiles_cms=prior_quantiles,
                    hindcast_dates=hindcast_dates,
                    forecast_dates=forecast_dates,
                )
            )

            finite_hc_idx = np.where(np.isfinite(y_cms_arr[:seq_len]))[0]
            if len(finite_hc_idx) == 0:
                _update_user_da_progress(user_key, event='skipped')
                return _build_variational_result(
                    applied=False,
                    cid_str=cid_str,
                    model_id=effective_model_id,
                    issue_date_str=issue_date_str,
                    params=params,
                    window_end_date=_format_date_str(hindcast_dates[-1]),
                    prior_hc_series=prior_hc_series,
                    prior_fc_series=prior_fc_series,
                    prior_peak_q=prior_peak_q,
                    prior_peak_date=prior_peak_date,
                )

            last_obs_idx = int(finite_hc_idx[-1])
            lag_steps = max(0, (seq_len - 1) - last_obs_idx)
            effective_window = int(
                np.clip(params.window_days + lag_steps, 1, max(1, seq_len))
            )
            win_start_idx = seq_len - effective_window
            win_end_idx = seq_len

            (
                batch_for_da,
                assim_cfg,
                loss_obj,
                loss_data,
                weights_map,
                fits_head_outputs,
            ) = _prepare_variational_loss_and_batch(
                cfg=cfg,
                scaler=scaler,
                model_input=model_input,
                y_cms_arr=y_cms_arr,
                area_km2=area_km2,
                seq_len=seq_len,
                lead_time=lead_time,
                win_start_idx=win_start_idx,
                win_end_idx=win_end_idx,
                effective_window=effective_window,
                params=params,
            )

            prior_full_embeddings: dict[str, torch.Tensor] = {
                c_name: (
                    prior_dict[c_name].detach().float().clone()
                    if c_name == 'static_embedding'
                    else prior_dict[c_name][:, :seq_len]
                    .detach()
                    .float()
                    .clone()
                )
                for c_name in _ALL_ASSIMILATION_COMPONENTS
            }
            prior_window_refs: dict[str, torch.Tensor] = {
                c_name: (
                    prior_full_embeddings[c_name]
                    if c_name == 'static_embedding'
                    else prior_full_embeddings[c_name][
                        :, win_start_idx:win_end_idx
                    ]
                )
                for c_name in params.component_names
            }
            step_ctx = _VariationalStepContext(
                model=model,
                bundle=bundle,
                batch_for_da=batch_for_da,
                assim_cfg=assim_cfg,
                loss_obj=loss_obj,
                loss_data=loss_data,
                weights_map=weights_map,
                fits_head_outputs=fits_head_outputs,
                prior_full_embeddings=prior_full_embeddings,
                prior_window_refs=prior_window_refs,
                prior_q_cms=prior_q_cms,
                y_cms_arr=y_cms_arr,
                area_km2=area_km2,
                hindcast_dates=hindcast_dates,
                forecast_dates=forecast_dates,
                win_start_idx=win_start_idx,
                win_end_idx=win_end_idx,
                seq_len=seq_len,
                lead_time=lead_time,
                params=params,
            )

            (
                base_step,
                cur_full_embeddings,
                history_list,
                step_embs_map,
                prior_edits,
                step_edits_map,
            ) = _init_or_resume_variational_session(
                session_key=session_key,
                cid_str=cid_str,
                issue_date_str=issue_date_str,
                prior_dict=prior_dict,
                ctx=step_ctx,
            )

            win_obs = y_cms_arr[win_start_idx:win_end_idx]
            win_prior = prior_q_cms[win_start_idx:win_end_idx]
            valid_prior_win = np.isfinite(win_obs) & np.isfinite(win_prior)
            n_valid_obs = int(np.sum(valid_prior_win))
            prior_rmse: float | None = (
                round(
                    float(
                        np.sqrt(
                            np.mean(
                                (
                                    win_prior[valid_prior_win]
                                    - win_obs[valid_prior_win]
                                )
                                ** 2
                            )
                        )
                    ),
                    3,
                )
                if n_valid_obs > 0
                else None
            )

            _init_user_da_progress(
                user_key=user_key,
                catchment_id=cid_str,
                model_id=effective_model_id,
                issue_date_str=issue_date_str,
                base_step=base_step,
                total_steps=params.epochs,
                prior_rmse=prior_rmse,
            )

            t_start = time.perf_counter()
            (
                cur_full_embeddings,
                cur_step,
                steps_ran,
                cancelled,
                stop_reason,
            ) = _run_variational_optimization_loop(
                user_key=user_key,
                base_step=base_step,
                cur_full_embeddings=cur_full_embeddings,
                history_list=history_list,
                step_embs_map=step_embs_map,
                prior_edits=prior_edits,
                step_edits_map=step_edits_map,
                cancel_ev=cancel_ev,
                ctx=step_ctx,
            )
        finally:
            model.seq_length = orig_seq_length
            model.__dict__.pop('_preloaded_state', None)

    if stop_reason is not None and stop_reason != 'converged':
        if steps_ran == 0:
            msg = (
                f'Variational DA for {cid_str} produced a '
                f'{stop_reason.replace("_", " ")} at the first backprop step '
                f'(Step {base_step + 1}); no latent update could be applied. '
                'Reduce the learning rate or the assimilation window.'
            )
            _update_user_da_progress(user_key, event='error', error=msg)
            raise RuntimeError(msg)
        logger.warning(
            'Variational DA for %s stopped after %d of %d steps at Step %d '
            'because of a %s; returning the last finite state.',
            cid_str,
            steps_ran,
            params.epochs,
            cur_step,
            stop_reason.replace('_', ' '),
        )

    elapsed_sec = time.perf_counter() - t_start
    latest_entry = history_list[-1]
    effective_stop_reason = 'cancelled' if cancelled else stop_reason
    _update_user_da_progress(
        user_key,
        event='cancelled' if cancelled else 'complete',
        current_step=cur_step,
        steps_completed=steps_ran,
        total_loss=latest_entry.get('total_loss'),
        obs_loss=latest_entry.get('obs_loss'),
        reg_loss=latest_entry.get('reg_loss'),
        window_rmse_cms=latest_entry.get('window_rmse_cms'),
        stop_reason=effective_stop_reason,
    )

    with _DA_SESSION_LOCK:
        _lru_set(
            _DA_SESSIONS_BY_KEY,
            session_key,
            {
                'current_step': cur_step,
                'current_embeddings': {
                    k: v.detach().float().clone()
                    for k, v in cur_full_embeddings.items()
                },
                'step_embeddings': step_embs_map,
                'step_edits': step_edits_map,
                'history': history_list,
                'updated_at': time.time(),
            },
            _MAX_DA_SESSIONS,
        )

    return _build_variational_result(
        applied=True,
        cid_str=cid_str,
        model_id=effective_model_id,
        issue_date_str=issue_date_str,
        params=params,
        effective_window=effective_window,
        window_start_date=_format_date_str(hindcast_dates[win_start_idx]),
        window_end_date=_format_date_str(hindcast_dates[win_end_idx - 1]),
        anchor_date=_format_date_str(hindcast_dates[last_obs_idx]),
        prior_hc_series=prior_hc_series,
        prior_fc_series=prior_fc_series,
        prior_peak_q=prior_peak_q,
        prior_peak_date=prior_peak_date,
        base_step=base_step,
        current_step=cur_step,
        steps_ran=steps_ran,
        cancelled=cancelled,
        stop_reason=effective_stop_reason,
        n_valid_obs=n_valid_obs,
        prior_rmse=prior_rmse,
        history_list=history_list,
        elapsed_sec=elapsed_sec,
    )


def _resolve_nudging_baseline_series(  # noqa: PLR0913
    username: str | None,
    catchment_id: str,
    *,
    forecast_series: Sequence[dict[str, Any]] | None,
    hindcast_series: Sequence[dict[str, Any]] | None,
    issue_date: str | None,
    model_id: str,
    model_run_dir: Path | None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    str | None,
    float | None,
]:
    """Return baseline forecast/hindcast series, using cache or run fallback."""
    fc_in = list(forecast_series or [])
    hc_in = list(hindcast_series or [])
    eff_issue = issue_date
    base_peak: float | None = None
    effective_model_id = _resolve_effective_model_id(model_id, model_run_dir)
    if forecast_series is None and not fc_in:
        cached_fc = load_cached_daily_forecast(
            username, catchment_id, effective_model_id
        )
        if cached_fc and cached_fc.get('forecast'):
            fc_in = list(cached_fc.get('forecast') or [])
            hc_in = list(cached_fc.get('hindcast_tail') or [])
            base_peak = _clean_float(cached_fc.get('peak_discharge_cms'))
            if not eff_issue or str(eff_issue).strip().lower() == 'latest':
                eff_issue = cached_fc.get('issue_date')
        else:
            try:
                base_run = run_forecast_model(
                    username=username,
                    catchment_id=catchment_id,
                    mode='coldstart',
                    requested_issue_date=issue_date,
                    model_id=model_id,
                    model_run_dir=model_run_dir,
                )
                fc_in = list(base_run.get('forecast') or [])
                hc_in = list(base_run.get('hindcast_tail') or [])
                base_peak = _clean_float(base_run.get('peak_discharge_cms'))
                if not eff_issue or str(eff_issue).strip().lower() == 'latest':
                    eff_issue = base_run.get('issue_date')
            except (ValueError, FileNotFoundError, KeyError):
                pass
    return fc_in, hc_in, eff_issue, base_peak


def _resolve_nudging_issue_date(
    username: str | None,
    catchment_id: str,
    eff_issue: str | None,
    fc_in: Sequence[dict[str, Any]],
) -> str | None:
    """Resolve explicit, timestamped, ``'latest'``, or ``None`` issue date."""
    raw_eff = str(eff_issue or '').strip()
    if raw_eff and raw_eff.lower() != 'latest':
        norm = _normalize_iso_date_str(raw_eff)
        if norm is None:
            raise ValueError(
                f'Invalid issue_date {eff_issue!r}; expected YYYY-MM-DD.'
            )
        return norm
    inferred = min(
        (
            d
            for pt in fc_in
            if (d := _normalize_iso_date_str(pt.get('date'))) is not None
        ),
        default=None,
    )
    if inferred is not None:
        return inferred
    with contextlib.suppress(ValueError):
        return _format_date_str(
            resolve_issue_date(
                username=username,
                catchment_id=catchment_id,
                requested_issue_date=None,
                probe_ecmwf=False,
            )
        )
    return None


def run_data_assimilation_for_basin(  # noqa: PLR0913
    username: str | None,
    catchment_id: str,
    *,
    method: str = 'nudging',
    rho: float = _DEFAULT_NUDGING_RHO,
    alpha: float = _DEFAULT_NUDGING_ALPHA,
    window_days: int = _DEFAULT_NUDGING_WINDOW_DAYS,
    issue_date: str | None = None,
    forecast_series: Sequence[dict[str, Any]] | None = None,
    hindcast_series: Sequence[dict[str, Any]] | None = None,
    observed_series: Sequence[dict[str, Any]] | None = None,
    regularization_weight: float = _DEFAULT_VARIATIONAL_REG_WEIGHT,
    initial_learning_rate: float = _DEFAULT_VARIATIONAL_LR,
    epochs: int = _DEFAULT_VARIATIONAL_EPOCHS,
    loss: str = _DEFAULT_VARIATIONAL_LOSS,
    assimilation_components: Any = None,  # noqa: ANN401
    clip_gradient_norm: float | None = _DEFAULT_VARIATIONAL_CLIP_NORM,
    early_stopping_tolerance: float | None = _DEFAULT_VARIATIONAL_TOLERANCE,
    continue_session: bool = False,
    reset: bool = False,
    from_step: int | None = None,
    model_id: str = _DEFAULT_MODEL_ID,
    model_run_dir: Path | None = None,
    precip_overrides: dict[str, Any] | None = None,
    temp_overrides: dict[str, float] | None = None,
    product_overrides: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """Server endpoint helper for ``POST /api/forecast/assimilate``."""
    cid_str = str(catchment_id or '').strip()
    if not cid_str:
        raise ValueError('catchment_id is required for data assimilation.')

    norm_method = str(method or 'nudging').strip().lower().replace('-', '_')
    if norm_method in ('nudging', 'post_processing', 'postprocessing', 'ar1'):
        obs = (
            list(observed_series)
            if observed_series is not None
            else load_realtime_streamflow_series(
                username, cid_str, max_points=None
            )
        )
        fc_in, hc_in, eff_issue, base_peak = _resolve_nudging_baseline_series(
            username=username,
            catchment_id=cid_str,
            forecast_series=forecast_series,
            hindcast_series=hindcast_series,
            issue_date=issue_date,
            model_id=model_id,
            model_run_dir=model_run_dir,
        )
        eff_issue = _resolve_nudging_issue_date(
            username, cid_str, eff_issue, fc_in
        )
        res = compute_nudging_postprocessing(
            forecast_series=fc_in,
            hindcast_series=hc_in,
            observed_series=obs,
            issue_date=eff_issue,
            rho=rho,
            alpha=alpha,
            window_days=window_days,
        )
        res['catchment_id'] = cid_str
        res['basin_id'] = cid_str
        res['issue_date'] = eff_issue
        res['baseline_forecast'] = fc_in
        res['baseline_hindcast_tail'] = hc_in
        res['baseline_peak_discharge_cms'] = base_peak
        return res

    if norm_method in (
        'variational',
        'embedding',
        'latent_variational',
        '4dvar',
        '4d_var',
    ):
        try:
            return run_variational_assimilation_for_basin(
                username=username,
                catchment_id=cid_str,
                issue_date=issue_date,
                window_days=(
                    _DEFAULT_VARIATIONAL_WINDOW_DAYS
                    if window_days is None
                    else window_days
                ),
                regularization_weight=regularization_weight,
                initial_learning_rate=initial_learning_rate,
                epochs=epochs,
                loss=loss,
                assimilation_components=assimilation_components,
                clip_gradient_norm=clip_gradient_norm,
                early_stopping_tolerance=early_stopping_tolerance,
                continue_session=continue_session,
                reset=reset,
                from_step=from_step,
                observed_series=observed_series,
                model_id=model_id,
                model_run_dir=model_run_dir,
                precip_overrides=precip_overrides,
                temp_overrides=temp_overrides,
                product_overrides=product_overrides,
            )
        except Exception as exc:
            # Setup failures (missing stores, invalid session, ...) happen
            # after the live progress state was registered; close it out so
            # the progress poller never reports a dead run as active.
            _fail_active_da_progress(username, error=str(exc))
            raise

    raise ValueError(
        f'Unsupported data assimilation method {method!r}; expected '
        "'nudging' or 'variational'."
    )
