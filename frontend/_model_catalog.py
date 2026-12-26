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
"""Shared model catalog, static CSV, area lookup, and progress helpers."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import pandas as pd

from frontend import profile_manager
from frontend._common import (
    finite_float,
    normalize_user_key,
    read_json_nofollow,
    read_text_nofollow,
)
from frontend._zarr_common import validate_positive_area_km2
from frontend.config import FLOOD_FORECASTING_REPO_DIR
from openhydronet.model.utils import resolve_checkpoint
from openhydronet.utils.file_paths import validate_safe_path_segment
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from frontend.profile_manager import ProfileManager

type PretrainedSpec = Mapping[str, Any] | tuple[str, str, Path]

DEFAULT_PRETRAINED_MODELS_DIR: Path = (
    FLOOD_FORECASTING_REPO_DIR / 'pretrained-models'
)
RESERVED_USER_MODEL_NAMES: frozenset[str] = frozenset({'hot_start', 'runs'})
AREA_LOOKUP_KEYS: tuple[str, ...] = (
    'area_km2',
    'area',
    'basin_area',
    'SUB_AREA',
    'sub_area',
)
EXTENDED_AREA_LOOKUP_KEYS: tuple[str, ...] = ('AREA', 'upstream_area_km2')
BASIN_ID_CSV_COLUMNS: tuple[str, ...] = (
    'gauge_id',
    'basin_id',
    'catchment_id',
    'basin',
    'id',
)
CSV_NA_STRINGS: frozenset[str] = frozenset(
    {'', 'nan', 'null', 'none', 'na', 'n/a'}
)
_INF_STRINGS: frozenset[str] = frozenset(
    {'inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity'}
)


@dataclasses.dataclass(frozen=True)
class CatalogModelDir:
    """Discovered model run directory with normalized catalog metadata."""

    model_id: str
    source: Literal['pretrained', 'global', 'user']
    run_dir: Path
    meta: Mapping[str, Any]
    label: str
    pretrained_entry: Mapping[str, Any] | None = None


def _get_pm(pm: ProfileManager | None) -> ProfileManager:
    return pm if pm is not None else profile_manager.get_profile_manager()


def _resolve_user(username: str | None, pm: ProfileManager) -> str:
    return normalize_user_key(
        username if username is not None else pm.active_username
    )


def _unpack_pretrained(
    entry: PretrainedSpec,
) -> tuple[str, str, Path, Mapping[str, Any] | None]:
    if isinstance(entry, Mapping):
        mid = str(entry['id']).strip()
        label = str(entry.get('label') or mid).strip()
        return mid, label, Path(entry['run_dir']), entry
    mid, label, run_dir = entry
    return str(mid).strip(), str(label).strip(), Path(run_dir), None


def _resolve_allowed_global_model_dir(entry: Path) -> Path | None:
    """Resolve a global model dir, permitting only repo-pretrained symlinks."""
    if is_link_or_junction(entry):
        repo_dir = profile_manager.REPO_PRETRAINED_MODELS_DIR
        try:
            if not entry.exists() or not repo_dir.is_dir():
                return None
            repo_root = repo_dir.resolve()
            resolved = entry.resolve()
        except OSError:
            return None
        is_allowed = (
            resolved != repo_root
            and resolved.is_relative_to(repo_root)
            and resolved.is_dir()
        )
        return resolved if is_allowed else None
    try:
        resolved = assert_no_symlink_components(entry, label='global model_id')
    except ValueError:
        return None
    return resolved if resolved.is_dir() else None


def _is_valid_model_dir(run_dir: Path) -> bool:
    cfg = run_dir / 'config.yml'
    return (
        not is_link_or_junction(run_dir)
        and run_dir.is_dir()
        and not is_link_or_junction(cfg)
        and cfg.is_file()
        and has_valid_checkpoint(run_dir)
    )


def model_label_from_meta(meta: Mapping[str, Any], fallback: str) -> str:
    """Return stripped ``label`` or ``name`` from ``meta``, else fallback."""
    return str(meta.get('label') or meta.get('name') or fallback).strip()


def find_latest_checkpoint(run_dir: Path) -> tuple[Path | None, int]:
    """Return ``(checkpoint_path, epoch)`` for the newest safe checkpoint."""
    if not run_dir.is_dir() or is_link_or_junction(run_dir):
        return None, 0
    try:
        safe_dir = assert_no_symlink_components(run_dir, label='run_dir')
        epoch, ckpt_path, _ = resolve_checkpoint(safe_dir, label='run_dir')
        assert_no_symlink_components(ckpt_path, label='checkpoint')
    except (FileNotFoundError, ValueError, OSError):
        return None, 0
    return ckpt_path, epoch


def has_valid_checkpoint(run_dir: Path) -> bool:
    """Return True if ``run_dir`` contains a valid non-symlink checkpoint."""
    return find_latest_checkpoint(run_dir)[0] is not None


def read_model_meta(run_dir: Path) -> dict[str, Any]:
    """Read optional ``model_meta.json`` safely without following symlinks."""
    try:
        loaded = read_json_nofollow(
            run_dir / 'model_meta.json',
            missing_ok=True,
            label='model metadata',
        )
    except (OSError, ValueError, TypeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def resolve_safe_model_subdir(
    root: Path,
    segment: str,
    *,
    label: str,
) -> Path | None:
    """Resolve ``root / segment`` as a direct non-symlink child directory."""
    safe_seg = validate_safe_path_segment(segment, label=label)
    resolved_root = assert_no_symlink_components(root, label=f'{label} root')
    candidate = root / safe_seg
    if not candidate.exists() and not is_link_or_junction(candidate):
        return None
    resolved_cand = assert_no_symlink_components(candidate, label=label)
    if resolved_cand.parent != resolved_root or not (
        resolved_cand.is_relative_to(resolved_root)
    ):
        raise ValueError(f'Invalid {label}: {segment!r}')
    return resolved_cand if resolved_cand.is_dir() else None


def _matches_model_requirements(
    run_dir: Path,
    *,
    require_config: bool,
    require_checkpoint: bool,
) -> bool:
    if require_config:
        cfg_file = run_dir / 'config.yml'
        if not cfg_file.is_file():
            return False
        assert_no_symlink_components(cfg_file, label='model config.yml')
    return not require_checkpoint or has_valid_checkpoint(run_dir)


def _resolve_user_model_dir(  # noqa: PLR0913
    raw_model_id: str | None,
    clean_id: str,
    user_key: str,
    pm: ProfileManager,
    *,
    require_config: bool,
    require_checkpoint: bool,
    not_found_label: str,
) -> Path:
    raw_slug = clean_id.removeprefix('user_')
    if not raw_slug or raw_slug.lower() in RESERVED_USER_MODEL_NAMES:
        raise ValueError(f'Invalid user model_id: {raw_model_id!r}')
    try:
        segments = (
            validate_safe_path_segment(raw_slug, label='user model_id'),
            validate_safe_path_segment(clean_id, label='user model_id'),
        )
    except ValueError as exc:
        raise ValueError(f'Invalid user model_id: {raw_model_id!r}') from exc
    for base_root in (
        pm.get_models_dir(user_key, create=False),
        pm.get_model_runs_dir(user_key, create=False),
    ):
        if is_link_or_junction(base_root) or not base_root.is_dir():
            continue
        for seg in segments:
            resolved = resolve_safe_model_subdir(
                base_root, seg, label='user model_id'
            )
            if resolved is not None and _matches_model_requirements(
                resolved,
                require_config=require_config,
                require_checkpoint=require_checkpoint,
            ):
                return resolved
    raise FileNotFoundError(f'Unknown {not_found_label}: {clean_id!r}')


def _resolve_optional_match(
    root: Path,
    segment: str,
    *,
    label: str,
    require_config: bool,
    require_checkpoint: bool,
) -> Path | None:
    if not root.is_dir():
        return None
    match = resolve_safe_model_subdir(root, segment, label=label)
    if match is not None and _matches_model_requirements(
        match,
        require_config=require_config,
        require_checkpoint=require_checkpoint,
    ):
        return match
    return None


def _resolve_global_model_match(
    global_dir: Path,
    clean_id: str,
    *,
    require_config: bool,
    require_checkpoint: bool,
) -> Path | None:
    """Resolve a global model by dir name or ``model_meta.json`` ID."""
    if is_link_or_junction(global_dir) or not global_dir.is_dir():
        return None
    direct = global_dir / clean_id
    if direct.exists() or is_link_or_junction(direct):
        resolved = _resolve_allowed_global_model_dir(direct)
        if resolved is None:
            raise ValueError(f'Invalid global model_id: {clean_id!r}')
        if _matches_model_requirements(
            resolved,
            require_config=require_config,
            require_checkpoint=require_checkpoint,
        ):
            return resolved
    for entry in sorted(global_dir.iterdir()):
        if entry.name.startswith('.'):
            continue
        resolved = _resolve_allowed_global_model_dir(entry)
        if resolved is None:
            continue
        meta = read_model_meta(resolved)
        gid = str(meta.get('model_id') or meta.get('id') or '').strip()
        if gid == clean_id and _matches_model_requirements(
            resolved,
            require_config=require_config,
            require_checkpoint=require_checkpoint,
        ):
            return resolved
    return None


def resolve_model_run_dir(  # noqa: PLR0913
    model_id: str | None,
    *,
    username: str | None = None,
    pretrained_entries: Sequence[PretrainedSpec] = (),
    include_pretrained_root: bool = True,
    require_config: bool = False,
    require_checkpoint: bool = False,
    require_user_checkpoint: bool | None = None,
    not_found_label: str = 'model_id',
    pm: ProfileManager | None = None,
) -> Path:
    """Resolve ``model_id`` across pretrained, user, repo, and global tiers."""
    clean_id = (model_id or '').strip()
    if not clean_id:
        raise ValueError('model_id must be a non-empty string.')

    for entry in pretrained_entries:
        mid, _, entry_dir, _ = _unpack_pretrained(entry)
        if mid == clean_id:
            resolved = assert_no_symlink_components(
                entry_dir, label='pretrained model_id'
            )
            if resolved.is_dir() and _matches_model_requirements(
                resolved,
                require_config=require_config,
                require_checkpoint=require_checkpoint,
            ):
                return resolved

    manager = _get_pm(pm)
    if clean_id.startswith('user_'):
        user_ckpt = (
            require_checkpoint
            if require_user_checkpoint is None
            else require_user_checkpoint
        )
        return _resolve_user_model_dir(
            model_id,
            clean_id,
            _resolve_user(username, manager),
            manager,
            require_config=require_config,
            require_checkpoint=user_ckpt,
            not_found_label=not_found_label,
        )

    validate_safe_path_segment(clean_id, label='model_id')
    if include_pretrained_root:
        match = _resolve_optional_match(
            DEFAULT_PRETRAINED_MODELS_DIR,
            clean_id,
            label='pretrained model_id',
            require_config=require_config,
            require_checkpoint=require_checkpoint,
        )
        if match is not None:
            return match
    global_match = _resolve_global_model_match(
        manager.get_global_models_dir(create=False),
        clean_id,
        require_config=require_config,
        require_checkpoint=require_checkpoint,
    )
    if global_match is not None:
        return global_match

    raise FileNotFoundError(f'Unknown {not_found_label}: {clean_id!r}')


def _iter_global_model_entries(
    global_dir: Path, seen_ids: set[str]
) -> Iterator[CatalogModelDir]:
    if not global_dir.is_dir() or is_link_or_junction(global_dir):
        return
    for g_dir in sorted(global_dir.iterdir()):
        if g_dir.name.startswith('.'):
            continue
        resolved_g = _resolve_allowed_global_model_dir(g_dir)
        if resolved_g is None or not _is_valid_model_dir(resolved_g):
            continue
        meta = read_model_meta(resolved_g)
        gid = str(meta.get('model_id') or meta.get('id') or g_dir.name).strip()
        if gid.lower() in seen_ids or g_dir.name.lower() in seen_ids:
            continue
        seen_ids.update((gid.lower(), g_dir.name.lower()))
        label = model_label_from_meta(meta, f'Global Model: {g_dir.name}')
        yield CatalogModelDir(gid, 'global', resolved_g, meta, label)


def iter_catalog_model_dirs(
    username: str | None,
    *,
    pretrained_entries: Sequence[PretrainedSpec] = (),
    pm: ProfileManager | None = None,
) -> Iterator[CatalogModelDir]:
    """Yield deduplicated valid pretrained, shared global, and user models."""
    seen_ids: set[str] = set()
    for entry in pretrained_entries:
        mid, label, run_dir, entry_map = _unpack_pretrained(entry)
        if not _is_valid_model_dir(run_dir):
            continue
        seen_ids.update((mid.lower(), run_dir.name.lower()))
        yield CatalogModelDir(mid, 'pretrained', run_dir, {}, label, entry_map)

    manager = _get_pm(pm)
    yield from _iter_global_model_entries(
        manager.get_global_models_dir(), seen_ids
    )

    user_key = _resolve_user(username, manager)
    for u_dir in manager.iter_user_model_dirs(user_key, create=False):
        if not _is_valid_model_dir(u_dir):
            continue
        slug = u_dir.name
        uid = slug if slug.startswith('user_') else f'user_{slug}'
        if uid.lower() in seen_ids:
            continue
        seen_ids.add(uid.lower())
        meta = read_model_meta(u_dir)
        yield CatalogModelDir(
            uid,
            'user',
            u_dir,
            meta,
            model_label_from_meta(meta, f'User Model: {slug}'),
        )


def _parse_static_csv_value(raw: object, *, numeric_only: bool) -> Any:  # noqa: ANN401
    text = str(raw).strip()
    lower = text.lower()
    if not text or lower in CSV_NA_STRINGS:
        return None
    if (fval := finite_float(text)) is not None:
        return float(fval)
    if numeric_only:
        return None
    return float(lower) if lower in _INF_STRINGS else text


def _read_single_static_csv_attrs(
    csv_path: Path, clean_id: str, *, numeric_only: bool
) -> dict[str, Any]:
    if (
        is_link_or_junction(csv_path)
        or not csv_path.is_file()
        or csv_path.stat().st_size == 0
    ):
        return {}
    try:
        resolved = assert_no_symlink_components(
            csv_path, label='attributes CSV'
        )
        raw_text = read_text_nofollow(resolved, label='attributes CSV')
        if not raw_text:
            return {}
        df_csv = pd.read_csv(
            io.StringIO(raw_text), dtype=str, keep_default_na=False
        )
    except (OSError, ValueError, pd.errors.ParserError):
        return {}
    id_col = next(
        (c for c in BASIN_ID_CSV_COLUMNS if c in df_csv.columns), None
    )
    if id_col is None:
        return {}
    matches = df_csv[df_csv[id_col].str.strip() == clean_id]
    if matches.empty:
        return {}
    row = matches.iloc[-1]
    return {
        str(col): parsed
        for col in df_csv.columns
        if col != id_col
        and (
            parsed := _parse_static_csv_value(
                row[col], numeric_only=numeric_only
            )
        )
        is not None
    }


def read_profile_static_csv_attributes(
    csv_dirs: Sequence[Path],
    catchment_id: str,
    *,
    numeric_only: bool = False,
) -> dict[str, Any]:
    """Read merged static CSV attributes safely, preserving leading-zero IDs."""
    clean_id = str(catchment_id or '').strip()
    if not clean_id:
        return {}
    merged: dict[str, Any] = {}
    for csv_dir in csv_dirs:
        if not csv_dir.is_dir() or is_link_or_junction(csv_dir):
            continue
        for csv_path in sorted(csv_dir.glob('*.csv')):
            merged.update(
                _read_single_static_csv_attrs(
                    csv_path, clean_id, numeric_only=numeric_only
                )
            )
    return merged


def extract_area_from_props(
    props: Mapping[str, Any],
    basin_id: str,
    *,
    strict: bool = False,
    include_extended_keys: bool = False,
) -> float | None:
    """Extract positive finite drainage area (km^2) from feature properties."""
    if any(props.get(k) is not None for k in AREA_LOOKUP_KEYS):
        if strict:
            return validate_positive_area_km2(props, basin_id=basin_id)
        with contextlib.suppress(ValueError):
            return validate_positive_area_km2(props, basin_id=basin_id)
    if not include_extended_keys:
        return None
    reach = props.get('reach_attributes')
    extras = [props.get(k) for k in EXTENDED_AREA_LOOKUP_KEYS]
    if isinstance(reach, Mapping):
        extras.append(reach.get('upstream_area_km2'))
    for val in extras:
        if val is not None:
            with contextlib.suppress(ValueError):
                return validate_positive_area_km2(
                    {'area_km2': val}, basin_id=basin_id
                )
    return None


def _find_watershed_area_km2(
    manager: ProfileManager,
    username: str | None,
    clean_id: str,
    *,
    strict: bool,
    include_extended_keys: bool,
) -> float | None:
    for feat in manager.load_watersheds(username, create=False):
        props = feat.get('properties') if isinstance(feat, Mapping) else None
        if not isinstance(props, Mapping):
            continue
        cid = str(props.get('catchment_id') or feat.get('id') or '').strip()
        if cid == clean_id:
            return extract_area_from_props(
                props,
                clean_id,
                strict=strict,
                include_extended_keys=include_extended_keys,
            )
    return None


@overload
def resolve_basin_area_km2(
    username: str | None,
    catchment_id: str,
    *,
    fallback_attrs: Mapping[str, Any] | None = None,
    fallback_loader: Callable[[], Mapping[str, Any]] | None = None,
    allow_missing: Literal[False] = False,
    include_extended_keys: bool = False,
    pm: ProfileManager | None = None,
) -> float: ...


@overload
def resolve_basin_area_km2(
    username: str | None,
    catchment_id: str,
    *,
    fallback_attrs: Mapping[str, Any] | None = None,
    fallback_loader: Callable[[], Mapping[str, Any]] | None = None,
    allow_missing: Literal[True],
    include_extended_keys: bool = False,
    pm: ProfileManager | None = None,
) -> float | None: ...


def resolve_basin_area_km2(  # noqa: PLR0913
    username: str | None,
    catchment_id: str,
    *,
    fallback_attrs: Mapping[str, Any] | None = None,
    fallback_loader: Callable[[], Mapping[str, Any]] | None = None,
    allow_missing: bool = False,
    include_extended_keys: bool = False,
    pm: ProfileManager | None = None,
) -> float | None:
    """Resolve positive finite drainage area (km^2) for a single basin."""
    clean_id = str(catchment_id or '').strip()
    if not clean_id:
        if allow_missing:
            return None
        raise ValueError('catchment_id must be non-empty to resolve area_km2.')

    found = _find_watershed_area_km2(
        _get_pm(pm),
        username,
        clean_id,
        strict=not allow_missing,
        include_extended_keys=include_extended_keys,
    )
    if found is not None:
        return found

    attrs = (
        fallback_attrs
        if fallback_attrs is not None
        else (fallback_loader() if fallback_loader is not None else {})
    )
    if isinstance(attrs, Mapping):
        fallback_val = extract_area_from_props(
            attrs,
            clean_id,
            strict=not allow_missing,
            include_extended_keys=include_extended_keys,
        )
        if fallback_val is not None:
            return fallback_val
    if not allow_missing:
        return validate_positive_area_km2(attrs, basin_id=clean_id)
    with contextlib.suppress(ValueError):
        return validate_positive_area_km2(attrs, basin_id=clean_id)
    return None


class ProgressStore[K]:
    """Thread-safe LRU-bounded progress registry with optional cancel flags."""

    def __init__(self, max_entries: int, *, with_cancel: bool = False) -> None:
        self.lock = threading.Lock()
        self.by_user: dict[K, dict[str, Any]] = {}
        self.cancel_events: dict[K, threading.Event] | None = (
            {} if with_cancel else None
        )
        self._cancel_gens: dict[K, int] = {}
        self._cancel_seq: int = 0
        self._pending_cancel_counts: dict[K, int] = {}
        self.max_entries = max_entries

    def _evict_state_victim_locked(self) -> None:
        while self.by_user and len(self.by_user) >= self.max_entries:
            victim = next(
                (k for k, v in self.by_user.items() if not v.get('active')),
                next(iter(self.by_user)),
            )
            self.by_user.pop(victim, None)
            if self.cancel_events is not None:
                self.cancel_events.pop(victim, None)

    def _set_state_locked(self, key: K, state: dict[str, Any]) -> None:
        self.by_user.pop(key, None)
        self._evict_state_victim_locked()
        if self.max_entries > 0:
            self.by_user[key] = state
        if self.cancel_events is not None and key in self.cancel_events:
            self.cancel_events[key] = self.cancel_events.pop(key)

    def _set_cancel_locked(self, key: K, ev: threading.Event) -> None:
        assert self.cancel_events is not None  # noqa: S101
        self.cancel_events.pop(key, None)
        while (
            self.cancel_events and len(self.cancel_events) >= self.max_entries
        ):
            victim = next(
                (
                    k
                    for k in self.cancel_events
                    if not (
                        (st := self.by_user.get(k)) is not None
                        and st.get('active')
                    )
                ),
                next(iter(self.cancel_events)),
            )
            self.cancel_events.pop(victim, None)
        if self.max_entries > 0:
            self.cancel_events[key] = ev

    def set(self, key: K, state: dict[str, Any]) -> dict[str, Any]:
        """Store or refresh ``state`` for ``key`` under the store lock."""
        with self.lock:
            self._set_state_locked(key, state)
        return state

    def merge(self, key: K, fields: Mapping[str, Any]) -> dict[str, Any]:
        """Merge ``fields`` into ``key``'s state and refresh LRU order."""
        with self.lock:
            merged = {**self.by_user.get(key, {}), **fields}
            self._set_state_locked(key, merged)
        return merged

    def _trim_cancel_gens_locked(self) -> None:
        limit = max(self.max_entries, 0)
        if len(self._cancel_gens) <= limit:
            return
        for victim in list(self._cancel_gens):
            if len(self._cancel_gens) <= limit:
                break
            if victim not in self._pending_cancel_counts:
                del self._cancel_gens[victim]

    def _bump_cancel_gen_locked(self, key: K) -> None:
        self._cancel_seq += 1
        if self.max_entries <= 0 and key not in self._pending_cancel_counts:
            return
        self._cancel_gens.pop(key, None)
        self._cancel_gens[key] = self._cancel_seq
        self._trim_cancel_gens_locked()

    @contextlib.contextmanager
    def track_cancel_generation(self, key: K) -> Iterator[int]:
        """Yield ``key``'s cancel generation while pinning it from eviction."""
        with self.lock:
            self._pending_cancel_counts[key] = (
                self._pending_cancel_counts.get(key, 0) + 1
            )
            gen = self._cancel_gens.get(key, 0)
            if key in self._cancel_gens:
                self._cancel_gens[key] = self._cancel_gens.pop(key)
        try:
            yield gen
        finally:
            with self.lock:
                remaining = self._pending_cancel_counts.get(key, 0) - 1
                if remaining > 0:
                    self._pending_cancel_counts[key] = remaining
                else:
                    self._pending_cancel_counts.pop(key, None)
                self._trim_cancel_gens_locked()

    def cancel_generation(self, key: K) -> int:
        """Return monotonic cancel counter for ``key``."""
        with self.lock:
            return self._cancel_gens.get(key, 0)

    def new_cancel_event(self, key: K) -> threading.Event:
        """Create and register a fresh ``threading.Event`` for ``key``."""
        if self.cancel_events is None:
            raise RuntimeError('ProgressStore was created without cancellation')
        ev = threading.Event()
        with self.lock:
            self._set_cancel_locked(key, ev)
        return ev

    def claim_cancel_event(
        self,
        key: K,
        *,
        expected_gen: int | None = None,
        initial_state: dict[str, Any] | None = None,
    ) -> threading.Event | None:
        """Atomically register an event (and optional state) if gen matches."""
        if self.cancel_events is None:
            raise RuntimeError('ProgressStore was created without cancellation')
        ev = threading.Event()
        with self.lock:
            if (
                expected_gen is not None
                and self._cancel_gens.get(key, 0) != expected_gen
            ):
                return None
            if initial_state is not None:
                self._set_state_locked(key, initial_state)
            self._set_cancel_locked(key, ev)
        return ev

    def update(self, key: K, fn: Callable[[dict[str, Any]], None]) -> bool:
        """Apply ``fn`` in-place to ``key``'s state and refresh LRU order."""
        with self.lock:
            state = self.by_user.get(key)
            if state is None:
                return False
            self.by_user[key] = self.by_user.pop(key)
            if self.cancel_events is not None and key in self.cancel_events:
                self.cancel_events[key] = self.cancel_events.pop(key)
            fn(state)
            return True

    def is_active(self, key: K) -> bool:
        """Return True if ``key`` currently has an active state entry."""
        with self.lock:
            state = self.by_user.get(key)
            return bool(state is not None and state.get('active'))

    def snapshot(
        self,
        key: K,
        idle_defaults: Mapping[str, Any] | Callable[[], dict[str, Any]],
        *,
        elapsed_decimals: int | None = None,
    ) -> dict[str, Any]:
        """Return a deep copy of ``key``'s state or ``idle_defaults``."""
        with self.lock:
            raw = self.by_user.get(key)
            snap = copy.deepcopy(raw) if raw is not None else None
        if snap is None:
            return (
                idle_defaults()
                if callable(idle_defaults)
                else copy.deepcopy(dict(idle_defaults))
            )
        if (
            elapsed_decimals is not None
            and snap.get('active')
            and snap.get('started_at')
        ):
            snap['elapsed_seconds'] = round(
                max(0.0, time.time() - float(snap['started_at'])),
                elapsed_decimals,
            )
        return snap

    def cancel(
        self,
        key: K,
        *,
        on_state: Callable[[dict[str, Any]], None] | None = None,
        on_missing: Callable[[], dict[str, Any]] | None = None,
        active_only: bool = False,
        create_event_if_missing: bool = False,
    ) -> bool:
        """Signal cancellation for ``key`` and return whether it was active."""
        with self.lock:
            state = self.by_user.get(key)
            was_active = bool(state is not None and state.get('active'))
            should_signal = was_active or not active_only
            if should_signal:
                self._bump_cancel_gen_locked(key)
            if self.cancel_events is not None and should_signal:
                ev = self.cancel_events.get(key)
                if ev is None and create_event_if_missing:
                    ev = threading.Event()
                    self._set_cancel_locked(key, ev)
                if ev is not None:
                    ev.set()
            if state is None:
                if on_missing is not None:
                    self._set_state_locked(key, on_missing())
            elif should_signal and on_state is not None:
                on_state(state)
            return was_active

    def pop(self, key: K) -> dict[str, Any] | None:
        """Remove and return ``key``'s state (and cancel event) if present."""
        with self.lock:
            if self.cancel_events is not None:
                self.cancel_events.pop(key, None)
            return self.by_user.pop(key, None)

    def clear_matching(self, predicate: Callable[[K], bool]) -> int:
        """Remove all entries whose key satisfies ``predicate``."""
        with self.lock:
            stale = [k for k in self.by_user if predicate(k)]
            for k in stale:
                self.by_user.pop(k, None)
                if self.cancel_events is not None:
                    self.cancel_events.pop(k, None)
            if self.cancel_events is not None:
                for k in [k for k in self.cancel_events if predicate(k)]:
                    self.cancel_events.pop(k, None)
            return len(stale)


__all__ = [
    'AREA_LOOKUP_KEYS',
    'BASIN_ID_CSV_COLUMNS',
    'CSV_NA_STRINGS',
    'DEFAULT_PRETRAINED_MODELS_DIR',
    'EXTENDED_AREA_LOOKUP_KEYS',
    'RESERVED_USER_MODEL_NAMES',
    'CatalogModelDir',
    'PretrainedSpec',
    'ProgressStore',
    'extract_area_from_props',
    'find_latest_checkpoint',
    'has_valid_checkpoint',
    'iter_catalog_model_dirs',
    'model_label_from_meta',
    'read_model_meta',
    'read_profile_static_csv_attributes',
    'resolve_basin_area_km2',
    'resolve_model_run_dir',
    'resolve_safe_model_subdir',
]
