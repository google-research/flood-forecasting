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
"""User profile manager for OpenHydroNet Web.

Manages local user profiles, watershed persistence, and per-account directory
sandboxing across both legacy directories (``polygons/``, ``attributes/``,
``historical/``, ``forecast/``, ``archives/``) and the 13-category v2 layout
(``catchments/``, ``statics/``, ``dynamics/``, ``realtime/``, ``targets/``,
``assimilation/``, ``models/``, ``forecasts/``, ``maas/``, ``jobs/``).

Shared models live under a single global directory (``SHARED_MODELS_DIR`` by
default) and, when using the default workspace roots, safely symlink bundled
repository ``pretrained-models/`` directories as a read-only fallback.

Concurrency & API guidance:
    Passing ``username=None`` resolves against the mutable process-global
    ``ProfileManager.active_username``. Web request handlers and background
    workers should always pass ``username=`` explicitly to avoid cross-request
    profile coupling.
"""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import json
import logging
import os
import re
import threading
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr

from frontend._common import (
    atomic_swap_zarr_dir,
    atomic_write_json,
    atomic_write_text,
    decode_coord,
    finite_float,
    has_control_chars,
    lru_set,
    probe_local_zarr,
    read_text_nofollow,
    walk_dir_bytes,
    zarr_path_lock,
)
from frontend.config import (
    FLOOD_FORECASTING_REPO_DIR,
    OPENHYDRONET_PROFILES_DIR_ENV,
    PROFILES_DIR,
    SHARED_MODELS_DIR,
    STREAMFLOW_REALTIME_ZARR_NAME,
)
from openhydronet.utils.file_paths import (
    ATTRIBUTES_ZARR_NAME,
    STREAMFLOW_ZARR_NAME,
    TIMESERIES_ZARR_NAME,
    atomic_write_path,
    is_dangerous_root,
    validate_safe_path_segment,
)
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
)
from openhydronet.utils.safety import (
    safe_rmtree as _safe_rmtree,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

logger = logging.getLogger(__name__)

REPO_PRETRAINED_MODELS_DIR = FLOOD_FORECASTING_REPO_DIR / 'pretrained-models'
_RESERVED_MODEL_SUBDIRS = frozenset({'hot_start', 'runs'})

_MAX_ZARR_INSPECT_CACHE = 128
_ZARR_INSPECT_LOCK = threading.Lock()
_ZARR_INSPECT_CACHE: dict[
    str, tuple[tuple[str, int, int, int], dict[str, Any]]
] = {}
_PROFILE_MANAGER_INIT_LOCK = threading.Lock()

LEGACY_PROFILE_SUBDIRS = (
    'polygons',
    'attributes',
    'historical',
    'forecast',
    'archives',
)
DYNAMICS_PRODUCTS = ('ERA5_LAND', 'CPC', 'IMERG', 'HRES', 'GRAPHCAST')
_PROFILE_SUBDIRS: tuple[str, ...] = (
    *LEGACY_PROFILE_SUBDIRS,
    'catchments/shapes',
    'catchments/zonal_weights',
    'catchments/basin_lists',
    'statics/caravan_csv',
    *(f'dynamics/{p}' for p in DYNAMICS_PRODUCTS),
    *(f'realtime/dynamics/{p}' for p in DYNAMICS_PRODUCTS),
    'realtime/scenarios',
    'targets/uploads',
    'assimilation/uploads',
    'assimilation/da_states',
    'models/hot_start',
    'models/runs',
    'forecasts',
    'maas/snapshots',
    'jobs',
)
_HIGHLIGHT_ATTRIBUTE_COLS = (
    'ele_mt_sav',
    'slp_dg_sav',
    'pre_mm_syr',
    'run_mm_syr',
    'for_pc_use',
    'snd_pc_sav',
    'cly_pc_sav',
    'ari_ix_sav',
    'tmp_dc_syr',
    'inu_pc_slt',
    'lka_pc_sse',
    'gwt_cm_sav',
)
_ATTR_ID_COLS = ('gauge_id', 'basin_id', 'catchment_id', 'id')
_BASIN_COORD_KEYS = ('basin', 'basin_id', 'catchment_id', 'gauge_id')
_METADATA_JSON_KEYS = frozenset(
    {
        'config',
        'created_at',
        'meta',
        'metadata',
        'schema',
        'schema_version',
        'source',
        'units',
        'updated_at',
        'version',
    }
)
_NON_FINITE_STRINGS = frozenset({'nan', 'inf', '-inf', '+inf'})
_ZARR_FORMAT_V2 = 2
_DEFAULT_TIME_CHUNK = 365
_MIN_KEY_COLS = 5
_MAX_KEY_COLS = 6
_TWO_BASINS = 2
MAX_WATERSHED_NAME_LEN: int = 120
_STORE_KINDS = ('historical', 'targets', 'forecast', 'assimilation')
_TOTAL_ALIASES = (
    ('polygon_count', 'watersheds_count'),
    ('attribute_basin_count', 'attributes_basins_count'),
    ('attribute_variable_count', 'attributes_variables_count'),
    ('historical_store_count', 'historical_stores_count'),
    ('user_models_count', 'models_count'),
    ('models_runs_count', 'models_count'),
)
_ZARR_IO_ERRORS = (OSError, KeyError, ValueError)
_CSV_IO_ERRORS = (
    OSError,
    pd.errors.ParserError,
    pd.errors.EmptyDataError,
    UnicodeDecodeError,
    ValueError,
)


def invalidate_zarr_inspect_cache(prefix: Path | None = None) -> None:
    """Clear cached Zarr inspection metadata globally or under ``prefix``."""
    with _ZARR_INSPECT_LOCK:
        if prefix is None:
            _ZARR_INSPECT_CACHE.clear()
            return
        try:
            resolved = prefix.resolve()
        except OSError:
            _ZARR_INSPECT_CACHE.clear()
            return
        for key in [
            k for k in _ZARR_INSPECT_CACHE if Path(k).is_relative_to(resolved)
        ]:
            _ZARR_INSPECT_CACHE.pop(key, None)


def _safe_child(
    parent: Path, name: str, *, label: str = 'name', validate: bool = True
) -> Path:
    """Return child ``parent / name`` verified non-symlink and contained."""
    segment = (
        validate_safe_path_segment(name, label=label) if validate else name
    )
    child = parent / segment
    if is_link_or_junction(child):
        raise ValueError(f'Symlink not permitted for {label}: {child}')
    res_parent, res_child = parent.resolve(), child.resolve()
    if res_child == res_parent or res_child.parent != res_parent:
        raise ValueError(f'{label} {name!r} escapes {res_parent}')
    return child


def _ensure_safe_subdir(
    base: Path, rel_path: str, *, create: bool = True
) -> Path:
    """Return ``base / rel_path`` verified non-symlink (optionally create)."""
    cur = base
    for part in rel_path.split('/'):
        cur = _safe_child(cur, part, label='subdir', validate=False)
        if create:
            cur.mkdir(exist_ok=True)
    return cur


def _read_optional_json(path: Path, label: str) -> Any:  # noqa: ANN401
    """Read optional non-empty JSON without following symlinks/junctions."""
    try:
        text = read_text_nofollow(path, missing_ok=True, label=label)
    except (OSError, ValueError) as exc:
        logger.warning('Failed to read %s %s: %s', label, path, exc)
        return None
    if not text or not text.strip():
        return None
    try:
        return json.loads(text)
    except ValueError as exc:
        logger.warning('Corrupt %s %s: %s', label, path, exc)
        return None


def _validate_optional_str(value: object, name: str) -> str | None:
    """Validate that ``value`` is ``None`` or a ``str`` (else ValueError)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f'{name} must be a string or None.')  # noqa: TRY004
    return value


def _merge_settings(info: dict[str, Any], settings: Mapping[str, Any]) -> None:
    """Validate and merge ``settings`` into ``info['settings']``."""
    if not isinstance(settings, Mapping):
        raise ValueError('settings must be a mapping.')  # noqa: TRY004
    for key in ('email', 'display_name'):
        if key in settings:
            _validate_optional_str(settings[key], key)
    cur = info.get('settings')
    info['settings'] = {**(cur if isinstance(cur, dict) else {}), **settings}


def _model_identity(
    model_dir: Path, meta: Mapping[str, Any], *, is_global: bool
) -> tuple[str, str]:
    """Return ``(slug, canonical_model_id)`` for a model directory."""
    slug = model_dir.name
    raw_id = str(meta.get('model_id') or meta.get('id') or '').strip()
    if is_global:
        return slug, raw_id or slug
    return slug, raw_id or (
        slug if slug.startswith('user_') else f'user_{slug}'
    )


def find_zarr_dirs(base_d: Path) -> list[Path]:
    """Return sorted ``*.zarr`` directories under ``base_d`` without links."""
    if is_link_or_junction(base_d) or not base_d.exists():
        return []
    found: list[Path] = []
    for root, dirs, _files in os.walk(base_d, followlinks=False):
        root_path = Path(root)
        real_dirs = [d for d in dirs if not is_link_or_junction(root_path / d)]
        found.extend(root_path / d for d in real_dirs if d.endswith('.zarr'))
        dirs[:] = [d for d in real_dirs if not d.endswith('.zarr')]
    return sorted(found)


def _max_meta_mtime_ns(directory: Path, names: tuple[str, ...]) -> int:
    """Return max mtime_ns among non-symlink metadata files in ``directory``."""
    latest = 0
    for name in names:
        mpath = directory / name
        with contextlib.suppress(OSError):
            if not is_link_or_junction(mpath) and mpath.is_file():
                latest = max(latest, mpath.stat().st_mtime_ns)
    return latest


def zarr_cache_signature(zarr_path: Path) -> tuple[str, int, int, int]:
    """Build a TOCTOU-safe mtime signature for a Zarr v2 or v3 store."""
    try:
        resolved = str(zarr_path.resolve())
        if is_link_or_junction(zarr_path) or not zarr_path.is_dir():
            return (resolved, 0, 0, 0)
        zarr_mtime = zarr_path.stat().st_mtime_ns
        meta_mtime = _max_meta_mtime_ns(
            zarr_path, ('.zmetadata', 'zarr.json', '.zgroup', '.zattrs')
        )
        child_mtime = 0
        for entry in zarr_path.iterdir():
            with contextlib.suppress(OSError):
                if is_link_or_junction(entry):
                    continue
                child_mtime = max(child_mtime, entry.stat().st_mtime_ns)
                if entry.is_dir():
                    child_mtime = max(
                        child_mtime,
                        _max_meta_mtime_ns(
                            entry,
                            ('zarr.json', '.zarray', '.zattrs', '.zgroup'),
                        ),
                    )
    except OSError:
        return (str(zarr_path), 0, 0, 0)
    return (resolved, zarr_mtime, meta_mtime, child_mtime)


def is_valid_watershed_name(name: object) -> bool:
    """Return True if ``name`` is a 1-120 char string without control chars."""
    if not isinstance(name, str):
        return False
    clean = name.strip()
    return (
        bool(clean)
        and len(clean) <= MAX_WATERSHED_NAME_LEN
        and not has_control_chars(clean)
    )


def _sanitize_username(username: str | None) -> str:
    """Validate and normalize a username for safe filesystem naming."""
    if username is None or username == '':
        return 'guest'
    if (
        not isinstance(username, str)
        or username.startswith('.')
        or username.endswith('.')
        or username != username.rstrip()
        or any(ch in username for ch in ('/', '\\', '\x00'))
        or '..' in username
    ):
        raise ValueError(f'Invalid username: {username!r}')
    raw = username.strip().lower()
    if not raw:
        raise ValueError(f'Invalid username: {username!r}')
    clean = re.sub(r'[^a-z0-9_.-]', '_', raw)
    return validate_safe_path_segment(clean, label='username')


def _normalize_product(product: str) -> str:
    """Normalize and validate a meteorological product directory name."""
    if not isinstance(product, str) or not product.strip():
        raise ValueError(f'Invalid product: {product!r}')
    stripped = product.strip()
    if '/' in stripped or '\\' in stripped:
        raise ValueError(f'Invalid product: {product!r}')
    prod = stripped.upper().replace('-', '_')
    return validate_safe_path_segment(
        'ERA5_LAND' if prod == 'ERA5LAND' else prod, label='product'
    )


def _extract_basin_id(feature: dict[str, Any], idx: int = 0) -> str:
    """Extract a canonical basin identifier from a GeoJSON Feature."""
    props = feature.get('properties')
    props = props if isinstance(props, dict) else {}
    for val in (
        feature.get('id'),
        *(
            props.get(k)
            for k in (
                'id',
                'basin_id',
                'HYBAS_ID',
                'catchment_id',
                'hybas_id',
                'gauge_id',
            )
        ),
    ):
        if val is not None and str(val).strip():
            return str(val).strip()
    return f'basin_{idx}'


def _deduplicate_features(
    features: Sequence[dict[str, Any]], *, validate_ids: bool = True
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deduplicate features by basin ID (latest wins), optionally validating."""
    by_id: dict[str, dict[str, Any]] = {}
    for idx, feat in enumerate(features):
        if not isinstance(feat, dict):
            continue
        raw_bid = _extract_basin_id(feat, idx)
        bid = (
            validate_safe_path_segment(raw_bid, label='basin_id')
            if validate_ids
            else raw_bid
        )
        by_id[bid] = feat
    order = list(by_id)
    return [by_id[b] for b in order], order


def _build_feature_collection(
    deduped: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build a GeoJSON FeatureCollection envelope for ``deduped`` features."""
    return {
        'type': 'FeatureCollection',
        'count': len(deduped),
        'updated_at': datetime.now(UTC).isoformat(),
        'features': list(deduped),
    }


def _partition_basin_ids(
    basin_ids: Sequence[str],
) -> tuple[list[str], list[str], list[str]]:
    """Partition basin IDs into disjoint train, validation, and test splits."""
    ids = list(basin_ids)
    n = len(ids)
    if n <= 1:
        return ids, [], []
    if n == _TWO_BASINS:
        return [ids[0]], [], [ids[1]]
    n_test = max(1, n // 5)
    n_val = max(1, (n - n_test) // 4)
    n_train = n - n_val - n_test
    return (
        ids[:n_train],
        ids[n_train : n_train + n_val],
        ids[n_train + n_val :],
    )


def _extract_existing_chunks(ds: xr.Dataset) -> dict[str, int]:
    """Extract positive per-dimension chunk sizes from dataset variables."""
    existing_chunks: dict[str, int] = {}
    for var in ds.data_vars.values():
        var_chunks = var.encoding.get('chunks')
        if not var_chunks or len(var_chunks) != len(var.dims):
            continue
        for dim, csize in zip(var.dims, var_chunks, strict=True):
            if isinstance(csize, int) and csize > 0:
                existing_chunks[str(dim)] = csize
    return existing_chunks


def _count_profile_archives(entry: Path) -> int:
    """Count unique non-symlink ``*.zarr`` archive names in a profile dir."""
    archives: set[str] = set()
    for sub in ('historical', 'forecast', 'archives'):
        sub_dir = entry / sub
        if is_link_or_junction(sub_dir) or not sub_dir.is_dir():
            continue
        for archive in sub_dir.glob('*.zarr'):
            if not is_link_or_junction(archive):
                archives.add(archive.name)
    return len(archives)


def _compute_prune_chunks(
    ds: xr.Dataset, existing_chunks: Mapping[str, int]
) -> dict[str, int]:
    """Compute sensible chunk sizes for a pruned Dataset (never ``date=1``)."""
    chunks: dict[str, int] = {}
    for dim, raw_size in ds.sizes.items():
        dim_name, size = str(dim), max(1, int(raw_size))
        existing = existing_chunks.get(dim_name)
        if dim_name in ('date', 'time'):
            chunks[dim_name] = (
                min(existing, size)
                if existing is not None and existing > 1
                else min(_DEFAULT_TIME_CHUNK, size)
            )
        else:
            chunks[dim_name] = (
                max(1, min(existing, size)) if existing is not None else size
            )
    return chunks


def _sanitize_preview_cell(val: object) -> float | str | None:
    """Return a JSON-safe finite scalar for an attribute preview cell."""
    if not pd.notna(val):
        return None
    if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
        fval = finite_float(val)
        return round(fval, 2) if fval is not None else None
    sval = str(val).strip()
    return None if sval.lower() in _NON_FINITE_STRINGS else sval


def _filename_matches_any_basin(
    filename: str, basin_ids: AbstractSet[str]
) -> bool:
    """Return True if any ID in ``basin_ids`` is a delimited token in name."""
    stem = Path(filename).stem
    return any(
        bid
        and (
            bid in {stem, filename}
            or re.search(rf'(?:^|[_\-.]){re.escape(bid)}(?:$|[_\-.])', filename)
        )
        for bid in basin_ids
    )


def _read_csv_preserving_ids(
    csv_file: Path,
    id_candidates: tuple[str, ...],
    *,
    fallback_first_col: bool = False,
) -> tuple[pd.DataFrame, str | None]:
    """Read a CSV while forcing detected basin-ID columns to ``str`` dtype."""
    header = pd.read_csv(csv_file, nrows=0)
    if header.columns.empty:
        return header, None
    cols = list(header.columns)
    id_col = next((c for c in id_candidates if c in cols), None)
    if id_col is None and fallback_first_col:
        id_col = cols[0]
    dtype_map: dict[Any, Any] = {
        c: str for c in cols if c in id_candidates or c == id_col
    }
    return pd.read_csv(csv_file, dtype=dtype_map), id_col


def _normalize_loaded_features(
    data: dict[str, Any] | list[Any],
) -> list[dict[str, Any]] | None:
    """Normalize loaded JSON data into a list of GeoJSON Feature dicts."""
    raw = (
        data.get('features', [])
        if isinstance(data, dict) and data.get('type') == 'FeatureCollection'
        else data
    )
    if not isinstance(raw, list):
        return None
    for idx, feat in enumerate(raw):
        if isinstance(feat, dict):
            props = feat.setdefault('properties', {})
            if not isinstance(props, dict):
                props = {}
                feat['properties'] = props
            props.setdefault('catchment_id', _extract_basin_id(feat, idx))
    return raw


def _extract_time_meta(ds: xr.Dataset) -> tuple[int, str | None, str | None]:
    """Extract ``(n_timesteps, start_date, end_date)`` handling 1D and 2D."""
    t_key = next(
        (
            k
            for k in ('date', 'time', 'issue_time', 'valid_time')
            if k in ds.coords and ds.coords[k].ndim >= 1
        ),
        None,
    )
    if t_key is None or ds.coords[t_key].size == 0:
        return 0, None, None
    t_coord = ds.coords[t_key]
    flat = t_coord.to_numpy().ravel()
    valid = flat[pd.notna(flat)]
    if valid.size == 0:
        return 0, None, None
    n_steps = int(t_coord.size) if t_coord.ndim == 1 else len(pd.unique(valid))
    try:
        start_val, end_val = valid.min(), valid.max()
    except TypeError:
        start_val, end_val = valid[0], valid[-1]
    return n_steps, decode_coord(start_val)[:10], decode_coord(end_val)[:10]


def _format_store_summary(
    stores: Sequence[Mapping[str, Any]], *, is_forecast: bool = False
) -> str | None:
    """Format a short one-line summary for historical or forecast stores."""
    if not stores:
        return None
    s0 = stores[0]
    n_vars = len(s0.get('dynamic_variables', []))
    if is_forecast:
        iss = s0.get('issue_date') or 'Latest'
        lead = s0.get('lead_time_days') or s0.get('n_timesteps') or 0
        return f'Issued {iss} ({lead}d horizon, {n_vars} vars)'
    src = s0.get('source_dataset') or s0.get('filename')
    dates = (
        f'{s0["start_date"]} -> {s0["end_date"]}'
        if s0.get('start_date') and s0.get('end_date')
        else f'{s0.get("n_timesteps", 0)} steps'
    )
    return f'{src} ({dates}, {n_vars} vars)'


def scan_profile_files(
    dirs: tuple[Path, ...],
    p_dir: Path,
    patterns: tuple[str, ...],
    *,
    recursive: bool = True,
    skip_empty_txt: bool = False,
) -> list[tuple[Path, int, dict[str, Any]]]:
    """Scan non-symlink files matching ``patterns``, skipping ``*.zarr``."""
    results: list[tuple[Path, int, dict[str, Any]]] = []
    seen: set[str] = set()
    for base_d in dirs:
        if is_link_or_junction(base_d) or not base_d.is_dir():
            continue
        for root, dirnames, filenames in os.walk(base_d, followlinks=False):
            dirpath = Path(root)
            if recursive:
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if not d.endswith('.zarr')
                    and not is_link_or_junction(dirpath / d)
                )
            else:
                dirnames[:] = []
            for fname in sorted(filenames):
                if not any(fnmatch.fnmatch(fname, pat) for pat in patterns):
                    continue
                fpath = dirpath / fname
                key = str(fpath)
                if (
                    is_link_or_junction(fpath)
                    or not fpath.is_file()
                    or key in seen
                ):
                    continue
                seen.add(key)
                try:
                    sz = fpath.stat().st_size
                except OSError:
                    continue
                if skip_empty_txt and sz == 0 and fpath.suffix == '.txt':
                    continue
                results.append(
                    (
                        fpath,
                        sz,
                        {
                            'filename': fpath.name,
                            'rel_path': str(fpath.relative_to(p_dir)),
                            'path': str(fpath),
                            'size_kb': round(sz / 1024.0, 2),
                            'size_mb': round(sz / (1024.0 * 1024.0), 3),
                        },
                    )
                )
    return results


def _list_files_meta(
    base_dir: Path, p_dir: Path, pattern: str, *, recursive: bool = False
) -> list[dict[str, Any]]:
    """Return compact file metadata dicts under ``base_dir``."""
    return [
        {k: m[k] for k in ('filename', 'rel_path', 'size_kb')}
        for _, _, m in scan_profile_files(
            (base_dir,), p_dir, (pattern,), recursive=recursive
        )
    ]


def _filter_json_payload(
    obj: Mapping[str, Any],
    keep_basin_ids: AbstractSet[str],
    *,
    is_return_periods: bool,
) -> tuple[str, dict[str, Any] | None]:
    """Compute prune action ('keep', 'unlink', 'write') for a JSON dict."""
    result: tuple[str, dict[str, Any] | None] = ('keep', None)
    if isinstance(obj.get('results_by_id'), dict):
        r_map = obj['results_by_id']
        kept_map = {k: v for k, v in r_map.items() if str(k) in keep_basin_ids}
        if not kept_map:
            result = ('unlink', None)
        elif len(kept_map) != len(r_map):
            result = ('write', {**obj, 'results_by_id': kept_map})
        return result

    basin_keys = [
        k
        for k, v in obj.items()
        if isinstance(v, dict) and str(k).lower() not in _METADATA_JSON_KEYS
    ]
    if not basin_keys:
        return (
            ('unlink', None)
            if (is_return_periods and not keep_basin_ids)
            else result
        )
    kept = {k for k in basin_keys if str(k) in keep_basin_ids}
    if not kept:
        result = ('unlink', None)
    elif len(kept) != len(basin_keys):
        removed = set(basin_keys) - kept
        result = ('write', {k: v for k, v in obj.items() if k not in removed})
    return result


def _prune_json_file(
    jf: Path,
    keep_basin_ids: AbstractSet[str],
    *,
    is_return_periods: bool = False,
) -> None:
    """Prune basin entries from ``jf`` while preserving metadata siblings."""
    if is_link_or_junction(jf) or not jf.is_file():
        return
    try:
        raw_text = (read_text_nofollow(jf, label='JSON file') or '').strip()
        if not raw_text:
            return
        obj, _ = json.JSONDecoder().raw_decode(raw_text)
    except (OSError, ValueError) as exc:
        logger.warning('Failed to read JSON for pruning %s: %s', jf, exc)
        return
    if not isinstance(obj, dict):
        return
    action, payload = _filter_json_payload(
        obj, keep_basin_ids, is_return_periods=is_return_periods
    )
    if action == 'unlink':
        jf.unlink(missing_ok=True)
    elif action == 'write' and payload is not None:
        atomic_write_json(jf, payload)


def _prune_csv_file(
    cf: Path,
    keep_basin_ids: AbstractSet[str],
    *,
    id_candidates: tuple[str, ...],
    fallback_first_col: bool,
    fallback_filename: bool = False,
) -> None:
    """Prune rows for removed basins from ``cf``, preserving leading zeros."""
    if is_link_or_junction(cf) or not cf.is_file():
        return
    if not keep_basin_ids:
        cf.unlink(missing_ok=True)
        return
    try:
        df, id_col = _read_csv_preserving_ids(
            cf, id_candidates, fallback_first_col=fallback_first_col
        )
    except _CSV_IO_ERRORS as exc:
        logger.warning('Failed to read CSV for pruning %s: %s', cf, exc)
        return
    if df.empty:
        cf.unlink(missing_ok=True)
        return
    if id_col is None:
        if fallback_filename and not _filename_matches_any_basin(
            cf.name, keep_basin_ids
        ):
            cf.unlink(missing_ok=True)
        return
    mask = df[id_col].notna() & df[id_col].astype(str).str.strip().isin(
        keep_basin_ids
    )
    if not mask.any():
        cf.unlink(missing_ok=True)
    elif not mask.all():
        try:
            with atomic_write_path(cf, suffix='.csv.tmp') as tmp_path:
                df[mask].to_csv(tmp_path, index=False)
        except (OSError, ValueError) as exc:
            logger.warning('Failed to write pruned CSV %s: %s', cf, exc)


def _build_catchment_entry(
    cid: str, feat: dict[str, Any]
) -> tuple[dict[str, Any], float]:
    """Build one catchment summary dict and its finite area in km2."""
    raw_props = feat.get('properties')
    props = raw_props if isinstance(raw_props, dict) else {}
    area = next(
        (
            v
            for k in ('area_km2', 'SUB_AREA', 'UP_AREA')
            if (v := finite_float(props.get(k))) is not None
        ),
        0.0,
    )
    method = props.get('delineation_method')
    source = props.get('source') or (
        'uploaded' if method == 'User GeoJSON Polygon' else 'delineated'
    )
    outlet = props.get('outlet')
    outlet = outlet if isinstance(outlet, dict) else {}
    return (
        {
            'catchment_id': cid,
            'name': props.get('name') or props.get('station_name') or cid,
            'area_km2': round(area, 2),
            'source': source,
            'dataset': (
                props.get('dataset') or props.get('dem_id') or 'hydroatlas'
            ),
            'dem_id': props.get('dem_id') or 'hydrosheds_90m',
            'delineation_method': method
            or (
                'Auto-Delineated from DEM'
                if source == 'delineated'
                else 'Uploaded GeoJSON'
            ),
            'stream_order': props.get('stream_order'),
            'outlet_lat': finite_float(outlet.get('latitude')),
            'outlet_lon': finite_float(outlet.get('longitude')),
            'reach_id': outlet.get('reach_id'),
            'geometry_type': (feat.get('geometry') or {}).get(
                'type', 'Polygon'
            ),
        },
        area,
    )


def _empty_zarr_meta(
    zarr_path: Path, rel_path: str, category: str, size_bytes: int, mtime: str
) -> dict[str, Any]:
    """Return baseline metadata dictionary for a Zarr store."""
    return {
        'filename': zarr_path.name,
        'rel_path': rel_path,
        'path': str(zarr_path),
        'category': category,
        'size_bytes': size_bytes,
        'size_mb': round(size_bytes / (1024 * 1024), 3),
        'modified_at': mtime,
        'basins': [],
        'total_basins': 0,
        'n_timesteps': 0,
        'lead_time_days': 0,
        'start_date': None,
        'end_date': None,
        'dynamic_variables': [],
        'static_variables': [],
        'all_variables': [],
        'dimensions': {},
        'source_dataset': None,
        'temporal_resolution': None,
        'title': None,
        'issue_date': None,
    }


def _store_section(
    stores: Sequence[Mapping[str, Any]], basin_count: int, **extra: object
) -> dict[str, Any]:
    """Build an inventory summary section for a category of Zarr stores."""
    return {
        'store_count': len(stores),
        'basin_count': basin_count,
        'stores': list(stores),
        **extra,
    }


def _is_within_pretrained_models(entry: Path) -> bool:
    """Return True if ``entry`` exists and resolves inside repo models."""
    try:
        if not entry.exists() or not REPO_PRETRAINED_MODELS_DIR.is_dir():
            return False
        repo_root = REPO_PRETRAINED_MODELS_DIR.resolve()
        resolved = entry.resolve()
    except OSError:
        return False
    return resolved != repo_root and resolved.is_relative_to(repo_root)


def _sync_pretrained_model_links(global_dir: Path) -> None:
    """Link repo pretrained model directories into ``global_dir`` safely."""
    for entry in sorted(REPO_PRETRAINED_MODELS_DIR.iterdir()):
        if (
            is_link_or_junction(entry)
            or not entry.is_dir()
            or entry.name.startswith('.')
            or not (entry / 'config.yml').is_file()
        ):
            continue
        try:
            safe_name = validate_safe_path_segment(entry.name, label='model')
        except ValueError as exc:
            logger.debug(
                'Skipping unsafe pretrained model dir %s: %s', entry, exc
            )
            continue
        link = global_dir / safe_name
        if is_link_or_junction(link):
            if _is_within_pretrained_models(link):
                continue
            try:
                link.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug(
                    'Failed to remove dangling/escaping model link %s: %s',
                    link,
                    exc,
                )
                continue
        elif link.exists():
            logger.warning('Skipping link %s: non-symlink exists', link)
            continue
        try:
            link.symlink_to(entry.resolve(), target_is_directory=True)
        except OSError as exc:
            logger.debug(
                'Failed to symlink pretrained model %s -> %s: %s',
                link,
                entry,
                exc,
            )


def _write_and_swap_zarr(
    ds_filtered: xr.Dataset,
    z_path: Path,
    *,
    p_dir: Path,
    existing_chunks: Mapping[str, int],
    zarr_format: int,
) -> None:
    """Write ``ds_filtered`` to a UUID staging store and swap atomically."""
    tmp_z = z_path.with_name(
        f'.{z_path.name}.tmp_prune.{uuid.uuid4().hex[:12]}'
    )
    for var in list(ds_filtered.variables.values()):
        var.encoding.clear()
    chunks = _compute_prune_chunks(ds_filtered, existing_chunks)
    if chunks:
        ds_filtered = ds_filtered.chunk(chunks)
    try:
        ds_filtered.to_zarr(
            tmp_z,
            mode='w',
            zarr_format=zarr_format,
            consolidated=(zarr_format == _ZARR_FORMAT_V2),
        )
        atomic_swap_zarr_dir(
            tmp_z,
            z_path,
            on_swapped=lambda: invalidate_zarr_inspect_cache(z_path),
        )
    except _ZARR_IO_ERRORS as exc:
        logger.warning('Failed to prune Zarr store %s: %s', z_path, exc)
    finally:
        if is_link_or_junction(tmp_z) or tmp_z.exists():
            _safe_rmtree(tmp_z, root=p_dir)


def _populate_zarr_ds_meta(
    ds: xr.Dataset, zarr_path: Path, meta: dict[str, Any]
) -> None:
    """Populate dataset dimensions, coords, and attributes onto ``meta``."""
    meta['dimensions'] = {str(k): int(v) for k, v in ds.sizes.items()}
    b_key = next((k for k in _BASIN_COORD_KEYS if k in ds.coords), None)
    if b_key is not None:
        meta['basins'] = list(
            dict.fromkeys(decode_coord(b) for b in ds.coords[b_key].to_numpy())
        )
    meta['total_basins'] = len(meta['basins'])
    n_steps, start_date, end_date = _extract_time_meta(ds)
    meta.update(n_timesteps=n_steps, start_date=start_date, end_date=end_date)
    if 'lead_time' in ds.sizes:
        meta['lead_time_days'] = int(ds.sizes['lead_time'])
    all_vars = sorted(str(v) for v in ds.data_vars)
    static_vars = [
        v
        for v in all_vars
        if v.startswith('static_')
        or v in ('basin_area', 'area_km2', 'latitude', 'longitude')
    ]
    attrs = dict(ds.attrs or {})
    meta.update(
        all_variables=all_vars,
        dynamic_variables=[v for v in all_vars if v not in static_vars],
        static_variables=static_vars,
        title=attrs.get('title'),
        source_dataset=(
            attrs.get('source_dataset')
            or attrs.get('models')
            or attrs.get('source_platform')
            or (
                zarr_path.parent.name
                if zarr_path.parent.name in DYNAMICS_PRODUCTS
                else None
            )
        ),
        temporal_resolution=attrs.get('temporal_resolution', '1D'),
        issue_date=(
            attrs.get('issue_date')
            or attrs.get('initialization_time')
            or start_date
        ),
    )


def _read_model_meta_file(model_dir: Path) -> dict[str, Any]:
    """Read optional ``model_meta.json`` from ``model_dir``."""
    loaded = _read_optional_json(
        model_dir.resolve() / 'model_meta.json', 'model metadata'
    )
    return loaded if isinstance(loaded, dict) else {}


def _find_checkpoint_names(model_dir: Path) -> list[str]:
    """Return sorted non-symlink ``*.pt`` checkpoint filenames."""
    resolved = model_dir.resolve()
    if not resolved.is_dir():
        return []
    checkpoints: list[str] = []
    for root, dirnames, filenames in os.walk(resolved, followlinks=False):
        dirpath = Path(root)
        dirnames[:] = [
            d for d in dirnames if not is_link_or_junction(dirpath / d)
        ]
        for fname in filenames:
            if fname.endswith('.pt'):
                fpath = dirpath / fname
                if not is_link_or_junction(fpath) and fpath.is_file():
                    checkpoints.append(fname)
    return sorted(checkpoints)


def _is_populated_model_dir(model_dir: Path) -> bool:
    """Return True if ``model_dir`` holds model weights, config, or meta."""
    if (
        not model_dir.is_dir()
        or model_dir.name.startswith('.')
        or model_dir.name.lower() in _RESERVED_MODEL_SUBDIRS
    ):
        return False
    resolved = model_dir.resolve()
    cfg = resolved / 'config.yml'
    meta = resolved / 'model_meta.json'
    return (
        (not is_link_or_junction(cfg) and cfg.is_file())
        or (not is_link_or_junction(meta) and meta.is_file())
        or bool(_find_checkpoint_names(resolved))
    )


def _inspect_model_dir_summary(
    model_dir: Path,
    base_dir: Path,
    *,
    is_global: bool = False,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a user or global model directory and return summary info."""
    meta_map = _read_model_meta_file(model_dir) if meta is None else meta
    slug, model_id = _model_identity(model_dir, meta_map, is_global=is_global)
    meta_name = str(meta_map.get('name') or '').strip()
    meta_label = str(meta_map.get('label') or '').strip()
    resolved = model_dir.resolve()
    cfg = resolved / 'config.yml'
    return {
        'model_id': model_id,
        'run_id': slug,
        'name': meta_name or slug,
        'label': meta_label
        or meta_name
        or (slug if is_global else f'User Model: {slug}'),
        'rel_path': (
            str(model_dir.relative_to(base_dir))
            if model_dir.is_relative_to(base_dir)
            else slug
        ),
        'path': str(model_dir),
        'size_mb': round(walk_dir_bytes(resolved) / (1024.0 * 1024.0), 3),
        'checkpoints': _find_checkpoint_names(resolved),
        'has_config': not is_link_or_junction(cfg) and cfg.is_file(),
        'is_user_model': not is_global,
        'is_global_model': is_global,
        'source_basin_id': meta_map.get('source_basin_id'),
        'source_model_id': meta_map.get('source_model_id'),
        'source_epoch': meta_map.get('source_epoch'),
        'saved_at': meta_map.get('saved_at'),
    }


def _compute_store_totals(
    p_dir: Path,
    stores: Mapping[str, Sequence[Mapping[str, Any]]],
    seen_zarrs: AbstractSet[str],
    active_set: AbstractSet[str],
) -> tuple[dict[str, int], int]:
    """Compute per-category active basin counts and total profile byte size."""
    b_counts: dict[str, int] = {}
    total_bytes = walk_dir_bytes(p_dir, skip_dirs=seen_zarrs)
    for kind, slist in stores.items():
        matched: set[str] = set()
        for st in slist:
            total_bytes += int(st.get('size_bytes', 0))
            matched.update(b for b in st.get('basins', ()) if b in active_set)
        b_counts[kind] = len(matched)
    return b_counts, total_bytes


class ProfileManager:
    """Manage local user profiles, watershed state, and directory sandboxing.

    Each profile owns an isolated directory under ``profiles_dir`` provisioned
    with both legacy folders (``polygons/``, ``attributes/``, ``historical/``,
    ``forecast/``, ``archives/``) and the 13-category v2 storage tree.

    Directory aliases & model fallback:
        * ``get_archives_dir()`` aliases ``historical/`` (legacy historical
          archives).
        * ``get_realtime_dir()`` aliases legacy ``forecast/``; use
          ``get_realtime_dir_v2()`` for the v2 ``realtime/`` directory tree.
        * ``get_global_models_dir()`` and ``list_global_models()`` fall back to
          linking/listing bundled repository ``pretrained-models/`` when using
          the default ``PROFILES_DIR`` and ``SHARED_MODELS_DIR``.

    Warning:
        Every method accepting ``username: str | None = None`` resolves
        ``None`` against the mutable process-global ``active_username``.
        Concurrent web handlers should always pass ``username=`` explicitly.
    """

    def __init__(
        self,
        profiles_dir: Path | str | None = None,
        *,
        global_models_dir: Path | str | None = None,
    ) -> None:
        """Initialize the profile manager rooted at ``profiles_dir``."""
        raw_profiles = Path(profiles_dir or PROFILES_DIR)
        if is_dangerous_root(raw_profiles):
            raise ValueError(f'Invalid profiles_dir: {raw_profiles}')
        resolved_profiles = assert_no_symlink_components(
            raw_profiles, label='profiles_dir'
        )
        if is_dangerous_root(resolved_profiles):
            raise ValueError(f'Invalid profiles_dir: {resolved_profiles}')
        self.profiles_dir = resolved_profiles
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

        if global_models_dir is not None:
            raw_global = Path(global_models_dir)
            if is_dangerous_root(raw_global):
                raise ValueError(f'Invalid global_models_dir: {raw_global}')
            resolved_global = assert_no_symlink_components(
                raw_global, label='global_models_dir'
            )
            if is_dangerous_root(resolved_global):
                raise ValueError(
                    f'Invalid global_models_dir: {resolved_global}'
                )
            self.global_models_dir = resolved_global
        elif profiles_dir is not None and not is_dangerous_root(
            self.profiles_dir.parent
        ):
            self.global_models_dir = (
                self.profiles_dir.parent / 'shared' / 'models'
            )
        else:
            self.global_models_dir = SHARED_MODELS_DIR

        self._lock = threading.RLock()
        self._active_username: str = 'guest'

    @property
    def active_username(self) -> str:
        """Currently active profile username."""
        with self._lock:
            return self._active_username

    def _resolve_username(self, username: str | None) -> str:
        """Resolve an optional username against the active profile."""
        if username is None or username == '':
            return self._active_username
        return _sanitize_username(username)

    def _sub(
        self, username: str | None, rel_path: str, *, create: bool = True
    ) -> Path:
        """Return a validated profile subdirectory, optionally creating it."""
        with self._lock:
            return _ensure_safe_subdir(
                self.get_profile_dir(username, create=create),
                rel_path,
                create=create,
            )

    def _product_dir(
        self,
        username: str | None,
        rel_root: str,
        product: str,
        *,
        create: bool = True,
    ) -> Path:
        """Return a validated per-product directory under ``rel_root``."""
        prod_dir = _safe_child(
            self._sub(username, rel_root, create=create),
            _normalize_product(product),
            label='product',
        )
        if create:
            prod_dir.mkdir(parents=True, exist_ok=True)
        return prod_dir

    def clear_guest_data(self) -> None:
        """Erase everything stored for guest and recreate an empty workspace."""
        with self._lock:
            guest_dir = _safe_child(
                self.profiles_dir, 'guest', label='username'
            )
            _safe_rmtree(guest_dir, root=self.profiles_dir)
            invalidate_zarr_inspect_cache(guest_dir)
            self.get_profile_dir('guest')
            self.save_watersheds([], username='guest')

    def account_exists(self, username: str | None) -> bool:
        """Return True for guest or any created non-symlink user account."""
        with self._lock:
            user = _sanitize_username(username)
            if user == 'guest':
                return True
            p_dir = self.profiles_dir / user
            meta = p_dir / 'profile.json'
            return (
                not is_link_or_junction(p_dir)
                and p_dir.is_dir()
                and not is_link_or_junction(meta)
                and meta.is_file()
            )

    def create_account(
        self,
        username: str,
        email: str | None = None,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a new user account and make it the active profile."""
        if not isinstance(username, str) or not username.strip():
            raise ValueError('Please enter a username.')
        if username.strip().lower() == 'guest':
            raise ValueError(
                "'guest' is reserved for the temporary guest session."
            )
        clean_user = _sanitize_username(username)
        if clean_user == 'guest' or not re.search(r'[a-z0-9]', clean_user):
            raise ValueError(
                'Please choose a username containing letters or numbers.'
            )
        with self._lock:
            if self.account_exists(clean_user):
                raise FileExistsError(
                    f"An account named '{clean_user}' already exists."
                    ' Log in instead.'
                )
            info = self.login_profile(
                clean_user, email=email, display_name=display_name
            )
        logger.info("Created account '%s'", clean_user)
        return info

    def delete_account(self, username: str) -> str:
        """Permanently delete a user account and all of its stored files."""
        if not isinstance(username, str) or not username.strip():
            raise ValueError('Please choose an account to remove.')
        clean_user = _sanitize_username(username)
        if clean_user == 'guest':
            raise ValueError("The guest session can't be removed.")
        with self._lock:
            if not self.account_exists(clean_user):
                raise LookupError(f"No account named '{clean_user}'.")
            account_dir = _safe_child(
                self.profiles_dir, clean_user, label='username'
            )
            _safe_rmtree(account_dir, root=self.profiles_dir)
            invalidate_zarr_inspect_cache(account_dir)
            if self.account_exists(clean_user):
                raise OSError(f"Couldn't delete {account_dir}.")
            if self._active_username == clean_user:
                self._active_username = 'guest'
        logger.info("Deleted account '%s'", clean_user)
        return clean_user

    def get_profile_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the filesystem directory for a profile (optionally create)."""
        with self._lock:
            user = self._resolve_username(username)
            p_dir = _safe_child(self.profiles_dir, user, label='username')
            if create:
                p_dir.mkdir(parents=True, exist_ok=True)
                for rel in _PROFILE_SUBDIRS:
                    _ensure_safe_subdir(p_dir, rel)
            return p_dir

    # --- Legacy & 13-Category Directory Accessors ---

    def get_polygons_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the polygons directory for a profile."""
        return self._sub(username, 'polygons', create=create)

    def get_attributes_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the attributes directory for a profile."""
        return self._sub(username, 'attributes', create=create)

    def get_historical_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the historical weather directory for a profile."""
        return self._sub(username, 'historical', create=create)

    def get_forecast_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the forecast weather directory for a profile."""
        return self._sub(username, 'forecast', create=create)

    get_realtime_dir = get_forecast_dir
    get_archives_dir = get_historical_dir

    def get_catchments_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the catchments directory for a profile."""
        return self._sub(username, 'catchments', create=create)

    def get_catchment_shapes_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return ``catchments/shapes`` for per-basin GeoJSONs."""
        return self._sub(username, 'catchments/shapes', create=create)

    def get_zonal_weights_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return ``catchments/zonal_weights``."""
        return self._sub(username, 'catchments/zonal_weights', create=create)

    def get_basin_lists_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return ``catchments/basin_lists`` for basin split lists."""
        return self._sub(username, 'catchments/basin_lists', create=create)

    def get_statics_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the statics directory for Caravan static attributes."""
        return self._sub(username, 'statics', create=create)

    def get_caravan_attributes_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return ``statics/caravan_csv``."""
        return self._sub(username, 'statics/caravan_csv', create=create)

    def get_statics_zarr_path(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the consolidated static attributes Zarr store path."""
        return (
            self.get_statics_dir(username, create=create) / ATTRIBUTES_ZARR_NAME
        )

    def get_dynamics_dir(
        self,
        username: str | None = None,
        product: str | None = None,
        *,
        create: bool = True,
    ) -> Path:
        """Return the historical dynamics directory, optionally by product."""
        if product is None:
            return self._sub(username, 'dynamics', create=create)
        return self._product_dir(username, 'dynamics', product, create=create)

    def get_dynamics_zarr_path(
        self,
        username: str | None = None,
        product: str = 'ERA5_LAND',
        *,
        create: bool = True,
    ) -> Path:
        """Return the historical dynamics Zarr path for a product."""
        return (
            self._product_dir(username, 'dynamics', product, create=create)
            / TIMESERIES_ZARR_NAME
        )

    def get_realtime_dir_v2(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the 13-category v2 ``realtime/`` directory tree."""
        return self._sub(username, 'realtime', create=create)

    def get_realtime_dynamics_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return ``realtime/dynamics``."""
        return self._sub(username, 'realtime/dynamics', create=create)

    def get_realtime_dynamics_zarr_path(
        self,
        username: str | None = None,
        product: str = 'HRES',
        *,
        create: bool = True,
    ) -> Path:
        """Return the real-time operational dynamics Zarr path for a product."""
        return (
            self._product_dir(
                username, 'realtime/dynamics', product, create=create
            )
            / TIMESERIES_ZARR_NAME
        )

    def get_targets_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the targets directory for historical streamflow data."""
        return self._sub(username, 'targets', create=create)

    def get_targets_zarr_path(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the historical target streamflow Zarr store path."""
        return (
            self.get_targets_dir(username, create=create) / STREAMFLOW_ZARR_NAME
        )

    def get_return_periods_path(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the return period flood thresholds JSON path."""
        return (
            self.get_targets_dir(username, create=create)
            / 'return_periods.json'
        )

    def get_assimilation_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the assimilation directory for real-time DA states."""
        return self._sub(username, 'assimilation', create=create)

    def get_assimilation_zarr_path(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the real-time assimilation streamflow Zarr store path."""
        return (
            self.get_assimilation_dir(username, create=create)
            / STREAMFLOW_REALTIME_ZARR_NAME
        )

    def get_da_states_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return ``assimilation/da_states``."""
        return self._sub(username, 'assimilation/da_states', create=create)

    def get_models_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the user's models directory in their account."""
        return self._sub(username, 'models', create=create)

    get_user_models_dir = get_models_dir

    def get_user_model_dir(
        self,
        model_slug: str,
        username: str | None = None,
        *,
        create: bool = True,
    ) -> Path:
        """Return the individual model directory inside a user's account."""
        if (
            not isinstance(model_slug, str)
            or not model_slug
            or model_slug != model_slug.strip()
            or any(tok in model_slug for tok in ('/', '\\', '..', '\x00'))
            or model_slug.startswith('.')
            or model_slug.endswith('.')
        ):
            raise ValueError(f'Invalid user model identifier: {model_slug!r}')
        clean = re.sub(r'[^a-zA-Z0-9._-]+', '_', model_slug).strip('._-')
        if not clean or clean.lower() in _RESERVED_MODEL_SUBDIRS:
            raise ValueError(f'Invalid user model identifier: {model_slug!r}')
        return _safe_child(
            self.get_models_dir(username, create=create),
            clean,
            label='model_slug',
        )

    def _uses_repo_pretrained_models(self, gdir: Path) -> bool:
        """Return True when default global models include repo models."""
        return (
            self.profiles_dir.resolve() == PROFILES_DIR.resolve()
            and gdir.resolve() == SHARED_MODELS_DIR.resolve()
            and REPO_PRETRAINED_MODELS_DIR.is_dir()
        )

    def get_global_models_dir(self, *, create: bool = True) -> Path:
        """Return the shared global models directory available to all users.

        When rooted at the default ``PROFILES_DIR`` and ``SHARED_MODELS_DIR``,
        bundled repository ``pretrained-models/`` entries are symlinked in.
        """
        with self._lock:
            gdir = self.global_models_dir
            if is_link_or_junction(gdir) or is_dangerous_root(gdir):
                raise ValueError(f'Invalid global models dir: {gdir}')
            if create:
                gdir.mkdir(parents=True, exist_ok=True)
                if self._uses_repo_pretrained_models(gdir):
                    _sync_pretrained_model_links(gdir)
            return gdir

    def get_hot_start_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return ``models/hot_start`` for LSTM states."""
        return self._sub(username, 'models/hot_start', create=create)

    get_model_states_dir = get_hot_start_dir

    def get_model_runs_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return ``models/runs`` for OpenHydroNet run folders."""
        return self._sub(username, 'models/runs', create=create)

    def get_forecasts_dir(
        self,
        username: str | None = None,
        basin_id: str | None = None,
        *,
        create: bool = True,
    ) -> Path:
        """Return the forecasts directory, optionally scoped to ``basin_id``."""
        base = self._sub(username, 'forecasts', create=create)
        if basin_id is None:
            return base
        b_dir = _safe_child(base, str(basin_id).strip(), label='basin_id')
        hist_dir = _safe_child(
            b_dir, 'history', label='history', validate=False
        )
        if create:
            hist_dir.mkdir(parents=True, exist_ok=True)
        return b_dir

    def get_jobs_dir(
        self, username: str | None = None, *, create: bool = True
    ) -> Path:
        """Return the jobs directory for persistent background job states."""
        return self._sub(username, 'jobs', create=create)

    # --- Profile Lifecycle & Watershed Persistence ---

    def get_profile_info(self, username: str | None = None) -> dict[str, Any]:
        """Read profile metadata from ``profile.json`` or return defaults."""
        with self._lock:
            user = self._resolve_username(username)
            meta_file = self.get_profile_dir(user) / 'profile.json'
            data = _read_optional_json(meta_file, 'profile metadata')
            if isinstance(data, dict):
                data.update(username=user, is_guest=(user == 'guest'))
                if user == 'guest':
                    data.update(display_name='Guest User', email='')
                return data

            now = datetime.now(UTC).isoformat()
            return {
                'username': user,
                'display_name': (
                    'Guest User' if user == 'guest' else user.title()
                ),
                'email': '',
                'created_at': now,
                'last_login': now,
                'is_guest': user == 'guest',
                'settings': {
                    'default_weather_source': 'cpc',
                    'default_hydro_dataset': 'hydroatlas',
                },
            }

    def login_profile(
        self,
        username: str,
        email: str | None = None,
        display_name: str | None = None,
        settings: Mapping[str, Any] | None = None,
        *,
        create_if_missing: bool = True,
    ) -> dict[str, Any]:
        """Log in to a user profile and set it as active."""
        clean_user = _sanitize_username(username)
        clean_email = _validate_optional_str(email, 'email')
        clean_display = _validate_optional_str(display_name, 'display_name')
        with self._lock:
            if not create_if_missing and not self.account_exists(clean_user):
                raise LookupError(f"No account named '{clean_user}'.")
            p_dir = self.get_profile_dir(clean_user)
            info = self.get_profile_info(clean_user)
            info.update(
                last_login=datetime.now(UTC).isoformat(),
                is_guest=(clean_user == 'guest'),
            )
            if clean_user == 'guest':
                info.update(display_name='Guest User', email='')
            else:
                if clean_email:
                    info['email'] = clean_email.strip()
                if clean_display:
                    info['display_name'] = clean_display.strip()
            if settings is not None:
                _merge_settings(info, settings)
            atomic_write_json(p_dir / 'profile.json', info)
            self._active_username = clean_user
        logger.info("Active profile set to '%s'", clean_user)
        return info

    def logout_profile(self) -> dict[str, Any]:
        """Switch back to the guest session."""
        with self._lock:
            self._active_username = 'guest'
            return self.get_profile_info('guest')

    def list_profiles(self) -> list[dict[str, Any]]:
        """List the guest session plus every valid user account locally."""
        with self._lock:
            if not self.profiles_dir.exists():
                return []
            self.get_profile_dir('guest')
            profiles: list[dict[str, Any]] = []
            for entry in self.profiles_dir.iterdir():
                if is_link_or_junction(entry) or not entry.is_dir():
                    continue
                try:
                    if _sanitize_username(entry.name) != entry.name:
                        continue
                except ValueError:
                    continue
                meta = entry / 'profile.json'
                if entry.name != 'guest' and (
                    is_link_or_junction(meta) or not meta.is_file()
                ):
                    continue
                try:
                    info = self.get_profile_info(entry.name)
                    watersheds = self.load_watersheds(entry.name)
                    archives_count = _count_profile_archives(entry)
                except (OSError, ValueError) as exc:
                    logger.warning(
                        'Skipping unreadable profile %s: %s', entry, exc
                    )
                    continue
                info.update(
                    watersheds_count=len(watersheds),
                    archives_count=archives_count,
                    is_active=(entry.name == self._active_username),
                )
                profiles.append(info)
            profiles.sort(key=lambda x: x.get('last_login', ''), reverse=True)
            return profiles

    def load_watersheds(
        self, username: str | None = None, *, create: bool = True
    ) -> list[dict[str, Any]]:
        """Load saved GeoJSON watershed features for a profile."""
        with self._lock:
            user = self._resolve_username(username)
            p_dir = self.get_profile_dir(user, create=create)
            if not create and not p_dir.is_dir():
                return []
            ws_file = (
                self.get_polygons_dir(user, create=create) / 'watersheds.json'
            )
            root_ws = p_dir / 'watersheds.json'
            if create and not is_link_or_junction(root_ws) and root_ws.exists():
                if not ws_file.exists() and not is_link_or_junction(ws_file):
                    root_ws.replace(ws_file)
                else:
                    root_ws.unlink(missing_ok=True)
            catchments_ws = (
                self.get_catchments_dir(user, create=create)
                / 'watersheds.geojson'
            )
            candidates = (
                (ws_file, catchments_ws)
                if create
                else (ws_file, root_ws, catchments_ws)
            )
            for cand in candidates:
                data = _read_optional_json(cand, 'watershed file')
                if isinstance(data, (dict, list)):
                    normalized = _normalize_loaded_features(data)
                    if normalized is not None:
                        return normalized
            return []

    def _write_catchment_artifacts(
        self,
        user: str,
        deduped: Sequence[dict[str, Any]],
        basin_ids: Sequence[str],
        *,
        envelope: Mapping[str, Any],
        prune: bool,
    ) -> list[str]:
        """Write ``catchments/`` shapes/splits and optionally prune basins."""
        shapes_dir = self.get_catchment_shapes_dir(user)
        lists_dir = self.get_basin_lists_dir(user)
        atomic_write_json(
            self.get_catchments_dir(user) / 'watersheds.geojson',
            envelope,
        )
        expected: set[str] = set()
        for feat, bid in zip(deduped, basin_ids, strict=True):
            raw_props = feat.get('properties')
            props = dict(raw_props) if isinstance(raw_props, dict) else {}
            for k in ('id', 'basin_id', 'catchment_id'):
                props.setdefault(k, bid)
            sfile = _safe_child(
                shapes_dir,
                f'{bid}.geojson',
                label='basin_id',
                validate=False,
            )
            expected.add(sfile.name)
            atomic_write_json(
                sfile,
                {
                    **feat,
                    'type': 'Feature',
                    'id': bid,
                    'properties': props,
                    'geometry': feat.get('geometry'),
                },
            )
        for existing in shapes_dir.glob('*.geojson'):
            if (
                not is_link_or_junction(existing)
                and existing.name not in expected
            ):
                existing.unlink(missing_ok=True)
        train_ids, val_ids, test_ids = _partition_basin_ids(basin_ids)
        for name, ids in (
            ('all_basins.txt', basin_ids),
            ('basins.txt', basin_ids),
            ('train_basins.txt', train_ids),
            ('val_basins.txt', val_ids),
            ('test_basins.txt', test_ids),
        ):
            atomic_write_text(
                lists_dir / name, ('\n'.join(ids) + '\n') if ids else ''
            )
        if prune:
            self.prune_basin_data(username=user, keep_basin_ids=set(basin_ids))
        return list(basin_ids)

    def sync_catchment_artifacts(
        self,
        features: Sequence[dict[str, Any]],
        username: str | None = None,
        *,
        prune: bool = True,
    ) -> list[str]:
        """Synchronize ``catchments/`` GeoJSONs and disjoint basin splits.

        Warning:
            When ``prune=True`` (the default), any previously stored basin
            omitted from ``features`` has its Zarr, CSV, JSON, and auxiliary
            artifact data permanently removed/pruned from disk. Pass
            ``prune=False`` to update GeoJSON/split files without pruning.
        """
        with self._lock:
            user = self._resolve_username(username)
            deduped, basin_ids = _deduplicate_features(
                features, validate_ids=True
            )
            envelope = _build_feature_collection(deduped)
            return self._write_catchment_artifacts(
                user, deduped, basin_ids, envelope=envelope, prune=prune
            )

    # --- Basin Data Pruning ---

    def _prune_attribute_files(
        self, user: str, keep_basin_ids: AbstractSet[str]
    ) -> None:
        """Prune JSON and CSV static attribute files for ``user``."""
        for attr_base in (
            self.get_attributes_dir(user),
            self.get_statics_dir(user),
        ):
            if is_link_or_junction(attr_base) or not attr_base.exists():
                continue
            for jf in list(attr_base.rglob('*.json')):
                if not any(
                    p.endswith('.zarr') for p in jf.relative_to(attr_base).parts
                ):
                    _prune_json_file(jf, keep_basin_ids)
            for cf in list(attr_base.rglob('*.csv')):
                _prune_csv_file(
                    cf,
                    keep_basin_ids,
                    id_candidates=_ATTR_ID_COLS,
                    fallback_first_col=True,
                )

    def _prune_basin_files(
        self, user: str, keep_basin_ids: AbstractSet[str]
    ) -> None:
        """Prune per-basin auxiliary files and forecast subdirectories."""
        for aux_dir in (
            self.get_zonal_weights_dir(user),
            self.get_da_states_dir(user),
            self.get_hot_start_dir(user),
        ):
            if is_link_or_junction(aux_dir) or not aux_dir.exists():
                continue
            for item in list(aux_dir.rglob('*')):
                if (
                    not is_link_or_junction(item)
                    and item.is_file()
                    and (
                        not keep_basin_ids
                        or not _filename_matches_any_basin(
                            item.name, keep_basin_ids
                        )
                    )
                ):
                    item.unlink(missing_ok=True)
        fc_dir = self.get_forecasts_dir(user)
        if not is_link_or_junction(fc_dir) and fc_dir.exists():
            for sub in list(fc_dir.iterdir()):
                if (
                    not is_link_or_junction(sub)
                    and sub.is_dir()
                    and not sub.name.endswith('.zarr')
                    and sub.name not in keep_basin_ids
                ):
                    _safe_rmtree(sub, root=fc_dir)

    def _prune_upload_csvs(
        self, user: str, keep_basin_ids: AbstractSet[str]
    ) -> None:
        """Prune uploaded target and assimilation CSVs for ``user``."""
        for up_dir in (
            self.get_targets_dir(user) / 'uploads',
            self.get_assimilation_dir(user) / 'uploads',
        ):
            if is_link_or_junction(up_dir) or not up_dir.exists():
                continue
            for uf in list(up_dir.glob('*.csv')):
                _prune_csv_file(
                    uf,
                    keep_basin_ids,
                    id_candidates=_BASIN_COORD_KEYS,
                    fallback_first_col=False,
                    fallback_filename=True,
                )

    def _prune_zarr_store(
        self, z_path: Path, p_dir: Path, keep_basin_ids: AbstractSet[str]
    ) -> None:
        """Prune removed basins from one Zarr store preserving format/chunks."""
        if is_link_or_junction(z_path):
            return
        with zarr_path_lock(z_path):
            if not keep_basin_ids:
                _safe_rmtree(z_path, root=p_dir)
                return
            exists, fmt, open_consolidated = probe_local_zarr(z_path)
            if not exists:
                return
            try:
                with xr.open_zarr(
                    z_path,
                    consolidated=open_consolidated,
                    decode_timedelta=False,
                ) as ds:
                    b_key = next(
                        (
                            k
                            for k in _BASIN_COORD_KEYS
                            if k in ds.coords and ds.coords[k].ndim == 1
                        ),
                        None,
                    )
                    if b_key is None:
                        return
                    b_dim = ds.coords[b_key].dims[0]
                    basins = [
                        decode_coord(b) for b in ds.coords[b_key].to_numpy()
                    ]
                    mask = np.array([b in keep_basin_ids for b in basins], bool)
                    if mask.all():
                        return
                    existing_chunks = _extract_existing_chunks(ds)
                    ds_filtered = (
                        ds.isel({b_dim: mask}).load() if mask.any() else None
                    )
            except _ZARR_IO_ERRORS as exc:
                logger.warning('Failed to read Zarr store %s: %s', z_path, exc)
                return
            if ds_filtered is None:
                _safe_rmtree(z_path, root=p_dir)
            else:
                _write_and_swap_zarr(
                    ds_filtered,
                    z_path,
                    p_dir=p_dir,
                    existing_chunks=existing_chunks,
                    zarr_format=fmt or _ZARR_FORMAT_V2,
                )

    def prune_basin_data(
        self,
        username: str | None = None,
        keep_basin_ids: AbstractSet[str] | None = None,
    ) -> None:
        """Remove downstream data for basins no longer in ``keep_basin_ids``."""
        with self._lock:
            user = self._resolve_username(username)
            p_dir = self.get_profile_dir(user)
            if keep_basin_ids is None:
                keep_basin_ids = {
                    _extract_basin_id(f, idx)
                    for idx, f in enumerate(self.load_watersheds(user))
                    if isinstance(f, dict)
                }
            self._prune_attribute_files(user, keep_basin_ids)
            _prune_json_file(
                self.get_return_periods_path(user),
                keep_basin_ids,
                is_return_periods=True,
            )
            self._prune_basin_files(user, keep_basin_ids)
            self._prune_upload_csvs(user, keep_basin_ids)
            seen_z: set[str] = set()
            for z_root in (
                self.get_historical_dir(user),
                self.get_dynamics_dir(user),
                self.get_realtime_dir_v2(user),
                self.get_forecast_dir(user),
                self.get_forecasts_dir(user),
                self.get_targets_dir(user),
                self.get_assimilation_dir(user),
                self.get_statics_dir(user),
                p_dir / 'archives',
            ):
                for z_path in list(find_zarr_dirs(z_root)):
                    if str(z_path) not in seen_z:
                        seen_z.add(str(z_path))
                        self._prune_zarr_store(z_path, p_dir, keep_basin_ids)
            invalidate_zarr_inspect_cache(p_dir)

    def save_watersheds(
        self,
        features: Sequence[dict[str, Any]],
        username: str | None = None,
        *,
        prune: bool = True,
    ) -> bool:
        """Persist GeoJSON watershed features and sync catchment artifacts.

        Warning:
            When ``prune=True`` (the default), any previously stored basin
            omitted from ``features`` has its Zarr, CSV, JSON, and auxiliary
            artifact data permanently removed/pruned from disk. Pass
            ``prune=False`` for metadata-only updates (such as renames).
        """
        with self._lock:
            user = self._resolve_username(username)
            deduped, basin_ids = _deduplicate_features(
                features, validate_ids=True
            )
            envelope = _build_feature_collection(deduped)
            root_ws = self.get_profile_dir(user) / 'watersheds.json'
            if not is_link_or_junction(root_ws) and root_ws.exists():
                root_ws.unlink(missing_ok=True)
            atomic_write_json(
                self.get_polygons_dir(user) / 'watersheds.json', envelope
            )
            self._write_catchment_artifacts(
                user, deduped, basin_ids, envelope=envelope, prune=prune
            )
            return True

    def rename_watershed(
        self, catchment_id: str, new_name: str, username: str | None = None
    ) -> dict[str, Any]:
        """Rename a delineated watershed in memory and on disk."""
        if not isinstance(catchment_id, str) or not catchment_id.strip():
            raise ValueError('catchment_id must be a non-empty string')
        if not is_valid_watershed_name(new_name):
            raise ValueError(
                'new_name must be a 1-120 character printable string'
            )
        clean_id, clean_name = catchment_id.strip(), new_name.strip()
        with self._lock:
            user = self._resolve_username(username)
            features = self.load_watersheds(username=user)
            for idx, feat in enumerate(features):
                if not isinstance(feat, dict):
                    continue
                raw_props = feat.get('properties')
                props = raw_props if isinstance(raw_props, dict) else {}
                raw_id = str(props.get('catchment_id') or feat.get('id') or '')
                if clean_id in {_extract_basin_id(feat, idx), raw_id}:
                    if not isinstance(raw_props, dict):
                        feat['properties'] = {}
                    feat['properties']['name'] = clean_name
                    self.save_watersheds(features, username=user, prune=False)
                    return feat
        raise KeyError(f'Watershed not found: {clean_id}')

    def save_settings(
        self, settings: Mapping[str, Any], username: str | None = None
    ) -> dict[str, Any]:
        """Update user preferences and settings for a profile."""
        with self._lock:
            user = self._resolve_username(username)
            info = self.get_profile_info(user)
            _merge_settings(info, settings)
            atomic_write_json(self.get_profile_dir(user) / 'profile.json', info)
            return info

    # --- Zarr Inspection & Account Inventory ---

    @staticmethod
    def _lookup_zarr_inspect_cache(
        cache_sig: tuple[str, int, int, int],
        zarr_path: Path,
        rel_path: str,
        default_category: str,
    ) -> dict[str, Any] | None:
        """Return a copied cached entry when ``cache_sig`` matches."""
        if cache_sig[1] <= 0:
            return None
        with _ZARR_INSPECT_LOCK:
            entry = _ZARR_INSPECT_CACHE.get(cache_sig[0])
            if entry is not None and entry[0] == cache_sig:
                return {
                    **copy.deepcopy(entry[1]),
                    'rel_path': rel_path,
                    'path': str(zarr_path),
                    'category': default_category,
                }
        return None

    def inspect_zarr_store(
        self,
        zarr_path: Path,
        profile_dir: Path,
        default_category: str = 'historical',
    ) -> dict[str, Any]:
        """Inspect a Zarr store on disk and return metadata."""
        rel_path = (
            str(zarr_path.relative_to(profile_dir))
            if zarr_path.is_relative_to(profile_dir)
            else zarr_path.name
        )
        cache_sig = zarr_cache_signature(zarr_path)
        cached = self._lookup_zarr_inspect_cache(
            cache_sig, zarr_path, rel_path, default_category
        )
        if cached is not None:
            return cached

        with zarr_path_lock(zarr_path):
            cache_sig = zarr_cache_signature(zarr_path)
            cached = self._lookup_zarr_inspect_cache(
                cache_sig, zarr_path, rel_path, default_category
            )
            if cached is not None:
                return cached
            mtime_iso = ''
            with contextlib.suppress(OSError):
                if not is_link_or_junction(zarr_path) and zarr_path.exists():
                    mtime_iso = datetime.fromtimestamp(
                        zarr_path.stat().st_mtime, tz=UTC
                    ).isoformat()
            meta = _empty_zarr_meta(
                zarr_path,
                rel_path,
                default_category,
                walk_dir_bytes(zarr_path),
                mtime_iso,
            )
            exists, _, open_consolidated = probe_local_zarr(zarr_path)
            if not exists:
                return meta
            try:
                with xr.open_zarr(
                    zarr_path,
                    consolidated=open_consolidated,
                    decode_timedelta=False,
                ) as ds:
                    _populate_zarr_ds_meta(ds, zarr_path, meta)
            except _ZARR_IO_ERRORS as exc:
                logger.warning(
                    'Failed to inspect Zarr store %s: %s', zarr_path, exc
                )
                return meta

            if cache_sig[1] > 0:
                with _ZARR_INSPECT_LOCK:
                    lru_set(
                        _ZARR_INSPECT_CACHE,
                        cache_sig[0],
                        (cache_sig, copy.deepcopy(meta)),
                        _MAX_ZARR_INSPECT_CACHE,
                    )
            return meta

    def _summarize_polygons(
        self, user: str, p_dir: Path
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
        """Collect catchment summaries and polygon files for ``user``."""
        features = self.load_watersheds(user)
        deduped, order = _deduplicate_features(features, validate_ids=False)
        pairs = [
            _build_catchment_entry(cid, feat)
            for feat, cid in zip(deduped, order, strict=True)
        ]
        scanned = scan_profile_files(
            (self.get_polygons_dir(user), self.get_catchments_dir(user)),
            p_dir,
            ('*.json', '*.geojson', '*.shp', '*.gpkg', '*.npz', '*.txt'),
            skip_empty_txt=True,
        )
        poly_files = [
            {**m, 'size_mb': round(sz / (1024.0 * 1024.0), 4)}
            for _, sz, m in scanned
        ]
        return [e for e, _ in pairs], poly_files, sum(a for _, a in pairs)

    def _parse_attributes_csv_preview(
        self, csv_file: Path
    ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        """Extract basin IDs, variable names, and finite highlights from CSV."""
        if is_link_or_junction(csv_file):
            return [], [], []
        try:
            df, id_col = _read_csv_preserving_ids(
                csv_file, _ATTR_ID_COLS, fallback_first_col=True
            )
        except _CSV_IO_ERRORS as exc:
            logger.warning('Failed to read attribute CSV %s: %s', csv_file, exc)
            return [], [], []
        if df.empty or id_col is None:
            return [], [], []
        attr_basins = [
            str(v).strip()
            for v in df[id_col].dropna().unique()
            if str(v).strip()
        ]
        attr_vars = [str(c) for c in df.columns if c != id_col]
        key_cols = [c for c in _HIGHLIGHT_ATTRIBUTE_COLS if c in df.columns]
        if len(key_cols) < _MIN_KEY_COLS:
            key_cols.extend(c for c in attr_vars if c not in key_cols)
        key_cols = key_cols[:_MAX_KEY_COLS]
        previews: list[dict[str, Any]] = []
        for _, row in df.head(50).iterrows():
            highlights = {
                kc: val
                for kc in key_cols
                if (val := _sanitize_preview_cell(row[kc])) is not None
            }
            previews.append(
                {
                    'basin_id': str(row[id_col]).strip(),
                    'variable_count': int(
                        row.drop(labels=[id_col]).notna().sum()
                    ),
                    'highlights': highlights,
                }
            )
        return attr_basins, attr_vars, previews

    def _summarize_attributes(self, user: str, p_dir: Path) -> dict[str, Any]:
        """Collect static attribute files, basins, variables, and previews."""
        attr_files, attr_basins, attr_vars, previews = [], [], [], []
        for af, sz, entry in scan_profile_files(
            (self.get_attributes_dir(user), self.get_statics_dir(user)),
            p_dir,
            ('*.csv', '*.json', '*.parquet', '*.nc'),
        ):
            entry['download_url'] = (
                f'/api/attributes/csv?username={user}'
                if af.suffix == '.csv'
                else None
            )
            attr_files.append(entry)
            if af.suffix == '.csv' and not previews and sz > 0:
                attr_basins, attr_vars, previews = (
                    self._parse_attributes_csv_preview(af)
                )
        statics_zarr = self.get_statics_zarr_path(user)
        if statics_zarr.exists() and not is_link_or_junction(statics_zarr):
            z_info = self.inspect_zarr_store(
                statics_zarr, p_dir, 'static_attributes'
            )
            attr_files.append(
                {
                    'filename': statics_zarr.name,
                    'rel_path': z_info['rel_path'],
                    'path': str(statics_zarr),
                    'size_kb': round(z_info['size_bytes'] / 1024.0, 2),
                    'size_mb': z_info['size_mb'],
                    'download_url': None,
                }
            )
            attr_basins.extend(
                b for b in z_info['basins'] if b not in attr_basins
            )
            if not attr_vars and z_info['all_variables']:
                attr_vars = z_info['all_variables']
        return {
            'basin_count': len(attr_basins),
            'variable_count': len(attr_vars),
            'basins': attr_basins,
            'variable_names': attr_vars,
            'basin_previews': previews,
            'files': attr_files,
        }

    def _collect_zarr_stores(
        self,
        dirs: tuple[Path, ...],
        p_dir: Path,
        category: str,
        seen_zarrs: set[str],
        *,
        exclude_forecast: bool = False,
    ) -> list[dict[str, Any]]:
        """Scan ``dirs`` for ``*.zarr`` stores and return inspected metadata."""
        stores: list[dict[str, Any]] = []
        for base_d in dirs:
            for z_item in find_zarr_dirs(base_d):
                if (exclude_forecast and 'forecast' in z_item.name) or str(
                    z_item
                ) in seen_zarrs:
                    continue
                seen_zarrs.add(str(z_item))
                stores.append(
                    self.inspect_zarr_store(
                        z_item, p_dir, default_category=category
                    )
                )
        return stores

    def list_global_models(self) -> list[dict[str, Any]]:
        """List unique global models available across all user accounts.

        Falls back to scanning repository ``pretrained-models/`` when using
        the default ``PROFILES_DIR`` and ``SHARED_MODELS_DIR``.
        """
        gdir = self.get_global_models_dir()
        roots = [gdir]
        if self._uses_repo_pretrained_models(gdir):
            roots.append(REPO_PRETRAINED_MODELS_DIR)
        seen: set[str] = set()
        models: list[dict[str, Any]] = []
        for root in roots:
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir()):
                if is_link_or_junction(entry) and (
                    root == REPO_PRETRAINED_MODELS_DIR
                    or not _is_within_pretrained_models(entry)
                ):
                    continue
                if not _is_populated_model_dir(entry):
                    continue
                info = _inspect_model_dir_summary(entry, root, is_global=True)
                keys = {
                    str(info['model_id']).strip().lower(),
                    entry.name.strip().lower(),
                }
                if not (keys & seen):
                    seen.update(keys)
                    models.append(info)
        return models

    def _iter_user_model_entries(
        self, user: str, *, create: bool = True
    ) -> list[tuple[Path, dict[str, Any]]]:
        """Return deduplicated ``(model_dir, meta)`` pairs for ``user``."""
        global_keys: set[str] = set()
        for gm in self.list_global_models():
            global_keys.add(str(gm['model_id']).strip().lower())
            global_keys.add(str(gm['run_id']).strip().lower())
        seen: set[str] = set()
        entries: list[tuple[Path, dict[str, Any]]] = []
        for root_dir in (
            self.get_models_dir(user, create=create),
            self.get_model_runs_dir(user, create=create),
        ):
            if not root_dir.is_dir():
                continue
            for c_dir in sorted(root_dir.iterdir()):
                if is_link_or_junction(c_dir) or not _is_populated_model_dir(
                    c_dir
                ):
                    continue
                meta = _read_model_meta_file(c_dir)
                slug, model_id = _model_identity(c_dir, meta, is_global=False)
                keys = {slug.strip().lower(), model_id.lower()}
                if not ((keys & global_keys) or (keys & seen)):
                    seen.update(keys)
                    entries.append((c_dir, meta))
        return entries

    def iter_user_model_dirs(
        self, username: str | None = None, *, create: bool = True
    ) -> list[Path]:
        """Return unique user model directories deduplicated by (slug, id)."""
        with self._lock:
            user = self._resolve_username(username)
            return [
                c_dir
                for c_dir, _ in self._iter_user_model_entries(
                    user, create=create
                )
            ]

    def list_user_models(
        self, username: str | None = None, *, create: bool = True
    ) -> list[dict[str, Any]]:
        """List unique tuned or trained models in ``username``'s account."""
        with self._lock:
            user = self._resolve_username(username)
            p_dir = self.get_profile_dir(user, create=create)
            return [
                _inspect_model_dir_summary(m, p_dir, is_global=False, meta=meta)
                for m, meta in self._iter_user_model_entries(
                    user, create=create
                )
            ]

    def _build_basin_coverage_matrix(
        self,
        catchments: Sequence[Mapping[str, Any]],
        attr_sum: Mapping[str, Any],
        stores_by_kind: Mapping[str, Sequence[Mapping[str, Any]]],
        rp_data: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Assemble the per-basin data coverage matrix across all categories."""
        attr_basins = set(attr_sum['basins'])
        n_attr_vars = len(attr_sum['variable_names'])
        previews = {p['basin_id']: p for p in attr_sum['basin_previews']}
        raw_rp_by_id = rp_data.get('results_by_id')
        rp_by_id = raw_rp_by_id if isinstance(raw_rp_by_id, dict) else {}
        stores_by_basin: dict[str, dict[str, list[Mapping[str, Any]]]] = {
            k: {} for k in stores_by_kind
        }
        for kind, slist in stores_by_kind.items():
            idx = stores_by_basin[kind]
            for store in slist:
                for sbid in store.get('basins', ()):
                    idx.setdefault(sbid, []).append(store)
        rows: list[dict[str, Any]] = []
        for p_info in catchments:
            bid = p_info['catchment_id']
            a_info = previews.get(bid)
            has_attr = bid in attr_basins
            matched = {
                k: idx.get(bid, ()) for k, idx in stores_by_basin.items()
            }
            ts = matched['targets']
            targ_str = (
                f'{ts[0].get("start_date")} -> {ts[0].get("end_date")}'
                f' ({ts[0].get("n_timesteps", 0)}d)'
                if ts
                else None
            )
            rows.append(
                {
                    'basin_id': bid,
                    'name': p_info['name'],
                    'area_km2': p_info['area_km2'],
                    'has_polygon': True,
                    'polygon_source': p_info['source'],
                    'dataset': p_info['dataset'],
                    'has_attributes': has_attr,
                    'attributes_count': (
                        a_info['variable_count']
                        if a_info
                        else (n_attr_vars if has_attr else 0)
                    ),
                    'has_historical_weather': bool(matched['historical']),
                    'has_historical': bool(matched['historical']),
                    'historical_weather_info': _format_store_summary(
                        matched['historical']
                    ),
                    'has_streamflow_targets': bool(ts),
                    'streamflow_targets_info': targ_str,
                    'has_return_periods': bid in rp_data or bid in rp_by_id,
                    'has_realtime_forecast': bool(matched['forecast']),
                    'realtime_forecast_info': _format_store_summary(
                        matched['forecast'], is_forecast=True
                    ),
                    'has_assimilation': bool(matched['assimilation']),
                }
            )
        return rows

    def _read_return_periods_safe(self, user: str) -> dict[str, Any]:
        """Read ``return_periods.json``, returning ``{}`` on corruption."""
        loaded = _read_optional_json(
            self.get_return_periods_path(user), 'return periods JSON'
        )
        return loaded if isinstance(loaded, dict) else {}

    def _inspect_single_zarr(
        self, path: Path, p_dir: Path, cat: str, seen: set[str]
    ) -> list[dict[str, Any]]:
        """Inspect a single Zarr store if present and not yet seen."""
        if is_link_or_junction(path) or not path.exists() or str(path) in seen:
            return []
        seen.add(str(path))
        return [self.inspect_zarr_store(path, p_dir, default_category=cat)]

    def _collect_summary_stores(
        self, user: str, p_dir: Path
    ) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
        """Collect all inspected Zarr stores grouped by storage category."""
        seen: set[str] = set()
        hist_dirs = (
            self.get_historical_dir(user),
            self.get_dynamics_dir(user),
            p_dir / 'archives',
        )
        fc_dirs = (
            self.get_forecast_dir(user),
            self.get_realtime_dir_v2(user),
        )
        return (
            {
                'historical': self._collect_zarr_stores(
                    hist_dirs,
                    p_dir,
                    'Historical Training Data',
                    seen,
                    exclude_forecast=True,
                ),
                'targets': self._inspect_single_zarr(
                    self.get_targets_zarr_path(user),
                    p_dir,
                    'Historical Streamflow Targets',
                    seen,
                ),
                'forecast': self._collect_zarr_stores(
                    fc_dirs, p_dir, 'Real-Time Weather Forecast', seen
                ),
                'assimilation': self._inspect_single_zarr(
                    self.get_assimilation_zarr_path(user),
                    p_dir,
                    'Real-Time Streamflow Assimilation',
                    seen,
                ),
            },
            seen,
        )

    def get_account_summary(
        self, username: str | None = None
    ) -> dict[str, Any]:
        """Return a read-only comprehensive inventory of all account data."""
        with self._lock:
            user = self._resolve_username(username)
            p_dir = self.get_profile_dir(user)
            profile_info = self.get_profile_info(user)
            catchments, poly_files, raw_area = self._summarize_polygons(
                user, p_dir
            )
            active_set = {c['catchment_id'] for c in catchments}
            attr_sum = self._summarize_attributes(user, p_dir)
            attr_basins = [b for b in attr_sum['basins'] if b in active_set]
            attr_sum.update(
                basins=attr_basins,
                basin_count=len(attr_basins),
                basin_previews=[
                    p
                    for p in attr_sum['basin_previews']
                    if p.get('basin_id') in active_set
                ],
            )
            stores, seen_zarrs = self._collect_summary_stores(user, p_dir)
            rp_data = self._read_return_periods_safe(user)
            uploads = _list_files_meta(
                self.get_targets_dir(user) / 'uploads', p_dir, '*.csv'
            )
            da_files = _list_files_meta(
                self.get_da_states_dir(user), p_dir, '*', recursive=True
            )
            user_models = self.list_user_models(user)
            hot_starts = _list_files_meta(
                self.get_hot_start_dir(user), p_dir, '*', recursive=True
            )
            global_models = self.list_global_models()
            b_counts, total_bytes = _compute_store_totals(
                p_dir, stores, seen_zarrs, active_set
            )
            safe_area = round(finite_float(raw_area) or 0.0, 2)
            n_poly, n_vars, n_models = (
                len(catchments),
                len(attr_sum['variable_names']),
                len(user_models),
            )
            totals: dict[str, int | float] = {
                'watersheds_count': n_poly,
                'total_area_km2': safe_area,
                'attributes_basins_count': len(attr_basins),
                'attributes_variables_count': n_vars,
                'attributes_files_count': len(attr_sum['files']),
                **{
                    f'{kind}_{metric}_count': val
                    for kind in _STORE_KINDS
                    for metric, val in (
                        ('stores', len(stores[kind])),
                        ('basins', b_counts[kind]),
                    )
                },
                'models_count': n_models,
                'global_models_count': len(global_models),
                'hot_start_count': len(hot_starts),
                'total_size_bytes': total_bytes,
                'total_size_mb': round(total_bytes / (1024.0 * 1024.0), 3),
            }
            for alias, canonical in _TOTAL_ALIASES:
                totals[alias] = totals[canonical]
            return {
                'username': user,
                'is_guest': bool(profile_info.get('is_guest', user == 'guest')),
                'profile': profile_info,
                'profile_dir': str(p_dir),
                'available_profiles': self.list_profiles(),
                'totals': totals,
                'basin_coverage': self._build_basin_coverage_matrix(
                    catchments, attr_sum, stores, rp_data
                ),
                'polygons': {
                    'count': n_poly,
                    'total_area_km2': safe_area,
                    'catchments': catchments,
                    'files': poly_files,
                },
                'attributes': attr_sum,
                'historical_training': _store_section(
                    stores['historical'], b_counts['historical']
                ),
                'streamflow_targets': _store_section(
                    stores['targets'],
                    b_counts['targets'],
                    return_periods=rp_data,
                    uploads=uploads,
                ),
                'realtime_forecasts': _store_section(
                    stores['forecast'], b_counts['forecast']
                ),
                'assimilation': _store_section(
                    stores['assimilation'],
                    b_counts['assimilation'],
                    da_states=da_files,
                ),
                'models': {
                    'count': n_models,
                    'user_models_count': n_models,
                    'global_models_count': len(global_models),
                    'user_models': user_models,
                    'global_models': global_models,
                    'runs_count': n_models,
                    'runs': user_models,
                    'hot_start_files': hot_starts,
                },
            }


_PROFILE_MANAGER_STATE: dict[str, ProfileManager | None] = {'instance': None}


def reset_profile_manager() -> None:
    """Reset the process-global ``ProfileManager`` singleton."""
    with _PROFILE_MANAGER_INIT_LOCK:
        _PROFILE_MANAGER_STATE['instance'] = None


def get_profile_manager() -> ProfileManager:
    """Return the process-global ``ProfileManager`` singleton."""
    instance = _PROFILE_MANAGER_STATE['instance']
    if instance is None:
        with _PROFILE_MANAGER_INIT_LOCK:
            instance = _PROFILE_MANAGER_STATE['instance']
            if instance is None:
                env_dir = os.environ.get(OPENHYDRONET_PROFILES_DIR_ENV)
                instance = ProfileManager(profiles_dir=env_dir or None)
                _PROFILE_MANAGER_STATE['instance'] = instance
    return instance
