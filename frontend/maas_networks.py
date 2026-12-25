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

"""Per-model river networks for the MaaS map, delegating to `openhydronet.maas`.

Binds `frontend.config.CACHE_DIR` and `frontend.config.RIVER_NETWORKS_DIR`
while delegating pyramid construction/extraction to `frontend.maas_pyramids`,
upstream-area snapping to `openhydronet.maas.networks`, and FloodHub catalog
loading to `openhydronet.maas.floodhub`.
"""

from __future__ import annotations

import logging
import stat
import threading
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

import frontend.config as _frontend_config
from frontend._safety import assert_no_symlink_components
from frontend.maas_live_status import (
    clear_live_status_cache,
    enrich_network_features_live,
    get_active_flood_keys,
    get_glofas_ows_grid,
    get_last_refresh_iso,
)
from frontend.maas_pyramids import (
    CACHE_VERSION,
    FLOODHUB_LOD,
    FLOODHUB_PYRAMID_LOD,
    GEOGLOWS_LOD,
    GLOFAS_LOD,
    MAX_EXTRACTED_FEATURES,
    MODELS,
    NETWORK_LABELS,
    bbox_overlap_mask,
    build_floodhub_pyramid,
    build_geoglows_pyramid,
    build_glofas_pyramid,
    clear_pyramid_load_cache,
    extract_level_features,
    extract_prediction_points,
    find_floodhub_lut,
    find_hydrorivers_shp,
    index_of_sorted,
    load_floodhub_lut_arrays,
    load_network_pyramid,
    lod_for_zoom,
    normalize_bboxes,
    pyramid_signature,
    resolve_cross_network_click,
    save_network_pyramid,
    validate_model,
    validate_regular_file,
    validate_zoom,
)
from frontend.river_indexer import get_river_indexer
from openhydronet.maas.config import (
    GEOGLOWS_MIN_AREA_KM2,
    MAX_LAT,
    MAX_LON,
    MIN_LAT,
    MIN_LON,
)
from openhydronet.maas.floodhub import load_or_build_floodhub_catalog
from openhydronet.maas.networks import (
    clear_snap_index_cache,
    load_geoglows_lookup,
    snap_floodhub_reach_from_network,
    snap_geoglows_reach_from_gpkg,
    snap_geoglows_reach_from_network,
    snap_glofas_cell_from_network,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

logger = logging.getLogger(__name__)

_PROMOTE_MAX_ZOOM: int = 8
_PROMOTE_TARGET_MIN_AREA_KM2: float = 1000.0
_PREDICTION_POINTS_MIN_ZOOM: int = 7
_MAX_PROMOTED_HITS: int = 250
_MIN_LINE_VERTICES: int = 2
_GRID_NDIM: int = 2
_CONTINENTAL_ZOOM: int = 4
_HIGH_ZOOM_SPAN_GUARD_MIN_ZOOM: int = 8
_MIN_HIGH_ZOOM_SPAN_DEG: float = 2.0
_FULL_LON_SPAN_DEG: float = 360.0
_REFRESH_COOLDOWN_S: float = 15.0
_GLOFAS_OWS_TOP_LAT: float = 75.0
_GLOFAS_OWS_LEFT_LON: float = -180.0
_GLOFAS_OWS_RES_DEG: float = 0.05
_INT32_MAX: int = int(np.iinfo(np.int32).max)
_INT64_MAX: int = int(np.iinfo(np.int64).max)
_CORRUPT_ARCHIVE_ERRORS = (
    OSError,
    ValueError,
    EOFError,
    KeyError,
    TypeError,
    zipfile.BadZipFile,
    zlib.error,
)

_MODEL_SUBDIRS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        'glofas': ('glofas_v4', 'glofas', ''),
        'geoglows': ('geoglows_v2', 'geoglows', ''),
        'floodhub': ('floodhub', 'glofas_v4', ''),
    }
)
_CANONICAL_SUBDIR: Mapping[str, str] = MappingProxyType(
    {
        'glofas': 'glofas_v4',
        'geoglows': 'geoglows_v2',
        'floodhub': 'floodhub',
    }
)
_MODEL_LOD_TABLES: Mapping[str, tuple[tuple[int, float, float], ...]] = (
    MappingProxyType(
        {
            'floodhub': FLOODHUB_PYRAMID_LOD,
            'glofas': GLOFAS_LOD,
            'geoglows': GEOGLOWS_LOD,
        }
    )
)

type _FileStamp = tuple[str, tuple[int, int, int]]


@dataclass
class _NetworkCacheState:
    """Thread-safe container for cached river pyramids, LUTs, and debouncers.

    Lock hierarchy (strictly acyclic):
      `model_locks[model]` -> `lock`
      `lut_lock`           -> `lock`
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    model_locks: Mapping[str, threading.Lock] = field(
        default_factory=lambda: MappingProxyType(
            {m: threading.Lock() for m in MODELS}
        )
    )
    lut_lock: threading.Lock = field(default_factory=threading.Lock)
    networks: dict[str, tuple[_FileStamp, dict[str, Any]]] = field(
        default_factory=dict
    )
    floodhub_lut_entry: (
        tuple[_FileStamp, _FileStamp | None, dict[str, Any]] | None
    ) = None
    last_refresh_call: dict[str, float] = field(default_factory=dict)


_STATE = _NetworkCacheState()


def _parse_bounded_uint(text: str, max_val: int) -> int | None:
    """Parse an ASCII non-negative integer within `[0, max_val]`."""
    if not text or not text.isascii() or not text.isdigit():
        return None
    stripped = text.lstrip('0') or '0'
    if len(stripped) > len(str(max_val)):
        return None
    val = int(stripped)
    return val if val <= max_val else None


def _check_high_zoom_bbox_span(
    sub_bboxes: tuple[tuple[float, float, float, float], ...],
    zoom: int,
) -> None:
    """Reject overly wide bounding boxes at high zoom levels (`zoom >= 8`)."""
    if zoom < _HIGH_ZOOM_SPAN_GUARD_MIN_ZOOM:
        return
    max_span = max(
        _MIN_HIGH_ZOOM_SPAN_DEG,
        _FULL_LON_SPAN_DEG / float(1 << (zoom - _CONTINENTAL_ZOOM)),
    )
    lon_span = sum(b[2] - b[0] for b in sub_bboxes)
    lat_span = sub_bboxes[0][3] - sub_bboxes[0][1]
    if lon_span > max_span or lat_span > max_span:
        raise ValueError(
            f'Bounding box span ({lon_span:.2f}° x {lat_span:.2f}°) exceeds '
            f'maximum {max_span:.2f}° allowed at zoom {zoom}.'
        )


def _search_roots() -> tuple[Path, ...]:
    """Return deduplicated `(RIVER_NETWORKS_DIR, CACHE_DIR)` search roots."""
    return tuple(
        dict.fromkeys(
            (
                Path(_frontend_config.RIVER_NETWORKS_DIR),
                Path(_frontend_config.CACHE_DIR),
            )
        )
    )


def _file_stamp(path: Path) -> _FileStamp | None:
    """Return `(resolved_path_str, (mtime_ns, size, ino))`, or `None`."""
    resolved = assert_no_symlink_components(path, label='network file path')
    try:
        st = resolved.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f'Refusing to stamp non-regular file: {resolved}')
    return str(resolved), (st.st_mtime_ns, st.st_size, st.st_ino)


def _iter_existing_pyramids(model: str) -> Iterator[Path]:
    """Yield existing `.npz` pyramid files for `model` across search dirs."""
    fname = f'{model}_network_v{CACHE_VERSION}.npz'
    seen: set[Path] = set()
    for root in _search_roots():
        for sub in _MODEL_SUBDIRS[model]:
            cand = (root / sub / fname) if sub else (root / fname)
            if cand not in seen and cand.is_file():
                seen.add(cand)
                yield cand


def _writable_cache_path(model: str) -> Path:
    """Return writable `.npz` cache destination strictly under `CACHE_DIR`."""
    return (
        Path(_frontend_config.CACHE_DIR)
        / _CANONICAL_SUBDIR[model]
        / f'{model}_network_v{CACHE_VERSION}.npz'
    )


def _find_source_dir(
    model: str, required_files: tuple[str, ...]
) -> Path | None:
    """Locate the first directory holding all `required_files` for `model`."""
    for root in _search_roots():
        for sub in _MODEL_SUBDIRS[model]:
            cand = (root / sub) if sub else root
            if all((cand / name).is_file() for name in required_files):
                return cand
    return None


def _find_hydrorivers_shp() -> Path | None:
    """Locate `HydroRIVERS_v10.shp` across configured data/cache directories."""
    river_dir = Path(_frontend_config.RIVER_NETWORKS_DIR)
    cache_dir = Path(_frontend_config.CACHE_DIR)
    return find_hydrorivers_shp((river_dir, cache_dir, cache_dir.parent))


def _find_floodhub_lut_path() -> Path | None:
    """Locate `hydrorivers_floodhub_v1.npz` if present on disk."""
    river_dir = Path(_frontend_config.RIVER_NETWORKS_DIR)
    cache_dir = Path(_frontend_config.CACHE_DIR)
    return find_floodhub_lut((river_dir, cache_dir, cache_dir.parent))


def _find_floodhub_catalog_dir() -> Path | None:
    """Locate the directory containing `floodhub_gauges_v1.npz`, if present."""
    river_dir = Path(_frontend_config.RIVER_NETWORKS_DIR)
    cache_dir = Path(_frontend_config.CACHE_DIR)
    for base in dict.fromkeys((river_dir, cache_dir, cache_dir.parent)):
        for sub in ('', 'floodhub'):
            cand_dir = (base / sub) if sub else base
            if (cand_dir / 'floodhub_gauges_v1.npz').is_file():
                return cand_dir
    return None


def reset_maas_network_caches() -> None:
    """Clear in-memory pyramids, LUTs, refresh debouncers, and snap caches."""
    with _STATE.lock:
        _STATE.networks.clear()
        _STATE.floodhub_lut_entry = None
        _STATE.last_refresh_call.clear()
    clear_snap_index_cache()
    clear_pyramid_load_cache()


def _build_and_save_network(model: str, sig: str) -> dict[str, Any] | None:
    """Build `model`'s pyramid from raw sources and save under `CACHE_DIR`."""
    save_path = _writable_cache_path(model)
    if model == 'geoglows':
        src_dir = _find_source_dir(
            'geoglows',
            ('global_streams_simplified.gpkg', 'geoglows_attrs_v1.npz'),
        )
        if src_dir is None:
            return None
        net = build_geoglows_pyramid(src_dir)
    elif model == 'floodhub':
        shp_path = _find_hydrorivers_shp()
        if shp_path is None:
            return None
        net = build_floodhub_pyramid(shp_path, _find_floodhub_lut_path())
    else:
        src_dir = _find_source_dir(
            'glofas', ('upArea_repaired.nc', 'ldd_repaired.nc')
        )
        if src_dir is None:
            return None
        net = build_glofas_pyramid(src_dir)

    extra = {k: v for k, v in net.items() if k != 'levels'}
    save_network_pyramid(save_path, net['levels'], sig, **extra)
    return net


def _network(model: str) -> dict[str, Any] | None:
    """Load or build pyramid network for `floodhub`, `glofas`, or `geoglows`."""
    validate_model(model)
    sig = pyramid_signature(_MODEL_LOD_TABLES[model])
    with _STATE.model_locks[model]:
        for cand in _iter_existing_pyramids(model):
            stamp = _file_stamp(cand)
            if stamp is None:
                continue
            with _STATE.lock:
                cached = _STATE.networks.get(model)
            if cached is not None and cached[0] == stamp:
                return cached[1]
            net = load_network_pyramid(cand, sig)
            if net is not None:
                with _STATE.lock:
                    _STATE.networks[model] = (stamp, net)
                return net

        net = _build_and_save_network(model, sig)
        if net is None:
            with _STATE.lock:
                _STATE.networks.pop(model, None)
            return None
        saved_stamp = _file_stamp(_writable_cache_path(model))
        if saved_stamp is not None:
            with _STATE.lock:
                _STATE.networks[model] = (saved_stamp, net)
        return net


def get_cached_network(model: str) -> dict[str, Any] | None:
    """Return the loaded or built pyramid network for `model`.

    Args:
        model: Canonical provider name (`'floodhub'`, `'glofas'`, `'geoglows'`).

    Returns:
        Pyramid dictionary if available on disk or buildable from local
        sources, otherwise `None`.

    Raises:
        ValueError: If `model` is not a recognized MaaS provider.
    """
    return _network(validate_model(model))


def _build_hybas_severity_map(cat_dir: Path | None) -> dict[int, int]:
    """Load FloodHub catalog and aggregate max severity per `hybas_l12`."""
    if cat_dir is None:
        return {}
    try:
        resolved_cat = validate_regular_file(
            cat_dir / 'floodhub_gauges_v1.npz', label='FloodHub catalog'
        )
    except FileNotFoundError:
        return {}
    try:
        cat = load_or_build_floodhub_catalog(
            resolved_cat.parent, build_if_missing=False
        )
    except _CORRUPT_ARCHIVE_ERRORS as exc:
        logger.warning(
            'Skipping corrupt FloodHub catalog in %s: %s', cat_dir, exc
        )
        return {}
    if cat is None:
        return {}
    fh_hb = cat['hybas_id'].astype(np.int64)
    fh_sev = cat['severity_rank'].astype(np.int8)
    fh_fc = cat['has_forecast'].astype(np.bool_)
    active_mask = fh_fc & (fh_hb > 0) & (fh_sev > 0)
    hybas_to_sev: dict[int, int] = {}
    for hb_val, s_val in zip(
        fh_hb[active_mask].tolist(),
        fh_sev[active_mask].tolist(),
        strict=True,
    ):
        prev = hybas_to_sev.get(hb_val, 0)
        if s_val > prev:
            hybas_to_sev[hb_val] = s_val
    return hybas_to_sev


def _get_floodhub_lut() -> dict[str, Any] | None:
    """Lazily load and stat-cache HydroRIVERS-to-FloodHub lookup tables."""
    with _STATE.lut_lock:
        hr_path = _find_floodhub_lut_path()
        if hr_path is None:
            with _STATE.lock:
                _STATE.floodhub_lut_entry = None
            return None
        hr_stamp = _file_stamp(hr_path)
        if hr_stamp is None:
            with _STATE.lock:
                _STATE.floodhub_lut_entry = None
            return None
        cat_dir = _find_floodhub_catalog_dir()
        cat_stamp = (
            _file_stamp(cat_dir / 'floodhub_gauges_v1.npz')
            if cat_dir is not None
            else None
        )
        with _STATE.lock:
            cached = _STATE.floodhub_lut_entry
        if (
            cached is not None
            and cached[0] == hr_stamp
            and cached[1] == cat_stamp
        ):
            return cached[2]

        loaded = load_floodhub_lut_arrays(hr_path)
        if loaded is None:
            with _STATE.lock:
                _STATE.floodhub_lut_entry = None
            return None
        hyriv_id, hybas_l12, has_fc = loaded
        lut: dict[str, Any] = {
            'hyriv_id': hyriv_id,
            'hybas_l12': hybas_l12,
            'has_forecast': has_fc,
            'hybas_to_sev': _build_hybas_severity_map(cat_dir),
        }
        with _STATE.lock:
            _STATE.floodhub_lut_entry = (hr_stamp, cat_stamp, lut)
        return lut


def _extract_pyramid_features(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any],
    table: Sequence[tuple[int, float, float]],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    sub_bboxes: tuple[tuple[float, float, float, float], ...],
    zoom: int,
    *,
    hybas_to_sev: Mapping[int, int] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Extract capped GeoJSON features for `zoom` from a loaded pyramid."""
    row = lod_for_zoom(table, zoom)
    level_idx = table.index(row)
    levels = net['levels']
    feats = extract_level_features(
        levels[min(level_idx, len(levels) - 1)],
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        hybas_to_sev=hybas_to_sev,
        max_features=MAX_EXTRACTED_FEATURES + 1,
        sub_bboxes=sub_bboxes,
    )
    truncated = len(feats) > MAX_EXTRACTED_FEATURES
    if truncated:
        feats = feats[:MAX_EXTRACTED_FEATURES]
    return feats, truncated


def _floodhub_features(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any] | None,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    sub_bboxes: tuple[tuple[float, float, float, float], ...],
    zoom: int,
) -> tuple[list[dict[str, Any]], int, int, bool]:
    """Extract FloodHub river reaches for the viewport and zoom level."""
    min_order = lod_for_zoom(FLOODHUB_LOD, zoom)[1]
    lut = _get_floodhub_lut()
    hybas_to_sev = lut['hybas_to_sev'] if lut is not None else {}

    if net is not None and net.get('levels'):
        feats, truncated = _extract_pyramid_features(
            net,
            FLOODHUB_PYRAMID_LOD,
            min_lon,
            min_lat,
            max_lon,
            max_lat,
            sub_bboxes,
            zoom,
            hybas_to_sev=hybas_to_sev,
        )
        fc_count = sum(
            1 for f in feats if (f.get('properties') or {}).get('has_forecast')
        )
        return feats, min_order, fc_count, truncated

    gj = get_river_indexer('hydroatlas').get_rivers_in_bbox(
        min_lon,
        min_lat,
        max_lon,
        max_lat,
        zoom=zoom,
        min_stream_order=min_order,
        prefer_cache=True,
    )
    raw_feats = gj.get('features') or []
    truncated = bool((gj.get('properties') or {}).get('truncated', False))

    rids = np.zeros(len(raw_feats), dtype=np.int32)
    if lut is not None and lut['hyriv_id'].size > 0 and raw_feats:
        for i, f in enumerate(raw_feats):
            rid_str = str(
                (f.get('properties') or {}).get('reach_id') or ''
            ).removeprefix('HYRIV_')
            rid_val = _parse_bounded_uint(rid_str, _INT32_MAX)
            if rid_val is not None:
                rids[i] = rid_val
        pos = index_of_sorted(lut['hyriv_id'], rids)
        matched = (rids > 0) & (pos >= 0)
        safe_pos = np.maximum(pos, 0)
        has_fc_arr = matched & lut['has_forecast'][safe_pos]
        hybas_arr = np.where(matched, lut['hybas_l12'][safe_pos], 0)
    else:
        has_fc_arr = np.zeros(len(raw_feats), dtype=np.bool_)
        hybas_arr = np.zeros(len(raw_feats), dtype=np.int64)

    feats = []
    fc_count = 0
    for i, f in enumerate(raw_feats):
        p = f.get('properties') or {}
        reach_id = p.get('reach_id')
        has_fc = bool(has_fc_arr[i])
        hb_id = int(hybas_arr[i]) or int(p.get('hydrobasins_unit') or 0)
        gid = f'hybas_{hb_id}' if (has_fc and hb_id > 0) else None
        sev_rank = int(hybas_to_sev.get(hb_id, 0)) if has_fc else 0
        if has_fc:
            fc_count += 1
        feats.append(
            {
                'type': 'Feature',
                'geometry': f.get('geometry'),
                'properties': {
                    'river_id': reach_id,
                    'upstream_area_km2': p.get('upstream_area_km2'),
                    'stream_order': p.get('stream_order'),
                    'has_forecast': has_fc,
                    'gauge_id': gid,
                    'severity_rank': sev_rank,
                },
            }
        )
    return feats, min_order, fc_count, truncated


def _find_glofas_ows_promoted_indices(
    fine_lvl: Mapping[str, np.ndarray],
    in_box: np.ndarray,
    ows_grid: np.ndarray | None,
) -> np.ndarray | None:
    """Return indices of in-box GloFAS polylines exceeding OWS thresholds."""
    if ows_grid is None or ows_grid.ndim != _GRID_NDIM or ows_grid.size == 0:
        return None
    offsets = fine_lvl['offsets']
    lengths = offsets[1:] - offsets[:-1]
    cand = np.flatnonzero(in_box & (lengths >= _MIN_LINE_VERTICES))
    if not cand.size:
        return None
    n_rows, n_cols = ows_grid.shape
    coords = fine_lvl['coords']
    starts = offsets[cand]
    ends = offsets[cand + 1] - 1
    mids = (starts + ends) // 2
    ranks = np.zeros(len(cand), dtype=np.uint8)
    for idx_arr in (starts, mids, ends):
        lons = coords[idx_arr, 0].astype(np.float64)
        lats = coords[idx_arr, 1].astype(np.float64)
        finite = np.isfinite(lons) & np.isfinite(lats)
        r_f = np.where(
            finite,
            np.floor((_GLOFAS_OWS_TOP_LAT - lats) / _GLOFAS_OWS_RES_DEG),
            -1.0,
        )
        c_f = np.where(
            finite,
            np.floor((lons - _GLOFAS_OWS_LEFT_LON) / _GLOFAS_OWS_RES_DEG),
            -1.0,
        )
        r_i = r_f.astype(np.int64)
        c_i = c_f.astype(np.int64)
        in_bounds = (
            finite & (r_i >= 0) & (r_i < n_rows) & (c_i >= 0) & (c_i < n_cols)
        )
        if in_bounds.any():
            ranks[in_bounds] = np.maximum(
                ranks[in_bounds], ows_grid[r_i[in_bounds], c_i[in_bounds]]
            )
    return cand[ranks >= 1]


def _find_promoted_indices(  # noqa: PLR0913, PLR0917
    model: str,
    feats: list[dict[str, Any]],
    fine_lvl: Mapping[str, np.ndarray],
    in_box: np.ndarray,
    active_keys: set[str],
    ows_grid: np.ndarray | None,
) -> np.ndarray | None:
    """Return index array of promoted flood reaches in `fine_lvl`."""
    if model == 'floodhub':
        hbs = fine_lvl.get('hybas_l12')
        existing_gids = {
            str((f.get('properties') or {}).get('gauge_id') or '')
            for f in feats
        }
        needed_hb = [
            hb
            for k in active_keys
            if k.startswith('hybas_')
            and k not in existing_gids
            and (hb := _parse_bounded_uint(k[6:], _INT64_MAX)) is not None
        ]
        if not needed_hb or hbs is None:
            return None
        mask = in_box & np.isin(hbs, np.asarray(needed_hb, dtype=np.int64))
        has_fc = fine_lvl.get('has_forecast')
        if has_fc is not None:
            mask &= has_fc != 0
        return np.flatnonzero(mask)
    if model == 'geoglows':
        rids = fine_lvl.get('river_id')
        existing_rids: set[int] = set()
        for f in feats:
            raw_rid = (f.get('properties') or {}).get('river_id')
            if isinstance(raw_rid, int) and not isinstance(raw_rid, bool):
                existing_rids.add(raw_rid)
            elif (
                isinstance(raw_rid, str)
                and (parsed := _parse_bounded_uint(raw_rid, _INT32_MAX))
                is not None
            ):
                existing_rids.add(parsed)
        needed_rids = [
            rid
            for k in active_keys
            if (rid := _parse_bounded_uint(k, _INT32_MAX)) is not None
            and rid not in existing_rids
        ]
        if not needed_rids or rids is None:
            return None
        return np.flatnonzero(
            in_box & np.isin(rids, np.asarray(needed_rids, dtype=np.int32))
        )
    return _find_glofas_ows_promoted_indices(fine_lvl, in_box, ows_grid)


def _select_promotion_level(
    model: str,
    levels: list[dict[str, np.ndarray]],
    zoom: int,
) -> dict[str, np.ndarray] | None:
    """Select a pyramid level strictly finer than `zoom` for flood promotion."""
    if not levels:
        return None
    table = _MODEL_LOD_TABLES[model]
    current_idx = table.index(lod_for_zoom(table, zoom))
    target_idx = next(
        (
            i
            for i, row in enumerate(table)
            if row[1] <= _PROMOTE_TARGET_MIN_AREA_KM2
        ),
        len(table) - 1,
    )
    fine_idx = min(max(target_idx, current_idx + 1), len(levels) - 1)
    if fine_idx <= current_idx:
        return None
    return levels[fine_idx]


def _append_glofas_promoted(
    feats: list[dict[str, Any]],
    promoted: list[dict[str, Any]],
) -> None:
    """Append GloFAS promoted polylines deduplicated by downstream endpoint."""
    existing_end_keys: set[tuple[int, int]] = set()
    for f in feats:
        fc = (f.get('geometry') or {}).get('coordinates') or []
        if fc:
            existing_end_keys.add(
                (round(fc[-1][0] * 100), round(fc[-1][1] * 100))
            )
    for feat in promoted:
        fc = (feat.get('geometry') or {}).get('coordinates') or []
        if not fc:
            continue
        end_key = (round(fc[-1][0] * 100), round(fc[-1][1] * 100))
        if end_key in existing_end_keys:
            continue
        existing_end_keys.add(end_key)
        feats.append(feat)


def _promote_active_flood_features(  # noqa: PLR0913, PLR0917
    model: str,
    net: Mapping[str, Any] | None,
    feats: list[dict[str, Any]],
    sub_bboxes: tuple[tuple[float, float, float, float], ...],
    zoom: int,
    active_keys: set[str],
    ows_grid: np.ndarray | None = None,
) -> None:
    """Promote active flood reaches from a strictly finer level into `feats`."""
    has_signal = (
        ows_grid is not None if model == 'glofas' else bool(active_keys)
    )
    if zoom >= _PROMOTE_MAX_ZOOM or not has_signal:
        return
    fine_lvl = (
        _select_promotion_level(model, net['levels'], zoom)
        if net is not None and net.get('levels')
        else None
    )
    if fine_lvl is None:
        return

    in_box = bbox_overlap_mask(fine_lvl['bbox'], sub_bboxes)
    hit = _find_promoted_indices(
        model, feats, fine_lvl, in_box, active_keys, ows_grid
    )
    if hit is None or not hit.size:
        return

    lut = _get_floodhub_lut() if model == 'floodhub' else None
    promoted = extract_level_features(
        fine_lvl,
        MIN_LON,
        MIN_LAT,
        MAX_LON,
        MAX_LAT,
        hybas_to_sev=lut['hybas_to_sev'] if lut is not None else None,
        indices=hit[:_MAX_PROMOTED_HITS],
        max_features=_MAX_PROMOTED_HITS,
        extra_properties={'promoted_flood': True},
    )
    if model == 'glofas':
        _append_glofas_promoted(feats, promoted)
    else:
        feats.extend(promoted)


def _extract_non_floodhub_features(  # noqa: PLR0913, PLR0917
    model: str,
    net: Mapping[str, Any] | None,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    sub_bboxes: tuple[tuple[float, float, float, float], ...],
    zoom: int,
    props: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    """Extract GloFAS or GEOGLOWS features for `zoom` and `sub_bboxes`."""
    table = _MODEL_LOD_TABLES[model]
    props['min_area_km2'] = lod_for_zoom(table, zoom)[1]
    if net is None or not net.get('levels'):
        props['available'] = False
        return [], False
    return _extract_pyramid_features(
        net, table, min_lon, min_lat, max_lon, max_lat, sub_bboxes, zoom
    )


def _maybe_refresh_live_cache(model: str) -> bool:
    """Clear live status cache for `model`, debounced per cooldown window."""
    now = time.monotonic()
    with _STATE.lock:
        last = _STATE.last_refresh_call.get(model)
        if last is not None and (now - last) < _REFRESH_COOLDOWN_S:
            return False
        _STATE.last_refresh_call[model] = now
    clear_live_status_cache(model)
    return True


def get_model_network(  # noqa: PLR0913, PLR0917
    model: str,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    zoom: int,
    *,
    refresh: bool = False,
) -> dict[str, Any]:
    """Return GeoJSON `FeatureCollection` of `model`'s river network in bbox.

    Args:
        model: Canonical MaaS model (`'floodhub'`, `'glofas'`, `'geoglows'`).
        min_lon: Western bounding-box longitude in degrees (antimeridian and
            unwrapped Leaflet longitudes supported).
        min_lat: Southern bounding-box latitude in degrees (`[-90, 90]`).
        max_lon: Eastern bounding-box longitude in degrees.
        max_lat: Northern bounding-box latitude in degrees (`[-90, 90]`).
        zoom: Slippy-map zoom level in `[0, 22]`.
        refresh: When `True`, clear live status cache for `model` (debounced
            to once per 15 s per model).

    Returns:
        GeoJSON `FeatureCollection` dictionary with network metadata and
        capped features.

    Raises:
        ValueError: If `model`, `zoom`, or bbox bounds are invalid, or if the
            high-zoom (`zoom >= 8`) bbox span exceeds the safe limit.
    """
    validate_model(model)
    validate_zoom(zoom)
    sub_bboxes = normalize_bboxes(min_lon, min_lat, max_lon, max_lat)
    _check_high_zoom_bbox_span(sub_bboxes, zoom)

    net = _network(model)
    props: dict[str, Any] = {
        'model': model,
        'network': NETWORK_LABELS[model],
        'zoom': zoom,
    }
    if model == 'floodhub':
        props['min_area_km2'] = lod_for_zoom(FLOODHUB_PYRAMID_LOD, zoom)[1]
        (
            feats,
            props['min_stream_order'],
            props['forecast_feature_count'],
            truncated,
        ) = _floodhub_features(
            net, min_lon, min_lat, max_lon, max_lat, sub_bboxes, zoom
        )
    else:
        feats, truncated = _extract_non_floodhub_features(
            model,
            net,
            min_lon,
            min_lat,
            max_lon,
            max_lat,
            sub_bboxes,
            zoom,
            props,
        )

    if truncated:
        props['truncated'] = True
        props['max_features'] = MAX_EXTRACTED_FEATURES

    if (
        not (refresh and _maybe_refresh_live_cache(model))
        and zoom < _PROMOTE_MAX_ZOOM
    ):
        active_keys = get_active_flood_keys(model)
        ows_grid = get_glofas_ows_grid() if model == 'glofas' else None
        if active_keys or ows_grid is not None:
            _promote_active_flood_features(
                model,
                net,
                feats,
                sub_bboxes,
                zoom,
                active_keys,
                ows_grid=ows_grid,
            )
            if model == 'floodhub':
                props['forecast_feature_count'] = sum(
                    1
                    for f in feats
                    if (f.get('properties') or {}).get('has_forecast')
                )

    if feats:
        colored_cnt, pending_cnt = enrich_network_features_live(model, feats)
        props['live_colored_count'] = colored_cnt
        props['live_pending_count'] = pending_cnt
        props['active_flood_count'] = sum(
            1
            for f in feats
            if int((f.get('properties') or {}).get('exceedance_rank') or 0) >= 1
        )
        props['last_refreshed_utc'] = get_last_refresh_iso(model)

    props['prediction_points'] = (
        extract_prediction_points(
            model,
            net,
            sub_bboxes[0][0],
            sub_bboxes[0][1],
            sub_bboxes[-1][2],
            sub_bboxes[0][3],
            min_area_km2=float(props.get('min_area_km2') or 0.0),
            sub_bboxes=sub_bboxes,
        )
        if zoom >= _PREDICTION_POINTS_MIN_ZOOM
        else []
    )
    props['feature_count'] = len(feats)
    return {'type': 'FeatureCollection', 'properties': props, 'features': feats}


def snap_floodhub_reach(
    lat: float,
    lon: float,
    target_area_km2: float | None = None,
    area_range: tuple[float, float] | None = None,
    radius_deg: float = 0.20,
) -> dict[str, Any] | None:
    """Snap to a FloodHub HydroRIVERS reach near `(lat, lon)`."""
    net = _network('floodhub')
    return snap_floodhub_reach_from_network(
        net,
        lat,
        lon,
        target_area_km2=target_area_km2,
        area_range=area_range,
        radius_deg=radius_deg,
    )


def snap_glofas_cell(
    lat: float,
    lon: float,
    target_area_km2: float | None = None,
    area_range: tuple[float, float] | None = None,
    radius_cells: int = 3,
) -> dict[str, Any] | None:
    """Snap to a GloFAS river cell near `(lat, lon)` matching upstream area."""
    net = _network('glofas')
    return snap_glofas_cell_from_network(
        net,
        lat,
        lon,
        target_area_km2=target_area_km2,
        area_range=area_range,
        radius_cells=radius_cells,
    )


def snap_geoglows_reach(
    lat: float,
    lon: float,
    target_area_km2: float | None = None,
    area_range: tuple[float, float] | None = None,
    radius_deg: float = 0.15,
) -> dict[str, Any] | None:
    """Snap to a GEOGLOWS reach near `(lat, lon)`, with GeoPackage fallback."""
    net = _network('geoglows')
    snapped = snap_geoglows_reach_from_network(
        net,
        lat,
        lon,
        target_area_km2=target_area_km2,
        area_range=area_range,
        radius_deg=radius_deg,
    )
    if snapped is not None:
        return snapped
    src_dir = _find_source_dir(
        'geoglows',
        ('global_streams_simplified.gpkg', 'geoglows_attrs_v1.npz'),
    )
    if src_dir is None:
        return None
    try:
        gpkg_path = validate_regular_file(
            src_dir / 'global_streams_simplified.gpkg',
            label='GEOGLOWS GeoPackage',
        )
        attrs_path = validate_regular_file(
            src_dir / 'geoglows_attrs_v1.npz',
            label='GEOGLOWS attributes archive',
        )
    except FileNotFoundError:
        return None
    try:
        lookup = load_geoglows_lookup(
            attrs_path, min_area_km2=GEOGLOWS_MIN_AREA_KM2
        )
    except _CORRUPT_ARCHIVE_ERRORS as exc:
        logger.warning(
            'Skipping corrupt GEOGLOWS attributes archive %s: %s',
            attrs_path,
            exc,
        )
        return None
    return snap_geoglows_reach_from_gpkg(
        gpkg_path,
        lookup,
        lat,
        lon,
        target_area_km2=target_area_km2,
        area_range=area_range,
        radius_deg=radius_deg,
    )


def resolve_click(  # noqa: PLR0913, PLR0917
    lat: float,
    lon: float,
    upstream_area_km2: float | str | None,
    area_min_km2: float | str | None = None,
    network: str | None = None,
    river_id: int | str | None = None,
    gauge_id: str | None = None,
) -> dict[str, Any] | None:
    """Map a click on one model's river line to all models on the same river."""
    return resolve_cross_network_click(
        lat,
        lon,
        upstream_area_km2,
        snap_glofas_fn=snap_glofas_cell,
        snap_geoglows_fn=snap_geoglows_reach,
        area_min_km2=area_min_km2,
        network=network,
        river_id=river_id,
        snap_floodhub_fn=snap_floodhub_reach,
        gauge_id=gauge_id,
    )
