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

"""Scheduled and on-demand forecast run downloader with atomic directory swap.

Every model is reduced to float16 planes on the 0.25 degree viewer grid
(``N_LAT`` x ``N_LON``; +90 to -90 latitude, -180 to +179.75 longitude) inside
a staging directory ``<data_dir>/runs/<run>.<pid>.partial``. The directory is
renamed to ``<data_dir>/runs/<run>`` and exposed through ``<data_dir>/current``
(or the atomic ``<data_dir>/CURRENT`` pointer fallback when symlinks are
unavailable) only after every selected model has either been extracted or
carried over from the previous run.

Missing upstream values stay ``NaN`` end to end: no plane is filled with
zeros, no lead step is interpolated, and no target cell is sampled from a
neighbouring source cell. Coarser source grids (NOAA CPC 0.5 deg) are mapped
by picking the source cell that contains each target cell centre; finer grids
(NASA IMERG 0.1 deg, NOAA HRRR 3 km) are averaged over the source cells whose
centres fall inside each target cell and become ``NaN`` when fewer than
``MIN_VALID_RESAMPLE_FRACTION`` of those cells are finite. Grid-relative winds
on projected grids (such as NOAA HRRR Lambert Conformal Conic) are rotated to
Earth-relative ``(u_east, v_north)`` on the native 2-D grid prior to binning.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import errno
import functools
import json
import logging
import os
import secrets
import shutil
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import numpy as np
import pandas as pd
import psutil
import pyproj
import xarray as xr
from scipy import sparse

from frontend._safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    open_nofollow_regular_fd,
    validate_public_https_url,
    validate_safe_directory,
)
from frontend.weather_fetcher.config import (
    CPC_CACHE_REFRESH_HOURS,
    CPC_MAX_PUBLICATION_LAG_DAYS,
    DEFAULT_SYNC_MODELS,
    DYNAMICAL_MODELS,
    ECMWF_OPEN_DATA_BUCKET,
    GRID_DEG,
    KEEP_PREVIOUS_RUNS,
    MAX_LEAD_HOURS,
    MIN_VALID_RESAMPLE_FRACTION,
    MODEL_NATIVE_LEAD_HOURS,
    MSLP_OFFSET_HPA,
    N_LAT,
    N_LON,
    RUN_DATASET_TO_MODEL,
    RUN_METADATA_FILE,
    SOURCE_LABELS,
    STAC_CATALOG_URL,
    STEP_HOURS,
    STREAM_VARIABLES,
    SUPPORTED_MODELS,
    SYNC_STATUS_FILE,
    output_lead_hours,
    to_stored_units,
)
from openhydronet.multimet.timeseries_extractors.hres import (
    decode_grib2_message,
    parse_ecmwf_index,
)
from openhydronet.multimet.utils.cpc import (
    EXPECTED_PSL_LATS,
    EXPECTED_PSL_LONS,
    NOAA_PSL_URL_TEMPLATE,
    ensure_psl_cpc_netcdf,
)
from openhydronet.multimet.utils.http import check_http_url_exists
from openhydronet.utils.file_paths import (
    atomic_write_path,
    validate_safe_path_segment,
)
from openhydronet.utils.http import (
    build_http_session,
    read_bounded_bytes,
    validate_timeout,
)
from openhydronet.utils.locks import NETCDF_LOCK

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None

logger = logging.getLogger(__name__)

# ECMWF Open Data (gs://ecmwf-open-data) IFS HRES 0.25 deg surface GRIB2.
_HRES_STREAM_TO_PARAM: dict[str, str] = {
    'precip': 'tp',
    'temp': '2t',
    'mslp': 'msl',
    'u10': '10u',
    'v10': '10v',
}
# Raw GRIB2 units for non-precip parameters (``tp`` is de-accumulated from m).
_HRES_PARAM_UNITS: dict[str, str] = {
    '2t': 'K',
    'msl': 'Pa',
    '10u': 'm s-1',
    '10v': 'm s-1',
}
# Only the 00z and 12z cycles extend to 240 h.
_HRES_CYCLES: tuple[str, ...] = ('12z', '00z')
_HRES_LOOKBACK_DAYS: int = 5
_HRES_NOON_UTC_HOUR: int = 12
_MAX_GRIB2_MESSAGE_BYTES: int = 64 * 1024 * 1024
_MAX_INDEX_BYTES: int = 16 * 1024 * 1024

# Standard NOAA HRRR Lambert Conformal Conic projection (spherical Earth).
_HRRR_LCC_PROJ4: str = (
    '+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5'
    ' +R=6371229 +units=m +no_defs'
)

# A lead plane counts as published when it holds at least this fraction of the
# finite cells of the reference plane (the first lead after lead 0).
_MAX_PLANE_DEFICIT_FRACTION: float = 0.01
_MAX_INIT_PROBE_CYCLES: int = 6

# NOAA PSL CPC Unified gauge analysis (daily, 0.5 deg, land only).
_CPC_WINDOW_DAYS: int = MAX_LEAD_HOURS // 24
_CPC_MAX_SCAN_DAYS: int = 60
_CPC_DAY_END_HOUR_UTC: int = 12
_CPC_HTTP_HEADERS: dict[str, str] = {
    'User-Agent': 'OpenHydroNet/2.0 (Google Research)'
}

# Latitude rows read per request from half-hourly analysis stores (IMERG is
# chunked in 30-day blocks, so one request per band keeps memory bounded).
_ANALYSIS_BAND_ROWS: int = 50

# Fallback O_EXCL lockfile expiration and pointer/JSON size caps.
_STALE_LOCK_MAX_AGE_S: float = 24.0 * 3600.0
_SYNC_LOCK_FILENAME: str = '.sync.lock'
_CURRENT_POINTER_FILE: str = 'CURRENT'
_MAX_LOCK_FILE_BYTES: int = 64
_MAX_POINTER_BYTES: int = 256
_MAX_JSON_FILE_BYTES: int = 10 * 1024 * 1024
DEFAULT_STAC_TIMEOUT_S: float = 30.0
_DEFAULT_CONNECT_TIMEOUT_S: int = 10
_GCS_REQUEST_TIMEOUT_S: int = 30
_GCS_TOTAL_TIMEOUT_S: int = 60
_STAC_MAX_REDIRECTS: int = 5
_STAC_MAX_RESPONSE_BYTES: int = 10 * 1024 * 1024
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_MIN_RECTILINEAR_DIM: int = 2
_MIN_REGRID_DIM: int = 3
_MIN_COORD_SIZE: int = 2
_MIN_ANALYSIS_STEPS: int = 2
_MIN_FORECAST_OUT_LEADS: int = 2
_NONCE_BYTES: int = 6
_HOURS_PER_DAY: int = 24
_SECONDS_PER_HOUR: float = 3600.0
_MM_PER_METRE: float = 1000.0
_MINUTES_PER_HOUR: int = 60
_LOCK_RETRY_ATTEMPTS: int = 2
_DYNAMICAL_INSTALL_HINT: str = 'pip install -e ".[frontend,dynamical]"'
_BASE_UPSTREAM_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    RuntimeError,
    ValueError,
    LookupError,
    ImportError,
)


class IncompleteRunError(RuntimeError):
    """Raised when the newest upstream run has not been fully published yet."""


def _upstream_error_types() -> tuple[type[BaseException], ...]:
    """Return concrete exception classes expected from upstream providers."""
    errors: list[type[BaseException]] = list(_BASE_UPSTREAM_ERRORS)
    pystac_mod = sys.modules.get('pystac')
    stac_err = getattr(getattr(pystac_mod, 'errors', None), 'STACError', None)
    if isinstance(stac_err, type) and issubclass(stac_err, BaseException):
        errors.append(stac_err)
    icechunk_mod = sys.modules.get('icechunk')
    ic_err = getattr(icechunk_mod, 'IcechunkError', None)
    if isinstance(ic_err, type) and issubclass(ic_err, BaseException):
        errors.append(ic_err)
    return tuple(errors)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _resolve_now(now: datetime.datetime | None) -> datetime.datetime:
    """Return ``now`` as an aware UTC datetime (current time when omitted)."""
    if now is None:
        return datetime.datetime.now(datetime.UTC)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError('now must be a timezone-aware datetime')
    return now.astimezone(datetime.UTC)


def utc_now_str(now: datetime.datetime | None = None) -> str:
    """Return ``now`` (default: current UTC time) as an ISO-8601 'Z' string."""
    return _resolve_now(now).strftime('%Y-%m-%dT%H:%M:%SZ')


def _iso_seconds(value: object) -> str:
    """Format a numpy/pandas datetime as ``YYYY-MM-DDTHH:MM:SS``."""
    return str(np.datetime_as_string(np.datetime64(value), unit='s'))


def _resolve_log(
    log: Callable[[str], None] | None,
) -> Callable[[str], None]:
    """Return ``log`` when supplied, otherwise late-bound ``logger.info``."""
    return logger.info if log is None else log


def require_data_dir(data_dir: str | Path | None) -> Path:
    """Validate that an explicit, safe ``data_dir`` path was supplied."""
    if data_dir is None:
        raise ValueError(
            'An explicit data_dir path is required for'
            ' frontend.weather_fetcher.'
        )
    return validate_safe_directory(data_dir, label='data_dir')


def _atomic_temp_suffix() -> str:
    """Return a process-, thread-, and nonce-scoped temp suffix."""
    return (
        f'tmp.{os.getpid()}.{threading.get_ident()}.'
        f'{secrets.token_hex(_NONCE_BYTES)}'
    )


def write_json_atomic(path: str | Path, data: Mapping[str, Any]) -> None:
    """Atomically write a JSON dictionary to disk."""
    target = Path(path)
    if is_link_or_junction(target):
        raise ValueError(f'Refusing to overwrite symlink: {target}')
    with atomic_write_path(target, suffix='.tmp') as tmp:
        tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')


def _write_stream_bin(
    out_dir: Path, model_key: str, stream: str, stored: np.ndarray
) -> None:
    """Write float16 stream planes to ``<out_dir>/<model>_<stream>.bin``."""
    out_path = out_dir / f'{model_key}_{stream}.bin'
    if is_link_or_junction(out_path):
        raise ValueError(f'Refusing to overwrite symlink stream: {out_path}')
    fd = open_nofollow_regular_fd(
        out_path,
        flags=os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        mode=0o644,
    )
    try:
        with os.fdopen(fd, 'wb') as handle:
            fd = -1
            stored.tofile(handle)
    finally:
        if fd >= 0:
            os.close(fd)


def _read_bounded_nofollow_bytes(
    target: Path, *, max_bytes: int
) -> bytes | None:
    """Read a regular non-symlink file up to ``max_bytes``, or return None."""
    try:
        fd = open_nofollow_regular_fd(target)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f'Refusing to open symlink: {target}') from exc
        if exc.errno == errno.EISDIR:
            return None
        raise
    try:
        st = os.fstat(fd)
        if st.st_size > max_bytes:
            raise ValueError(
                f'File {target} ({st.st_size} bytes) exceeds maximum allowed'
                f' size ({max_bytes} bytes).'
            )
        with os.fdopen(fd, 'rb') as handle:
            fd = -1
            raw = handle.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > max_bytes:
        raise ValueError(
            f'File {target} exceeds maximum allowed size ({max_bytes} bytes).'
        )
    return raw


def _parse_json_object(raw: bytes, target: Path) -> dict[str, Any]:
    """Decode UTF-8 JSON bytes and require a top-level JSON object."""
    parsed = json.loads(raw.decode('utf-8'))
    if not isinstance(parsed, dict):
        raise ValueError(  # noqa: TRY004
            f'Expected JSON object in {target}, got {type(parsed).__name__}.'
        )
    return parsed


def read_json_if_exists(
    path: str | Path,
    *,
    max_bytes: int = _MAX_JSON_FILE_BYTES,
) -> dict[str, Any] | None:
    """Read a regular non-symlink JSON object file if present and bounded."""
    target = Path(path)
    raw = _read_bounded_nofollow_bytes(target, max_bytes=max_bytes)
    if not raw:
        return None
    return _parse_json_object(raw, target)


def _read_json_object_tolerant(
    target: Path,
    *,
    max_bytes: int = _MAX_JSON_FILE_BYTES,
) -> dict[str, Any] | None:
    """Read a regular non-symlink JSON object, returning None if corrupt."""
    raw = _read_bounded_nofollow_bytes(target, max_bytes=max_bytes)
    if not raw:
        return None
    try:
        return _parse_json_object(raw, target)
    except ValueError as exc:
        logger.warning('Ignoring corrupt JSON file %s: %s', target, exc)
        return None


def _safe_rmtree(target: Path, *, root: Path) -> None:
    """Recursively delete ``target`` strictly under ``root`` without links."""
    resolved_root = assert_no_symlink_components(root, label='root')
    resolved_target = assert_no_symlink_components(target, label='target')
    validate_safe_directory(resolved_root, label='root')
    if (
        not resolved_target.is_relative_to(resolved_root)
        or resolved_target == resolved_root
    ):
        raise ValueError(f'Target {target} must be strictly inside {root}')
    validate_safe_directory(resolved_target, label='target')
    if resolved_target.exists():
        shutil.rmtree(resolved_target)


def _global_grid_axes() -> tuple[np.ndarray, np.ndarray]:
    """Return the viewer grid cell-centre latitudes (90..-90) and longitudes."""
    glats = np.linspace(90.0, -90.0, N_LAT, dtype=np.float64)
    glons = np.linspace(-180.0, 180.0, N_LON, endpoint=False, dtype=np.float64)
    return glats, glons


def _wrap_longitudes(lons: object) -> np.ndarray:
    """Map longitudes onto ``[-180, 180)``."""
    return ((np.asarray(lons, dtype=np.float64) + 180.0) % 360.0) - 180.0


def _build_run_entry(  # noqa: PLR0913
    model_key: str,
    cfg: Mapping[str, Any],
    *,
    run_type: str,
    init_time: str,
    lead_hours: Sequence[int],
    streams: Sequence[str],
    moment: datetime.datetime | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized run metadata dictionary for one model."""
    lead_list = [int(h) for h in lead_hours]
    stream_list = list(streams)
    entry: dict[str, Any] = {
        'id': cfg['dataset'],
        'type': run_type,
        'model': model_key,
        'title': cfg['title'],
        'source': SOURCE_LABELS[cfg['source']],
        'init_time': init_time,
        'lead_steps': len(lead_list),
        'lead_hours': lead_list,
        'streams': stream_list,
        'variables': [STREAM_VARIABLES[s] for s in stream_list],
        'mslp_offset_hpa': MSLP_OFFSET_HPA,
        'downloaded_utc': utc_now_str(moment),
    }
    if extra:
        entry.update(extra)
    return entry


# ---------------------------------------------------------------------------
# Temporal aggregation
# ---------------------------------------------------------------------------


def _validate_rate_leads(
    rates_arr: np.ndarray,
    in_list: list[int],
    out_list: list[int],
) -> None:
    """Validate shapes and monotonicity for ``aggregate_rates``."""
    if rates_arr.ndim < 1 or rates_arr.shape[0] != len(in_list):
        raise ValueError(
            f'rates has {rates_arr.shape[0] if rates_arr.ndim else 0} planes'
            f' but {len(in_list)} input leads were given.'
        )
    if len(in_list) > 1 and np.any(np.diff(in_list) <= 0):
        raise ValueError(f'in_leads must be strictly increasing, got {in_list}')
    if len(out_list) > 1 and np.any(np.diff(out_list) <= 0):
        raise ValueError(
            f'out_leads must be strictly increasing, got {out_list}'
        )
    if out_list and in_list and out_list[0] < in_list[0]:
        raise ValueError(
            f'Output lead {out_list[0]} h precedes first input lead'
            f' {in_list[0]} h'
        )


def _first_informative_plane(rates_arr: np.ndarray, n_in: int) -> np.ndarray:
    """Return the first rate plane after lead 0 with any finite cell."""
    for k in range(1, n_in):
        if np.isfinite(rates_arr[k]).any():
            return rates_arr[k]
    return rates_arr[0]


def aggregate_rates(
    rates: object,
    in_leads: Sequence[int],
    out_leads: Sequence[int],
) -> np.ndarray:
    """Compute mean rate over each output interval (previous lead, lead].

    ``rates[i]`` is the model's mean rate over ``(in_leads[i-1], in_leads[i]]``.
    Hourly GFS rain is averaged over each 3-hour step instead of sampling one
    hour in three. An output interval is only computed when the input steps
    cover it exactly (contiguous steps from the previous output lead to the
    lead); otherwise the plane is ``NaN``. ``NaN`` input cells propagate to the
    output through plain arithmetic. The first output lead has no preceding
    interval when it coincides with the first input lead: that plane is ``0.0``
    wherever the first informative input plane is finite and ``NaN`` elsewhere.

    Args:
      rates: Input rate array of shape ``(len(in_leads), ...)``.
      in_leads: Strictly increasing input lead hours (axis 0 of ``rates``).
      out_leads: Strictly increasing output lead hours.

    Returns:
      Float32 array of shape ``(len(out_leads),) + rates.shape[1:]``.

    Raises:
      ValueError: If the lead lists are inconsistent with ``rates`` or not
        strictly increasing, or an output lead precedes the first input lead.
    """
    rates_arr = np.asarray(rates, dtype=np.float32)
    in_list = [int(h) for h in in_leads]
    out_list = [int(h) for h in out_leads]
    _validate_rate_leads(rates_arr, in_list, out_list)
    plane_shape = rates_arr.shape[1:]
    out = np.full((len(out_list), *plane_shape), np.nan, dtype=np.float32)
    if not out_list or not in_list:
        return out

    reference = _first_informative_plane(rates_arr, len(in_list))
    prev = in_list[0]
    for j, lead in enumerate(out_list):
        if j == 0 and lead == prev:
            out[j] = np.where(
                np.isfinite(reference), np.float32(0.0), np.float32(np.nan)
            )
            continue
        steps = [i for i in range(1, len(in_list)) if prev < in_list[i] <= lead]
        covered = (
            bool(steps)
            and in_list[steps[0] - 1] == prev
            and in_list[steps[-1]] == lead
        )
        if covered:
            total = np.zeros(plane_shape, dtype=np.float32)
            for i in steps:
                total = total + rates_arr[i] * np.float32(
                    in_list[i] - in_list[i - 1]
                )
            out[j] = total / np.float32(lead - prev)
        prev = lead
    return out


# ---------------------------------------------------------------------------
# Spatial regridding and projected wind rotation onto the 0.25 deg viewer grid
# ---------------------------------------------------------------------------


def _axis_bin_matrix(
    src: object,
    targets: np.ndarray,
    *,
    periodic: bool,
) -> sparse.csr_matrix:
    """Build the ``(n_target, n_src)`` 0/1 map of one coordinate axis.

    When the source spacing is not coarser than the target spacing every source
    centre is assigned to the target cell that contains it (area binning) using
    ``floor(pos + 0.5)`` so half-cell grids never produce alternating stripes.
    When the source is coarser, each target centre picks the single source cell
    that contains it; target centres outside the source domain get no entry.
    """
    src_arr = np.asarray(src, dtype=np.float64).ravel()
    if src_arr.size == 0:
        raise ValueError('Source coordinate axis is empty.')
    if periodic:
        src_arr = _wrap_longitudes(src_arr)
    n_target = len(targets)
    t0 = float(targets[0])
    dt = float(targets[1] - targets[0])
    step = abs(dt)
    tol = 1e-6 * max(1.0, step)
    if src_arr.size < _MIN_COORD_SIZE:
        spacing = step
    else:
        spacing = float(np.median(np.abs(np.diff(np.sort(src_arr)))))

    if spacing <= step + tol:
        pos = (src_arr - t0) / dt
        idx = np.floor(pos + 0.5)
        if periodic:
            idx = np.mod(idx, n_target)
        ok = np.isfinite(pos) & (idx >= 0) & (idx < n_target)
        rows = idx[ok].astype(np.intp)
        cols = np.flatnonzero(ok)
    else:
        order = np.argsort(src_arr)
        sorted_src = src_arr[order]
        if periodic:
            ext = np.concatenate(
                [
                    sorted_src[-1:] - 360.0,
                    sorted_src,
                    sorted_src[:1] + 360.0,
                ]
            )
            ext_order = np.concatenate([order[-1:], order, order[:1]])
        else:
            ext, ext_order = sorted_src, order
        k = np.searchsorted(ext, targets)
        lo = np.clip(k - 1, 0, len(ext) - 1)
        hi = np.clip(k, 0, len(ext) - 1)
        d_lo = np.abs(targets - ext[lo])
        d_hi = np.abs(targets - ext[hi])
        best = np.where(d_hi < d_lo, hi, lo)
        ok = np.minimum(d_lo, d_hi) <= spacing / 2.0 + tol
        rows = np.flatnonzero(ok)
        cols = ext_order[best[ok]]
    return sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_target, src_arr.size),
    )


def _axis_totals(matrix: sparse.csr_matrix) -> np.ndarray:
    """Return the number of source entries mapped into each target row."""
    return np.asarray(matrix.sum(axis=1), dtype=np.float32).ravel()


def _binned_sums_counts(
    a_rows: sparse.csr_matrix,
    a_cols_t: sparse.csr_matrix,
    plane: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sums and finite counts of ``plane`` binned by axis matrices."""
    finite = np.isfinite(plane)
    vals = np.where(finite, plane, np.float32(0.0)).astype(np.float32)
    sums = np.asarray((a_rows @ vals) @ a_cols_t, dtype=np.float32)
    counts = np.asarray(
        (a_rows @ finite.astype(np.float32)) @ a_cols_t, dtype=np.float32
    )
    return sums, counts


def _finalize_binned(
    sums: np.ndarray,
    counts: np.ndarray,
    totals: np.ndarray,
    min_valid_fraction: float,
) -> np.ndarray:
    """Compute mean of binned values where enough cells are finite, else NaN."""
    enough = (totals > 0) & (counts > 0)
    enough &= counts >= (min_valid_fraction * totals - 1e-6)
    safe_counts = np.where(counts > 0, counts, np.float32(1.0))
    return np.where(enough, sums / safe_counts, np.float32(np.nan)).astype(
        np.float32
    )


def _resample_1d_rectilinear_to_global(
    planes: object,
    src_lats: object,
    src_lons: object,
    min_valid_fraction: float = MIN_VALID_RESAMPLE_FRACTION,
) -> np.ndarray:
    """Map ``(T, H_src, W_src)`` rectilinear planes onto ``(T, N_LAT, N_LON)``.

    Source longitudes may be given on ``[0, 360)`` or ``[-180, 180)`` and
    either axis may be ascending or descending. Finer source axes are averaged
    over the source centres falling inside each target cell; coarser axes pick
    the source cell containing the target centre. Target cells outside the
    source domain, or with fewer than ``min_valid_fraction`` finite
    contributing cells, are ``NaN``. Planes already on the viewer grid are
    returned unchanged.
    """
    arr = np.asarray(planes, dtype=np.float32)
    if arr.ndim == _MIN_RECTILINEAR_DIM:
        arr = arr[None]
    lats = np.asarray(src_lats, dtype=np.float64).ravel()
    lons = np.asarray(src_lons, dtype=np.float64).ravel()
    if (
        arr.ndim != _MIN_REGRID_DIM
        or arr.shape[1] != lats.size
        or arr.shape[2] != lons.size
    ):
        raise ValueError(
            f'planes shape {arr.shape} does not match {lats.size} latitudes x'
            f' {lons.size} longitudes.'
        )
    glats, glons = _global_grid_axes()
    if (
        arr.shape[1:] == (N_LAT, N_LON)
        and np.allclose(lats, glats, atol=1e-6)
        and np.allclose(_wrap_longitudes(lons), glons, atol=1e-6)
    ):
        return arr
    a_lat = _axis_bin_matrix(lats, glats, periodic=False)
    a_lon = _axis_bin_matrix(lons, glons, periodic=True)
    totals = np.outer(_axis_totals(a_lat), _axis_totals(a_lon)).astype(
        np.float32
    )
    if not totals.any():
        raise ValueError(
            'Source grid does not overlap the 0.25 deg global grid.'
        )
    a_lon_t = a_lon.T.tocsr()
    out = np.empty((arr.shape[0], N_LAT, N_LON), dtype=np.float32)
    for t in range(arr.shape[0]):
        sums, counts = _binned_sums_counts(a_lat, a_lon_t, arr[t])
        out[t] = _finalize_binned(sums, counts, totals, min_valid_fraction)
    return out


class _GridReprojector:
    """Area-binning map from a 2-D (projected) grid onto the viewer grid.

    Every source cell is assigned to the 0.25 deg target cell containing its
    centre; a target cell holds the mean of its finite source cells, or ``NaN``
    when fewer than ``min_valid_fraction`` of them are finite or when no source
    cell maps into it (outside the regional domain).
    """

    def __init__(
        self,
        lat2d: object,
        lon2d: object,
        min_valid_fraction: float = MIN_VALID_RESAMPLE_FRACTION,
    ):
        """Build the sparse area-binning operator from 2-D lat/lon grids."""
        lat = np.asarray(lat2d, dtype=np.float64)
        lon = np.asarray(lon2d, dtype=np.float64)
        if lat.ndim != _MIN_RECTILINEAR_DIM or lat.shape != lon.shape:
            raise ValueError(
                f'latitude {lat.shape} and longitude {lon.shape} must be equal'
                ' 2-D arrays.'
            )
        self.source_shape: tuple[int, int] = (
            int(lat.shape[0]),
            int(lat.shape[1]),
        )
        flat_lat = lat.ravel()
        flat_lon = _wrap_longitudes(lon.ravel())
        row = np.floor((90.0 - flat_lat) / GRID_DEG + 0.5)
        col = np.mod(np.floor((flat_lon + 180.0) / GRID_DEG + 0.5), N_LON)
        ok = np.isfinite(flat_lat) & np.isfinite(flat_lon)
        ok &= (row >= 0) & (row < N_LAT)
        cells = (row[ok] * N_LON + col[ok]).astype(np.intp)
        self._matrix = sparse.csr_matrix(
            (
                np.ones(cells.size, dtype=np.float32),
                (cells, np.flatnonzero(ok)),
            ),
            shape=(N_LAT * N_LON, flat_lat.size),
        )
        self._totals = _axis_totals(self._matrix)
        if not self._totals.any():
            raise ValueError(
                'No source cell of the projected grid maps onto the global'
                ' grid.'
            )
        self.valid_mask: np.ndarray = (self._totals > 0).reshape(N_LAT, N_LON)
        self._min_valid_fraction = float(min_valid_fraction)

    def apply(self, planes: object) -> np.ndarray:
        """Reproject ``(..., H, W)`` planes to ``(..., N_LAT, N_LON)``."""
        arr = np.asarray(planes, dtype=np.float32)
        if (
            arr.ndim < _MIN_RECTILINEAR_DIM
            or tuple(arr.shape[-2:]) != self.source_shape
        ):
            raise ValueError(
                f'planes shape {arr.shape} does not end with'
                f' {self.source_shape}.'
            )
        flat = arr.reshape(-1, self.source_shape[0] * self.source_shape[1])
        out = np.empty((flat.shape[0], N_LAT * N_LON), dtype=np.float32)
        for t in range(flat.shape[0]):
            finite = np.isfinite(flat[t])
            vals = np.where(finite, flat[t], np.float32(0.0)).astype(np.float32)
            sums = np.asarray(self._matrix @ vals, dtype=np.float32)
            counts = np.asarray(
                self._matrix @ finite.astype(np.float32), dtype=np.float32
            )
            out[t] = _finalize_binned(
                sums, counts, self._totals, self._min_valid_fraction
            )
        return out.reshape((*arr.shape[:-2], N_LAT, N_LON))


def _parse_crs_from_attrs(attrs: Mapping[str, Any]) -> pyproj.CRS | None:
    """Attempt to construct a ``pyproj.CRS`` from CF or WKT/PROJ4 attrs."""
    for key in ('crs_wkt', 'spatial_ref', 'crs', 'proj4'):
        val = attrs.get(key)
        if isinstance(val, str) and val.strip():
            with contextlib.suppress(pyproj.exceptions.CRSError, ValueError):
                return pyproj.CRS.from_user_input(val)
    if 'grid_mapping_name' in attrs:
        with contextlib.suppress(pyproj.exceptions.CRSError, ValueError):
            return pyproj.CRS.from_cf(dict(attrs))
    return None


def _extract_projected_wind_crs(
    ds: xr.Dataset, model_key: str
) -> pyproj.CRS | None:
    """Return the projected CRS for 2-D grid-relative winds, or None."""
    if ds['latitude'].ndim != _MIN_RECTILINEAR_DIM:
        return None
    u_var = STREAM_VARIABLES['u10']
    if u_var in ds and ds[u_var].attrs.get('GRIB_uvRelativeToGrid') == 0:
        return None

    candidate_names: list[str] = []
    if u_var in ds:
        gm = ds[u_var].attrs.get('grid_mapping')
        if isinstance(gm, str) and gm:
            candidate_names.append(gm)
    candidate_names.append('spatial_ref')

    for name in candidate_names:
        if name in ds.variables:
            crs = _parse_crs_from_attrs(ds.variables[name].attrs)
            if crs is not None and crs.is_projected:
                return crs

    crs = _parse_crs_from_attrs(ds.attrs)
    if crs is not None and crs.is_projected:
        return crs
    if model_key == 'noaa_hrrr':
        return pyproj.CRS.from_proj4(_HRRR_LCC_PROJ4)
    return None


def _meridian_convergence_cos_sin(
    crs: pyproj.CRS,
    lat2d: object,
    lon2d: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cos(alpha), sin(alpha))`` of meridian convergence on 2-D grid.

    For a projected grid with meridian convergence ``alpha`` (degrees from
    ``pyproj.Proj(crs).get_factors(lon, lat).meridian_convergence``), the
    projected grid basis vectors in ``(East, North)`` are
    ``e_x = (cos(alpha), -sin(alpha))`` and ``e_y = (sin(alpha), cos(alpha))``.
    """
    lat_arr = np.asarray(lat2d, dtype=np.float64)
    lon_arr = np.asarray(lon2d, dtype=np.float64)
    proj = pyproj.Proj(crs)
    conv_deg = np.asarray(
        proj.get_factors(lon_arr, lat_arr).meridian_convergence,
        dtype=np.float64,
    )
    alpha_rad = np.deg2rad(conv_deg)
    return (
        np.cos(alpha_rad).astype(np.float32),
        np.sin(alpha_rad).astype(np.float32),
    )


def _rotate_grid_winds_to_earth(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    cos_alpha: np.ndarray,
    sin_alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate grid-relative ``(u_grid, v_grid)`` to Earth ``(u_east, v_north)``.

    Uses ``u_east = u_grid * cos(alpha) + v_grid * sin(alpha)`` and
    ``v_north = -u_grid * sin(alpha) + v_grid * cos(alpha)``.
    """
    u_east = (u_grid * cos_alpha + v_grid * sin_alpha).astype(
        np.float32, copy=False
    )
    v_north = (-u_grid * sin_alpha + v_grid * cos_alpha).astype(
        np.float32, copy=False
    )
    return u_east, v_north


# ---------------------------------------------------------------------------
# Completeness checks
# ---------------------------------------------------------------------------


def _finite_counts(planes: np.ndarray) -> np.ndarray:
    """Return the number of finite cells in every plane of ``planes``."""
    return np.isfinite(planes).reshape(planes.shape[0], -1).sum(axis=1)


def is_plane_complete(
    planes: object,
    stream: str,
    max_deficit_fraction: float = _MAX_PLANE_DEFICIT_FRACTION,
) -> bool:
    """Check that every lead plane of a stream has been populated upstream.

    The reference plane is the first plane for non-precipitation streams and
    the first plane after lead 0 for precipitation (rate fields are ``NaN`` at
    lead 0 upstream). Every later plane must hold at least
    ``(1 - max_deficit_fraction)`` times the finite cells of the reference.
    """
    arr = np.asarray(planes)
    if arr.ndim < _MIN_RECTILINEAR_DIM or arr.shape[0] == 0:
        return False
    counts = _finite_counts(arr)
    start = 1 if (stream == 'precip' and arr.shape[0] > 1) else 0
    reference = counts[start]
    if reference == 0:
        return False
    return bool(
        np.all(counts[start:] >= (1.0 - max_deficit_fraction) * reference)
    )


def _first_deficient_lead(
    planes: np.ndarray,
    leads: Sequence[int],
    reference_count: int,
    start: int,
) -> int | None:
    """Return the first lead whose plane has too few finite cells, or None."""
    counts = _finite_counts(planes)
    threshold = (1.0 - _MAX_PLANE_DEFICIT_FRACTION) * reference_count
    for i in range(start, len(leads)):
        if counts[i] < threshold:
            return int(leads[i])
    return None


# ---------------------------------------------------------------------------
# Run directory layout, metadata, and process locking
# ---------------------------------------------------------------------------


def _resolve_contained_run_dir(
    runs_dir: Path, runs_root: Path, run_name: str
) -> Path | None:
    """Return resolved run dir under ``runs_root`` if valid, else None/raise."""
    validate_safe_path_segment(run_name, label='run_name')
    candidate = runs_dir / run_name
    if is_link_or_junction(candidate):
        raise ValueError(
            f'Run directory {run_name!r} resolves outside {runs_root}:'
            f' symlink target refused ({candidate})'
        )
    if not candidate.is_dir():
        return None
    resolved = candidate.resolve()
    if resolved.parent != runs_root:
        raise ValueError(
            f'Run directory {run_name!r} resolves outside {runs_root}:'
            f' {resolved}'
        )
    return resolved


def current_run_dir(data_dir: str | Path) -> Path | None:
    """Return the resolved active run dir inside '<data_dir>/runs', or None."""
    root = require_data_dir(data_dir)
    runs_dir = root / 'runs'
    if is_link_or_junction(runs_dir) or not runs_dir.is_dir():
        return None
    runs_root = runs_dir.resolve()

    pointer = root / _CURRENT_POINTER_FILE
    raw_pointer = _read_bounded_nofollow_bytes(
        pointer, max_bytes=_MAX_POINTER_BYTES
    )
    if raw_pointer is not None:
        run_name = raw_pointer.decode('utf-8').strip()
        if not run_name:
            return None
        return _resolve_contained_run_dir(runs_dir, runs_root, run_name)

    link = root / 'current'
    if link.is_dir():
        resolved = link.resolve()
        if resolved.parent != runs_root:
            raise ValueError(
                f"'current' resolves outside {runs_root}: {resolved}"
            )
        if is_link_or_junction(runs_dir / resolved.name):
            raise ValueError(
                f'Run directory {resolved.name!r} must not be a symlink.'
            )
        return resolved
    return None


def _parse_lead_hours(raw_lead_hours: object) -> list[int] | None:
    """Return validated list of integer lead hours, or None if malformed."""
    if not isinstance(raw_lead_hours, list) or not raw_lead_hours:
        return None
    parsed: list[int] = []
    for hour in raw_lead_hours:
        if isinstance(hour, bool):
            return None
        try:
            parsed.append(int(hour))
        except (TypeError, ValueError):
            return None
    return parsed


def load_run_metadata(
    target_dir: str | Path,
) -> dict[str, dict[str, Any]]:
    """Read archived-run metadata (init time, lead steps) keyed by model."""
    folder = require_data_dir(target_dir)
    meta = _read_json_object_tolerant(folder / RUN_METADATA_FILE)
    if not meta:
        return {}
    datasets = meta.get('datasets')
    if not isinstance(datasets, dict):
        return {}
    runs: dict[str, dict[str, Any]] = {}
    for dataset_key, dataset in datasets.items():
        if not isinstance(dataset, dict):
            continue
        model_key = dataset.get('model') or RUN_DATASET_TO_MODEL.get(
            dataset_key
        )
        if (
            not isinstance(model_key, str)
            or model_key not in SUPPORTED_MODELS
            or not dataset.get('init_time')
        ):
            continue
        init_time = str(dataset['init_time'])
        if not init_time.endswith('Z'):
            init_time += 'Z'
        raw_steps = dataset.get('lead_steps')
        try:
            lead_steps = (
                int(raw_steps)
                if raw_steps is not None and not isinstance(raw_steps, bool)
                else 0
            )
        except (TypeError, ValueError):
            lead_steps = 0
        raw_offset = dataset.get('mslp_offset_hpa', MSLP_OFFSET_HPA)
        try:
            mslp_offset = (
                float(raw_offset)
                if not isinstance(raw_offset, bool)
                else MSLP_OFFSET_HPA
            )
        except (TypeError, ValueError):
            mslp_offset = MSLP_OFFSET_HPA
        runs[model_key] = {
            'init_time': init_time,
            'lead_steps': lead_steps,
            'lead_hours': _parse_lead_hours(dataset.get('lead_hours')),
            'downloaded_utc': (
                dataset.get('downloaded_utc') or meta.get('last_updated_utc')
            ),
            'title': dataset.get('title'),
            'source': dataset.get('source'),
            'mslp_offset_hpa': mslp_offset,
        }
    return runs


def list_available_runs(data_dir: str | Path) -> list[dict[str, Any]]:
    """List completed non-symlink forecast runs under '<data_dir>/runs'."""
    root = require_data_dir(data_dir)
    runs_dir = root / 'runs'
    if is_link_or_junction(runs_dir) or not runs_dir.is_dir():
        return []
    runs_root = runs_dir.resolve()
    active = current_run_dir(root)
    results: list[dict[str, Any]] = []
    for item in sorted(runs_dir.iterdir()):
        if (
            is_link_or_junction(item)
            or not item.is_dir()
            or item.name.endswith('.partial')
        ):
            continue
        resolved = item.resolve()
        if resolved.parent != runs_root:
            continue
        results.append(
            {
                'run_name': item.name,
                'path': str(resolved),
                'is_current': active is not None and resolved == active,
                'models': load_run_metadata(resolved),
            }
        )
    return results


def read_sync_status(data_dir: str | Path) -> dict[str, Any]:
    """Read ``sync_status.json`` from ``data_dir`` if present and valid."""
    root = require_data_dir(data_dir)
    return _read_json_object_tolerant(root / SYNC_STATUS_FILE) or {}


def _has_allowed_streams(model_key: str, raw_streams: object) -> bool:
    """Return True if ``raw_streams`` is a valid allowlisted stream sequence."""
    if not isinstance(raw_streams, (list, tuple)) or not raw_streams:
        return False
    allowed = set(DYNAMICAL_MODELS[model_key]['streams'])
    return all(isinstance(s, str) and s in allowed for s in raw_streams)


def current_models_metadata(
    data_dir: str | Path,
) -> tuple[Path | None, dict[str, dict[str, Any]]]:
    """Return ``(active_run_dir, model_key -> dataset entry)`` of active run."""
    root = require_data_dir(data_dir)
    run_dir = current_run_dir(root)
    meta = (
        _read_json_object_tolerant(run_dir / RUN_METADATA_FILE)
        if run_dir
        else None
    )
    models: dict[str, dict[str, Any]] = {}
    datasets = (meta or {}).get('datasets')
    if not isinstance(datasets, dict):
        return run_dir, models
    for entry in datasets.values():
        if not isinstance(entry, dict):
            continue
        model_key = entry.get('model')
        if (
            not isinstance(model_key, str)
            or model_key not in SUPPORTED_MODELS
            or model_key not in DYNAMICAL_MODELS
        ):
            continue
        entry_id = entry.get('id')
        if not isinstance(entry_id, str) or not entry_id.strip():
            logger.warning(
                'Ignoring %s metadata entry with invalid id: %r',
                model_key,
                entry_id,
            )
            continue
        raw_streams = entry.get('streams')
        if raw_streams is not None and not _has_allowed_streams(
            model_key, raw_streams
        ):
            logger.warning(
                'Ignoring %s metadata entry with disallowed streams: %r',
                model_key,
                raw_streams,
            )
            continue
        models[model_key] = dict(entry)
    return run_dir, models


def _write_current_pointer(root: Path, run_name: str) -> Path:
    """Atomically write the ``CURRENT`` fallback pointer file."""
    pointer = root / _CURRENT_POINTER_FILE
    if is_link_or_junction(pointer):
        raise ValueError(f'Refusing to overwrite symlink pointer: {pointer}')
    with atomic_write_path(pointer, suffix='.tmp') as tmp:
        tmp.write_text(f'{run_name}\n', encoding='utf-8')
    return pointer


def _validate_swap_target(root: Path, run_name: str) -> None:
    """Validate that ``runs/<run_name>`` is a real contained directory."""
    runs_dir = root / 'runs'
    if is_link_or_junction(runs_dir):
        raise ValueError(f'Runs directory must not be a symlink: {runs_dir}')
    runs_root = runs_dir.resolve()
    if _resolve_contained_run_dir(runs_dir, runs_root, run_name) is None:
        raise FileNotFoundError(
            f'Run directory does not exist: {runs_dir / run_name}'
        )


def _replace_current_link(
    root: Path, tmp: Path, current_link: Path, run_name: str
) -> None:
    """Atomically move ``tmp`` onto ``current_link`` with Windows fallback."""
    replaced = False
    try:
        try:
            tmp.replace(current_link)
            replaced = True
        except OSError:
            if os.name != 'nt':
                raise
            # Windows cannot atomically overwrite an existing directory
            # symlink. Publish an atomic CURRENT pointer first so concurrent
            # readers never see a gap, then swap the symlink.
            _write_current_pointer(root, run_name)
            if os.path.lexists(current_link):
                current_link.unlink()
            tmp.replace(current_link)
            replaced = True
    finally:
        if not replaced:
            with contextlib.suppress(OSError):
                tmp.unlink()


def swap_current_symlink(data_dir: str | Path, run_name: str) -> Path:
    """Atomically repoint '<data_dir>/current' (or ``CURRENT``) to a run.

    On POSIX this always performs an atomic symlink replace and never unlinks
    ``current`` before ``replace()``. When creating a symlink raises
    ``OSError`` (for example Windows ``WinError 1314`` without symlink
    privileges), an atomic ``CURRENT`` pointer file is written instead.

    Args:
      data_dir: Explicit local root directory of downloaded runs.
      run_name: Safe name of an existing directory under '<data_dir>/runs'.

    Returns:
      Path of the 'current' symlink or the fallback 'CURRENT' pointer file.

    Raises:
      ValueError: If ``run_name`` fails safe-name validation or escapes
        ``<data_dir>/runs``.
      FileNotFoundError: If 'runs/<run_name>' is not an existing directory.
    """
    root = require_data_dir(data_dir)
    _validate_swap_target(root, run_name)

    current_link = root / 'current'
    pointer = root / _CURRENT_POINTER_FILE
    tmp = root / f'current.{_atomic_temp_suffix()}'
    try:
        tmp.symlink_to(Path('runs') / run_name, target_is_directory=True)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink()
        pointer_path = _write_current_pointer(root, run_name)
        if os.path.lexists(current_link):
            with contextlib.suppress(OSError):
                current_link.unlink()
        return pointer_path

    _replace_current_link(root, tmp, current_link, run_name)
    if pointer.exists() and not is_link_or_junction(pointer):
        with contextlib.suppress(OSError):
            pointer.unlink()
    return current_link


def _is_verified_run_dir(path: Path, runs_root: Path) -> bool:
    """Return True if ``path`` is a real completed weather-run directory."""
    if (
        is_link_or_junction(path)
        or not path.is_dir()
        or path.name.endswith('.partial')
    ):
        return False
    resolved = path.resolve()
    if resolved.parent != runs_root:
        return False
    meta_file = path / RUN_METADATA_FILE
    return not is_link_or_junction(meta_file) and meta_file.is_file()


def prune_old_runs(
    data_dir: str | Path,
    keep_previous: int = KEEP_PREVIOUS_RUNS,
) -> None:
    """Delete superseded verified weather runs, keeping current and recent.

    Only directories directly under ``<data_dir>/runs`` that contain a regular
    ``latest_dynamical_meta.json`` file are considered; staging directories
    (``*.partial``), symlinks, and arbitrary user directories are never
    touched.
    """
    root = require_data_dir(data_dir)
    runs_dir = root / 'runs'
    if is_link_or_junction(runs_dir) or not runs_dir.is_dir():
        return
    runs_root = runs_dir.resolve()
    current = current_run_dir(root)
    finished = sorted(
        p.name for p in runs_dir.iterdir() if _is_verified_run_dir(p, runs_root)
    )
    keep = set(finished[-(max(0, keep_previous) + 1) :])
    for name in finished:
        path = runs_dir / name
        if name in keep or (current is not None and path.resolve() == current):
            continue
        with contextlib.suppress(OSError):
            _safe_rmtree(path, root=runs_dir)


def _pid_is_alive(pid: int) -> bool:
    """Return whether ``pid`` currently exists as a running process."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    return bool(psutil.pid_exists(pid))


def _read_lock_pid(lock_path: Path) -> int | None:
    """Read the integer PID recorded in a non-symlink lockfile, or None."""
    try:
        raw = _read_bounded_nofollow_bytes(
            lock_path, max_bytes=_MAX_LOCK_FILE_BYTES
        )
    except (OSError, ValueError):
        return None
    if not raw:
        return None
    try:
        text = raw.decode('utf-8').strip()
    except UnicodeDecodeError:
        return None
    return int(text) if text.isascii() and text.isdigit() else None


def _is_atomic_lock_stale(lock_path: Path, now_epoch: float) -> bool:
    """Return True when an O_EXCL lockfile belongs to a dead or expired PID."""
    if is_link_or_junction(lock_path):
        raise OSError(errno.ELOOP, 'Refusing symlink lockfile', str(lock_path))
    try:
        age_s = now_epoch - lock_path.stat().st_mtime
    except OSError:
        return False
    pid = _read_lock_pid(lock_path)
    if pid is not None:
        if not _pid_is_alive(pid):
            return True
        return age_s >= _STALE_LOCK_MAX_AGE_S
    return age_s < 0.0 or age_s >= _STALE_LOCK_MAX_AGE_S


def _open_regular_lock_fd(lock_path: Path) -> int:
    """Open ``lock_path`` without following symlinks and verify regular file."""
    try:
        return open_nofollow_regular_fd(
            lock_path, flags=os.O_CREAT | os.O_RDWR, mode=0o600
        )
    except ValueError as exc:
        err_no = errno.ELOOP if is_link_or_junction(lock_path) else errno.EINVAL
        raise OSError(err_no, str(exc), str(lock_path)) from exc


@contextlib.contextmanager
def _acquire_fcntl_lock(
    lock_path: Path,
    fcntl_mod: Any,  # noqa: ANN401
) -> Iterator[bool]:
    """Acquire a non-blocking exclusive ``fcntl.flock`` lock."""
    fd = _open_regular_lock_fd(lock_path)
    try:
        fcntl_mod.flock(fd, fcntl_mod.LOCK_EX | fcntl_mod.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        yield False
        return
    except OSError:
        os.close(fd)
        raise
    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f'{os.getpid()}\n'.encode('ascii'))
        yield True
    finally:
        with contextlib.suppress(OSError):
            fcntl_mod.flock(fd, fcntl_mod.LOCK_UN)
        os.close(fd)


@contextlib.contextmanager
def _acquire_msvcrt_lock(
    lock_path: Path,
    msvcrt_mod: Any,  # noqa: ANN401
) -> Iterator[bool]:
    """Acquire a non-blocking exclusive ``msvcrt.locking`` lock on Windows."""
    fd = _open_regular_lock_fd(lock_path)
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt_mod.locking(fd, msvcrt_mod.LK_NBLCK, 1)
    except OSError:
        os.close(fd)
        yield False
        return
    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f'{os.getpid()}\n'.encode('ascii'))
        yield True
    finally:
        with contextlib.suppress(OSError):
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt_mod.locking(fd, msvcrt_mod.LK_UNLCK, 1)
        os.close(fd)


@contextlib.contextmanager
def _acquire_atomic_lockfile(
    lock_path: Path, now_epoch: float
) -> Iterator[bool]:
    """Fallback ``O_CREAT | O_EXCL`` lockfile with symlink and stale checks."""
    acquired_fd: int | None = None
    open_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    for _ in range(_LOCK_RETRY_ATTEMPTS):
        try:
            acquired_fd = open_nofollow_regular_fd(
                lock_path, flags=open_flags, mode=0o600
            )
            break
        except ValueError as exc:
            err_no = (
                errno.ELOOP if is_link_or_junction(lock_path) else errno.EINVAL
            )
            raise OSError(err_no, str(exc), str(lock_path)) from exc
        except FileExistsError:
            if _is_atomic_lock_stale(lock_path, now_epoch):
                with contextlib.suppress(OSError):
                    lock_path.unlink()
                continue
            yield False
            return
    if acquired_fd is None:
        yield False
        return
    try:
        os.write(acquired_fd, f'{os.getpid()}\n'.encode('ascii'))
        os.close(acquired_fd)
        acquired_fd = None
        yield True
    finally:
        if acquired_fd is not None:
            with contextlib.suppress(OSError):
                os.close(acquired_fd)
        if not is_link_or_junction(lock_path):
            with contextlib.suppress(OSError):
                lock_path.unlink()


@contextlib.contextmanager
def _sync_lock(root: Path, now_epoch: float) -> Iterator[bool]:
    """Acquire an exclusive non-blocking OS/atomic lockfile for ``root``.

    Uses ``fcntl.flock`` on POSIX, ``msvcrt.locking`` on Windows, and falls
    back to an atomic ``O_CREAT | O_EXCL`` lockfile elsewhere. Rejects symlink
    or non-regular lockfiles on every backend.
    """
    lock_path = root / _SYNC_LOCK_FILENAME
    if _fcntl is not None:
        with _acquire_fcntl_lock(lock_path, _fcntl) as acquired:
            yield acquired
        return
    if sys.platform == 'win32' and _msvcrt is not None:
        with _acquire_msvcrt_lock(lock_path, _msvcrt) as acquired:
            yield acquired
        return
    with _acquire_atomic_lockfile(lock_path, now_epoch) as acquired:
        yield acquired


# ---------------------------------------------------------------------------
# dynamical.org forecast and analysis datasets
# ---------------------------------------------------------------------------


def _read_bounded_bytes_with_deadline(
    resp: Any,  # noqa: ANN401
    *,
    max_bytes: int,
    deadline: float,
    req_timeout: float,
    href: str,
) -> bytes:
    """Read bounded response bytes while enforcing a monotonic deadline."""
    if time.monotonic() > deadline:
        raise TimeoutError(
            f'STAC request timed out after {req_timeout:g}s while reading'
            f' {href!r}.'
        )
    if not callable(getattr(resp, 'iter_content', None)):
        return read_bounded_bytes(resp, max_bytes=max_bytes)

    class _DeadlineResponse:
        """Response proxy enforcing ``deadline`` on each streamed chunk."""

        headers = getattr(resp, 'headers', {})

        @property
        def content(self) -> Any:  # noqa: ANN401
            """Lazily forward ``resp.content`` when streaming is unused."""
            return getattr(resp, 'content', None)

        @staticmethod
        def iter_content(chunk_size: int = 65536) -> Iterator[bytes]:
            """Yield response chunks while checking ``deadline``."""
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f'STAC request timed out after {req_timeout:g}s while'
                        f' streaming {href!r}.'
                    )
                yield chunk

    return read_bounded_bytes(_DeadlineResponse(), max_bytes=max_bytes)  # type: ignore[arg-type]


def open_dynamical_catalog(
    catalog_url: str = STAC_CATALOG_URL,
    *,
    timeout: float = DEFAULT_STAC_TIMEOUT_S,
) -> Any:  # noqa: ANN401
    """Open the dynamical.org STAC catalog over public HTTPS with timeouts."""
    req_timeout = validate_timeout(timeout, label='timeout')
    validated_catalog = validate_public_https_url(catalog_url)

    try:
        import pystac  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            'pystac is required to open the dynamical.org STAC catalog.'
            f' Install it with `{_DYNAMICAL_INSTALL_HINT}`.'
        ) from exc

    pystac_version = getattr(pystac, '__version__', 'unknown')

    class _TimeoutHttpsStacIO(pystac.StacIO):
        """Read-only StacIO enforcing public HTTPS, redirects, & size caps."""

        @override
        def read_text(
            self,
            source: Any,
            *args: object,
            **kwargs: object,
        ) -> str:
            """Fetch STAC JSON text over public HTTPS within a wall deadline."""
            del args, kwargs
            href = str(os.fspath(source))
            current_url = validate_public_https_url(href)
            req_headers = {
                'User-Agent': f'OpenHydroNet/2.0 pystac/{pystac_version}',
                **getattr(self, 'headers', {}),
            }
            deadline = time.monotonic() + req_timeout
            with build_http_session(
                mount_http=False, disable_redirects=True
            ) as session:
                for _ in range(_STAC_MAX_REDIRECTS + 1):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(
                            f'STAC request timed out after {req_timeout:g}s'
                            f' while fetching {href!r}.'
                        )
                    with session.get(
                        current_url,
                        headers=req_headers,
                        timeout=remaining,
                        stream=True,
                        allow_redirects=False,
                    ) as resp:
                        if resp.status_code in _REDIRECT_STATUS_CODES:
                            location = resp.headers.get('Location')
                            if not location:
                                raise ValueError(
                                    f'Redirect ({resp.status_code}) missing'
                                    f' Location header from {current_url!r}.'
                                )
                            next_url = urllib.parse.urljoin(
                                current_url, str(location)
                            )
                            current_url = validate_public_https_url(next_url)
                            continue
                        resp.raise_for_status()
                        if resp.url and resp.url != current_url:
                            validate_public_https_url(resp.url)
                        raw = _read_bounded_bytes_with_deadline(
                            resp,
                            max_bytes=_STAC_MAX_RESPONSE_BYTES,
                            deadline=deadline,
                            req_timeout=req_timeout,
                            href=href,
                        )
                        return raw.decode(resp.encoding or 'utf-8')
            raise ValueError(
                f'Too many redirects (>{_STAC_MAX_REDIRECTS}) while fetching'
                f' {href!r}.'
            )

        @override
        def write_text(
            self,
            dest: Any,
            txt: str,
            *args: object,
            **kwargs: object,
        ) -> None:
            """Refuse writes because the dynamical.org client is read-only."""
            del dest, txt, args, kwargs
            raise NotImplementedError('dynamical.org STAC client is read-only.')

    return pystac.Catalog.from_file(
        validated_catalog, stac_io=_TimeoutHttpsStacIO()
    )


def open_dynamical_dataset(
    catalog: Any,  # noqa: ANN401
    dataset_id: str,
) -> xr.Dataset:
    """Open an Icechunk Zarr store for a dynamical.org dataset.

    Callers must close the returned ``xarray.Dataset`` when finished (for
    example via ``with open_dynamical_dataset(...) as ds:`` or calling
    ``ds.close()`` in a ``finally`` block).
    """
    try:
        import icechunk  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            'icechunk is required to open dynamical.org datasets.'
            f' Install it with `{_DYNAMICAL_INSTALL_HINT}`.'
        ) from exc

    collection = catalog.get_child(dataset_id)
    if collection is None:
        raise ValueError(f'{dataset_id} is not in {STAC_CATALOG_URL}')
    href = validate_public_https_url(collection.assets['icechunk-https'].href)
    opts = {
        'timeout': f'{int(DEFAULT_STAC_TIMEOUT_S)}s',
        'connect_timeout': f'{_DEFAULT_CONNECT_TIMEOUT_S}s',
    }
    try:
        storage = icechunk.http_storage(href, opts=opts)
    except TypeError as exc:
        msg = str(exc).lower()
        if 'opts' not in msg and 'keyword' not in msg:
            raise
        logger.warning(
            'icechunk.http_storage does not support timeout opts (%s);'
            ' opening %s without explicit HTTP timeouts.',
            exc,
            dataset_id,
        )
        storage = icechunk.http_storage(href)
    repo = icechunk.Repository.open(storage)
    return xr.open_zarr(repo.readonly_session('main').store, chunks=None)


@dataclasses.dataclass(frozen=True)
class _AnalysisWindow:
    """Trailing 10-day window of a sub-hourly analysis store in 3 h bins."""

    init_time: np.datetime64
    lead_hours: tuple[int, ...]
    frame_minutes: int
    frame_indices: np.ndarray


def _analysis_window(times: object) -> _AnalysisWindow:
    """Derive UTC-aligned 3 h bins over the trailing 10 days of ``times``."""
    t = np.asarray(times).astype('datetime64[m]')
    if t.size < _MIN_ANALYSIS_STEPS:
        raise ValueError('Analysis dataset needs at least two time steps.')
    diffs = np.diff(t[-min(t.size, 49) :]) / np.timedelta64(1, 'm')
    frame_minutes = int(np.median(diffs))
    step_minutes = STEP_HOURS * _MINUTES_PER_HOUR
    if frame_minutes <= 0 or step_minutes % frame_minutes != 0:
        raise ValueError(
            f'Analysis time step of {frame_minutes} min does not divide'
            f' {STEP_HOURS} h.'
        )
    frames_per_step = step_minutes // frame_minutes
    step = np.timedelta64(STEP_HOURS, 'h')
    frame = np.timedelta64(frame_minutes, 'm')
    epoch = np.datetime64('1970-01-01T00:00', 'm')
    last_end = t[-1] + frame
    last_bin_end = epoch + ((last_end - epoch) // step) * step
    init_time = last_bin_end - np.timedelta64(MAX_LEAD_HOURS, 'h')
    lead_hours = tuple(range(0, MAX_LEAD_HOURS + 1, STEP_HOURS))
    n_bins = len(lead_hours) - 1
    bin_starts = init_time + np.arange(n_bins) * step
    expected = bin_starts[:, None] + np.arange(frames_per_step) * frame
    flat = expected.ravel()
    pos = np.clip(np.searchsorted(t, flat), 0, t.size - 1)
    found = t[pos] == flat
    indices = np.where(found, pos, -1).reshape(n_bins, frames_per_step)
    return _AnalysisWindow(
        init_time=init_time,
        lead_hours=lead_hours,
        frame_minutes=frame_minutes,
        frame_indices=indices.astype(np.int64),
    )


def latest_init_time_str(ds: xr.Dataset) -> str:
    """Return the latest init_time (or analysis window start) as ISO-8601."""
    if 'init_time' in ds:
        return _iso_seconds(ds['init_time'].to_numpy()[-1])
    return _iso_seconds(_analysis_window(ds['time'].to_numpy()).init_time)


def _stack_expected_frames(
    block: np.ndarray, rel_indices: np.ndarray, present: np.ndarray
) -> np.ndarray:
    """Arrange a contiguous time block as ``(n_bins, frames, rows, cols)``."""
    n_bins, frames = rel_indices.shape
    flat_idx = rel_indices.ravel()
    flat_present = present.ravel()
    if flat_present.all() and np.array_equal(
        flat_idx, np.arange(n_bins * frames)
    ):
        return block.reshape((n_bins, frames, *block.shape[1:]))
    stack = np.full((n_bins * frames, *block.shape[1:]), np.nan, np.float32)
    stack[flat_present] = block[flat_idx[flat_present]]
    return stack.reshape((n_bins, frames, *block.shape[1:]))


def _accumulate_analysis_bands(  # noqa: PLR0913, PLR0917
    da: xr.DataArray,
    a_lat: sparse.csr_matrix,
    a_lon_t: sparse.csr_matrix,
    frame_idx: np.ndarray,
    present: np.ndarray,
    complete_bins: Sequence[int],
    n_rows: int,
    band_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Read an analysis DataArray in latitude bands and bin onto viewer grid."""
    lo = int(frame_idx[present].min())
    hi = int(frame_idx[present].max()) + 1
    rel_idx = frame_idx - lo
    sums = np.zeros((len(complete_bins), N_LAT, N_LON), dtype=np.float32)
    counts = np.zeros((len(complete_bins), N_LAT, N_LON), dtype=np.uint16)
    step = max(1, band_rows)
    for r0 in range(0, n_rows, step):
        r1 = min(n_rows, r0 + step)
        band_matrix = a_lat[:, r0:r1]
        touched = np.flatnonzero(band_matrix.getnnz(axis=1) > 0)
        if touched.size == 0:
            continue
        i0, i1 = int(touched[0]), int(touched[-1]) + 1
        a_sub = band_matrix[i0:i1]
        block = np.asarray(
            da.isel(time=slice(lo, hi), latitude=slice(r0, r1)).values,
            dtype=np.float32,
        )
        stack = _stack_expected_frames(block, rel_idx, present)
        means = stack.mean(axis=1)
        del block, stack
        for slot, k in enumerate(complete_bins):
            band_sums, band_counts = _binned_sums_counts(
                a_sub, a_lon_t, means[k]
            )
            sums[slot, i0:i1] += band_sums
            counts[slot, i0:i1] += np.rint(band_counts).astype(np.uint16)
        del means
    return sums, counts


def _extract_dynamical_analysis_streams(  # noqa: PLR0913, PLR0917
    ds: xr.Dataset,
    model_key: str,
    cfg: Mapping[str, Any],
    out_dir: Path,
    log: Callable[[str], None] | None = None,
    band_rows: int = _ANALYSIS_BAND_ROWS,
    moment: datetime.datetime | None = None,
) -> tuple[dict[str, Any] | None, IncompleteRunError | None]:
    """Extract trailing 10-day 3-hourly precipitation from an analysis store."""
    log_fn = _resolve_log(log)
    dataset_id = cfg['dataset']
    if tuple(cfg['streams']) != ('precip',):
        raise ValueError(
            f'{dataset_id}: analysis datasets only provide the precip stream.'
        )
    var = STREAM_VARIABLES['precip']
    if var not in ds:
        raise KeyError(f'{dataset_id} has no variable {var!r}.')
    da = ds[var]
    expected_dims = ('time', 'latitude', 'longitude')
    if set(da.dims) != set(expected_dims):
        raise ValueError(
            f'{dataset_id}: expected dims {expected_dims}, got'
            f' {tuple(da.dims)}.'
        )
    if tuple(da.dims) != expected_dims:
        da = da.transpose(*expected_dims)

    window = _analysis_window(ds['time'].values)
    init_str = _iso_seconds(window.init_time)
    frame_idx = window.frame_indices
    present = frame_idx >= 0
    bins_complete = present.all(axis=1)
    n_bins = frame_idx.shape[0]
    if not bins_complete.any():
        return None, IncompleteRunError(
            f'{dataset_id}: no complete {STEP_HOURS} h bin in the window'
            f' starting {init_str}.'
        )
    for k in np.flatnonzero(~bins_complete):
        log_fn(
            f'   [!] {dataset_id}: bin ending lead {window.lead_hours[k + 1]} h'
            ' has missing frames; stored as NaN'
        )

    src_lats = np.asarray(ds['latitude'].values, dtype=np.float64)
    src_lons = np.asarray(ds['longitude'].values, dtype=np.float64)
    glats, glons = _global_grid_axes()
    a_lat = _axis_bin_matrix(src_lats, glats, periodic=False)
    a_lon = _axis_bin_matrix(src_lons, glons, periodic=True)
    totals = np.outer(_axis_totals(a_lat), _axis_totals(a_lon)).astype(
        np.float32
    )
    if not totals.any():
        raise ValueError(
            f'{dataset_id}: source grid does not overlap the global grid.'
        )

    t0 = time.monotonic()
    complete_bins = [int(k) for k in np.flatnonzero(bins_complete)]
    sums, counts = _accumulate_analysis_bands(
        da,
        a_lat,
        a_lon.T.tocsr(),
        frame_idx,
        present,
        complete_bins,
        src_lats.size,
        band_rows,
    )
    rates = np.full((n_bins + 1, N_LAT, N_LON), np.nan, dtype=np.float32)
    for slot, k in enumerate(complete_bins):
        rates[k + 1] = _finalize_binned(
            sums[slot],
            counts[slot].astype(np.float32),
            totals,
            MIN_VALID_RESAMPLE_FRACTION,
        )
    del sums, counts
    leads = list(window.lead_hours)
    planes = aggregate_rates(rates, leads, leads)
    del rates
    if not np.isfinite(planes[1:]).any():
        return None, IncompleteRunError(
            f'{dataset_id}: all precipitation planes in the window starting'
            f' {init_str} are NaN.'
        )
    stored = to_stored_units(
        'precip', planes, source_units=da.attrs.get('units')
    )
    _write_stream_bin(out_dir, model_key, 'precip', stored)
    log_fn(
        f'   -> {model_key}_precip.bin: {len(leads)} leads in'
        f' {time.monotonic() - t0:.1f}s'
    )
    entry = _build_run_entry(
        model_key,
        cfg,
        run_type='analysis',
        init_time=init_str,
        lead_hours=leads,
        streams=('precip',),
        moment=moment,
        extra={
            'accumulation_window': (
                f'mean rate over the {STEP_HOURS} h ending at each lead'
                f' ({window.frame_minutes} min frames)'
            )
        },
    )
    return entry, None


def _build_regridder(ds: xr.Dataset) -> Callable[[np.ndarray], np.ndarray]:
    """Build the spatial regridder matching ``ds``'s latitude/longitude dims."""
    if ds['latitude'].ndim == _MIN_RECTILINEAR_DIM:
        reprojector = _GridReprojector(
            ds['latitude'].values, ds['longitude'].values
        )
        return reprojector.apply
    src_lats = np.asarray(ds['latitude'].values, dtype=np.float64)
    src_lons = np.asarray(ds['longitude'].values, dtype=np.float64)

    def _regrid(planes: np.ndarray) -> np.ndarray:
        return _resample_1d_rectilinear_to_global(planes, src_lats, src_lons)

    return _regrid


def _spatial_dims_of(ds: xr.Dataset, dataset_id: str) -> tuple[str, str]:
    """Return the expected 2-D spatial dimension order for ``ds``."""
    lat = ds['latitude']
    lon = ds['longitude']
    if lat.ndim == _MIN_RECTILINEAR_DIM:
        if tuple(lat.dims) != tuple(lon.dims):
            raise ValueError(
                f'{dataset_id}: 2-D latitude dims {tuple(lat.dims)} do not'
                f' match longitude dims {tuple(lon.dims)}.'
            )
        return (str(lat.dims[0]), str(lat.dims[1]))
    return ('latitude', 'longitude')


def _select_and_orient_stream_da(
    ds: xr.Dataset,
    spec: _ForecastExtractionSpec,
    var: str,
) -> xr.DataArray:
    """Select ``spec.sel`` and orient ``da`` to ``('lead_time', *spatial)``."""
    da = ds[var].sel(**spec.sel)
    expected = ('lead_time', *spec.spatial_dims)
    if set(da.dims) != set(expected):
        raise ValueError(
            f'{spec.dataset_id}: expected {var!r} dims {expected}, got'
            f' {tuple(da.dims)}.'
        )
    if tuple(da.dims) != expected:
        da = da.transpose(*expected)
    return da


@dataclasses.dataclass(frozen=True)
class _ForecastExtractionSpec:
    """Prepared lead schedule, selection, and regridder for one forecast."""

    dataset_id: str
    model_key: str
    init_str: str
    in_idx: list[int]
    in_leads: list[int]
    out_leads: list[int]
    out_pos: list[int]
    ref_pos: int
    sel: dict[str, Any]
    member: int | None
    spatial_dims: tuple[str, str]
    regrid: Callable[[np.ndarray], np.ndarray]


def _prepare_forecast_spec(
    ds: xr.Dataset,
    model_key: str,
    cfg: Mapping[str, Any],
    *,
    init_index: int = -1,
    regrid: Callable[[np.ndarray], np.ndarray] | None = None,
) -> _ForecastExtractionSpec:
    """Validate forecast coordinates and build an extraction specification."""
    dataset_id = cfg['dataset']
    init_val = ds['init_time'].to_numpy()[init_index]
    init_str = _iso_seconds(init_val)
    lead_hours_f = ds['lead_time'].to_numpy() / np.timedelta64(1, 'h')
    all_leads = np.rint(lead_hours_f).astype(int)
    if not np.allclose(lead_hours_f, all_leads):
        raise ValueError(f'{dataset_id}: lead_time axis is not in whole hours.')
    in_idx = [i for i, h in enumerate(all_leads) if 0 <= h <= MAX_LEAD_HOURS]
    in_leads = [int(all_leads[i]) for i in in_idx]
    out_leads = output_lead_hours(in_leads)
    if len(out_leads) < _MIN_FORECAST_OUT_LEADS:
        raise ValueError(
            f'{dataset_id}: fewer than two {STEP_HOURS}-hourly leads within'
            f' 0..{MAX_LEAD_HOURS} h (native leads: {in_leads}).'
        )
    out_pos = [in_leads.index(h) for h in out_leads]
    sel: dict[str, Any] = {'init_time': init_val}
    member: int | None = None
    if 'ensemble_member' in ds.dims:
        member = int(cfg.get('ensemble_member', 0))
        members = [int(m) for m in ds['ensemble_member'].to_numpy()]
        if member not in members:
            raise ValueError(
                f'{dataset_id}: ensemble member {member} not in {members}.'
            )
        sel['ensemble_member'] = member
    for stream in cfg['streams']:
        if STREAM_VARIABLES[stream] not in ds:
            raise KeyError(
                f'{dataset_id} has no variable {STREAM_VARIABLES[stream]!r}.'
            )
    spatial_dims = _spatial_dims_of(ds, dataset_id)
    return _ForecastExtractionSpec(
        dataset_id=dataset_id,
        model_key=model_key,
        init_str=init_str,
        in_idx=in_idx,
        in_leads=in_leads,
        out_leads=out_leads,
        out_pos=out_pos,
        ref_pos=out_pos[1],
        sel=sel,
        member=member,
        spatial_dims=spatial_dims,
        regrid=regrid if regrid is not None else _build_regridder(ds),
    )


def _load_validated_stream_array(
    ds: xr.Dataset,
    spec: _ForecastExtractionSpec,
    stream: str,
) -> tuple[np.ndarray | None, str | None, IncompleteRunError | None]:
    """Load, orient, and validate completeness of one forecast stream."""
    var = STREAM_VARIABLES[stream]
    da = _select_and_orient_stream_da(ds, spec, var)
    is_precip = stream == 'precip'
    units = da.attrs.get('units')
    ref_plane = da.isel(lead_time=spec.in_idx[spec.ref_pos]).to_numpy()
    ref_count = int(np.isfinite(ref_plane).sum())
    del ref_plane
    if ref_count == 0:
        return (
            None,
            units,
            IncompleteRunError(
                f'{spec.dataset_id} {spec.init_str}: {var} has no data at lead'
                f' {spec.in_leads[spec.ref_pos]} h yet.'
            ),
        )
    last_count = int(
        np.isfinite(da.isel(lead_time=spec.in_idx[-1]).to_numpy()).sum()
    )
    if last_count < (1.0 - _MAX_PLANE_DEFICIT_FRACTION) * ref_count:
        return (
            None,
            units,
            IncompleteRunError(
                f'{spec.dataset_id} {spec.init_str}: {var} lead'
                f' {spec.in_leads[-1]} h not published yet.'
            ),
        )
    if is_precip:
        load_idx, loaded_leads, start = spec.in_idx, spec.in_leads, 1
    else:
        load_idx = [spec.in_idx[p] for p in spec.out_pos]
        loaded_leads, start = spec.out_leads, 0
    raw = np.asarray(da.isel(lead_time=load_idx).to_numpy(), dtype=np.float32)
    bad_lead = _first_deficient_lead(raw, loaded_leads, ref_count, start)
    if bad_lead is not None:
        return (
            None,
            units,
            IncompleteRunError(
                f'{spec.dataset_id} {spec.init_str}: {var} lead {bad_lead} h'
                ' not published yet.'
            ),
        )
    return raw, units, None


def _extract_single_dynamical_stream(
    ds: xr.Dataset,
    spec: _ForecastExtractionSpec,
    stream: str,
    out_dir: Path,
    log: Callable[[str], None],
) -> IncompleteRunError | None:
    """Extract, validate, regrid, and write one dynamical.org stream."""
    t0 = time.monotonic()
    raw, units, err = _load_validated_stream_array(ds, spec, stream)
    if err is not None or raw is None:
        return err
    grid = spec.regrid(raw)
    del raw
    planes = (
        aggregate_rates(grid, spec.in_leads, spec.out_leads)
        if stream == 'precip'
        else grid
    )
    del grid
    stored = to_stored_units(stream, planes, source_units=units)
    _write_stream_bin(out_dir, spec.model_key, stream, stored)
    log(
        f'   -> {spec.model_key}_{stream}.bin: {len(spec.out_leads)} leads in'
        f' {time.monotonic() - t0:.1f}s'
    )
    return None


def _extract_rotated_wind_streams(
    ds: xr.Dataset,
    spec: _ForecastExtractionSpec,
    wind_crs: pyproj.CRS,
    out_dir: Path,
    log: Callable[[str], None],
) -> IncompleteRunError | None:
    """Rotate 2-D projected ``(u10, v10)`` to Earth winds before regridding."""
    t0 = time.monotonic()
    u_raw, u_units, u_err = _load_validated_stream_array(ds, spec, 'u10')
    if u_err is not None or u_raw is None:
        return u_err
    v_raw, v_units, v_err = _load_validated_stream_array(ds, spec, 'v10')
    if v_err is not None or v_raw is None:
        return v_err

    cos_alpha, sin_alpha = _meridian_convergence_cos_sin(
        wind_crs, ds['latitude'].values, ds['longitude'].values
    )
    u_earth, v_earth = _rotate_grid_winds_to_earth(
        u_raw, v_raw, cos_alpha, sin_alpha
    )
    del u_raw, v_raw, cos_alpha, sin_alpha

    for stream, earth_arr, units in (
        ('u10', u_earth, u_units),
        ('v10', v_earth, v_units),
    ):
        grid = spec.regrid(earth_arr)
        stored = to_stored_units(stream, grid, source_units=units)
        _write_stream_bin(out_dir, spec.model_key, stream, stored)
        log(
            f'   -> {spec.model_key}_{stream}.bin: {len(spec.out_leads)} leads'
            f' (Earth-rotated) in {time.monotonic() - t0:.1f}s'
        )
    return None


def _extract_forecast_cycle(  # noqa: PLR0913
    ds: xr.Dataset,
    spec: _ForecastExtractionSpec,
    streams: tuple[str, ...],
    wind_crs: pyproj.CRS | None,
    out_dir: Path,
    *,
    log: Callable[[str], None],
    max_workers: int,
) -> IncompleteRunError | None:
    """Extract all configured streams for one prepared forecast cycle."""
    rotate_winds = (
        wind_crs is not None and 'u10' in streams and 'v10' in streams
    )
    independent_streams = (
        tuple(s for s in streams if s not in ('u10', 'v10'))
        if rotate_winds
        else streams
    )
    tasks: list[Callable[[], IncompleteRunError | None]] = [
        functools.partial(
            _extract_single_dynamical_stream, ds, spec, stream, out_dir, log
        )
        for stream in independent_streams
    ]
    if rotate_winds and wind_crs is not None:
        tasks.append(
            functools.partial(
                _extract_rotated_wind_streams, ds, spec, wind_crs, out_dir, log
            )
        )
    workers = max(1, min(int(max_workers), len(tasks)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda fn: fn(), tasks))
    for err in results:
        if err is not None:
            return err
    return None


def _extract_model_streams(  # noqa: PLR0913, PLR0917
    ds: xr.Dataset,
    model_key: str,
    cfg: Mapping[str, Any],
    out_dir: Path,
    log: Callable[[str], None] | None = None,
    max_workers: int = 2,
    *,
    moment: datetime.datetime | None = None,
    stop_at_init: str | None = None,
) -> tuple[dict[str, Any] | None, IncompleteRunError | None]:
    """Extract binary streams for the newest complete run of a forecast."""
    log_fn = _resolve_log(log)
    if cfg.get('source') == 'dynamical_analysis' or 'init_time' not in ds.dims:
        return _extract_dynamical_analysis_streams(
            ds, model_key, cfg, out_dir, log=log_fn, moment=moment
        )
    streams = tuple(cfg['streams'])
    regrid = _build_regridder(ds)
    wind_crs = _extract_projected_wind_crs(ds, model_key)
    n_inits = int(ds['init_time'].size)
    if n_inits < 1:
        return None, IncompleteRunError(
            f'{cfg["dataset"]}: init_time coordinate is empty.'
        )

    probe_stop = max(-1, n_inits - 1 - _MAX_INIT_PROBE_CYCLES)
    first_err: IncompleteRunError | None = None
    for probe_pos, init_idx in enumerate(range(n_inits - 1, probe_stop, -1)):
        spec = _prepare_forecast_spec(
            ds, model_key, cfg, init_index=init_idx, regrid=regrid
        )
        if stop_at_init is not None and spec.init_str <= stop_at_init:
            break
        err = _extract_forecast_cycle(
            ds,
            spec,
            streams,
            wind_crs,
            out_dir,
            log=log_fn,
            max_workers=max_workers,
        )
        if err is None:
            if probe_pos > 0:
                log_fn(
                    f'   [!] {spec.dataset_id}: newest cycle incomplete; using'
                    f' complete cycle {spec.init_str}'
                )
            extra = (
                {'ensemble_member': spec.member}
                if spec.member is not None
                else None
            )
            entry = _build_run_entry(
                model_key,
                cfg,
                run_type='forecast',
                init_time=spec.init_str,
                lead_hours=spec.out_leads,
                streams=streams,
                moment=moment,
                extra=extra,
            )
            return entry, None
        if first_err is None:
            first_err = err
        _unlink_partial_model_streams(out_dir, model_key, streams)

    return None, first_err or IncompleteRunError(
        f'{cfg["dataset"]}: no complete cycle found in the last'
        f' {_MAX_INIT_PROBE_CYCLES} init_time steps.'
    )


def download_model_run(  # noqa: PLR0913, PLR0917
    ds: xr.Dataset,
    model_key: str,
    cfg: Mapping[str, Any],
    out_dir: str | Path,
    log: Callable[[str], None] | None = None,
    max_workers: int = 2,
) -> dict[str, Any]:
    """Write ``<model>_<stream>.bin`` files for the newest run; return meta.

    Raises:
      IncompleteRunError: If the newest run is not fully published yet.
    """
    target_dir = require_data_dir(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    entry, err = _extract_model_streams(
        ds, model_key, cfg, target_dir, log=log, max_workers=max_workers
    )
    if err is not None:
        raise err
    if entry is None:
        raise RuntimeError(
            f'{model_key}: stream extraction returned neither metadata nor an'
            ' error.'
        )
    return entry


# ---------------------------------------------------------------------------
# ECMWF Open Data IFS HRES (gs://ecmwf-open-data)
# ---------------------------------------------------------------------------


def _anonymous_gcs() -> Any:  # noqa: ANN401
    """Return an anonymous gcsfs file system with explicit HTTP timeouts."""
    import gcsfs  # noqa: PLC0415

    kwargs: dict[str, Any] = {
        'token': 'anon',
        'requests_timeout': _GCS_REQUEST_TIMEOUT_S,
        'default_fill_cache': False,
    }
    with contextlib.suppress(ImportError):
        import aiohttp  # noqa: PLC0415

        kwargs['session_kwargs'] = {
            'timeout': aiohttp.ClientTimeout(
                total=_GCS_TOTAL_TIMEOUT_S,
                connect=_DEFAULT_CONNECT_TIMEOUT_S,
                sock_connect=_DEFAULT_CONNECT_TIMEOUT_S,
                sock_read=_GCS_REQUEST_TIMEOUT_S,
            )
        }
    try:
        return gcsfs.GCSFileSystem(**kwargs)
    except TypeError:
        return gcsfs.GCSFileSystem(token='anon')  # noqa: S106


def _hres_prefix(date_str: str, cycle: str, lead_h: int) -> str:
    """Return object prefix (without extension) of one HRES surface step."""
    hh = cycle[:2]
    return (
        f'{ECMWF_OPEN_DATA_BUCKET}/{date_str}/{cycle}/ifs/0p25/oper/'
        f'{date_str}{hh}0000-{lead_h}h-oper-fc'
    )


def _fetch_byte_range(
    gcs: Any,  # noqa: ANN401
    grib_path: str,
    start_b: int,
    end_b: int,
) -> bytes:
    """Fetch a validated, size-bounded byte range from a GCS object."""
    if (
        isinstance(start_b, (bool, np.bool_))
        or isinstance(end_b, (bool, np.bool_))
        or start_b < 0
        or end_b <= start_b
        or (end_b - start_b) > _MAX_GRIB2_MESSAGE_BYTES
    ):
        raise ValueError(
            f'Invalid GRIB2 byte range [{start_b}, {end_b}) for {grib_path!r}'
            f' (max {_MAX_GRIB2_MESSAGE_BYTES} bytes).'
        )
    raw = bytes(gcs.cat_file(grib_path, start=start_b, end=end_b))
    if len(raw) > _MAX_GRIB2_MESSAGE_BYTES:
        raise ValueError(
            f'GRIB2 payload for {grib_path!r} ({len(raw)} bytes) exceeds'
            f' maximum allowed size ({_MAX_GRIB2_MESSAGE_BYTES} bytes).'
        )
    return raw


def _read_bounded_index_text(
    gcs: Any,  # noqa: ANN401
    idx_path: str,
    *,
    max_bytes: int = _MAX_INDEX_BYTES,
) -> str:
    """Read an ECMWF ``.index`` file while enforcing a hard size bound."""
    if hasattr(gcs, 'open'):
        with gcs.open(idx_path, 'rb') as handle:
            raw = bytes(handle.read(max_bytes + 1))
    else:
        raw = bytes(gcs.cat(idx_path))
    if len(raw) > max_bytes:
        raise ValueError(
            f'ECMWF index file {idx_path!r} ({len(raw)} bytes) exceeds'
            f' maximum allowed size ({max_bytes} bytes).'
        )
    return raw.decode('utf-8')


def _latest_hres_run_info(
    fs: Any = None,  # noqa: ANN401
    now: datetime.datetime | None = None,
    lookback_days: int = _HRES_LOOKBACK_DAYS,
) -> tuple[str, str, str] | None:
    """Find the newest 00z/12z HRES run whose 240 h step is published."""
    gcs = fs if fs is not None else _anonymous_gcs()
    moment = _resolve_now(now)
    for days_back in range(lookback_days + 1):
        day = moment - datetime.timedelta(days=days_back)
        d_str = day.strftime('%Y%m%d')
        for cycle in _HRES_CYCLES:
            if (
                days_back == 0
                and cycle == '12z'
                and moment.hour < _HRES_NOON_UTC_HOUR
            ):
                continue
            idx_path = f'{_hres_prefix(d_str, cycle, MAX_LEAD_HOURS)}.index'
            if gcs.exists(idx_path):
                iso_date = day.strftime('%Y-%m-%d')
                return d_str, cycle, f'{iso_date}T{cycle[:2]}:00:00'
    return None


def _fetch_single_hres_step(
    gcs: Any,  # noqa: ANN401
    date_str: str,
    cycle: str,
    lead_h: int,
) -> dict[str, np.ndarray]:
    """Download and decode the surface GRIB2 parameters of one HRES step."""
    prefix = _hres_prefix(date_str, cycle, lead_h)
    idx_text = _read_bounded_index_text(gcs, f'{prefix}.index')
    wanted = set(_HRES_STREAM_TO_PARAM.values())
    try:
        byte_ranges = parse_ecmwf_index(
            idx_text, wanted, max_message_bytes=_MAX_GRIB2_MESSAGE_BYTES
        )
    except (TypeError, AttributeError) as exc:
        raise ValueError(
            f'Malformed ECMWF index file {prefix}.index: {exc}'
        ) from exc
    missing = sorted(wanted - set(byte_ranges))
    if missing:
        raise KeyError(f'{prefix}.index lacks surface parameters {missing}.')

    decoded: dict[str, np.ndarray] = {}
    grib_path = f'{prefix}.grib2'
    for param, (start_b, end_b) in byte_ranges.items():
        msg_bytes = _fetch_byte_range(gcs, grib_path, start_b, end_b)
        decoded[param] = decode_grib2_message(
            msg_bytes, (N_LAT, N_LON), param=param, context=f'{prefix}.grib2'
        ).astype(np.float32)
    return decoded


def _deaccumulate_hres_precip(
    raw_tp_m: np.ndarray, lead_list: Sequence[int]
) -> np.ndarray:
    """Convert cumulative HRES ``tp`` (metres) to interval rates (mm/s)."""
    tp_mm = raw_tp_m * np.float32(_MM_PER_METRE)
    rates = np.empty_like(tp_mm)
    rates[0] = np.where(
        np.isfinite(tp_mm[0]), np.float32(0.0), np.float32(np.nan)
    )
    if len(lead_list) > 1:
        dt_seconds = (
            np.diff(np.asarray(lead_list, dtype=np.float32))
            * np.float32(_SECONDS_PER_HOUR)
        )[:, None, None]
        diffs = np.diff(tp_mm, axis=0)
        rates[1:] = np.where(
            np.isfinite(diffs),
            np.maximum(diffs, np.float32(0.0)) / dt_seconds,
            np.float32(np.nan),
        )
    return rates


def _extract_hres_streams(  # noqa: PLR0913, PLR0917
    model_key: str,
    cfg: Mapping[str, Any],
    out_dir: Path,
    log: Callable[[str], None] | None = None,
    fs: Any = None,  # noqa: ANN401
    leads: Sequence[int] | None = None,
    max_workers: int = 16,
    now: datetime.datetime | None = None,
    run_info: tuple[str, str, str] | None = None,
) -> tuple[dict[str, Any] | None, IncompleteRunError | None]:
    """Download ECMWF IFS HRES 0.25 deg GRIB2 streams from GCS Open Data."""
    log_fn = _resolve_log(log)
    gcs = fs if fs is not None else _anonymous_gcs()
    info = run_info if run_info is not None else _latest_hres_run_info(gcs, now)
    if info is None:
        return None, IncompleteRunError(
            f'ecmwf_open_data: no complete {MAX_LEAD_HOURS} h HRES run'
            f' (00z/12z) found in the last {_HRES_LOOKBACK_DAYS} days.'
        )
    date_str, cycle, init_str = info
    native = (
        leads if leads is not None else MODEL_NATIVE_LEAD_HOURS['ecmwf_hres']
    )
    lead_list = [int(h) for h in native]
    out_leads = output_lead_hours(lead_list)
    out_pos = [lead_list.index(h) for h in out_leads]
    t0 = time.monotonic()
    log_fn(
        f'   -> Fetching {len(lead_list)} HRES GRIB2 steps for {date_str}'
        f' {cycle}...'
    )
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        step_dicts = list(
            pool.map(
                lambda h: _fetch_single_hres_step(gcs, date_str, cycle, h),
                lead_list,
            )
        )

    streams = tuple(cfg['streams'])
    for stream in streams:
        param = _HRES_STREAM_TO_PARAM[stream]
        raw = np.stack([d[param] for d in step_dicts], axis=0)
        if stream == 'precip':
            rates = _deaccumulate_hres_precip(raw, lead_list)
            if not is_plane_complete(rates, stream):
                return None, IncompleteRunError(
                    f'ecmwf_hres {init_str}: {param} planes are not fully'
                    ' populated.'
                )
            planes = aggregate_rates(rates, lead_list, out_leads)
            units = 'mm/s'
        else:
            if not is_plane_complete(raw, stream):
                return None, IncompleteRunError(
                    f'ecmwf_hres {init_str}: {param} planes are not fully'
                    ' populated.'
                )
            planes = raw[out_pos]
            units = _HRES_PARAM_UNITS[param]
        del raw
        stored = to_stored_units(stream, planes, source_units=units)
        _write_stream_bin(out_dir, model_key, stream, stored)

    log_fn(
        f'   -> {model_key}: wrote {len(streams)} streams ({len(out_leads)}'
        f' leads) in {time.monotonic() - t0:.1f}s'
    )
    entry = _build_run_entry(
        model_key,
        cfg,
        run_type='forecast',
        init_time=init_str,
        lead_hours=out_leads,
        streams=streams,
        moment=now,
    )
    return entry, None


# ---------------------------------------------------------------------------
# NOAA PSL CPC Unified gauge analysis
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _CpcWindow:
    """Trailing ``_CPC_WINDOW_DAYS`` daily CPC planes in PSL orientation."""

    init_time: str
    day_dates: tuple[str, ...]
    lead_hours: tuple[int, ...]
    mm_per_day: np.ndarray
    lats: np.ndarray
    lons: np.ndarray


@dataclasses.dataclass(frozen=True)
class _CpcYearRead:
    """Result of a single locked open of one NOAA PSL annual NetCDF file."""

    last_valid: datetime.date | None
    planes: dict[datetime.date, np.ndarray]
    dec31_valid: bool


def _validate_cpc_dataset(ds: xr.Dataset, nc_path: str) -> pd.DatetimeIndex:
    """Check PSL CPC NetCDF structure and return its normalized dates."""
    for key in ('precip', 'lat', 'lon', 'time'):
        if key not in ds:
            raise KeyError(
                f'Required key {key!r} not found in CPC NetCDF {nc_path}.'
            )
    if tuple(ds['precip'].dims) != ('time', 'lat', 'lon'):
        raise ValueError(
            f"Expected 'precip' dimensions ('time', 'lat', 'lon') in"
            f' {nc_path}, got {tuple(ds["precip"].dims)}.'
        )
    lats = np.asarray(ds['lat'].values, dtype=np.float32)
    lons = np.asarray(ds['lon'].values, dtype=np.float32)
    if lats.shape != EXPECTED_PSL_LATS.shape or not np.allclose(
        lats, EXPECTED_PSL_LATS, atol=1e-3
    ):
        raise ValueError(
            f'Unexpected latitude coordinates in {nc_path}: expected 360 points'
            ' descending from 89.75 to -89.75.'
        )
    if lons.shape != EXPECTED_PSL_LONS.shape or not np.allclose(
        lons, EXPECTED_PSL_LONS, atol=1e-3
    ):
        raise ValueError(
            f'Unexpected longitude coordinates in {nc_path}: expected 720'
            ' points ascending from 0.25 to 359.75.'
        )
    return pd.DatetimeIndex(pd.to_datetime(ds['time'].values)).normalize()


def _cpc_day_plane(ds: xr.Dataset, index: int) -> np.ndarray:
    """Read one daily CPC plane with fill values (< 0) mapped to NaN."""
    plane = np.asarray(ds['precip'].isel(time=index).values, dtype=np.float32)
    return np.where(plane < 0, np.float32(np.nan), plane).astype(np.float32)


def _cpc_target_days_for_year(
    year: int,
    last_valid: datetime.date | None,
    wanted_days: Sequence[datetime.date] | None,
) -> list[datetime.date]:
    """Return the calendar days within ``year`` to extract from a CPC file."""
    if wanted_days is not None:
        return [d for d in wanted_days if d.year == year]
    if last_valid is None:
        return []
    window = [
        last_valid - datetime.timedelta(days=_CPC_WINDOW_DAYS - 1 - k)
        for k in range(_CPC_WINDOW_DAYS)
    ]
    return [d for d in window if d.year == year]


def _cpc_open_year_once(
    nc_path: Path,
    year: int,
    *,
    scan_until: datetime.date | None = None,
    wanted_days: Sequence[datetime.date] | None = None,
    check_dec31: bool = False,
) -> _CpcYearRead:
    """Open one CPC NetCDF under ``NETCDF_LOCK`` once and read needed days."""
    with NETCDF_LOCK, xr.open_dataset(nc_path, decode_timedelta=False) as ds:
        dates = _validate_cpc_dataset(ds, str(nc_path))
        lookup = {d.date(): i for i, d in enumerate(dates)}
        cache: dict[datetime.date, np.ndarray] = {}

        def _get_plane(day: datetime.date) -> np.ndarray | None:
            if day in cache:
                return cache[day]
            idx = lookup.get(day)
            if idx is None:
                return None
            plane = _cpc_day_plane(ds, idx)
            if np.isfinite(plane).any():
                cache[day] = plane
                return plane
            return None

        dec31_valid = (
            _get_plane(datetime.date(year, 12, 31)) is not None
            if check_dec31
            else False
        )
        last_valid: datetime.date | None = None
        if scan_until is not None:
            candidates = [d.date() for d in dates if d.date() <= scan_until]
            last_valid = next(
                (
                    day
                    for day in reversed(candidates[-_CPC_MAX_SCAN_DAYS:])
                    if _get_plane(day) is not None
                ),
                None,
            )

        target_days = _cpc_target_days_for_year(year, last_valid, wanted_days)
        planes = {
            day: plane
            for day in target_days
            if (plane := _get_plane(day)) is not None
        }

    return _CpcYearRead(
        last_valid=last_valid,
        planes=planes,
        dec31_valid=dec31_valid,
    )


def _cpc_is_cache_stale(local: Path, now: datetime.datetime) -> bool:
    """Return True if ``local`` is older than refresh window or clock-skewed."""
    age_s = now.timestamp() - local.stat().st_mtime
    refresh_s = CPC_CACHE_REFRESH_HOURS * _SECONDS_PER_HOUR
    return age_s < 0.0 or age_s > refresh_s


def _cpc_try_read_cached_year(  # noqa: PLR0913
    local: Path,
    year: int,
    now: datetime.datetime,
    log: Callable[[str], None],
    *,
    scan_until: datetime.date | None,
    wanted_days: Sequence[datetime.date] | None,
) -> tuple[_CpcYearRead | None, bool]:
    """Try reusing a cached CPC file; return ``(year_read, force_download)``."""
    is_prior_year = year < now.year
    if not is_prior_year and _cpc_is_cache_stale(local, now):
        log(
            f'   [noaa_cpc] refreshing {local.name} (cache older than'
            f' {CPC_CACHE_REFRESH_HOURS:g} h or clock-skewed)'
        )
        return None, True
    try:
        cached = _cpc_open_year_once(
            local,
            year,
            scan_until=scan_until,
            wanted_days=wanted_days,
            check_dec31=is_prior_year,
        )
    except (OSError, ValueError, KeyError) as exc:
        log(f'   [noaa_cpc] removing corrupt cached {local.name}: {exc}')
        with contextlib.suppress(OSError):
            local.unlink()
        return None, True
    if not is_prior_year or cached.dec31_valid:
        return cached, False
    if not _cpc_is_cache_stale(local, now):
        return cached, False
    log(f'   [noaa_cpc] refreshing incomplete prior year {local.name}')
    return None, True


def _cpc_fetch_and_read_year(  # noqa: PLR0913
    year: int,
    cache_dir: Path,
    now: datetime.datetime,
    log: Callable[[str], None],
    *,
    required: bool,
    scan_until: datetime.date | None = None,
    wanted_days: Sequence[datetime.date] | None = None,
) -> _CpcYearRead | None:
    """Ensure ``precip.<year>.nc`` is valid, opening it once with lock."""
    if is_link_or_junction(cache_dir):
        raise ValueError(
            f'CPC cache directory must not be a symlink: {cache_dir}'
        )
    cache_dir = assert_no_symlink_components(cache_dir, label='cpc_cache_dir')
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / f'precip.{year}.nc'
    if is_link_or_junction(local):
        raise ValueError(f'Refusing symlink CPC cache file: {local}')

    url = NOAA_PSL_URL_TEMPLATE.format(year=year)
    if (
        not local.exists()
        and not required
        and not check_http_url_exists(
            url,
            headers=_CPC_HTTP_HEADERS,
            resource_label=f'NOAA PSL CPC NetCDF for year {year}',
        )
    ):
        log(f'   [noaa_cpc] {url} is not published yet')
        return None

    force_download = False
    if local.exists():
        cached, force_download = _cpc_try_read_cached_year(
            local,
            year,
            now,
            log,
            scan_until=scan_until,
            wanted_days=wanted_days,
        )
        if cached is not None:
            return cached

    downloaded = Path(
        ensure_psl_cpc_netcdf(
            year, str(cache_dir), force_download=force_download
        )
    )
    try:
        return _cpc_open_year_once(
            downloaded,
            year,
            scan_until=scan_until,
            wanted_days=wanted_days,
        )
    except (OSError, ValueError, KeyError):
        with contextlib.suppress(OSError):
            downloaded.unlink()
        raise


def _find_cpc_last_valid_year_reads(
    cache_dir: Path,
    now: datetime.datetime,
    log: Callable[[str], None],
) -> tuple[datetime.date, dict[int, _CpcYearRead]]:
    """Locate the newest published CPC day and seed single-open year reads."""
    today = now.date()
    year_reads: dict[int, _CpcYearRead] = {}
    last_valid: datetime.date | None = None
    current_read = _cpc_fetch_and_read_year(
        today.year, cache_dir, now, log, required=False, scan_until=today
    )
    if current_read is not None:
        year_reads[today.year] = current_read
        last_valid = current_read.last_valid
    if last_valid is None:
        prev_read = _cpc_fetch_and_read_year(
            today.year - 1,
            cache_dir,
            now,
            log,
            required=True,
            scan_until=today,
        )
        if prev_read is None:
            raise RuntimeError(
                f'noaa_cpc: required {today.year - 1} CPC file was not'
                ' returned.'
            )
        year_reads[today.year - 1] = prev_read
        last_valid = prev_read.last_valid
    if last_valid is None:
        raise RuntimeError(
            f'noaa_cpc: no CPC day with data within {_CPC_MAX_SCAN_DAYS} days'
            f' before {today.isoformat()}.'
        )
    return last_valid, year_reads


def _load_cpc_window(
    cache_dir: Path,
    now: datetime.datetime,
    log: Callable[[str], None] | None = None,
) -> _CpcWindow:
    """Load the newest ``_CPC_WINDOW_DAYS`` CPC days, opening each year once."""
    log_fn = _resolve_log(log)
    today = now.date()
    last_valid, year_reads = _find_cpc_last_valid_year_reads(
        cache_dir, now, log_fn
    )
    lag_days = (today - last_valid).days
    if lag_days > CPC_MAX_PUBLICATION_LAG_DAYS:
        log_fn(
            f'   [!] noaa_cpc: newest published day {last_valid.isoformat()}'
            f' lags {lag_days} days behind {today.isoformat()}'
            f' (> {CPC_MAX_PUBLICATION_LAG_DAYS})'
        )
    days = [
        last_valid - datetime.timedelta(days=_CPC_WINDOW_DAYS - 1 - k)
        for k in range(_CPC_WINDOW_DAYS)
    ]
    for year in sorted({d.year for d in days}):
        if year in year_reads:
            continue
        year_read = _cpc_fetch_and_read_year(
            year, cache_dir, now, log_fn, required=True, wanted_days=days
        )
        if year_read is None:
            raise RuntimeError(
                f'noaa_cpc: required {year} CPC file was not returned.'
            )
        year_reads[year] = year_read

    day_index = {day: k for k, day in enumerate(days)}
    planes = np.full(
        (len(days), *EXPECTED_PSL_LATS.shape, *EXPECTED_PSL_LONS.shape),
        np.nan,
        dtype=np.float32,
    )
    for year_read in year_reads.values():
        for day, plane in year_read.planes.items():
            if (slot := day_index.get(day)) is not None:
                planes[slot] = plane
    for k, day in enumerate(days):
        if not np.isfinite(planes[k]).any():
            log_fn(
                f'   [!] noaa_cpc: {day.isoformat()} has no data; stored as NaN'
            )
    init_dt = datetime.datetime.combine(
        days[0] - datetime.timedelta(days=1),
        datetime.time(hour=_CPC_DAY_END_HOUR_UTC),
        tzinfo=datetime.UTC,
    )
    return _CpcWindow(
        init_time=init_dt.strftime('%Y-%m-%dT%H:%M:%S'),
        day_dates=tuple(d.isoformat() for d in days),
        lead_hours=tuple(_HOURS_PER_DAY * k for k in range(len(days) + 1)),
        mm_per_day=planes,
        lats=EXPECTED_PSL_LATS.astype(np.float64),
        lons=EXPECTED_PSL_LONS.astype(np.float64),
    )


def _extract_cpc_streams(  # noqa: PLR0913, PLR0917
    model_key: str,
    cfg: Mapping[str, Any],
    out_dir: Path,
    window: _CpcWindow,
    log: Callable[[str], None] | None = None,
    moment: datetime.datetime | None = None,
) -> tuple[dict[str, Any] | None, IncompleteRunError | None]:
    """Write the NOAA CPC daily gauge analysis as a 0.25 deg precip stream."""
    log_fn = _resolve_log(log)
    t0 = time.monotonic()
    mm_day = _resample_1d_rectilinear_to_global(
        window.mm_per_day, window.lats, window.lons
    )
    rates = np.concatenate(
        [np.full((1, N_LAT, N_LON), np.nan, dtype=np.float32), mm_day], axis=0
    )
    del mm_day
    leads = list(window.lead_hours)
    planes = aggregate_rates(rates, leads, leads)
    del rates
    stored = to_stored_units('precip', planes, source_units='mm/day')
    _write_stream_bin(out_dir, model_key, 'precip', stored)
    log_fn(
        f'   -> {model_key}_precip.bin: {len(leads)} daily leads in'
        f' {time.monotonic() - t0:.1f}s'
    )
    entry = _build_run_entry(
        model_key,
        cfg,
        run_type='analysis',
        init_time=window.init_time,
        lead_hours=leads,
        streams=('precip',),
        moment=moment,
        extra={
            'day_dates': list(window.day_dates),
            'accumulation_window': (
                'each lead ends a 24 h CPC gauge day (nominally 12 UTC to'
                ' 12 UTC); the stored rate is the daily total divided by 24 h'
            ),
        },
    )
    return entry, None


# ---------------------------------------------------------------------------
# Synchronisation driver
# ---------------------------------------------------------------------------


def _link_or_copy_file(src: Path, dst: Path, *, same_device: bool) -> None:
    """Hardlink ``src`` to ``dst`` when on same device, falling back to copy."""
    if is_link_or_junction(dst):
        raise ValueError(f'Refusing to overwrite symlink stream: {dst}')
    if same_device:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)


def _carry_forward_entries(
    root: Path,
    new_dir: Path,
    fresh: Mapping[str, dict[str, Any]],
    log: Callable[[str], None],
) -> dict[str, dict[str, Any]]:
    """Link or copy the current run's verified streams for untouched models."""
    carried: dict[str, dict[str, Any]] = {}
    run_dir, current = current_models_metadata(root)
    if run_dir is None:
        return carried
    resolved_run_dir = run_dir.resolve()
    same_device = run_dir.stat().st_dev == new_dir.stat().st_dev
    for model_key, prev_entry in current.items():
        if model_key in fresh:
            continue
        if (
            not isinstance(model_key, str)
            or model_key not in SUPPORTED_MODELS
            or model_key not in DYNAMICAL_MODELS
        ):
            log(f'[{model_key}] unsupported model in metadata; dropped')
            continue
        entry_id = prev_entry.get('id')
        if not isinstance(entry_id, str) or not entry_id.strip():
            log(f'[{model_key}] invalid dataset id in metadata; dropped')
            continue
        raw_streams = prev_entry.get('streams', [])
        if not _has_allowed_streams(model_key, raw_streams):
            log(f'[{model_key}] disallowed stream names in metadata; dropped')
            continue
        unique_streams = list(dict.fromkeys(raw_streams))
        sources = [
            run_dir / f'{model_key}_{stream}.bin' for stream in unique_streams
        ]
        safe_sources = all(
            not is_link_or_junction(src)
            and src.is_file()
            and src.resolve().parent == resolved_run_dir
            for src in sources
        )
        if not sources or not safe_sources:
            log(
                f'[{model_key}] previous run has missing or unsafe stream'
                ' files; dropped'
            )
            continue
        for src in sources:
            _link_or_copy_file(src, new_dir / src.name, same_device=same_device)
        entry_copy = dict(prev_entry)
        entry_copy['streams'] = unique_streams
        if not entry_copy.get('source'):
            entry_copy['source'] = SOURCE_LABELS[
                DYNAMICAL_MODELS[model_key]['source']
            ]
        carried[model_key] = entry_copy
    return carried


def _write_status(
    status_path: Path,
    status: dict[str, Any],
    log: Callable[[str], None],
) -> dict[str, Any]:
    """Persist and log the synchronisation status."""
    write_json_atomic(status_path, status)
    log(str(status.get('message', '')))
    return status


@dataclasses.dataclass
class _SyncPlan:
    """Opened upstream resources and per-model sync plan for one run."""

    plan: dict[str, str] = dataclasses.field(default_factory=dict)
    datasets: dict[str, xr.Dataset] = dataclasses.field(default_factory=dict)
    hres_runs: dict[str, tuple[str, str, str]] = dataclasses.field(
        default_factory=dict
    )
    cpc_windows: dict[str, _CpcWindow] = dataclasses.field(default_factory=dict)
    errors: dict[str, str] = dataclasses.field(default_factory=dict)

    def close_datasets(self) -> None:
        """Close all opened xarray datasets, suppressing teardown errors."""
        teardown_errors = _upstream_error_types()
        for ds in self.datasets.values():
            close_fn = getattr(ds, 'close', None)
            if callable(close_fn):
                with contextlib.suppress(*teardown_errors):
                    close_fn()
        self.datasets.clear()


def _is_model_up_to_date(
    model_key: str,
    latest: str,
    run_dir: Path | None,
    have: Mapping[str, Any] | None,
    *,
    force: bool,
) -> bool:
    """Return True when ``model_key`` already has ``latest`` with all files."""
    if force or not have or run_dir is None:
        return False
    raw_streams = have.get('streams', [])
    if not _has_allowed_streams(model_key, raw_streams):
        return False
    resolved_run_dir = run_dir.resolve()
    files_ok = all(
        not is_link_or_junction(p := run_dir / f'{model_key}_{s}.bin')
        and p.is_file()
        and p.resolve().parent == resolved_run_dir
        for s in dict.fromkeys(raw_streams)
    )
    return files_ok and have.get('init_time') == latest


def _probe_model_latest(  # noqa: PLR0913
    model_key: str,
    cfg: Mapping[str, Any],
    sync_plan: _SyncPlan,
    *,
    active_catalog: Any,  # noqa: ANN401
    dataset_opener: Callable[[Any, str], xr.Dataset],
    cpc_dir: Path,
    hres_fs: Any,  # noqa: ANN401
    moment: datetime.datetime,
    log: Callable[[str], None],
) -> str | None:
    """Open upstream metadata for one model and return its latest init time."""
    src_type = cfg['source']
    if src_type in ('dynamical', 'dynamical_analysis'):
        ds = dataset_opener(active_catalog, cfg['dataset'])
        sync_plan.datasets[model_key] = ds
        return latest_init_time_str(ds)
    if src_type == 'ecmwf_open_data':
        info = _latest_hres_run_info(hres_fs, now=moment)
        if info is None:
            msg = (
                f'ecmwf_open_data: no complete {MAX_LEAD_HOURS} h HRES run'
                f' (00z/12z) found in the last {_HRES_LOOKBACK_DAYS} days.'
            )
            sync_plan.errors[model_key] = msg
            log(f'[{model_key}] {msg}')
            return None
        sync_plan.hres_runs[model_key] = info
        return info[2]
    window = _load_cpc_window(cpc_dir, moment, log=log)
    sync_plan.cpc_windows[model_key] = window
    return window.init_time


def _plan_models(  # noqa: PLR0913
    selected_models: Sequence[str],
    run_dir: Path | None,
    current: Mapping[str, Mapping[str, Any]],
    sync_plan: _SyncPlan,
    *,
    force: bool,
    log: Callable[[str], None],
    catalog: Any,  # noqa: ANN401
    open_dataset: Callable[[Any, str], xr.Dataset] | None,
    cpc_dir: Path,
    hres_fs: Any,  # noqa: ANN401
    moment: datetime.datetime,
) -> _SyncPlan:
    """Inspect upstream sources per model while isolating transient failures."""
    dataset_opener = (
        open_dataset if open_dataset is not None else open_dynamical_dataset
    )
    active_catalog = catalog
    catalog_error: str | None = None

    for model_key in selected_models:
        cfg = DYNAMICAL_MODELS[model_key]
        src_type = cfg['source']
        if src_type not in SOURCE_LABELS:
            raise ValueError(
                f'Unknown source type {src_type!r} for {model_key!r}'
            )
        if (
            src_type in ('dynamical', 'dynamical_analysis')
            and active_catalog is None
            and open_dataset is None
        ):
            if catalog_error is not None:
                sync_plan.errors[model_key] = catalog_error
                log(f'[{model_key}] {catalog_error}')
                continue
            try:
                active_catalog = open_dynamical_catalog()
            except _upstream_error_types() as exc:
                catalog_error = f'{type(exc).__name__}: {exc}'
                sync_plan.errors[model_key] = catalog_error
                log(f'[{model_key}] failed to open STAC catalog: {exc}')
                continue
        try:
            latest = _probe_model_latest(
                model_key,
                cfg,
                sync_plan,
                active_catalog=active_catalog,
                dataset_opener=dataset_opener,
                cpc_dir=cpc_dir,
                hres_fs=hres_fs,
                moment=moment,
                log=log,
            )
        except _upstream_error_types() as exc:
            sync_plan.errors[model_key] = f'{type(exc).__name__}: {exc}'
            log(f'[{model_key}] planning failed, keeping previous run: {exc}')
            continue
        if latest is None:
            continue

        have = current.get(model_key)
        if _is_model_up_to_date(model_key, latest, run_dir, have, force=force):
            log(f'[{model_key}] up to date (run {latest})')
        else:
            sync_plan.plan[model_key] = latest
            prev_init = have.get('init_time') if have else 'none'
            log(f'[{model_key}] new run {latest} (have {prev_init})')

    return sync_plan


def _unlink_partial_model_streams(
    new_dir: Path, model_key: str, streams: Sequence[str]
) -> None:
    """Remove partially written ``<model>_<stream>.bin`` files from staging."""
    for stream in streams:
        partial = new_dir / f'{model_key}_{stream}.bin'
        if partial.exists() and not is_link_or_junction(partial):
            partial.unlink()


def _extract_planned_models(  # noqa: PLR0913
    selected_models: Sequence[str],
    sync_plan: _SyncPlan,
    new_dir: Path,
    *,
    current: Mapping[str, Mapping[str, Any]],
    force: bool,
    log: Callable[[str], None],
    hres_fs: Any,  # noqa: ANN401
    moment: datetime.datetime,
    max_workers: int,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Extract every planned model into ``new_dir``, isolating failures."""
    updated: list[str] = []
    entries: dict[str, dict[str, Any]] = {}
    for model_key in selected_models:
        if model_key not in sync_plan.plan:
            continue
        cfg = DYNAMICAL_MODELS[model_key]
        have = current.get(model_key)
        stop_at_init = (
            str(have['init_time'])
            if (not force and have and have.get('init_time'))
            else None
        )
        try:
            if model_key in sync_plan.datasets:
                entry, err = _extract_model_streams(
                    sync_plan.datasets[model_key],
                    model_key,
                    cfg,
                    new_dir,
                    log=log,
                    max_workers=max_workers,
                    moment=moment,
                    stop_at_init=stop_at_init,
                )
            elif model_key in sync_plan.hres_runs:
                entry, err = _extract_hres_streams(
                    model_key,
                    cfg,
                    new_dir,
                    log=log,
                    fs=hres_fs,
                    now=moment,
                    run_info=sync_plan.hres_runs[model_key],
                )
            else:
                entry, err = _extract_cpc_streams(
                    model_key,
                    cfg,
                    new_dir,
                    sync_plan.cpc_windows[model_key],
                    log=log,
                    moment=moment,
                )
        except _upstream_error_types() as exc:
            sync_plan.errors[model_key] = f'{type(exc).__name__}: {exc}'
            log(f'[{model_key}] keeping previous run after error: {exc}')
            _unlink_partial_model_streams(new_dir, model_key, cfg['streams'])
            continue

        if err is not None:
            sync_plan.errors[model_key] = str(err)
            log(f'[{model_key}] keeping previous run: {err}')
            _unlink_partial_model_streams(new_dir, model_key, cfg['streams'])
        elif entry is None:
            raise RuntimeError(
                f'{model_key}: stream extraction returned neither metadata nor'
                ' an error.'
            )
        else:
            sync_plan.plan[model_key] = str(entry['init_time'])
            updated.append(model_key)
            entries[model_key] = entry
    return updated, entries


def _commit_staged_run(  # noqa: PLR0913, PLR0917
    root: Path,
    runs_root: Path,
    new_dir: Path,
    run_name: str,
    entries: dict[str, dict[str, Any]],
    log: Callable[[str], None],
    moment: datetime.datetime | None = None,
) -> None:
    """Carry forward untouched models, write metadata, and promote run dir."""
    entries.update(_carry_forward_entries(root, new_dir, entries, log))
    meta = {
        'status': 'HEALTHY',
        'source': ', '.join(
            dict.fromkeys(
                e.get('source') or SOURCE_LABELS[DYNAMICAL_MODELS[k]['source']]
                for k, e in entries.items()
            )
        ),
        'last_updated_utc': utc_now_str(moment),
        'datasets': {e['id'].replace('-', '_'): e for e in entries.values()},
    }
    write_json_atomic(new_dir / RUN_METADATA_FILE, meta)
    final_dir = runs_root / run_name
    new_dir.replace(final_dir)


def _stage_and_commit_run(  # noqa: PLR0913
    root: Path,
    runs_root: Path,
    selected_models: Sequence[str],
    sync_plan: _SyncPlan,
    *,
    current: Mapping[str, Mapping[str, Any]],
    force: bool,
    moment: datetime.datetime,
    log: Callable[[str], None],
    hres_fs: Any,  # noqa: ANN401
    max_workers: int,
) -> list[str]:
    """Create a staging directory, extract planned models, and promote."""
    run_name = moment.strftime('%Y%m%dT%H%M%SZ')
    base_name, n = run_name, 1
    while (runs_root / run_name).exists():
        run_name = f'{base_name}-{n}'
        n += 1
    new_dir = runs_root / f'{run_name}.{os.getpid()}.partial'
    new_dir.mkdir(parents=True, exist_ok=False)
    promoted = False
    try:
        updated, entries = _extract_planned_models(
            selected_models,
            sync_plan,
            new_dir,
            current=current,
            force=force,
            log=log,
            hres_fs=hres_fs,
            moment=moment,
            max_workers=max_workers,
        )
        if updated:
            _commit_staged_run(
                root, runs_root, new_dir, run_name, entries, log, moment=moment
            )
            promoted = True
            swap_current_symlink(root, run_name)
            prune_old_runs(root)
    finally:
        if (
            not promoted
            and new_dir.exists()
            and not is_link_or_junction(new_dir)
        ):
            with contextlib.suppress(OSError):
                _safe_rmtree(new_dir, root=runs_root)
    return updated


def _cleanup_abandoned_partials(
    runs_root: Path, log: Callable[[str], None]
) -> None:
    """Remove all leftover ``*.partial`` staging dirs while lock is held."""
    for item in runs_root.iterdir():
        if not item.name.endswith('.partial'):
            continue
        if is_link_or_junction(item) or not item.is_dir():
            log(f'Skipping non-directory/symlink partial entry {item.name}')
            continue
        log(f'Removing abandoned staging directory {item.name}')
        with contextlib.suppress(OSError):
            _safe_rmtree(item, root=runs_root)


def _finalize_sync_status(
    root: Path,
    status: dict[str, Any],
    updated: Sequence[str],
    sync_plan: _SyncPlan,
) -> dict[str, Any]:
    """Populate final model inventory, errors, result code, and message."""
    _, now_current = current_models_metadata(root)
    status['models'] = {
        k: {
            'init_time': v.get('init_time'),
            'downloaded_utc': v.get('downloaded_utc'),
            'source': v.get('source'),
        }
        for k, v in now_current.items()
    }
    status['errors'] = sync_plan.errors
    status['updated_models'] = list(updated)
    if updated and not sync_plan.errors:
        status['last_result'] = 'updated'
        status['message'] = 'Downloaded new run: ' + ', '.join(
            f'{k} {sync_plan.plan[k]}' for k in updated
        )
    elif updated:
        status['last_result'] = 'partial'
        status['message'] = (
            'Downloaded new run: '
            + ', '.join(f'{k} {sync_plan.plan[k]}' for k in updated)
            + '; failed: '
            + '; '.join(f'{k}: {v}' for k, v in sync_plan.errors.items())
        )
    elif sync_plan.errors:
        status['last_result'] = 'error'
        status['message'] = '; '.join(
            f'{k}: {v}' for k, v in sync_plan.errors.items()
        )
    else:
        status['last_result'] = 'up_to_date'
        status['message'] = 'All models already have the newest published run.'
    return status


def _validate_selected_models(models: Sequence[str] | None) -> list[str]:
    """Resolve, deduplicate (preserving order), and validate models."""
    raw = list(models) if models is not None else list(DEFAULT_SYNC_MODELS)
    selected = list(dict.fromkeys(raw))
    for m in selected:
        if m not in DYNAMICAL_MODELS:
            raise ValueError(
                f'Unsupported weather model {m!r}. Supported:'
                f' {list(DYNAMICAL_MODELS)}'
            )
    return selected


def sync_all_models(  # noqa: PLR0913
    data_dir: str | Path,
    models: Sequence[str] | None = None,
    *,
    force: bool = False,
    log: Callable[[str], None] | None = None,
    catalog: Any = None,  # noqa: ANN401
    open_dataset: Callable[[Any, str], xr.Dataset] | None = None,
    cpc_cache_dir: str | Path | None = None,
    hres_fs: Any = None,  # noqa: ANN401
    now: datetime.datetime | None = None,
    max_workers: int = 2,
    extra_status: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check upstream sources and download models whose newest run changed.

    Acquires an exclusive OS/atomic lockfile before network planning so
    concurrent runs cannot race, removes any abandoned ``*.partial`` staging
    directories once the lock is held, isolates per-model upstream errors so
    healthy models still update, closes opened datasets in ``try/finally``,
    and never writes ``sync_status.json`` when the lock is not held.

    Args:
      data_dir: Explicit local root directory for downloaded runs.
      models: Optional sequence of model keys to synchronize.
      force: Re-download even when the newest run is already on disk.
      log: Optional line logger callback (defaults to late-bound
        ``logger.info``).
      catalog: Optional pre-opened STAC catalog (or test stub).
      open_dataset: Optional ``(catalog, dataset_id) -> xr.Dataset`` opener.
      cpc_cache_dir: Optional NOAA PSL CPC NetCDF cache directory.
      hres_fs: Optional GCS filesystem stand-in for ECMWF HRES.
      now: Optional timezone-aware UTC timestamp.
      max_workers: Maximum concurrent stream extraction workers.
      extra_status: Optional extra key/value fields persisted into
        ``sync_status.json`` under ``.sync.lock`` (cannot override core sync
        status keys).

    Raises:
      ValueError: If ``data_dir`` or ``cpc_cache_dir`` is unsafe or an
        unsupported model is given.
    """
    log_fn = _resolve_log(log)
    root = require_data_dir(data_dir)
    runs_root = root / 'runs'
    if is_link_or_junction(runs_root):
        raise ValueError(f'Runs directory must not be a symlink: {runs_root}')
    runs_root.mkdir(parents=True, exist_ok=True)
    moment = _resolve_now(now)
    selected_models = _validate_selected_models(models)
    raw_cpc_dir = (
        require_data_dir(cpc_cache_dir)
        if cpc_cache_dir is not None
        else root / 'cpc_cache'
    )
    if is_link_or_junction(raw_cpc_dir):
        raise ValueError(
            f'CPC cache directory must not be a symlink: {raw_cpc_dir}'
        )
    cpc_dir = assert_no_symlink_components(raw_cpc_dir, label='cpc_cache_dir')
    sources = {
        m: SOURCE_LABELS[DYNAMICAL_MODELS[m]['source']] for m in selected_models
    }
    source_summary = ', '.join(dict.fromkeys(sources.values()))
    status_path = root / SYNC_STATUS_FILE

    with _sync_lock(root, moment.timestamp()) as lock_acquired:
        if not lock_acquired:
            busy_status: dict[str, Any] = dict(extra_status or {})
            busy_status.update(
                {
                    'last_check_utc': utc_now_str(moment),
                    'source': source_summary,
                    'sources': sources,
                    'last_result': 'busy',
                    'message': (
                        'Another synchronisation is in progress (sync lock'
                        ' held).'
                    ),
                }
            )
            log_fn(busy_status['message'])
            return busy_status

        status = read_sync_status(root)
        if extra_status:
            status.update(extra_status)
        status.update(
            {
                'last_check_utc': utc_now_str(moment),
                'source': source_summary,
                'sources': sources,
            }
        )

        _cleanup_abandoned_partials(runs_root, log_fn)

        run_dir, current = current_models_metadata(root)
        sync_plan = _SyncPlan()
        updated: list[str] = []
        try:
            _plan_models(
                selected_models,
                run_dir,
                current,
                sync_plan,
                force=force,
                log=log_fn,
                catalog=catalog,
                open_dataset=open_dataset,
                cpc_dir=cpc_dir,
                hres_fs=hres_fs,
                moment=moment,
            )
            if sync_plan.plan:
                updated = _stage_and_commit_run(
                    root,
                    runs_root,
                    selected_models,
                    sync_plan,
                    current=current,
                    force=force,
                    moment=moment,
                    log=log_fn,
                    hres_fs=hres_fs,
                    max_workers=max_workers,
                )
                if updated:
                    status['last_success_utc'] = utc_now_str(moment)
            elif not sync_plan.errors:
                status['last_success_utc'] = utc_now_str(moment)
        finally:
            sync_plan.close_datasets()

        _finalize_sync_status(root, status, updated, sync_plan)
        return _write_status(status_path, status, log_fn)


def sync_model(  # noqa: PLR0913
    data_dir: str | Path,
    model_key: str,
    *,
    force: bool = False,
    log: Callable[[str], None] | None = None,
    catalog: Any = None,  # noqa: ANN401
    open_dataset: Callable[[Any, str], xr.Dataset] | None = None,
    cpc_cache_dir: str | Path | None = None,
    hres_fs: Any = None,  # noqa: ANN401
    now: datetime.datetime | None = None,
    extra_status: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Synchronize a single model into ``data_dir``."""
    return sync_all_models(
        data_dir=data_dir,
        models=[model_key],
        force=force,
        log=log,
        catalog=catalog,
        open_dataset=open_dataset,
        cpc_cache_dir=cpc_cache_dir,
        hres_fs=hres_fs,
        now=now,
        extra_status=extra_status,
    )


class WeatherSynchronizer:
    """Manage scheduled and on-demand forecast synchronization in a data_dir."""

    def __init__(
        self,
        data_dir: str | Path,
        models: Sequence[str] | None = None,
        cpc_cache_dir: str | Path | None = None,
    ):
        """Initialize the synchronizer with explicit paths and model subset."""
        self.data_dir = require_data_dir(data_dir)
        self.models = (
            list(dict.fromkeys(models))
            if models is not None
            else list(DEFAULT_SYNC_MODELS)
        )
        raw_cpc = (
            require_data_dir(cpc_cache_dir)
            if cpc_cache_dir is not None
            else self.data_dir / 'cpc_cache'
        )
        if is_link_or_junction(raw_cpc):
            raise ValueError(
                f'CPC cache directory must not be a symlink: {raw_cpc}'
            )
        self.cpc_cache_dir = assert_no_symlink_components(
            raw_cpc, label='cpc_cache_dir'
        )

    def current_run_dir(self) -> Path | None:
        """Return the resolved current run directory, or None if not synced."""
        return current_run_dir(self.data_dir)

    def list_runs(self) -> list[dict[str, Any]]:
        """List all available forecast runs in ``data_dir``."""
        return list_available_runs(self.data_dir)

    def get_status(self) -> dict[str, Any]:
        """Return the synchronization status dictionary."""
        return read_sync_status(self.data_dir)

    def sync_all(  # noqa: PLR0913
        self,
        *,
        force: bool = False,
        log: Callable[[str], None] | None = None,
        catalog: Any = None,  # noqa: ANN401
        open_dataset: Callable[[Any, str], xr.Dataset] | None = None,
        hres_fs: Any = None,  # noqa: ANN401
        now: datetime.datetime | None = None,
        extra_status: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Synchronize all configured models."""
        return sync_all_models(
            data_dir=self.data_dir,
            models=self.models,
            force=force,
            log=log,
            catalog=catalog,
            open_dataset=open_dataset,
            cpc_cache_dir=self.cpc_cache_dir,
            hres_fs=hres_fs,
            now=now,
            extra_status=extra_status,
        )

    def sync_model(  # noqa: PLR0913
        self,
        model_key: str,
        *,
        force: bool = False,
        log: Callable[[str], None] | None = None,
        catalog: Any = None,  # noqa: ANN401
        open_dataset: Callable[[Any, str], xr.Dataset] | None = None,
        hres_fs: Any = None,  # noqa: ANN401
        now: datetime.datetime | None = None,
        extra_status: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Synchronize a single model."""
        return sync_model(
            data_dir=self.data_dir,
            model_key=model_key,
            force=force,
            log=log,
            catalog=catalog,
            open_dataset=open_dataset,
            cpc_cache_dir=self.cpc_cache_dir,
            hres_fs=hres_fs,
            now=now,
            extra_status=extra_status,
        )
