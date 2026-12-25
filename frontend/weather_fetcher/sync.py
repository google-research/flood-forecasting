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
renamed to ``<data_dir>/runs/<run>`` and exposed through the
``<data_dir>/current`` symlink only after every selected model has either been
extracted or carried over from the previous run.

Missing upstream values stay ``NaN`` end to end: no plane is filled with
zeros, no lead step is interpolated, and no target cell is sampled from a
neighbouring source cell. Coarser source grids (NOAA CPC 0.5 deg) are mapped
by picking the source cell that contains each target cell centre; finer grids
(NASA IMERG 0.1 deg, NOAA HRRR 3 km) are averaged over the source cells whose
centres fall inside each target cell and become ``NaN`` when fewer than
``MIN_VALID_RESAMPLE_FRACTION`` of those cells are finite.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import json
import math
import os
import re
import secrets
import shutil
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse

from frontend.weather_fetcher.config import (
    CPC_CACHE_REFRESH_HOURS,
    CPC_MAX_PUBLICATION_LAG_DAYS,
    DEFAULT_MSLP_OFFSET_HPA,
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
from frontend.weather_fetcher.grib2 import (
    decode_grib2_message,
    fetch_byte_range,
    parse_ecmwf_index,
)
from openhydronet.multimet.utils.cpc import (
    EXPECTED_PSL_LATS,
    EXPECTED_PSL_LONS,
    NOAA_PSL_URL_TEMPLATE,
    ensure_psl_cpc_netcdf,
)
from openhydronet.multimet.utils.http import check_http_url_exists

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

# ECMWF Open Data (gs://ecmwf-open-data) IFS HRES 0.25 deg surface GRIB2.
_HRES_BUCKET: str = ECMWF_OPEN_DATA_BUCKET
_HRES_LEAD_HOURS: tuple[int, ...] = MODEL_NATIVE_LEAD_HOURS['ecmwf_hres']
_HRES_STREAM_TO_PARAM: dict[str, str] = {
    'precip': 'tp',
    'temp': '2t',
    'mslp': 'msl',
    'u10': '10u',
    'v10': '10v',
}
# Raw GRIB2 units of each parameter ("tp" is metres accumulated since init).
_HRES_PARAM_UNITS: dict[str, str] = {
    'tp': 'm',
    '2t': 'K',
    'msl': 'Pa',
    '10u': 'm s-1',
    '10v': 'm s-1',
}
# Only the 00z and 12z cycles extend to 240 h.
_HRES_CYCLES: tuple[str, ...] = ('12z', '00z')
_HRES_LOOKBACK_DAYS: int = 5

# A lead plane counts as published when it holds at least this fraction of the
# finite cells of the reference plane (the first lead after lead 0).
_MAX_PLANE_DEFICIT_FRACTION: float = 0.01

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

# Staging directories older than this are never considered live.
_STALE_PARTIAL_MAX_AGE_S: float = 24.0 * 3600.0
_SYNC_LOCK_FILENAME: str = '.sync.lock'
DEFAULT_STAC_TIMEOUT_S: float = 30.0
_SAFE_RUN_NAME_RE = re.compile(r'^[A-Za-z0-9._-]+$')
_MIN_PARTIAL_NAME_PARTS: int = 3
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


class IncompleteRunError(RuntimeError):
    """Raised when the newest upstream run has not been fully published yet."""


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


def require_data_dir(data_dir: str | Path | None) -> Path:
    """Validate that an explicit ``data_dir`` path was supplied."""
    if data_dir is None or str(data_dir).strip() == '':
        raise ValueError(
            'An explicit data_dir path is required for'
            ' frontend.weather_fetcher.'
        )
    return Path(data_dir).expanduser().resolve()


def _atomic_temp_suffix() -> str:
    """Return a process-, thread-, and nonce-scoped temp suffix."""
    return (
        f'tmp.{os.getpid()}.{threading.get_ident()}.'
        f'{secrets.token_hex(_NONCE_BYTES)}'
    )


def write_json_atomic(path: str | Path, data: Mapping[str, Any]) -> None:
    """Atomically write a JSON dictionary to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f'{target.name}.{_atomic_temp_suffix()}')
    replaced = False
    try:
        tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
        tmp.replace(target)
        replaced = True
    finally:
        if not replaced:
            with contextlib.suppress(OSError):
                tmp.unlink()


def read_json_if_exists(path: str | Path) -> dict[str, Any] | None:
    """Read a JSON file if it exists and is non-empty."""
    target = Path(path)
    if not target.is_file() or target.stat().st_size == 0:
        return None
    return json.loads(target.read_text(encoding='utf-8'))


def _global_grid_axes() -> tuple[np.ndarray, np.ndarray]:
    """Return the viewer grid cell-centre latitudes (90..-90) and longitudes."""
    glats = np.linspace(90.0, -90.0, N_LAT, dtype=np.float64)
    glons = np.linspace(-180.0, 180.0, N_LON, endpoint=False, dtype=np.float64)
    return glats, glons


def _wrap_longitudes(lons: object) -> np.ndarray:
    """Map longitudes onto ``[-180, 180)``."""
    return ((np.asarray(lons, dtype=np.float64) + 180.0) % 360.0) - 180.0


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
# Spatial regridding onto the 0.25 deg viewer grid
# ---------------------------------------------------------------------------


def _axis_bin_matrix(
    src: object,
    targets: np.ndarray,
    *,
    periodic: bool,
) -> sparse.csr_matrix:
    """Build the ``(n_target, n_src)`` 0/1 map of one coordinate axis.

    When the source spacing is not coarser than the target spacing every source
    centre is assigned to the target cell that contains it (area binning). When
    the source is coarser, each target centre picks the single source cell that
    contains it; target centres outside the source domain get no entry.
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
        idx = np.rint(pos)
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
        row = np.rint((90.0 - flat_lat) / GRID_DEG)
        col = np.mod(np.rint((flat_lon + 180.0) / GRID_DEG), N_LON)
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


def _build_2d_to_global_reprojector(
    lat2d: object, lon2d: object
) -> _GridReprojector:
    """Build the area-binning reprojector for a 2-D lat/lon source grid."""
    return _GridReprojector(lat2d, lon2d)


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


def current_run_dir(data_dir: str | Path) -> Path | None:
    """Return the resolved directory '<data_dir>/current' points to, or None."""
    root = require_data_dir(data_dir)
    link = root / 'current'
    if link.is_dir():
        return link.resolve()
    return None


def load_run_metadata(
    target_dir: str | Path,
) -> dict[str, dict[str, Any]]:
    """Read archived-run metadata (init time, lead steps) keyed by model."""
    folder = require_data_dir(target_dir)
    meta = read_json_if_exists(folder / RUN_METADATA_FILE)
    if not meta:
        return {}
    runs: dict[str, dict[str, Any]] = {}
    for dataset_key, dataset in (meta.get('datasets') or {}).items():
        model_key = dataset.get('model') or RUN_DATASET_TO_MODEL.get(
            dataset_key
        )
        if model_key not in SUPPORTED_MODELS or not dataset.get('init_time'):
            continue
        init_time = str(dataset['init_time'])
        if not init_time.endswith('Z'):
            init_time += 'Z'
        lead_hours = dataset.get('lead_hours')
        runs[model_key] = {
            'init_time': init_time,
            'lead_steps': int(dataset.get('lead_steps') or 0),
            'lead_hours': [int(h) for h in lead_hours] if lead_hours else None,
            'downloaded_utc': (
                dataset.get('downloaded_utc') or meta.get('last_updated_utc')
            ),
            'title': dataset.get('title'),
            'source': dataset.get('source'),
            'mslp_offset_hpa': float(
                dataset.get('mslp_offset_hpa', DEFAULT_MSLP_OFFSET_HPA)
            ),
        }
    return runs


def list_available_runs(data_dir: str | Path) -> list[dict[str, Any]]:
    """List completed forecast run directories under '<data_dir>/runs'."""
    root = require_data_dir(data_dir)
    runs_dir = root / 'runs'
    active = current_run_dir(root)
    results: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        return results
    for item in sorted(runs_dir.iterdir()):
        if not item.is_dir() or item.name.endswith('.partial'):
            continue
        resolved = item.resolve()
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
    """Read ``sync_status.json`` from ``data_dir`` if present."""
    root = require_data_dir(data_dir)
    return read_json_if_exists(root / SYNC_STATUS_FILE) or {}


def current_models_metadata(
    data_dir: str | Path,
) -> tuple[Path | None, dict[str, dict[str, Any]]]:
    """Return ``(active_run_dir, model_key -> dataset entry)`` of active run."""
    root = require_data_dir(data_dir)
    run_dir = current_run_dir(root)
    meta = read_json_if_exists(run_dir / RUN_METADATA_FILE) if run_dir else None
    models: dict[str, dict[str, Any]] = {}
    for entry in ((meta or {}).get('datasets') or {}).values():
        if entry.get('model'):
            models[entry['model']] = entry
    return run_dir, models


def _validate_run_name(run_name: str) -> str:
    """Validate that ``run_name`` is a safe single path segment."""
    if (
        not isinstance(run_name, str)
        or not _SAFE_RUN_NAME_RE.fullmatch(run_name)
        or run_name in {'.', '..'}
        or '..' in run_name
    ):
        raise ValueError(
            f'Invalid run_name {run_name!r}: must match ^[A-Za-z0-9._-]+$ and'
            ' must not contain path traversal segments.'
        )
    return run_name


def swap_current_symlink(data_dir: str | Path, run_name: str) -> Path:
    """Atomically repoint '<data_dir>/current' to 'runs/<run_name>'.

    Args:
      data_dir: Explicit local root directory of downloaded runs.
      run_name: Safe name of an existing directory under '<data_dir>/runs'.

    Returns:
      Path of the 'current' symlink.

    Raises:
      ValueError: If ``run_name`` fails safe-name validation or escapes
        ``<data_dir>/runs``.
      FileNotFoundError: If 'runs/<run_name>' is not an existing directory.
    """
    _validate_run_name(run_name)
    root = require_data_dir(data_dir)
    runs_root = (root / 'runs').resolve()
    target = root / 'runs' / run_name
    resolved_target = target.resolve()
    if (
        not resolved_target.is_relative_to(runs_root)
        or resolved_target == runs_root
    ):
        raise ValueError(
            f'Run directory {run_name!r} resolves outside {runs_root}:'
            f' {resolved_target}'
        )
    if not target.is_dir():
        raise FileNotFoundError(f'Run directory does not exist: {target}')
    tmp = root / f'current.{_atomic_temp_suffix()}'
    tmp.symlink_to(Path('runs') / run_name, target_is_directory=True)
    replaced = False
    try:
        current_link = root / 'current'
        if os.name == 'nt' and os.path.lexists(current_link):
            current_link.unlink()
        tmp.replace(current_link)
        replaced = True
    finally:
        if not replaced:
            with contextlib.suppress(OSError):
                tmp.unlink()
    return current_link


def prune_old_runs(
    data_dir: str | Path,
    keep_previous: int = KEEP_PREVIOUS_RUNS,
) -> None:
    """Delete superseded completed runs, keeping current and recent ones.

    Staging directories (``*.partial``) are never touched; they belong to a
    running synchronisation or are cleaned up by ``sync_all_models`` once their
    owning process is gone.
    """
    root = require_data_dir(data_dir)
    runs_dir = root / 'runs'
    if not runs_dir.is_dir():
        return
    current = current_run_dir(root)
    finished = sorted(
        p.name
        for p in runs_dir.iterdir()
        if p.is_dir() and not p.name.endswith('.partial')
    )
    keep = set(finished[-(max(0, keep_previous) + 1) :])
    for name in finished:
        path = runs_dir / name
        if name in keep or (current is not None and path.resolve() == current):
            continue
        shutil.rmtree(path, ignore_errors=True)


def _partial_dir_pid(path: Path) -> int | None:
    """Extract the owning pid from a '<run>.<pid>.partial' directory name."""
    parts = path.name.split('.')
    if (
        len(parts) < _MIN_PARTIAL_NAME_PARTS
        or parts[-1] != 'partial'
        or not parts[-2].isdigit()
    ):
        return None
    return int(parts[-2])


def _pid_is_alive(pid: int) -> bool | None:
    """Return whether ``pid`` is running, or None when it cannot be known."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    proc_root = Path('/proc')
    if proc_root.is_dir():
        return (proc_root / str(pid)).exists()
    result: bool | None = True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        result = False
    except PermissionError:
        result = True
    except OSError:
        result = None
    return result


def _classify_partial_dirs(
    runs_root: Path, now_epoch: float
) -> tuple[list[Path], list[Path]]:
    """Split staging directories into ``(live, stale)`` by owner pid and age."""
    live: list[Path] = []
    stale: list[Path] = []
    for item in runs_root.iterdir():
        if not item.is_dir() or not item.name.endswith('.partial'):
            continue
        age_s = now_epoch - item.stat().st_mtime
        pid = _partial_dir_pid(item)
        alive = _pid_is_alive(pid) if pid is not None else None
        if alive is None:
            is_live = age_s < _STALE_PARTIAL_MAX_AGE_S
        else:
            is_live = alive and age_s < _STALE_PARTIAL_MAX_AGE_S
        (live if is_live else stale).append(item)
    return live, stale


def _read_lock_pid(lock_path: Path) -> int | None:
    """Read the integer PID recorded in a lockfile, or None if unavailable."""
    try:
        text = lock_path.read_text(encoding='utf-8').strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _is_atomic_lock_stale(lock_path: Path, now_epoch: float) -> bool:
    """Return True when an O_EXCL lockfile belongs to a dead or expired PID."""
    try:
        age_s = now_epoch - lock_path.stat().st_mtime
    except OSError:
        return False
    pid = _read_lock_pid(lock_path)
    alive = _pid_is_alive(pid) if pid is not None else None
    if alive is False:
        return True
    return age_s >= _STALE_PARTIAL_MAX_AGE_S


@contextlib.contextmanager
def _sync_lock(root: Path, now_epoch: float) -> Iterator[bool]:
    """Acquire an exclusive non-blocking OS/atomic lockfile for ``root``.

    Uses ``fcntl.flock(LOCK_EX | LOCK_NB)`` on POSIX so kernel crash cleanup
    is immediate and both multi-process and multi-thread sync calls exclude
    each other atomically before network planning. Falls back to an atomic
    ``O_CREAT | O_EXCL`` lockfile with stale-PID recovery when ``fcntl`` is
    unavailable.
    """
    lock_path = root / _SYNC_LOCK_FILENAME
    if _fcntl is not None:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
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
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            os.close(fd)
        return

    acquired_fd: int | None = None
    for _ in range(_LOCK_RETRY_ATTEMPTS):
        try:
            acquired_fd = os.open(
                lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
            )
            break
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
        with contextlib.suppress(OSError):
            lock_path.unlink()


# ---------------------------------------------------------------------------
# dynamical.org forecast and analysis datasets
# ---------------------------------------------------------------------------


def _validate_https_url(url: str) -> str:
    """Validate that ``url`` uses ``https://`` with a non-empty host."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != 'https' or not parsed.netloc:
        raise ValueError(
            f"URL must use the 'https://' scheme with a host, got {url!r}."
        )
    return url


def open_dynamical_catalog(
    catalog_url: str = STAC_CATALOG_URL,
    *,
    timeout: float = DEFAULT_STAC_TIMEOUT_S,
) -> Any:  # noqa: ANN401
    """Open the dynamical.org STAC catalog over HTTPS with a bounded timeout."""
    if (
        isinstance(timeout, bool)
        or not math.isfinite(float(timeout))
        or float(timeout) <= 0.0
    ):
        raise ValueError(
            f'timeout must be a finite positive number, got {timeout!r}.'
        )
    _validate_https_url(catalog_url)

    import pystac  # noqa: PLC0415
    import requests  # noqa: PLC0415

    req_timeout = float(timeout)

    class _TimeoutHttpsStacIO(pystac.StacIO):
        """Read-only StacIO enforcing HTTPS URLs and bounded HTTP timeouts."""

        def read_text(
            self,
            source: Any,  # noqa: ANN401
            *args: object,
            **kwargs: object,
        ) -> str:
            del args, kwargs
            href = str(os.fspath(source))
            _validate_https_url(href)
            resp = requests.get(
                href,
                headers={
                    'User-Agent': (
                        f'OpenHydroNet/2.0 pystac/{pystac.__version__}'
                    ),
                    **self.headers,
                },
                timeout=req_timeout,
            )
            resp.raise_for_status()
            _validate_https_url(resp.url)
            return resp.text

        def write_text(
            self,
            dest: Any,  # noqa: ANN401
            txt: str,
            *args: object,
            **kwargs: object,
        ) -> None:
            del dest, txt, args, kwargs
            raise NotImplementedError('dynamical.org STAC client is read-only.')

    return pystac.Catalog.from_file(catalog_url, stac_io=_TimeoutHttpsStacIO())


def open_dynamical_dataset(
    catalog: Any,  # noqa: ANN401
    dataset_id: str,
) -> xr.Dataset:
    """Open an Icechunk Zarr store for a dynamical.org dataset."""
    import icechunk  # noqa: PLC0415

    collection = catalog.get_child(dataset_id)
    if collection is None:
        raise ValueError(f'{dataset_id} is not in {STAC_CATALOG_URL}')
    href = _validate_https_url(collection.assets['icechunk-https'].href)
    repo = icechunk.Repository.open(icechunk.http_storage(href))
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
    log: Callable[[str], None] = print,
    band_rows: int = _ANALYSIS_BAND_ROWS,
) -> tuple[dict[str, Any] | None, IncompleteRunError | None]:
    """Extract trailing 10-day 3-hourly precipitation from an analysis store."""
    dataset_id = cfg['dataset']
    if tuple(cfg['streams']) != ('precip',):
        raise ValueError(
            f'{dataset_id}: analysis datasets only provide the precip stream.'
        )
    var = STREAM_VARIABLES['precip']
    if var not in ds:
        raise KeyError(f'{dataset_id} has no variable {var!r}.')
    da = ds[var]
    if tuple(da.dims) != ('time', 'latitude', 'longitude'):
        raise ValueError(
            f'{dataset_id}: expected dims (time, latitude, longitude), got'
            f' {tuple(da.dims)}.'
        )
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
        log(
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

    t0 = time.time()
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
    stored = to_stored_units(
        'precip', planes, source_units=da.attrs.get('units')
    )
    stored.tofile(str(out_dir / f'{model_key}_precip.bin'))
    log(
        f'   -> {model_key}_precip.bin: {len(leads)} leads in'
        f' {time.time() - t0:.1f}s'
    )
    return {
        'id': dataset_id,
        'type': 'analysis',
        'model': model_key,
        'title': cfg['title'],
        'source': SOURCE_LABELS[cfg['source']],
        'init_time': init_str,
        'lead_steps': len(leads),
        'lead_hours': leads,
        'streams': ['precip'],
        'variables': [var],
        'mslp_offset_hpa': MSLP_OFFSET_HPA,
        'accumulation_window': (
            f'mean rate over the {STEP_HOURS} h ending at each lead'
            f' ({window.frame_minutes} min frames)'
        ),
        'downloaded_utc': utc_now_str(),
    }, None


def _build_regridder(ds: xr.Dataset) -> Callable[[np.ndarray], np.ndarray]:
    """Build the spatial regridder matching ``ds``'s latitude/longitude dims."""
    if ds['latitude'].ndim == _MIN_RECTILINEAR_DIM:
        reprojector = _build_2d_to_global_reprojector(
            ds['latitude'].values, ds['longitude'].values
        )
        return reprojector.apply
    src_lats = np.asarray(ds['latitude'].values, dtype=np.float64)
    src_lons = np.asarray(ds['longitude'].values, dtype=np.float64)

    def _regrid(planes: np.ndarray) -> np.ndarray:
        return _resample_1d_rectilinear_to_global(planes, src_lats, src_lons)

    return _regrid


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
    regrid: Callable[[np.ndarray], np.ndarray]


def _prepare_forecast_spec(
    ds: xr.Dataset, model_key: str, cfg: Mapping[str, Any]
) -> _ForecastExtractionSpec:
    """Validate forecast coordinates and build an extraction specification."""
    dataset_id = cfg['dataset']
    init_val = ds['init_time'].to_numpy()[-1]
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
        regrid=_build_regridder(ds),
    )


def _extract_single_dynamical_stream(
    ds: xr.Dataset,
    spec: _ForecastExtractionSpec,
    stream: str,
    out_dir: Path,
    log: Callable[[str], None],
) -> IncompleteRunError | None:
    """Extract, validate, regrid, and write one dynamical.org stream."""
    var = STREAM_VARIABLES[stream]
    da = ds[var].sel(**spec.sel)
    is_precip = stream == 'precip'
    units = da.attrs.get('units')
    t0 = time.time()
    ref_plane = da.isel(lead_time=spec.in_idx[spec.ref_pos]).to_numpy()
    ref_count = int(np.isfinite(ref_plane).sum())
    del ref_plane
    if ref_count == 0:
        return IncompleteRunError(
            f'{spec.dataset_id} {spec.init_str}: {var} has no data at lead'
            f' {spec.in_leads[spec.ref_pos]} h yet.'
        )
    last_count = int(
        np.isfinite(da.isel(lead_time=spec.in_idx[-1]).to_numpy()).sum()
    )
    if last_count < (1.0 - _MAX_PLANE_DEFICIT_FRACTION) * ref_count:
        return IncompleteRunError(
            f'{spec.dataset_id} {spec.init_str}: {var} lead'
            f' {spec.in_leads[-1]} h not published yet.'
        )
    if is_precip:
        load_idx, loaded_leads, start = spec.in_idx, spec.in_leads, 1
    else:
        load_idx = [spec.in_idx[p] for p in spec.out_pos]
        loaded_leads, start = spec.out_leads, 0
    raw = np.asarray(da.isel(lead_time=load_idx).to_numpy(), dtype=np.float32)
    bad_lead = _first_deficient_lead(raw, loaded_leads, ref_count, start)
    if bad_lead is not None:
        return IncompleteRunError(
            f'{spec.dataset_id} {spec.init_str}: {var} lead {bad_lead} h not'
            ' published yet.'
        )
    grid = spec.regrid(raw)
    del raw
    planes = (
        aggregate_rates(grid, spec.in_leads, spec.out_leads)
        if is_precip
        else grid
    )
    del grid
    stored = to_stored_units(stream, planes, source_units=units)
    stored.tofile(str(out_dir / f'{spec.model_key}_{stream}.bin'))
    log(
        f'   -> {spec.model_key}_{stream}.bin: {len(spec.out_leads)} leads in'
        f' {time.time() - t0:.1f}s'
    )
    return None


def _extract_model_streams(  # noqa: PLR0913, PLR0917
    ds: xr.Dataset,
    model_key: str,
    cfg: Mapping[str, Any],
    out_dir: Path,
    log: Callable[[str], None] = print,
    max_workers: int = 2,
) -> tuple[dict[str, Any] | None, IncompleteRunError | None]:
    """Extract binary streams for the newest run of a dynamical.org dataset."""
    if cfg.get('source') == 'dynamical_analysis' or 'init_time' not in ds.dims:
        return _extract_dynamical_analysis_streams(
            ds, model_key, cfg, out_dir, log=log
        )
    spec = _prepare_forecast_spec(ds, model_key, cfg)
    streams = tuple(cfg['streams'])
    workers = max(1, min(int(max_workers), len(streams)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(
            pool.map(
                lambda s: _extract_single_dynamical_stream(
                    ds, spec, s, out_dir, log
                ),
                streams,
            )
        )
    for err in results:
        if err is not None:
            return None, err

    entry: dict[str, Any] = {
        'id': spec.dataset_id,
        'type': 'forecast',
        'model': model_key,
        'title': cfg['title'],
        'source': SOURCE_LABELS[cfg['source']],
        'init_time': spec.init_str,
        'lead_steps': len(spec.out_leads),
        'lead_hours': spec.out_leads,
        'streams': list(streams),
        'variables': [STREAM_VARIABLES[s] for s in streams],
        'mslp_offset_hpa': MSLP_OFFSET_HPA,
        'downloaded_utc': utc_now_str(),
    }
    if spec.member is not None:
        entry['ensemble_member'] = spec.member
    return entry, None


def download_model_run(  # noqa: PLR0913, PLR0917
    ds: xr.Dataset,
    model_key: str,
    cfg: Mapping[str, Any],
    out_dir: str | Path,
    log: Callable[[str], None] = print,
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
    """Return an anonymous gcsfs file system."""
    import gcsfs  # noqa: PLC0415

    return gcsfs.GCSFileSystem(token='anon')  # noqa: S106


def _hres_prefix(date_str: str, cycle: str, lead_h: int) -> str:
    """Return object prefix (without extension) of one HRES surface step."""
    hh = cycle[:2]
    return (
        f'{_HRES_BUCKET}/{date_str}/{cycle}/ifs/0p25/oper/'
        f'{date_str}{hh}0000-{lead_h}h-oper-fc'
    )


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
    idx_text = gcs.cat(f'{prefix}.index').decode('utf-8')
    wanted = set(_HRES_STREAM_TO_PARAM.values())
    byte_ranges = parse_ecmwf_index(idx_text, wanted)
    missing = sorted(wanted - set(byte_ranges))
    if missing:
        raise KeyError(f'{prefix}.index lacks surface parameters {missing}.')

    decoded: dict[str, np.ndarray] = {}
    grib_path = f'{prefix}.grib2'
    for param, (start_b, end_b) in byte_ranges.items():
        msg_bytes = fetch_byte_range(gcs, grib_path, start_b, end_b)
        decoded[param] = decode_grib2_message(
            msg_bytes, (N_LAT, N_LON), param=param, context=f'{prefix}.grib2'
        ).astype(np.float32)
    return decoded


def _extract_hres_streams(  # noqa: PLR0913, PLR0917
    model_key: str,
    cfg: Mapping[str, Any],
    out_dir: Path,
    log: Callable[[str], None] = print,
    fs: Any = None,  # noqa: ANN401
    leads: Sequence[int] | None = None,
    max_workers: int = 16,
    now: datetime.datetime | None = None,
    run_info: tuple[str, str, str] | None = None,
) -> tuple[dict[str, Any] | None, IncompleteRunError | None]:
    """Download ECMWF IFS HRES 0.25 deg GRIB2 streams from GCS Open Data."""
    gcs = fs if fs is not None else _anonymous_gcs()
    info = run_info if run_info is not None else _latest_hres_run_info(gcs, now)
    if info is None:
        return None, IncompleteRunError(
            f'ecmwf_open_data: no complete {MAX_LEAD_HOURS} h HRES run'
            f' (00z/12z) found in the last {_HRES_LOOKBACK_DAYS} days.'
        )
    date_str, cycle, init_str = info
    native = leads if leads is not None else _HRES_LEAD_HOURS
    lead_list = [int(h) for h in native]
    out_leads = output_lead_hours(lead_list)
    out_pos = [lead_list.index(h) for h in out_leads]
    t0 = time.time()
    log(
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
            tp_mm = raw * np.float32(_MM_PER_METRE)
            rates = np.empty_like(tp_mm)
            rates[0] = np.where(
                np.isfinite(tp_mm[0]), np.float32(0.0), np.float32(np.nan)
            )
            for i in range(1, len(lead_list)):
                dt_seconds = np.float32(
                    (lead_list[i] - lead_list[i - 1]) * _SECONDS_PER_HOUR
                )
                rates[i] = np.maximum(tp_mm[i] - tp_mm[i - 1], 0.0) / dt_seconds
            del tp_mm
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
        stored.tofile(str(out_dir / f'{model_key}_{stream}.bin'))

    log(
        f'   -> {model_key}: wrote {len(streams)} streams ({len(out_leads)}'
        f' leads) in {time.time() - t0:.1f}s'
    )
    return {
        'id': cfg['dataset'],
        'type': 'forecast',
        'model': model_key,
        'title': cfg['title'],
        'source': SOURCE_LABELS[cfg['source']],
        'init_time': init_str,
        'lead_steps': len(out_leads),
        'lead_hours': out_leads,
        'streams': list(streams),
        'variables': [STREAM_VARIABLES[s] for s in streams],
        'mslp_offset_hpa': MSLP_OFFSET_HPA,
        'downloaded_utc': utc_now_str(),
    }, None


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
    files: tuple[str, ...]


def _cpc_year_file(
    year: int,
    cache_dir: Path,
    now: datetime.datetime,
    log: Callable[[str], None],
    *,
    required: bool,
) -> str | None:
    """Return cached NOAA PSL ``precip.<year>.nc``, downloading if needed."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / f'precip.{year}.nc'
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
    stale = (
        local.exists()
        and (now.timestamp() - local.stat().st_mtime)
        > CPC_CACHE_REFRESH_HOURS * _SECONDS_PER_HOUR
    )
    if stale:
        log(
            f'   [noaa_cpc] refreshing {local.name} (cache older than'
            f' {CPC_CACHE_REFRESH_HOURS:g} h)'
        )
    return ensure_psl_cpc_netcdf(year, str(cache_dir), force_download=stale)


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


def _cpc_last_valid_date(
    nc_path: str, today: datetime.date, max_scan_days: int
) -> datetime.date | None:
    """Return newest date up to ``today`` with any finite value."""
    with xr.open_dataset(nc_path, decode_timedelta=False) as ds:
        dates = _validate_cpc_dataset(ds, nc_path)
        candidates = [i for i in range(len(dates)) if dates[i].date() <= today]
        for i in reversed(candidates[-max_scan_days:]):
            if np.isfinite(_cpc_day_plane(ds, i)).any():
                return dates[i].date()
    return None


def _cpc_read_days(
    nc_path: str, wanted: Sequence[datetime.date]
) -> dict[datetime.date, np.ndarray]:
    """Read the daily planes of ``wanted`` dates that carry any finite value."""
    planes: dict[datetime.date, np.ndarray] = {}
    with xr.open_dataset(nc_path, decode_timedelta=False) as ds:
        dates = _validate_cpc_dataset(ds, nc_path)
        lookup = {d.date(): i for i, d in enumerate(dates)}
        for day in wanted:
            index = lookup.get(day)
            if index is None:
                continue
            plane = _cpc_day_plane(ds, index)
            if np.isfinite(plane).any():
                planes[day] = plane
    return planes


def _find_cpc_last_valid_date(
    cache_dir: Path,
    now: datetime.datetime,
    log: Callable[[str], None],
) -> tuple[datetime.date, dict[int, str]]:
    """Locate the newest published CPC day and seed the year-file cache map."""
    today = now.date()
    files: dict[int, str] = {}
    last_valid: datetime.date | None = None
    current = _cpc_year_file(today.year, cache_dir, now, log, required=False)
    if current is not None:
        files[today.year] = current
        last_valid = _cpc_last_valid_date(current, today, _CPC_MAX_SCAN_DAYS)
    if last_valid is None:
        previous = _cpc_year_file(
            today.year - 1, cache_dir, now, log, required=True
        )
        if previous is None:
            raise RuntimeError(
                f'noaa_cpc: required {today.year - 1} CPC file was not'
                ' returned.'
            )
        files[today.year - 1] = previous
        last_valid = _cpc_last_valid_date(previous, today, _CPC_MAX_SCAN_DAYS)
    if last_valid is None:
        raise RuntimeError(
            f'noaa_cpc: no CPC day with data within {_CPC_MAX_SCAN_DAYS} days'
            f' before {today.isoformat()}.'
        )
    return last_valid, files


def _load_cpc_window(
    cache_dir: Path,
    now: datetime.datetime,
    log: Callable[[str], None] = print,
) -> _CpcWindow:
    """Load the newest ``_CPC_WINDOW_DAYS`` CPC days, stitching year files."""
    today = now.date()
    last_valid, files = _find_cpc_last_valid_date(cache_dir, now, log)
    lag_days = (today - last_valid).days
    if lag_days > CPC_MAX_PUBLICATION_LAG_DAYS:
        log(
            f'   [!] noaa_cpc: newest published day {last_valid.isoformat()}'
            f' lags {lag_days} days behind {today.isoformat()}'
            f' (> {CPC_MAX_PUBLICATION_LAG_DAYS})'
        )
    days = [
        last_valid - datetime.timedelta(days=_CPC_WINDOW_DAYS - 1 - k)
        for k in range(_CPC_WINDOW_DAYS)
    ]
    for year in sorted({d.year for d in days}):
        if year not in files:
            year_file = _cpc_year_file(year, cache_dir, now, log, required=True)
            if year_file is None:
                raise RuntimeError(
                    f'noaa_cpc: required {year} CPC file was not returned.'
                )
            files[year] = year_file
    planes = np.full(
        (len(days), *EXPECTED_PSL_LATS.shape, *EXPECTED_PSL_LONS.shape),
        np.nan,
        dtype=np.float32,
    )
    for year, path in files.items():
        wanted = [d for d in days if d.year == year]
        for day, plane in _cpc_read_days(path, wanted).items():
            planes[days.index(day)] = plane
    for k, day in enumerate(days):
        if not np.isfinite(planes[k]).any():
            log(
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
        files=tuple(files[y] for y in sorted(files)),
    )


def _extract_cpc_streams(
    model_key: str,
    cfg: Mapping[str, Any],
    out_dir: Path,
    window: _CpcWindow,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, Any] | None, IncompleteRunError | None]:
    """Write the NOAA CPC daily gauge analysis as a 0.25 deg precip stream."""
    t0 = time.time()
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
    stored.tofile(str(out_dir / f'{model_key}_precip.bin'))
    log(
        f'   -> {model_key}_precip.bin: {len(leads)} daily leads in'
        f' {time.time() - t0:.1f}s'
    )
    return {
        'id': cfg['dataset'],
        'type': 'analysis',
        'model': model_key,
        'title': cfg['title'],
        'source': SOURCE_LABELS[cfg['source']],
        'init_time': window.init_time,
        'lead_steps': len(leads),
        'lead_hours': leads,
        'day_dates': list(window.day_dates),
        'accumulation_window': (
            'each lead ends a 24 h CPC gauge day (nominally 12 UTC to 12 UTC);'
            ' the stored rate is the daily total divided by 24 h'
        ),
        'streams': ['precip'],
        'variables': [STREAM_VARIABLES['precip']],
        'mslp_offset_hpa': MSLP_OFFSET_HPA,
        'downloaded_utc': utc_now_str(),
    }, None


# ---------------------------------------------------------------------------
# Synchronisation driver
# ---------------------------------------------------------------------------


def _carry_forward_entries(
    root: Path,
    new_dir: Path,
    fresh: Mapping[str, dict[str, Any]],
    log: Callable[[str], None],
) -> dict[str, dict[str, Any]]:
    """Link or copy the current run's streams for models not refreshed now."""
    carried: dict[str, dict[str, Any]] = {}
    run_dir, current = current_models_metadata(root)
    if run_dir is None:
        return carried
    same_device = run_dir.stat().st_dev == new_dir.stat().st_dev
    for model_key, prev_entry in current.items():
        if model_key in fresh:
            continue
        sources = [
            run_dir / f'{model_key}_{stream}.bin'
            for stream in prev_entry.get('streams', [])
        ]
        if not sources or not all(src.is_file() for src in sources):
            log(f'[{model_key}] previous run is missing stream files; dropped')
            continue
        for src in sources:
            dst = new_dir / src.name
            if same_device:
                os.link(src, dst)
            else:
                shutil.copy2(src, dst)
        entry_copy = dict(prev_entry)
        if not entry_copy.get('source') and model_key in DYNAMICAL_MODELS:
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
        for ds in self.datasets.values():
            close_fn = getattr(ds, 'close', None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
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
    files_ok = all(
        (run_dir / f'{model_key}_{s}.bin').is_file()
        for s in have.get('streams', [])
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
    sync_plan = _SyncPlan()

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
            except Exception as exc:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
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
        if partial.exists():
            partial.unlink()


def _extract_planned_models(  # noqa: PLR0913
    selected_models: Sequence[str],
    sync_plan: _SyncPlan,
    new_dir: Path,
    *,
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
        try:
            if model_key in sync_plan.datasets:
                entry, err = _extract_model_streams(
                    sync_plan.datasets[model_key],
                    model_key,
                    cfg,
                    new_dir,
                    log=log,
                    max_workers=max_workers,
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
                )
        except Exception as exc:  # noqa: BLE001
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
) -> None:
    """Carry forward untouched models, write metadata, and swap ``current``."""
    entries.update(_carry_forward_entries(root, new_dir, entries, log))
    meta = {
        'status': 'HEALTHY',
        'source': ', '.join(
            dict.fromkeys(
                e.get('source') or SOURCE_LABELS[DYNAMICAL_MODELS[k]['source']]
                for k, e in entries.items()
            )
        ),
        'last_updated_utc': utc_now_str(),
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
            log=log,
            hres_fs=hres_fs,
            moment=moment,
            max_workers=max_workers,
        )
        if updated:
            _commit_staged_run(root, runs_root, new_dir, run_name, entries, log)
            promoted = True
            swap_current_symlink(root, run_name)
            prune_old_runs(root)
    finally:
        if not promoted and new_dir.exists():
            shutil.rmtree(new_dir, ignore_errors=True)
    return updated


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
    """Resolve and validate the requested model list."""
    selected = list(models) if models is not None else list(DEFAULT_SYNC_MODELS)
    for m in selected:
        if m not in DYNAMICAL_MODELS:
            raise ValueError(
                f'Unsupported weather model {m!r}. Supported:'
                f' {list(DYNAMICAL_MODELS)}'
            )
    return selected


def sync_all_models(  # noqa: PLR0913, PLR0917
    data_dir: str | Path,
    models: Sequence[str] | None = None,
    force: bool = False,  # noqa: FBT001, FBT002
    log: Callable[[str], None] = print,
    catalog: Any = None,  # noqa: ANN401
    open_dataset: Callable[[Any, str], xr.Dataset] | None = None,
    cpc_cache_dir: str | Path | None = None,
    hres_fs: Any = None,  # noqa: ANN401
    now: datetime.datetime | None = None,
    max_workers: int = 2,
) -> dict[str, Any]:
    """Check upstream sources and download models whose newest run changed.

    Acquires an exclusive OS/atomic lockfile before network planning so
    concurrent runs cannot race, isolates per-model upstream errors so healthy
    models still update, closes opened datasets in ``try/finally``, and always
    cleans up staging directories on failure.

    Raises:
      ValueError: If an unsupported model key is requested.
    """
    root = require_data_dir(data_dir)
    runs_root = root / 'runs'
    runs_root.mkdir(parents=True, exist_ok=True)
    moment = _resolve_now(now)
    selected_models = _validate_selected_models(models)
    cpc_dir = (
        Path(cpc_cache_dir).expanduser().resolve()
        if cpc_cache_dir is not None
        else root / 'cpc_cache'
    )
    sources = {
        m: SOURCE_LABELS[DYNAMICAL_MODELS[m]['source']] for m in selected_models
    }

    status_path = root / SYNC_STATUS_FILE
    status = read_sync_status(root)
    status.update(
        {
            'last_check_utc': utc_now_str(moment),
            'source': ', '.join(dict.fromkeys(sources.values())),
            'sources': sources,
        }
    )

    with _sync_lock(root, moment.timestamp()) as lock_acquired:
        if not lock_acquired:
            status['last_result'] = 'busy'
            status['message'] = (
                'Another synchronisation is in progress (sync lock held).'
            )
            return _write_status(status_path, status, log)

        live_partials, stale_partials = _classify_partial_dirs(
            runs_root, moment.timestamp()
        )
        for stale in stale_partials:
            log(f'Removing abandoned staging directory {stale.name}')
            shutil.rmtree(stale, ignore_errors=True)
        if live_partials:
            status['last_result'] = 'busy'
            status['message'] = (
                'Another synchronisation is in progress: '
                + ', '.join(p.name for p in live_partials)
            )
            return _write_status(status_path, status, log)

        run_dir, current = current_models_metadata(root)
        sync_plan = _SyncPlan()
        updated: list[str] = []
        try:
            sync_plan = _plan_models(
                selected_models,
                run_dir,
                current,
                force=force,
                log=log,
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
                    moment=moment,
                    log=log,
                    hres_fs=hres_fs,
                    max_workers=max_workers,
                )
                if updated:
                    status['last_success_utc'] = utc_now_str()
            elif not sync_plan.errors:
                status['last_success_utc'] = utc_now_str()
        finally:
            sync_plan.close_datasets()

        _finalize_sync_status(root, status, updated, sync_plan)
        return _write_status(status_path, status, log)


def sync_model(  # noqa: PLR0913, PLR0917
    data_dir: str | Path,
    model_key: str,
    force: bool = False,  # noqa: FBT001, FBT002
    log: Callable[[str], None] = print,
    catalog: Any = None,  # noqa: ANN401
    open_dataset: Callable[[Any, str], xr.Dataset] | None = None,
    cpc_cache_dir: str | Path | None = None,
    hres_fs: Any = None,  # noqa: ANN401
    now: datetime.datetime | None = None,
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
            list(models) if models is not None else list(DEFAULT_SYNC_MODELS)
        )
        self.cpc_cache_dir = (
            Path(cpc_cache_dir).expanduser().resolve()
            if cpc_cache_dir is not None
            else self.data_dir / 'cpc_cache'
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

    def sync_all(  # noqa: PLR0913, PLR0917
        self,
        force: bool = False,  # noqa: FBT001, FBT002
        log: Callable[[str], None] = print,
        catalog: Any = None,  # noqa: ANN401
        open_dataset: Callable[[Any, str], xr.Dataset] | None = None,
        hres_fs: Any = None,  # noqa: ANN401
        now: datetime.datetime | None = None,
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
        )

    def sync_model(  # noqa: PLR0913, PLR0917
        self,
        model_key: str,
        force: bool = False,  # noqa: FBT001, FBT002
        log: Callable[[str], None] = print,
        catalog: Any = None,  # noqa: ANN401
        open_dataset: Callable[[Any, str], xr.Dataset] | None = None,
        hres_fs: Any = None,  # noqa: ANN401
        now: datetime.datetime | None = None,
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
        )
