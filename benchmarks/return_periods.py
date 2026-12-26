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

"""End-to-end Caravan benchmark comparing ``return_periods`` vs. USGS R/Fortran.

Does NOT redistribute third-party USGS source code. Provides setup instructions
and optional compilation for the two official USGS reference repositories:
1. USGS ``peakfqr`` (Fortran ``emafit.f``, ``probfun.f``, ``imslfake.f``):
   https://code.usgs.gov/water/peakfqr.git
2. USGS CRAN ``MGBT`` (``MGBT17c``, ``MGBTcohn2013``, ``MGBTcohn2016``,
   ``MGBTnb``): https://github.com/cran/MGBT.git
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import logging
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib as mpl
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from benchmarks._common import (
    AREA_COLUMN_CANDIDATES,
    percentile_ladder,
    positive_float,
    positive_int,
)
from benchmarks._common import (
    decode_basin_id as _decode_basin_id,
)
from openhydronet.return_periods.exceptions import (
    DistributionParameterError,
    NotEnoughDataError,
)
from openhydronet.return_periods.generalized_expected_moments_algorithm import (
    GEMAFitter,
)
from openhydronet.return_periods.grubbs_beck_tester import GrubbsBeckTester
from openhydronet.return_periods.theoretical_distribution_utilities import (
    SimpleLogPearson3Fitter,
    adjust_skew,
    pearson3_invcdf,
    sample_moments,
)
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    validate_regular_file,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from matplotlib.axes import Axes

logger = logging.getLogger('benchmarks.return_periods')

SETUP_INSTRUCTIONS = """
================================================================================
USGS BULLETIN 17C BENCHMARK -- EXTERNAL REPOSITORY SETUP INSTRUCTIONS
================================================================================
Clone and build the official USGS reference repos in `"$HOME/src/usgs"`:

1. Prerequisites (`git`, `gfortran` with LAPACK/BLAS, `R`):
   sudo apt-get update && sudo apt-get install -y \\
       gfortran liblapack-dev libblas-dev r-base r-base-dev

2. Clone & compile official USGS `peakfqr`:
   mkdir -p "$HOME/src/usgs"
   git clone https://code.usgs.gov/water/peakfqr.git "$HOME/src/usgs/peakfqr"
   # Linux (macOS: `-framework Accelerate` + `peakfq.dylib`, or `R CMD SHLIB`):
   gfortran -shared -fPIC -O2 "$HOME/src/usgs/peakfqr/src/emafit.f" \\
       "$HOME/src/usgs/peakfqr/src/probfun.f" \\
       "$HOME/src/usgs/peakfqr/src/imslfake.f" \\
       -llapack -lblas -o "$HOME/src/usgs/peakfqr/src/peakfq.so"

3. Clone official USGS CRAN `MGBT` R package:
   git clone https://github.com/cran/MGBT.git "$HOME/src/usgs/MGBT"

4. Run the full Caravan benchmark:
   python -m benchmarks.return_periods --caravan-dir /path/to/caravan \\
       --peakfqr-repo "$HOME/src/usgs/peakfqr" \\
       --mgbt-repo "$HOME/src/usgs/MGBT" --output-dir ./benchmark_output
================================================================================
"""

SUBDATASETS: tuple[str, ...] = (
    'camels',
    'camelsaus',
    'camelsbr',
    'camelscl',
    'camelsgb',
    'hysets',
    'lamah',
)
# m^3/s per (mm/day * km^2) = 1000 / 86400; 1 m^3/s = 35.31466672148859 ft^3/s.
MM_DAY_KM2_TO_CFS = (1000.0 / 86400.0) * 35.31466672148859

_RETURN_PERIODS: tuple[int, ...] = (2, 5, 10, 25, 50, 100, 200, 500)
_WATER_YEAR_START_MONTH = 10
_MIN_POSITIVE_PEAKS = 5
_MIN_UNIQUE_POS_PEAKS = 3
_MIN_B17B_SAMPLES = 10
_MIN_EXACT_SKEW_SAMPLES = 2
_MIN_EMA_STEP_STD = 1e-6
_EMA_SKEW_BOUNDS = (-1.41, 9.0)
_EMA_MAX_SKEW = 9.0
_PCT_SCALE = 100.0
_FORTRAN_SCALE_ERR_TOL = 1e-4
_FORTRAN_MIN_COLS = 22 + len(_RETURN_PERIODS)
_R_MIN_COLS = 10
_R_STAGE1_PARTS = 9
_PROG_STATUS_PARTS = 3
_CRASH_MIN_COLS = 3
_MAX_WORKERS = 256
_ZARR_READ_BATCH_SIZE = 256
_MAX_NPZ_BYTES = 2 * 1024 * 1024 * 1024
_MAX_STARTUP_FAILURES = 2
_LOG_FLOOR = 1e-14
_ASCII_PRINTABLE_MIN = 0x20
_ASCII_DEL = 0x7F
_FORBIDDEN_UNICODE_LINEBREAKS = frozenset('\x85\u2028\u2029')
_STDERR_LINEBREAK_RE = re.compile(r'\r\n|[\r\n\x85\u2028\u2029]')
_STDERR_CTRL_RE = re.compile(r'[\x00-\x1f\x7f]')
_PEAKS_META_KEYS = (
    'basin_ids',
    'subdatasets',
    'areas_km2',
    'n_negative_values',
)
_MGBT_R_FILES = (
    'CondMoms.R',
    'EMS.R',
    'gtmoms.R',
    'peta.R',
    'RthOrderPValueOrthoT.R',
    'MGBT.R',
)

# Static R scripts (zero string interpolation of filesystem paths).
_R_WORKER_PREAMBLE = r"""args <- commandArgs(trailingOnly = TRUE)
in_file <- args[1]; out_file <- args[2]; prog_file <- args[3]
start_line <- as.integer(args[4])
write_prog <- function(msg) {
  tmp <- paste0(prog_file, ".tmp")
  writeLines(msg, tmp)
  for (try_i in seq_len(3L)) {
    if (isTRUE(suppressWarnings(file.rename(tmp, prog_file)))) break
    if (try_i < 3L) Sys.sleep(0.02)
  }
}
"""

_FORTRAN_WORKER_R_SCRIPT = (
    _R_WORKER_PREAMBLE
    + r"""peakfq_so <- args[5]; main_r <- args[6]; wrappers_r <- args[7]
dyn.load(peakfq_so); source(main_r); source(wrappers_r)
aeps <- c(0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.005, 0.002)
fit_one <- function(x) {
  n <- length(x)
  qt <- data.frame(ql = pmax(x, Qmin), qu = pmax(x, Qmin), tl = rep(Qmin, n),
                   tu = rep(Qmax, n), dtype = rep(0L, n), peak_WY = seq_len(n))
  ema <- emafit(qt, LOthresh = 0, rG = 0, rGmse = -1e99, AEPs = aeps)
  e <- ema[[1]]; q <- ema[[2]]; d <- ema[[3]]
  v <- c(e$PILF_Thresh, e$Mean, e$StandDev^2, e$Skew, q$Estimate)
  c(e$PILFs, sum(d$ql_ema != d$qu_ema), sprintf("%.12g", v))
}
lines <- readLines(in_file); n_lines <- length(lines)
if (start_line <= n_lines) {
  for (idx in start_line:n_lines) {
    parts <- strsplit(lines[idx], "\t")[[1]]; bid <- parts[1]
    write_prog(paste("RUNNING", idx, bid, sep = "\t"))
    x_cfs <- as.numeric(strsplit(parts[2], ",")[[1]])
    x_mm <- as.numeric(strsplit(parts[3], ",")[[1]])
    vals <- c(idx, bid, fit_one(x_cfs), fit_one(x_mm))
    cat(paste(vals, collapse = "\t"), "\n", sep = "", file = out_file,
        append = TRUE)
    write_prog(paste("DONE", idx, bid, sep = "\t"))
  }
}
"""
)

_R_MGBT_WORKER_R_SCRIPT = (
    _R_WORKER_PREAMBLE
    + r"""if (length(args) >= 5L) for (rf in args[5:length(args)]) source(rf)
lines <- readLines(in_file); n_lines <- length(lines)
if (start_line <= n_lines) {
  for (idx in start_line:n_lines) {
    parts <- strsplit(lines[idx], "\t")[[1]]; bid <- parts[1]
    write_prog(paste("RUNNING", idx, bid, sep = "\t"))
    cfs <- as.numeric(strsplit(parts[2], ",")[[1]])
    mm <- as.numeric(strsplit(parts[3], ",")[[1]])
    r_17c_cfs <- MGBT17c(cfs); r_17c_mm <- MGBT17c(mm)
    r_verb <- MGBT17c.verb(cfs); r_2013 <- MGBTcohn2013(cfs)
    s1 <- c(r_17c_cfs$klow, sprintf("%.12g", r_17c_cfs$lowout),
            r_17c_mm$klow, sprintf("%.12g", r_17c_mm$lowout),
            r_verb$klow, r_2013$klow)
    write_prog(paste(c("STAGE1", idx, bid, s1), collapse = "\t"))
    r_2016 <- MGBTcohn2016(cfs); r_nb <- MGBTnb(cfs)
    row_str <- paste(c(idx, bid, s1, r_2016$klow, r_nb$klow), collapse = "\t")
    cat(row_str, "\n", sep = "", file = out_file, append = TRUE)
    write_prog(paste("DONE", idx, bid, sep = "\t"))
  }
}
"""
)


@dataclass(frozen=True)
class _RWorkerPoolConfig:
    """Configuration for the unified R subprocess supervisor."""

    name: str
    r_bin: str
    script_text: str
    extra_args: tuple[str, ...]
    min_row_cols: int
    basin_timeout_sec: float
    salvage_stage1: bool = False


def _relative_to_repo_root(
    path: Path, label: str, repo_root: Path
) -> tuple[Path, Path]:
    """Return ``(resolved_root, relative_path)`` without collapsing links."""
    raw = path.expanduser()
    raw_root = repo_root.expanduser()
    if '..' in raw.parts:
        raise ValueError(
            f'{label} must not contain parent traversal (..): {path}'
        )
    if not raw.is_absolute():
        raw = Path.cwd() / raw
    if not raw_root.is_absolute():
        raw_root = Path.cwd() / raw_root
    root_resolved = raw_root.resolve()
    for candidate_root in (raw_root, root_resolved):
        if raw.is_relative_to(candidate_root):
            return root_resolved, raw.relative_to(candidate_root)
    raise ValueError(
        f'Refusing {label} outside repository root {root_resolved}: {path}'
    )


def _require_regular_file_in_repo(
    path: Path, label: str, repo_root: Path
) -> Path:
    """Validate ``path`` is a regular file with no symlink below repo root."""
    root_resolved, rel = _relative_to_repo_root(path, label, repo_root)
    cur = root_resolved
    for part in rel.parts:
        if part in ('', '.'):
            continue
        cur = cur / part
        if is_link_or_junction(cur):
            raise ValueError(f'Refusing symlink {label}: {cur}')
    resolved = cur.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(
            f'Refusing {label} outside repository root {root_resolved}: '
            f'{resolved}'
        )
    try:
        st = resolved.lstat()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f'Missing {label} at {path}.\n{SETUP_INSTRUCTIONS}'
        ) from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f'{label} must be a regular file: {resolved}')
    return resolved


def _require_regular_file(
    path: Path, label: str, *, repo_root: Path | None = None
) -> Path:
    """Ensure ``path`` is a regular file with no symlink escape."""
    if repo_root is not None:
        return _require_regular_file_in_repo(path, label, repo_root)
    try:
        return validate_regular_file(path, label=label)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f'Missing {label} at {path}.\n{SETUP_INSTRUCTIONS}'
        ) from exc
    except ValueError as exc:
        if 'symlink' in str(exc) and not str(exc).startswith('Refusing'):
            raise ValueError(f'Refusing symlink: {exc}') from exc
        raise


def _parse_num(
    token: str, *, as_int: bool = False, nonneg: bool = False
) -> int | float:
    """Parse an R/Fortran numeric token, mapping ``NA``/invalid to NaN."""
    text = token.strip()
    if not text or text.upper() in {'NA', 'NAN'}:
        return float('nan')
    try:
        val = float(text)
    except ValueError:
        return float('nan')
    if not as_int:
        return val
    if not math.isfinite(val):
        return float('nan')
    iv = int(val)
    return float('nan') if nonneg and iv < 0 else iv


def _pack_ragged_csr(
    arrays: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ragged 1D float arrays into CSR ``(values, offsets)`` arrays."""
    offs = np.zeros(len(arrays) + 1, dtype=np.int64)
    if not arrays:
        return np.empty(0, dtype=np.float64), offs
    casted = [np.asarray(arr, dtype=np.float64) for arr in arrays]
    if any(a.ndim != 1 for a in casted):
        raise ValueError('All ragged peak arrays must be 1D.')
    np.cumsum([len(a) for a in casted], out=offs[1:])
    vals = (
        np.concatenate(casted).astype(np.float64, copy=False)
        if offs[-1] > 0
        else np.empty(0, dtype=np.float64)
    )
    return vals, offs


def _unpack_ragged_csr(
    values: np.ndarray, offsets: np.ndarray
) -> list[np.ndarray]:
    """Unpack CSR ``(values, offsets)`` with strict structural validation."""
    vr, or_ = np.asarray(values), np.asarray(offsets)
    if vr.ndim != 1 or not (
        np.issubdtype(vr.dtype, np.floating)
        or np.issubdtype(vr.dtype, np.integer)
    ):
        raise ValueError(
            f'CSR values must be 1D real numeric: shape={vr.shape}, '
            f'dtype={vr.dtype}.'
        )
    if (
        or_.ndim != 1
        or len(or_) < 1
        or not np.issubdtype(or_.dtype, np.integer)
    ):
        raise ValueError(f'CSR offsets must be 1D integer: {or_.dtype}.')
    if or_.dtype.kind == 'u' and np.any(or_ > len(vr)):
        raise ValueError('CSR unsigned offsets exceed values length.')
    vals, offs = (
        vr.astype(np.float64, copy=False),
        or_.astype(np.int64, copy=False),
    )
    if offs[0] != 0 or offs[-1] != len(vals):
        raise ValueError(f'CSR offsets [{offs[0]}, {offs[-1]}] != {len(vals)}.')
    if len(offs) > 1 and not np.all(offs[1:] >= offs[:-1]):
        raise ValueError('CSR offsets must be monotonically non-decreasing.')
    return [vals[int(offs[i]) : int(offs[i + 1])] for i in range(len(offs) - 1)]


def _validate_peaks_payload(payload: dict[str, Any]) -> None:
    """Validate 1D shapes and aligned per-basin lengths across peaks arrays."""
    for key in _PEAKS_META_KEYS:
        if payload[key].ndim != 1:
            raise ValueError(f'{key} must be 1D, got {payload[key].shape}.')
    if len({len(v) for v in payload.values()}) != 1:
        raise ValueError('Mismatched peaks payload lengths.')
    for i, (mm, cfs) in enumerate(
        zip(payload['peaks_mm'], payload['peaks_cfs'], strict=True)
    ):
        if mm.ndim != 1 or cfs.ndim != 1 or len(mm) != len(cfs):
            raise ValueError(f'Peak shape mismatch at basin {i}.')


def save_peaks_npz(  # noqa: PLR0913
    peaks_npz_path: Path,
    *,
    basin_ids: Sequence[str],
    subdatasets: Sequence[str],
    areas_km2: Sequence[float],
    peaks_mm_list: Sequence[np.ndarray],
    peaks_cfs_list: Sequence[np.ndarray],
    n_negative_values: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Save ragged multi-basin annual peaks safely with zero pickled objects."""
    ids = np.asarray(list(basin_ids), dtype=str)
    payload: dict[str, Any] = {
        'basin_ids': ids,
        'subdatasets': np.asarray(list(subdatasets), dtype=str),
        'areas_km2': np.asarray(areas_km2, dtype=np.float64),
        'n_negative_values': (
            np.asarray(n_negative_values, dtype=np.int64)
            if n_negative_values is not None
            else np.zeros(len(ids), dtype=np.int64)
        ),
        'peaks_mm': [np.asarray(a, dtype=np.float64) for a in peaks_mm_list],
        'peaks_cfs': [np.asarray(a, dtype=np.float64) for a in peaks_cfs_list],
    }
    _validate_peaks_payload(payload)
    mm_v, mm_o = _pack_ragged_csr(payload['peaks_mm'])
    cfs_v, cfs_o = _pack_ragged_csr(payload['peaks_cfs'])
    peaks_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        peaks_npz_path,
        **{k: payload[k] for k in _PEAKS_META_KEYS},
        peaks_mm_values=mm_v,
        peaks_mm_offsets=mm_o,
        peaks_cfs_values=cfs_v,
        peaks_cfs_offsets=cfs_o,
    )
    return payload


def load_peaks_npz(peaks_npz_path: Path) -> dict[str, Any]:
    """Load annual peaks NPZ with size cap and ``allow_pickle=False``."""
    with zipfile.ZipFile(peaks_npz_path, 'r') as zf:
        infos = zf.infolist()
        for info in infos:
            if info.compress_type not in (
                zipfile.ZIP_STORED,
                zipfile.ZIP_DEFLATED,
            ):
                raise ValueError(
                    f'Unsupported ZIP compression type {info.compress_type} '
                    f'for member {info.filename!r} in {peaks_npz_path}.'
                )
        if sum(i.file_size for i in infos) > _MAX_NPZ_BYTES:
            raise ValueError(f'{peaks_npz_path} exceeds 2 GiB size limit.')
    req = {
        'basin_ids',
        'subdatasets',
        'areas_km2',
        *(
            f'peaks_{u}_{p}'
            for u in ('mm', 'cfs')
            for p in ('values', 'offsets')
        ),
    }
    with np.load(peaks_npz_path, allow_pickle=False) as d:
        missing = req - set(d.files)
        if missing:
            raise ValueError(f'Peaks archive missing keys {sorted(missing)}.')
        ids = d['basin_ids'].astype(str)
        payload: dict[str, Any] = {
            'basin_ids': ids,
            'subdatasets': d['subdatasets'].astype(str),
            'areas_km2': d['areas_km2'].astype(np.float64),
            'n_negative_values': (
                d['n_negative_values'].astype(np.int64)
                if 'n_negative_values' in d.files
                else np.zeros(len(ids), dtype=np.int64)
            ),
            'peaks_mm': _unpack_ragged_csr(
                d['peaks_mm_values'], d['peaks_mm_offsets']
            ),
            'peaks_cfs': _unpack_ragged_csr(
                d['peaks_cfs_values'], d['peaks_cfs_offsets']
            ),
        }
    _validate_peaks_payload(payload)
    return payload


def _resolve_peaks_data(
    peaks_npz_path: Path | None, peaks_data: dict[str, Any] | None
) -> dict[str, Any]:
    """Return in-memory peaks data or load from ``peaks_npz_path``."""
    if peaks_data is not None:
        return peaks_data
    if peaks_npz_path is None:
        raise ValueError('Either peaks_data or peaks_npz_path is required.')
    return load_peaks_npz(peaks_npz_path)


def _compute_water_year_peaks(
    vals: np.ndarray,
    dates: pd.Index | np.ndarray,
    *,
    min_valid_days_per_year: int,
    min_years: int,
    basin_id: str | None = None,
) -> tuple[np.ndarray | None, int, int, bool]:
    """Compute Oct-Sep Water-Year annual maximums from a daily flow series."""
    s = pd.Series(
        np.asarray(vals, dtype=np.float64).ravel(),
        index=pd.DatetimeIndex(pd.to_datetime(dates)),
    )
    if s.index.has_duplicates:
        s = s[~s.index.duplicated(keep='first')]
    arr = s.to_numpy(dtype=np.float64)
    finite = np.isfinite(arr)
    n_neg = int(np.sum(finite & (arr < 0.0)))
    if n_neg > 0 and basin_id is not None:
        logger.warning(
            'Basin %s: excluded %d negative streamflow value(s).',
            basin_id,
            n_neg,
        )
    valid = finite & (arr >= 0.0)
    if not np.any(valid):
        return None, 0, n_neg, False

    vd = s.index[valid]
    wy = vd.year + (vd.month >= _WATER_YEAR_START_MONTH).astype(int)
    vs = pd.Series(arr[valid], index=wy)
    counts = vs.groupby(level=0).count()
    valid_wys = counts[counts >= min_valid_days_per_year].index
    if len(valid_wys) < min_years:
        return None, len(valid_wys), n_neg, True

    ann_max = (
        vs[vs.index.isin(valid_wys)]
        .groupby(level=0)
        .max()
        .to_numpy(dtype=np.float64)
    )
    pos = ann_max[ann_max > 0.0]
    if (
        len(ann_max) < min_years
        or len(pos) < _MIN_POSITIVE_PEAKS
        or len(np.unique(pos)) < _MIN_UNIQUE_POS_PEAKS
    ):
        return None, len(ann_max), n_neg, True
    return ann_max, len(ann_max), n_neg, True


def _load_zarr_areas(
    attributes_zarr: Path, existing: dict[str, float] | None = None
) -> dict[str, float]:
    """Read positive basin drainage areas from Caravan ``attributes.zarr``."""
    area_map = dict(existing) if existing else {}
    if not attributes_zarr.exists():
        return area_map
    with xr.open_zarr(attributes_zarr, consolidated=False) as ds:
        if 'area' in ds:
            for k, v in ds['area'].to_series().items():
                ks = _decode_basin_id(k)
                if ks not in area_map and pd.notna(v) and float(v) > 0.0:
                    area_map[ks] = float(v)
    return area_map


def _iter_caravan_zarr(
    caravan_dir: Path,
    *,
    dataset_parquet: Path | None = None,
    max_basins: int | None = None,
) -> Iterator[tuple[str, str, float, np.ndarray, pd.DatetimeIndex]]:
    """Yield ``(basin_id, sub, area, vals, dates)`` from Caravan Zarr stores."""
    area_map: dict[str, float] = {}
    with xr.open_zarr(
        caravan_dir / 'streamflow.zarr', consolidated=False
    ) as ds_sf:
        sf_basins = {_decode_basin_id(b): b for b in ds_sf['basin'].to_numpy()}
        if dataset_parquet is not None:
            if not dataset_parquet.exists():
                raise FileNotFoundError(f'Dataset not found: {dataset_parquet}')
            meta = pd.read_parquet(dataset_parquet)
            id_c = 'gauge_id' if 'gauge_id' in meta.columns else meta.columns[0]
            area_c = next(
                (c for c in AREA_COLUMN_CANDIDATES if c in meta.columns), None
            )
            ids = meta[id_c].map(_decode_basin_id)
            target_ids = [gid for gid in ids if gid in sf_basins]
            if area_c is not None:
                area_map = {
                    g: float(v)
                    for g, v in zip(ids, meta[area_c], strict=True)
                    if pd.notna(v) and float(v) > 0.0
                }
        else:
            target_ids = sorted(sf_basins)
        area_map = _load_zarr_areas(caravan_dir / 'attributes.zarr', area_map)
        dates = pd.DatetimeIndex(pd.to_datetime(ds_sf['date'].to_numpy()))
        selected = target_ids[:max_basins]
        for start in range(0, len(selected), _ZARR_READ_BATCH_SIZE):
            batch = selected[start : start + _ZARR_READ_BATCH_SIZE]
            sf_sub = (
                ds_sf['streamflow']
                .sel(basin=[sf_basins[b] for b in batch])
                .load()
            )
            for idx, bid in enumerate(batch):
                yield (
                    bid,
                    bid.split('_', 1)[0],
                    area_map.get(bid, float('nan')),
                    sf_sub.isel(basin=idx).to_numpy(),
                    dates,
                )


def _iter_caravan_netcdf(
    caravan_dir: Path,
) -> Iterator[tuple[str, str, float, np.ndarray, pd.Index]]:
    """Yield ``(basin_id, sub, area, vals, dates)`` from Caravan NetCDFs."""
    found = False
    for sub in SUBDATASETS:
        attr_csv = (
            caravan_dir / 'attributes' / sub / f'attributes_other_{sub}.csv'
        )
        nc_dir = caravan_dir / 'timeseries' / 'netcdf' / sub
        if not attr_csv.exists() or not nc_dir.exists():
            continue
        found = True
        attr = pd.read_csv(attr_csv, dtype={'gauge_id': str}).set_index(
            'gauge_id'
        )
        attr = attr[~attr.index.duplicated(keep='first')]
        nc_files = sorted(nc_dir.glob('*.nc'))
        sys.stdout.write(
            f'  Scanning {sub}: {len(nc_files)} NetCDF files ...\n'
        )
        for nc_file in nc_files:
            gid = nc_file.stem
            area = float(attr.loc[gid, 'area']) if gid in attr.index else 0.0
            if not math.isfinite(area) or area <= 0.0:
                continue
            with xr.open_dataset(nc_file) as ds:
                s = ds['streamflow'].to_pandas() if 'streamflow' in ds else None
            if s is not None and not s.empty:
                yield gid, sub, area, s.to_numpy(dtype=np.float64), s.index
    if not found:
        raise FileNotFoundError(
            f'No Caravan Zarr or NetCDF datasets found under {caravan_dir}.'
        )


def extract_caravan_peaks(
    caravan_dir: Path,
    peaks_npz_path: Path,
    min_valid_days_per_year: int = 330,
    min_years: int = 10,
) -> dict[str, Any]:
    """Extract Oct-Sep Water-Year annual maximums from Caravan NetCDF/Zarr."""
    if peaks_npz_path.exists():
        sys.stdout.write(f'Loading cached peaks from {peaks_npz_path} ...\n')
        return load_peaks_npz(peaks_npz_path)
    if not caravan_dir.exists():
        raise FileNotFoundError(f'Caravan directory not found: {caravan_dir}')

    sys.stdout.write(f'Extracting Water-Year peaks from {caravan_dir} ...\n')
    if (caravan_dir / 'streamflow.zarr').exists():
        attr_zarr = caravan_dir / 'attributes.zarr'
        if not attr_zarr.exists():
            raise FileNotFoundError(f'Caravan attributes missing: {attr_zarr}')
        series: Iterator[tuple[str, str, float, np.ndarray, pd.Index]] = (
            _iter_caravan_zarr(caravan_dir)
        )
    else:
        series = _iter_caravan_netcdf(caravan_dir)
    rows: list[tuple[str, str, float, int, np.ndarray, np.ndarray]] = []
    total_neg = basins_with_neg = 0
    for bid, sub, area, vals, dates in series:
        if not math.isfinite(area) or area <= 0.0:
            continue
        ann_max, _, n_neg, _ = _compute_water_year_peaks(
            vals,
            dates,
            min_valid_days_per_year=min_valid_days_per_year,
            min_years=min_years,
            basin_id=bid,
        )
        if n_neg > 0:
            total_neg += n_neg
            basins_with_neg += 1
        if ann_max is not None:
            cfs = ann_max * area * MM_DAY_KM2_TO_CFS
            rows.append((bid, sub, area, n_neg, ann_max, cfs))

    data = save_peaks_npz(
        peaks_npz_path,
        basin_ids=[r[0] for r in rows],
        subdatasets=[r[1] for r in rows],
        areas_km2=[r[2] for r in rows],
        n_negative_values=[r[3] for r in rows],
        peaks_mm_list=[r[4] for r in rows],
        peaks_cfs_list=[r[5] for r in rows],
    )
    sys.stdout.write(
        f'Saved {len(rows)} Caravan basins to {peaks_npz_path} '
        f'(excluded {total_neg} negatives across {basins_with_neg} basins).\n'
    )
    return data


def _checked_repo_subdir(repo: Path, sub: str) -> tuple[Path, Path]:
    """Resolve ``repo`` and verify ``repo / sub`` traverses no symlink."""
    repo_dir = repo.resolve()
    sub_dir = repo_dir / sub
    if is_link_or_junction(sub_dir):
        raise ValueError(f'Refusing symlink {sub} directory: {sub_dir}')
    assert_no_symlink_components(sub_dir, label=f'{sub} directory')
    return repo_dir, sub_dir


def ensure_compiled_peakfq_so(peakfqr_repo: Path) -> Path:
    """Verify or compile ``peakfq`` shared lib from unmodified USGS Fortran."""
    repo_dir, src_dir = _checked_repo_subdir(peakfqr_repo, 'src')
    ext = {'win32': '.dll', 'darwin': '.dylib'}.get(sys.platform, '.so')
    so_path = src_dir / f'peakfq{ext}'
    if is_link_or_junction(so_path) or so_path.is_file():
        return _require_regular_file(
            so_path, 'peakfq shared library', repo_root=repo_dir
        )

    srcs = [
        _require_regular_file(
            src_dir / f, f'USGS Fortran {f}', repo_root=repo_dir
        )
        for f in ('emafit.f', 'probfun.f', 'imslfake.f')
    ]
    gfortran = shutil.which('gfortran')
    if gfortran is None:
        raise RuntimeError(f'`gfortran` not found.\n{SETUP_INSTRUCTIONS}')
    link = (
        ['-framework', 'Accelerate']
        if sys.platform == 'darwin'
        else ['-llapack', '-lblas']
    )
    cmd = [
        gfortran,
        '-shared',
        '-fPIC',
        '-O2',
        *(str(f) for f in srcs),
        *link,
        '-o',
        str(so_path),
    ]
    sys.stdout.write(f'Compiling USGS Fortran library: {" ".join(cmd)}\n')
    res = subprocess.run(  # noqa: S603
        cmd, check=False, capture_output=True, text=True, timeout=120
    )
    if res.returncode != 0:
        raise RuntimeError(
            f'Compile failed ({so_path.name}, exit {res.returncode}):\n'
            f'{res.stderr}'
        )
    return _require_regular_file(
        so_path, 'compiled peakfq shared library', repo_root=repo_dir
    )


def _write_worker_shards(
    work_dir: Path,
    peaks_data: dict[str, Any],
    *,
    total_basins: int,
    num_workers: int,
) -> list[dict[str, Any]]:
    """Split basin peak arrays into per-worker TSV shard descriptors."""
    bids = peaks_data['basin_ids'][:total_basins]
    cfs = peaks_data['peaks_cfs'][:total_basins]
    mm = peaks_data['peaks_mm'][:total_basins]
    for raw_bid in bids:
        bid_str = str(raw_bid)
        if not bid_str or any(
            ord(ch) < _ASCII_PRINTABLE_MIN
            or ord(ch) == _ASCII_DEL
            or ch in _FORBIDDEN_UNICODE_LINEBREAKS
            for ch in bid_str
        ):
            raise ValueError(
                f'Basin ID is empty or has forbidden TSV char: {raw_bid!r}'
            )

    chunk = (total_basins + num_workers - 1) // num_workers
    workers: list[dict[str, Any]] = []
    for wid in range(num_workers):
        s_idx, e_idx = wid * chunk, min(total_basins, (wid + 1) * chunk)
        if s_idx >= e_idx:
            break
        in_tsv = work_dir / f'in_{wid}.tsv'
        with in_tsv.open('w', encoding='utf-8') as f:
            for i in range(s_idx, e_idx):
                c_s = ','.join(f'{v:.12g}' for v in cfs[i])
                m_s = ','.join(f'{v:.12g}' for v in mm[i])
                f.write(f'{bids[i]}\t{c_s}\t{m_s}\n')
        workers.append(
            {
                'wid': wid,
                'cur': 1,
                'total': e_idx - s_idx,
                'in': in_tsv,
                'out': work_dir / f'out_{wid}.tsv',
                'prog': work_dir / f'prog_{wid}.txt',
                'crash': work_dir / f'crashes_{wid}.tsv',
                'stderr_log': work_dir / f'stderr_{wid}.log',
                'proc': None,
                'last_idx': -1,
                'last_time': time.monotonic(),
                'startup_failures': 0,
            }
        )
    return workers


def _terminate_process(
    proc: subprocess.Popen[Any], *, force: bool = False
) -> None:
    """Terminate an R worker subprocess and its POSIX process group cleanly."""

    def _sig(*, kill: bool) -> None:
        if os.name == 'posix':
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL if kill else signal.SIGTERM)
        elif proc.poll() is None:
            (proc.kill if kill else proc.terminate)()

    if force:
        _sig(kill=True)
        proc.wait()
        return

    _sig(kill=(proc.returncode is not None))
    if proc.poll() is None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
        if proc.poll() is None:
            _sig(kill=True)
    proc.wait()


def _spawn_r_subprocess(
    cfg: _RWorkerPoolConfig, r_script: Path, worker: dict[str, Any]
) -> None:
    """Clear stale progress files and spawn an isolated R worker process."""
    prog: Path = worker['prog']
    prog.unlink(missing_ok=True)
    Path(f'{prog}.tmp').unlink(missing_ok=True)
    cmd = [
        cfg.r_bin,
        '--vanilla',
        '--slave',
        '-f',
        str(r_script),
        '--args',
        *(str(worker[k]) for k in ('in', 'out', 'prog', 'cur')),
        *cfg.extra_args,
    ]
    with worker['stderr_log'].open('w', encoding='utf-8') as err_fp:
        worker['proc'] = subprocess.Popen(  # noqa: S603
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=err_fp,
            start_new_session=(os.name == 'posix'),
        )
    worker['last_idx'] = -1
    worker['last_time'] = time.monotonic()


def _read_worker_stderr(worker: dict[str, Any], ret: int) -> str:
    """Read up to 64 KiB of worker stderr log into a sanitized single line."""
    log_path: Path = worker['stderr_log']
    if not log_path.exists():
        return f'EXIT_{ret}'
    with log_path.open('rb') as fp:
        txt = fp.read(65536).decode('utf-8', errors='replace')
    cleaned = _STDERR_LINEBREAK_RE.sub(' | ', txt.strip())
    cleaned = _STDERR_CTRL_RE.sub(' ', cleaned).strip()
    return cleaned or f'EXIT_{ret}'


def _parse_worker_prog(
    worker: dict[str, Any],
) -> tuple[str, int | None, str | None, list[str]]:
    r"""Safely parse atomic progress marker ``STATE\tIDX\tBID[\t...]``."""
    try:
        line = worker['prog'].read_text(encoding='utf-8').strip()
    except OSError:
        return '', None, None, []
    parts = line.split('\t') if line else []
    try:
        idx = int(parts[1])
    except (IndexError, ValueError):
        return '', None, None, []
    if idx < 1 or idx > worker['total']:
        return '', None, None, []
    bid = parts[2] if len(parts) >= _PROG_STATUS_PARTS and parts[2] else None
    return parts[0], idx, bid, parts


def _sync_worker_prog(
    worker: dict[str, Any],
) -> tuple[str, int | None, str | None, list[str]]:
    """Read worker progress and refresh watchdog state on forward progress."""
    state, prog_idx, prog_bid, parts = _parse_worker_prog(worker)
    if (
        prog_idx is not None
        and prog_idx != worker['last_idx']
        and prog_idx >= worker['cur']
    ):
        worker['last_idx'] = prog_idx
        worker['last_time'] = time.monotonic()
        worker['startup_failures'] = 0
    return state, prog_idx, prog_bid, parts


def _advance_r_worker(
    worker: dict[str, Any], cfg: _RWorkerPoolConfig, r_script: Path
) -> bool:
    """Poll one R worker for completion, startup failure, crash, or timeout."""
    proc = worker['proc']
    if proc is None:
        return False

    state, prog_idx, prog_bid, parts = _sync_worker_prog(worker)
    ret = proc.poll()
    timed_out = ret is None and (
        time.monotonic() - worker['last_time'] > cfg.basin_timeout_sec
    )
    if ret is None and not timed_out:
        return True

    if timed_out:
        _terminate_process(proc, force=True)
        exit_code = proc.returncode
    else:
        proc.wait()
        exit_code = ret
    state, prog_idx, prog_bid, parts = _sync_worker_prog(worker)
    if exit_code == 0 and state == 'DONE' and prog_idx == worker['total']:
        worker['proc'] = None
        return False
    reason = (
        f'TIMEOUT_{cfg.basin_timeout_sec}s'
        if timed_out
        else _read_worker_stderr(worker, ret)
    )

    if prog_idx is None or state == 'DONE':
        worker['startup_failures'] += 1
        next_cur = worker['cur'] if prog_idx is None else prog_idx + 1
        if worker['startup_failures'] >= _MAX_STARTUP_FAILURES:
            err = (
                f'{reason}: {_read_worker_stderr(worker, -1)}'
                if timed_out
                else reason
            )
            raise RuntimeError(
                f'R worker {worker["wid"]} failed {worker["startup_failures"]} '
                f'consecutive times before basin {next_cur} ({err}).'
            )
    else:
        bid = prog_bid or f'line_{prog_idx}'
        if (
            cfg.salvage_stage1
            and state == 'STAGE1'
            and len(parts) == _R_STAGE1_PARTS
        ):
            s1 = '\t'.join(parts[3:_R_STAGE1_PARTS])
            with worker['out'].open('a', encoding='utf-8') as of:
                of.write(f'{prog_idx}\t{bid}\t{s1}\t-1\t-1\n')
        with worker['crash'].open('a', encoding='utf-8') as cf:
            cf.write(f'{prog_idx}\t{bid}\t{reason}\n')
        next_cur = prog_idx + 1

    worker['cur'] = next_cur
    if worker['cur'] <= worker['total']:
        _spawn_r_subprocess(cfg, r_script, worker)
        return True
    worker['proc'] = None
    return False


def _collect_worker_outputs(
    workers: Sequence[dict[str, Any]], min_row_cols: int
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Collect per-basin output rows and crash reasons from worker files."""
    rows: dict[str, list[str]] = {}
    crashes: dict[str, str] = {}
    for w in workers:
        for key, target, min_c in (
            ('out', rows, min_row_cols),
            ('crash', crashes, _CRASH_MIN_COLS),
        ):
            if w[key].exists():
                with w[key].open('r', encoding='utf-8', newline='\n') as fp:
                    text = fp.read()
                for raw_line in text.split('\n'):
                    line = raw_line.removesuffix('\r')
                    if not line:
                        continue
                    p = line.split('\t')
                    if len(p) >= min_c:
                        target[p[1]] = p if key == 'out' else p[2]
    return rows, crashes


def _supervise_worker_pool(
    workers: Sequence[dict[str, Any]],
    cfg: _RWorkerPoolConfig,
    r_script: Path,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Spawn, poll, and reliably tear down all workers in a pool."""
    try:
        for w in workers:
            _spawn_r_subprocess(cfg, r_script, w)
        while any(w['proc'] is not None for w in workers):
            time.sleep(0.2)
            for w in workers:
                _advance_r_worker(w, cfg, r_script)
        return _collect_worker_outputs(workers, cfg.min_row_cols)
    finally:
        for w in workers:
            if w.get('proc') is not None:
                _terminate_process(w['proc'])
                w['proc'] = None


def _run_r_worker_pool(  # noqa: PLR0913
    cfg: _RWorkerPoolConfig,
    *,
    peaks_npz_path: Path | None,
    peaks_data: dict[str, Any] | None,
    total_basins: int,
    num_workers: int,
    output_dir: Path | None,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Run supervised R worker pool inside a private ``0o700`` temp dir."""
    if num_workers < 1:
        raise ValueError(f'num_workers must be >= 1, got {num_workers}.')
    resolved_r = shutil.which(cfg.r_bin)
    if resolved_r is None:
        raise RuntimeError(
            f'R executable {cfg.r_bin!r} not found.\n{SETUP_INSTRUCTIONS}'
        )
    data = _resolve_peaks_data(peaks_npz_path, peaks_data)
    n_available = len(data['basin_ids'])
    if total_basins > n_available:
        raise ValueError(
            f'total_basins ({total_basins}) exceeds available basins '
            f'({n_available}).'
        )
    if total_basins <= 0:
        return {}, {}
    run_cfg = replace(cfg, r_bin=resolved_r)
    resolved_out: Path | None = None
    if output_dir is not None:
        resolved_out = output_dir.resolve()
        resolved_out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f'{run_cfg.name}_workers_',
        dir=str(resolved_out) if resolved_out is not None else None,
    ) as tmp_dir:
        work_dir = Path(tmp_dir).resolve()
        if os.name == 'posix':
            work_dir.chmod(0o700)
        r_script = work_dir / f'{run_cfg.name}_worker.R'
        r_script.write_text(run_cfg.script_text, encoding='utf-8')
        workers = _write_worker_shards(
            work_dir,
            data,
            total_basins=total_basins,
            num_workers=num_workers,
        )
        return _supervise_worker_pool(workers, run_cfg, r_script)


def _resolve_repo_r_files(
    repo: Path, filenames: Sequence[str], *, label_prefix: str = 'R'
) -> tuple[str, ...]:
    """Resolve required regular R files under ``repo/R`` without symlinks."""
    repo_dir, r_dir = _checked_repo_subdir(repo, 'R')
    return tuple(
        str(
            _require_regular_file(
                r_dir / name, f'{label_prefix}/{name}', repo_root=repo_dir
            )
        )
        for name in filenames
    )


def supervise_fortran_workers(  # noqa: PLR0913
    *,
    peakfqr_repo: Path,
    peakfq_so_path: Path,
    r_bin: str,
    total_basins: int,
    num_workers: int,
    basin_timeout_sec: float = 25.0,
    peaks_npz_path: Path | None = None,
    peaks_data: dict[str, Any] | None = None,
    output_dir: Path | None = None,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Run parallel ``peakfqr`` (R wrapper + compiled ``peakfq``) workers."""
    extra = (
        str(_require_regular_file(peakfq_so_path, 'peakfq shared library')),
        *_resolve_repo_r_files(peakfqr_repo, ('main.R', 'fortranWrappers.R')),
    )
    cfg = _RWorkerPoolConfig(
        'fortran',
        r_bin,
        _FORTRAN_WORKER_R_SCRIPT,
        extra,
        _FORTRAN_MIN_COLS,
        basin_timeout_sec,
    )
    return _run_r_worker_pool(
        cfg,
        peaks_npz_path=peaks_npz_path,
        peaks_data=peaks_data,
        total_basins=total_basins,
        num_workers=num_workers,
        output_dir=output_dir,
    )


def run_r_mgbt_workers(  # noqa: PLR0913
    *,
    r_bin: str,
    mgbt_repo: Path,
    total_basins: int,
    num_workers: int,
    basin_timeout_sec: float = 25.0,
    peaks_npz_path: Path | None = None,
    peaks_data: dict[str, Any] | None = None,
    output_dir: Path | None = None,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Run parallel R workers calling CRAN ``MGBT`` functions on basins."""
    extra = _resolve_repo_r_files(
        mgbt_repo, _MGBT_R_FILES, label_prefix='CRAN MGBT R'
    )
    cfg = _RWorkerPoolConfig(
        'r_mgbt',
        r_bin,
        _R_MGBT_WORKER_R_SCRIPT,
        extra,
        _R_MIN_COLS,
        basin_timeout_sec,
        salvage_stage1=True,
    )
    return _run_r_worker_pool(
        cfg,
        peaks_npz_path=peaks_npz_path,
        peaks_data=peaks_data,
        total_basins=total_basins,
        num_workers=num_workers,
        output_dir=output_dir,
    )


def _attach_external_columns(  # noqa: PLR0913
    rec: dict[str, Any],
    *,
    bid: str,
    area: float,
    r_rows: dict[str, list[str]],
    r_crashes: dict[str, str],
    fortran_rows: dict[str, list[str]],
    fortran_crashes: dict[str, str],
) -> None:
    """Merge external CRAN R MGBT and compiled Fortran PeakFQ outputs."""
    nan = float('nan')
    rp = r_rows.get(bid)
    rec['r_status'] = (
        'CRASH_COHN2016_NB'
        if rp and bid in r_crashes
        else 'OK'
        if rp
        else r_crashes.get(bid, 'MISSING')
    )
    for col, idx, nonneg in (
        ('klow_r_17c_cfs', 2, False),
        ('klow_r_17c_mm', 4, False),
        ('klow_r_verb_cfs', 6, False),
        ('klow_r_2013_cfs', 7, False),
        ('klow_r_2016_cfs', 8, True),
        ('klow_r_nb_cfs', 9, True),
    ):
        rec[col] = (
            _parse_num(rp[idx], as_int=True, nonneg=nonneg) if rp else nan
        )

    fp = fortran_rows.get(bid)
    var_cfs = _parse_num(fp[6]) if fp else nan
    rec['fortran_status'] = 'OK' if fp else fortran_crashes.get(bid, 'CRASH')
    rec['sigma_fortran_cfs'] = (
        math.sqrt(var_cfs) if math.isfinite(var_cfs) and var_cfs >= 0.0 else nan
    )
    for col, idx, as_int in (
        ('nlow_fortran_cfs', 2, True),
        ('nlow_censored_fortran_cfs', 3, True),
        ('mu_fortran_cfs', 5, False),
        ('skew_fortran_cfs', 7, False),
        ('nlow_fortran_mm', 16, True),
        ('nlow_censored_fortran_mm', 17, True),
    ):
        rec[col] = _parse_num(fp[idx], as_int=as_int) if fp else nan
    scale = area * MM_DAY_KM2_TO_CFS
    for j, rp_int in enumerate(_RETURN_PERIODS):
        rec[f'q{rp_int}_fortran_cfs'] = _parse_num(fp[8 + j]) if fp else nan
        rec[f'q{rp_int}_fortran_mm_in_cfs'] = (
            _parse_num(fp[22 + j]) * scale if fp else nan
        )


def _ema_single_step(
    gema: GEMAFitter, moments: tuple[float, float, float] | None
) -> tuple[float, float, float] | None:
    """Run one Bulletin 17C EMA moment update step matching ``GEMAFitter``."""
    if moments is None or gema.num_pilfs == 0:
        return moments
    x_ex = gema._in_population_sample  # noqa: SLF001
    thresh = gema._pilf_threshold  # noqa: SLF001
    if thresh is None or not math.isfinite(thresh):
        return moments

    n_ex, n_p = len(x_ex), gema.num_pilfs
    n_tot = float(n_ex + n_p)
    c2 = float(n_ex) / float(n_ex - 1) if n_ex > 1 else 1.0
    c3 = (
        float(n_ex**2) / float((n_ex - 1) * (n_ex - 2))
        if n_ex > _MIN_EXACT_SKEW_SAMPLES
        else 1.0
    )
    mu, sig, _ = moments
    z1_a, z2_a, z3_a = gema._standardized_interval_moments(  # noqa: SLF001
        x_low=np.array([gema._pilf_low_bound], dtype=float),  # noqa: SLF001
        x_high=np.array([thresh], dtype=float),
        moments=moments,
    )
    z1, z2, z3 = float(z1_a[0]), float(z2_a[0]), float(z3_a[0])
    ex_mean = (float(np.sum(x_ex)) + n_p * (mu + sig * z1)) / n_tot
    dm = mu - ex_mean
    ex2 = (sig**2) * z2 + 2.0 * sig * dm * z1 + dm**2
    ex3 = (
        (sig**3) * z3
        + 3.0 * (sig**2) * dm * z2
        + 3.0 * sig * (dm**2) * z1
        + dm**3
    )
    dev = x_ex - ex_mean
    mu2 = float((c2 * np.sum(dev**2) + n_p * ex2) / n_tot)
    mu3 = float((c3 * np.sum(dev**3) + n_p * ex3) / n_tot)
    min_std = (
        _MIN_EMA_STEP_STD
        if gema.log_transform
        else _MIN_EMA_STEP_STD * (abs(ex_mean) or 1.0)
    )
    std = math.sqrt(mu2) if (math.isfinite(mu2) and mu2 > 0.0) else 0.0
    if not math.isfinite(std) or std <= min_std or not math.isfinite(mu3):
        return None
    raw_skew = mu3 / (std**3)
    if not math.isfinite(raw_skew):
        return None
    return (ex_mean, std, adjust_skew(raw_skew, bounds=_EMA_SKEW_BOUNDS))


def _fit_python_basin_record(
    data: dict[str, Any], idx: int, aep: np.ndarray
) -> dict[str, Any]:
    """Fit Python GEMA, SimpleLP3, B17B GB, and k-step EMA for one basin."""
    area = float(data['areas_km2'][idx])
    cfs = np.asarray(data['peaks_cfs'][idx], dtype=np.float64)
    mm = np.asarray(data['peaks_mm'][idx], dtype=np.float64)
    nan = float('nan')
    rec: dict[str, Any] = {
        'basin_id': str(data['basin_ids'][idx]),
        'subdataset': str(data['subdatasets'][idx]),
        'area_km2': area,
        'n_years': len(cfs),
        'n_zeros': int(np.sum(cfs <= 0.0)),
        'n_negative': int(data['n_negative_values'][idx]),
        'py_status': 'OK',
        'klow_py_cfs': nan,
        'klow_py_mm': nan,
        'thresh_py_cfs': nan,
        'klow_17b_cfs': nan,
        'mu_py_cfs': nan,
        'sigma_py_cfs': nan,
        'skew_py_cfs': nan,
    }
    quantile_suffixes = (
        'py_cfs',
        'py_mm_in_cfs',
        'simple_lp3',
        'mgbt_0step',
        'mgbt_1step',
        'mgbt_2step',
    )
    for rp in _RETURN_PERIODS:
        for suffix in quantile_suffixes:
            rec[f'q{rp}_{suffix}'] = nan

    try:
        klow_17b: int | float = (
            int(GrubbsBeckTester(cfs).klow)
            if int(np.sum(cfs > 0.0)) >= _MIN_B17B_SAMPLES
            else nan
        )
        g_cfs = GEMAFitter(data=cfs, log_transform=True)
        g_mm = GEMAFitter(data=mm, log_transform=True)
        q_cfs = g_cfs.flow_values_from_exceedance_probabilities(aep)
        q_mm_cfs = (
            g_mm.flow_values_from_exceedance_probabilities(aep)
            * area
            * MM_DAY_KM2_TO_CFS
        )
        q_lp3 = SimpleLogPearson3Fitter(
            data=cfs, log_transform=True
        ).flow_values_from_exceedance_probabilities(aep)

        m0_m, m0_s, m0_g = sample_moments(
            g_cfs._in_population_sample  # noqa: SLF001
        )
        bnds = (
            _EMA_SKEW_BOUNDS
            if g_cfs.num_pilfs > 0
            else (-_EMA_MAX_SKEW, _EMA_MAX_SKEW)
        )
        m0: tuple[float, float, float] | None = (
            m0_m,
            m0_s,
            adjust_skew(m0_g, bounds=bnds),
        )
        m1 = _ema_single_step(g_cfs, m0)
        m2 = _ema_single_step(g_cfs, m1)
        q_st = [
            10.0 ** np.asarray(pearson3_invcdf(1.0 - aep, m), dtype=np.float64)
            if m is not None
            else np.full(len(aep), nan, dtype=np.float64)
            for m in (m0, m1, m2)
        ]
    except (DistributionParameterError, NotEnoughDataError) as exc:
        logger.warning(
            'Basin %s: Python return-period fit failed: %s',
            rec['basin_id'],
            exc,
        )
        rec['py_status'] = f'FIT_FAILED: {exc}'
        return rec

    rec.update(
        {
            'klow_py_cfs': int(g_cfs.num_pilfs),
            'klow_py_mm': int(g_mm.num_pilfs),
            'thresh_py_cfs': float(g_cfs.outlier_tester.pilf_threshold),
            'klow_17b_cfs': klow_17b,
            'mu_py_cfs': float(g_cfs.moments[0]),
            'sigma_py_cfs': float(g_cfs.moments[1]),
            'skew_py_cfs': float(g_cfs.moments[2]),
        }
    )
    q_arrays = (q_cfs, q_mm_cfs, q_lp3, q_st[0], q_st[1], q_st[2])
    for j, rp in enumerate(_RETURN_PERIODS):
        for suffix, arr in zip(quantile_suffixes, q_arrays, strict=True):
            rec[f'q{rp}_{suffix}'] = float(arr[j])
    return rec


def assemble_master_csv(  # noqa: PLR0913
    *,
    fortran_rows: dict[str, list[str]],
    fortran_crashes: dict[str, str],
    r_rows: dict[str, list[str]],
    r_crashes: dict[str, str],
    output_dir: Path,
    total_basins: int,
    peaks_npz_path: Path | None = None,
    peaks_data: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Run Python ``return_periods`` fitters and merge Fortran & R outputs."""
    data = _resolve_peaks_data(peaks_npz_path, peaks_data)
    aep = 1.0 / np.asarray(_RETURN_PERIODS, dtype=np.float64)
    records = []
    for i in range(total_basins):
        rec = _fit_python_basin_record(data, i, aep)
        _attach_external_columns(
            rec,
            bid=str(rec['basin_id']),
            area=float(rec['area_km2']),
            r_rows=r_rows,
            r_crashes=r_crashes,
            fortran_rows=fortran_rows,
            fortran_crashes=fortran_crashes,
        )
        records.append(rec)
    df = pd.DataFrame(records)
    csv_path = output_dir / 'caravan_benchmark_results.csv'
    df.to_csv(csv_path, index=False)
    sys.stdout.write(f'Wrote {len(df)}-basin master CSV to {csv_path}.\n')
    return df


def _base_live_record(
    bid: str, *, status: str, n_years: int, n_negative: int
) -> dict[str, Any]:
    """Build a default live-benchmark record with NaN numeric metrics."""
    nan = float('nan')
    return {
        'basin_id': bid,
        'status': status,
        'valid_10yr': False,
        'fit_failed': False,
        'n_years': n_years,
        'n_negative': n_negative,
        'klow_mm': nan,
        'klow_cfs': nan,
        'klow_exact_match': False,
        'q100_unit_rel_diff_pct': nan,
        'q100_lp3_vs_gema_rel_diff_pct': nan,
    }


def _evaluate_live_basin_peaks(
    bid: str,
    *,
    area: float,
    ann_max_mm: np.ndarray,
    aep: np.ndarray,
    n_negative: int,
) -> dict[str, Any]:
    """Fit GEMA and SimpleLP3 on a single live-mode basin."""
    rec = _base_live_record(
        bid, status='FIT_FAILED', n_years=len(ann_max_mm), n_negative=n_negative
    )
    rec['valid_10yr'] = True
    scale = area * MM_DAY_KM2_TO_CFS
    try:
        g_mm = GEMAFitter(data=ann_max_mm, log_transform=True)
        g_cfs = GEMAFitter(data=ann_max_mm * scale, log_transform=True)
        lp3 = SimpleLogPearson3Fitter(data=ann_max_mm, log_transform=True)
        q_mm = g_mm.flow_values_from_exceedance_probabilities(aep)
        q_cfs_mm = g_cfs.flow_values_from_exceedance_probabilities(aep) / scale
        q_lp3 = lp3.flow_values_from_exceedance_probabilities(aep)
    except (DistributionParameterError, NotEnoughDataError):
        rec['fit_failed'] = True
        return rec

    q100 = _RETURN_PERIODS.index(100)
    failed = bool(
        not np.all(np.isfinite(q_mm))
        or not np.all(np.isfinite(q_cfs_mm))
        or q_mm[q100] <= 0.0
    )
    k_mm, k_cfs = int(g_mm.num_pilfs), int(g_cfs.num_pilfs)
    rec.update(
        {
            'status': 'FIT_FAILED' if failed else 'OK',
            'fit_failed': failed,
            'klow_mm': k_mm,
            'klow_cfs': k_cfs,
            'klow_exact_match': k_mm == k_cfs,
        }
    )
    if not failed:
        rec['q100_unit_rel_diff_pct'] = float(
            _PCT_SCALE * abs(q_mm[q100] - q_cfs_mm[q100]) / q_mm[q100]
        )
        rec['q100_lp3_vs_gema_rel_diff_pct'] = float(
            _PCT_SCALE * abs(q_lp3[q100] - q_mm[q100]) / q_mm[q100]
        )
    return rec


def _collect_live_zarr_records(
    caravan_dir: Path,
    *,
    dataset_parquet: Path | None,
    min_valid_days_per_year: int,
    min_years: int,
    max_basins: int | None,
) -> list[dict[str, Any]]:
    """Run live return-periods benchmark over Caravan Zarr stores."""
    aep = 1.0 / np.asarray(_RETURN_PERIODS, dtype=np.float64)
    records: list[dict[str, Any]] = []
    for bid, _, area, vals, dates in _iter_caravan_zarr(
        caravan_dir, dataset_parquet=dataset_parquet, max_basins=max_basins
    ):
        ann_max, n_yrs, n_neg, has_val = _compute_water_year_peaks(
            vals,
            dates,
            min_valid_days_per_year=min_valid_days_per_year,
            min_years=min_years,
            basin_id=bid,
        )
        if not has_val or not math.isfinite(area) or area <= 0.0:
            rec = _base_live_record(
                bid, status='INSUFFICIENT_DATA', n_years=0, n_negative=n_neg
            )
        elif ann_max is None:
            rec = _base_live_record(
                bid,
                status='INSUFFICIENT_YEARS',
                n_years=n_yrs,
                n_negative=n_neg,
            )
        else:
            rec = _evaluate_live_basin_peaks(
                bid, area=area, ann_max_mm=ann_max, aep=aep, n_negative=n_neg
            )
        records.append(rec)
    return records


def _fmt_sci_pcts(vals: np.ndarray) -> str:
    """Format ``[P50, P75, P90, P95, P99, Max]`` in scientific notation."""
    pcts = percentile_ladder(vals, (50, 75, 90, 95, 99, 100)).values()
    return '[' + ', '.join(f'{x:.3e}' for x in pcts) + ']'


def run_live_python_benchmark(  # noqa: PLR0913
    caravan_dir: Path,
    output_dir: Path,
    *,
    dataset_parquet: Path | None = None,
    min_valid_days_per_year: int = 330,
    min_years: int = 10,
    max_basins: int | None = None,
) -> pd.DataFrame:
    """Run pure-Python live verification benchmark (unit invariance & GEMA)."""
    if not caravan_dir.exists():
        raise FileNotFoundError(f'Caravan directory not found: {caravan_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)
    aep = 1.0 / np.asarray(_RETURN_PERIODS, dtype=np.float64)

    if (caravan_dir / 'streamflow.zarr').exists():
        records = _collect_live_zarr_records(
            caravan_dir,
            dataset_parquet=dataset_parquet,
            min_valid_days_per_year=min_valid_days_per_year,
            min_years=min_years,
            max_basins=max_basins,
        )
    else:
        data = extract_caravan_peaks(
            caravan_dir,
            output_dir / 'caravan_annual_peaks.npz',
            min_valid_days_per_year=min_valid_days_per_year,
            min_years=min_years,
        )
        n_tot = min(
            len(data['basin_ids']),
            max_basins if max_basins is not None else len(data['basin_ids']),
        )
        records = [
            _evaluate_live_basin_peaks(
                str(data['basin_ids'][i]),
                area=float(data['areas_km2'][i]),
                ann_max_mm=np.asarray(data['peaks_mm'][i], dtype=np.float64),
                aep=aep,
                n_negative=int(data['n_negative_values'][i]),
            )
            for i in range(n_tot)
        ]

    df = pd.DataFrame(records)
    df.to_csv(output_dir / 'return_periods_live_benchmark.csv', index=False)
    valid_df = df[df['valid_10yr']] if not df.empty else df
    if valid_df.empty:
        return df

    ok_df = valid_df[~valid_df['fit_failed']]
    cond = ok_df['q100_unit_rel_diff_pct'].dropna().to_numpy()
    uncond = valid_df['q100_unit_rel_diff_pct'].fillna(_PCT_SCALE).to_numpy()
    kc = (
        float(_PCT_SCALE * np.mean(ok_df['klow_exact_match']))
        if not ok_df.empty
        else float('nan')
    )
    ku = float(
        _PCT_SCALE
        * np.mean(valid_df['klow_exact_match'] & ~valid_df['fit_failed'])
    )
    sys.stdout.write(
        f'Live Return Periods Benchmark: {len(ok_df)}/{len(valid_df)} '
        f'valid >=10yr basins succeeded '
        f'(fit_failed={int(valid_df["fit_failed"].sum())}, '
        f'excluded_negative_values={int(df["n_negative"].sum())} across '
        f'{int((df["n_negative"] > 0).sum())} basins).\n'
        f'  MGBT klow unit-invariance match: conditional={kc:.4f}%, '
        f'unconditional={ku:.4f}%\n'
        '  Q100 unit-invariance rel diff (%) [P50, P75, P90, P95, P99, Max]: '
        f'conditional={_fmt_sci_pcts(cond)}, '
        f'unconditional={_fmt_sci_pcts(uncond)}\n'
    )
    return df


def _new_two_panel_fig(
    *,
    figsize: tuple[float, float] = (13.0, 5.0),
    wspace: float = 0.25,
    left: float = 0.07,
    bottom: float = 0.14,
    width_ratios: Sequence[float] | None = None,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Create a headless Agg two-panel figure with standard margins."""
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    gs = {'width_ratios': width_ratios} if width_ratios else None
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw=gs)
    fig.subplots_adjust(
        wspace=wspace, left=left, right=0.97, top=0.84, bottom=bottom
    )
    return fig, (ax1, ax2)


def _rel_diff_pct(
    num: pd.Series, denom: pd.Series, *, signed: bool = False
) -> np.ndarray:
    """Compute percentage relative diff, guarding zero/non-finite denoms."""
    n_a, d_a = np.asarray(num, dtype=float), np.asarray(denom, dtype=float)
    valid = np.isfinite(n_a) & np.isfinite(d_a) & (d_a != 0.0)
    out = np.full(n_a.shape, float('nan'), dtype=float)
    delta = n_a[valid] - d_a[valid]
    out[valid] = _PCT_SCALE * (delta if signed else np.abs(delta)) / d_a[valid]
    return out


def _finish_axis(
    ax: Axes,
    *,
    axis: Literal['both', 'x', 'y'] = 'both',
    which: Literal['major', 'minor', 'both'] = 'major',
    legend: bool = False,
) -> None:
    """Attach optional non-empty legend and standard dotted grid to ``ax``."""
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend()
    ax.grid(visible=True, axis=axis, which=which, linestyle=':', alpha=0.5)


def _plot_fig1_outlier_comparison(
    df: pd.DataFrame, f_ok: pd.DataFrame
) -> Figure:
    """Build Figure 1 (PILF outlier screening comparison)."""
    fig, (ax1, ax2) = _new_two_panel_fig(
        wspace=0.28, left=0.22, width_ratios=(1.3, 1.0)
    )
    specs = (
        ('PeakFQ Fortran Censored (cfs)', 'nlow_censored_fortran_cfs'),
        ('PeakFQ Fortran Censored (mm/day)', 'nlow_censored_fortran_mm'),
        ('USGS R MGBT17c (cfs)', 'klow_r_17c_cfs'),
        ('USGS R MGBT17c (mm/day)', 'klow_r_17c_mm'),
        ('USGS R MGBT17c.verb (cfs)', 'klow_r_verb_cfs'),
        ('USGS R MGBTcohn2016 (cfs)*', 'klow_r_2016_cfs'),
        ('USGS R MGBTcohn2013 (cfs)', 'klow_r_2013_cfs'),
        ('USGS R MGBTnb (cfs)*', 'klow_r_nb_cfs'),
        ('Bulletin 17B Single GB (cfs)', 'klow_17b_cfs'),
    )
    rates = []
    for lbl, ref in specs:
        src = f_ok if 'fortran' in ref else df
        py = 'klow_py_mm' if ref.endswith('_mm') else 'klow_py_cfs'
        sub = src.dropna(subset=[ref]) if lbl.endswith('*') else src
        rates.append(
            float(_PCT_SCALE * np.mean(sub[py] == sub[ref]))
            if not sub.empty
            else 0.0
        )
    y_pos = np.arange(len(specs))[::-1]
    ax1.barh(y_pos, rates, height=0.62, color='#1a73e8', alpha=0.9)
    for y, ex in zip(y_pos, rates, strict=True):
        ax1.text(
            ex + 0.5, y, f'{ex:.2f}%', va='center', fontsize=8.5, weight='bold'
        )
    ax1.set(
        yticks=y_pos,
        yticklabels=[lbl for lbl, _ in specs],
        xlim=(min(50.0, max(0.0, min(rates) - 5.0)), 109.0),
        xlabel='Exact PILF Count (klow) Match Rate (%)',
        title='A. PILF Screening Match vs. Python MGBT',
    )
    _finish_axis(ax1, axis='x')

    diffs = (df['klow_r_17c_cfs'] - df['klow_py_cfs']).dropna()
    h17c, _ = np.histogram(
        np.clip(diffs[diffs != 0], -5, 5), bins=np.arange(-5.5, 6.5, 1.0)
    )
    ax2.bar(
        np.arange(-5, 6), h17c, width=0.55, color='#1a73e8', label='MGBT17c'
    )
    ax2.set(
        xlabel='PILF Count (USGS R) - PILF Count (Python)',
        ylabel='Number of Discrepant Basins',
        title='B. Direction of PILF Count Differences',
    )
    _finish_axis(ax2, axis='y', legend=True)
    return fig


def _plot_fig2_quantile_agreement(f_ok: pd.DataFrame) -> Figure:
    """Build Figure 2 (Q100 quantile agreement)."""
    scale_err = _rel_diff_pct(
        f_ok['q100_fortran_cfs'], f_ok['q100_fortran_mm_in_cfs']
    )
    clean = np.isfinite(scale_err) & (scale_err < _FORTRAN_SCALE_ERR_TOL)
    f_clean = f_ok[clean]
    fig, (ax1, ax2) = _new_two_panel_fig()
    if not f_clean.empty:
        rel = _rel_diff_pct(f_clean['q100_py_cfs'], f_clean['q100_fortran_cfs'])
        fin = rel[np.isfinite(rel)]
        if fin.size > 0:
            s_all = np.sort(np.maximum(fin, _LOG_FLOOR))
            y_cdf = (
                np.linspace(0.0, _PCT_SCALE, len(s_all))
                if len(s_all) > 1
                else np.array([_PCT_SCALE])
            )
            ax1.plot(
                s_all,
                y_cdf,
                color='#1a73e8',
                lw=2.2,
                marker='o' if len(s_all) == 1 else None,
                label=f'Unit-Consistent Basins (n = {len(s_all):,})',
            )
    ax1.set(
        xscale='log',
        xlim=(1e-13, 1e2),
        xlabel='Relative Q100 Difference |Delta Q100| / Q100 (%) [log scale]',
        ylabel='Cumulative Percentage of Basins (%)',
        title='A. Python vs. Compiled Fortran Q100 CDF',
    )
    _finish_axis(ax1, which='both', legend=True)

    ax2.scatter(
        f_ok['q100_fortran_cfs'],
        f_ok['q100_py_cfs'],
        c=(~clean).astype(int),
        cmap='coolwarm',
        s=7,
        alpha=0.6,
    )
    ax2.plot([1e-1, 1e7], [1e-1, 1e7], 'k--', lw=1.0)
    ax2.set(
        xscale='log',
        yscale='log',
        xlabel='Compiled USGS Fortran Q100 (cfs)',
        ylabel='Python GEMAFitter Q100 (cfs)',
        title='B. 100-Year Flood Quantile Parity',
    )
    _finish_axis(ax2, which='both')
    return fig


def _plot_fig3_noniterative_switch(df: pd.DataFrame) -> Figure:
    """Build Figure 3 (non-iterative EMA switch impact)."""
    pilf = df[df['klow_py_cfs'] > 0]
    fig, (ax1, ax2) = _new_two_panel_fig(figsize=(13.0, 4.8), bottom=0.15)
    rps = list(_RETURN_PERIODS)
    if not pilf.empty:
        for pfx, lbl, clr in (
            ('simple_lp3', 'SimpleLogPearson3Fitter (No MGBT/EMA)', '#d93025'),
            ('mgbt_0step', 'MGBT + 0-Step LP-III (Above T_PILF)', '#f29900'),
            ('mgbt_1step', 'MGBT + 1-Step EMA', '#1a73e8'),
            ('mgbt_2step', 'MGBT + 2-Step EMA', '#1e8e3e'),
        ):
            meds = [
                max(float(np.nanmedian(e)), _LOG_FLOOR)
                if np.any(np.isfinite(e))
                else float('nan')
                for r in rps
                for e in (
                    _rel_diff_pct(pilf[f'q{r}_{pfx}'], pilf[f'q{r}_py_cfs']),
                )
            ]
            if any(math.isfinite(m) for m in meds):
                ax1.plot(rps, meds, marker='o', lw=2.0, color=clr, label=lbl)

        bins = np.linspace(-60.0, 40.0, 51)
        for col, lbl, clr, alpha in (
            ('q100_simple_lp3', 'SimpleLogPearson3Fitter', '#d93025', 0.55),
            ('q100_mgbt_0step', 'MGBT + 0-Step LP-III', '#1a73e8', 0.65),
        ):
            s = _rel_diff_pct(pilf[col], pilf['q100_py_cfs'], signed=True)
            fin = s[np.isfinite(s)]
            if fin.size > 0:
                ax2.hist(
                    np.clip(fin, -60.0, 40.0),
                    bins=bins,
                    alpha=alpha,
                    color=clr,
                    label=lbl,
                )

    ax1.set(
        xscale='log',
        yscale='log',
        xlabel='Return Period T (Years)',
        ylabel='Median Relative Error vs. Full Bulletin 17C EMA (%)',
        title=f'A. Median Error on PILF Basins (n = {len(pilf):,})',
    )
    _finish_axis(ax1, which='both', legend=True)
    ax2.axvline(0, color='k', linestyle='--', lw=1.0)
    ax2.set(
        xlabel='Signed Relative Error in Q100 (%)',
        ylabel='Number of PILF Basins',
        title='B. Signed Q100 Bias on PILF Basins',
    )
    _finish_axis(ax2, legend=True)
    return fig


def generate_benchmark_plots(
    df: pd.DataFrame, figures_dir: Path, *, dpi: int = 300
) -> list[Path]:
    """Generate the three Caravan benchmark comparison figures using Agg OO."""
    if df.empty or 'fortran_status' not in df.columns:
        return []
    f_ok = df[df['fortran_status'] == 'OK']
    if f_ok.empty:
        return []
    figures_dir.mkdir(parents=True, exist_ok=True)
    rc = {
        'font.family': 'sans-serif',
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 8.5,
        'figure.dpi': dpi,
    }
    saved: list[Path] = []
    with mpl.rc_context(rc):
        figs = (
            (
                'fig1-outlier-comparison.png',
                _plot_fig1_outlier_comparison(df, f_ok),
            ),
            (
                'fig2-quantile-agreement.png',
                _plot_fig2_quantile_agreement(f_ok),
            ),
            (
                'fig3-noniterative-switch.png',
                _plot_fig3_noniterative_switch(df),
            ),
        )
        for fname, fig in figs:
            out = figures_dir / fname
            fig.savefig(out, dpi=dpi)
            saved.append(out)
    sys.stdout.write(f'Saved 3 comparison benchmark plots to {figures_dir}.\n')
    return saved


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the Caravan USGS benchmark runner."""
    parser = argparse.ArgumentParser(
        prog='python -m benchmarks.return_periods',
        description=(
            'Run Caravan USGS Bulletin 17C benchmark vs. compiled Fortran '
            '(`peakfqr`) and CRAN R (`MGBT`), or pure-Python live checks.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=SETUP_INSTRUCTIONS,
    )
    add = parser.add_argument
    add(
        '--print-setup-instructions',
        action='store_true',
        help='Print USGS R/Fortran setup instructions and exit.',
    )
    add(
        '--mode',
        choices=['external-usgs', 'live'],
        default='external-usgs',
        help=(
            "Benchmark mode: 'external-usgs' or 'live' "
            '(pure-Python; default: external-usgs).'
        ),
    )
    add('--caravan-dir', type=Path, help='Caravan root dir (NetCDF or Zarr).')
    add('--dataset', type=Path, help='Parquet filter for --mode live.')
    add('--peaks-npz', type=Path, help='Cached caravan_annual_peaks.npz path.')
    add('--peakfqr-repo', type=Path, help='Cloned USGS `peakfqr` repo path.')
    add('--peakfq-so', type=Path, help='Compiled `peakfq` shared lib path.')
    add('--r-bin', default='R', help='`R` executable path/name (default: R).')
    add('--mgbt-repo', type=Path, help='Cloned CRAN `MGBT` repo path.')
    add('--output-dir', '-o', type=Path, help='Output directory.')
    add(
        '--workers',
        type=functools.partial(positive_int, max_value=_MAX_WORKERS),
        default=16,
        help=f'Parallel workers (1..{_MAX_WORKERS}, default: 16).',
    )
    add(
        '--basin-timeout-sec',
        type=positive_float,
        default=25.0,
        help='Per-basin timeout in seconds (default: 25.0).',
    )
    add('--max-basins', type=positive_int, help='Optional basin count limit.')
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Caravan USGS benchmark runner."""
    return _build_parser().parse_args(argv)


def _run_external_usgs_benchmark(
    args: argparse.Namespace, output_dir: Path
) -> int:
    """Run the external USGS Fortran + CRAN R benchmark pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    peakfqr_repo = args.peakfqr_repo.resolve()
    mgbt_repo = args.mgbt_repo.resolve()
    for label, repo in (
        ('USGS peakfqr', peakfqr_repo),
        ('CRAN MGBT', mgbt_repo),
    ):
        if not repo.exists():
            raise FileNotFoundError(
                f'{label} repo not found at {repo}.\n{SETUP_INSTRUCTIONS}'
            )

    peaks_npz = (
        args.peaks_npz.resolve()
        if args.peaks_npz is not None
        else output_dir / 'caravan_annual_peaks.npz'
    )
    data = extract_caravan_peaks(args.caravan_dir.resolve(), peaks_npz)
    total = min(
        len(data['basin_ids']),
        args.max_basins
        if args.max_basins is not None
        else len(data['basin_ids']),
    )
    peakfq_so = (
        _require_regular_file(args.peakfq_so, 'compiled peakfq shared library')
        if args.peakfq_so is not None
        else ensure_compiled_peakfq_so(peakfqr_repo)
    )
    shared = {
        'peaks_data': data,
        'r_bin': args.r_bin,
        'output_dir': output_dir,
        'total_basins': total,
        'num_workers': args.workers,
        'basin_timeout_sec': args.basin_timeout_sec,
    }
    sys.stdout.write(f'Running USGS Fortran (`{peakfq_so}`) on {total} ...\n')
    f_rows, f_crashes = supervise_fortran_workers(
        peakfqr_repo=peakfqr_repo, peakfq_so_path=peakfq_so, **shared
    )
    sys.stdout.write(
        f'Fortran: {len(f_rows)}/{total} ok, {len(f_crashes)} failed.\n'
        f'Running CRAN R `MGBT` (`{args.r_bin}`) on {total} basins ...\n'
    )
    r_rows, r_crashes = run_r_mgbt_workers(mgbt_repo=mgbt_repo, **shared)
    sys.stdout.write(
        f'R MGBT: {len(r_rows)}/{total} Stage 1 ok, {len(r_crashes)} failed.\n'
    )
    df = assemble_master_csv(
        peaks_data=data,
        fortran_rows=f_rows,
        fortran_crashes=f_crashes,
        r_rows=r_rows,
        r_crashes=r_crashes,
        output_dir=output_dir,
        total_basins=total,
    )
    generate_benchmark_plots(df, output_dir / 'figures')
    if not df.empty and 'fortran_status' in df.columns:
        f_ok = df[df['fortran_status'] == 'OK']
        if not f_ok.empty:
            match = f_ok['klow_py_cfs'] == f_ok['nlow_censored_fortran_cfs']
            sys.stdout.write(
                'Python vs. Fortran MGBT klow match: '
                f'{float(np.mean(match)) * _PCT_SCALE:.4f}% '
                f'({int(np.sum(match))}/{len(f_ok)})\n'
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the Caravan USGS Bulletin 17C benchmark CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.print_setup_instructions:
        sys.stdout.write(SETUP_INSTRUCTIONS + '\n')
        return 0
    for flag, attr in (
        ('--caravan-dir', 'caravan_dir'),
        ('--output-dir', 'output_dir'),
    ):
        if getattr(args, attr) is None:
            parser.error(
                f'{flag} is required unless --print-setup-instructions '
                'is passed.'
            )

    output_dir: Path = args.output_dir.resolve()
    if args.mode == 'live':
        output_dir.mkdir(parents=True, exist_ok=True)
        run_live_python_benchmark(
            caravan_dir=args.caravan_dir.resolve(),
            output_dir=output_dir,
            dataset_parquet=(
                args.dataset.resolve() if args.dataset is not None else None
            ),
            max_basins=args.max_basins,
        )
        return 0

    if args.peakfqr_repo is None:
        parser.error('--peakfqr-repo is required when --mode=external-usgs.')
    if args.mgbt_repo is None:
        parser.error('--mgbt-repo is required when --mode=external-usgs.')
    return _run_external_usgs_benchmark(args, output_dir)


if __name__ == '__main__':
    raise SystemExit(main())
