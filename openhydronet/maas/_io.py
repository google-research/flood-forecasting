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
"""Internal file-cache and local Zarr/NetCDF archive helpers for MaaS."""

from __future__ import annotations

import contextlib
import numbers
import threading
import zipfile
import zlib
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr

from openhydronet.utils.file_paths import is_zarr_dir
from openhydronet.utils.locks import NETCDF_LOCK

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence


@contextlib.contextmanager
def open_npz_archive(path: str | Path) -> Iterator[np.lib.npyio.NpzFile]:
    """Open a `.npz` archive safely, rejecting corrupt or non-NPZ files."""
    archive_path = Path(path)
    with archive_path.open('rb') as fh:
        try:
            data = np.load(fh, allow_pickle=False)
        except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
            raise ValueError(
                f'Corrupt NPZ archive {archive_path}: {exc}'
            ) from exc
        if not isinstance(data, np.lib.npyio.NpzFile):
            close_fn = getattr(data, 'close', None)
            if callable(close_fn):
                close_fn()
            raise ValueError(  # noqa: TRY004
                f'Expected .npz archive, got non-NPZ file: {archive_path}'
            )
        try:
            with data:
                yield data
        except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
            raise ValueError(
                f'Corrupt NPZ archive {archive_path}: {exc}'
            ) from exc


class MtimeFileCache[T]:
    """Thread-safe file cache invalidated on ``(mtime_ns, size, ino)``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[tuple[int, int, int], T]] = {}
        self._generation: int = 0

    def get_or_load(
        self,
        path: str | Path,
        loader: Callable[[Path], T],
        *,
        reject_empty: bool = False,
    ) -> T | None:
        """Return a cached value or invoke ``loader(resolved)`` off-lock."""
        try:
            resolved = Path(path).resolve()
        except OSError:
            return None
        key = str(resolved)
        try:
            st = resolved.stat()
        except OSError:
            st = None
        if st is None or (reject_empty and st.st_size == 0):
            with self._lock:
                self._entries.pop(key, None)
            return None

        token = (st.st_mtime_ns, st.st_size, st.st_ino)
        with self._lock:
            gen = self._generation
            cached = self._entries.get(key)
            if cached is not None and cached[0] == token:
                return cached[1]
        value = loader(resolved)
        with self._lock:
            if self._generation == gen:
                self._entries[key] = (token, value)
        return value

    def clear(self) -> None:
        """Clear all cached entries."""
        with self._lock:
            self._generation += 1
            self._entries.clear()


def format_archive_timestamp(
    raw_t: object, *, include_time: bool
) -> str | None:
    """Format numpy/pandas/datetime/date/cftime timestamps to ISO strings."""
    if raw_t is None or raw_t is pd.NaT:
        return None
    if isinstance(raw_t, np.datetime64):
        if np.isnat(raw_t):
            return None
        text = str(
            np.datetime_as_string(raw_t, unit='s' if include_time else 'D')
        )
        return f'{text}Z' if include_time else text
    if isinstance(raw_t, datetime):
        dt = raw_t.astimezone(UTC) if raw_t.tzinfo is not None else raw_t
        return dt.strftime('%Y-%m-%dT%H:%M:%SZ' if include_time else '%Y-%m-%d')
    if isinstance(raw_t, date) or all(
        hasattr(raw_t, a) for a in ('year', 'month', 'day')
    ):
        base = (
            f'{int(raw_t.year):04d}-{int(raw_t.month):02d}-{int(raw_t.day):02d}'
        )
        return (
            f'{base}T{int(getattr(raw_t, "hour", 0)):02d}:'
            f'{int(getattr(raw_t, "minute", 0)):02d}:'
            f'{int(getattr(raw_t, "second", 0)):02d}Z'
            if include_time
            else base
        )
    return None if pd.isna(raw_t) else str(raw_t)


def select_archive_axis(
    da: xr.DataArray,
    dim_name: str,
    index: int | None,
    *,
    param_name: str,
) -> xr.DataArray:
    """Validate and optionally slice ``dim_name`` by explicit integer index."""
    idx: int | None = None
    if index is not None:
        if isinstance(index, bool) or not isinstance(index, numbers.Integral):
            raise TypeError(
                f'`{param_name}` must be an integer, '
                f'got {type(index).__name__}.'
            )
        idx = int(index)
    if dim_name not in da.dims:
        if idx is not None and idx < 0:
            raise ValueError(f'`{param_name}`={idx} must be >= 0.')
        return da
    if idx is None:
        raise ValueError(
            f'Archive has `{dim_name}` dimension; pass `{param_name}`=... '
            'explicitly.'
        )
    size = int(da.sizes[dim_name])
    if not 0 <= idx < size:
        raise ValueError(
            f'`{param_name}`={idx} is out of range for `{dim_name}` '
            f'dimension (size {size}).'
        )
    return da.isel({dim_name: idx})


def records_from_archive_arrays(
    times: np.ndarray, values: np.ndarray, *, include_time: bool
) -> list[dict[str, Any]]:
    """Build normalized `{time, discharge}` records from 1-D archive arrays."""
    records: list[dict[str, Any]] = []
    for raw_t, raw_v in zip(times.ravel(), values.ravel(), strict=True):
        ts = format_archive_timestamp(raw_t, include_time=include_time)
        if ts is None:
            continue
        fv = float(raw_v)
        records.append(
            {
                'time': ts,
                'discharge': round(fv, 2) if np.isfinite(fv) else float('nan'),
            }
        )
    return records


@contextlib.contextmanager
def open_archive_dataset(archive_path: str | Path) -> Iterator[xr.Dataset]:
    """Open a local Zarr or NetCDF archive, holding ``NETCDF_LOCK`` for NC."""
    path = Path(archive_path)
    if not path.exists():
        raise FileNotFoundError(f'Archive not found: {path}')
    use_zarr = is_zarr_dir(path) or path.suffix == '.zarr'
    lock_ctx = contextlib.nullcontext() if use_zarr else NETCDF_LOCK
    open_fn = xr.open_zarr if use_zarr else xr.open_dataset
    with lock_ctx, open_fn(path) as ds:
        yield ds


def finalize_archive_series(  # noqa: PLR0913
    sub: xr.DataArray,
    archive_path: Path,
    *,
    time_dims: tuple[str, ...] = ('time',),
    axes: Sequence[tuple[str, int | None, str]] = (),
    include_time: bool,
    label: str,
) -> list[dict[str, Any]]:
    """Validate time axis, slice optional axes, and build discharge records."""
    dims = tuple(str(d) for d in sub.dims)
    time_dim = next((d for d in time_dims if d in dims), None)
    if time_dim is None:
        expected = ' or '.join(f'`{d}`' for d in time_dims)
        raise ValueError(
            f'{label} in {archive_path} has no {expected} dimension; '
            f'found dims {dims}.'
        )
    for dim_name, index, param_name in axes:
        sub = select_archive_axis(sub, dim_name, index, param_name=param_name)
    if (remaining := tuple(str(d) for d in sub.dims)) != (time_dim,):
        raise ValueError(
            f'Unexpected dimensions {remaining} on {label} in '
            f'{archive_path}; expected exactly ({time_dim!r},).'
        )
    return records_from_archive_arrays(
        sub[time_dim].to_numpy(),
        np.asarray(sub.to_numpy(), dtype=float),
        include_time=include_time,
    )


__all__ = [
    'MtimeFileCache',
    'finalize_archive_series',
    'format_archive_timestamp',
    'open_archive_dataset',
    'open_npz_archive',
    'records_from_archive_arrays',
    'select_archive_axis',
]
