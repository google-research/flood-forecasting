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
"""Shared Zarr storage, CF time decoding, batch writes, and cache cleanup."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import re
import shutil
import stat
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

import fsspec
import numpy as np
import pandas as pd
import xarray as xr
import zarr

from openhydronet.multimet.utils.gcs import (
    configure_gcp_project,
    is_gcs_path,
    make_gcs_filesystem,
    normalize_gcs_path,
    strip_gcs_prefix,
)
from openhydronet.utils.file_paths import is_dangerous_root, is_link_or_junction
from openhydronet.utils.safety import (
    assert_not_system_directory,
    safe_rmtree,
    validate_public_https_url,
)

if TYPE_CHECKING:
    import datetime
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from fsspec.mapping import FSMap

logger = logging.getLogger(__name__)

# Matches an explicit URI scheme prefix such as "gs://", "s3://", or "file://".
# A Windows drive letter ("C:\\data" or "C:/data") has no "//" after the colon.
_URI_SCHEME_RE = re.compile(r'^(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*)://')
_BRACKETED_SEGMENT_RE = re.compile(r'\[[^\[\]]*\]')
_ALLOWED_ZARR_SCHEMES = frozenset({'gs', 'gcs', 's3', 'file', 'https'})
_ZARR_V2 = 2


def normalize_utc_date(
    value: str | datetime.date | pd.Timestamp | np.datetime64,
) -> pd.Timestamp:
    """Normalize a date-like value to a tz-naive UTC midnight Timestamp."""
    if value is None or isinstance(value, bool):
        raise ValueError(f'Invalid date value: {value!r}')
    if isinstance(value, str) and not value.strip():
        raise ValueError(f'Invalid date value: {value!r}')
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f'Invalid date value: {value!r}')
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts.normalize()


def positive_int(value: str) -> int:
    """Parse a strictly positive integer (>= 1) CLI argument."""
    if isinstance(value, bool):
        raise argparse.ArgumentTypeError(
            f'invalid positive integer value: {value!r}'
        )
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f'invalid positive integer value: {value!r}'
        ) from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(
            f'expected a positive integer (>= 1), got {parsed}.'
        )
    return parsed


def decode_basin_id(raw: object) -> str:
    """Decode byte-string or scalar basin identifiers into UTF-8 strings."""
    if isinstance(raw, (bytes, np.bytes_)):
        return raw.decode('utf-8')
    return str(raw)


def _has_disallowed_double_colon(target: str) -> bool:
    """Return True if ``::`` appears outside bracketed IPv6 in authority."""
    before_authority, sep, after_scheme = target.partition('://')
    if '::' in before_authority:
        return True
    if not sep:
        return False
    authority = after_scheme.split('/', 1)[0].split('?', 1)[0].split('#', 1)[0]
    rest = after_scheme[len(authority) :]
    return '::' in _BRACKETED_SEGMENT_RE.sub('', authority) or '::' in rest


def _resolve_file_zarr_target(cleaned: str) -> str:
    """Decode and validate a local ``file://`` Zarr target URI."""
    parsed = urlsplit(cleaned)
    if parsed.netloc.lower() not in ('', 'localhost'):
        raise ValueError(
            'file:// Zarr target must target the local host, got '
            f'{parsed.netloc!r}.'
        )
    if parsed.query or parsed.fragment:
        raise ValueError(
            f'file:// Zarr target must not include query or fragment: '
            f'{cleaned!r}'
        )
    local_path = url2pathname(parsed.path)
    if not local_path:
        raise ValueError(
            f'file:// Zarr target must include a path: {cleaned!r}'
        )
    return local_path


def resolve_zarr_target(target: str) -> tuple[str, bool]:
    """Classify a Zarr target as ``(resolved_location, is_remote)``."""
    cleaned = target.strip() if target else ''
    if not cleaned:
        raise ValueError('Zarr target must be a non-empty string.')
    if _has_disallowed_double_colon(cleaned):
        raise ValueError(
            'Zarr target must not use fsspec protocol chaining ("::"): '
            f'{cleaned!r}'
        )

    if is_gcs_path(cleaned):
        return normalize_gcs_path(cleaned), True

    scheme_match = _URI_SCHEME_RE.match(cleaned)
    if not scheme_match:
        return cleaned, False

    scheme = scheme_match.group('scheme').lower()
    if scheme not in _ALLOWED_ZARR_SCHEMES:
        raise ValueError(
            f'Unsupported Zarr target scheme {scheme!r}; expected one of '
            f'{sorted(_ALLOWED_ZARR_SCHEMES)}: {cleaned!r}'
        )
    if scheme in {'gs', 'gcs'}:
        return f'{scheme}://{cleaned[scheme_match.end() :]}', True
    if scheme == 'https':
        return validate_public_https_url(cleaned, label='Zarr target URL'), True
    if scheme == 'file':
        return _resolve_file_zarr_target(cleaned), False
    return cleaned, True


def is_remote_target(target: str) -> bool:
    """Return whether ``target`` refers to a remote cloud store."""
    return resolve_zarr_target(target)[1]


def get_zarr_mapper(
    target_zarr_url: str, project: str | None = None
) -> tuple[str, bool, FSMap | str]:
    """Resolve a Zarr target into ``(full_url, is_remote, mapper)``."""
    full_url, is_remote = resolve_zarr_target(target_zarr_url)
    if is_remote:
        if is_gcs_path(full_url):
            clean_path = strip_gcs_prefix(full_url).rstrip('/')
            fs = make_gcs_filesystem(project=project)
            return full_url, True, fs.get_mapper(clean_path)
        return full_url, True, fsspec.get_mapper(full_url)
    return full_url, False, full_url


def _has_v3_consolidated_metadata(raw_json: bytes | str) -> bool:
    """Return True if a Zarr v3 ``zarr.json`` document has consolidated meta."""
    text = raw_json.decode('utf-8') if isinstance(raw_json, bytes) else raw_json
    meta = json.loads(text)
    return isinstance(meta, dict) and bool(meta.get('consolidated_metadata'))


def _probe_local_zarr_store(root_path: Path) -> tuple[bool, bool]:
    """Probe a local Zarr v2/v3 store directory."""
    if (root_path / '.zmetadata').exists():
        return True, True
    zarr_json = root_path / 'zarr.json'
    if zarr_json.exists():
        return True, _has_v3_consolidated_metadata(
            zarr_json.read_text(encoding='utf-8')
        )
    return (root_path / '.zgroup').exists(), False


def _probe_remote_zarr_store(
    mapper: FSMap,
) -> tuple[bool, bool]:
    """Probe a remote Zarr v2/v3 mapper without creating a new filesystem."""
    fs = getattr(mapper, 'fs', None)
    root = str(getattr(mapper, 'root', '')).rstrip('/')
    if fs is not None and root:
        if fs.exists(f'{root}/.zmetadata'):
            return True, True
        zarr_json_path = f'{root}/zarr.json'
        if fs.exists(zarr_json_path):
            return True, _has_v3_consolidated_metadata(
                fs.cat_file(zarr_json_path)
            )
        return bool(fs.exists(f'{root}/.zgroup')), False

    if '.zmetadata' in mapper:
        return True, True
    if 'zarr.json' in mapper:
        return True, _has_v3_consolidated_metadata(mapper['zarr.json'])
    return '.zgroup' in mapper, False


def _probe_zarr_store(
    full_url: str,
    *,
    is_remote: bool,
    mapper: FSMap | str,
) -> tuple[bool, bool]:
    """Probe a Zarr v2/v3 store for ``(store_exists, has_consolidated)``."""
    if not is_remote:
        return _probe_local_zarr_store(Path(full_url))
    return _probe_remote_zarr_store(mapper)


def remove_local_store_dir(
    local_path: Path | str, *, label: str = 'Zarr store'
) -> None:
    """Remove a local store directory without following a leaf symlink.

    Tolerates relative ``..`` segments and symlinked ancestor directories while
    rejecting empty paths, leaf symlinks or junctions, dangerous roots,
    protected system directories, and non-directory targets.
    """
    if isinstance(local_path, str) and not local_path.strip():
        raise ValueError(f'{label} must be a non-empty path.')
    raw_str = str(local_path)
    if not raw_str.strip():
        raise ValueError(f'{label} must be a non-empty path.')
    raw_target = Path(raw_str).expanduser()
    if is_link_or_junction(raw_target):
        raise ValueError(f'Refusing to remove symlink {label}: {local_path}')
    resolved = raw_target.resolve()
    if is_dangerous_root(resolved):
        raise ValueError(
            f'Refusing to remove dangerous root {label}: {resolved}'
        )
    assert_not_system_directory(raw_target, label=label)
    assert_not_system_directory(resolved, label=label)
    try:
        st = raw_target.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f'Refusing to remove symlink {label}: {local_path}')
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(
            f'Refusing to remove non-directory {label}: {raw_target}'
        )
    shutil.rmtree(raw_target)


def inspect_zarr_store(
    target_zarr_url: str,
    project: str | None = None,
    overwrite: bool = False,  # noqa: FBT001, FBT002 - positional boolean flag for callers
) -> tuple[str, bool, bool, bool, FSMap | str]:
    """Inspect target Zarr store existence and handle ``overwrite=True``."""
    full_url, is_remote, mapper = get_zarr_mapper(target_zarr_url, project)
    store_exists, has_consolidated = _probe_zarr_store(
        full_url, is_remote=is_remote, mapper=mapper
    )
    if store_exists and overwrite:
        if is_remote:
            logger.info('Overwriting existing remote store at %s...', full_url)
            fs = getattr(mapper, 'fs', None)
            if is_gcs_path(full_url) and fs is not None:
                root = str(mapper.root).rstrip('/')
                if '/' not in root:
                    raise ValueError(
                        'Refusing to recursively delete GCS bucket root: '
                        f'{full_url!r}'
                    )
                fs.rm(root, recursive=True)
            else:
                mapper.clear()
        else:
            logger.info('Overwriting existing local store at %s...', full_url)
            local_path = Path(full_url)
            remove_local_store_dir(local_path, label='Zarr store')
        store_exists = False
        has_consolidated = False

    return full_url, is_remote, store_exists, has_consolidated, mapper


def open_zarr_store(
    store_uri: str | Path,
    *,
    consolidated: bool | None = None,
    project: str | None = None,
) -> xr.Dataset:
    """Open a local or remote Zarr v2/v3 store via xarray."""
    raw = str(store_uri).strip() if store_uri is not None else ''
    if not raw:
        raise ValueError('store_uri must be a non-empty path or URI.')
    full_url, is_remote = resolve_zarr_target(raw)
    if is_remote and is_gcs_path(full_url):
        configure_gcp_project(project)
    _, _, mapper = get_zarr_mapper(full_url, project)
    store_exists, has_consolidated = _probe_zarr_store(
        full_url, is_remote=is_remote, mapper=mapper
    )
    if not store_exists:
        raise FileNotFoundError(f'Zarr store does not exist: {store_uri}')

    use_consolidated = (
        has_consolidated if consolidated is None else consolidated
    )
    return xr.open_zarr(
        mapper,
        consolidated=use_consolidated,
        decode_timedelta=False,
    )


def parse_cf_time_coordinate(
    time_arr: np.ndarray,
    time_attrs: Mapping[str, Any],
    store_label: str = '<zarr>',
) -> pd.DatetimeIndex:
    """Parse CF-compliant time coordinates without guessing units or epochs."""
    arr = np.asarray(time_arr)
    if np.issubdtype(arr.dtype, np.datetime64) or arr.dtype.kind in {
        'U',
        'S',
        'O',
    }:
        return pd.DatetimeIndex(pd.to_datetime(arr))

    units = time_attrs.get('units')
    if not units or 'since' not in str(units):
        raise ValueError(
            f"Time coordinate in {store_label} lacks a valid CF '<unit> since "
            f"<epoch>' attribute (got {units!r})."
        )
    unit_part, base_str = str(units).split('since', 1)
    raw_token = unit_part.strip().lower()
    unit_token = (
        raw_token[:-1]
        if len(raw_token) > 1 and raw_token.endswith('s')
        else raw_token
    )
    unit_map = {
        'day': 'D',
        'd': 'D',
        'hour': 'h',
        'hr': 'h',
        'h': 'h',
        'minute': 'm',
        'min': 'm',
        'second': 's',
        'sec': 's',
        's': 's',
    }
    if unit_token not in unit_map:
        raise ValueError(
            f'Unsupported time offset unit {unit_part.strip()!r} in '
            f'{store_label} (units={units!r}).'
        )
    return pd.DatetimeIndex(
        pd.to_datetime(base_str.strip())
        + pd.to_timedelta(arr, unit=unit_map[unit_token])
    )


def decode_zarr_time_index(
    mapper: FSMap | str | Path,
    time_key: str = 'time',
) -> pd.DatetimeIndex:
    """Read and decode the ``time`` coordinate directly from a Zarr group."""
    root = zarr.open_group(mapper, mode='r')
    raw_time = np.asarray(root[time_key][:])
    attrs = dict(root[time_key].attrs)
    return parse_cf_time_coordinate(raw_time, attrs, store_label=str(mapper))


def _is_slice_all_nan(ds: xr.Dataset, time_idx: int) -> bool:
    """Return True if all data variables at ``time_idx`` are entirely NaN."""
    sub = ds.isel(time=time_idx)
    for var in ds.data_vars:
        vals = np.asarray(sub[var].to_numpy())
        if np.isfinite(vals).any():
            return False
    return True


def _is_strictly_contiguous_daily(dates: pd.DatetimeIndex) -> bool:
    """Return True if ``dates`` is strictly monotonic contiguous daily."""
    if len(dates) == 0:
        return True
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        return False
    expected = pd.date_range(dates[0], dates[-1], freq='1D')
    return len(dates) == len(expected) and bool((dates == expected).all())


def plan_archive_resume(
    mapper: FSMap | str | Path,
    requested_dates: pd.DatetimeIndex,
    has_consolidated: bool = False,  # noqa: FBT001, FBT002 - positional boolean flag for callers
) -> tuple[pd.DatetimeIndex, dict[str, int]]:
    """Plan contiguous daily appends when resuming an existing Zarr store."""
    with xr.open_zarr(
        mapper, consolidated=has_consolidated, decode_timedelta=False
    ) as existing_ds:
        existing_times = pd.DatetimeIndex(
            pd.to_datetime(existing_ds['time'].to_numpy())
        )
        if len(existing_times) == 0:
            raise ValueError(
                'Existing Zarr store has an empty time coordinate.'
            )
        if (
            not existing_times.is_monotonic_increasing
            or existing_times.has_duplicates
        ):
            raise ValueError(
                'Existing Zarr store time coordinate is not strictly '
                'monotonically increasing.'
            )
        if not _is_strictly_contiguous_daily(existing_times):
            raise ValueError(
                'Existing Zarr store time coordinate is not strictly '
                'contiguous daily.'
            )
        if _is_slice_all_nan(existing_ds, len(existing_times) - 1):
            last_str = existing_times[-1].strftime('%Y-%m-%d')
            raise ValueError(
                f'Existing Zarr store ends with an all-NaN slice at '
                f'{last_str}. Refusing to append to a store with trailing NaN '
                'data.'
            )

    date_to_idx = {
        t.strftime('%Y-%m-%d'): idx for idx, t in enumerate(existing_times)
    }
    max_existing_time = pd.Timestamp(existing_times[-1])
    append_dates = pd.DatetimeIndex(
        [dt for dt in requested_dates if dt > max_existing_time]
    )
    if len(append_dates) > 0:
        expected_next = max_existing_time + pd.Timedelta(days=1)
        if pd.Timestamp(append_dates[0]) != expected_next:
            raise ValueError(
                f'Cannot resume archive: existing store ends at '
                f'{max_existing_time.strftime("%Y-%m-%d")}, but first append '
                f'date is {pd.Timestamp(append_dates[0]).strftime("%Y-%m-%d")} '
                f'(expected {expected_next.strftime("%Y-%m-%d")}).'
            )
        if not _is_strictly_contiguous_daily(append_dates):
            raise ValueError(
                'Cannot resume archive: append_dates are not strictly '
                'contiguous daily.'
            )

    return append_dates, date_to_idx


def _validate_batch_matches_existing_store(
    ds_batch: xr.Dataset, root: zarr.Group
) -> None:
    """Verify that ``ds_batch`` coordinates and variables match ``root``."""
    for coord_name in ('latitude', 'longitude'):
        if coord_name in ds_batch.coords:
            if coord_name not in root:
                raise ValueError(
                    f'Target Zarr store is missing coordinate {coord_name!r}.'
                )
            existing_coord = np.asarray(root[coord_name][:])
            batch_coord = np.asarray(ds_batch[coord_name].to_numpy())
            if existing_coord.shape != batch_coord.shape or not np.allclose(
                existing_coord, batch_coord, atol=1e-4, equal_nan=False
            ):
                raise ValueError(
                    f'Batch coordinate {coord_name!r} does not match existing '
                    f'Zarr store coordinate (shape {batch_coord.shape} vs '
                    f'{existing_coord.shape}).'
                )

    for var in ds_batch.data_vars:
        if var not in root:
            raise ValueError(
                f'Data variable {var!r} not found in existing Zarr store.'
            )
        batch_da = ds_batch[var]
        existing_shape = tuple(root[var].shape)
        if len(existing_shape) != len(batch_da.shape):
            raise ValueError(
                f'Rank mismatch for variable {var!r}: batch has '
                f'{batch_da.shape}, existing store has {existing_shape}.'
            )
        time_axis = (
            batch_da.dims.index('time') if 'time' in batch_da.dims else None
        )
        expected_spatial = tuple(
            s for i, s in enumerate(batch_da.shape) if i != time_axis
        )
        existing_spatial = tuple(
            s for i, s in enumerate(existing_shape) if i != time_axis
        )
        if existing_spatial != expected_spatial:
            raise ValueError(
                f'Spatial shape mismatch for variable {var!r}: batch has '
                f'{expected_spatial}, existing store has {existing_spatial}.'
            )


def _default_zarr_format() -> int:
    """Return the active default Zarr format version (2 or 3)."""
    cfg = getattr(zarr, 'config', None)
    if cfg is None:
        return _ZARR_V2
    return int(cfg.get('default_zarr_format', _ZARR_V2))


def _group_zarr_format(root: zarr.Group) -> int:
    """Return the Zarr format version (2 or 3) of an opened group."""
    return int(
        getattr(getattr(root, 'metadata', None), 'zarr_format', _ZARR_V2)
    )


def write_dataset_batch_to_zarr(  # noqa: PLR0913 - flat explicit public kwargs
    ds_batch: xr.Dataset,
    target_zarr_url: str,
    *,
    project: str | None = None,
    is_initial_write: bool = False,
    consolidated: bool = True,
    time_chunk_size: int = 1,
) -> None:
    """Write or append a batch ``xr.Dataset`` to a Zarr store."""
    full_url, _, mapper = get_zarr_mapper(target_zarr_url, project)
    if is_initial_write:
        logger.info('Writing initial Zarr schema to %s...', full_url)
        use_consolidated = (
            bool(consolidated) and _default_zarr_format() == _ZARR_V2
        )
        encoding = {
            var: {
                'chunks': tuple(
                    time_chunk_size if dim == 'time' else len(ds_batch[dim])
                    for dim in ds_batch[var].dims
                )
            }
            for var in ds_batch.data_vars
        }
        ds_batch.to_zarr(
            mapper, mode='w', consolidated=use_consolidated, encoding=encoding
        )
    else:
        logger.info(
            'Appending %d dates along time dimension...', len(ds_batch['time'])
        )
        root = zarr.open_group(mapper, mode='r')
        use_consolidated = (
            bool(consolidated) and _group_zarr_format(root) == _ZARR_V2
        )
        _validate_batch_matches_existing_store(ds_batch, root)
        kept_attrs = {
            k: v for k, v in root.attrs.items() if k not in ds_batch.attrs
        }
        ds_batch.to_zarr(
            mapper, mode='a', append_dim='time', consolidated=use_consolidated
        )
        if kept_attrs:
            zarr.open_group(mapper, mode='r+').attrs.update(kept_attrs)
            if use_consolidated:
                zarr.consolidate_metadata(mapper)


def _contiguous_index_runs(
    indices: list[int],
) -> list[tuple[int, int, int, int]]:
    """Group indices into ``(src_start, src_end, dst_start, dst_end)`` runs."""
    runs: list[tuple[int, int, int, int]] = []
    src_start = 0
    for pos in range(1, len(indices) + 1):
        if pos == len(indices) or indices[pos] != indices[pos - 1] + 1:
            runs.append(
                (src_start, pos, indices[src_start], indices[pos - 1] + 1)
            )
            src_start = pos
    return runs


def write_dataset_batch_in_place(
    ds_batch: xr.Dataset,
    target_zarr_url: str,
    *,
    project: str | None = None,
    date_to_idx: dict[str, int] | None = None,
) -> None:
    """Write a batch of dates in place into existing Zarr time slices.

    Uses ``xarray`` region writes so CF-encoded variables (such as ``int16``
    arrays with ``scale_factor`` / ``add_offset``) and arbitrary dimension
    orders are preserved accurately.
    """
    if len(ds_batch['time']) == 0:
        return

    full_url, is_remote, mapper = get_zarr_mapper(target_zarr_url, project)
    if date_to_idx is None:
        time_pd = decode_zarr_time_index(mapper)
        date_to_idx = {t.strftime('%Y-%m-%d'): i for i, t in enumerate(time_pd)}

    batch_times = pd.to_datetime(ds_batch['time'].to_numpy())
    missing_dates = [
        t.strftime('%Y-%m-%d')
        for t in batch_times
        if t.strftime('%Y-%m-%d') not in date_to_idx
    ]
    if missing_dates:
        raise ValueError(
            'Dates not found in target store for in-place write: '
            f'{missing_dates}'
        )

    indices = [date_to_idx[t.strftime('%Y-%m-%d')] for t in batch_times]
    root = zarr.open_group(mapper, mode='r')
    _validate_batch_matches_existing_store(ds_batch, root)
    _, has_consolidated = _probe_zarr_store(
        full_url, is_remote=is_remote, mapper=mapper
    )

    region_ds = ds_batch.drop_vars(list(ds_batch.coords))
    for src_start, src_end, dst_start, dst_end in _contiguous_index_runs(
        indices
    ):
        region_ds.isel(time=slice(src_start, src_end)).to_zarr(
            mapper,
            region={'time': slice(dst_start, dst_end)},
            consolidated=has_consolidated,
        )


def _snapshot_target(
    raw_path: str | Path | None,
) -> tuple[Path, frozenset[str] | None] | None:
    """Return ``(path, preexisting_entries_or_None)`` or None if unsafe."""
    if not raw_path or is_gcs_path(raw_path):
        return None
    path = Path(raw_path).expanduser()
    if path.is_symlink():
        logger.debug('Skipping cleanup snapshot for symlinked path: %s', path)
        return None
    if is_dangerous_root(path):
        logger.warning(
            'Refusing automatic cleanup on root/shared path: %s', path
        )
        return None
    result: tuple[Path, frozenset[str] | None] | None = None
    with contextlib.suppress(OSError):
        if not path.exists():
            result = (path, None)
        elif path.is_dir():
            result = (path, frozenset(e.name for e in path.iterdir()))
    return result


def _remove_entry(entry: Path) -> None:
    """Delete a file, symlink, or directory without masking prior exceptions."""
    try:
        if entry.is_symlink() or entry.is_file():
            entry.unlink(missing_ok=True)
        elif entry.is_dir():
            shutil.rmtree(entry)
    except OSError as err:
        logger.warning('Could not clean up temporary path %s: %s', entry, err)


def _is_protected_path(candidate: Path, protected: tuple[Path, ...]) -> bool:
    """Return True if ``candidate`` is protected, an ancestor, or inside one."""
    try:
        resolved = candidate.resolve()
    except OSError:
        return True
    return any(
        p.is_relative_to(resolved) or resolved.is_relative_to(p)
        for p in protected
    )


def _cleanup_snapshot(
    target: Path,
    preexisting: frozenset[str] | None,
    protected: tuple[Path, ...],
) -> None:
    """Remove only newly created entries under ``target`` if unprotected."""
    if not (target.exists() or target.is_symlink()):
        return
    if preexisting is None:
        if not _is_protected_path(target, protected):
            _remove_entry(target)
        return
    if target.is_symlink() or not target.is_dir():
        return
    try:
        if target.resolve() in protected:
            return
        entries = list(target.iterdir())
    except OSError as err:
        logger.warning('Could not inspect %s during cleanup: %s', target, err)
        return
    for entry in entries:
        if entry.name not in preexisting and not _is_protected_path(
            entry, protected
        ):
            _remove_entry(entry)


@contextlib.contextmanager
def cleanup_created_paths(
    targets: Iterable[str | Path | None],
    *,
    protected_paths: Iterable[str | Path | None] = (),
    cleanup_on_error: bool = True,
) -> Iterator[None]:
    """Snapshot local targets on entry and delete only newly created entries."""
    snapshots = [
        snap for raw in targets if (snap := _snapshot_target(raw)) is not None
    ]
    try:
        protected = tuple(
            Path(p).expanduser().resolve()
            for p in protected_paths
            if p and not is_gcs_path(p)
        )
    except OSError as err:
        logger.warning(
            'Disabling cleanup; could not resolve protected path: %s', err
        )
        snapshots, protected = [], ()

    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        if succeeded or cleanup_on_error:
            for target, preexisting in snapshots:
                _cleanup_snapshot(target, preexisting, protected)


def remove_created_cache_files(
    created_files: set[Path],
    cache_dir: Path | None = None,
    *,
    created_cache_dir: bool = False,
    extra_dirs: Sequence[Path | None] = (),
) -> None:
    """Delete files in ``created_files``, safe ``extra_dirs``, and empty dir."""
    for file_path in list(created_files):
        with contextlib.suppress(OSError):
            if not is_link_or_junction(file_path) and file_path.is_file():
                file_path.unlink(missing_ok=True)
        created_files.discard(file_path)
    for extra in extra_dirs:
        if extra is None:
            continue
        try:
            safe_rmtree(extra, allow_file=True, label='downloaded cache path')
        except (OSError, ValueError) as exc:
            logger.warning(
                'Skipping unsafe or non-removable cache path %s: %s',
                extra,
                exc,
            )
    if (
        created_cache_dir
        and cache_dir is not None
        and not is_link_or_junction(cache_dir)
        and not is_dangerous_root(cache_dir)
        and cache_dir.is_dir()
    ):
        with contextlib.suppress(OSError):
            if not any(cache_dir.iterdir()):
                cache_dir.rmdir()


@contextlib.contextmanager
def managed_cache_dir(
    cache_dir: str | None,
    cleanup_cache: bool,  # noqa: FBT001 - positional boolean flag for callers
    prefix: str = 'multimet_cache_',
) -> Iterator[str]:
    """Manage a staging cache directory with non-destructive cleanup."""
    if cache_dir is None:
        with tempfile.TemporaryDirectory(prefix=prefix) as tmp_dir:
            yield tmp_dir
        return

    cleaned = str(cache_dir).strip()
    if not cleaned:
        raise ValueError('cache_dir must be a non-empty path or None.')
    cache_path = Path(cleaned).expanduser()
    if is_dangerous_root(cache_path):
        raise ValueError(
            f'Refusing to use dangerous root as cache_dir: {cache_path}'
        )

    created_dir = False
    try:
        cache_path.mkdir(parents=True, exist_ok=False)
        created_dir = True
    except FileExistsError:
        if not cache_path.is_dir():
            raise FileExistsError(
                f'Cache path exists and is not a directory: {cache_path}'
            ) from None

    try:
        with contextlib.ExitStack() as stack:
            if cleanup_cache:
                stack.enter_context(cleanup_created_paths([cache_path]))
            yield str(cache_path)
    finally:
        if (
            cleanup_cache
            and created_dir
            and not cache_path.is_symlink()
            and not is_dangerous_root(cache_path)
        ):
            with contextlib.suppress(OSError):
                cache_path.rmdir()


__all__ = [
    'cleanup_created_paths',
    'decode_basin_id',
    'decode_zarr_time_index',
    'get_zarr_mapper',
    'inspect_zarr_store',
    'is_dangerous_root',
    'is_remote_target',
    'managed_cache_dir',
    'normalize_utc_date',
    'open_zarr_store',
    'parse_cf_time_coordinate',
    'plan_archive_resume',
    'positive_int',
    'remove_created_cache_files',
    'remove_local_store_dir',
    'resolve_zarr_target',
    'write_dataset_batch_in_place',
    'write_dataset_batch_to_zarr',
]
