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

"""ETL pipeline to build the unified OpenHydroNet daily IMERG surface archive.

Ingests NASA GPM IMERG Early V07 daily precipitation at its native 0.1 degree
resolution:

- Spatial resolution: 0.1 degree x 0.1 degree global grid
  - ``latitude``: 1,800 points from -89.95 to 89.95 (ascending)
  - ``longitude``: 3,600 points from -179.95 to 179.95 (ascending)
- Temporal resolution: Daily aggregation (00:00:00 UTC to 24:00:00 UTC);
  the IMERG V07 Early archive starts on ``1998-01-01`` while the CLI default
  ``--start-date`` is ``2000-06-01``
- Variable: ``imerg_precipitation`` (mm/day, ``float32``)

Supported upstream sources:

#. ``gesdisc``: Discovers the exact published Level 3 Daily NetCDF-4 granule
   (``3B-DAY-E.MS.MRG.3IMERG.*.V07*.nc4``) via NASA CMR and downloads it from
   NASA GES DISC using Earthdata Login credentials (via ``~/.netrc`` /
   ``--netrc-path`` or the ``EARTHDATA_TOKEN`` / ``EARTHDATA_USERNAME`` +
   ``EARTHDATA_PASSWORD`` environment variables).
#. ``local``: Ingests either pre-downloaded daily NetCDF-4 files
   (``--local-format=nc4``) or 48 half-hourly HDF5 granules
   (``--local-format=h5``) from a local directory. In ``h5`` mode, all 48
   unique half-hourly intervals for the day must be present, and all 48
   half-hourly observations at a grid cell must be valid for the daily total at
   that cell to be finite; any cell with missing half-hour observations is
   masked to ``NaN``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime
import logging
import re
import sys
import threading
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
import pandas as pd
import tqdm
import xarray as xr

from openhydronet.multimet.utils import storage
from openhydronet.multimet.utils.earthdata import (
    DEFAULT_GESDISC_URL,
    EXPECTED_HHR_START_TOKENS,
    IMERG_DAILY_SHORT_NAME,
    IMERG_HHR_SHORT_NAME,
    IMERG_LATS,
    IMERG_LONS,
    IMERG_VARIABLE,
    LAT_COUNT,
    LON_COUNT,
    NETCDF_LOCK,
    accumulate_imerg_h5_day,
    download_daily_imerg,
    parse_imerg_netcdf_to_grid,
)
from openhydronet.multimet.utils.http import (
    DEFAULT_CMR_GRANULES_URL,
    EarthdataSession,
    get_earthdata_credentials_from_netrc,
    query_cmr_granules,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fsspec.mapping import FSMap

logger = logging.getLogger(__name__)

DEFAULT_START_DATE = '2000-06-01'
MAX_PUBLICATION_LAG_DAYS = 7

IMERG_ATTRS = {
    'title': 'OpenHydroNet NASA GPM IMERG Early V07 Daily Surface Archive',
    'spatial_resolution': '0.1 degree x 0.1 degree',
    'temporal_resolution': (
        'Daily (00:00:00 UTC to 24:00:00 UTC, left-labeled)'
    ),
    'units': 'precipitation [mm/day]',
    'citation': (
        'Huffman, G.J., E.F. Stocker, D.T. Bolvin, E.J. Nelkin, Jackson'
        ' Tan (2023), GPM IMERG Early Precipitation L3 Half Hourly 0.1'
        ' degree x 0.1 degree V07, Greenbelt, MD, GES DISC,'
        ' 10.5067/GPM/IMERG/3B-HH-E/07'
    ),
    'license': (
        'NASA Earth Science Open Data Policy (public domain; attribution '
        'requested)'
    ),
    'institution': 'NASA GSFC / OpenHydroNet',
}

__all__ = [
    'DEFAULT_CMR_GRANULES_URL',
    'DEFAULT_GESDISC_URL',
    'DEFAULT_START_DATE',
    'EXPECTED_HHR_START_TOKENS',
    'IMERG_ATTRS',
    'IMERG_DAILY_SHORT_NAME',
    'IMERG_HHR_SHORT_NAME',
    'IMERG_LATS',
    'IMERG_LONS',
    'IMERG_VARIABLE',
    'LAT_COUNT',
    'LON_COUNT',
    'MAX_PUBLICATION_LAG_DAYS',
    'NETCDF_LOCK',
    'EarthdataSession',
    'GESDISCImergSource',
    'LocalImergSource',
    'accumulate_imerg_h5_day',
    'build_arg_parser',
    'build_batch_dataset',
    'build_imerg_archive',
    'download_daily_imerg',
    'get_earthdata_credentials_from_netrc',
    'main',
    'parse_imerg_netcdf_to_grid',
    'query_cmr_granules',
    'write_batch_in_place',
    'write_batch_to_zarr',
]


def _positive_int(value: str) -> int:
    """Argparse type validator requiring an integer >= 1."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(
            f'must be a positive integer (>= 1), got {parsed}'
        )
    return parsed


def _normalize_utc_date(value: str | pd.Timestamp) -> pd.Timestamp:
    """Parse a date-like value into a tz-naive UTC midnight Timestamp."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f'Invalid date value: {value!r}')
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts.normalize()


def _date_token_regex(date_str: str) -> re.Pattern[str]:
    """Build a regex matching a delimited YYYYMMDD date token in filenames."""
    return re.compile(rf'(?:^|[._-]){re.escape(date_str)}(?:-S\d{{6}}|[._-])')


def _safe_cache_dest_path(cache_dir: str | Path, target_url: str) -> Path:
    """Resolve a sanitized filename from ``target_url`` inside ``cache_dir``."""
    filename = Path(urllib.parse.urlparse(target_url).path).name
    if not filename or filename in {'.', '..'}:
        raise ValueError(
            f'Cannot determine safe filename from URL: {target_url!r}'
        )
    cache_root = Path(cache_dir).resolve()
    dest_path = (cache_root / filename).resolve()
    if not dest_path.is_relative_to(cache_root):
        raise ValueError(
            f'Refusing to write cached file outside cache_dir: {dest_path}'
        )
    return dest_path


class GESDISCImergSource:
    """Fetch NASA GPM IMERG V07 Daily NetCDF-4 files from NASA GES DISC.

    Uses per-thread ``EarthdataSession`` instances so concurrent extraction
    workers never share a single ``requests.Session``.
    """

    def __init__(  # noqa: PLR0913, PLR0917 - flat explicit config kwargs
        self,
        cache_dir: str,
        base_url: str = DEFAULT_GESDISC_URL,
        username: str | None = None,
        password: str | None = None,
        token: str | None = None,
        netrc_path: str | None = None,
        *,
        cleanup_cache: bool = False,
        force_download: bool = False,
    ):
        """Initialize GES DISC source configuration."""
        self.cache_dir = cache_dir
        self.base_url = base_url.rstrip('/')
        self.cleanup_cache = cleanup_cache
        self.force_download = force_download
        self._username = username
        self._password = password
        self._token = token
        self._netrc_path = netrc_path
        self._thread_local = threading.local()
        self._sessions_lock = threading.Lock()
        self._sessions: list[EarthdataSession] = []

        tail = self.base_url.rsplit('/', 1)[-1]
        if '.' in tail:
            short_part, ver_part = tail.split('.', 1)
            self.collection_short_name = short_part or IMERG_DAILY_SHORT_NAME
            self.version: str | None = ver_part
        else:
            self.collection_short_name = tail or IMERG_DAILY_SHORT_NAME
            self.version = None

    def _get_session(self) -> EarthdataSession:
        """Return a thread-local ``EarthdataSession``, creating if needed."""
        session: EarthdataSession | None = getattr(
            self._thread_local, 'session', None
        )
        if session is None:
            session = EarthdataSession(
                username=self._username,
                password=self._password,
                token=self._token,
                netrc_path=self._netrc_path,
            )
            self._thread_local.session = session
            with self._sessions_lock:
                self._sessions.append(session)
        return session

    @property
    def session(self) -> EarthdataSession:
        """Return the current thread's ``EarthdataSession``."""
        return self._get_session()

    def close(self) -> None:
        """Close all thread-local ``EarthdataSession`` instances."""
        with self._sessions_lock:
            sessions = list(self._sessions)
            self._sessions.clear()
        for sess in sessions:
            sess.close()
        if hasattr(self._thread_local, 'session'):
            delattr(self._thread_local, 'session')

    def __enter__(self) -> Self:
        """Enter context manager."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close all sessions on context manager exit."""
        del args
        self.close()

    def _query_daily_granule_urls(self, date: pd.Timestamp) -> list[str]:
        """Query NASA CMR for daily NetCDF-4 granule URLs on ``date``."""
        session = self._get_session()
        if self.version is not None:
            cmr_urls = query_cmr_granules(
                self.collection_short_name,
                date,
                version=self.version,
                session=session,
            )
        else:
            cmr_urls = query_cmr_granules(
                self.collection_short_name,
                date,
                session=session,
            )
        return [u for u in cmr_urls if u.endswith(('.nc4', '.nc'))]

    def _resolve_daily_granule_url(self, date: pd.Timestamp) -> str:
        """Discover the exact daily NetCDF-4 URL for ``date`` via NASA CMR."""
        nc_urls = self._query_daily_granule_urls(date)
        if not nc_urls:
            raise FileNotFoundError(
                'No published IMERG V07 daily NetCDF-4 granule found in NASA '
                f'CMR for {date.strftime("%Y-%m-%d")} '
                f'(collection={self.collection_short_name}, '
                f'version={self.version}).'
            )
        if len(nc_urls) > 1:
            raise ValueError(
                'Multiple daily IMERG NetCDF-4 granules returned by NASA CMR '
                f'for {date.strftime("%Y-%m-%d")}: {nc_urls}'
            )
        return nc_urls[0]

    def find_latest_published_date(
        self,
        reference_date: pd.Timestamp,
        max_lag_days: int = MAX_PUBLICATION_LAG_DAYS,
    ) -> pd.Timestamp:
        """Find the latest published daily IMERG granule within lag window."""
        ref_day = _normalize_utc_date(reference_date)
        for offset in range(max_lag_days + 1):
            candidate = ref_day - pd.Timedelta(days=offset)
            nc_urls = self._query_daily_granule_urls(candidate)
            if len(nc_urls) > 1:
                raise ValueError(
                    'Multiple daily IMERG NetCDF-4 granules returned by NASA '
                    f'CMR for {candidate.strftime("%Y-%m-%d")}: {nc_urls}'
                )
            if len(nc_urls) == 1:
                return candidate
        earliest = (ref_day - pd.Timedelta(days=max_lag_days)).strftime(
            '%Y-%m-%d'
        )
        raise FileNotFoundError(
            'No published IMERG V07 daily NetCDF-4 granule found in NASA CMR '
            f'between {earliest} and {ref_day.strftime("%Y-%m-%d")} '
            f'(max allowed lag: {max_lag_days} days; '
            f'collection={self.collection_short_name}, '
            f'version={self.version}).'
        )

    def extract_date(self, date: pd.Timestamp) -> np.ndarray:
        """Download and parse the daily IMERG NetCDF-4 file for ``date``."""
        date_str = date.strftime('%Y%m%d')
        token_re = _date_token_regex(date_str)
        cache_path = Path(self.cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)

        cached_matches = [
            p
            for p in sorted(cache_path.iterdir())
            if p.name.endswith(('.nc4', '.nc')) and token_re.search(p.name)
        ]
        if self.force_download:
            for stale_path in cached_matches:
                stale_path.unlink(missing_ok=True)
            cached_matches = []
        if len(cached_matches) > 1:
            raise ValueError(
                'Multiple conflicting cached IMERG files found for '
                f'{date.strftime("%Y-%m-%d")}: '
                f'{[str(p) for p in cached_matches]}'
            )
        if len(cached_matches) == 1:
            nc_path = str(cached_matches[0])
        else:
            target_url = self._resolve_daily_granule_url(date)
            dest_path = _safe_cache_dest_path(cache_path, target_url)
            nc_path = download_daily_imerg(
                target_url,
                str(dest_path),
                session=self._get_session(),
                force_download=self.force_download,
            )

        grid = parse_imerg_netcdf_to_grid(nc_path, expected_date=date)
        if self.cleanup_cache:
            Path(nc_path).unlink(missing_ok=True)
        return grid


class LocalImergSource:
    """Ingest daily IMERG grids from local NetCDF-4 or 48 half-hourly HDF5s."""

    def __init__(
        self,
        local_dir: str,
        local_format: str = 'nc4',
        granule_workers: int = 8,
    ):
        """Validate local directory and file format."""
        if local_format not in ('nc4', 'h5'):
            raise ValueError(
                f"Invalid local_format={local_format!r}. Must be 'nc4' or 'h5'."
            )
        if not Path(local_dir).is_dir():
            raise FileNotFoundError(
                f'Local IMERG directory does not exist: {local_dir}'
            )
        self.local_dir = local_dir
        self.local_format = local_format
        self.granule_workers = granule_workers

    def _candidate_dirs(self, date: pd.Timestamp) -> list[Path]:
        """Return candidate directories to search for ``date``."""
        root = Path(self.local_dir)
        month_str = date.strftime('%Y%m')
        year_str = date.strftime('%Y')
        mm_str = date.strftime('%m')
        candidates = [
            root,
            root / month_str,
            root / year_str / mm_str,
            root / year_str,
        ]
        seen: list[Path] = []
        for candidate in candidates:
            if candidate.is_dir() and candidate not in seen:
                seen.append(candidate)
        return seen

    def _has_date(self, date: pd.Timestamp) -> bool:
        """Return True if local files for ``date`` exist in ``local_dir``."""
        date_str = date.strftime('%Y%m%d')
        token_re = _date_token_regex(date_str)
        candidate_dirs = self._candidate_dirs(date)
        if self.local_format == 'nc4':
            return any(
                p.name.endswith(('.nc4', '.nc')) and token_re.search(p.name)
                for d in candidate_dirs
                for p in sorted(d.iterdir())
            )
        expected_h5_count = len(EXPECTED_HHR_START_TOKENS)
        for d in candidate_dirs:
            h5_matches = [
                p
                for p in sorted(d.iterdir())
                if p.name.endswith(('.RT-H5', '.HDF5', '.h5'))
                and token_re.search(p.name)
            ]
            if len(h5_matches) == expected_h5_count:
                return True
        return False

    def find_latest_published_date(
        self,
        reference_date: pd.Timestamp,
        max_lag_days: int = MAX_PUBLICATION_LAG_DAYS,
    ) -> pd.Timestamp:
        """Find the most recent local IMERG date within ``max_lag_days``."""
        ref_day = _normalize_utc_date(reference_date)
        for offset in range(max_lag_days + 1):
            candidate = ref_day - pd.Timedelta(days=offset)
            if self._has_date(candidate):
                return candidate
        earliest = (ref_day - pd.Timedelta(days=max_lag_days)).strftime(
            '%Y-%m-%d'
        )
        raise FileNotFoundError(
            f'No local IMERG ({self.local_format}) data found in '
            f'{self.local_dir} between {earliest} and '
            f'{ref_day.strftime("%Y-%m-%d")} '
            f'(max allowed lag: {max_lag_days} days).'
        )

    def extract_date(self, date: pd.Timestamp) -> np.ndarray:
        """Extract the daily IMERG grid for ``date`` in ``local_format``."""
        date_str = date.strftime('%Y%m%d')
        token_re = _date_token_regex(date_str)
        candidate_dirs = self._candidate_dirs(date)

        if self.local_format == 'nc4':
            nc_files = [
                p
                for d in candidate_dirs
                for p in sorted(d.iterdir())
                if p.name.endswith(('.nc4', '.nc')) and token_re.search(p.name)
            ]
            if not nc_files:
                raise FileNotFoundError(
                    'No local IMERG NetCDF-4 file found for '
                    f'{date.strftime("%Y-%m-%d")} in {self.local_dir}.'
                )
            if len(nc_files) > 1:
                raise ValueError(
                    'Multiple conflicting local IMERG NetCDF-4 files found for '
                    f'{date.strftime("%Y-%m-%d")} in {self.local_dir}: '
                    f'{[str(p) for p in nc_files]}'
                )
            return parse_imerg_netcdf_to_grid(nc_files[0], expected_date=date)

        h5_files: list[Path] = []
        for d in candidate_dirs:
            h5_files = [
                p
                for p in sorted(d.iterdir())
                if p.name.endswith(('.RT-H5', '.HDF5', '.h5'))
                and token_re.search(p.name)
            ]
            if h5_files:
                break

        return accumulate_imerg_h5_day(
            h5_files,
            expected_tokens=EXPECTED_HHR_START_TOKENS,
            granule_workers=self.granule_workers,
        )


def build_batch_dataset(
    batch_dates: Sequence[pd.Timestamp],
    batch_grids: Sequence[np.ndarray],
) -> xr.Dataset:
    """Assemble a batch of daily IMERG grids into the canonical Zarr schema."""
    return xr.Dataset(
        data_vars={
            IMERG_VARIABLE: (
                ['time', 'latitude', 'longitude'],
                np.stack(batch_grids, axis=0).astype(np.float32),
            ),
        },
        coords={
            'time': list(batch_dates),
            'latitude': IMERG_LATS,
            'longitude': IMERG_LONS,
        },
        attrs=dict(IMERG_ATTRS),
    )


def write_batch_to_zarr(
    ds_batch: xr.Dataset,
    target_zarr_url: str,
    project: str | None = None,
    *,
    is_initial_write: bool = False,
    consolidated: bool = True,
) -> None:
    """Write or append a batch of dates to the target Zarr store."""
    storage.write_dataset_batch_to_zarr(
        ds_batch,
        target_zarr_url,
        project=project,
        is_initial_write=is_initial_write,
        consolidated=consolidated,
        time_chunk_size=1,
    )


def write_batch_in_place(
    ds_batch: xr.Dataset,
    target_zarr_url: str,
    project: str | None = None,
    date_to_idx: dict[str, int] | None = None,
) -> None:
    """Write a batch of dates directly in-place into existing Zarr slices."""
    storage.write_dataset_batch_in_place(
        ds_batch,
        target_zarr_url,
        project=project,
        date_to_idx=date_to_idx,
    )


def _extract_date_chunk(
    source: LocalImergSource | GESDISCImergSource,
    chunk_dates: pd.DatetimeIndex,
    *,
    num_workers: int,
) -> list[tuple[pd.Timestamp, np.ndarray]]:
    """Extract a batch of daily IMERG grids sequentially or in parallel."""
    if num_workers > 1 and len(chunk_dates) > 1:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(chunk_dates), num_workers)
        ) as executor:
            futures = {
                executor.submit(source.extract_date, dt): dt
                for dt in chunk_dates
            }
            results_map: dict[pd.Timestamp, np.ndarray] = {}
            for future in concurrent.futures.as_completed(futures):
                dt_item = futures[future]
                results_map[dt_item] = future.result()
            return [(dt, results_map[dt]) for dt in chunk_dates]
    return [(dt, source.extract_date(dt)) for dt in chunk_dates]


def _plan_imerg_write_dates(  # noqa: PLR0913 - flat helper kwargs
    mapper: FSMap | str | Path,
    requested_dates: pd.DatetimeIndex,
    *,
    full_target_url: str,
    store_exists: bool,
    has_consolidated: bool,
    in_place: bool,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, dict[str, int]]:
    """Split ``requested_dates`` into ``(in_place, append, date_to_idx)``."""
    if in_place:
        if not store_exists:
            raise ValueError(
                f'Cannot run --in-place: target store {full_target_url} '
                'does not exist.'
            )
        time_pd = storage.decode_zarr_time_index(mapper)
        date_to_idx = {t.strftime('%Y-%m-%d'): i for i, t in enumerate(time_pd)}
        return requested_dates, pd.DatetimeIndex([]), date_to_idx
    if store_exists:
        append_dates, date_to_idx = storage.plan_archive_resume(
            mapper,
            requested_dates,
            has_consolidated=has_consolidated,
        )
        return pd.DatetimeIndex([]), append_dates, date_to_idx
    return pd.DatetimeIndex([]), requested_dates, {}


def _write_imerg_batches(  # noqa: PLR0913 - flat helper kwargs
    source: LocalImergSource | GESDISCImergSource,
    *,
    in_place_dates: pd.DatetimeIndex,
    append_dates: pd.DatetimeIndex,
    date_to_idx: dict[str, int],
    full_target_url: str,
    project: str | None,
    batch_size: int,
    num_workers: int,
    is_first_write: bool,
) -> None:
    """Extract and write IMERG in-place and append batches to Zarr."""
    for i in tqdm.trange(
        0,
        len(in_place_dates),
        batch_size,
        desc='IMERG In-Place Update',
        disable=len(in_place_dates) == 0,
    ):
        chunk = in_place_dates[i : i + batch_size]
        extracted = _extract_date_chunk(source, chunk, num_workers=num_workers)
        ds_batch = build_batch_dataset(
            [dt for dt, _ in extracted], [grid for _, grid in extracted]
        )
        write_batch_in_place(
            ds_batch, full_target_url, project=project, date_to_idx=date_to_idx
        )

    for i in tqdm.trange(
        0,
        len(append_dates),
        batch_size,
        desc='Processing IMERG Batches',
        disable=len(append_dates) == 0,
    ):
        chunk = append_dates[i : i + batch_size]
        extracted = _extract_date_chunk(source, chunk, num_workers=num_workers)
        ds_batch = build_batch_dataset(
            [dt for dt, _ in extracted], [grid for _, grid in extracted]
        )
        write_batch_to_zarr(
            ds_batch,
            full_target_url,
            project=project,
            is_initial_write=is_first_write,
            consolidated=True,
        )
        is_first_write = False


def _parse_and_validate_imerg_dates(
    *,
    start_date: str,
    end_date: str | None,
    reference_date: str | pd.Timestamp | None,
) -> tuple[pd.Timestamp, pd.Timestamp | None, pd.Timestamp]:
    """Parse and validate IMERG date arguments before touching any store."""
    start_ts = _normalize_utc_date(start_date)
    end_ts = _normalize_utc_date(end_date) if end_date is not None else None
    if end_ts is not None and end_ts < start_ts:
        raise ValueError(
            f'end_date ({end_date}) must be >= start_date ({start_date}).'
        )
    reference_ts = (
        _normalize_utc_date(reference_date)
        if reference_date is not None
        else pd.Timestamp(
            datetime.datetime.now(datetime.UTC).date()
            - datetime.timedelta(days=1)
        ).normalize()
    )
    return start_ts, end_ts, reference_ts


def build_imerg_archive(  # noqa: PLR0913 - flat explicit public API kwargs
    target_zarr: str,
    *,
    start_date: str = DEFAULT_START_DATE,
    end_date: str | None = None,
    source_type: str = 'gesdisc',
    local_format: str = 'nc4',
    project: str | None = None,
    gesdisc_url: str = DEFAULT_GESDISC_URL,
    batch_size: int = 30,
    num_workers: int = 4,
    granule_workers: int = 8,
    cache_dir: str | None = None,
    cleanup_cache: bool = False,
    overwrite: bool = False,
    in_place: bool = False,
    extend_archive: bool = False,
    local_dir: str | None = None,
    earthdata_username: str | None = None,
    earthdata_password: str | None = None,
    earthdata_token: str | None = None,
    netrc_path: str | None = None,
    reference_date: str | pd.Timestamp | None = None,
) -> None:
    """Build or update the unified IMERG daily native-resolution Zarr store."""
    if source_type not in ('gesdisc', 'local'):
        raise ValueError(
            f"Invalid source_type={source_type!r}. Must be 'gesdisc' or "
            "'local'."
        )
    if local_dir is not None:
        source_type = 'local'
    if source_type == 'local' and not local_dir:
        raise ValueError('--local-dir must be provided when --source=local.')
    if extend_archive and overwrite:
        raise ValueError(
            '--extend-archive and --overwrite cannot be used together.'
        )

    start_ts, end_ts, reference_ts = _parse_and_validate_imerg_dates(
        start_date=start_date,
        end_date=end_date,
        reference_date=reference_date,
    )

    full_target_url, _, store_exists, has_consolidated, mapper = (
        storage.inspect_zarr_store(
            target_zarr, project=project, overwrite=overwrite
        )
    )
    if extend_archive and not store_exists:
        raise FileNotFoundError(
            f'Cannot run --extend-archive: target store {full_target_url} '
            'does not exist.'
        )

    with contextlib.ExitStack() as stack:
        effective_cache_dir = stack.enter_context(
            storage.managed_cache_dir(
                cache_dir, cleanup_cache, prefix='imerg_cache_'
            )
        )
        if source_type == 'local':
            logger.info(
                'Using local directory archive from %s (format=%s)',
                local_dir,
                local_format,
            )
            source: LocalImergSource | GESDISCImergSource = LocalImergSource(
                local_dir=str(local_dir),
                local_format=local_format,
                granule_workers=granule_workers,
            )
        else:
            logger.info('Using NASA GES DISC public daily NetCDF archive')
            source = stack.enter_context(
                GESDISCImergSource(
                    cache_dir=effective_cache_dir,
                    base_url=gesdisc_url,
                    username=earthdata_username,
                    password=earthdata_password,
                    token=earthdata_token,
                    netrc_path=netrc_path,
                    cleanup_cache=cleanup_cache,
                    force_download=(extend_archive or in_place or store_exists),
                )
            )

        if end_ts is None:
            end_ts = source.find_latest_published_date(
                reference_ts, max_lag_days=MAX_PUBLICATION_LAG_DAYS
            )
            logger.info(
                'Resolved latest published IMERG date: %s',
                end_ts.strftime('%Y-%m-%d'),
            )

        resolved_start = start_ts.strftime('%Y-%m-%d')
        resolved_end = end_ts.strftime('%Y-%m-%d')
        if end_ts < start_ts:
            raise ValueError(
                f'end_date ({resolved_end}) must be >= start_date '
                f'({resolved_start}).'
            )

        requested_dates = pd.date_range(start_ts, end_ts, freq='1D')
        in_place_dates, append_dates, date_to_idx = _plan_imerg_write_dates(
            mapper,
            requested_dates,
            full_target_url=full_target_url,
            store_exists=store_exists,
            has_consolidated=has_consolidated,
            in_place=in_place,
        )
        if len(in_place_dates) == 0 and len(append_dates) == 0:
            logger.info(
                'Store already contains all valid dates up to %s. '
                'Nothing to do!',
                resolved_end,
            )
            return

        _write_imerg_batches(
            source,
            in_place_dates=in_place_dates,
            append_dates=append_dates,
            date_to_idx=date_to_idx,
            full_target_url=full_target_url,
            project=project,
            batch_size=batch_size,
            num_workers=num_workers,
            is_first_write=not store_exists,
        )
        logger.info(
            'IMERG archive build complete for %s to %s!',
            resolved_start,
            resolved_end,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the IMERG archive builder."""
    parser = argparse.ArgumentParser(
        prog='build-imerg-archive',
        description=(
            'Build the unified IMERG daily surface precipitation archive.'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--target-zarr',
        '--target_zarr',
        dest='target_zarr',
        type=str,
        required=True,
        help='Destination Zarr store (local path or explicit gs:// URI).',
    )
    parser.add_argument(
        '--start-date',
        '--start_date',
        dest='start_date',
        type=str,
        default=DEFAULT_START_DATE,
        help=(
            'First date to ingest (YYYY-MM-DD; IMERG V07 Early archive starts '
            '1998-01-01).'
        ),
    )
    parser.add_argument(
        '--end-date',
        '--end_date',
        dest='end_date',
        type=str,
        default=None,
        help=(
            'Last date to ingest (YYYY-MM-DD, default latest published within '
            '7 days of yesterday UTC).'
        ),
    )
    parser.add_argument(
        '--source',
        type=str,
        default='gesdisc',
        choices=['gesdisc', 'local'],
        help="Upstream source type: 'gesdisc' (NASA GES DISC) or 'local'.",
    )
    parser.add_argument(
        '--local-format',
        '--local_format',
        dest='local_format',
        type=str,
        default='nc4',
        choices=['nc4', 'h5'],
        help="Local file format when --source=local ('nc4' or 'h5').",
    )
    parser.add_argument(
        '--gcp-project',
        '--gcp_project',
        '--project',
        dest='project',
        type=str,
        default=None,
        help='Optional GCP project used for billing/auth of gs:// requests.',
    )
    parser.add_argument(
        '--gesdisc-url',
        '--gesdisc_url',
        dest='gesdisc_url',
        type=str,
        default=DEFAULT_GESDISC_URL,
        help='Base URL for NASA GES DISC IMERG V07 daily archive.',
    )
    parser.add_argument(
        '--batch-size',
        '--batch_size',
        dest='batch_size',
        type=_positive_int,
        default=30,
        help='Number of daily slices accumulated before each Zarr write.',
    )
    parser.add_argument(
        '--num-workers',
        '--num_workers',
        dest='num_workers',
        type=_positive_int,
        default=4,
        help='Number of concurrent date download/extraction workers.',
    )
    parser.add_argument(
        '--granule-workers',
        '--granule_workers',
        dest='granule_workers',
        type=_positive_int,
        default=8,
        help='Number of concurrent HDF5 granule workers per date (local mode).',
    )
    parser.add_argument(
        '--cache-dir',
        '--cache_dir',
        '--local-cache',
        '--local_cache',
        dest='cache_dir',
        type=str,
        default=None,
        help='Local directory used to stage downloaded NASA GES DISC files.',
    )
    parser.add_argument(
        '--cleanup-cache',
        '--cleanup_cache',
        dest='cleanup_cache',
        action='store_true',
        help='Delete downloaded NetCDF files after processing and on exit.',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Delete and rebuild the target store instead of resuming it.',
    )
    parser.add_argument(
        '--in-place',
        '--in_place',
        dest='in_place',
        action='store_true',
        help='Rewrite dates that already exist in the target store in place.',
    )
    parser.add_argument(
        '--extend-archive',
        '--extend_archive',
        dest='extend_archive',
        action='store_true',
        help=(
            'Extend an existing archive in place without reusing pre-cached '
            'files; fails if the target store does not already exist.'
        ),
    )
    parser.add_argument(
        '--local-dir',
        '--local_dir',
        dest='local_dir',
        type=str,
        default=None,
        help='Local directory containing pre-downloaded NetCDF-4 or HDF5 data.',
    )
    parser.add_argument(
        '--earthdata-username',
        '--earthdata_username',
        dest='earthdata_username',
        type=str,
        default=None,
        help=(
            'NASA Earthdata Login username. Supply the password or bearer '
            'token via EARTHDATA_PASSWORD / EARTHDATA_TOKEN environment '
            'variables or ~/.netrc (--netrc-path).'
        ),
    )
    parser.add_argument(
        '--netrc-path',
        '--netrc_path',
        dest='netrc_path',
        type=str,
        default=None,
        help='Custom path to a .netrc file containing Earthdata credentials.',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``build-imerg-archive``."""
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s'
    )
    args = build_arg_parser().parse_args(argv)
    try:
        build_imerg_archive(
            target_zarr=args.target_zarr,
            start_date=args.start_date,
            end_date=args.end_date,
            source_type=args.source,
            local_format=args.local_format,
            project=args.project,
            gesdisc_url=args.gesdisc_url,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            granule_workers=args.granule_workers,
            cache_dir=args.cache_dir,
            cleanup_cache=args.cleanup_cache,
            overwrite=args.overwrite,
            in_place=args.in_place,
            extend_archive=args.extend_archive,
            local_dir=args.local_dir,
            earthdata_username=args.earthdata_username,
            netrc_path=args.netrc_path,
        )
    except (ValueError, FileNotFoundError, OSError) as err:
        sys.stderr.write(f'Error: {err}\n')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
