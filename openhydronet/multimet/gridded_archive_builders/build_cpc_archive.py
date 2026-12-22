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

"""ETL pipeline to build the unified OpenHydroNet daily CPC surface archive.

Ingests NOAA CPC Global Unified Daily Precipitation from the NOAA Physical
Sciences Laboratory (PSL) yearly NetCDF archives published at
``https://downloads.psl.noaa.gov/Datasets/cpc_global_precip/precip.{year}.nc``.

Standardizes spatial dimensions to the Caravan MultiMet specification:

- Dimensions: ``(time, latitude, longitude)``
- Latitude: 360 points from -89.75 to 89.75 (0.5 deg resolution, ascending)
- Longitude: 720 points from -179.75 to 179.75 (0.5 deg, shifted from
  ``[0, 360)``)
- Variable: ``cpc_precipitation`` (float32, mm/day, NaN over missing values)
"""

from __future__ import annotations

import argparse
import datetime
import functools
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import tqdm

from openhydronet.multimet.utils import storage
from openhydronet.multimet.utils.cpc import (
    CPC_LATS,
    CPC_LONS,
    CPC_VARIABLE,
    EXPECTED_PSL_LATS,
    EXPECTED_PSL_LONS,
    NOAA_PSL_URL_TEMPLATE,
    ensure_psl_cpc_netcdf,
    is_cached_cpc_netcdf_usable,
    process_cpc_netcdf_to_dataset,
)
from openhydronet.multimet.utils.http import check_http_url_exists

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import xarray as xr
    from fsspec.mapping import FSMap

logger = logging.getLogger(__name__)

# NOAA PSL publishes CPC Global Unified Precipitation from 1979 onwards.
DEFAULT_START_YEAR = 1979

# Maximum allowed upstream publication lag (in days) when extending to present
# without an explicit --end-date.
MAX_PUBLICATION_LAG_DAYS = 7

_USER_AGENT_HEADERS = {'User-Agent': 'OpenHydroNet/2.0 (Google Research)'}

__all__ = [
    'CPC_LATS',
    'CPC_LONS',
    'CPC_VARIABLE',
    'DEFAULT_START_YEAR',
    'EXPECTED_PSL_LATS',
    'EXPECTED_PSL_LONS',
    'MAX_PUBLICATION_LAG_DAYS',
    'NOAA_PSL_URL_TEMPLATE',
    'build_arg_parser',
    'build_cpc_archive',
    'ensure_psl_cpc_netcdf',
    'is_cached_cpc_netcdf_usable',
    'main',
    'process_cpc_netcdf_to_dataset',
    'write_batch_to_zarr',
]


def _default_num_workers() -> int:
    """Return a bounded default worker count to cap memory prefetch."""
    return min(8, os.cpu_count() or 1)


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


def write_batch_to_zarr(
    ds_batch: xr.Dataset,
    target_zarr_url: str,
    project: str | None = None,
    *,
    is_initial_write: bool = False,
    consolidated: bool = True,
) -> None:
    """Write or append a batch of dates to the target Zarr store."""
    chunk_days = min(30, len(ds_batch['time']))
    storage.write_dataset_batch_to_zarr(
        ds_batch,
        target_zarr_url,
        project=project,
        is_initial_write=is_initial_write,
        consolidated=consolidated,
        time_chunk_size=chunk_days,
    )


def _compute_required_cache_end(  # noqa: PLR0913 - flat explicit kwargs
    year: int,
    *,
    y_start: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
    reference_date: pd.Timestamp,
    max_lag_days: int,
    store_exists: bool,
) -> pd.Timestamp | None:
    """Determine the minimum valid end date required to reuse a cached file."""
    if end_date is not None and end_date.year == year:
        return end_date
    if (
        store_exists
        and year < reference_date.year
        and (end_date is None or end_date.year > year)
    ):
        year_end = pd.Timestamp(f'{year}-12-31')
        if (
            end_date is None
            and year == reference_date.year - 1
            and 0 <= int((reference_date - year_end).days) <= max_lag_days
        ):
            return reference_date
        return year_end
    if year >= reference_date.year and end_date is None:
        return reference_date
    if store_exists and y_start is not None:
        return y_start
    return None


def _extract_single_year_task(  # noqa: PLR0913 - multiprocessing worker kwargs
    year: int,
    *,
    cache_dir: str,
    url_template: str,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
    cleanup_cache: bool,
    year_starts: dict[int, pd.Timestamp],
    reference_date: pd.Timestamp,
    max_lag_days: int,
    force_download: bool,
    store_exists: bool,
) -> tuple[int, xr.Dataset | None]:
    """Worker function to download and transform a single year of CPC data."""
    t0 = time.time()
    logger.info(
        'Worker [%d] downloading CPC PSL NetCDF for year %d...',
        os.getpid(),
        year,
    )
    y_start = year_starts.get(year, start_date)
    required_cache_end = _compute_required_cache_end(
        year,
        y_start=y_start,
        end_date=end_date,
        reference_date=reference_date,
        max_lag_days=max_lag_days,
        store_exists=store_exists,
    )

    local_candidate = Path(cache_dir) / f'precip.{year}.nc'
    existed_before = local_candidate.exists()
    nc_path = ensure_psl_cpc_netcdf(
        year,
        cache_dir=cache_dir,
        url_template=url_template,
        force_download=force_download,
        required_end_date=required_cache_end,
    )

    year_end = pd.Timestamp(f'{year}-12-31')
    can_trim_tail = year == reference_date.year or (
        end_date is None
        and year == reference_date.year - 1
        and 0 <= int((reference_date - year_end).days) <= max_lag_days
    )
    ds_year = process_cpc_netcdf_to_dataset(
        nc_path,
        target_start_date=y_start,
        target_end_date=end_date,
        expected_year=year,
        trim_trailing_unpublished=can_trim_tail,
        reference_date=reference_date,
        max_lag_days=max_lag_days,
    )

    if cleanup_cache and not existed_before:
        storage.remove_created_cache_files(
            {Path(nc_path)}, None, created_cache_dir=False
        )
        logger.info('Cleaned up newly downloaded cached file: %s', nc_path)

    logger.info(
        'Worker [%d] finished year %d in %.2fs',
        os.getpid(),
        year,
        time.time() - t0,
    )
    return year, ds_year


def _is_in_rollover_window(
    year: int,
    *,
    t_end_filter: pd.Timestamp | None,
    ref_ts: pd.Timestamp,
    max_lag_days: int,
) -> bool:
    """Return True if ``year`` is within the early-January rollover window."""
    prev_dec31 = pd.Timestamp(f'{year - 1}-12-31')
    return (
        t_end_filter is None
        and year == ref_ts.year
        and 0 <= int((ref_ts - prev_dec31).days) <= max_lag_days
    )


def _prune_unpublished_rollover_year(  # noqa: PLR0913 - flat helper kwargs
    years: list[int],
    *,
    effective_cache_dir: str,
    source_url_template: str,
    extend_archive: bool,
    last_written_date: pd.Timestamp | None,
    t_end_filter: pd.Timestamp | None,
    ref_ts: pd.Timestamp,
    max_lag_days: int,
) -> list[int]:
    """Drop the trailing rollover year when NOAA PSL has not published it."""
    if not (
        years
        and _is_in_rollover_window(
            years[-1],
            t_end_filter=t_end_filter,
            ref_ts=ref_ts,
            max_lag_days=max_lag_days,
        )
        and (len(years) > 1 or last_written_date is not None)
    ):
        return years

    rollover_year = years[-1]
    local_rollover = Path(effective_cache_dir) / f'precip.{rollover_year}.nc'
    has_local_rollover = not extend_archive and is_cached_cpc_netcdf_usable(
        local_rollover
    )
    if has_local_rollover:
        return years

    rollover_url = source_url_template.format(year=rollover_year)
    if not check_http_url_exists(
        rollover_url,
        headers=_USER_AGENT_HEADERS,
        resource_label=f'NOAA PSL CPC NetCDF for year {rollover_year}',
    ):
        logger.info(
            'NOAA PSL file for new year %d is not published yet (within '
            '%d-day rollover window of %s).',
            rollover_year,
            max_lag_days,
            ref_ts.strftime('%Y-%m-%d'),
        )
        return years[:-1]
    return years


def _resolve_year_bounds(
    *,
    start_year: int,
    end_year: int | None,
    start_date: str | None,
    end_date: str | None,
    ref_ts: pd.Timestamp,
) -> tuple[int, int, pd.Timestamp | None, pd.Timestamp | None]:
    """Validate and clamp start/end year and optional date bounds."""
    resolved_end_year = int(ref_ts.year) if end_year is None else end_year
    if resolved_end_year < start_year:
        raise ValueError(
            f'end_year ({resolved_end_year}) must be >= '
            f'start_year ({start_year}).'
        )

    t_start = _normalize_utc_date(start_date) if start_date else None
    t_end = _normalize_utc_date(end_date) if end_date else None
    if t_start is not None and t_end is not None and t_end < t_start:
        raise ValueError(
            f'end_date ({end_date}) must be >= start_date ({start_date}).'
        )

    if t_start is not None:
        start_year = max(start_year, t_start.year)
    if t_end is not None:
        resolved_end_year = min(resolved_end_year, t_end.year)
    if resolved_end_year < start_year:
        raise ValueError(
            f'Clamped end_year ({resolved_end_year}) is earlier than '
            f'start_year ({start_year}) after applying date filters.'
        )
    return start_year, resolved_end_year, t_start, t_end


def _iter_cpc_years(
    years: list[int],
    worker_fn: functools.partial[tuple[int, xr.Dataset | None]],
    *,
    resolved_workers: int,
) -> Iterator[tuple[int, xr.Dataset | None]]:
    """Yield per-year CPC extraction results sequentially or via a pool."""
    if resolved_workers > 1 and len(years) > 1:
        mp_ctx = mp.get_context('spawn')
        with mp_ctx.Pool(processes=resolved_workers) as pool:
            iterator = pool.imap(worker_fn, years, chunksize=1)
            yield from tqdm.tqdm(
                iterator,
                total=len(years),
                desc=f'Processing CPC ({resolved_workers} workers)',
            )
        return
    for y in tqdm.tqdm(years, desc='Processing CPC (sequential)'):
        yield worker_fn(y)


def _write_cpc_year_result(  # noqa: PLR0913 - flat helper kwargs
    year: int,
    ds_year: xr.Dataset | None,
    *,
    years: list[int],
    full_target_url: str,
    project: str | None,
    is_first_write: bool,
    last_written_date: pd.Timestamp | None,
    t_end_filter: pd.Timestamp | None,
    ref_ts: pd.Timestamp,
    max_lag_days: int,
) -> tuple[int, bool, pd.Timestamp | None]:
    """Validate contiguity and write one extracted CPC year to Zarr."""
    if ds_year is None:
        if (
            year == years[-1]
            and last_written_date is not None
            and t_end_filter is None
            and int((ref_ts - last_written_date).days) <= max_lag_days
            and (
                year == last_written_date.year
                or _is_in_rollover_window(
                    year,
                    t_end_filter=t_end_filter,
                    ref_ts=ref_ts,
                    max_lag_days=max_lag_days,
                )
            )
        ):
            logger.info(
                'Year %d already up to date through %s.',
                year,
                last_written_date.strftime('%Y-%m-%d'),
            )
            return 0, is_first_write, last_written_date
        raise ValueError(
            f'No valid CPC data found for year {year} within requested date '
            'bounds.'
        )

    year_times = pd.DatetimeIndex(pd.to_datetime(ds_year['time'].to_numpy()))
    if last_written_date is not None:
        expected_next = last_written_date + pd.Timedelta(days=1)
        if pd.Timestamp(year_times[0]) != expected_next:
            raise ValueError(
                'Non-contiguous CPC archive dates between '
                f'{last_written_date.strftime("%Y-%m-%d")} and '
                f'{pd.Timestamp(year_times[0]).strftime("%Y-%m-%d")}.'
            )

    write_batch_to_zarr(
        ds_year,
        full_target_url,
        project=project,
        is_initial_write=is_first_write,
        consolidated=True,
    )
    return len(year_times), False, pd.Timestamp(year_times[-1])


def _plan_cpc_resume(  # noqa: PLR0913 - flat helper kwargs
    mapper: FSMap | str | Path,
    years: list[int],
    *,
    start_year: int,
    end_year: int,
    t_start_filter: pd.Timestamp | None,
    t_end_filter: pd.Timestamp | None,
    has_consolidated: bool,
) -> tuple[list[int], dict[int, pd.Timestamp], pd.Timestamp | None]:
    """Plan remaining years and start dates when resuming an existing store."""
    effective_start = t_start_filter or pd.Timestamp(f'{start_year}-01-01')
    effective_end = t_end_filter or pd.Timestamp(f'{end_year}-12-31')
    requested_dates = pd.date_range(effective_start, effective_end, freq='1D')
    append_dates, date_to_idx = storage.plan_archive_resume(
        mapper,
        requested_dates,
        has_consolidated=has_consolidated,
    )
    if len(append_dates) == 0:
        logger.info(
            'Store already contains all requested dates up to %s. Done!',
            effective_end.strftime('%Y-%m-%d'),
        )
        return [], {}, None

    last_written_date = pd.Timestamp(max(date_to_idx.keys()))
    resume_start = pd.Timestamp(append_dates[0])
    remaining_years = [y for y in years if y >= resume_start.year]
    if not remaining_years:
        logger.info('Store already contains all requested years. Done!')
        return [], {}, last_written_date
    return remaining_years, {resume_start.year: resume_start}, last_written_date


def build_cpc_archive(  # noqa: PLR0913 - flat explicit public API kwargs
    target_zarr: str,
    *,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    project: str | None = None,
    cache_dir: str | None = None,
    source_url_template: str = NOAA_PSL_URL_TEMPLATE,
    cleanup_cache: bool = False,
    overwrite: bool = False,
    extend_archive: bool = False,
    num_workers: int | None = None,
    reference_date: str | pd.Timestamp | None = None,
    max_lag_days: int = MAX_PUBLICATION_LAG_DAYS,
) -> None:
    """Execute the NOAA CPC daily gridded archive build."""
    if extend_archive and overwrite:
        raise ValueError(
            '--extend-archive and --overwrite cannot be used together.'
        )

    ref_ts = (
        _normalize_utc_date(reference_date)
        if reference_date is not None
        else pd.Timestamp(datetime.datetime.now(datetime.UTC).date())
    )
    start_year, end_year, t_start_filter, t_end_filter = _resolve_year_bounds(
        start_year=start_year,
        end_year=end_year,
        start_date=start_date,
        end_date=end_date,
        ref_ts=ref_ts,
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

    resolved_workers = (
        _default_num_workers()
        if num_workers is None or num_workers <= 0
        else num_workers
    )
    years = list(range(start_year, end_year + 1))
    logger.info(
        'Building CPC archive for %d years: %d to %d (Workers: %d)',
        len(years),
        start_year,
        end_year,
        resolved_workers,
    )
    logger.info('Target: %s', full_target_url)

    is_first_write = not store_exists
    year_starts: dict[int, pd.Timestamp] = {}
    last_written_date: pd.Timestamp | None = None
    if store_exists:
        years, year_starts, last_written_date = _plan_cpc_resume(
            mapper,
            years,
            start_year=start_year,
            end_year=end_year,
            t_start_filter=t_start_filter,
            t_end_filter=t_end_filter,
            has_consolidated=has_consolidated,
        )
        if not years:
            return
        is_first_write = False

    total_days_processed = 0
    t0_total = time.time()

    with storage.managed_cache_dir(
        cache_dir, cleanup_cache, prefix='cpc_cache_'
    ) as effective_cache_dir:
        years = _prune_unpublished_rollover_year(
            years,
            effective_cache_dir=effective_cache_dir,
            source_url_template=source_url_template,
            extend_archive=extend_archive,
            last_written_date=last_written_date,
            t_end_filter=t_end_filter,
            ref_ts=ref_ts,
            max_lag_days=max_lag_days,
        )
        if not years:
            if (
                last_written_date is not None
                and int((ref_ts - last_written_date).days) <= max_lag_days
            ):
                logger.info(
                    'Store already up to date through %s within %d-day '
                    'rollover window.',
                    last_written_date.strftime('%Y-%m-%d'),
                    max_lag_days,
                )
                return
            raise FileNotFoundError(
                f'NOAA PSL CPC NetCDF for year {ref_ts.year} is not published '
                f'and existing archive date {last_written_date} lags '
                f'{ref_ts.strftime("%Y-%m-%d")} by more than '
                f'{max_lag_days} days.'
            )

        worker_fn = functools.partial(
            _extract_single_year_task,
            cache_dir=effective_cache_dir,
            url_template=source_url_template,
            start_date=t_start_filter,
            end_date=t_end_filter,
            cleanup_cache=cleanup_cache,
            year_starts=year_starts,
            reference_date=ref_ts,
            max_lag_days=max_lag_days,
            force_download=extend_archive,
            store_exists=store_exists,
        )
        for y, ds_year in _iter_cpc_years(
            years, worker_fn, resolved_workers=resolved_workers
        ):
            written, is_first_write, last_written_date = _write_cpc_year_result(
                y,
                ds_year,
                years=years,
                full_target_url=full_target_url,
                project=project,
                is_first_write=is_first_write,
                last_written_date=last_written_date,
                t_end_filter=t_end_filter,
                ref_ts=ref_ts,
                max_lag_days=max_lag_days,
            )
            total_days_processed += written

        logger.info(
            'CPC Archive build complete! Processed %d total days across %d '
            'years in %.1fs.',
            total_days_processed,
            len(years),
            time.time() - t0_total,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the CPC archive builder."""
    parser = argparse.ArgumentParser(
        prog='build-cpc-archive',
        description='Build the unified CPC daily precipitation archive.',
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
        '--start-year',
        '--start_year',
        dest='start_year',
        type=int,
        default=DEFAULT_START_YEAR,
        help='First NOAA PSL yearly file to ingest (e.g. 1979).',
    )
    parser.add_argument(
        '--end-year',
        '--end_year',
        dest='end_year',
        type=int,
        default=None,
        help=(
            'Last NOAA PSL yearly file to ingest (inclusive; defaults to the '
            'current UTC calendar year at runtime).'
        ),
    )
    parser.add_argument(
        '--start-date',
        '--start_date',
        dest='start_date',
        type=str,
        default=None,
        help='Optional lower bound date filter within the year range.',
    )
    parser.add_argument(
        '--end-date',
        '--end_date',
        dest='end_date',
        type=str,
        default=None,
        help='Optional upper bound date filter within the year range.',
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
        '--cache-dir',
        '--cache_dir',
        dest='cache_dir',
        type=str,
        default=None,
        help='Local directory used to cache downloaded NOAA PSL NetCDF files.',
    )
    parser.add_argument(
        '--source-url-template',
        '--source_url_template',
        dest='source_url_template',
        type=str,
        default=NOAA_PSL_URL_TEMPLATE,
        help='Upstream NOAA PSL URL template containing {year}.',
    )
    parser.add_argument(
        '--cleanup-cache',
        '--cleanup_cache',
        dest='cleanup_cache',
        action='store_true',
        help='Delete newly downloaded NetCDF files once written.',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Delete and rebuild the target store instead of resuming it.',
    )
    parser.add_argument(
        '--extend-archive',
        '--extend_archive',
        dest='extend_archive',
        action='store_true',
        help=(
            'Extend an existing archive from its last date to the latest '
            'published data, ignoring any pre-cached files.'
        ),
    )
    parser.add_argument(
        '--num-workers',
        '--num_workers',
        dest='num_workers',
        type=_positive_int,
        default=_default_num_workers(),
        help='Number of parallel extraction worker processes.',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``build-cpc-archive``."""
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s'
    )
    args = build_arg_parser().parse_args(argv)
    try:
        build_cpc_archive(
            target_zarr=args.target_zarr,
            start_year=args.start_year,
            end_year=args.end_year,
            start_date=args.start_date,
            end_date=args.end_date,
            project=args.project,
            cache_dir=args.cache_dir,
            source_url_template=args.source_url_template,
            cleanup_cache=args.cleanup_cache,
            overwrite=args.overwrite,
            extend_archive=args.extend_archive,
            num_workers=args.num_workers,
        )
    except (ValueError, FileNotFoundError, OSError) as err:
        sys.stderr.write(f'Error: {err}\n')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
