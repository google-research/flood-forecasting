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
"""Shared CLI argument, preflight, and runner helpers for archive builders."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

from openhydronet.multimet.utils import storage

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Sequence

    from fsspec.mapping import FSMap


def preflight_zarr_store(
    target_zarr: str,
    *,
    project: str | None,
    overwrite: bool,
    extend_archive: bool,
) -> tuple[str, bool, bool, bool, FSMap | str]:
    """Validate mode flags, inspect the target Zarr store, and check exist."""
    if extend_archive and overwrite:
        raise ValueError(
            '--extend-archive and --overwrite cannot be used together.'
        )
    result = storage.inspect_zarr_store(
        target_zarr, project=project, overwrite=overwrite
    )
    full_target_url, _, store_exists, _, _ = result
    if extend_archive and not store_exists:
        raise FileNotFoundError(
            f'Cannot run --extend-archive: target store {full_target_url} '
            'does not exist.'
        )
    return result


def add_common_archive_args(  # noqa: PLR0913 - shared CLI flag builder
    parser: argparse.ArgumentParser,
    *,
    start_date_default: str | None,
    start_date_help: str,
    end_date_help: str,
    num_workers_default: int,
    num_workers_help: str,
    cache_dir_help: str,
    cleanup_cache_help: str,
    extend_archive_help: str,
    cache_dir_flags: tuple[str, ...] = ('--cache-dir', '--cache_dir'),
) -> None:
    """Register CLI flags shared by gridded archive builder commands."""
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
        default=start_date_default,
        help=start_date_help,
    )
    parser.add_argument(
        '--end-date',
        '--end_date',
        dest='end_date',
        type=str,
        default=None,
        help=end_date_help,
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
        *cache_dir_flags,
        dest='cache_dir',
        type=str,
        default=None,
        help=cache_dir_help,
    )
    parser.add_argument(
        '--cleanup-cache',
        '--cleanup_cache',
        dest='cleanup_cache',
        action='store_true',
        help=cleanup_cache_help,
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
        help=extend_archive_help,
    )
    parser.add_argument(
        '--num-workers',
        '--num_workers',
        dest='num_workers',
        type=storage.positive_int,
        default=num_workers_default,
        help=num_workers_help,
    )


def run_archive_cli(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None,
    run_fn: Callable[[argparse.Namespace], None],
) -> int:
    """Configure logging, parse args, and execute an archive builder CLI."""
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s'
    )
    args = parser.parse_args(argv)
    try:
        run_fn(args)
    except (ValueError, FileNotFoundError, OSError) as err:
        sys.stderr.write(f'Error: {err}\n')
        return 1
    return 0
