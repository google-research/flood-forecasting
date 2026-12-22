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

"""Shared CLI argument definitions, validation, and logging setup."""

from __future__ import annotations

import argparse
import logging
from typing import Any, Final

from openhydronet.multimet.static_extractor.config import (
    validate_era5_source_spec,
)

_QUIET_LOGGERS: Final[tuple[str, ...]] = (
    'openhydronet.multimet.static_extractor',
    'openhydronet.multimet.utils.gcs',
    'urllib3',
    'google',
    'google.auth',
    'gcsfs',
    'fiona',
    'pyogrio',
)

_DEFAULT_CLEAN_CACHE_HELP: Final[str] = (
    'Delete files and directories newly downloaded into --gdb-path and '
    '--era5-cache-dir during this run (pre-existing local files are preserved).'
)


class CliHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Help formatter that avoids inverted '(default: True)' on store_false."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        if getattr(action, 'const', None) is False and action.default is True:
            return action.help
        return super()._get_help_string(action)


def setup_logging(*, verbose: bool = False) -> None:
    """Configure CLI logging levels, suppressing noisy info logs by default."""
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        force=True,
    )
    if not verbose:
        for name in _QUIET_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger('asyncio').setLevel(logging.CRITICAL)


def extractor_kwargs_from_args(parsed: argparse.Namespace) -> dict[str, Any]:
    """Build ``StaticAttributesExtractor`` keyword arguments from CLI args."""
    return {
        'gdb_path': parsed.gdb_path,
        'era5_source': parsed.era5_source,
        'era5_cache_dir': parsed.era5_cache_dir,
        'gridded_era5_uri': parsed.gridded_era5_uri,
        'era5_timeseries_zarr': parsed.era5_timeseries_zarr,
        'prefer_gridded_over_hybas': parsed.prefer_gridded_over_hybas,
        'gcs_gdb_uri': parsed.gcs_gdb_uri,
        'gcs_era5_climate_uri': parsed.gcs_era5_climate_uri,
        'no_download': parsed.no_download,
    }


def add_extractor_args(
    parser: argparse.ArgumentParser,
    *,
    default_workers: int = 1,
    include_output_dir: bool = False,
    output_dir_help: str = (
        'Directory to save extracted attributes (local path or gs:// URI).'
    ),
    clean_cache_help: str = _DEFAULT_CLEAN_CACHE_HELP,
) -> None:
    """Add shared HydroATLAS, ERA5, GCS, and worker flags to ``parser``."""
    if include_output_dir:
        parser.add_argument(
            '--output-dir',
            '-o',
            required=True,
            type=str,
            help=output_dir_help,
        )
    parser.add_argument(
        '--gdb-path',
        '-g',
        default=None,
        type=str,
        help=(
            'Path to local BasinATLAS_v10.gdb directory, shapefile, or '
            'GeoParquet file (required unless --no-download is used with '
            '--gcs-gdb-uri).'
        ),
    )
    parser.add_argument(
        '--era5-source',
        default='auto',
        type=str,
        help=(
            "Source or comma-separated priority order ('auto', "
            "'timeseries', 'hybas', 'gridded', e.g. "
            "'timeseries,gridded,hybas')."
        ),
    )
    parser.add_argument(
        '--prefer-gridded-over-hybas',
        action='store_true',
        default=False,
        help=(
            "Prioritize gridded ERA5 Zarr ahead of 'hybas' tables when "
            "--era5-source is 'auto'. Requires --gridded-era5-uri."
        ),
    )
    parser.add_argument(
        '--era5-timeseries-zarr',
        nargs='+',
        default=None,
        type=str,
        help=(
            'Optional path(s) or gs:// URI(s) to pre-extracted basin-level '
            'ERA5_LAND/timeseries.zarr store(s).'
        ),
    )
    parser.add_argument(
        '--era5-cache-dir',
        default=None,
        type=str,
        help=(
            'Local directory containing continental ERA5 climate index tables '
            "(required when using 'hybas' unless --no-download is used with "
            '--gcs-era5-climate-uri).'
        ),
    )
    parser.add_argument(
        '--gridded-era5-uri',
        default=None,
        type=str,
        help=(
            'GCS URI or local path to gridded daily ERA5 Zarr store '
            "(required when using 'gridded' or --prefer-gridded-over-hybas)."
        ),
    )
    parser.add_argument(
        '--gcs-gdb-uri',
        default=None,
        type=str,
        help=(
            'Optional GCS URI for HydroATLAS data (downloaded into --gdb-path '
            'by default, or streamed in memory when --no-download is set).'
        ),
    )
    parser.add_argument(
        '--gcs-era5-climate-uri',
        default=None,
        type=str,
        help=(
            'Optional GCS URI for continental ERA5 climate tables (downloaded '
            'into --era5-cache-dir by default, or streamed in memory when '
            '--no-download is set).'
        ),
    )
    parser.add_argument(
        '--no-download',
        action='store_true',
        help=(
            'Stream HydroATLAS and ERA5 data directly from GCS in memory '
            'without downloading files to local disk.'
        ),
    )
    parser.add_argument(
        '--id-column',
        '--id-col',
        dest='id_column',
        default='gauge_id',
        type=str,
        help='Column name in vector file with the watershed or gauge ID.',
    )
    parser.add_argument(
        '--min-overlap-threshold',
        default=0.0,
        type=float,
        help='Minimum sub-basin intersection area threshold in km².',
    )
    parser.add_argument(
        '--clean-cache',
        action='store_true',
        help=clean_cache_help,
    )
    parser.add_argument(
        '--workers',
        '-w',
        default=default_workers,
        type=int,
        help='Number of parallel worker processes to use.',
    )
    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Show detailed debug/info log messages.',
    )


def _validate_era5_tokens(
    parser: argparse.ArgumentParser,
    parsed: argparse.Namespace,
    *,
    has_ts: bool,
    has_hybas: bool,
    has_gridded: bool,
) -> None:
    """Validate that every explicitly listed ERA5 source token is configured."""
    tokens = parsed.era5_source.split(',')
    if 'hybas' in tokens and not has_hybas:
        if parsed.no_download:
            parser.error(
                'Either --era5-cache-dir or --gcs-era5-climate-uri is '
                "required when --era5-source includes 'hybas' with "
                '--no-download.'
            )
        parser.error(
            "--era5-cache-dir is required when --era5-source includes 'hybas'."
        )
    if 'gridded' in tokens and not has_gridded:
        parser.error(
            '--gridded-era5-uri is required when --era5-source includes '
            "'gridded'."
        )
    if 'timeseries' in tokens and not has_ts:
        parser.error(
            '--era5-timeseries-zarr is required when --era5-source includes '
            "'timeseries'."
        )


def validate_extractor_args(
    parser: argparse.ArgumentParser,
    parsed: argparse.Namespace,
) -> argparse.Namespace:
    """Validate HydroATLAS, ERA5 source tokens, and GCS flag combinations."""
    try:
        parsed.era5_source = (
            validate_era5_source_spec(parsed.era5_source) or 'auto'
        )
    except ValueError as err:
        parser.error(str(err))

    if parsed.no_download:
        if not parsed.gdb_path and not parsed.gcs_gdb_uri:
            parser.error(
                'Either --gdb-path or --gcs-gdb-uri is required when '
                '--no-download is set.'
            )
    elif not parsed.gdb_path:
        parser.error(
            '--gdb-path is required unless --no-download is set with '
            '--gcs-gdb-uri.'
        )

    has_ts = bool(getattr(parsed, 'era5_timeseries_zarr', None))
    has_hybas = bool(
        parsed.era5_cache_dir
        or (parsed.no_download and parsed.gcs_era5_climate_uri)
    )
    has_gridded = bool(parsed.gridded_era5_uri)

    if getattr(parsed, 'prefer_gridded_over_hybas', False) and not has_gridded:
        parser.error(
            '--gridded-era5-uri is required when --prefer-gridded-over-hybas '
            'is set.'
        )

    if parsed.era5_source != 'auto':
        _validate_era5_tokens(
            parser,
            parsed,
            has_ts=has_ts,
            has_hybas=has_hybas,
            has_gridded=has_gridded,
        )

    if not (has_ts or has_hybas or has_gridded):
        parser.error(
            'At least one ERA5 climate source must be provided '
            '(--era5-timeseries-zarr, --era5-cache-dir / '
            '--gcs-era5-climate-uri, or --gridded-era5-uri).'
        )
    return parsed
