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
from typing import TYPE_CHECKING, Any, Final

from openhydronet.multimet.static_extractor.climate import normalize_zarr_uris
from openhydronet.multimet.static_extractor.config import (
    validate_era5_source_spec,
)
from openhydronet.multimet.utils.public_uri_hints import (
    PUBLIC_ERA5_CLIMATE_URI,
    PUBLIC_ERA5_LAND_ZARR_URI,
    PUBLIC_HYDROATLAS_URI,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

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
            '--output-dir', '-o', required=True, help=output_dir_help
        )
    parser.add_argument(
        '--gdb-path',
        '-g',
        help=(
            'Path to local BasinATLAS_v10.gdb, shapefile, or GeoParquet '
            '(required unless --no-download is used with --gcs-gdb-uri).'
        ),
    )
    parser.add_argument(
        '--era5-source',
        default='auto',
        help=(
            "Source or comma-separated priority ('auto', 'timeseries', "
            "'hybas', 'gridded', e.g. 'timeseries,gridded,hybas')."
        ),
    )
    parser.add_argument(
        '--era5-timeseries-zarr',
        nargs='+',
        help=(
            'Path(s) or gs:// URI(s) to pre-extracted basin-level '
            'ERA5_LAND/timeseries.zarr store(s).'
        ),
    )
    for flag, help_text in (
        (
            '--era5-cache-dir',
            'Local dir with continental ERA5 climate index tables.',
        ),
        (
            '--gridded-era5-uri',
            'GCS URI or local path to gridded daily ERA5 Zarr store.',
        ),
        (
            '--gcs-gdb-uri',
            'Optional GCS URI for HydroATLAS (downloaded or streamed).',
        ),
        (
            '--gcs-era5-climate-uri',
            'Optional GCS URI for continental ERA5 climate tables.',
        ),
    ):
        parser.add_argument(flag, help=help_text)
    parser.add_argument(
        '--id-column',
        '--id-col',
        dest='id_column',
        default='gauge_id',
        help='Column name in vector file with the watershed or gauge ID.',
    )
    parser.add_argument(
        '--min-overlap-threshold',
        default=0.0,
        type=float,
        help='Minimum sub-basin intersection area threshold in km².',
    )
    parser.add_argument(
        '--workers',
        '-w',
        default=default_workers,
        type=int,
        help='Number of parallel worker processes to use.',
    )
    for flags, help_text in (
        (
            ('--prefer-gridded-over-hybas',),
            "Prioritize gridded ERA5 Zarr ahead of 'hybas' in 'auto' mode.",
        ),
        (
            ('--no-download',),
            'Stream HydroATLAS and ERA5 data from GCS in memory.',
        ),
        (('--clean-cache',), clean_cache_help),
        (('--verbose', '-v'), 'Show detailed debug/info log messages.'),
    ):
        parser.add_argument(*flags, action='store_true', help=help_text)


def build_cleanup_targets(
    parsed: argparse.Namespace,
    *,
    extra_protected: Sequence[str | Path | None] = (),
    staging_cache: Path | None = None,
) -> tuple[
    list[str | Path | None],
    list[str | Path | None],
    list[str | Path | None],
]:
    """Compute cache/staging cleanup targets and protected paths."""
    cache_targets: list[str | Path | None] = (
        [parsed.gdb_path, parsed.era5_cache_dir]
        if parsed.clean_cache and not parsed.no_download
        else []
    )
    clean_staging = bool(getattr(parsed, 'clean_staging', False))
    staging_targets: list[str | Path | None] = (
        [staging_cache]
        if staging_cache is not None and (parsed.clean_cache or clean_staging)
        else []
    )
    protected: list[str | Path | None] = [
        parsed.gridded_era5_uri,
        *(normalize_zarr_uris(parsed.era5_timeseries_zarr) or ()),
        *extra_protected,
    ]
    if clean_staging and not parsed.clean_cache:
        protected.extend((parsed.gdb_path, parsed.era5_cache_dir))
    return cache_targets, staging_targets, protected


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
                '--no-download is set (e.g. --gcs-gdb-uri '
                f'{PUBLIC_HYDROATLAS_URI}).'
            )
    elif not parsed.gdb_path:
        parser.error(
            '--gdb-path is required unless --no-download is set with '
            f'--gcs-gdb-uri (e.g. {PUBLIC_HYDROATLAS_URI}).'
        )

    sources = {
        'timeseries': (
            bool(getattr(parsed, 'era5_timeseries_zarr', None)),
            '--era5-timeseries-zarr',
            '',
        ),
        'hybas': (
            bool(
                parsed.era5_cache_dir
                or (parsed.no_download and parsed.gcs_era5_climate_uri)
            ),
            'Either --era5-cache-dir or --gcs-era5-climate-uri'
            if parsed.no_download
            else '--era5-cache-dir',
            ' with --no-download (e.g. --gcs-era5-climate-uri '
            f'{PUBLIC_ERA5_CLIMATE_URI})'
            if parsed.no_download
            else ' (or pass --no-download with --gcs-era5-climate-uri '
            f'{PUBLIC_ERA5_CLIMATE_URI})',
        ),
        'gridded': (
            bool(parsed.gridded_era5_uri),
            '--gridded-era5-uri',
            f' (e.g. {PUBLIC_ERA5_LAND_ZARR_URI})',
        ),
    }

    if (
        getattr(parsed, 'prefer_gridded_over_hybas', False)
        and not sources['gridded'][0]
    ):
        parser.error(
            '--gridded-era5-uri is required when --prefer-gridded-over-hybas '
            f'is set (e.g. {PUBLIC_ERA5_LAND_ZARR_URI}).'
        )

    if parsed.era5_source != 'auto':
        for src in parsed.era5_source.split(','):
            configured, flag, suffix = sources[src]
            if not configured:
                parser.error(
                    f'{flag} is required when --era5-source includes '
                    f'{src!r}{suffix}.'
                )

    if not any(configured for configured, _, _ in sources.values()):
        parser.error(
            'At least one ERA5 climate source must be provided '
            '(--era5-timeseries-zarr, --era5-cache-dir / '
            f'--gcs-era5-climate-uri {PUBLIC_ERA5_CLIMATE_URI} with '
            f'--no-download, or --gridded-era5-uri '
            f'{PUBLIC_ERA5_LAND_ZARR_URI}).'
        )
    return parsed
