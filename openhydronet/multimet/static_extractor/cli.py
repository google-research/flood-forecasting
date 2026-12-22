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

"""Command-line interface for Caravan static attributes extraction."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from openhydronet.multimet.static_extractor._cli_common import (
    CliHelpFormatter,
    add_extractor_args,
    extractor_kwargs_from_args,
    setup_logging,
    validate_extractor_args,
)
from openhydronet.multimet.static_extractor.climate import normalize_zarr_uris
from openhydronet.multimet.static_extractor.extractor import (
    StaticAttributesExtractor,
)
from openhydronet.multimet.utils.storage import cleanup_created_paths

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments for single-file static extraction."""
    parser = argparse.ArgumentParser(
        description=(
            'Extract Caravan HydroATLAS and ERA5 static attributes for '
            'watershed polygons.'
        ),
        formatter_class=CliHelpFormatter,
    )
    parser.add_argument(
        '--input',
        '-i',
        required=True,
        type=str,
        help=(
            'Path to input vector watershed polygon file (GeoJSON, Shapefile, '
            'GPKG, Parquet).'
        ),
    )
    parser.add_argument(
        '--output',
        '-o',
        required=True,
        type=str,
        help='Path to output CSV file for extracted attributes.',
    )
    add_extractor_args(parser)
    return validate_extractor_args(parser, parser.parse_args(args))


def main(args: Sequence[str] | None = None) -> None:
    """Run single-file Caravan static attributes extraction from the CLI."""
    parsed = parse_args(args)
    setup_logging(verbose=parsed.verbose)

    input_path = Path(parsed.input)
    if not input_path.exists():
        logger.error("Input file '%s' does not exist.", input_path)
        sys.exit(1)

    cleanup_targets = (
        (parsed.gdb_path, parsed.era5_cache_dir)
        if parsed.clean_cache and not parsed.no_download
        else ()
    )
    protected_paths = (
        parsed.output,
        input_path,
        parsed.gridded_era5_uri,
        *(normalize_zarr_uris(parsed.era5_timeseries_zarr) or ()),
    )

    with cleanup_created_paths(
        cleanup_targets, protected_paths=protected_paths
    ):
        logger.debug(
            'Initializing StaticAttributesExtractor (ERA5 source: %s, '
            'prefer_gridded_over_hybas: %s)...',
            parsed.era5_source,
            parsed.prefer_gridded_over_hybas,
        )
        extractor = StaticAttributesExtractor(
            **extractor_kwargs_from_args(parsed)
        )
        logger.debug(
            "Extracting static attributes from '%s' (workers=%d)...",
            input_path,
            parsed.workers,
        )
        df = extractor.extract_attributes_from_file(
            input_path=input_path,
            output_csv_path=parsed.output,
            id_column=parsed.id_column,
            min_overlap_threshold=parsed.min_overlap_threshold,
            era5_source=parsed.era5_source,
            prefer_gridded_over_hybas=parsed.prefer_gridded_over_hybas,
            workers=parsed.workers,
            show_progress=True,
        )
        sys.stdout.write(
            f'\nExtracted {df.shape[1]} attributes for {df.shape[0]} '
            f'catchments -> {parsed.output}\n'
        )


if __name__ == '__main__':
    main()
