# Copyright 2025 Google LLC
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

"""CLI tool to download 5x5 degree MERIT-Hydro 90m D8 flow-direction tiles."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openhydronet.multimet.catchment_delineation.datasets import (
    MERIT_HYDRO_90M,
)
from openhydronet.multimet.catchment_delineation.merit import (
    MIN_TILE_FILE_BYTES,
    download_merit_d8_tile,
)
from openhydronet.multimet.catchment_delineation.tiles import (
    filename_to_tile_key,
    get_required_tiles_for_bbox,
    tile_key_to_filename,
)

logger = logging.getLogger(__name__)
_PROGRESS_INTERVAL: int = 25


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Download 5x5 degree MERIT-Hydro 90m D8 flow-direction .npy tiles '
            'from Google Earth Engine. All paths and project IDs must be '
            'supplied explicitly.'
        )
    )
    parser.add_argument(
        '--target-dir',
        '--output-dir',
        dest='target_dir',
        type=Path,
        required=True,
        help='Destination directory for .npy tiles.',
    )
    parser.add_argument(
        '--ee-project',
        '--project',
        dest='ee_project',
        type=str,
        required=True,
        help='Google Cloud project ID for Earth Engine requests.',
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        '--tiles',
        nargs='+',
        help="Explicit 5x5 tile stems or filenames (e.g. 'n40w090' 'n45w090').",
    )
    source_group.add_argument(
        '--reference-tiles-dir',
        type=Path,
        help='Directory of existing .npy tile filenames to mirror.',
    )
    source_group.add_argument(
        '--bbox',
        type=float,
        nargs=4,
        metavar=('MIN_LON', 'MIN_LAT', 'MAX_LON', 'MAX_LAT'),
        help='Bounding box (min_lon min_lat max_lon max_lat) to cover.',
    )
    parser.add_argument(
        '-w',
        '--workers',
        type=int,
        default=12,
        help='Number of concurrent download threads (default: 12).',
    )
    return parser


def _resolve_tile_keys(args: argparse.Namespace) -> list[tuple[int, int]]:
    """Resolve requested 5x5 degree tile keys from CLI arguments."""
    if args.tiles:
        return sorted(
            {filename_to_tile_key(tile_str) for tile_str in args.tiles}
        )
    if args.reference_tiles_dir:
        ref_dir = args.reference_tiles_dir.expanduser().resolve()
        if not ref_dir.is_dir():
            raise FileNotFoundError(
                f'Reference tiles directory does not exist: {ref_dir}'
            )
        tile_keys: list[tuple[int, int]] = []
        for path in sorted(ref_dir.glob('*.npy')):
            try:
                tile_keys.append(filename_to_tile_key(path.name))
            except ValueError:
                logger.warning(
                    'Skipping non-tile .npy file in %s: %s',
                    ref_dir,
                    path.name,
                )
        return sorted(set(tile_keys))

    min_lon, min_lat, max_lon, max_lat = args.bbox
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(
            f'Invalid --bbox ({min_lon}, {min_lat}, {max_lon}, {max_lat}): '
            'require MIN_LON < MAX_LON and MIN_LAT < MAX_LAT '
            '(argument order is MIN_LON MIN_LAT MAX_LON MAX_LAT).'
        )
    return sorted(
        get_required_tiles_for_bbox(
            min_lat, min_lon, max_lat, max_lon, dataset=MERIT_HYDRO_90M
        )
    )


def _is_complete_tile(path: Path) -> bool:
    """Return True if ``path`` exists and meets minimum full-tile size."""
    return path.is_file() and path.stat().st_size >= MIN_TILE_FILE_BYTES


def main(argv: list[str] | None = None) -> int:
    """Run the MERIT-Hydro D8 tile downloader."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error(f'--workers must be >= 1; got {args.workers}.')

    target_dir = args.target_dir.expanduser().resolve()
    try:
        tile_keys = _resolve_tile_keys(args)
    except ValueError as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return 1
    if not tile_keys:
        sys.stderr.write(
            'Error: No in-coverage MERIT-Hydro tiles resolved for the '
            'requested arguments. Verify --bbox uses MIN_LON MIN_LAT '
            f'MAX_LON MAX_LAT order and falls within MERIT-Hydro latitude '
            f'bounds ({MERIT_HYDRO_90M.min_lat}..{MERIT_HYDRO_90M.max_lat}).\n'
        )
        return 1
    target_dir.mkdir(parents=True, exist_ok=True)

    missing = [
        (lat, lon)
        for (lat, lon) in tile_keys
        if not _is_complete_tile(target_dir / tile_key_to_filename(lat, lon))
    ]
    sys.stdout.write(
        f'Total 5x5 tiles: {len(tile_keys)} | '
        f'Already downloaded: {len(tile_keys) - len(missing)} | '
        f'Remaining: {len(missing)}\n'
    )
    if not missing:
        return 0

    t0 = time.time()
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fut_map = {
            pool.submit(
                download_merit_d8_tile,
                lat,
                lon,
                target_dir,
                ee_project=args.ee_project,
            ): (lat, lon)
            for (lat, lon) in missing
        }
        for fut in as_completed(fut_map):
            fut.result()
            completed += 1
            if completed % _PROGRESS_INTERVAL == 0 or completed == len(missing):
                elapsed = time.time() - t0
                rate = completed / max(elapsed, 1e-3)
                sys.stdout.write(
                    f'[{completed}/{len(missing)}] '
                    f'ok={completed} '
                    f'({rate:.2f} tiles/s, elapsed={elapsed:.1f}s)\n'
                )
    return 0


if __name__ == '__main__':
    sys.exit(main())
