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

"""Google Cloud Storage utilities for DEM flow-direction and elevation tiles."""

from __future__ import annotations

import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import fsspec

from openhydronet.multimet.catchment_delineation.datasets import (
    HYDROSHEDS_90M,
    DemDataset,
)
from openhydronet.multimet.catchment_delineation.tiles import (
    is_coord_in_coverage,
    is_tile_in_coverage,
    latlon_to_tile_key,
    tile_key_to_filename,
)
from openhydronet.multimet.utils.gcs import (
    is_gcs_path,
    normalize_gcs_path,
    upload_file_to_gcs,
    validate_gcs_uri,
)
from openhydronet.utils.file_paths import atomic_write_path

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = logging.getLogger(__name__)
_DEFAULT_GCS_TIMEOUT_S: int = 120

__all__ = [
    'download_tile_from_gcs',
    'is_gcs_path',
    'normalize_gcs_path',
    'precache_tiles_for_coords',
    'upload_file_to_gcs',
]


def download_tile_from_gcs(  # noqa: PLR0913 - explicit public tile download API
    lat_top: int,
    lon_left: int,
    target_dir: str | Path,
    source_uri: str,
    *,
    created_files: set[Path] | None = None,
    dataset: DemDataset | None = None,
    timeout: int = _DEFAULT_GCS_TIMEOUT_S,
) -> Path:
    """Download a single 5x5 degree DEM tile from an explicit GCS URI."""
    if not target_dir:
        raise ValueError('An explicit target_dir must be provided.')
    if not source_uri:
        raise ValueError('An explicit source_uri must be provided.')

    filename = tile_key_to_filename(lat_top, lon_left)
    if not is_tile_in_coverage(lat_top, lon_left, dataset=dataset):
        raise ValueError(
            f'Tile {filename} is outside the global DEM coverage domain.'
        )

    directory = Path(target_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    dest_file = directory / filename

    if dest_file.is_file() and dest_file.stat().st_size > 0:
        return dest_file

    base_uri = validate_gcs_uri(source_uri).rstrip('/')
    tile_gcs_uri = f'{base_uri}/{filename}'
    logger.info(
        'Downloading DEM tile from %s to %s...', tile_gcs_uri, dest_file
    )

    with atomic_write_path(dest_file, suffix='.tmp') as tmp_file:
        with (
            fsspec.open(tile_gcs_uri, 'rb', timeout=timeout) as src,
            tmp_file.open('wb') as dst,
        ):
            shutil.copyfileobj(src, dst)
        if tmp_file.stat().st_size == 0:
            raise RuntimeError(
                f'Downloaded empty DEM tile {filename} from {tile_gcs_uri}.'
            )

    if created_files is not None:
        created_files.add(dest_file)
    return dest_file


def precache_tiles_for_coords(
    coords: Iterable[tuple[float, float]],
    cache_dir: str | Path,
    gcs_uri: str,
    *,
    dataset: DemDataset | None = None,
    max_workers: int = 16,
) -> set[Path]:
    """Pre-download missing in-coverage DEM tiles for coords in parallel."""
    cache_path = Path(cache_dir).expanduser().resolve()
    cache_path.mkdir(parents=True, exist_ok=True)
    ds = dataset or HYDROSHEDS_90M

    needed_keys: set[tuple[int, int]] = set()
    for lat, lon in coords:
        if is_coord_in_coverage(lat, lon, dataset=ds):
            tk = latlon_to_tile_key(lat, lon, dataset=ds)
            if is_tile_in_coverage(tk[0], tk[1], dataset=ds):
                needed_keys.add(tk)

    missing_tiles = [
        tk
        for tk in sorted(needed_keys)
        if not (cache_path / tile_key_to_filename(tk[0], tk[1])).is_file()
    ]
    created_files: set[Path] = set()
    if not missing_tiles:
        return created_files

    lock = threading.Lock()

    def _download_one(tk: tuple[int, int]) -> None:
        local_created: set[Path] = set()
        try:
            download_tile_from_gcs(
                lat_top=tk[0],
                lon_left=tk[1],
                target_dir=cache_path,
                source_uri=gcs_uri,
                created_files=local_created,
                dataset=ds,
            )
        except FileNotFoundError as exc:
            logger.warning(
                'Skipping missing DEM tile %s during precache: %s',
                tile_key_to_filename(tk[0], tk[1]),
                exc,
            )
            return
        if local_created:
            with lock:
                created_files.update(local_created)

    thread_count = max(1, min(max_workers, len(missing_tiles)))
    with ThreadPoolExecutor(max_workers=thread_count) as pool:
        list(pool.map(_download_one, missing_tiles))
    return created_files
