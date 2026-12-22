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

"""Tile key and coverage utilities for 5x5 degree DEM flow-direction grids."""

from __future__ import annotations

import math
from pathlib import Path

from openhydronet.multimet.catchment_delineation.config import TILE_DEG
from openhydronet.multimet.catchment_delineation.datasets import (
    HYDROSHEDS_90M,
    DemDataset,
)

MIN_TILE_LAT_TOP: int = -55
_TILE_STEP: int = round(TILE_DEG)
_TILE_STEM_LEN: int = 7


def _min_tile_lat_top(dataset: DemDataset) -> int:
    """Return the southernmost in-coverage tile top latitude for ``dataset``."""
    return math.ceil((dataset.min_lat + 1e-9) / TILE_DEG) * _TILE_STEP


def is_coord_in_coverage(
    lat: float,
    lon: float,
    *,
    dataset: DemDataset | None = None,
) -> bool:
    """Return whether (lat, lon) lies within the DEM dataset coverage domain."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return False
    ds = dataset or HYDROSHEDS_90M
    return ds.min_lat <= lat <= ds.max_lat and ds.min_lon <= lon <= ds.max_lon


def is_tile_in_coverage(
    lat_top: int,
    lon_left: int,
    *,
    dataset: DemDataset | None = None,
) -> bool:
    """Return whether a 5x5 degree tile key lies within DEM coverage."""
    if lat_top % _TILE_STEP != 0 or lon_left % _TILE_STEP != 0:
        return False
    ds = dataset or HYDROSHEDS_90M
    min_tile_lat = _min_tile_lat_top(ds)
    max_lon_left = round(ds.max_lon - TILE_DEG)
    return (
        min_tile_lat <= lat_top <= round(ds.max_lat)
        and round(ds.min_lon) <= lon_left <= max_lon_left
    )


def latlon_to_tile_key(
    lat: float,
    lon: float,
    *,
    dataset: DemDataset | None = None,
) -> tuple[int, int]:
    """Compute (lat_top, lon_left) 5x5 degree tile key for (lat, lon).

    Maps the exact eastern domain boundary (``lon == max_lon``) to the
    rightmost in-domain tile (``lon_left == 175``) and the exact southern
    boundary (``lat == min_lat``) to the southernmost in-domain tile
    (``lat_top == -55``) without clamping coordinates outside coverage.
    """
    ds = dataset or HYDROSHEDS_90M
    lat_top = math.ceil(lat / TILE_DEG) * _TILE_STEP
    lon_left = math.floor(lon / TILE_DEG) * _TILE_STEP

    if lon == ds.max_lon:
        lon_left = round(ds.max_lon - TILE_DEG)
    if lat == ds.min_lat and lat_top <= ds.min_lat:
        lat_top = _min_tile_lat_top(ds)

    return lat_top, lon_left


def tile_key_to_filename(lat_top: int, lon_left: int) -> str:
    """Return the .npy tile filename for a tile key (e.g., n40w090.npy)."""
    lat_str = f'n{lat_top:02d}' if lat_top >= 0 else f's{abs(lat_top):02d}'
    lon_str = f'w{abs(lon_left):03d}' if lon_left < 0 else f'e{lon_left:03d}'
    return f'{lat_str}{lon_str}.npy'


def filename_to_tile_key(name: str | Path) -> tuple[int, int]:
    """Parse a tile filename or stem (e.g. 'n40w090.npy') into (lat, lon)."""
    stem = Path(str(name).strip()).stem.lower()
    if (
        len(stem) != _TILE_STEM_LEN
        or stem[0] not in ('n', 's')
        or stem[3] not in ('e', 'w')
        or not stem[1:3].isdigit()
        or not stem[4:7].isdigit()
    ):
        raise ValueError(f'Invalid 5x5 degree tile name: {name!r}')
    lat_mag = int(stem[1:3])
    lon_mag = int(stem[4:7])
    lat_top = lat_mag if stem[0] == 'n' else -lat_mag
    lon_left = lon_mag if stem[3] == 'e' else -lon_mag
    return lat_top, lon_left


def get_required_tiles_for_bbox(
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
    *,
    dataset: DemDataset | None = None,
) -> set[tuple[int, int]]:
    """Calculate all in-coverage 5x5 degree tile keys spanning a bbox."""
    if not all(math.isfinite(v) for v in (min_lat, min_lon, max_lat, max_lon)):
        raise ValueError('Bounding box coordinates must all be finite.')
    if min_lat > max_lat:
        raise ValueError(
            f'min_lat ({min_lat}) must be less than or equal to '
            f'max_lat ({max_lat}).'
        )
    if min_lon > max_lon:
        raise ValueError(
            f'min_lon ({min_lon}) must be less than or equal to '
            f'max_lon ({max_lon}).'
        )

    ds = dataset or HYDROSHEDS_90M
    if min_lat == max_lat:
        start_lat = latlon_to_tile_key(min_lat, min_lon, dataset=ds)[0]
        end_lat = start_lat
    else:
        start_lat = (math.floor(min_lat / TILE_DEG) + 1) * _TILE_STEP
        end_lat = math.ceil(max_lat / TILE_DEG) * _TILE_STEP

    if min_lon == max_lon:
        start_lon = latlon_to_tile_key(min_lat, min_lon, dataset=ds)[1]
        end_lon = start_lon
    else:
        start_lon = math.floor(min_lon / TILE_DEG) * _TILE_STEP
        end_lon = (math.ceil(max_lon / TILE_DEG) - 1) * _TILE_STEP

    clamped_start_lat = max(start_lat, _min_tile_lat_top(ds))
    clamped_end_lat = min(end_lat, round(ds.max_lat))
    clamped_start_lon = max(start_lon, round(ds.min_lon))
    clamped_end_lon = min(end_lon, round(ds.max_lon - TILE_DEG))

    if (
        clamped_start_lat > clamped_end_lat
        or clamped_start_lon > clamped_end_lon
    ):
        return set()

    return {
        (lat_top, lon_left)
        for lat_top in range(
            clamped_start_lat, clamped_end_lat + _TILE_STEP, _TILE_STEP
        )
        for lon_left in range(
            clamped_start_lon, clamped_end_lon + _TILE_STEP, _TILE_STEP
        )
        if is_tile_in_coverage(lat_top, lon_left, dataset=ds)
    }


def is_tile_available(
    lat_top: int, lon_left: int, tiles_dir: str | Path
) -> bool:
    """Check whether the required tile file exists in the user-supplied dir."""
    directory = Path(tiles_dir).expanduser()
    tile_path = directory / tile_key_to_filename(lat_top, lon_left)
    return tile_path.is_file()


def list_available_tiles(tiles_dir: str | Path) -> list[str]:
    """List all .npy tiles in the user-supplied directory."""
    directory = Path(tiles_dir).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(
            f'DEM tiles directory does not exist: {directory}'
        )
    return sorted(f.name for f in directory.glob('*.npy'))
