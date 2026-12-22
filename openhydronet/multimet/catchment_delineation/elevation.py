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

"""Elevation grid loading and vectorized coordinate sampling."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from openhydronet.multimet.catchment_delineation.config import (
    RES_DEG,
    TILE_CELLS,
    TILE_DEG,
)
from openhydronet.multimet.catchment_delineation.delineator import (
    CatchmentCoverageError,
)
from openhydronet.multimet.catchment_delineation.tiles import (
    MIN_TILE_LAT_TOP,
    tile_key_to_filename,
)

_MIN_VALID_ELEVATION_M: float = -9000.0
_MAX_VALID_ELEVATION_M: float = 9000.0
_MERIT_SOUTH_BOUND_LAT: float = -60.0
_PIXEL_INDEX_EPS: float = 1e-9
_GRID_NDIM: int = 2


def _prepare_coords(
    lats: np.ndarray, lons: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate coordinate arrays and allocate NaN output + finite mask."""
    lats_arr = np.asarray(lats, dtype=np.float64)
    lons_arr = np.asarray(lons, dtype=np.float64)
    if lats_arr.shape != lons_arr.shape:
        raise ValueError(
            f'lats shape {lats_arr.shape} must match lons shape '
            f'{lons_arr.shape}.'
        )
    out = np.full(lats_arr.shape, np.nan, dtype=np.float32)
    finite_mask = np.isfinite(lats_arr) & np.isfinite(lons_arr)
    return lats_arr, lons_arr, out, finite_mask


def _sample_grid_cells(
    grid: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    origin: tuple[float, float],
    res_deg: float,
) -> np.ndarray:
    """Sample float32 elevation pixels using pixel-area floor indexing."""
    top_lat, left_lon = origin
    nrows, ncols = grid.shape
    r_idx = np.floor(((top_lat - lats) / res_deg) + _PIXEL_INDEX_EPS).astype(
        int
    )
    c_idx = np.floor(((lons - left_lon) / res_deg) + _PIXEL_INDEX_EPS).astype(
        int
    )
    r_idx = np.clip(r_idx, 0, nrows - 1)
    c_idx = np.clip(c_idx, 0, ncols - 1)
    sampled = grid[r_idx, c_idx].astype(np.float32)
    sampled[
        (sampled < _MIN_VALID_ELEVATION_M) | (sampled > _MAX_VALID_ELEVATION_M)
    ] = np.nan
    return sampled


class ElevationTiles:
    """Loads and samples 5x5 degree 3-arc-second DEM elevation tiles."""

    def __init__(self, tiles_dir: str | Path) -> None:
        """Initialize the tile loader with a directory of .npy tiles."""
        self.tiles_dir = Path(tiles_dir)
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def tile_path(self, lat_top: int, lon_left: int) -> Path:
        """Return the filesystem path for the (lat_top, lon_left) tile."""
        return self.tiles_dir / tile_key_to_filename(lat_top, lon_left)

    def has_tile(self, lat_top: int, lon_left: int) -> bool:
        """Return True if the requested tile is cached or exists on disk."""
        key = (int(lat_top), int(lon_left))
        return key in self._cache or self.tile_path(*key).exists()

    def get_tile(self, lat_top: int, lon_left: int) -> np.ndarray:
        """Return a memory-mapped (6000, 6000) elevation tile array.

        Raises:
            CatchmentCoverageError: If the tile file does not exist on disk.
            ValueError: If the tile array does not have shape (6000, 6000).
        """
        key = (int(lat_top), int(lon_left))
        if key in self._cache:
            return self._cache[key]

        path = self.tile_path(*key)
        if not path.exists():
            raise CatchmentCoverageError(
                f'Elevation tile {tile_key_to_filename(*key)} not found in'
                f' {self.tiles_dir}.'
            )

        arr = np.load(path, mmap_mode='r', allow_pickle=False)
        if arr.shape != (TILE_CELLS, TILE_CELLS):
            raise ValueError(
                f'Invalid elevation tile shape {arr.shape} for {path.name}; '
                f'expected ({TILE_CELLS}, {TILE_CELLS}).'
            )
        self._cache[key] = arr
        return arr

    def sample(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        *,
        strict: bool = True,
    ) -> np.ndarray:
        """Sample elevation in meters at arbitrary coordinate arrays.

        Args:
            lats: Array of latitudes in decimal degrees.
            lons: Array of longitudes in decimal degrees.
            strict: If True, raises ``CatchmentCoverageError`` when a requested
                tile file is missing. If False, leaves missing tiles as
                ``np.nan``.

        Returns:
            ``float32`` array of elevations (meters) with the same shape as
            ``lats``, with nodata pixels (``< -9000`` or ``> 9000``) and
            non-finite input coordinates set to ``np.nan``.
        """
        lats_arr, raw_lons, elev, finite_mask = _prepare_coords(lats, lons)
        if lats_arr.size == 0 or not np.any(finite_mask):
            return elev

        f_lats = lats_arr[finite_mask]
        f_lons = ((raw_lons[finite_mask] + 180.0) % 360.0) - 180.0

        tile_lat_tops = (np.ceil(f_lats / TILE_DEG) * TILE_DEG).astype(int)
        tile_lat_tops[f_lats == _MERIT_SOUTH_BOUND_LAT] = MIN_TILE_LAT_TOP
        tile_lon_lefts = (np.floor(f_lons / TILE_DEG) * TILE_DEG).astype(int)

        unique_tiles = set(
            zip(
                tile_lat_tops.tolist(),
                tile_lon_lefts.tolist(),
                strict=True,
            )
        )

        f_elev = np.full(f_lats.shape, np.nan, dtype=np.float32)
        for t_lat, t_lon in unique_tiles:
            mask = (tile_lat_tops == t_lat) & (tile_lon_lefts == t_lon)
            if not np.any(mask) or (
                not strict and not self.has_tile(t_lat, t_lon)
            ):
                continue

            grid = self.get_tile(t_lat, t_lon)
            f_elev[mask] = _sample_grid_cells(
                grid,
                f_lats[mask],
                f_lons[mask],
                origin=(float(t_lat), float(t_lon)),
                res_deg=RES_DEG,
            )

        elev[finite_mask] = f_elev
        return elev


class GlobalElevationGrid:
    """Samples elevation from a memory-mapped global overview DEM ``.npy``."""

    def __init__(  # noqa: PLR0913 - explicit geographic bounds parameters
        self,
        path: str | Path,
        *,
        res_deg: float,
        lat_bounds: tuple[float, float] = (-56.0, 84.0),
        lon_bounds: tuple[float, float] = (-180.0, 180.0),
        top_lat: float | None = None,
        bottom_lat: float | None = None,
        left_lon: float | None = None,
        right_lon: float | None = None,
    ) -> None:
        """Initialize the global overview elevation grid."""
        self.path = Path(path)
        self.res_deg = float(res_deg)
        self.top_lat = float(lat_bounds[1] if top_lat is None else top_lat)
        self.bottom_lat = float(
            lat_bounds[0] if bottom_lat is None else bottom_lat
        )
        self.left_lon = float(lon_bounds[0] if left_lon is None else left_lon)
        self.right_lon = float(
            lon_bounds[1] if right_lon is None else right_lon
        )
        if not math.isfinite(self.res_deg) or self.res_deg <= 0.0:
            raise ValueError(
                f'res_deg must be a positive finite number; got {self.res_deg}.'
            )
        if not (
            math.isfinite(self.top_lat)
            and math.isfinite(self.bottom_lat)
            and self.top_lat > self.bottom_lat
        ):
            raise ValueError(
                f'top_lat ({self.top_lat}) must be greater than '
                f'bottom_lat ({self.bottom_lat}).'
            )
        if not (
            math.isfinite(self.left_lon)
            and math.isfinite(self.right_lon)
            and self.right_lon > self.left_lon
        ):
            raise ValueError(
                f'right_lon ({self.right_lon}) must be greater than '
                f'left_lon ({self.left_lon}).'
            )
        self._grid: np.ndarray | None = None

    def _load_grid(self) -> np.ndarray:
        if self._grid is None:
            if not self.path.exists():
                raise FileNotFoundError(
                    f'Global elevation grid not found at {self.path}.'
                )
            grid = np.load(self.path, mmap_mode='r', allow_pickle=False)
            if (
                grid.ndim != _GRID_NDIM
                or grid.shape[0] <= 0
                or grid.shape[1] <= 0
            ):
                raise ValueError(
                    f'Global elevation grid must be a non-empty 2D array; '
                    f'got shape {grid.shape}.'
                )
            self._grid = grid
        return self._grid

    def sample(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Sample elevation in meters from the global overview grid."""
        lats_arr, raw_lons, out, finite_mask = _prepare_coords(lats, lons)
        if lats_arr.size == 0 or not np.any(finite_mask):
            return out

        lons_arr = np.full(raw_lons.shape, np.nan, dtype=np.float64)
        f_lons = raw_lons[finite_mask]
        outside_lon = (f_lons < self.left_lon) | (f_lons > self.right_lon)
        lons_arr[finite_mask] = np.where(
            outside_lon,
            ((f_lons + 180.0) % 360.0) - 180.0,
            f_lons,
        )

        in_bounds = (
            finite_mask
            & (lats_arr >= self.bottom_lat)
            & (lats_arr <= self.top_lat)
            & (lons_arr >= self.left_lon)
            & (lons_arr <= self.right_lon)
        )
        if not np.any(in_bounds):
            return out

        grid = self._load_grid()
        out[in_bounds] = _sample_grid_cells(
            grid,
            lats_arr[in_bounds],
            lons_arr[in_bounds],
            origin=(self.top_lat, self.left_lon),
            res_deg=self.res_deg,
        )
        return out
