# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Slippy Map XYZ Tile Server for HydroSHEDS 90m DEM.

Delegates elevation grid loading and sampling to
``openhydronet.multimet.catchment_delineation.elevation`` and renders 3D shaded
relief (hillshade) with hypsometric tinting as 256x256 RGB PNG tiles.

Multi-Resolution Pyramid Architecture:
- ``zoom <= 6``: 30-arc-second (``~1 km``) overview (``hyd_glo_dem_30s.npy``),
  falling back to 15s if absent.
- ``7 <= zoom <= 9``: 15-arc-second (``~500 m``) overview
  (``hyd_glo_dem_15s.npy``), falling back to 30s if absent. Never falls back to
  3s tiles for ``z <= 9``.
- ``zoom >= 10``: Native 3-arc-second (``~90 m``) 5x5-degree tiles via
  ``ElevationTiles``, backfilling missing coastal/uncached pixels from
  overviews.
"""

from __future__ import annotations

import functools
import io
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Self

import numpy as np
from PIL import Image

from frontend.config import CACHE_DIR, DEM_DIR
from openhydronet.multimet.catchment_delineation.elevation import (
    ElevationTiles,
    GlobalElevationGrid,
)

# Optional monkeypatchable overview overrides (kept for downstream test hooks).
GLOBAL_DEM_30S_NPY: Path | None = None
GLOBAL_DEM_15S_NPY: Path | None = None

GLOBAL_TOP_LAT: float = 84.0
GLOBAL_BOTTOM_LAT: float = -56.0
GLOBAL_LEFT_LON: float = -180.0
GLOBAL_RIGHT_LON: float = 180.0
RES_30S_DEG: float = 1.0 / 120.0
RES_15S_DEG: float = 1.0 / 240.0

_MAX_ZOOM: int = 22
_COARSE_OVERVIEW_MAX_ZOOM: int = 6
_MEDIUM_OVERVIEW_MAX_ZOOM: int = 9
_TILE_SIZE_PX: int = 256
_MAX_OPEN_DEM_MEMMAPS: int = 64
_OCEAN_RGB: tuple[int, int, int] = (15, 23, 42)
_MERCATOR_M_PER_PX_Z0: float = 156543.03392
_MIN_CELL_M: float = 1e-3

_AZ_RAD: float = math.radians(315.0)
_ALT_RAD: float = math.radians(45.0)
_FLAT_SHADE: float = math.sin(_ALT_RAD)
_COS_ALT: float = math.cos(_ALT_RAD)
_SIN_AZ: float = math.sin(_AZ_RAD)
_COS_AZ: float = math.cos(_AZ_RAD)
_HILLSHADE_STRENGTH: float = 70.0

_PIXEL_CENTERS = np.arange(-1, _TILE_SIZE_PX + 1, dtype=np.float64) + 0.5
_HYP_STOPS = np.array(
    [0.0, 150.0, 350.0, 750.0, 1500.0, 2500.0, 4000.0], dtype=np.float32
)
_HYP_COLORS = np.array(
    [
        [45, 75, 52],
        [85, 118, 72],
        [155, 150, 98],
        [195, 162, 105],
        [158, 102, 68],
        [112, 78, 68],
        [230, 228, 235],
    ],
    dtype=np.float32,
)
_OVERVIEW_SPECS: dict[str, tuple[str, float]] = {
    '30s': ('hyd_glo_dem_30s.npy', RES_30S_DEG),
    '15s': ('hyd_glo_dem_15s.npy', RES_15S_DEG),
}


def _is_strict_int(value: object) -> bool:
    """Return True iff ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_tile_coords(z: int, x: int, y: int) -> int:
    """Validate Web Mercator tile coordinates and return ``2**z``."""
    for name, val in (('z', z), ('x', x), ('y', y)):
        if not _is_strict_int(val):
            raise ValueError(f'Tile coordinate {name} must be int; got {val!r}')
    if not (0 <= z <= _MAX_ZOOM):
        raise ValueError(f'Tile zoom z must be in [0, {_MAX_ZOOM}]; got {z}')
    n_tiles = 1 << z
    if not (0 <= x < n_tiles) or not (0 <= y < n_tiles):
        raise ValueError(
            f'Tile ({z}, {x}, {y}) out of range for z={z} (0..{n_tiles - 1})'
        )
    return n_tiles


def _latlon_bounds_unchecked(
    n_tiles: float, x: int, y: int
) -> tuple[float, float, float, float]:
    """Compute ``(min_lat, min_lon, max_lat, max_lon)`` for valid coords."""
    lon_min = x / n_tiles * 360.0 - 180.0
    lon_max = (x + 1) / n_tiles * 360.0 - 180.0
    lat_max = math.degrees(
        math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n_tiles)))
    )
    lat_min = math.degrees(
        math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1) / n_tiles)))
    )
    return lat_min, lon_min, lat_max, lon_max


def _close_mmap(arr: object) -> None:
    """Close the underlying mmap on a numpy memmap array if still open."""
    mmap_obj = getattr(arr, '_mmap', None)
    if mmap_obj is not None and not getattr(mmap_obj, 'closed', True):
        mmap_obj.close()


def _masked_diff(z: np.ndarray, valid: np.ndarray, axis: int) -> np.ndarray:
    """Compute interior finite difference along ``axis``, ignoring NaN peers."""
    if axis == 0:
        vp, vc, vn = valid[:-2, 1:-1], valid[1:-1, 1:-1], valid[2:, 1:-1]
        zp, zc, zn = z[:-2, 1:-1], z[1:-1, 1:-1], z[2:, 1:-1]
    else:
        vp, vc, vn = valid[1:-1, :-2], valid[1:-1, 1:-1], valid[1:-1, 2:]
        zp, zc, zn = z[1:-1, :-2], z[1:-1, 1:-1], z[1:-1, 2:]
    return np.where(
        vp & vn,
        0.5 * (zn - zp),
        np.where(vn & vc, zn - zc, np.where(vp & vc, zc - zp, 0.0)),
    )


def _shade_tile(
    elev_buffered: np.ndarray,
    grid_lats: np.ndarray,
    z: int,
    n_tiles: float,
) -> np.ndarray:
    """Render 256x256 uint8 RGB shaded relief from a 258x258 elevation grid."""
    valid = np.isfinite(elev_buffered)
    z_safe = np.where(valid, elev_buffered.astype(np.float64), 0.0)
    ocean_mask = ~valid[1:-1, 1:-1]

    cell_m = np.maximum(
        _MERCATOR_M_PER_PX_Z0 * np.cos(np.radians(grid_lats[1:-1])) / n_tiles,
        _MIN_CELL_M,
    )
    scale = (
        max(2.0, min(9.0, 1.8 * math.pow(1.25, max(0, 12 - z))))
        / cell_m[:, None]
    )
    dz_dy = _masked_diff(z_safe, valid, axis=0) * scale
    dz_dx = _masked_diff(z_safe, valid, axis=1) * scale

    raw_shade = (
        _FLAT_SHADE + _COS_ALT * (-dz_dx * _SIN_AZ + dz_dy * _COS_AZ)
    ) / np.sqrt(1.0 + dz_dx * dz_dx + dz_dy * dz_dy)
    shade = np.clip(raw_shade, 0.0, 1.0)
    intensity = np.where(
        shade >= _FLAT_SHADE,
        (shade - _FLAT_SHADE) / (1.0 - _FLAT_SHADE),
        (shade - _FLAT_SHADE) / _FLAT_SHADE,
    )

    norm_elev = np.clip(z_safe[1:-1, 1:-1], _HYP_STOPS[0], _HYP_STOPS[-1])
    rgb = np.stack(
        [np.interp(norm_elev, _HYP_STOPS, _HYP_COLORS[:, c]) for c in range(3)],
        axis=-1,
    )
    blend = np.clip(
        rgb + intensity[:, :, None] * _HILLSHADE_STRENGTH, 0, 255
    ).astype(np.uint8)
    if np.any(ocean_mask):
        blend[ocean_mask] = _OCEAN_RGB
    return blend


@functools.cache
def get_blank_tile() -> bytes:
    """Return a cached 256x256 dark-ocean RGB PNG tile.

    Returns:
        PNG-encoded bytes for a solid dark-ocean 256x256 RGB tile.
    """
    with (
        io.BytesIO() as buf,
        Image.new('RGB', (_TILE_SIZE_PX, _TILE_SIZE_PX), _OCEAN_RGB) as img,
    ):
        img.save(buf, format='PNG', optimize=True)
        return buf.getvalue()


def tile_to_latlon_bounds(
    z: int,
    x: int,
    y: int,
) -> tuple[float, float, float, float]:
    """Compute geographic bounds for a Web Mercator XYZ tile.

    Args:
        z: Zoom level in ``[0, 22]``.
        x: Tile column index in ``[0, 2**z - 1]``.
        y: Tile row index in ``[0, 2**z - 1]``.

    Returns:
        Tuple ``(min_lat, min_lon, max_lat, max_lon)`` in decimal degrees.

    Raises:
        ValueError: If ``(z, x, y)`` are not valid integer tile coordinates.
    """
    n_tiles = float(_validate_tile_coords(z, x, y))
    return _latlon_bounds_unchecked(n_tiles, x, y)


class DemTileServer:
    """Thread-safe 256x256 XYZ hillshade tile renderer for HydroSHEDS DEMs.

    Attributes:
        tiles_dir: Directory containing 5x5-degree 3-arc-second ``.npy`` tiles.
        max_cache_size: Maximum number of rendered PNG tiles retained in the
            in-memory LRU cache (``0`` disables caching).
    """

    def __init__(
        self,
        tiles_dir: Path | None = None,
        max_cache_size: int = 2048,
    ) -> None:
        """Initialize the tile server with 3s tiles and overview pyramids.

        Args:
            tiles_dir: Optional directory containing 5x5-degree 3-arc-second
                elevation tiles. When omitted, selects
                ``DEM_DIR / 'hydrosheds_90m' / 'elevation_tiles_5deg'`` only if
                it contains ``.npy`` tiles, otherwise falls back to
                ``CACHE_DIR / 'hydrosheds_dem' / 'elevation_tiles_5deg'``.
            max_cache_size: Non-negative maximum rendered PNG tile cache size.

        Raises:
            ValueError: If ``max_cache_size`` is negative or not an ``int``.
        """
        if not _is_strict_int(max_cache_size) or max_cache_size < 0:
            raise ValueError(
                f'max_cache_size must be a non-negative int; '
                f'got {max_cache_size!r}'
            )
        if tiles_dir is not None:
            self.tiles_dir = Path(tiles_dir)
        else:
            dem_tiles = (
                Path(DEM_DIR) / 'hydrosheds_90m' / 'elevation_tiles_5deg'
            )
            cache_tiles = (
                Path(CACHE_DIR) / 'hydrosheds_dem' / 'elevation_tiles_5deg'
            )
            self.tiles_dir = (
                dem_tiles
                if dem_tiles.is_dir() and any(dem_tiles.glob('*.npy'))
                else cache_tiles
            )
        self.max_cache_size = max_cache_size
        self._lock = threading.RLock()
        self._elevation_tiles = ElevationTiles(self.tiles_dir)
        self._lru_cache: OrderedDict[tuple[int, int, int], bytes] = (
            OrderedDict()
        )
        self._cache_generation: int = 0
        self._overviews: dict[str, GlobalElevationGrid | None] = {
            '30s': None,
            '15s': None,
        }
        self._get_overview('30s')
        self._get_overview('15s')

    def __enter__(self) -> Self:
        """Enter context manager returning this tile server."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close open memory-mapped DEM handles on context exit."""
        self.close()

    def _evict_excess_memmaps(
        self, *, keep_key: tuple[int, int] | None = None
    ) -> None:
        """Evict and close oldest 3s tile memmaps past the open-handle cap.

        Managed here rather than inside ``openhydronet.ElevationTiles`` to keep
        long-lived tile servers within OS mmap/FD limits without altering the
        shared ``openhydronet`` library.
        """
        tile_cache = getattr(self._elevation_tiles, '_cache', None)
        if not isinstance(tile_cache, dict):
            return
        if keep_key is not None and keep_key in tile_cache:
            tile_cache[keep_key] = tile_cache.pop(keep_key)
        while len(tile_cache) > _MAX_OPEN_DEM_MEMMAPS:
            oldest_key = next(iter(tile_cache))
            if oldest_key == keep_key:
                break
            _close_mmap(tile_cache.pop(oldest_key))

    def close(self) -> None:
        """Close all open overview and 3s numpy memmaps and clear caches."""
        with self._lock:
            for key, overview in list(self._overviews.items()):
                if overview is not None:
                    _close_mmap(getattr(overview, '_grid', None))
                self._overviews[key] = None
            tile_cache = getattr(self._elevation_tiles, '_cache', None)
            if isinstance(tile_cache, dict):
                for arr in tile_cache.values():
                    _close_mmap(arr)
                tile_cache.clear()
            self._lru_cache.clear()
            self._cache_generation += 1

    def _load_overview_grid(
        self,
        filename: str,
        res_deg: float,
        override_path: Path | None = None,
    ) -> GlobalElevationGrid | None:
        """Resolve and load a global overview grid if present on disk."""
        candidates: list[Path] = []
        if override_path is not None:
            candidates.append(Path(override_path))
        candidates.extend(
            (
                self.tiles_dir.parent / filename,
                Path(DEM_DIR) / 'hydrosheds_90m' / filename,
                Path(CACHE_DIR) / 'hydrosheds_dem' / filename,
            )
        )
        for cand in candidates:
            if cand.is_file():
                return GlobalElevationGrid(
                    cand,
                    res_deg=res_deg,
                    top_lat=GLOBAL_TOP_LAT,
                    bottom_lat=GLOBAL_BOTTOM_LAT,
                    left_lon=GLOBAL_LEFT_LON,
                    right_lon=GLOBAL_RIGHT_LON,
                )
        return None

    def _get_overview(self, key: str) -> GlobalElevationGrid | None:
        """Return a cached overview grid, loading lazily if newly available."""
        with self._lock:
            if self._overviews[key] is not None:
                return self._overviews[key]
            filename, res_deg = _OVERVIEW_SPECS[key]
            override = (
                GLOBAL_DEM_30S_NPY if key == '30s' else GLOBAL_DEM_15S_NPY
            )
            loaded = self._load_overview_grid(
                filename,
                res_deg,
                override_path=Path(override) if override is not None else None,
            )
            if loaded is not None:
                self._overviews[key] = loaded
                self._lru_cache.clear()
                self._cache_generation += 1
            return loaded

    def get_elevation_tile(
        self, lat_top: int, lon_left: int
    ) -> np.ndarray | None:
        """Load a 5x5-degree 3-arc-second elevation array if present on disk.

        The returned array is a **borrowed read-only memmap view** owned by
        this server. Its backing mmap may be closed when the tile is evicted
        under the open-memmap cap or when :meth:`close` is called; copy the
        array if it must outlive subsequent tile fetches.

        Args:
            lat_top: Northern edge latitude of the 5x5-degree tile (degrees).
            lon_left: Western edge longitude of the 5x5-degree tile (degrees).

        Returns:
            Borrowed read-only ``(6000, 6000)`` memmap array, or ``None`` if
            the tile file does not exist on disk.
        """
        with self._lock:
            if not self._elevation_tiles.has_tile(lat_top, lon_left):
                return None
            arr = self._elevation_tiles.get_tile(lat_top, lon_left)
            self._evict_excess_memmaps(keep_key=(int(lat_top), int(lon_left)))
            return arr

    def sample_elevation(
        self, lats: np.ndarray, lons: np.ndarray, zoom: int = 10
    ) -> np.ndarray:
        """Sample elevation across 30s (``z<=6``), 15s (``z<=9``), and 3s grids.

        Args:
            lats: Array of sample latitudes in decimal degrees.
            lons: Array of sample longitudes in decimal degrees (same shape as
                ``lats``).
            zoom: Slippy-map zoom level controlling overview vs. native 3s
                selection.

        Returns:
            ``float32`` elevation array in meters (same shape as ``lats``),
            with ocean/missing pixels set to ``np.nan``.
        """
        with self._lock:
            if zoom <= _MEDIUM_OVERVIEW_MAX_ZOOM:
                keys = (
                    ('30s', '15s')
                    if zoom <= _COARSE_OVERVIEW_MAX_ZOOM
                    else ('15s', '30s')
                )
                for key in keys:
                    if (grid := self._get_overview(key)) is not None:
                        return grid.sample(lats, lons)
                return np.full(np.asarray(lats).shape, np.nan, dtype=np.float32)

            elev = self._elevation_tiles.sample(lats, lons, strict=False)
            self._evict_excess_memmaps()
            missing = np.isnan(elev)
            if np.any(missing):
                fallback_grid = self._get_overview('15s') or self._get_overview(
                    '30s'
                )
                if fallback_grid is not None:
                    elev = np.where(
                        missing, fallback_grid.sample(lats, lons), elev
                    )
            return elev

    def render_tile(self, z: int, x: int, y: int) -> bytes:
        """Render a single 256x256 RGB PNG hillshade tile for ``(z, x, y)``.

        Args:
            z: Zoom level in ``[0, 22]``.
            x: Tile column index in ``[0, 2**z - 1]``.
            y: Tile row index in ``[0, 2**z - 1]``.

        Returns:
            PNG-encoded 256x256 RGB tile bytes.

        Raises:
            ValueError: If ``(z, x, y)`` are not valid integer tile
                coordinates.
        """
        n_tiles = float(_validate_tile_coords(z, x, y))
        cache_key = (z, x, y)

        if self.max_cache_size > 0:
            with self._lock:
                if (cached := self._lru_cache.get(cache_key)) is not None:
                    self._lru_cache.move_to_end(cache_key)
                    return cached

        min_lat, _, max_lat, _ = _latlon_bounds_unchecked(n_tiles, x, y)
        if max_lat < GLOBAL_BOTTOM_LAT or min_lat > GLOBAL_TOP_LAT:
            return get_blank_tile()

        grid_lons = (
            (x + _PIXEL_CENTERS / _TILE_SIZE_PX) / n_tiles
        ) * 360.0 - 180.0
        merc_y = np.pi * (
            1.0 - 2.0 * (y + _PIXEL_CENTERS / _TILE_SIZE_PX) / n_tiles
        )
        grid_lats = np.degrees(np.arctan(np.sinh(merc_y)))
        mesh_lons, mesh_lats = np.meshgrid(grid_lons, grid_lats)

        with self._lock:
            elev_buffered = self.sample_elevation(mesh_lats, mesh_lons, zoom=z)
            generation = self._cache_generation

        if not np.any(np.isfinite(elev_buffered[1:-1, 1:-1])):
            return get_blank_tile()

        with (
            io.BytesIO() as buf,
            Image.fromarray(
                _shade_tile(elev_buffered, grid_lats, z, n_tiles), mode='RGB'
            ) as img,
        ):
            img.save(buf, format='PNG', optimize=True)
            tile_bytes = buf.getvalue()

        if self.max_cache_size > 0:
            with self._lock:
                if self._cache_generation == generation:
                    if (
                        cache_key not in self._lru_cache
                        and len(self._lru_cache) >= self.max_cache_size
                    ):
                        self._lru_cache.popitem(last=False)
                    self._lru_cache[cache_key] = tile_bytes
                    self._lru_cache.move_to_end(cache_key)

        return tile_bytes


__all__ = [
    'GLOBAL_DEM_15S_NPY',
    'GLOBAL_DEM_30S_NPY',
    'DemTileServer',
    'get_blank_tile',
    'tile_to_latlon_bounds',
]
