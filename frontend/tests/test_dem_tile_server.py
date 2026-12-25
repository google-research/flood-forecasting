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

"""Hermetic unit tests for the HydroSHEDS DEM hillshade tile server."""

from __future__ import annotations

import io
import math
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image

import frontend.dem_tile_server as _dem_tile_server
from frontend.dem_tile_server import (
    DemTileServer,
    get_blank_tile,
    tile_to_latlon_bounds,
)
from openhydronet.multimet.catchment_delineation.config import TILE_CELLS


def _decode_png(png_bytes: bytes) -> tuple[str, np.ndarray]:
    """Decode PNG bytes into `(mode, uint8_array)`."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        return img.mode, np.asarray(img)


def _isolate_dem_dirs(stack: ExitStack, root: Path) -> Path:
    """Patch global DEM_DIR/CACHE_DIR/overrides to isolated empty paths."""
    tiles_dir = root / 'local' / 'elevation_tiles_5deg'
    tiles_dir.mkdir(parents=True, exist_ok=True)
    stack.enter_context(
        mock.patch.object(_dem_tile_server, 'GLOBAL_DEM_30S_NPY', None)
    )
    stack.enter_context(
        mock.patch.object(_dem_tile_server, 'GLOBAL_DEM_15S_NPY', None)
    )
    stack.enter_context(
        mock.patch.object(_dem_tile_server, 'DEM_DIR', root / 'global_dem')
    )
    stack.enter_context(
        mock.patch.object(_dem_tile_server, 'CACHE_DIR', root / 'global_cache')
    )
    return tiles_dir


class DemTileServerTest(unittest.TestCase):
    """Unit tests covering Web Mercator projection, hillshade, and safety."""

    def test_web_mercator_inverse_projection_pixel_centers(self) -> None:
        """Verify pixel sampling uses exact inverse Web Mercator, not linear."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tiles_dir = _isolate_dem_dirs(stack, root)
            server = stack.enter_context(DemTileServer(tiles_dir=tiles_dir))

            captured: list[tuple[np.ndarray, np.ndarray]] = []

            def _fake_sample(
                lats: np.ndarray, lons: np.ndarray, zoom: int = 10
            ) -> np.ndarray:
                del zoom
                captured.append((lats.copy(), lons.copy()))
                # Place a high snowy elevation band at 40.5..41.5 deg N.
                return np.where(
                    (lats >= 40.5) & (lats <= 41.5), 4000.0, 200.0
                ).astype(np.float32)

            with mock.patch.object(
                server, 'sample_elevation', side_effect=_fake_sample
            ):
                tile = server.render_tile(z=2, x=1, y=1)

            assert len(captured) == 1
            mesh_lats, mesh_lons = captured[0]
            assert mesh_lats.shape == (258, 258)

            z, x, y = 2, 1, 1
            n = float(1 << z)
            for px in (0, 64, 128, 192, 255):
                expected_lon = ((x + (px + 0.5) / 256.0) / n) * 360.0 - 180.0
                expected_merc = math.pi * (
                    1.0 - 2.0 * (y + (px + 0.5) / 256.0) / n
                )
                expected_lat = math.degrees(math.atan(math.sinh(expected_merc)))
                assert mesh_lons[1, px + 1] == pytest.approx(
                    expected_lon, abs=1e-9
                )
                assert mesh_lats[px + 1, 1] == pytest.approx(
                    expected_lat, abs=1e-9
                )

            # Mid-tile row 128 at z=2, y=1 is ~40.8 deg N (linear bug ~33.3).
            assert 40.5 < mesh_lats[129, 1] < 41.2

            # Verify bright snowy band lands near row 128, not linear row ~98.
            mode, arr = _decode_png(tile)
            assert mode == 'RGB'
            assert arr.shape == (256, 256, 3)
            assert float(arr[128, 128].mean()) > 200.0
            assert float(arr[98, 128].mean()) < 150.0

    def test_hillshade_flat_ground_neutral_and_no_coastline_cliff(self) -> None:
        """Verify flat land is unshifted and NaN ocean creates no cliff edge."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tiles_dir = _isolate_dem_dirs(stack, root)
            server = stack.enter_context(DemTileServer(tiles_dir=tiles_dir))

            def _coastal_plateau(
                lats: np.ndarray, lons: np.ndarray, zoom: int = 10
            ) -> np.ndarray:
                del lons, zoom
                grid = np.full(lats.shape, 500.0, dtype=np.float32)
                grid[:, :129] = np.nan
                return grid

            with mock.patch.object(
                server, 'sample_elevation', side_effect=_coastal_plateau
            ):
                tile = server.render_tile(z=10, x=260, y=388)

            mode, arr = _decode_png(tile)
            assert mode == 'RGB'
            # Ocean half is exact ocean RGB.
            assert np.all(
                arr[:, :128] == np.array([15, 23, 42], dtype=np.uint8)
            )
            # Coastal column 128 matches deep interior column 200 identically.
            assert np.array_equal(arr[:, 128], arr[:, 200])

            # Flat 500m lies 37.5% between stops 350m [155,150,98] and 750m
            # [195,162,105] -> [170.0, 154.5, 100.625] with zero hillshade bias.
            expected_rgb = np.array([170.0, 154.5, 100.625], dtype=np.float32)
            assert np.allclose(arr[100, 200], expected_rgb, atol=1.0)

    def test_hillshade_physical_gradient_scaling(self) -> None:
        """Verify real ground-meter scaling avoids saturating gentle slopes."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tiles_dir = _isolate_dem_dirs(stack, root)
            server = stack.enter_context(DemTileServer(tiles_dir=tiles_dir))

            def _gentle_ramp(
                lats: np.ndarray, lons: np.ndarray, zoom: int = 10
            ) -> np.ndarray:
                del lats, zoom
                # 1% grade (~10m per km) eastward slope around 1000 m.
                return (1000.0 + (lons - lons.min()) * 1110.0).astype(
                    np.float32
                )

            def _flat_ref(
                lats: np.ndarray, lons: np.ndarray, zoom: int = 10
            ) -> np.ndarray:
                del lons, zoom
                return np.full(lats.shape, 1000.0, dtype=np.float32)

            with mock.patch.object(
                server, 'sample_elevation', side_effect=_flat_ref
            ):
                _, flat_arr = _decode_png(
                    server.render_tile(z=10, x=260, y=388)
                )

            server.close()
            with mock.patch.object(
                server, 'sample_elevation', side_effect=_gentle_ramp
            ):
                _, ramp_arr = _decode_png(
                    server.render_tile(z=10, x=260, y=388)
                )

            diff = abs(
                float(ramp_arr[128, 128].mean())
                - float(flat_arr[128, 128].mean())
            )
            # Gentle 1% slope produces mild shading, never saturated +/-70.
            assert 0.5 < diff < 25.0

    def test_halo_only_land_returns_blank_tile(self) -> None:
        """Verify ocean check inspects only the 256x256 interior."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tiles_dir = _isolate_dem_dirs(stack, root)
            server = stack.enter_context(DemTileServer(tiles_dir=tiles_dir))

            def _halo_only(
                lats: np.ndarray, lons: np.ndarray, zoom: int = 10
            ) -> np.ndarray:
                del lons, zoom
                arr = np.full(lats.shape, np.nan, dtype=np.float32)
                arr[0, 0] = 1200.0
                return arr

            with mock.patch.object(
                server, 'sample_elevation', side_effect=_halo_only
            ):
                tile = server.render_tile(z=10, x=260, y=388)
            assert tile == get_blank_tile()
            blank_mode, blank_arr = _decode_png(get_blank_tile())
            assert blank_mode == 'RGB'
            assert blank_arr.shape == (256, 256, 3)

    def test_invalid_coords_and_cache_size_validation(self) -> None:
        """Verify invalid z/x/y, bools, and max_cache_size are guarded."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tiles_dir = _isolate_dem_dirs(stack, root)

            for bad_size in (-1, -100, True, False):
                with pytest.raises(ValueError, match='max_cache_size'):
                    DemTileServer(tiles_dir=tiles_dir, max_cache_size=bad_size)

            server = stack.enter_context(
                DemTileServer(tiles_dir=tiles_dir, max_cache_size=0)
            )
            # max_cache_size=0 renders cleanly without popitem crash.
            with mock.patch.object(
                server,
                'sample_elevation',
                return_value=np.full((258, 258), 300.0, dtype=np.float32),
            ):
                tile = server.render_tile(z=10, x=260, y=388)
            assert tile.startswith(b'\x89PNG\r\n\x1a\n')

            for z, x, y in (
                (-1, 0, 0),
                (23, 0, 0),
                (True, 0, 0),
                (2, -1, 0),
                (2, 4, 0),
                (2, 0, -1),
                (2, 0, 4),
                (2, False, 0),
                (2, 0, True),
            ):
                with pytest.raises(ValueError, match='Tile'):
                    server.render_tile(z, x, y)  # type: ignore[arg-type]
                with pytest.raises(ValueError, match='Tile'):
                    tile_to_latlon_bounds(z, x, y)  # type: ignore[arg-type]

    def test_low_zoom_without_overviews_never_falls_back_to_3s_tiles(
        self,
    ) -> None:
        """Verify z <= 9 returns blank tile when overviews are absent."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tiles_dir = _isolate_dem_dirs(stack, root)
            # Populate a real 3-arc-second tile covering [35..40, -90..-85].
            tile_3s = np.full((TILE_CELLS, TILE_CELLS), 800, dtype=np.int16)
            np.save(tiles_dir / 'n40w090.npy', tile_3s)

            server = stack.enter_context(DemTileServer(tiles_dir=tiles_dir))
            assert server.render_tile(z=2, x=1, y=1) == get_blank_tile()
            assert server.render_tile(z=8, x=65, y=97) == get_blank_tile()
            assert server.render_tile(z=9, x=130, y=194) == get_blank_tile()

            # At z=10, native 3s tile is sampled and renders non-blank relief.
            z10_tile = server.render_tile(z=10, x=260, y=389)
            assert z10_tile != get_blank_tile()

    def test_local_overview_takes_priority_over_global_cache(self) -> None:
        """Verify `tiles_dir.parent` overview shadows global CACHE_DIR."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tiles_dir = _isolate_dem_dirs(stack, root)

            global_dir = root / 'global_cache' / 'hydrosheds_dem'
            global_dir.mkdir(parents=True, exist_ok=True)
            np.save(
                global_dir / 'hyd_glo_dem_30s.npy',
                np.full((16, 16), 50.0, dtype=np.float32),
            )
            np.save(
                tiles_dir.parent / 'hyd_glo_dem_30s.npy',
                np.full((16, 16), 3800.0, dtype=np.float32),
            )

            server = stack.enter_context(DemTileServer(tiles_dir=tiles_dir))
            elev = server.sample_elevation(
                np.array([83.99]), np.array([-179.99]), zoom=2
            )
            assert elev[0] == pytest.approx(3800.0)

    def test_close_releases_open_memmaps_and_context_manager(self) -> None:
        """Verify `close()` closes overview and 3s numpy memmap handles."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tiles_dir = _isolate_dem_dirs(stack, root)
            np.save(
                tiles_dir.parent / 'hyd_glo_dem_30s.npy',
                np.full((16, 16), 400.0, dtype=np.float32),
            )
            np.save(
                tiles_dir / 'n40w090.npy',
                np.full((TILE_CELLS, TILE_CELLS), 500, dtype=np.int16),
            )

            with DemTileServer(tiles_dir=tiles_dir) as server:
                arr_3s = server.get_elevation_tile(40, -90)
                assert arr_3s is not None
                mmap_3s = getattr(arr_3s, '_mmap', None)
                server.render_tile(z=2, x=1, y=1)

            assert mmap_3s is not None
            assert mmap_3s.closed

    def test_concurrent_multithreaded_tile_fetches(self) -> None:
        """Verify thread-safe concurrent rendering and LRU cache eviction."""
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            tiles_dir = _isolate_dem_dirs(stack, root)
            np.save(
                tiles_dir.parent / 'hyd_glo_dem_30s.npy',
                np.linspace(100.0, 2500.0, 32 * 32, dtype=np.float32).reshape(
                    (32, 32)
                ),
            )
            server = stack.enter_context(
                DemTileServer(tiles_dir=tiles_dir, max_cache_size=4)
            )
            coords = [(4, x, y) for x in range(4) for y in range(4, 8)]

            def _render_one(zxy: tuple[int, int, int]) -> bytes:
                return server.render_tile(*zxy)

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_render_one, coords * 3))

            assert len(results) == len(coords) * 3
            assert all(png.startswith(b'\x89PNG\r\n\x1a\n') for png in results)


if __name__ == '__main__':
    unittest.main()
