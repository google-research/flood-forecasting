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
    """Decode PNG bytes into ``(mode, uint8_array)``."""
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


@pytest.mark.unit
class DemTileServerTest(unittest.TestCase):
    """Unit tests covering Web Mercator projection, hillshade, and safety."""

    def setUp(self) -> None:
        """Create isolated temporary DEM and cache directories."""
        super().setUp()
        self._stack = ExitStack()
        self.addCleanup(self._stack.close)
        self._root = Path(
            self._stack.enter_context(tempfile.TemporaryDirectory())
        )
        self._tiles_dir = _isolate_dem_dirs(self._stack, self._root)

    def test_web_mercator_inverse_projection_pixel_centers(self) -> None:
        """Verify pixel sampling uses exact inverse Web Mercator, not linear."""
        server = self._stack.enter_context(
            DemTileServer(tiles_dir=self._tiles_dir)
        )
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
            expected_merc = math.pi * (1.0 - 2.0 * (y + (px + 0.5) / 256.0) / n)
            expected_lat = math.degrees(math.atan(math.sinh(expected_merc)))
            assert mesh_lons[1, px + 1] == pytest.approx(expected_lon, abs=1e-9)
            assert mesh_lats[px + 1, 1] == pytest.approx(expected_lat, abs=1e-9)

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
        server = self._stack.enter_context(
            DemTileServer(tiles_dir=self._tiles_dir)
        )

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
        assert np.all(arr[:, :128] == np.array([15, 23, 42], dtype=np.uint8))
        # Coastal column 128 matches deep interior column 200 identically.
        assert np.array_equal(arr[:, 128], arr[:, 200])

        # Flat 500m lies 37.5% between stops 350m [155,150,98] and 750m
        # [195,162,105] -> [170.0, 154.5, 100.625] with zero hillshade bias.
        expected_rgb = np.array([170.0, 154.5, 100.625], dtype=np.float32)
        assert np.allclose(arr[100, 200], expected_rgb, atol=1.0)

    def test_hillshade_physical_gradient_scaling(self) -> None:
        """Verify real ground-meter scaling avoids saturating gentle slopes."""
        server = self._stack.enter_context(
            DemTileServer(tiles_dir=self._tiles_dir)
        )

        def _gentle_ramp(
            lats: np.ndarray, lons: np.ndarray, zoom: int = 10
        ) -> np.ndarray:
            del lats, zoom
            # 1% grade (~10m per km) eastward slope around 1000 m.
            return (1000.0 + (lons - lons.min()) * 1110.0).astype(np.float32)

        def _flat_ref(
            lats: np.ndarray, lons: np.ndarray, zoom: int = 10
        ) -> np.ndarray:
            del lons, zoom
            return np.full(lats.shape, 1000.0, dtype=np.float32)

        with mock.patch.object(
            server, 'sample_elevation', side_effect=_flat_ref
        ):
            _, flat_arr = _decode_png(server.render_tile(z=10, x=260, y=388))

        server.close()
        with mock.patch.object(
            server, 'sample_elevation', side_effect=_gentle_ramp
        ):
            _, ramp_arr = _decode_png(server.render_tile(z=10, x=260, y=388))

        diff = abs(
            float(ramp_arr[128, 128].mean()) - float(flat_arr[128, 128].mean())
        )
        # Gentle 1% slope produces mild shading, never saturated +/-70.
        assert 0.5 < diff < 25.0

    def test_halo_only_land_returns_blank_tile(self) -> None:
        """Verify ocean check inspects only the 256x256 interior."""
        server = self._stack.enter_context(
            DemTileServer(tiles_dir=self._tiles_dir)
        )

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
        for bad_size in (-1, -100, True, False):
            with pytest.raises(ValueError, match='max_cache_size'):
                DemTileServer(
                    tiles_dir=self._tiles_dir, max_cache_size=bad_size
                )

        server = self._stack.enter_context(
            DemTileServer(tiles_dir=self._tiles_dir, max_cache_size=0)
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
        # Populate a real 3-arc-second tile covering [35..40, -90..-85].
        tile_3s = np.full((TILE_CELLS, TILE_CELLS), 800, dtype=np.int16)
        np.save(self._tiles_dir / 'n40w090.npy', tile_3s)

        server = self._stack.enter_context(
            DemTileServer(tiles_dir=self._tiles_dir)
        )
        assert server.render_tile(z=2, x=1, y=1) == get_blank_tile()
        assert server.render_tile(z=8, x=65, y=97) == get_blank_tile()
        assert server.render_tile(z=9, x=130, y=194) == get_blank_tile()

        # At z=10, native 3s tile is sampled and renders non-blank relief.
        z10_tile = server.render_tile(z=10, x=260, y=389)
        assert z10_tile != get_blank_tile()

    def test_overview_override_and_local_priority(self) -> None:
        """Verify explicit override beats local dir, which beats CACHE_DIR."""
        global_dir = self._root / 'global_cache' / 'hydrosheds_dem'
        global_dir.mkdir(parents=True, exist_ok=True)
        np.save(
            global_dir / 'hyd_glo_dem_30s.npy',
            np.full((16, 16), 50.0, dtype=np.float32),
        )
        np.save(
            self._tiles_dir.parent / 'hyd_glo_dem_30s.npy',
            np.full((16, 16), 3800.0, dtype=np.float32),
        )

        # Without override, local tiles_dir.parent shadows global CACHE_DIR.
        server_local = self._stack.enter_context(
            DemTileServer(tiles_dir=self._tiles_dir)
        )
        elev_local = server_local.sample_elevation(
            np.array([83.99]), np.array([-179.99]), zoom=2
        )
        assert elev_local[0] == pytest.approx(3800.0)

        # Explicit GLOBAL_DEM_30S_NPY override takes precedence over local dir.
        override_path = self._root / 'override_30s.npy'
        np.save(override_path, np.full((16, 16), 1234.0, dtype=np.float32))
        with mock.patch.object(
            _dem_tile_server, 'GLOBAL_DEM_30S_NPY', override_path
        ):
            server_override = self._stack.enter_context(
                DemTileServer(tiles_dir=self._tiles_dir)
            )
            elev_override = server_override.sample_elevation(
                np.array([83.99]), np.array([-179.99]), zoom=2
            )
            assert elev_override[0] == pytest.approx(1234.0)

    def test_symlinked_overview_npy_is_rejected(self) -> None:
        """Verify symlinked local and override overview ``.npy`` are skipped."""
        secret = self._root / 'outside_dem.npy'
        np.save(secret, np.full((16, 16), 999.0, dtype=np.float32))
        local_link = self._tiles_dir.parent / 'hyd_glo_dem_30s.npy'
        override_link = self._root / 'override_link_30s.npy'
        try:
            local_link.symlink_to(secret)
            override_link.symlink_to(secret)
        except OSError as exc:
            self.skipTest(f'Symlinks unsupported: {exc}')

        with (
            mock.patch.object(
                _dem_tile_server, 'GLOBAL_DEM_30S_NPY', override_link
            ),
            mock.patch.object(
                _dem_tile_server,
                'GlobalElevationGrid',
                wraps=_dem_tile_server.GlobalElevationGrid,
            ) as spy_grid,
        ):
            server = self._stack.enter_context(
                DemTileServer(tiles_dir=self._tiles_dir)
            )
            elev = server.sample_elevation(
                np.array([83.99]), np.array([-179.99]), zoom=2
            )
        spy_grid.assert_not_called()
        assert np.isnan(elev[0])

    def test_empty_dem_dir_does_not_shadow_populated_cache(self) -> None:
        """Verify empty DEM_DIR falls back to populated CACHE_DIR."""
        empty_dem_tiles = (
            self._root
            / 'global_dem'
            / 'hydrosheds_90m'
            / 'elevation_tiles_5deg'
        )
        empty_dem_tiles.mkdir(parents=True, exist_ok=True)
        cache_tiles = (
            self._root
            / 'global_cache'
            / 'hydrosheds_dem'
            / 'elevation_tiles_5deg'
        )
        cache_tiles.mkdir(parents=True, exist_ok=True)
        np.save(
            cache_tiles / 'n40w090.npy',
            np.full((TILE_CELLS, TILE_CELLS), 600, dtype=np.int16),
        )

        server = self._stack.enter_context(DemTileServer())
        assert server.tiles_dir == cache_tiles

    def test_bounded_3s_memmap_eviction_closes_oldest_handles(self) -> None:
        """Verify open 3s tile memmaps are capped and evicted cleanly."""
        for fname, elev_m in (
            ('n40w090.npy', 400),
            ('n40w085.npy', 500),
            ('n40w080.npy', 600),
        ):
            np.save(
                self._tiles_dir / fname,
                np.full((TILE_CELLS, TILE_CELLS), elev_m, dtype=np.int16),
            )

        with mock.patch.object(_dem_tile_server, '_MAX_OPEN_DEM_MEMMAPS', 2):
            server = self._stack.enter_context(
                DemTileServer(tiles_dir=self._tiles_dir)
            )
            first_arr = server.get_elevation_tile(40, -90)
            assert first_arr is not None
            first_mmap = getattr(first_arr, '_mmap', None)
            assert first_mmap is not None
            assert not first_mmap.closed

            # Sampling two additional tiles pushes count past cap=2.
            res_2 = server.sample_elevation(
                np.array([37.5]), np.array([-82.5]), zoom=10
            )
            res_3 = server.sample_elevation(
                np.array([37.5]), np.array([-77.5]), zoom=10
            )
            assert res_2[0] == pytest.approx(500.0)
            assert res_3[0] == pytest.approx(600.0)

            tile_cache = getattr(server._elevation_tiles, '_cache', {})  # noqa: SLF001
            assert len(tile_cache) == 2
            assert (40, -90) not in tile_cache
            assert first_mmap.closed

    def test_close_releases_open_memmaps_and_context_manager(self) -> None:
        """Verify ``close()`` closes overview and 3s numpy memmap handles."""
        np.save(
            self._tiles_dir.parent / 'hyd_glo_dem_30s.npy',
            np.full((16, 16), 400.0, dtype=np.float32),
        )
        np.save(
            self._tiles_dir / 'n40w090.npy',
            np.full((TILE_CELLS, TILE_CELLS), 500, dtype=np.int16),
        )

        with DemTileServer(tiles_dir=self._tiles_dir) as server:
            arr_3s = server.get_elevation_tile(40, -90)
            assert arr_3s is not None
            mmap_3s = getattr(arr_3s, '_mmap', None)
            server.render_tile(z=2, x=1, y=1)

        assert mmap_3s is not None
        assert mmap_3s.closed

    def test_concurrent_multithreaded_tile_fetches(self) -> None:
        """Verify thread-safe concurrent rendering and LRU cache eviction."""
        np.save(
            self._tiles_dir.parent / 'hyd_glo_dem_30s.npy',
            np.linspace(100.0, 2500.0, 32 * 32, dtype=np.float32).reshape(
                (32, 32)
            ),
        )
        server = self._stack.enter_context(
            DemTileServer(tiles_dir=self._tiles_dir, max_cache_size=4)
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
