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
"""Unit tests for weather_viewer tiles/colormaps, weather_sources, & engine."""

from __future__ import annotations

import dataclasses
import io
import json
import math
import os
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from frontend import weather_engine as we
from frontend import weather_sources as wsrc
from frontend import weather_sync as ws
from frontend.weather_fetcher.config import (
    N_LAT,
    N_LON,
    NUM_STEPS,
    SUPPORTED_VARIABLES,
)
from frontend.weather_fetcher.sync import swap_current_symlink
from frontend.weather_viewer import colormaps, tiles


def _restore_env(name: str, previous: str | None) -> None:
    if previous is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = previous


def _decode_png_rgba(png_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(png_bytes)) as img:
        return np.asarray(img.convert('RGBA'), dtype=np.uint8)


def _synthetic_streams(
    model_key: str = 'ecmwf_aifs',
    leads: list[int] | None = None,
    *,
    precip_val: float = 4.0,
    file_path: str = '/fake/precip.bin',
    mtime_ns: int = 1_000,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    init_time = '2026-09-29T00:00:00Z'
    lead_hours = leads if leads is not None else [0, 6, 12]
    n_steps = len(lead_hours)
    arr = np.full((n_steps, N_LAT, N_LON), precip_val, dtype=np.float16)
    stream_id = f'{model_key}_precip'
    info = {
        stream_id: {
            'model': model_key,
            'stream': 'precip',
            'file': file_path,
            'n_steps': n_steps,
            'lead_hours': lead_hours,
            'archived_run': True,
            'init_time': init_time,
            'downloaded_utc': init_time,
            'title': 'Synthetic',
            'offset': 0.0,
            'mtime_ns': mtime_ns,
        }
    }
    return {stream_id: arr}, info


@pytest.mark.unit
class TilesTest(unittest.TestCase):
    """Tests Web Mercator coordinates, validation, and frame cache safety."""

    def setUp(self) -> None:
        """Reset frame cache before and after each test."""
        super().setUp()
        tiles.clear_frame_cache()
        self.addCleanup(tiles.clear_frame_cache)

    def test_tile_coordinates_web_mercator_pixel_accuracy(self) -> None:
        """Verify exact Web Mercator pixel-centre latitudes and longitudes."""
        lats, lons = tiles.tile_coordinates(0, 0, 0, tile_size=2)
        np.testing.assert_allclose(lons, [-90.0, 90.0], atol=1e-12)
        expected_lat = math.degrees(math.atan(math.sinh(math.pi / 2.0)))
        np.testing.assert_allclose(
            lats, [expected_lat, -expected_lat], atol=1e-12
        )

        # Eastern-northern hemisphere tile at z=1
        lats_ne, lons_ne = tiles.tile_coordinates(1, 1, 0, tile_size=4)
        assert lats_ne.shape == (4,)
        assert lons_ne.shape == (4,)
        assert np.all(lons_ne > 0.0)
        assert np.all(lons_ne < 180.0)
        assert np.all(lats_ne > 0.0)
        assert np.all(lats_ne < tiles.MERCATOR_MAX_LAT)

        f_lats, f_lons = tiles.frame_coordinates()
        assert f_lats.shape == (tiles.FRAME_SIZE,)
        assert f_lons.shape == (tiles.FRAME_SIZE,)
        assert not f_lats.flags.writeable
        assert not f_lons.flags.writeable

    def test_tile_coordinates_and_render_reject_invalid_coords(self) -> None:
        """Verify strict validation of z, x, y, and tile_size."""
        bad_coords = [
            (-1, 0, 0, 256),
            (23, 0, 0, 256),
            (True, 0, 0, 256),
            (1.0, 0, 0, 256),
            (0, -1, 0, 256),
            (0, 1, 0, 256),
            (1, 0, 2, 256),
            (1, False, 0, 256),
            (0, 0, 0, 0),
            (0, 0, 0, -4),
            (0, 0, 0, 513),
            (0, 0, 0, True),
        ]
        for z, x, y, size in bad_coords:
            with pytest.raises(ValueError, match=r'Tile|tile_size'):
                tiles.tile_coordinates(z, x, y, tile_size=size)

        arrays, info = _synthetic_streams()
        for z, x, y in ((-1, 0, 0), (23, 0, 0), (1, 2, 0), (0, 0, True)):
            with pytest.raises(ValueError, match='Tile'):
                tiles.render_raster_tile(
                    arrays, info, 'ecmwf_aifs', 'precipitation', 0, z, x, y
                )

    def test_step_idx_validation_and_no_silent_clamping(self) -> None:
        """Verify invalid step_idx raises and out-of-range never clamps."""
        arrays, info = _synthetic_streams()
        for bad_step in (-5, -1, True, False, 1.5, '0'):
            with pytest.raises(ValueError, match='step_idx'):
                tiles.render_raster_tile(
                    arrays,
                    info,
                    'ecmwf_aifs',
                    'precipitation',
                    bad_step,  # type: ignore[arg-type]
                    0,
                    0,
                    0,
                    strict=False,
                )
            with pytest.raises(ValueError, match='step_idx'):
                tiles.render_weather_frame(
                    arrays,
                    info,
                    'ecmwf_aifs',
                    'precipitation',
                    bad_step,  # type: ignore[arg-type]
                    strict=False,
                )

        # Out-of-range step_idx >= NUM_STEPS raises when strict=True...
        for high_step in (NUM_STEPS, 999):
            with pytest.raises(ValueError, match='step_idx'):
                tiles.render_raster_tile(
                    arrays,
                    info,
                    'ecmwf_aifs',
                    'precipitation',
                    high_step,
                    0,
                    0,
                    0,
                    strict=True,
                )
            with pytest.raises(ValueError, match='step_idx'):
                tiles.render_weather_frame(
                    arrays,
                    info,
                    'ecmwf_aifs',
                    'precipitation',
                    high_step,
                    strict=True,
                )
            # ...and returns transparent/empty when strict=False (never clamps).
            assert (
                tiles.render_raster_tile(
                    arrays,
                    info,
                    'ecmwf_aifs',
                    'precipitation',
                    high_step,
                    0,
                    0,
                    0,
                    strict=False,
                )
                == tiles.transparent_tile()
            )
            assert (
                tiles.render_weather_frame(
                    arrays,
                    info,
                    'ecmwf_aifs',
                    'precipitation',
                    high_step,
                    strict=False,
                )
                == tiles.empty_frame()
            )

    def test_compute_frame_index_empty_and_nonzero_first_lead(self) -> None:
        """Verify empty lead_hours and lead_hours[0] > 0 never crash."""
        _, empty_info = _synthetic_streams(leads=[])
        idx_empty = tiles.compute_frame_index(
            empty_info, 'ecmwf_aifs', 'accumulated_precip', strict=False
        )
        assert idx_empty['data_source'] == 'unavailable'
        assert idx_empty['frame_steps'] == []
        with pytest.raises(FileNotFoundError):
            tiles.compute_frame_index(
                empty_info, 'ecmwf_aifs', 'accumulated_precip', strict=True
            )

        _, shifted_info = _synthetic_streams(leads=[6, 12, 18])
        idx_accum = tiles.compute_frame_index(
            shifted_info, 'ecmwf_aifs', 'accumulated_precip', strict=True
        )
        assert idx_accum['step_frames'][0] is None
        assert idx_accum['step_frames'][1] is None
        assert idx_accum['step_frames'][2] == 2
        assert idx_accum['frame_steps'] == [2, 4, 6]

    def test_frame_cache_mtime_eviction_and_generation_isolation(self) -> None:
        """Verify mtime keying, per-file eviction, and generation guard."""
        arrays_a, info_a = _synthetic_streams(
            model_key='ecmwf_aifs',
            precip_val=1.0,
            file_path='/fake/run_a.bin',
            mtime_ns=100,
        )
        png_v1 = tiles.render_weather_frame(
            arrays_a, info_a, 'ecmwf_aifs', 'precipitation', 2
        )
        assert (
            tiles.render_weather_frame(
                arrays_a, info_a, 'ecmwf_aifs', 'precipitation', 2
            )
            is png_v1
        )

        # Updating mtime_ns (even on the same array object) bypasses old entry.
        arrays_a['ecmwf_aifs_precip'][:] = np.float16(15.0)
        info_a['ecmwf_aifs_precip']['mtime_ns'] = 200
        png_v2 = tiles.render_weather_frame(
            arrays_a, info_a, 'ecmwf_aifs', 'precipitation', 2
        )
        assert png_v2 != png_v1

        # Selective eviction removes only the retired file's cached frames.
        arrays_b, info_b = _synthetic_streams(
            model_key='noaa_gfs',
            precip_val=3.0,
            file_path='/fake/run_b.bin',
            mtime_ns=300,
        )
        png_b = tiles.render_weather_frame(
            arrays_b, info_b, 'noaa_gfs', 'precipitation', 2
        )
        evicted = tiles.evict_frame_cache_for_files(['/fake/run_a.bin'])
        assert evicted >= 1
        assert (
            tiles.render_weather_frame(
                arrays_b, info_b, 'noaa_gfs', 'precipitation', 2
            )
            is png_b
        )

        # Concurrent invalidation during render prevents stale repopulation.
        tiles.clear_frame_cache()
        real_eval = tiles.evaluate_tile_field

        def _eval_with_concurrent_clear(*args: object, **kwargs: object) -> Any:  # noqa: ANN401
            result = real_eval(*args, **kwargs)  # type: ignore[arg-type]
            tiles.clear_frame_cache()
            return result

        with mock.patch.object(
            tiles,
            'evaluate_tile_field',
            side_effect=_eval_with_concurrent_clear,
        ):
            stale_png = tiles.render_weather_frame(
                arrays_b, info_b, 'noaa_gfs', 'precipitation', 2
            )
        assert stale_png.startswith(b'\x89PNG')
        assert len(tiles._FRAME_CACHE) == 0  # noqa: SLF001


@pytest.mark.unit
class ColormapsTest(unittest.TestCase):
    """Tests colormap range alignment, colorbar LUTs, wind, and smoothing."""

    def test_temperature_and_pressure_ranges_aligned_with_config(self) -> None:
        """Verify temp [-40, 45] and pressure [960, 1040] match config."""
        t_min = SUPPORTED_VARIABLES['temperature']['min']
        t_max = SUPPORTED_VARIABLES['temperature']['max']
        assert (t_min, t_max) == (-40.0, 45.0)
        temps = np.array([[t_min, -35.0, t_max]], dtype=np.float32)
        t_rgba = colormaps.colorize_rgba('temperature', temps)
        # -35 C must differ from -40 C (unlike the old [-35, 45] clamp).
        assert not np.array_equal(t_rgba[0, 0], t_rgba[0, 1])
        t_idx, _ = colormaps.colorize_indexed('temperature', temps)
        assert int(t_idx[0, 0]) == 1
        assert int(t_idx[0, 1]) > 1
        assert int(t_idx[0, 2]) == colormaps.TEMP_LEVELS

        p_min = SUPPORTED_VARIABLES['pressure']['min']
        p_max = SUPPORTED_VARIABLES['pressure']['max']
        assert (p_min, p_max) == (960.0, 1040.0)
        pressures = np.array([[960.0, 980.0, 1040.0]], dtype=np.float32)
        p_rgba = colormaps.colorize_rgba(
            'pressure', pressures, draw_isobars=False
        )
        assert int(p_rgba[0, 0, 3]) == 30
        assert int(p_rgba[0, 1, 3]) == 42
        assert int(p_rgba[0, 2, 3]) == 80

    def test_pressure_colorbar_lut_is_stripe_free_continuous_ramp(self) -> None:
        """Verify pressure colorbar LUT renders without white isobar stripes."""
        png = colormaps.render_colorbar_lut_png('pressure', width=256, height=8)
        rgba = _decode_png_rgba(png)
        assert rgba.shape == (8, 256, 4)
        # Every pixel carries the base pressure RGB, never white isobar lines.
        assert np.all(rgba[..., 0] == 14)
        assert np.all(rgba[..., 1] == 165)
        assert np.all(rgba[..., 2] == 233)
        alphas = rgba[0, :, 3].astype(int)
        assert alphas[0] == 30
        assert alphas[-1] == 80
        assert np.all(np.diff(alphas) >= 0)

    def test_render_colorbar_lut_validates_bounds_and_variable(self) -> None:
        """Verify colorbar LUT rejects bad dimensions and unknown variables."""
        with pytest.raises(ValueError, match='Unsupported variable'):
            colormaps.render_colorbar_lut_png('humidity')
        for bad_w in (0, -1, 4097, True, 16.5):
            with pytest.raises(ValueError, match='width'):
                colormaps.render_colorbar_lut_png(
                    'temperature',
                    width=bad_w,  # type: ignore[arg-type]
                )
        for bad_h in (0, -1, 1025, False, 4.5):
            with pytest.raises(ValueError, match='height'):
                colormaps.render_colorbar_lut_png(
                    'temperature',
                    height=bad_h,  # type: ignore[arg-type]
                )
        for var_key in SUPPORTED_VARIABLES:
            png = colormaps.render_colorbar_lut_png(var_key, width=32, height=4)
            assert _decode_png_rgba(png).shape == (4, 32, 4)

    def test_wind_supported_in_colorize_indexed(self) -> None:
        """Verify wind produces non-empty palette indices matching RGBA."""
        wind = np.array([[0.0, 20.0, 40.0, np.nan]], dtype=np.float32)
        idx, palette = colormaps.colorize_indexed('wind', wind)
        assert palette.shape == (colormaps.WIND_LEVELS + 1, 4)
        assert int(idx[0, 0]) == 1
        assert 1 < int(idx[0, 1]) < colormaps.WIND_LEVELS
        assert int(idx[0, 2]) == colormaps.WIND_LEVELS
        assert int(idx[0, 3]) == 0
        # Endpoints match colorize_rgba closely.
        rgba = colormaps.colorize_rgba('wind', wind)
        np.testing.assert_array_equal(palette[idx[0, 0]], rgba[0, 0])
        np.testing.assert_array_equal(palette[idx[0, 2]], rgba[0, 2])

    def test_box_smooth_antimeridian_wrap_and_nan_neutrality(self) -> None:
        """Verify periodic longitude wrap and unbiased NaN boundaries."""
        # Two spikes on opposite ends of the grid (columns 0 and -1) must see
        # each other across the antimeridian seam.
        seam = np.full((5, 8), 1000.0, dtype=np.float32)
        seam[:, 0] = 1009.0
        seam[:, -1] = 1009.0
        smoothed_seam = colormaps._box_smooth(seam)  # noqa: SLF001
        # Each cell in col 0 has 6 neighbors at 1009 (col 0 & col -1) and 3 at
        # 1000 (col 1) -> exact mean 1006.0.
        np.testing.assert_allclose(smoothed_seam[2, 0], 1006.0, atol=1e-5)
        np.testing.assert_allclose(smoothed_seam[2, -1], 1006.0, atol=1e-5)

        # Regional domain surrounded by NaN (like HRRR CONUS) at constant 990
        # hPa must stay 990.0 at every valid cell (never pulled toward 1013.25)
        # and produce zero spurious boundary isobars.
        regional = np.full((10, 10), np.nan, dtype=np.float32)
        regional[2:8, 2:8] = 990.0
        smoothed_reg = colormaps._box_smooth(regional)  # noqa: SLF001
        np.testing.assert_allclose(smoothed_reg[2:8, 2:8], 990.0, atol=1e-5)
        assert np.all(np.isnan(smoothed_reg[:2, :]))
        idx, _ = colormaps.colorize_indexed('pressure', regional)
        isobar_idx = colormaps.PRESSURE_LEVELS + 1
        assert not np.any(idx == isobar_idx)
        assert np.all(idx[:2, :] == 0)


@pytest.mark.unit
class WeatherSourcesTest(unittest.TestCase):
    """Tests WeatherSource immutability, live env config, and Zarr probing."""

    def setUp(self) -> None:
        """Isolate Zarr extent cache and archive URI environment variables."""
        super().setUp()
        wsrc.clear_zarr_extent_cache()
        self.addCleanup(wsrc.clear_zarr_extent_cache)
        for env_var in (
            'OPENHYDRONET_CPC_ARCHIVE_URI',
            'OPENHYDRONET_IMERG_ARCHIVE_URI',
            'OPENHYDRONET_ERA5_ARCHIVE_URI',
            'OPENHYDRONET_HRES_ARCHIVE_URI',
        ):
            self.addCleanup(_restore_env, env_var, os.environ.get(env_var))
            os.environ.pop(env_var, None)

    def test_weather_source_frozen_and_metadata_clarified(self) -> None:
        """Verify frozen dataclass, tuple vars, and consistent km labels."""
        era5 = wsrc.get_weather_source('era5')
        era5_land = wsrc.get_weather_source('era5-land')
        assert isinstance(era5.default_variables, tuple)
        assert era5.resolution == '0.25° (~28 km)'
        assert era5.uri_hint_key == 'ERA5_LAND'
        assert era5_land.uri_hint_key == 'ERA5_LAND'
        with pytest.raises(dataclasses.FrozenInstanceError):
            era5.name = 'mutated'  # type: ignore[misc]

    def test_parse_zarr_metadata_time_extent_and_overflow_guard(self) -> None:
        """Verify valid parsing, malformed inputs, and huge shape[0] guard."""
        valid = json.dumps(
            {
                'metadata': {
                    'time/.zarray': {'shape': [366]},
                    'time/.zattrs': {'units': 'days since 2020-01-01 00:00:00'},
                }
            }
        )
        parsed = wsrc.parse_zarr_metadata_time_extent(valid)
        assert parsed == {
            'start_date': '2020-01-01',
            'end_date': '2020-12-31',
            'n_timesteps': 366,
            'total_years': 1.0,
            'is_dynamic': True,
        }

        huge = json.dumps(
            {
                'metadata': {
                    'time/.zarray': {'shape': [10**12]},
                    'time/.zattrs': {'units': 'days since 2020-01-01'},
                }
            }
        )
        assert wsrc.parse_zarr_metadata_time_extent(huge) is None
        assert wsrc.parse_zarr_metadata_time_extent('') is None
        assert wsrc.parse_zarr_metadata_time_extent('[]') is None
        assert (
            wsrc.parse_zarr_metadata_time_extent(
                json.dumps(
                    {
                        'metadata': {
                            'time/.zarray': {'shape': [True]},
                            'time/.zattrs': {'units': 'days since 2020-01-01'},
                        }
                    }
                )
            )
            is None
        )
        with pytest.raises(json.JSONDecodeError):
            wsrc.parse_zarr_metadata_time_extent('{bad json')

    def test_query_zarr_extent_handles_path_corrupt_huge_and_symlinks(
        self,
    ) -> None:
        """Verify Path support and safe None fallback on corrupt/symlinked."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_store = root / 'good.zarr'
            good_store.mkdir()
            (good_store / '.zmetadata').write_text(
                json.dumps(
                    {
                        'metadata': {
                            'time/.zarray': {'shape': [10]},
                            'time/.zattrs': {'units': 'days since 2024-01-01'},
                        }
                    }
                ),
                encoding='utf-8',
            )
            # Accepts Path directly without AttributeError.
            extent = wsrc.query_zarr_extent(good_store)
            assert extent is not None
            assert extent['start_date'] == '2024-01-01'
            assert extent['end_date'] == '2024-01-10'

            # Corrupt JSON returns None without crashing list_weather_sources.
            corrupt = root / 'corrupt.zarr'
            corrupt.mkdir()
            (corrupt / '.zmetadata').write_text('{broken', encoding='utf-8')
            assert wsrc.query_zarr_extent(corrupt) is None
            os.environ['OPENHYDRONET_CPC_ARCHIVE_URI'] = str(corrupt)
            sources = wsrc.list_weather_sources()
            cpc_entry = next(s for s in sources if s['id'] == 'cpc')
            assert cpc_entry['is_dynamic'] is False

            # Huge shape[0] returns None cleanly.
            huge = root / 'huge.zarr'
            huge.mkdir()
            (huge / '.zmetadata').write_text(
                json.dumps(
                    {
                        'metadata': {
                            'time/.zarray': {'shape': [10**12]},
                            'time/.zattrs': {'units': 'days since 2024-01-01'},
                        }
                    }
                ),
                encoding='utf-8',
            )
            assert wsrc.query_zarr_extent(huge) is None

            # Oversized .zmetadata (> 4 MiB) is rejected.
            oversized = root / 'oversized.zarr'
            oversized.mkdir()
            (oversized / '.zmetadata').write_bytes(
                b' ' * (wsrc._MAX_ZMETADATA_BYTES + 1)  # noqa: SLF001
            )
            assert wsrc.query_zarr_extent(oversized) is None

            # Symlinked .zmetadata and symlinked store directory are rejected.
            sym_meta_store = root / 'sym_meta.zarr'
            sym_meta_store.mkdir()
            (sym_meta_store / '.zmetadata').symlink_to(
                good_store / '.zmetadata'
            )
            assert wsrc.query_zarr_extent(sym_meta_store) is None

            sym_dir = root / 'sym_dir.zarr'
            sym_dir.symlink_to(good_store)
            assert wsrc.query_zarr_extent(sym_dir) is None

            assert wsrc.query_zarr_extent(None) is None
            assert wsrc.query_zarr_extent('gs://bucket/archive.zarr') is None

    def test_live_env_resolution_configured_and_config_hint(self) -> None:
        """Verify live env resolution, configured flag, and config hints."""
        cpc_unconfigured = wsrc.get_weather_source('cpc')
        assert cpc_unconfigured.zarr_path is None
        d_unconf = cpc_unconfigured.to_dict()
        assert d_unconf['configured'] is False
        assert d_unconf['zarr_path'] == ''
        assert 'OPENHYDRONET_CPC_ARCHIVE_URI' in d_unconf['config_hint']

        os.environ['OPENHYDRONET_CPC_ARCHIVE_URI'] = 'gs://custom/cpc.zarr'
        cpc_configured = wsrc.get_weather_source('cpc')
        assert cpc_configured.zarr_path == 'gs://custom/cpc.zarr'
        d_conf = cpc_configured.to_dict()
        assert d_conf['configured'] is True
        assert d_conf['zarr_path'] == 'gs://custom/cpc.zarr'
        assert d_conf['config_hint'] == ''


@pytest.mark.unit
class WeatherEngineTest(unittest.TestCase):
    """Tests weather_engine tiles, probe, wind validation, sync, and reload."""

    def setUp(self) -> None:
        """Isolate WeatherEngine candidate dirs, env vars, and caches."""
        super().setUp()
        temp_dir = tempfile.TemporaryDirectory(prefix='ohn_engine_test_')
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.addCleanup(ws.stop_background_sync)
        self.addCleanup(tiles.clear_frame_cache)

        saved_dirs = list(we.CANDIDATE_DATA_DIRS)
        saved_warm = os.environ.get('OPENHYDRONET_WEATHER_WARM_CACHE')
        saved_data_dir = os.environ.get('OPENHYDRONET_WEATHER_DATA_DIR')

        def _restore_engine() -> None:
            we._install_streams(None)  # noqa: SLF001
            we.CANDIDATE_DATA_DIRS[:] = saved_dirs
            _restore_env('OPENHYDRONET_WEATHER_WARM_CACHE', saved_warm)
            _restore_env('OPENHYDRONET_WEATHER_DATA_DIR', saved_data_dir)
            we._INITIALIZED = False  # noqa: SLF001

        self.addCleanup(_restore_engine)
        os.environ['OPENHYDRONET_WEATHER_WARM_CACHE'] = '0'
        os.environ['OPENHYDRONET_WEATHER_DATA_DIR'] = str(self.root)
        we.CANDIDATE_DATA_DIRS[:] = [self.root / 'current']
        we._INITIALIZED = False  # noqa: SLF001
        we._install_streams(None)  # noqa: SLF001
        for thread in threading.enumerate():
            if thread.name == 'weather-cache-warmup':
                thread.join(timeout=60)
        we._INITIALIZED = False  # noqa: SLF001

    def _write_run(
        self,
        name: str,
        init_time: str = '2026-09-29T00:00:00',
        *,
        include_wind: bool = False,
    ) -> None:
        run = self.root / 'runs' / name
        run.mkdir(parents=True)
        leads = [0, 6, 12]
        plane = (N_LAT, N_LON)
        np.full((len(leads), *plane), 5.0, np.float16).tofile(
            run / 'ecmwf_aifs_precip.bin'
        )
        np.full((len(leads), *plane), 18.0, np.float16).tofile(
            run / 'ecmwf_aifs_temp.bin'
        )
        streams = ['precip', 'temp']
        if include_wind:
            np.full((len(leads), *plane), 3.0, np.float16).tofile(
                run / 'ecmwf_aifs_u10.bin'
            )
            np.full((len(leads), *plane), 4.0, np.float16).tofile(
                run / 'ecmwf_aifs_v10.bin'
            )
            streams.extend(['u10', 'v10'])
        meta = {
            'datasets': {
                'ecmwf_aifs_single_forecast': {
                    'model': 'ecmwf_aifs',
                    'init_time': init_time,
                    'lead_steps': len(leads),
                    'lead_hours': leads,
                    'streams': streams,
                    'downloaded_utc': '2026-09-29T01:00:00Z',
                }
            }
        }
        (run / we.RUN_METADATA_FILE).write_text(
            json.dumps(meta), encoding='utf-8'
        )
        swap_current_symlink(self.root, name)

    def test_generate_raster_tile_and_validation(self) -> None:
        """Verify tile rendering for synced, unsynced, and invalid inputs."""
        self._write_run('r1')
        synced_png = we.generate_raster_tile(
            'ecmwf_aifs', 'precipitation', 2, 0, 0, 0
        )
        rgba = _decode_png_rgba(synced_png)
        assert rgba.shape == (256, 256, 4)
        assert np.any(rgba[..., 3] > 0)

        # Unsynced model and out-of-range step return transparent tile.
        assert (
            we.generate_raster_tile('noaa_gfs', 'precipitation', 2, 0, 0, 0)
            == tiles.transparent_tile()
        )
        assert (
            we.generate_raster_tile('ecmwf_aifs', 'precipitation', 999, 0, 0, 0)
            == tiles.transparent_tile()
        )
        with pytest.raises(ValueError, match='Tile'):
            we.generate_raster_tile('ecmwf_aifs', 'precipitation', 0, 0, 1, 0)
        with pytest.raises(ValueError, match='step_idx'):
            we.generate_raster_tile('ecmwf_aifs', 'precipitation', -1, 0, 0, 0)

    def test_probe_badges_and_exports(self) -> None:
        """Verify probe metadata, corrected AIFS badge, and __all__ hygiene."""
        assert we.MODEL_BADGES['ecmwf_aifs'] == 'AI 10-Day'
        assert callable(we._rate_file_steps)  # noqa: SLF001
        assert '_rate_file_steps' not in we.__all__
        assert not hasattr(we, 'NUM_HOURS')
        assert not hasattr(we, 'VIEWER_STEP_HOURS')

        self._write_run('r1')
        probe = we.get_weather_probe(40.0, -87.0)
        assert probe['models']['ecmwf_aifs']['data_source'] == 'archived_run'
        assert probe['models']['ecmwf_aifs']['badge'] == 'AI 10-Day'
        assert probe['models']['noaa_gfs']['data_source'] == 'unavailable'

    def test_get_wind_vectors_validation_and_utc_valid_time(self) -> None:
        """Verify subsample/step validation even without wind streams."""
        for bad_sub in (0, 5, True, '2'):
            with pytest.raises(ValueError, match='subsample'):
                we.get_wind_vectors(
                    'ecmwf_aifs',
                    step_idx=0,
                    subsample=bad_sub,  # type: ignore[arg-type]
                )
        for bad_step in (-1, NUM_STEPS, 10**12, False):
            with pytest.raises(ValueError, match='step'):
                we.get_wind_vectors(
                    'ecmwf_aifs',
                    step_idx=bad_step,  # type: ignore[arg-type]
                )
        with pytest.raises(ValueError, match='Unknown weather model'):
            we.get_wind_vectors('nope')

        # Missing wind streams return structured unavailable payload.
        self._write_run('r_nowind', init_time='2026-09-29T00:00:00')
        unavail = we.get_wind_vectors('ecmwf_aifs', step_idx=2, subsample=2)
        assert unavail['header']['data_source'] == 'unavailable'
        assert unavail['header']['nx'] == 0
        assert unavail['header']['valid_time'] == '2026-09-29T06:00:00Z'

        # Non-UTC offset init_time is converted to UTC before appending 'Z'.
        offset_run = we._LoadedRun(  # noqa: SLF001
            handles={},
            stream_info={
                'ecmwf_aifs_precip': {
                    'archived_run': True,
                    'init_time': '2026-09-29T02:00:00+02:00',
                    'lead_hours': [0, 6, 12],
                }
            },
            arrays={},
            signature=None,
            directory=None,
        )
        assert (
            we._valid_time_iso(offset_run, 'ecmwf_aifs', 6)  # noqa: SLF001
            == '2026-09-29T06:00:00Z'
        )

        # Synced wind streams return vectors.
        self._write_run('r_wind', include_wind=True)
        assert we.reload_if_changed()
        vectors = we.get_wind_vectors('ecmwf_aifs', step_idx=2, subsample=4)
        assert vectors['header']['data_source'] == 'archived_run'
        assert vectors['header']['nx'] > 0
        assert len(vectors['u']) == (
            vectors['header']['nx'] * vectors['header']['ny']
        )

    def test_get_sync_status_and_reload_if_changed(self) -> None:
        """Verify reload transitions and live sync status reporting."""
        # Uninitialized with no streams returns False (not True).
        assert we.reload_if_changed() is False
        status_empty = we.get_sync_status()
        assert status_empty['last_result'] == 'never'
        assert status_empty['sync_status_found'] is False
        assert status_empty['auto_update'] is False
        assert status_empty['errors'] == {}
        assert status_empty['models'] == {}
        assert status_empty['updated_models'] == []
        assert status_empty['data_dir'] is None

        # Adding a run triggers reload and populates sync status fields.
        self._write_run('r1')
        ws._write_json_atomic(  # noqa: SLF001
            self.root / 'sync_status.json',
            {
                'last_check_utc': '2026-09-29T01:00:00Z',
                'last_success_utc': '2026-09-29T01:00:00Z',
                'last_result': 'partial',
                'message': '1 ok, 1 failed',
                'errors': {'noaa_gfs': 'timeout'},
                'models': {'ecmwf_aifs': {'init_time': '2026-09-29T00:00:00'}},
                'updated_models': ['ecmwf_aifs'],
            },
        )
        assert we.reload_if_changed() is True
        assert we.reload_if_changed() is False
        status = we.get_sync_status()
        assert status['sync_status_found'] is True
        assert status['last_result'] == 'partial'
        assert status['errors'] == {'noaa_gfs': 'timeout'}
        assert status['updated_models'] == ['ecmwf_aifs']
        assert 'ecmwf_aifs' in status['models']
        assert status['data_dir'] == str((self.root / 'runs' / 'r1').resolve())

        # Removing the current symlink unloads the active run.
        (self.root / 'current').unlink()
        assert we.reload_if_changed() is True
        assert we.reload_if_changed() is False
        assert we.get_sync_status()['data_dir'] is None
