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
"""Hermetic tests for server-side weather sync driver and hot reload."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import numpy as np
import pytest
import xarray as xr

from frontend import weather_engine as we
from frontend import weather_sync as ws
from frontend.weather_fetcher.config import N_LAT, N_LON
from frontend.weather_fetcher.sync import _sync_lock, swap_current_symlink

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_MAX_AIFS_LEAD_H = 24
_EXPECTED_PRESSURE_POINT_HPA = 1013.0


def _fake_forecast(
    init_times: Sequence[np.datetime64],
    lead_hours: Sequence[int],
) -> xr.Dataset:
    """Build a 721 x 1440 dynamical.org-schema forecast on the 0.25 deg grid."""
    shape = (len(init_times), len(lead_hours), N_LAT, N_LON)
    precip = np.full(shape, 1.0 / 3600.0, np.float32)
    if int(lead_hours[0]) == 0:
        precip[:, 0] = np.nan
    data: dict[str, tuple[np.ndarray, str]] = {
        'precipitation_surface': (precip, 'kg m-2 s-1'),
        'temperature_2m': (np.full(shape, 12.5, np.float32), 'degree_Celsius'),
        'pressure_reduced_to_mean_sea_level': (
            np.full(shape, 101325.0, np.float32),
            'Pa',
        ),
        'wind_u_10m': (np.full(shape, 3.0, np.float32), 'm s-1'),
        'wind_v_10m': (np.full(shape, -4.0, np.float32), 'm s-1'),
    }
    coords: dict[str, Any] = {
        'init_time': np.array(init_times, dtype='datetime64[ns]'),
        'lead_time': np.array(lead_hours, dtype='timedelta64[h]').astype(
            'timedelta64[ns]'
        ),
        'latitude': np.linspace(90.0, -90.0, N_LAT, dtype=np.float32),
        'longitude': np.linspace(
            -180.0, 180.0, N_LON, endpoint=False, dtype=np.float32
        ),
    }
    dims = ('init_time', 'lead_time', 'latitude', 'longitude')
    return xr.Dataset(
        {k: (dims, v, {'units': u}) for k, (v, u) in data.items()},
        coords=coords,
    )


def _restore_env(name: str, previous: str | None) -> None:
    if previous is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = previous


@pytest.mark.unit
class WeatherSyncDriverTest(unittest.TestCase):
    """Tests ``frontend.weather_sync`` delegation, shared lock, and CLI."""

    def setUp(self) -> None:
        """Create an isolated temporary sync root directory."""
        super().setUp()
        temp_dir = tempfile.TemporaryDirectory(prefix='ohn_weather_sync_')
        self.addCleanup(temp_dir.cleanup)
        self.root = temp_dir.name

    def _sync(
        self,
        models: Sequence[str],
        open_ds: Callable[[Any, str], Any],
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        return ws.sync_latest(
            root=self.root,
            models=models,
            catalog=object(),
            open_dataset=open_ds,
            log=lambda _m: None,
            **kwargs,
        )

    def test_sync_latest_delegates_atomic_sync_and_persists_interval(
        self,
    ) -> None:
        """Verify atomic batch sync, incremental update, and status fields."""
        t0 = np.datetime64('2026-09-29T00:00')
        t1 = np.datetime64('2026-09-29T06:00')
        catalogs = {
            'noaa-gfs-forecast': _fake_forecast([t0], list(range(7))),
            'ecmwf-aifs-single-forecast': _fake_forecast([t0], [0, 6]),
        }
        models = ['noaa_gfs', 'ecmwf_aifs']

        status = self._sync(models, lambda _c, d: catalogs[d])
        assert status['last_result'] == 'updated'
        assert status['errors'] == {}
        assert status['check_interval_minutes'] == ws.CHECK_INTERVAL_MINUTES
        run1 = ws.current_run_dir(self.root)
        assert run1 is not None
        persisted = ws.read_sync_status(self.root)
        assert persisted['check_interval_minutes'] == ws.CHECK_INTERVAL_MINUTES
        assert persisted['last_result'] == 'updated'

        status_same = self._sync(models, lambda _c, d: catalogs[d])
        assert status_same['last_result'] == 'up_to_date'
        assert ws.current_run_dir(self.root) == run1

        catalogs['noaa-gfs-forecast'] = _fake_forecast([t0, t1], list(range(7)))
        status_inc = self._sync(models, lambda _c, d: catalogs[d])
        assert status_inc['last_result'] == 'updated'
        assert status_inc['updated_models'] == ['noaa_gfs']
        run2 = ws.current_run_dir(self.root)
        assert run2 is not None
        assert run2 != run1
        assert Path(run2, 'ecmwf_aifs_precip.bin').exists()

    def test_sync_latest_shares_core_sync_lock(self) -> None:
        """Verify ``sync_latest`` shares ``.sync.lock`` with core sync."""
        calls: list[str] = []
        with _sync_lock(Path(self.root), 1_800_000_000.0) as acquired:
            assert acquired
            status = self._sync(['ecmwf_aifs'], lambda _c, i: calls.append(i))
        assert status['last_result'] == 'busy'
        assert status['check_interval_minutes'] == ws.CHECK_INTERVAL_MINUTES
        assert calls == []
        assert ws.current_run_dir(self.root) is None
        assert not (Path(self.root) / 'sync.lock').exists()

    def test_unknown_model_raises(self) -> None:
        """Verify unknown model keys raise ValueError."""
        with pytest.raises(ValueError, match='Unsupported weather model'):
            self._sync(['graphcast'], lambda _c, _i: None)

    def test_env_data_root_and_removed_legacy_symbols(self) -> None:
        """Verify env override and removal of dead CLI/module artifacts."""
        env_var = 'OPENHYDRONET_WEATHER_DATA_DIR'
        self.addCleanup(_restore_env, env_var, os.environ.get(env_var))
        os.environ[env_var] = self.root
        assert ws.weather_data_root() == str(Path(self.root).resolve())
        assert not hasattr(ws, 'SYNC_INTERVAL_HOURS')
        parser = ws._build_parser()  # noqa: SLF001
        with pytest.raises(SystemExit):
            parser.parse_args(['--fetch-latest'])


@pytest.mark.unit
class WeatherEngineReloadAndFramesTest(unittest.TestCase):
    """Tests hot reload of a new run and world animation frames."""

    def setUp(self) -> None:
        """Set up temporary run directory and isolate WeatherEngine."""
        super().setUp()
        temp_dir = tempfile.TemporaryDirectory(prefix='ohn_weather_engine_')
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)

        saved_dirs = list(we.CANDIDATE_DATA_DIRS)
        saved_warm = os.environ.get('OPENHYDRONET_WEATHER_WARM_CACHE')

        def _restore_engine() -> None:
            we._install_streams(None)  # noqa: SLF001
            we.CANDIDATE_DATA_DIRS[:] = saved_dirs
            _restore_env('OPENHYDRONET_WEATHER_WARM_CACHE', saved_warm)
            we._INITIALIZED = False  # noqa: SLF001

        self.addCleanup(_restore_engine)
        os.environ['OPENHYDRONET_WEATHER_WARM_CACHE'] = '0'
        we.CANDIDATE_DATA_DIRS[:] = [self.root / 'current']
        we._INITIALIZED = False  # noqa: SLF001
        we._install_streams(None)  # noqa: SLF001
        for thread in threading.enumerate():
            if thread.name == 'weather-cache-warmup':
                thread.join(timeout=60)
        we._INITIALIZED = False  # noqa: SLF001

    def _write_run(self, name: str, init_time: str, rain_mmh: float) -> None:
        run = self.root / 'runs' / name
        run.mkdir(parents=True)
        leads = [0, 6, 12, 18, 24]
        plane = (we.N_LAT, we.N_LON)
        precip = np.zeros((len(leads), *plane), np.float16)
        precip[1:, 300:400, 500:700] = rain_mmh
        precip.tofile(run / 'ecmwf_aifs_precip.bin')
        temp = np.full((len(leads), *plane), 15.0, np.float16)
        temp.tofile(run / 'ecmwf_aifs_temp.bin')
        mslp = np.full((len(leads), *plane), 13.0, np.float16)
        mslp.tofile(run / 'ecmwf_aifs_mslp.bin')
        meta = {
            'datasets': {
                'ecmwf_aifs_single_forecast': {
                    'model': 'ecmwf_aifs',
                    'init_time': init_time,
                    'lead_steps': len(leads),
                    'lead_hours': leads,
                    'streams': ['precip', 'temp', 'mslp'],
                    'downloaded_utc': '2026-09-29T20:00:00Z',
                }
            }
        }
        (run / we.RUN_METADATA_FILE).write_text(
            json.dumps(meta), encoding='utf-8'
        )
        swap_current_symlink(self.root, name)

    def test_frames_skip_duplicate_steps_and_reload_picks_up_new_run(
        self,
    ) -> None:
        """Verify frame deduplication and hot reload of new runs."""
        self._write_run('r1', '2026-09-29T00:00:00', 3.0)
        info = we.get_model_data_info('ecmwf_aifs')
        assert info['init_time'] == '2026-09-29T00:00:00Z'
        assert info['max_lead_hours'] == _MAX_AIFS_LEAD_H
        assert 'pressure' in info['real_variables']
        assert info['downloaded_utc'] == '2026-09-29T20:00:00Z'

        index = we.get_frame_index('ecmwf_aifs', 'precipitation')
        assert index['frame_steps'] == [2, 4, 6, 8]
        assert index['step_frames'][:9] == [2, 2, 2, 4, 4, 6, 6, 8, 8]
        assert index['step_frames'][9] is None
        temp_index = we.get_frame_index('ecmwf_aifs', 'temperature')
        assert temp_index['frame_steps'] == [0, 2, 4, 6, 8]

        png = we.generate_weather_frame('ecmwf_aifs', 'precipitation', 3)
        assert png.startswith(b'\x89PNG\r\n\x1a\n')
        width, height, depth, color_type = struct.unpack('!IIBB', png[16:26])
        assert (width, height, depth, color_type) == (
            we.FRAME_SIZE,
            we.FRAME_SIZE,
            8,
            3,
        )
        assert (
            we.generate_weather_frame('ecmwf_aifs', 'precipitation', 4) is png
        )
        pressure_png = we.generate_weather_frame('ecmwf_aifs', 'pressure', 2)
        assert pressure_png.startswith(b'\x89PNG')
        point = we._point_value(  # noqa: SLF001
            'ecmwf_aifs', 'pressure', 6, 0.0, 0.0
        )
        assert point is not None
        assert round(point, 1) == _EXPECTED_PRESSURE_POINT_HPA

        assert not we.reload_if_changed()
        self._write_run('r2', '2026-09-29T12:00:00', 8.0)
        assert we.reload_if_changed()
        assert (
            we.get_model_data_info('ecmwf_aifs')['init_time']
            == '2026-09-29T12:00:00Z'
        )
        assert (
            we.generate_weather_frame('ecmwf_aifs', 'precipitation', 4)
            is not png
        )

    def test_frame_index_rejects_unknown_layers(self) -> None:
        """Verify unknown layers or models raise ValueError."""
        with pytest.raises(ValueError, match='no animation frames'):
            we.get_frame_index('ecmwf_aifs', 'radar')
        with pytest.raises(ValueError, match='Unknown weather model'):
            we.get_frame_index('nope', 'precipitation')


@pytest.mark.unit
class ManualRefreshSubprocessTest(unittest.TestCase):
    """Tests subprocess execution, timeout recovery, logs, and daemon thread."""

    def setUp(self) -> None:
        """Create a temporary root and ensure background sync cleanup."""
        super().setUp()
        temp_dir = tempfile.TemporaryDirectory(prefix='ohn_sync_subproc_')
        self.addCleanup(temp_dir.cleanup)
        self.addCleanup(ws.stop_background_sync)
        self.root = temp_dir.name

    @mock.patch('subprocess.run')
    def test_run_sync_subprocess_args(self, mock_run: mock.MagicMock) -> None:
        """Verify CLI arguments, timeout, and cwd passed to subprocess.run."""
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout='ok\n', stderr=''
        )
        status = ws.run_sync_subprocess(
            python='fake_python',
            models=['ecmwf_hres', 'noaa_gfs'],
            force=True,
            root=self.root,
        )
        assert isinstance(status, dict)
        assert mock_run.called
        cmd = mock_run.call_args.args[0]
        assert cmd[:3] == ['fake_python', '-m', 'frontend.weather_sync']
        assert '--data-root' in cmd
        assert str(Path(self.root).resolve()) in cmd
        assert '--models' in cmd
        assert 'ecmwf_hres,noaa_gfs' in cmd
        assert '--force' in cmd
        expected_repo_root = str(Path(ws.__file__).resolve().parent.parent)
        assert mock_run.call_args.kwargs['cwd'] == expected_repo_root
        assert mock_run.call_args.kwargs['timeout'] == ws.SUBPROCESS_TIMEOUT_S
        assert mock_run.call_args.kwargs['capture_output'] is True

    @mock.patch('subprocess.run')
    def test_run_sync_subprocess_timeout_returns_error_dict(
        self, mock_run: mock.MagicMock
    ) -> None:
        """Verify timeout returns a persisted error dict, never ``False``."""
        mock_run.side_effect = subprocess.TimeoutExpired(
            cmd=['fake_python'],
            timeout=ws.SUBPROCESS_TIMEOUT_S,
            output=b'partial stdout\n',
            stderr=b'hung stderr\n',
        )
        status = ws.run_sync_subprocess(python='fake_python', root=self.root)
        assert isinstance(status, dict)
        assert status is not False
        assert status['last_result'] == 'error'
        assert 'timed out' in status['message']
        persisted = ws.read_sync_status(self.root)
        assert persisted['last_result'] == 'error'
        assert 'timed out' in persisted['message']
        log_text = (Path(self.root) / ws.SYNC_LOG_FILE).read_text(
            encoding='utf-8'
        )
        assert 'timed out' in log_text
        assert 'partial stdout' in log_text

    def test_run_sync_subprocess_missing_python_mentions_extras(self) -> None:
        """Verify missing dependency message includes pip install command."""
        with mock.patch.object(ws, 'find_sync_python', return_value=None):
            status = ws.run_sync_subprocess(root=self.root)
        assert status['last_result'] == 'error'
        assert 'pip install -e ".[frontend,dynamical]"' in status['message']
        assert 'OPENHYDRONET_WEATHER_SYNC_PYTHON' in status['message']

    @mock.patch('subprocess.run')
    def test_run_sync_subprocess_crash_not_masked_within_same_second(
        self, mock_run: mock.MagicMock
    ) -> None:
        """Verify same-second prior status never masks a subprocess crash."""
        fixed_ts = '2026-09-29T12:00:00Z'
        ws._write_json_atomic(  # noqa: SLF001
            Path(self.root) / 'sync_status.json',
            {
                'last_check_utc': fixed_ts,
                'last_result': 'updated',
                'message': 'Prior run',
            },
        )
        mock_run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout='[ecmwf_hres] starting\n',
            stderr='Traceback: boom\n',
        )
        with mock.patch.object(ws, '_utc_now_str', return_value=fixed_ts):
            status = ws.run_sync_subprocess(
                python='fake_python', root=self.root
            )
        assert status['last_result'] == 'error'
        assert status['message'] == 'Traceback: boom'
        persisted = ws.read_sync_status(self.root)
        assert persisted['last_result'] == 'error'
        assert persisted['message'] == 'Traceback: boom'

        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=2, stdout='', stderr=''
        )
        (Path(self.root) / 'sync_status.json').unlink()
        status2 = ws.run_sync_subprocess(python='fake_python', root=self.root)
        assert status2['last_result'] == 'error'
        assert status2['message'] == 'Sync subprocess exited with code 2'

    @mock.patch('subprocess.run')
    def test_run_sync_subprocess_preserves_fresh_child_status(
        self, mock_run: mock.MagicMock
    ) -> None:
        """Verify atomic child status write is detected without sleeping."""
        fixed_ts = '2026-09-29T12:00:00Z'
        ws._write_json_atomic(  # noqa: SLF001
            Path(self.root) / 'sync_status.json',
            {
                'last_check_utc': fixed_ts,
                'last_result': 'up_to_date',
                'message': 'Old status',
            },
        )

        def _child_runs(*_a: object, **_kw: object) -> Any:  # noqa: ANN401
            ws._write_json_atomic(  # noqa: SLF001
                Path(self.root) / 'sync_status.json',
                {
                    'last_check_utc': fixed_ts,
                    'last_result': 'partial',
                    'message': 'Failed midway',
                    'models': {'ecmwf_hres': {'status': 'updated'}},
                },
            )
            return subprocess.CompletedProcess(
                args=[], returncode=1, stdout='', stderr='Traceback: ...'
            )

        mock_run.side_effect = _child_runs
        with mock.patch.object(ws, '_utc_now_str', return_value=fixed_ts):
            status = ws.run_sync_subprocess(
                python='fake_python', root=self.root
            )
        assert status['last_result'] == 'partial'
        assert status['message'] == 'Failed midway'
        assert 'ecmwf_hres' in status.get('models', {})

    @mock.patch('subprocess.run')
    def test_run_sync_subprocess_bounds_logged_output(
        self, mock_run: mock.MagicMock
    ) -> None:
        """Verify very large subprocess output is truncated in sync.log."""
        huge = 'A' * 100_000 + '\nEND_MARKER'
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout=huge, stderr=''
        )
        ws.run_sync_subprocess(python='fake_python', root=self.root)
        log_text = (Path(self.root) / ws.SYNC_LOG_FILE).read_text(
            encoding='utf-8'
        )
        assert len(log_text) < 70_000
        assert 'truncated' in log_text
        assert 'END_MARKER' in log_text

    def test_find_sync_python_handles_timeout_and_oserror(self) -> None:
        """Verify probe exceptions skip failing candidates gracefully."""
        env_var = 'OPENHYDRONET_WEATHER_SYNC_PYTHON'
        self.addCleanup(_restore_env, env_var, os.environ.get(env_var))
        p1 = Path(self.root) / 'py_timeout'
        p2 = Path(self.root) / 'py_oserr'
        p3 = Path(self.root) / 'py_good'
        for p in (p1, p2, p3):
            p.write_text('#!/bin/sh\n', encoding='utf-8')
            p.chmod(0o700)
        os.environ[env_var] = str(p1)

        def _fake_probe(cmd: list[str], **_kw: object) -> Any:  # noqa: ANN401
            if cmd[0] == str(p1):
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=1)
            if cmd[0] == str(p2):
                raise OSError('cannot exec')
            return subprocess.CompletedProcess(args=cmd, returncode=0)

        with (
            mock.patch.object(ws.sys, 'executable', str(p2)),
            mock.patch.object(ws.shutil, 'which', return_value=str(p3)),
            mock.patch('subprocess.run', side_effect=_fake_probe),
            mock.patch.object(
                Path,
                'is_file',
                autospec=True,
                side_effect=lambda self_p: (
                    str(self_p) in {str(p1), str(p2), str(p3)}
                ),
            ),
        ):
            assert ws.find_sync_python() == str(p3)

    def test_append_log_rejects_symlinks(self) -> None:
        """Verify ``_append_log`` refuses to append or rotate via symlinks."""
        victim = Path(self.root) / 'victim.txt'
        victim.write_text('untouched', encoding='utf-8')
        symlink_log = Path(self.root) / ws.SYNC_LOG_FILE
        symlink_log.symlink_to(victim)

        with pytest.raises(OSError, match='non-regular'):
            ws._append_log(self.root, 'injected')  # noqa: SLF001
        assert victim.read_text(encoding='utf-8') == 'untouched'

        # Also reject rotating onto an existing symlink at sync.log.1
        symlink_log.unlink()
        symlink_log.write_bytes(b'x' * (ws._LOG_ROTATE_BYTES + 1))  # noqa: SLF001
        rotated = Path(f'{symlink_log}.1')
        rotated.symlink_to(victim)
        with pytest.raises(OSError, match='symlink'):
            ws._append_log(self.root, 'next')  # noqa: SLF001
        assert victim.read_text(encoding='utf-8') == 'untouched'

    def test_start_background_sync_validates_interval_and_delay(self) -> None:
        """Verify invalid intervals or delays are rejected cleanly."""
        for bad_interval in (0, -5, float('nan'), float('inf'), True):
            with pytest.raises(ValueError, match='interval_minutes'):
                ws.start_background_sync(interval_minutes=bad_interval)
        for bad_delay in (-1.0, float('nan'), float('inf'), False):
            with pytest.raises(ValueError, match='first_delay_s'):
                ws.start_background_sync(first_delay_s=bad_delay)

    def test_background_sync_lifecycle_and_exception_resilience(self) -> None:
        """Verify daemon thread survives errors and stops promptly."""
        sync_env = 'OPENHYDRONET_WEATHER_SYNC'
        self.addCleanup(_restore_env, sync_env, os.environ.get(sync_env))
        os.environ[sync_env] = '1'

        calls = 0
        second_finished = threading.Event()

        def _flaky_subprocess(**_kw: object) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError('transient boom')
            return {'last_result': 'up_to_date', 'message': 'ok'}

        def _on_finished() -> None:
            second_finished.set()

        with (
            mock.patch.object(ws, 'find_sync_python', return_value='fake_py'),
            mock.patch.object(
                ws, 'run_sync_subprocess', side_effect=_flaky_subprocess
            ),
        ):
            thread = ws.start_background_sync(
                on_finished=_on_finished,
                interval_minutes=1e-4,
                first_delay_s=0.0,
            )
            assert thread is not None
            assert ws.is_background_sync_running()
            # Idempotent while alive.
            assert (
                ws.start_background_sync(
                    interval_minutes=1.0, first_delay_s=0.0
                )
                is thread
            )
            assert second_finished.wait(timeout=5.0)
            assert calls >= 2
            ws.stop_background_sync(timeout=5.0)
            assert not ws.is_background_sync_running()
            assert not thread.is_alive()
