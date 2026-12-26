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
"""Unit tests for JobManager lifecycle and config policies."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import pytest

from frontend import config as frontend_config
from frontend.config import (
    ensure_directories,
    ensure_flood_forecasting_on_sys_path,
    format_gcs_uri_config_hint,
    resolve_hydrography_paths,
)
from frontend.jobs import (
    JobManager,
    check_current_job_cancelled,
    get_job_manager,
    reset_job_manager,
)

_WAIT_TIMEOUT_S = 5.0


@pytest.mark.unit
class JobManagerLifecycleTest(unittest.TestCase):
    """Verify deterministic JobManager concurrency, bounds, and isolation."""

    def test_init_rejects_bool_and_non_positive_capacities(self) -> None:
        """Verify boolean and non-positive capacities raise ValueError."""
        for kwargs in (
            {'max_workers': True},
            {'max_pending_jobs': True},
            {'max_history': False},
            {'max_workers': 0},
        ):
            with pytest.raises(ValueError, match='integer >= 1'):
                JobManager(**kwargs)  # type: ignore[arg-type]

    def test_async_execution_and_deepcopy_isolation(self) -> None:
        """Verify deterministic completion and deep-copy snapshot isolation."""
        done = threading.Event()
        caller_meta: dict[str, object] = {'tags': ['initial']}

        def sample_task(val: int) -> dict[str, object]:
            return {'status': 'success', 'nested': {'val': val * 2}}

        def wrapped(val: int) -> dict[str, object]:
            try:
                return sample_task(val)
            finally:
                done.set()

        with JobManager(max_workers=2) as manager:
            job_id = manager.submit_job(
                job_type='test_job',
                task_fn=wrapped,
                val=21,
                metadata=caller_meta,
            )
            # Mutate caller metadata after submission.
            caller_meta['tags'] = ['mutated']

            assert done.wait(timeout=_WAIT_TIMEOUT_S)
            # Wait for manager lock update via shutdown after observing result.
            manager.shutdown(wait=True)

            snap = manager.get_job(job_id)
            assert snap is not None
            assert snap['status'] == 'completed'
            assert snap['metadata'] == {'tags': ['initial']}
            assert snap['result'] == {
                'status': 'success',
                'nested': {'val': 42},
            }

            # Mutating returned snapshot must not corrupt stored record.
            snap['metadata']['tags'].append('tampered')
            snap['result']['nested']['val'] = -1
            snap_again = manager.get_job(job_id)
            assert snap_again is not None
            assert snap_again['metadata'] == {'tags': ['initial']}
            assert snap_again['result']['nested']['val'] == 42

            listed = manager.list_jobs(limit=10)
            listed[0]['metadata']['tags'].append('tampered_list')
            after_list = manager.get_job(job_id)
            assert after_list is not None
            assert after_list['metadata'] == {'tags': ['initial']}

    def test_cancel_job_and_cancel_all_set_completed_at(self) -> None:
        """Verify running and queued cancelled jobs record ``completed_at``."""
        started = threading.Event()
        unblock = threading.Event()

        def blocking_task() -> dict[str, object]:
            started.set()
            unblock.wait(timeout=_WAIT_TIMEOUT_S)
            check_current_job_cancelled()
            return {'status': 'success'}

        with JobManager(max_workers=1) as manager:
            running_id = manager.submit_job(
                job_type='historical_extraction',
                task_fn=blocking_task,
            )
            assert started.wait(timeout=_WAIT_TIMEOUT_S)

            queued_id = manager.submit_job(
                job_type='weather_refresh',
                task_fn=blocking_task,
            )

            cancel_running = manager.cancel_job(running_id)
            assert cancel_running is not None
            assert cancel_running['status'] == 'cancelled'
            assert cancel_running['completed_at'] is not None

            cancelled_all = manager.cancel_all_active_jobs()
            assert queued_id in cancelled_all
            unblock.set()
            manager.shutdown(wait=True)

            final_running = manager.get_job(running_id)
            final_queued = manager.get_job(queued_id)
            assert final_running is not None
            assert final_running['status'] == 'cancelled'
            assert final_running['completed_at'] is not None
            assert final_queued is not None
            assert final_queued['status'] == 'cancelled'
            assert final_queued['completed_at'] is not None
            assert final_running['error'] == final_queued['error']

    def test_shutdown_rejects_and_rolls_back_submissions(self) -> None:
        """Verify shutdown rejects new jobs cleanly with no leaked entries."""
        manager = JobManager(max_workers=1)
        manager.shutdown(wait=True)
        with pytest.raises(RuntimeError, match='shut down'):
            manager.submit_job('after_shutdown', lambda: {'status': 'ok'})
        assert manager.list_jobs() == []

    def test_max_pending_jobs_enforced(self) -> None:
        """Verify submitting beyond ``max_pending_jobs`` raises RuntimeError."""
        started = threading.Event()
        release = threading.Event()

        def hold() -> dict[str, object]:
            started.set()
            release.wait(timeout=_WAIT_TIMEOUT_S)
            return {'status': 'ok'}

        with JobManager(max_workers=1, max_pending_jobs=2) as manager:
            manager.submit_job('j1', hold)
            assert started.wait(timeout=_WAIT_TIMEOUT_S)
            manager.submit_job('j2', hold)
            with pytest.raises(RuntimeError, match='Maximum pending jobs'):
                manager.submit_job('j3', hold)
            release.set()

    def test_max_history_pruning_and_list_jobs_clamping(self) -> None:
        """Verify old finished jobs and handles are pruned and limit clamped."""
        with JobManager(max_workers=1, max_history=3) as manager:
            submitted: list[str] = []
            for idx in range(6):
                done = threading.Event()

                def _make_task(
                    val: int, ev: threading.Event
                ) -> dict[str, object]:
                    ev.set()
                    return {'idx': val}

                jid = manager.submit_job(
                    f'job_{idx}',
                    _make_task,
                    idx,
                    done,
                )
                submitted.append(jid)
                assert done.wait(timeout=_WAIT_TIMEOUT_S)

            manager.shutdown(wait=True)
            assert manager.list_jobs(limit=0) == []
            assert manager.list_jobs(limit=-5) == []
            kept = manager.list_jobs(limit=10)
            assert len(kept) == 3
            assert not manager._futures  # noqa: SLF001
            assert not manager._cancel_events  # noqa: SLF001
            assert manager.get_job(submitted[0]) is None
            assert manager.get_job(submitted[-1]) is not None

    def test_worker_exception_sets_failed_status(self) -> None:
        """Verify unhandled worker errors record failed status and timestamp."""

        def failing_task() -> dict[str, object]:
            raise ValueError('bad input')

        with JobManager(max_workers=1) as manager:
            jid = manager.submit_job('failing', failing_task)
            manager.shutdown(wait=True)
            rec = manager.get_job(jid)
            assert rec is not None
            assert rec['status'] == 'failed'
            assert rec['error'] == 'bad input'
            assert rec['completed_at'] is not None

    def test_non_deepcopyable_result_fails_and_cleans_handles(self) -> None:
        """Verify non-deepcopyable task results fail cleanly without leaks."""

        def uncopyable_task() -> dict[str, object]:
            return {'lock': threading.Lock()}

        with JobManager(max_workers=1) as manager:
            jid = manager.submit_job('uncopyable', uncopyable_task)
            manager.shutdown(wait=True)
            rec = manager.get_job(jid)
            assert rec is not None
            assert rec['status'] == 'failed'
            assert rec['error']
            assert rec['completed_at'] is not None
            assert not manager._futures  # noqa: SLF001
            assert not manager._cancel_events  # noqa: SLF001

    def test_reset_job_manager_recreates_singleton(self) -> None:
        """Verify reset_job_manager shuts down and clears the singleton."""
        reset_job_manager()
        try:
            first = get_job_manager()
            assert get_job_manager() is first
            reset_job_manager()
            second = get_job_manager()
            assert second is not first
        finally:
            reset_job_manager()


@pytest.mark.unit
class ConfigPolicyTest(unittest.TestCase):
    """Verify explicit GCS URI opt-in, nested hydrography discovery & safety."""

    def test_default_gcs_uris_opt_in_only(self) -> None:
        """Verify DEFAULT_GCS_* opt-in helper and Tier A config hints."""
        env_var = 'OPENHYDRONET_HYDROATLAS_GCS_URI'
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(env_var, None)
            assert frontend_config._env_uri(env_var) is None  # noqa: SLF001
        with mock.patch.dict(os.environ, {env_var: '   '}, clear=False):
            assert frontend_config._env_uri(env_var) is None  # noqa: SLF001
        with mock.patch.dict(
            os.environ,
            {env_var: ' gs://custom-bucket/hydroatlas '},
            clear=False,
        ):
            assert (
                frontend_config._env_uri(env_var)  # noqa: SLF001
                == 'gs://custom-bucket/hydroatlas'
            )

        for env_key, attr in (
            ('OPENHYDRONET_HYDROATLAS_GCS_URI', 'DEFAULT_GCS_HYDROATLAS_URI'),
            (
                'OPENHYDRONET_ERA5_CLIMATE_GCS_URI',
                'DEFAULT_GCS_ERA5_CLIMATE_URI',
            ),
            ('OPENHYDRONET_CPC_ARCHIVE_URI', 'DEFAULT_GCS_CPC_ARCHIVE_URI'),
            (
                'OPENHYDRONET_IMERG_ARCHIVE_URI',
                'DEFAULT_GCS_IMERG_ARCHIVE_URI',
            ),
            ('OPENHYDRONET_HRES_ARCHIVE_URI', 'DEFAULT_GCS_HRES_ARCHIVE_URI'),
            ('OPENHYDRONET_ERA5_ARCHIVE_URI', 'DEFAULT_GCS_GRIDDED_ERA5_URI'),
        ):
            if not os.environ.get(env_key, '').strip():
                assert getattr(frontend_config, attr) is None

        assert 'gs://open-multimet-public/' in format_gcs_uri_config_hint('CPC')
        hres_hint = format_gcs_uri_config_hint('HRES')
        assert 'gs://open-multimet-public/' in hres_hint
        assert 'pending ECMWF redistribution clearance' in hres_hint
        assert 'open_data/wb2' in hres_hint
        era5_hint = format_gcs_uri_config_hint('era5-land')
        assert 'OPENHYDRONET_ERA5_ARCHIVE_URI' in era5_hint
        assert 'gs://' in era5_hint

    def test_resolve_hydrography_paths_supports_nested_layouts(self) -> None:
        """Verify nested pfaf_level_02 and rglob shapefile discovery."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            merit_local = root / 'river_networks' / 'merit_rivers'
            (merit_local / 'pfaf_level_02').mkdir(parents=True)
            (merit_local / 'pfaf_level_02' / 'riv_pfaf_74.shp').write_bytes(b'')
            hb_local = root / 'hydro_basins' / 'hydrobasins_units'
            (hb_local / 'nested' / 'region').mkdir(parents=True)
            (hb_local / 'nested' / 'region' / 'hybas_na_lev12.shp').write_bytes(
                b''
            )

            with (
                mock.patch.object(
                    frontend_config,
                    'RIVER_NETWORKS_DIR',
                    root / 'river_networks',
                ),
                mock.patch.object(
                    frontend_config, 'HYDRO_BASINS_DIR', root / 'hydro_basins'
                ),
                mock.patch.object(
                    frontend_config,
                    'OPENHYDRONET_MERIT_BASINS_CACHE_DIR',
                    root / 'empty_cache_merit',
                ),
                mock.patch.object(
                    frontend_config,
                    'OPENHYDRONET_HYDROBASINS_CACHE_DIR',
                    root / 'empty_cache_hb',
                ),
            ):
                paths = resolve_hydrography_paths()
                assert paths['merit_rivers_dir'] == merit_local
                assert paths['merit_catchments_dir'] == merit_local
                assert paths['hydrobasins_dir'] == hb_local

    def test_ensure_flood_forecasting_on_sys_path_rejects_file(self) -> None:
        """Verify non-directory file paths return False."""
        with tempfile.TemporaryDirectory() as tmp:
            regular_file = Path(tmp) / 'not_a_dir.txt'
            regular_file.write_text('hello', encoding='utf-8')
            assert (
                ensure_flood_forecasting_on_sys_path(repo_dir=regular_file)
                is False
            )

    def test_ensure_directories_rejects_dangerous_roots(self) -> None:
        """Verify ensure_directories refuses unsafe roots across platforms."""
        for unsafe_root in (
            Path('/'),
            Path.home(),
            Path(tempfile.gettempdir()),
            Path.cwd(),
        ):
            with pytest.raises(ValueError, match='unsafe root'):
                ensure_directories(directories=(unsafe_root,))

        if os.name == 'posix':
            for sys_path in (
                Path('/etc/openhydronet_test'),
                Path('/bin/openhydronet_test'),
            ):
                with pytest.raises(
                    ValueError, match=r'unsafe root|system path'
                ):
                    ensure_directories(directories=(sys_path,))
        elif sys.platform == 'win32':
            win_root = (
                os.environ.get('SYSTEMROOT') or os.environ.get('WINDIR') or ''
            ).strip()
            if win_root:
                with pytest.raises(
                    ValueError, match=r'unsafe root|system path'
                ):
                    ensure_directories(
                        directories=(Path(win_root) / 'openhydronet_test',)
                    )


if __name__ == '__main__':
    unittest.main()
