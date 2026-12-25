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
"""Unit tests for JobManager, email notifier security, and config policies."""

from __future__ import annotations

import os
import smtplib
import ssl
import tempfile
import threading
import unittest
from email.message import EmailMessage
from pathlib import Path
from unittest import mock

import pytest

from frontend import config as frontend_config
from frontend.config import (
    DEFAULT_LOCAL_SERVER_URL,
    HISTORICAL_MASTER_ZARR_NAME,
    ensure_directories,
    format_gcs_uri_config_hint,
    resolve_hydrography_paths,
)
from frontend.jobs import JobManager, check_current_job_cancelled
from frontend.notifier import (
    format_extraction_email,
    send_email,
    send_email_notification,
)

_WAIT_TIMEOUT_S = 5.0


@pytest.mark.unit
class NotifierSecurityAndFormattingTest(unittest.TestCase):
    """Verify email formatting, XSS/URL/header safety, and SMTP transports."""

    def test_format_extraction_email_standard_and_job_types(self) -> None:
        """Verify job-type-aware formatting includes details and safe URLs."""
        zarr_path = str(
            Path(tempfile.gettempdir())
            / 'openhydronet_test'
            / HISTORICAL_MASTER_ZARR_NAME
        )
        job_info = {
            'job_id': 'job_test_12345',
            'server_url': DEFAULT_LOCAL_SERVER_URL,
        }
        result = {
            'status': 'success',
            'weather_source': 'cpc',
            'weather_source_name': 'NOAA CPC Global Precipitation',
            'batch': True,
            'basins_extracted_count': 5,
            'total_basins_in_master': 5,
            'n_timesteps': 16608,
            'start_date': '1979-01-01',
            'end_date': '2024-06-20',
            'master_zarr_path': zarr_path,
            'master_size_mb': 12.45,
        }

        subject, text_body, html_body = format_extraction_email(
            job_info,
            result,
        )

        assert 'Historical Extraction SUCCESS' in subject
        assert 'NOAA CPC Global Precipitation' in subject
        assert 'job_test_12345' in text_body
        assert zarr_path in text_body
        assert '1979-01-01 to 2024-06-20' in text_body
        assert '12.45 MB' in text_body
        assert 'job_test_12345' in html_body
        assert DEFAULT_LOCAL_SERVER_URL in html_body

        subj_train, _, html_train = format_extraction_email(
            {'job_id': 'job_train_1', 'job_type': 'model_training'},
            {'status': 'completed'},
        )
        assert 'Model Training COMPLETED' in subj_train
        assert 'Model Training' in html_train

        subj_custom, _, html_custom = format_extraction_email(
            {'job_id': 'job_lbl_1', 'label': 'Regional Forecast'},
            {'status': 'completed'},
        )
        assert 'Regional Forecast COMPLETED' in subj_custom
        assert 'Regional Forecast' in html_custom

        subj_default, _, _ = format_extraction_email(
            {'job_id': 'job_gen_1'}, {}
        )
        assert 'Background Job COMPLETED' in subj_default

    def test_format_extraction_email_escapes_html_xss(self) -> None:
        """Verify dynamic HTML fields escape script tags and quotes."""
        payload = '<script>alert("xss")</script>'
        job_info = {
            'job_id': f'id_{payload}',
            'label': f'Job {payload}',
            'error': payload,
        }
        result = {
            'status': 'failed',
            'weather_source_name': payload,
            'master_zarr_path': f'/data/{payload}.zarr',
            'error': payload,
        }

        _, _, html_body = format_extraction_email(job_info, result)
        assert '<script>' not in html_body
        assert '&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;' in (
            html_body
        )

    def test_format_extraction_email_rejects_unsafe_server_urls(self) -> None:
        """Verify javascript: and data: server URLs are omitted."""
        for bad_url in (
            'javascript:alert(1)',
            'JAVASCRIPT:alert(1)',
            'data:text/html,<script>alert(1)</script>',
            'http://example.com\r\nInjected: yes',
            'ftp://example.com/app',
        ):
            _, text_body, html_body = format_extraction_email(
                {'job_id': 'job_1', 'server_url': bad_url},
                {'status': 'completed'},
            )
            assert 'javascript:' not in html_body.lower()
            assert 'data:text/html' not in html_body.lower()
            assert 'href=' not in html_body
            assert bad_url not in text_body

        _, _, html_override = format_extraction_email(
            {'job_id': 'job_2', 'server_url': 'https://safe.example.com'},
            {'status': 'completed'},
            server_url='javascript:alert(1)',
        )
        assert 'href=' not in html_override

    def test_rejects_header_and_multi_recipient_email_injection(self) -> None:
        """Verify strict email validation blocks injection payloads."""
        bad_addresses = (
            '',
            'not-an-email',
            'user @example.com',
            ' user@example.com',
            'a@b@c.com',
            'a@example.com,b@example.com',
            'a@example.com;b@example.com',
            'user@example.com\r\nBcc: evil@example.com',
            'user@example.com\n',
            'user@example.com\x00',
            'user\x85@example.com',
            '.leadingdot@example.com',
            'double..dot@example.com',
        )
        with mock.patch('smtplib.SMTP') as mock_smtp:
            for bad in bad_addresses:
                assert not send_email(bad, 'Subject', 'Body')
                assert not send_email(
                    'ok@example.com', 'Subject', 'Body', sender_email=bad
                )
            mock_smtp.assert_not_called()

    @mock.patch('smtplib.SMTP')
    def test_send_email_sanitizes_subject_and_uses_starttls(
        self,
        mock_smtp: mock.MagicMock,
    ) -> None:
        """Verify STARTTLS default, login, EmailMessage, and safe subject."""
        mock_client = mock.MagicMock()
        mock_smtp.return_value.__enter__.return_value = mock_client

        env = {
            'SMTP_HOST': 'smtp.example.com',
            'SMTP_USER': 'mailer',
            'SMTP_PASSWORD': 'secret-value',
            'SMTP_FROM': 'noreply@example.com',
        }
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop('SMTP_PORT', None)
            os.environ.pop('SMTP_USE_TLS', None)
            ok = send_email(
                to_email='user@example.com',
                subject='Report\r\nBcc: evil@example.com\x00',
                text_body='Plain body',
                html_body='<p>HTML body</p>',
            )

        assert ok is True
        mock_smtp.assert_called_once_with('smtp.example.com', 587, timeout=10)
        mock_client.starttls.assert_called_once()
        tls_ctx = mock_client.starttls.call_args.kwargs['context']
        assert isinstance(tls_ctx, ssl.SSLContext)
        mock_client.login.assert_called_once_with('mailer', 'secret-value')
        mock_client.send_message.assert_called_once()

        sent_msg = mock_client.send_message.call_args.args[0]
        assert isinstance(sent_msg, EmailMessage)
        assert sent_msg['To'] == 'user@example.com'
        assert sent_msg['From'] == 'noreply@example.com'
        assert sent_msg.get('Bcc') is None
        assert '\r' not in sent_msg['Subject']
        assert '\n' not in sent_msg['Subject']
        assert '\x00' not in sent_msg['Subject']

    @mock.patch('smtplib.SMTP_SSL')
    def test_send_email_ssl_mode_and_plain_port_25(
        self,
        mock_smtp_ssl: mock.MagicMock,
    ) -> None:
        """Verify SMTP_SSL transport and explicit non-TLS port 25."""
        mock_ssl_client = mock.MagicMock()
        mock_smtp_ssl.return_value.__enter__.return_value = mock_ssl_client

        with mock.patch.dict(
            os.environ,
            {'SMTP_HOST': 'smtp.example.com', 'SMTP_USE_TLS': 'ssl'},
            clear=False,
        ):
            os.environ.pop('SMTP_PORT', None)
            os.environ.pop('SMTP_USER', None)
            assert send_email('user@example.com', 'Hi', 'Body') is True
        assert mock_smtp_ssl.call_args.args[:2] == ('smtp.example.com', 465)

        with (
            mock.patch('smtplib.SMTP') as mock_smtp,
            mock.patch.dict(
                os.environ,
                {
                    'SMTP_HOST': 'localhost',
                    'SMTP_PORT': '25',
                    'SMTP_USE_TLS': 'none',
                },
                clear=False,
            ),
        ):
            os.environ.pop('SMTP_USER', None)
            mock_plain = mock.MagicMock()
            mock_smtp.return_value.__enter__.return_value = mock_plain
            assert send_email_notification(
                'user@example.com',
                {'job_id': 'job_123'},
                {'status': 'success', 'weather_source': 'era5'},
            )
            mock_smtp.assert_called_once_with('localhost', 25, timeout=10)
            mock_plain.starttls.assert_not_called()
            mock_plain.send_message.assert_called_once()

    def test_send_email_handles_malformed_env_and_smtp_errors(self) -> None:
        """Verify malformed SMTP env vars and transport errors return False."""
        bad_envs = (
            {'SMTP_PORT': 'not-a-number'},
            {'SMTP_PORT': '70000'},
            {'SMTP_PORT': '0'},
            {'SMTP_USE_TLS': 'invalid_mode'},
            {'SMTP_FROM': 'bad\r\n@example.com'},
        )
        with mock.patch('smtplib.SMTP') as mock_smtp:
            for env in bad_envs:
                with mock.patch.dict(os.environ, env, clear=False):
                    assert not send_email('user@example.com', 'Hi', 'Body')
            mock_smtp.assert_not_called()

        with (
            mock.patch(
                'smtplib.SMTP',
                side_effect=smtplib.SMTPConnectError(421, b'unavailable'),
            ),
            mock.patch.dict(
                os.environ,
                {'SMTP_HOST': 'smtp.example.com', 'SMTP_USE_TLS': 'starttls'},
                clear=False,
            ),
        ):
            os.environ.pop('SMTP_PORT', None)
            assert not send_email('user@example.com', 'Hi', 'Body')


@pytest.mark.unit
class JobManagerLifecycleTest(unittest.TestCase):
    """Verify deterministic JobManager concurrency, bounds, and isolation."""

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
            assert manager.get_job(job_id)['metadata'] == {'tags': ['initial']}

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

    def test_whitespace_notify_email_and_notifier_exception_isolation(
        self,
    ) -> None:
        """Verify blank emails are skipped and email errors don't fail jobs."""
        with (
            mock.patch(
                'frontend.jobs.send_email_notification',
                side_effect=RuntimeError('smtp boom'),
            ) as mock_notify,
            JobManager(max_workers=2) as manager,
        ):
            blank_id = manager.submit_job(
                'blank_email',
                lambda: {'status': 'success'},
                notify_email='   \t  ',
            )
            boom_id = manager.submit_job(
                'boom_email',
                lambda: {'status': 'success', 'value': 7},
                notify_email='user@example.com',
            )
            manager.shutdown(wait=True)

            blank_job = manager.get_job(blank_id)
            assert blank_job is not None
            assert blank_job['notify_email'] is None
            assert blank_job['status'] == 'completed'
            assert blank_job['email_sent'] is False

            boom_job = manager.get_job(boom_id)
            assert boom_job is not None
            assert boom_job['status'] == 'completed'
            assert boom_job['result'] == {'status': 'success', 'value': 7}
            assert boom_job['email_sent'] is False
            mock_notify.assert_called_once()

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
        assert 'open-multimet-public' not in format_gcs_uri_config_hint('HRES')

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

    def test_ensure_directories_rejects_dangerous_roots(self) -> None:
        """Verify ensure_directories refuses filesystem and system roots."""
        with pytest.raises(ValueError, match='unsafe root'):
            ensure_directories(directories=(Path('/'),))
        with pytest.raises(ValueError, match=r'unsafe root|system path'):
            ensure_directories(directories=(Path('/etc/openhydronet_test'),))


if __name__ == '__main__':
    unittest.main()
