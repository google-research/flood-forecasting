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
"""Background job management and async task queue for OpenHydroNet Web."""

from __future__ import annotations

import concurrent.futures
import copy
import logging
import threading
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Self

from frontend.config import DEFAULT_LOCAL_SERVER_URL
from frontend.notifier import send_email_notification

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

logger = logging.getLogger(__name__)

_DEFAULT_MAX_WORKERS = 4
_DEFAULT_MAX_PENDING_JOBS = 64
_DEFAULT_MAX_HISTORY = 500
_MAX_LIST_JOBS_LIMIT = 500
_ACTIVE_STATUSES = frozenset({'queued', 'running'})
_TERMINAL_STATUSES = frozenset({'completed', 'failed', 'cancelled'})

_JOB_THREAD_LOCAL = threading.local()


class JobCancelledError(RuntimeError):
    """Raised when a background job is cancelled by the user."""


def check_current_job_cancelled() -> None:
    """Raise ``JobCancelledError`` if the active thread's job was cancelled."""
    cancel_ev: threading.Event | None = getattr(
        _JOB_THREAD_LOCAL, 'cancel_event', None
    )
    if cancel_ev is not None and cancel_ev.is_set():
        raise JobCancelledError('Background job cancelled by user.')


def _normalize_notify_email(notify_email: str | None) -> str | None:
    """Normalize optional email input, mapping empty/whitespace to ``None``."""
    if notify_email is None or not notify_email.strip():
        return None
    if '\r' in notify_email or '\n' in notify_email:
        return notify_email
    return notify_email.strip()


class JobManager:
    """Manage background processing jobs and completion notifications."""

    def __init__(
        self,
        max_workers: int = _DEFAULT_MAX_WORKERS,
        max_pending_jobs: int = _DEFAULT_MAX_PENDING_JOBS,
        max_history: int = _DEFAULT_MAX_HISTORY,
    ) -> None:
        """Initialize the thread pool and bounded job registry."""
        if max_workers < 1 or max_pending_jobs < 1 or max_history < 1:
            raise ValueError(
                'max_workers, max_pending_jobs, and max_history must be >= 1'
            )
        self.max_workers = max_workers
        self.max_pending_jobs = max_pending_jobs
        self.max_history = max_history
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers
        )
        self._jobs: dict[str, dict[str, Any]] = {}
        self._futures: dict[str, concurrent.futures.Future[Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._closed = False
        self._lock = threading.Lock()

    def __enter__(self) -> Self:
        """Enter the context manager returning this ``JobManager``."""
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        """Shut down the worker pool cleanly on context exit."""
        self.shutdown(wait=True)

    def shutdown(
        self,
        wait: bool = True,  # noqa: FBT001, FBT002
        cancel_futures: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        """Shut down the executor and reject subsequent submissions."""
        with self._lock:
            self._closed = True
            if cancel_futures:
                self._cancel_all_locked()
        self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)

    def submit_job(
        self,
        job_type: str,
        task_fn: Callable[..., dict[str, Any]],
        *args: Any,  # noqa: ANN401
        notify_email: str | None = None,
        metadata: dict[str, Any] | None = None,
        server_url: str = DEFAULT_LOCAL_SERVER_URL,
        **kwargs: Any,  # noqa: ANN401
    ) -> str:
        """Submit ``task_fn`` to run asynchronously on a worker thread."""
        job_id = f'job_{uuid.uuid4().hex[:10]}'
        clean_email = _normalize_notify_email(notify_email)
        job_record: dict[str, Any] = {
            'job_id': job_id,
            'job_type': job_type,
            'status': 'queued',
            'submitted_at': datetime.now(UTC).isoformat(),
            'started_at': None,
            'completed_at': None,
            'notify_email': clean_email,
            'server_url': server_url,
            'metadata': copy.deepcopy(metadata) if metadata is not None else {},
            'result': None,
            'error': None,
            'email_sent': False,
        }
        cancel_ev = threading.Event()

        with self._lock:
            if self._closed:
                raise RuntimeError(
                    'Cannot submit job: JobManager has been shut down.'
                )
            active = sum(
                1
                for r in self._jobs.values()
                if r['status'] in _ACTIVE_STATUSES
            )
            if active >= self.max_pending_jobs:
                raise RuntimeError(
                    'Maximum pending jobs limit '
                    f'({self.max_pending_jobs}) reached.'
                )
            self._jobs[job_id] = job_record
            self._cancel_events[job_id] = cancel_ev
            try:
                fut = self._executor.submit(
                    self._execute_job,
                    job_id,
                    task_fn,
                    args,
                    kwargs,
                    clean_email,
                )
            except Exception:
                self._jobs.pop(job_id, None)
                self._cancel_events.pop(job_id, None)
                raise
            self._futures[job_id] = fut

        logger.info('Submitted background job %s (type=%s)', job_id, job_type)
        return job_id

    def _cleanup_finished_locked(self, job_id: str) -> None:
        """Drop transient handles for a finished job and prune old history."""
        self._futures.pop(job_id, None)
        self._cancel_events.pop(job_id, None)
        finished = [
            (jid, rec)
            for jid, rec in self._jobs.items()
            if rec['status'] in _TERMINAL_STATUSES
        ]
        excess = len(finished) - self.max_history
        if excess <= 0:
            return
        finished.sort(
            key=lambda item: (
                item[1].get('completed_at') or item[1]['submitted_at'],
                item[1]['submitted_at'],
            )
        )
        for old_id, _ in finished[:excess]:
            self._jobs.pop(old_id, None)
            self._futures.pop(old_id, None)
            self._cancel_events.pop(old_id, None)

    def _mark_job_started(
        self, job_id: str
    ) -> tuple[bool, threading.Event | None]:
        """Mark job as running if not already cancelled."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                self._cleanup_finished_locked(job_id)
                return False, None
            cancel_ev = self._cancel_events.get(job_id)
            if job.get('status') == 'cancelled' or (
                cancel_ev is not None and cancel_ev.is_set()
            ):
                job['status'] = 'cancelled'
                job['completed_at'] = (
                    job.get('completed_at') or datetime.now(UTC).isoformat()
                )
                self._cleanup_finished_locked(job_id)
                return False, cancel_ev
            job['status'] = 'running'
            job['started_at'] = datetime.now(UTC).isoformat()
            return True, cancel_ev

    def _record_failure(self, job_id: str, *, status: str, error: str) -> None:
        """Record a terminal cancelled/failed state and clean up handles."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                if status == 'cancelled' or job.get('status') != 'cancelled':
                    job['status'] = status
                    job['error'] = error
                job['completed_at'] = (
                    job.get('completed_at') or datetime.now(UTC).isoformat()
                )
            self._cleanup_finished_locked(job_id)

    def _record_completion(
        self,
        job_id: str,
        result: dict[str, Any],
        notify_email: str | None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Mark job completed under lock and return email snapshots."""
        completed_at = datetime.now(UTC).isoformat()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.get('status') == 'cancelled':
                if job is not None and not job.get('completed_at'):
                    job['completed_at'] = completed_at
                self._cleanup_finished_locked(job_id)
                return None, None
            job['status'] = 'completed'
            job['completed_at'] = completed_at
            job['result'] = copy.deepcopy(result)
            job_snap = copy.deepcopy(job) if notify_email else None
            res_snap = copy.deepcopy(result) if notify_email else None
            self._cleanup_finished_locked(job_id)
            return job_snap, res_snap

    def _dispatch_email(
        self,
        job_id: str,
        notify_email: str,
        job_snap: dict[str, Any],
        res_snap: dict[str, Any],
    ) -> None:
        """Send completion email without letting errors affect job status."""
        try:
            email_sent = send_email_notification(
                to_email=notify_email,
                job_info=job_snap,
                result=res_snap,
                server_url=job_snap.get('server_url'),
            )
        except Exception:
            logger.exception('Email notification failed for job %s', job_id)
            email_sent = False
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job['email_sent'] = email_sent

    def _execute_job(
        self,
        job_id: str,
        task_fn: Callable[..., dict[str, Any]],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        notify_email: str | None,
    ) -> None:
        """Execute the task and dispatch completion email in isolation."""
        can_run, cancel_ev = self._mark_job_started(job_id)
        if not can_run:
            return
        _JOB_THREAD_LOCAL.cancel_event = cancel_ev
        try:
            result = task_fn(*args, **kwargs)
        except JobCancelledError as exc:
            self._record_failure(job_id, status='cancelled', error=str(exc))
            return
        except Exception as exc:
            logger.exception('Background job %s failed', job_id)
            self._record_failure(job_id, status='failed', error=str(exc))
            return
        finally:
            _JOB_THREAD_LOCAL.cancel_event = None

        job_snap, res_snap = self._record_completion(
            job_id, result, notify_email
        )
        if notify_email and job_snap is not None:
            self._dispatch_email(job_id, notify_email, job_snap, res_snap or {})

    def _cancel_job_locked(
        self, job_id: str, now_iso: str
    ) -> dict[str, Any] | None:
        """Cancel a single job while holding ``self._lock``."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        cancel_ev = self._cancel_events.get(job_id)
        if cancel_ev is not None:
            cancel_ev.set()
        fut = self._futures.get(job_id)
        fut_cancelled = (
            fut.cancel() if fut is not None and not fut.done() else False
        )
        if job.get('status') in _ACTIVE_STATUSES:
            job['status'] = 'cancelled'
            job['completed_at'] = now_iso
            job['error'] = 'Cancelled by user'
        elif job.get('status') == 'cancelled' and not job.get('completed_at'):
            job['completed_at'] = now_iso
        snapshot = copy.deepcopy(job)
        if fut_cancelled:
            self._cleanup_finished_locked(job_id)
        return snapshot

    def _cancel_all_locked(self) -> list[str]:
        """Cancel all queued or running jobs while holding ``self._lock``."""
        now_iso = datetime.now(UTC).isoformat()
        active_ids = [
            jid
            for jid, rec in self._jobs.items()
            if rec.get('status') in _ACTIVE_STATUSES
        ]
        for jid in active_ids:
            self._cancel_job_locked(jid, now_iso)
        return active_ids

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        """Cancel a queued or running job and return a deep-copied snapshot."""
        with self._lock:
            return self._cancel_job_locked(
                job_id, datetime.now(UTC).isoformat()
            )

    def cancel_all_active_jobs(self) -> list[str]:
        """Cancel all currently queued or running background jobs."""
        with self._lock:
            return self._cancel_all_locked()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Retrieve a deep-copied snapshot of a job record, or ``None``."""
        with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job is not None else None

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent jobs ordered newest-first with clamped ``limit``."""
        if limit <= 0:
            return []
        capped_limit = min(limit, _MAX_LIST_JOBS_LIMIT)
        with self._lock:
            ordered = sorted(
                self._jobs.values(),
                key=lambda rec: rec['submitted_at'],
                reverse=True,
            )[:capped_limit]
            return [copy.deepcopy(rec) for rec in ordered]


_GLOBAL_JOB_MANAGER: JobManager | None = None
_JOB_MANAGER_INIT_LOCK = threading.Lock()


def get_job_manager() -> JobManager:
    """Return the thread-safe process singleton ``JobManager`` instance."""
    global _GLOBAL_JOB_MANAGER  # noqa: PLW0603
    if _GLOBAL_JOB_MANAGER is None:
        with _JOB_MANAGER_INIT_LOCK:
            if _GLOBAL_JOB_MANAGER is None:
                _GLOBAL_JOB_MANAGER = JobManager()
    return _GLOBAL_JOB_MANAGER
