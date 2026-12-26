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
"""Server-side driver around ``frontend.weather_fetcher.sync``.

``frontend.weather_fetcher.sync`` handles atomic staging, per-model error
isolation, and cross-process ``.sync.lock`` locking while requiring an explicit
``data_dir``. This module adds what the long-running OpenHydroNet server needs
on top of it:

* the frontend data-directory convention (``$OPENHYDRONET_WEATHER_DATA_DIR`` or
  ``~/.cache/openhydronet/weather``);
* an isolated subprocess runner with bounded logging and timeout recovery so
  large download arrays stay out of the HTTP server process;
* a stoppable background daemon thread for periodic forecast checks.

External CLI users should prefer ``python -m frontend.weather_fetcher.cli``
for standalone command-line syncs; ``python -m frontend.weather_sync`` is
retained as the internal subprocess target for the frontend server.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from frontend.config import (
    OPENHYDRONET_WEATHER_CACHE_DIR,
    OPENHYDRONET_WEATHER_DATA_DIR_ENV,
)
from frontend.weather_fetcher.cli import add_common_sync_args, parse_models_arg
from frontend.weather_fetcher.config import SYNC_STATUS_FILE
from frontend.weather_fetcher.sync import (
    current_run_dir as _current_run_dir_core,
)
from frontend.weather_fetcher.sync import (
    read_sync_status as _read_sync_status_core,
)
from frontend.weather_fetcher.sync import (
    require_data_dir,
    sync_all_models,
    sync_lock,
    validate_models,
)
from frontend.weather_fetcher.sync import (
    utc_now_str as _utc_now_str,
)
from frontend.weather_fetcher.sync import (
    write_json_atomic as _write_json_atomic,
)
from openhydronet.utils.safety import (
    is_link_or_junction,
    open_nofollow_regular_fd,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import IO

CHECK_INTERVAL_MINUTES = 60
SUBPROCESS_TIMEOUT_S = 45 * 60
SYNC_LOG_FILE = 'sync.log'

__all__ = [
    'CHECK_INTERVAL_MINUTES',
    'current_run_dir',
    'find_sync_python',
    'is_background_sync_running',
    'read_sync_status',
    'run_sync_subprocess',
    'start_background_sync',
    'stop_background_sync',
    'sync_latest',
    'weather_data_root',
]

logger = logging.getLogger(__name__)

_LOG_ROTATE_BYTES: int = 2 << 20
_MAX_SUBPROCESS_LOG_CHARS: int = 64 << 10
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
_SYNC_PYTHON_PROBE = 'import icechunk, numpy, pystac, scipy, xarray'
_SYNC_PYTHON_PROBE_TIMEOUT_S: int = 120
_SECONDS_PER_MINUTE: float = 60.0
_MISSING_PYTHON_MESSAGE: str = (
    'No Python interpreter able to import icechunk, pystac, scipy'
    ' and xarray was found. Install optional sync dependencies with'
    ' `pip install -e ".[frontend,dynamical]"` or set'
    ' OPENHYDRONET_WEATHER_SYNC_PYTHON.'
)

_SYNC_THREAD_LOCK = threading.Lock()
_SYNC_THREAD: threading.Thread | None = None
_SYNC_STOP_EVENT: threading.Event | None = None


def _resolve_root(root: str | Path | None) -> Path:
    """Validate and resolve the sync data root directory."""
    return require_data_dir(root or weather_data_root())


def _read_sync_status_or_empty(root: Path) -> dict[str, Any]:
    """Read ``sync_status.json``, falling back to ``{}`` if corrupt."""
    status = read_sync_status(root)
    return dict(status) if isinstance(status, Mapping) else {}


def weather_data_root() -> str:
    """Return local-disk root of downloaded runs used by the frontend server.

    ``$OPENHYDRONET_WEATHER_DATA_DIR`` overrides the default of
    ``~/.cache/openhydronet/weather``. Any configured override is validated via
    ``require_data_dir`` so symlinks, parent traversal, and protected system
    roots cannot bypass storage guards.
    """
    env = os.environ.get(OPENHYDRONET_WEATHER_DATA_DIR_ENV, '').strip()
    if env:
        return str(require_data_dir(env))
    return str(OPENHYDRONET_WEATHER_CACHE_DIR)


def current_run_dir(root: str | Path | None = None) -> str | None:
    """Return resolved directory the ``current`` symlink points at."""
    resolved = _current_run_dir_core(root or weather_data_root())
    return str(resolved) if resolved is not None else None


def read_sync_status(root: str | Path | None = None) -> dict[str, Any]:
    """Read ``sync_status.json`` from ``root`` (default: weather_data_root)."""
    return _read_sync_status_core(root or weather_data_root())


def sync_latest(  # noqa: PLR0913
    root: str | Path | None = None,
    models: Sequence[str] | None = None,
    *,
    force: bool = False,
    log: Callable[[str], None] = logger.info,
    catalog: Any = None,  # noqa: ANN401
    open_dataset: Callable[[Any, str], Any] | None = None,
    cpc_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Refresh every selected model whose newest upstream run changed.

    Delegates atomically to ``frontend.weather_fetcher.sync.sync_all_models``,
    sharing its ``.sync.lock`` lockfile, STAC catalog reuse, per-model error
    isolation, and staging cleanup, and records ``check_interval_minutes`` in
    the status payload.

    Args:
        root: Data directory (default ``weather_data_root()``).
        models: Model keys (default ``DEFAULT_SYNC_MODELS``).
        force: Re-download even when the newest run is already published.
        log: Line logger callback.
        catalog: Optional pre-opened STAC catalog (or test stub).
        open_dataset: Optional ``(catalog, dataset_id) -> xr.Dataset`` opener.
        cpc_cache_dir: NOAA PSL CPC NetCDF cache (default ``<root>/cpc_cache``).

    Returns:
        The status written to ``<root>/sync_status.json``; ``last_result`` is
        ``updated``, ``partial``, ``error``, ``up_to_date``, or ``busy``.

    Raises:
        ValueError: If ``root`` is unsafe or ``models`` is invalid.
    """
    resolved_root = _resolve_root(root)
    validated_models = validate_models(models)
    return sync_all_models(
        data_dir=resolved_root,
        models=validated_models,
        force=force,
        log=log,
        catalog=catalog,
        open_dataset=open_dataset,
        cpc_cache_dir=cpc_cache_dir,
        extra_status={'check_interval_minutes': CHECK_INTERVAL_MINUTES},
    )


def find_sync_python() -> str | None:
    """Return interpreter able to import the sync dependencies, or ``None``.

    Candidates, in order: ``$OPENHYDRONET_WEATHER_SYNC_PYTHON``, the running
    interpreter, ``/usr/bin/python3``, and ``python3`` on ``PATH``.
    """
    candidates = [
        os.environ.get('OPENHYDRONET_WEATHER_SYNC_PYTHON'),
        sys.executable,
        '/usr/bin/python3',
        shutil.which('python3'),
    ]
    seen: set[str] = set()
    for python in candidates:
        if not python or python in seen:
            continue
        try:
            if not Path(python).is_file() or not os.access(python, os.X_OK):
                continue
        except OSError:
            continue
        seen.add(python)
        try:
            probe = subprocess.run(  # noqa: S603
                [python, '-c', _SYNC_PYTHON_PROBE],
                capture_output=True,
                timeout=_SYNC_PYTHON_PROBE_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            logger.warning(
                'Timed out probing sync Python interpreter: %s', python
            )
            continue
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0:
            return python
    return None


def _coerce_text(value: str | bytes | None) -> str:
    """Decode subprocess output to ``str``, replacing undecodable bytes."""
    if value is None:
        return ''
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    return value


def _truncate_output(text: str, limit: int = _MAX_SUBPROCESS_LOG_CHARS) -> str:
    """Bound captured subprocess output to ``limit`` characters."""
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    marker = f'\n... [truncated {omitted} chars] ...\n'
    budget = max(0, limit - len(marker))
    head = budget // 2
    tail = budget - head
    if tail == 0:
        return text[:limit]
    return f'{text[:head]}{marker}{text[-tail:]}'


def _file_stamp(path: Path) -> tuple[int, int, int] | None:
    """Return ``(mtime_ns, size, inode)`` for ``path``, or ``None``."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _append_log(root: Path | str, text: str) -> None:
    """Append to ``<root>/<SYNC_LOG_FILE>`` (rotated once past 2 MiB).

    Uses ``open_nofollow_regular_fd`` (``O_NOFOLLOW | O_NONBLOCK`` plus
    ``S_ISREG``) to avoid symlinks, FIFO blocking, and ``lstat`` TOCTOU races.
    """
    path = Path(root) / SYNC_LOG_FILE
    open_flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    fd = open_nofollow_regular_fd(path, flags=open_flags, mode=0o600)
    try:
        if os.fstat(fd).st_size > _LOG_ROTATE_BYTES:
            fd_to_close = fd
            fd = -1
            os.close(fd_to_close)
            rotated = Path(f'{path}.1')
            if is_link_or_junction(rotated):
                raise ValueError(
                    f'Refusing to rotate sync log onto symlink: {rotated}'
                )
            with contextlib.suppress(FileNotFoundError):
                path.replace(rotated)
            fd = open_nofollow_regular_fd(path, flags=open_flags, mode=0o600)
        with os.fdopen(fd, 'a', encoding='utf-8') as f_log:
            fd = -1
            f_log.write(text)
    finally:
        if fd >= 0:
            fd_to_close = fd
            fd = -1
            os.close(fd_to_close)


def _record_subprocess_error(
    resolved_root: Path,
    status_path: Path,
    message: str,
) -> dict[str, Any]:
    """Persist and return an error status payload under ``.sync.lock``."""
    update = {
        'last_check_utc': _utc_now_str(),
        'check_interval_minutes': CHECK_INTERVAL_MINUTES,
        'last_result': 'error',
        'message': message,
    }
    with sync_lock(resolved_root) as acquired:
        status = _read_sync_status_or_empty(resolved_root)
        status.update(update)
        if not acquired:
            logger.warning(
                'Skipping sync_status.json error write while sync lock is'
                ' held in %s.',
                resolved_root,
            )
            return status
        _write_json_atomic(status_path, status)
        return status


def _record_missing_python(resolved_root: Path) -> dict[str, Any]:
    """Ensure ``resolved_root`` exists and record a missing-python error."""
    resolved_root.mkdir(parents=True, exist_ok=True)
    return _record_subprocess_error(
        resolved_root,
        resolved_root / SYNC_STATUS_FILE,
        _MISSING_PYTHON_MESSAGE,
    )


_PIPE_READ_CHUNK_BYTES: int = 8192
_PIPE_JOIN_TIMEOUT_S: float = 5.0
_PROC_TERM_GRACE_S: float = 1.0
_PROC_KILL_WAIT_S: float = 5.0


def _drain_stream_bounded(
    stream: IO[bytes] | None,
    limit: int,
    out: list[str],
) -> None:
    """Drain ``stream`` retaining at most ``limit`` bytes (head + tail)."""
    if stream is None:
        out.append('')
        return
    head_budget = limit // 2
    tail_budget = max(0, limit - head_budget)
    head = bytearray()
    tail = bytearray()
    total = 0
    try:
        while chunk := stream.read(_PIPE_READ_CHUNK_BYTES):
            total += len(chunk)
            if len(head) < head_budget:
                take = min(len(chunk), head_budget - len(head))
                head.extend(chunk[:take])
                chunk = chunk[take:]
            if chunk and tail_budget > 0:
                if len(chunk) >= tail_budget:
                    tail = bytearray(chunk[-tail_budget:])
                else:
                    overflow = len(tail) + len(chunk) - tail_budget
                    if overflow > 0:
                        del tail[:overflow]
                    tail.extend(chunk)
    finally:
        with contextlib.suppress(OSError):
            stream.close()
    if total <= limit:
        out.append(
            (bytes(head) + bytes(tail)).decode('utf-8', errors='replace')
        )
        return
    omitted = total - len(head) - len(tail)
    marker = f'\n... [truncated {omitted} bytes] ...\n'
    out.append(
        head.decode('utf-8', errors='replace')
        + marker
        + tail.decode('utf-8', errors='replace')
    )


def _signal_subprocess(
    proc: subprocess.Popen[bytes],
    *,
    use_process_group: bool,
    force: bool,
) -> None:
    """Send TERM/KILL to ``proc`` (or its POSIX process group) if unreaped."""
    if proc.returncode is not None:
        return
    if use_process_group and proc.pid > 0:
        sig = (
            getattr(signal, 'SIGKILL', signal.SIGTERM)
            if force
            else (signal.SIGTERM)
        )
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            pass
        else:
            return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if force:
            proc.kill()
        else:
            proc.terminate()


def _terminate_subprocess(
    proc: subprocess.Popen[bytes],
    *,
    use_process_group: bool,
) -> None:
    """Terminate (then kill) ``proc`` and its process group, reaping it."""
    if proc.returncode is not None:
        return
    _signal_subprocess(proc, use_process_group=use_process_group, force=False)
    try:
        proc.wait(timeout=_PROC_TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        _signal_subprocess(
            proc, use_process_group=use_process_group, force=True
        )
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=_PROC_KILL_WAIT_S)


def _close_stream_if_drained(
    stream: IO[bytes] | None,
    reader: threading.Thread | None,
    name: str,
) -> None:
    """Close ``stream`` unless an active reader thread may hold its lock."""
    if stream is None:
        return
    if reader is not None and reader.is_alive():
        logger.warning(
            'Subprocess %s reader still active after %.1fs join timeout; '
            'leaving pipe open to avoid blocking.',
            name,
            _PIPE_JOIN_TIMEOUT_S,
        )
        return
    with contextlib.suppress(OSError):
        stream.close()


def _run_bounded_subprocess(
    cmd: Sequence[str],
    *,
    cwd: str,
    timeout: float,
    max_bytes: int = _MAX_SUBPROCESS_LOG_CHARS,
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` draining stdout/stderr pipes with bounded memory."""
    use_process_group = os.name == 'posix'
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        start_new_session=use_process_group,
    )
    out_buf: list[str] = []
    err_buf: list[str] = []
    t_out: threading.Thread | None = None
    t_err: threading.Thread | None = None
    try:
        t_out = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stdout, max_bytes, out_buf),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stderr, max_bytes, err_buf),
            daemon=True,
        )
        t_out.start()
        t_err.start()
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _terminate_subprocess(proc, use_process_group=use_process_group)
            t_out.join(timeout=_PIPE_JOIN_TIMEOUT_S)
            t_err.join(timeout=_PIPE_JOIN_TIMEOUT_S)
            raise subprocess.TimeoutExpired(
                cmd=cmd,
                timeout=timeout,
                output=out_buf[0] if out_buf else '',
                stderr=err_buf[0] if err_buf else '',
            ) from exc
        except BaseException:
            _terminate_subprocess(proc, use_process_group=use_process_group)
            t_out.join(timeout=_PIPE_JOIN_TIMEOUT_S)
            t_err.join(timeout=_PIPE_JOIN_TIMEOUT_S)
            raise
        t_out.join(timeout=_PIPE_JOIN_TIMEOUT_S)
        t_err.join(timeout=_PIPE_JOIN_TIMEOUT_S)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=returncode,
            stdout=out_buf[0] if out_buf else '',
            stderr=err_buf[0] if err_buf else '',
        )
    finally:
        if proc.returncode is None:
            _terminate_subprocess(proc, use_process_group=use_process_group)
        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        _close_stream_if_drained(proc.stdout, t_out, 'stdout')
        _close_stream_if_drained(proc.stderr, t_err, 'stderr')


def run_sync_subprocess(
    root: str | Path | None = None,
    python: str | None = None,
    models: Sequence[str] | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Run one sync in a separate process and return the resulting status."""
    resolved_root_path = _resolve_root(root)
    validated_models = validate_models(models)
    resolved_root = str(resolved_root_path)
    resolved_root_path.mkdir(parents=True, exist_ok=True)
    status_path = resolved_root_path / SYNC_STATUS_FILE

    python = python or find_sync_python()
    if not python:
        return _record_missing_python(resolved_root_path)

    cmd = [python, '-m', 'frontend.weather_sync', '--data-root', resolved_root]
    if validated_models is not None:
        cmd.append(f'--models={",".join(validated_models)}')
    if force:
        cmd.append('--force')
    started = _utc_now_str()
    before_stamp = _file_stamp(status_path)

    try:
        proc = _run_bounded_subprocess(
            cmd,
            cwd=_REPO_ROOT,
            timeout=SUBPROCESS_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        combined = _coerce_text(exc.stdout) + _coerce_text(exc.stderr)
        _append_log(
            resolved_root_path,
            f'\n=== {started} {" ".join(cmd)}'
            f' (timed out after {SUBPROCESS_TIMEOUT_S}s)\n'
            f'{_truncate_output(combined)}',
        )
        logger.exception(
            'Weather sync subprocess timed out after %s seconds',
            SUBPROCESS_TIMEOUT_S,
        )
        return _record_subprocess_error(
            resolved_root_path,
            status_path,
            f'Weather sync subprocess timed out after'
            f' {SUBPROCESS_TIMEOUT_S} seconds.',
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.exception('Weather sync subprocess failed to start')
        return _record_subprocess_error(
            resolved_root_path,
            status_path,
            f'Weather sync subprocess failed: {type(exc).__name__}: {exc}',
        )

    stdout = proc.stdout or ''
    stderr = proc.stderr or ''
    _append_log(
        resolved_root_path,
        f'\n=== {started} {" ".join(cmd)} (exit {proc.returncode})\n'
        f'{_truncate_output(stdout + stderr)}',
    )

    after_stamp = _file_stamp(status_path)
    status = _read_sync_status_or_empty(resolved_root_path)
    child_updated = (
        after_stamp is not None and after_stamp != before_stamp and bool(status)
    )
    if not child_updated:
        if proc.returncode == 0 and after_stamp == before_stamp:
            status.update(
                {
                    'last_check_utc': _utc_now_str(),
                    'check_interval_minutes': CHECK_INTERVAL_MINUTES,
                    'last_result': 'busy',
                    'message': 'Another weather sync is in progress.',
                }
            )
        else:
            stderr_lines = stderr.strip().splitlines()
            detail = (
                stderr_lines[-1]
                if stderr_lines
                else (
                    'Sync subprocess wrote unreadable status file'
                    if proc.returncode == 0
                    else f'Sync subprocess exited with code {proc.returncode}'
                )
            )
            return _record_subprocess_error(
                resolved_root_path, status_path, detail
            )
    return status


def _parse_finite_float(
    raw: float | str,
    name: str,
    *,
    allow_zero: bool = False,
) -> float:
    """Validate that ``raw`` is a finite non-bool float within bounds."""
    valid = not isinstance(raw, bool)
    value = float(raw) if valid else float('nan')
    in_range = value >= 0.0 if allow_zero else value > 0.0
    if not valid or not math.isfinite(value) or not in_range:
        bound = 'non-negative' if allow_zero else 'positive'
        raise ValueError(
            f'{name} must be a finite {bound} number, got {raw!r}.'
        )
    return value


def _parse_positive_interval_s(interval_minutes: float | None) -> float:
    """Validate and convert the sync polling interval to seconds."""
    env_minutes = os.environ.get('OPENHYDRONET_WEATHER_SYNC_MINUTES')
    if interval_minutes is not None:
        raw: float | str = interval_minutes
    elif env_minutes is not None and env_minutes.strip() != '':
        raw = env_minutes.strip()
    else:
        raw = CHECK_INTERVAL_MINUTES
    minutes = _parse_finite_float(raw, 'interval_minutes', allow_zero=False)
    return _SECONDS_PER_MINUTE * minutes


def _background_sync_loop(
    stop_event: threading.Event,
    delay_s: float,
    interval_s: float,
    on_finished: Callable[[], None] | None,
) -> None:
    """Run periodic sync subprocesses until ``stop_event`` is signalled."""
    if stop_event.wait(delay_s):
        return
    python: str | None = None
    while not stop_event.is_set():
        try:
            if python is None:
                python = find_sync_python()
            if python is None:
                status = _record_missing_python(_resolve_root(None))
            else:
                status = run_sync_subprocess(python=python)
            logger.info(
                '[WeatherSync] %s: %s',
                status.get('last_result'),
                status.get('message'),
            )
            if on_finished is not None:
                on_finished()
        except Exception:
            logger.exception('[WeatherSync] Background sync iteration failed')
        if stop_event.wait(interval_s):
            return


def is_background_sync_running() -> bool:
    """Return True when the background sync daemon thread is alive."""
    with _SYNC_THREAD_LOCK:
        return _SYNC_THREAD is not None and _SYNC_THREAD.is_alive()


def stop_background_sync(timeout: float = 5.0) -> None:
    """Signal the background sync daemon thread to stop and wait for exit."""
    global _SYNC_THREAD, _SYNC_STOP_EVENT  # noqa: PLW0603
    with _SYNC_THREAD_LOCK:
        stop_event = _SYNC_STOP_EVENT
        thread = _SYNC_THREAD
    if stop_event is not None:
        stop_event.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=timeout)
    with _SYNC_THREAD_LOCK:
        if _SYNC_THREAD is thread and (thread is None or not thread.is_alive()):
            _SYNC_THREAD = None
            _SYNC_STOP_EVENT = None


def start_background_sync(
    on_finished: Callable[[], None] | None = None,
    interval_minutes: float | None = None,
    first_delay_s: float = 15,
) -> threading.Thread | None:
    """Start the periodic check in a daemon thread (once per process).

    ``OPENHYDRONET_WEATHER_SYNC=0`` disables it;
    ``OPENHYDRONET_WEATHER_SYNC_MINUTES`` or ``interval_minutes`` override
    ``CHECK_INTERVAL_MINUTES``.

    Raises:
        ValueError: If ``interval_minutes`` is not finite and positive, or
          ``first_delay_s`` is not finite and non-negative.
    """
    global _SYNC_THREAD, _SYNC_STOP_EVENT  # noqa: PLW0603
    delay_s = _parse_finite_float(
        first_delay_s, 'first_delay_s', allow_zero=True
    )
    interval_s = _parse_positive_interval_s(interval_minutes)

    with _SYNC_THREAD_LOCK:
        if _SYNC_THREAD is not None and _SYNC_THREAD.is_alive():
            return _SYNC_THREAD
        if os.environ.get('OPENHYDRONET_WEATHER_SYNC', '1') == '0':
            return None

        stop_event = threading.Event()
        thread = threading.Thread(
            target=_background_sync_loop,
            args=(stop_event, delay_s, interval_s, on_finished),
            name='weather-sync',
            daemon=True,
        )
        _SYNC_STOP_EVENT = stop_event
        _SYNC_THREAD = thread
        thread.start()
        return thread


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Synchronise the newest weather model runs into the frontend data'
            ' directory (one pass, then exit).'
        )
    )
    parser.add_argument(
        '--data-root',
        type=str,
        default=None,
        help=(
            'Root directory for downloaded runs (default:'
            ' $OPENHYDRONET_WEATHER_DATA_DIR or'
            ' ~/.cache/openhydronet/weather).'
        ),
    )
    add_common_sync_args(
        parser,
        cpc_help='NOAA PSL CPC NetCDF cache (default: <data-root>/cpc_cache).',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one sync; exit 0 on success, 1 on failure, 2 on bad args."""
    args = _build_parser().parse_args(argv)
    try:
        models = parse_models_arg(args.models)
        result = sync_latest(
            root=args.data_root,
            models=models,
            force=args.force,
            log=lambda msg: sys.stdout.write(f'{msg}\n'),
            cpc_cache_dir=args.cpc_cache_dir,
        )
    except ValueError as exc:
        sys.stderr.write(f'error: {exc}\n')
        sys.stderr.flush()
        return 2
    ok_results = ('updated', 'up_to_date', 'busy')
    return 0 if result.get('last_result') in ok_results else 1


if __name__ == '__main__':
    sys.exit(main())
