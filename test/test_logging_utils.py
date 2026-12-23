# Copyright 2025 Google LLC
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

"""Unit tests for googlehydrology.utils.logging_utils and run_scheduler."""

import logging
import subprocess
import sys
from pathlib import Path

import pytest

from googlehydrology import run_scheduler
from googlehydrology.utils import logging_utils
from googlehydrology.utils.logging_utils import (
    WarningOnceFilter,
    get_git_hash,
    save_git_diff,
    setup_logging,
)


@pytest.mark.unit
def test_warning_once_filter():
    filt = WarningOnceFilter()
    record1 = logging.LogRecord(
        'test', logging.WARNING, 'test.py', 10, 'duplicate msg', (), None
    )
    record2 = logging.LogRecord(
        'test', logging.WARNING, 'test.py', 10, 'duplicate msg', (), None
    )
    record_info = logging.LogRecord(
        'test', logging.INFO, 'test.py', 10, 'info msg', (), None
    )

    assert filt.filter(record1) is True
    assert filt.filter(record2) is False
    assert filt.filter(record_info) is True


@pytest.mark.unit
def test_get_git_hash():
    git_hash = get_git_hash()
    assert git_hash is None or isinstance(git_hash, str)


@pytest.mark.unit
def test_setup_logging(tmp_path: Path):
    log_file = tmp_path / 'test_run.log'
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    try:
        for h in original_handlers:
            root_logger.removeHandler(h)

        setup_logging(
            log_file=str(log_file),
            level=logging.INFO,
            print_warnings_once=True,
        )
        logging.info('Test log line')
        for h in root_logger.handlers:
            h.flush()

        assert log_file.exists()
        content = log_file.read_text(encoding='utf-8')
        assert 'Test log line' in content or 'initialized' in content
    finally:
        for h in list(root_logger.handlers):
            h.close()
            root_logger.removeHandler(h)
        for h in original_handlers:
            root_logger.addHandler(h)


@pytest.mark.unit
@pytest.mark.parametrize('git_kind', ['dir', 'file'])
def test_get_project_git_root_matches_checkout_and_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_kind: str
) -> None:
    """Return repo root for both clone (.git dir) and worktree (.git file)."""
    repo = tmp_path / 'repo'
    fake_file = repo / 'googlehydrology' / 'utils' / 'logging_utils.py'
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text('# stub\n', encoding='utf-8')
    if git_kind == 'dir':
        (repo / '.git').mkdir()
    else:
        (repo / '.git').write_text('gitdir: /elsewhere\n', encoding='utf-8')

    monkeypatch.setattr(logging_utils, '__file__', str(fake_file))
    assert logging_utils._get_project_git_root() == repo.resolve()


@pytest.mark.unit
def test_git_helpers_ignore_venv_and_symlinked_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Block parent-repo escape from .venv installs and symlinked .git dirs."""
    user_repo = tmp_path / 'user_repo'
    (user_repo / '.git').mkdir(parents=True)
    fake_file = (
        user_repo
        / '.venv'
        / 'Lib'
        / 'site-packages'
        / 'googlehydrology'
        / 'utils'
        / 'logging_utils.py'
    )
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text('# stub\n', encoding='utf-8')

    monkeypatch.setattr(logging_utils, '__file__', str(fake_file))
    assert logging_utils._get_project_git_root() is None
    assert get_git_hash() is None

    run_dir = tmp_path / 'run_dir'
    run_dir.mkdir()
    save_git_diff(run_dir)
    assert list(run_dir.glob('*.diff')) == []

    if sys.platform != 'win32':
        sym_repo = tmp_path / 'sym_repo'
        sym_file = sym_repo / 'googlehydrology' / 'utils' / 'logging_utils.py'
        sym_file.parent.mkdir(parents=True)
        sym_file.write_text('# stub\n', encoding='utf-8')
        (sym_repo / '.git').symlink_to(user_repo / '.git')
        monkeypatch.setattr(logging_utils, '__file__', str(sym_file))
        assert logging_utils._get_project_git_root() is None


@pytest.mark.unit
def test_git_helpers_handle_missing_git(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Missing git binary returns None and logs warning without crashing."""
    monkeypatch.setattr(
        logging_utils, '_get_project_git_root', lambda: tmp_path
    )
    monkeypatch.setattr(logging_utils.shutil, 'which', lambda _name: None)

    assert get_git_hash() is None
    with caplog.at_level(logging.WARNING):
        save_git_diff(tmp_path)
    assert 'git executable not found' in caplog.text
    assert list(tmp_path.glob('*.diff')) == []


@pytest.mark.unit
def test_git_helpers_handle_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Subprocess timeout returns None and logs warning without crashing."""
    monkeypatch.setattr(
        logging_utils, '_get_project_git_root', lambda: tmp_path
    )
    monkeypatch.setattr(
        logging_utils.shutil, 'which', lambda _name: '/usr/bin/git'
    )

    def _raise_timeout(*_args: object, **_kwargs: object) -> bytes:
        raise subprocess.TimeoutExpired(cmd=['git'], timeout=10)

    monkeypatch.setattr(
        logging_utils.subprocess, 'check_output', _raise_timeout
    )
    assert get_git_hash() is None
    with caplog.at_level(logging.WARNING):
        save_git_diff(tmp_path)
    assert 'Could not store git diff' in caplog.text
    assert list(tmp_path.glob('*.diff')) == []


@pytest.mark.unit
def test_save_git_diff_flags_utf8_crlf_and_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce safe git flags, preserve CRLF/UTF-8, and handle legacy/gaps."""
    monkeypatch.setattr(
        logging_utils, '_get_project_git_root', lambda: tmp_path
    )
    monkeypatch.setattr(
        logging_utils.shutil, 'which', lambda _name: '/usr/bin/git'
    )
    seen_cmds: list[list[str]] = []
    payload = ['diff --git a/x b/x\r\n+café — 🌊\r\n'.encode()]

    def _fake_check_output(cmd: list[str], **_kwargs: object) -> bytes:
        seen_cmds.append(list(cmd))
        return payload[0]

    monkeypatch.setattr(
        logging_utils.subprocess, 'check_output', _fake_check_output
    )

    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    # Pre-seed a legacy non-UTF-8 diff with a numbering gap (index 3).
    (run_dir / 'googlehydrology-3.diff').write_bytes(b'legacy \xff diff')

    save_git_diff(run_dir)
    save_git_diff(run_dir)

    assert '--no-pager' in seen_cmds[0]
    assert 'core.fsmonitor=false' in seen_cmds[0]
    assert '--no-ext-diff' in seen_cmds[0]
    assert '--no-textconv' in seen_cmds[0]
    assert [p.name for p in sorted(run_dir.glob('*.diff'))] == [
        'googlehydrology-3.diff',
        'googlehydrology-4.diff',
    ]
    raw_written = (run_dir / 'googlehydrology-4.diff').read_bytes()
    assert b'\r\r\n' not in raw_written
    assert 'café — 🌊' in raw_written.decode('utf-8')


@pytest.mark.unit
def test_run_scheduler_invokes_popen_without_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_scheduler must pass argv lists directly with shell=False."""
    cfg_dir = tmp_path / 'configs'
    cfg_dir.mkdir()
    weird_cfg = cfg_dir / 'exp $(touch pwn).yml'
    weird_cfg.write_text('experiment_name: test\n', encoding='utf-8')

    recorded: list[tuple[object, dict[str, object]]] = []

    class _FakeProc:
        def poll(self) -> int:
            return 0

        def communicate(self, timeout: int = 5) -> tuple[None, None]:
            return (None, None)

    def _fake_popen(cmd: object, **kwargs: object) -> _FakeProc:
        recorded.append((cmd, dict(kwargs)))
        return _FakeProc()

    monkeypatch.setattr(run_scheduler.subprocess, 'Popen', _fake_popen)
    monkeypatch.setattr(run_scheduler.time, 'sleep', lambda _s: None)

    run_scheduler.schedule_runs(
        mode='train', directory=cfg_dir, gpu_ids=[0], runs_per_gpu=1
    )

    assert len(recorded) == 1
    cmd, kwargs = recorded[0]
    assert isinstance(cmd, list)
    assert cmd[0] == sys.executable
    assert str(weird_cfg.absolute()) in cmd
    assert kwargs.get('shell', False) is False
