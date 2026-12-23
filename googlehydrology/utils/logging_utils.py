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

import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tqdm.contrib.logging import logging_redirect_tqdm

LOGGER = logging.getLogger(__name__)
_GIT_TIMEOUT_S = 10
_DIFF_FILE_RE = re.compile(r'^googlehydrology-(\d+)\.diff$')


class WarningOnceFilter(logging.Filter):
    """Filters out non-unique warnings."""

    def __init__(self) -> None:
        super().__init__()
        self._seen = set()

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno != logging.WARNING:
            return True  # No effect for non-warning

        if (cmp := repr(record)) in self._seen:
            return False  # Filter out (already seen)
        self._seen.add(cmp)

        return True  # First seen so printed


def setup_logging(log_file: str, level: int, print_warnings_once: bool):
    """Initialize logging to `log_file` and stdout.

    Parameters
    ----------
    log_file : str
        Name of the file that will be logged to.
    level : int
        Py logging level to print from from.
    print_warnings_once : bool
        Whether to filter warnings that same line type and msg.
    """
    logging.captureWarnings(True)
    if print_warnings_once:
        logging.getLogger('py.warnings').addFilter(WarningOnceFilter())

    file_handler = logging.FileHandler(filename=log_file)
    stdout_handler = logging.StreamHandler(sys.stdout)

    logging.basicConfig(
        handlers=[file_handler, stdout_handler],
        level=level,
        style='{',
        datefmt='%H:%M:%S',
        format='[{levelname}] {asctime}.{msecs:0<3.0f} ({filename}:{funcName}) -- {message}',
    )

    # Make sure we log uncaught exceptions
    def exception_logging(type, value, tb):
        LOGGER.exception('Uncaught exception', exc_info=(type, value, tb))

    sys.excepthook = exception_logging

    LOGGER.info(f'Logging to {log_file} initialized.')

    # Suppress DEBUG-level logging from these modules:
    logging.getLogger('filelock').setLevel(logging.INFO)
    logging.getLogger('matplotlib.font_manager').setLevel(logging.INFO)
    logging.getLogger('fsspec').setLevel(logging.INFO)
    logging.getLogger('zarr').setLevel(logging.INFO)

    logging_redirect_tqdm().__enter__()


def _get_project_git_root() -> Path | None:
    """Return the package git root when running from a checkout, else None.

    Prevents an installed package inside a virtualenv (e.g.
    ``<user_repo>/.venv/lib/...``) from walking upward into an unrelated parent
    git repository.
    """
    parents = Path(__file__).resolve().parents
    if len(parents) <= 2:
        return None
    repo_root = parents[2]
    git_marker = repo_root / '.git'
    if not git_marker.is_symlink() and git_marker.exists():
        return repo_root
    return None


def _run_git(*args: str, warn_prefix: str | None = None) -> bytes | None:
    """Run a git subcommand in the project checkout, returning stdout or None."""
    repo_root = _get_project_git_root()
    if repo_root is None:
        return None
    git_bin = shutil.which('git')
    if git_bin is None:
        if warn_prefix:
            LOGGER.warning(
                '%s: git executable not found on PATH.', warn_prefix
            )
        return None
    try:
        return subprocess.check_output(
            [
                git_bin,
                '--no-pager',
                '-c',
                'core.fsmonitor=false',
                '-C',
                str(repo_root),
                *args,
            ],
            stderr=subprocess.DEVNULL,
            timeout=_GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as err:
        if warn_prefix:
            LOGGER.warning('%s: %s', warn_prefix, err)
        return None


def get_git_hash() -> str | None:
    """Get git commit hash of the project if it is a git repository.

    Returns
    -------
    str | None
        Git commit hash if project is a git repository, else None.
    """
    out = _run_git('describe', '--always')
    if out is None:
        return None
    return out.strip().decode('utf-8', errors='replace')


def save_git_diff(run_dir: Path) -> None:
    """Try to store the git diff to a file.

    Parameters
    ----------
    run_dir : Path
        Directory of the current run.
    """
    # Diff should include staged and unstaged changes, hence we use "HEAD".
    out = _run_git(
        'diff',
        '--no-ext-diff',
        '--no-textconv',
        'HEAD',
        '--',
        warn_prefix='Could not store git diff',
    )
    if out is None:
        return

    new_diff = out.strip().decode('utf-8', errors='replace')
    if not new_diff:
        return

    diff_indices = [
        int(match.group(1))
        for path in run_dir.glob('googlehydrology-*.diff')
        if (match := _DIFF_FILE_RE.match(path.name))
    ]
    next_idx = max(diff_indices) + 1 if diff_indices else 0
    if diff_indices:
        last_diff_path = run_dir / f'googlehydrology-{max(diff_indices)}.diff'
        with last_diff_path.open(
            'r', encoding='utf-8', errors='replace', newline=''
        ) as last_diff_file:
            last_diff = last_diff_file.read()
        if last_diff == new_diff:
            LOGGER.info(
                'Git repository contains uncommitted changes that are '
                'stored in %s.',
                last_diff_path,
            )
            return

    file_path = run_dir / f'googlehydrology-{next_idx}.diff'
    LOGGER.warning(
        'Git repository contains uncommitted changes. Writing diff to %s.',
        file_path,
    )
    with file_path.open('w', encoding='utf-8', newline='') as diff_file:
        diff_file.write(new_diff)
