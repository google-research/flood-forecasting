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
"""Pytest fixtures and helpers for hermetic frontend tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from frontend import profile_manager

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_ARCHIVE_URI_ENV_VARS: tuple[str, ...] = (
    'OPENHYDRONET_CPC_ARCHIVE_URI',
    'OPENHYDRONET_IMERG_ARCHIVE_URI',
    'OPENHYDRONET_ERA5_ARCHIVE_URI',
    'OPENHYDRONET_HRES_ARCHIVE_URI',
)


def make_symlink(link: Path, target: Path) -> None:
    """Create a symlink safely across POSIX and Windows test runners.

    Passes ``target_is_directory=target.is_dir()`` on Windows and skips the
    calling test cleanly if the OS refuses symlink creation (e.g. unprivileged
    Windows dev machines raising ``WinError 1314``).
    """
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        pytest.skip(f'Symlinks unsupported in this environment: {exc}')


@pytest.fixture(autouse=True)
def _isolate_frontend_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """Isolate ``OPENHYDRONET_PROFILES_DIR``, archive URIs, and caches."""
    profiles_dir = tmp_path / 'profiles'
    monkeypatch.setenv('OPENHYDRONET_PROFILES_DIR', str(profiles_dir))
    for var in _ARCHIVE_URI_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    profile_manager.reset_profile_manager()
    profile_manager.invalidate_zarr_inspect_cache()
    yield profiles_dir
    profile_manager.reset_profile_manager()
    profile_manager.invalidate_zarr_inspect_cache()
