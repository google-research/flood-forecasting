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
"""Pytest fixtures isolating profile storage and caches for frontend tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from frontend import profile_manager

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate_frontend_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """Isolate ``OPENHYDRONET_PROFILES_DIR`` and reset singleton/caches."""
    profiles_dir = tmp_path / 'profiles'
    monkeypatch.setenv('OPENHYDRONET_PROFILES_DIR', str(profiles_dir))
    monkeypatch.setattr(profile_manager, '_GLOBAL_PROFILE_MANAGER', None)
    profile_manager.invalidate_zarr_inspect_cache()
    yield profiles_dir
    monkeypatch.setattr(profile_manager, '_GLOBAL_PROFILE_MANAGER', None)
    profile_manager.invalidate_zarr_inspect_cache()
