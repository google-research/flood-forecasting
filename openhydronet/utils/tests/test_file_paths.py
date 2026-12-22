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
"""Unit tests for openhydronet.utils.file_paths."""

from pathlib import Path

import pytest

from openhydronet import utils
from openhydronet.utils import file_paths


@pytest.mark.unit
def test_utils_reexports_match_file_paths() -> None:
    """Every export in file_paths is re-exported by openhydronet.utils."""
    assert utils.__all__ == file_paths.__all__
    for name in file_paths.__all__:
        assert getattr(utils, name) is getattr(file_paths, name)


@pytest.mark.unit
def test_get_cache_root_respects_xdg_cache_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """get_cache_root resolves valid XDG_CACHE_HOME and falls back to HOME."""
    xdg_dir = tmp_path / 'xdg'
    monkeypatch.setenv('XDG_CACHE_HOME', str(xdg_dir))
    assert file_paths.get_cache_root() == xdg_dir / 'openhydronet'

    monkeypatch.setenv('XDG_CACHE_HOME', '~/custom_cache')
    assert (
        file_paths.get_cache_root()
        == Path.home() / 'custom_cache' / 'openhydronet'
    )

    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)
    assert (
        file_paths.get_cache_root() == Path.home() / '.cache' / 'openhydronet'
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    'bad_xdg',
    [
        '',
        '   ',
        'relative/xdg/cache',
        '/var/cache/foo/../bar',
        '~otheruser/cache',
    ],
)
def test_get_cache_root_rejects_unsafe_xdg_values(
    monkeypatch: pytest.MonkeyPatch, bad_xdg: str
) -> None:
    """Unsafe or relative XDG_CACHE_HOME values fall back to ~/.cache."""
    monkeypatch.setenv('XDG_CACHE_HOME', bad_xdg)
    assert (
        file_paths.get_cache_root() == Path.home() / '.cache' / 'openhydronet'
    )
