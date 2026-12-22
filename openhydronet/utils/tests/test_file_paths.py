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

import os
import stat
import tempfile
from pathlib import Path, PureWindowsPath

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


@pytest.mark.unit
def test_gcs_zarr_and_safe_path_segment_helpers(tmp_path: Path) -> None:
    """Validate GCS URI normalization, Zarr detection, and segment checks."""
    assert file_paths.is_gcs_uri('gs://bucket/path')
    assert file_paths.is_gcs_uri(Path('gs://bucket/path'))
    assert file_paths.is_gcs_uri(PureWindowsPath('gs://bucket/path'))
    assert file_paths.is_gcs_uri('gs:\\bucket\\path')
    assert not file_paths.is_gcs_uri('/local/path')

    assert (
        file_paths.normalize_gcs_uri('gs://bucket/gs:/sub/')
        == 'gs://bucket/gs:/sub'
    )
    assert (
        file_paths.normalize_gcs_uri(Path('gs://bucket/path'))
        == 'gs://bucket/path'
    )
    with pytest.raises(ValueError, match='Not a GCS URI'):
        file_paths.normalize_gcs_uri('/local/path')
    with pytest.raises(ValueError, match='missing bucket'):
        file_paths.normalize_gcs_uri('gs://')

    zarr_dir = tmp_path / 'store'
    zarr_dir.mkdir()
    assert not file_paths.is_zarr_dir(zarr_dir)
    (zarr_dir / '.zgroup').write_text('{}', encoding='utf-8')
    assert file_paths.is_zarr_dir(zarr_dir)

    assert file_paths.validate_safe_path_segment('ERA5_LAND') == 'ERA5_LAND'
    assert file_paths.validate_safe_path_segment('basin.01-a') == 'basin.01-a'
    for bad in (
        '',
        '.',
        '..',
        '../x',
        'a/b',
        r'a\b',
        'C:foo',
        'a\x00b',
        'ERA5?alt=media',
        'ERA5#frag',
        '%2e%2e',
        'ERA5.',
        '.hidden',
        'ERA5 ',
        'CON',
        'NUL.txt',
        'a\nb',
    ):
        with pytest.raises(ValueError, match='Invalid name'):
            file_paths.validate_safe_path_segment(bad)


@pytest.mark.unit
@pytest.mark.skipif(os.name != 'posix', reason='POSIX mode bits only')
def test_atomic_write_path_preserves_umask_and_existing_mode(
    tmp_path: Path,
) -> None:
    """atomic_write_path honors umask, preserves existing mode, and mode arg."""
    old_umask = os.umask(0o022)
    try:
        new_file = tmp_path / 'new.txt'
        with file_paths.atomic_write_path(new_file) as tmp_file:
            tmp_file.write_text('hello', encoding='utf-8')
        assert stat.S_IMODE(new_file.stat().st_mode) == 0o644

        new_file.chmod(0o640)
        with file_paths.atomic_write_path(new_file) as tmp_file:
            tmp_file.write_text('updated', encoding='utf-8')
        assert stat.S_IMODE(new_file.stat().st_mode) == 0o640

        private_file = tmp_path / 'private.txt'
        with file_paths.atomic_write_path(private_file, mode=0o600) as tmp_file:
            tmp_file.write_text('secret', encoding='utf-8')
        assert stat.S_IMODE(private_file.stat().st_mode) == 0o600

        with file_paths.atomic_write_path(new_file, mode=0o600) as tmp_file:
            tmp_file.write_text('restricted', encoding='utf-8')
        assert stat.S_IMODE(new_file.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)


@pytest.mark.unit
def test_is_dangerous_root_rejects_ancestors(tmp_path: Path) -> None:
    """is_dangerous_root rejects root, home, temp, cwd, and their ancestors."""
    cwd = Path.cwd().resolve()
    assert file_paths.is_dangerous_root(Path('/')) is True
    assert file_paths.is_dangerous_root(Path.home()) is True
    assert file_paths.is_dangerous_root(Path(tempfile.gettempdir())) is True
    assert file_paths.is_dangerous_root(cwd) is True
    assert file_paths.is_dangerous_root(cwd.parent) is True
    safe_dir = tmp_path / 'safe_subdir'
    safe_dir.mkdir()
    assert file_paths.is_dangerous_root(safe_dir) is False
