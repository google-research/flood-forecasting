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

from __future__ import annotations

import json
import os
import stat
import tempfile
from decimal import Decimal
from fractions import Fraction
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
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


@pytest.mark.unit
def test_is_link_or_junction(tmp_path: Path) -> None:
    """is_link_or_junction distinguishes symlinks from regular entries."""
    regular = tmp_path / 'regular.txt'
    regular.write_text('ok', encoding='utf-8')
    assert file_paths.is_link_or_junction(regular) is False
    assert file_paths.is_link_or_junction(tmp_path / 'missing') is False

    link = tmp_path / 'link.txt'
    try:
        link.symlink_to(regular)
    except (OSError, NotImplementedError):
        pytest.skip('Symlinks are not permitted in this environment')
    assert file_paths.is_link_or_junction(link) is True
    assert file_paths.is_link_or_junction(str(link)) is True


@pytest.mark.unit
def test_sanitize_json_value_and_dumps_strict_json() -> None:
    """sanitize_json_value normalizes NaN/Inf, NumPy, tuples, and Paths."""
    raw = {
        'nan': float('nan'),
        'inf': float('inf'),
        'ninf': float('-inf'),
        'ok_float': 1.5,
        'py_bool': True,
        'np_bool': np.bool_(0),
        'np_int': np.int64(42),
        'np_float': np.float32(2.5),
        'np_nan': np.float64('nan'),
        'np_0d': np.array(7),
        'np_arr': np.array([[1.0, float('nan')], [float('inf'), 2.0]]),
        'tuple': (np.int64(1), float('nan'), PurePosixPath('a/b')),
        'path': Path('foo/bar.json'),
        'none': None,
    }
    sanitized = file_paths.sanitize_json_value(raw)
    assert sanitized['nan'] is None
    assert sanitized['inf'] is None
    assert sanitized['ninf'] is None
    assert sanitized['ok_float'] == 1.5
    assert sanitized['py_bool'] is True
    assert sanitized['np_bool'] is False
    assert type(sanitized['np_int']) is int
    assert sanitized['np_int'] == 42
    assert type(sanitized['np_float']) is float
    assert sanitized['np_float'] == 2.5
    assert sanitized['np_nan'] is None
    assert sanitized['np_0d'] == 7
    assert sanitized['np_arr'] == [[1.0, None], [None, 2.0]]
    assert sanitized['tuple'] == [1, None, 'a/b']
    assert sanitized['path'] == str(Path('foo/bar.json'))
    assert sanitized['none'] is None

    # Strict mode rejects NaN/Inf when sanitize=False.
    with pytest.raises(ValueError, match='Out of range float values'):
        file_paths.dumps_strict_json({'x': float('nan')})

    encoded = file_paths.dumps_strict_json(
        {'b': float('nan'), 'a': np.int64(3)},
        sanitize=True,
        indent=2,
        sort_keys=True,
    )
    assert json.loads(encoded) == {'a': 3, 'b': None}
    assert encoded.index('"a"') < encoded.index('"b"')


@pytest.mark.unit
def test_atomic_write_json_strict_sanitize_and_symlink_rejection(
    tmp_path: Path,
) -> None:
    """atomic_write_json writes strict JSON and blocks symlink destinations."""
    out = tmp_path / 'nested' / 'meta.json'
    written = file_paths.atomic_write_json(
        out,
        {'z': np.float64('nan'), 'a': np.int64(9)},
        sanitize=True,
        sort_keys=True,
    )
    assert written == out.resolve()
    assert json.loads(out.read_text(encoding='utf-8')) == {'a': 9, 'z': None}

    bad_out = tmp_path / 'bad.json'
    with pytest.raises(ValueError, match='Out of range float values'):
        file_paths.atomic_write_json(bad_out, {'x': float('inf')})
    assert not bad_out.exists()

    target = tmp_path / 'real.json'
    target.write_text('{}', encoding='utf-8')
    link = tmp_path / 'link.json'
    real_dir = tmp_path / 'real_dir'
    real_dir.mkdir()
    link_dir = tmp_path / 'link_dir'
    try:
        link.symlink_to(target)
        link_dir.symlink_to(real_dir)
    except (OSError, NotImplementedError):
        pytest.skip('Symlinks are not permitted in this environment')

    with pytest.raises(ValueError, match='symlink'):
        file_paths.atomic_write_json(link, {'ok': 1})
    with pytest.raises(ValueError, match='symlink'):
        file_paths.atomic_write_json(link_dir / 'child.json', {'ok': 1})

    # Explicit opt-out permits writing through symlink path when requested.
    file_paths.atomic_write_json(
        link_dir / 'allowed.json', {'ok': 1}, reject_symlinks=False
    )
    assert json.loads(
        (real_dir / 'allowed.json').read_text(encoding='utf-8')
    ) == {'ok': 1}


@pytest.mark.unit
def test_ensure_private_cache_dir_permissions_and_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ensure_private_cache_dir enforces 0o700, auto_chmod, and safety."""
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'xdg'))
    cache_sub = file_paths.get_cache_root() / 'geometries'
    created = file_paths.ensure_private_cache_dir(cache_sub)
    assert created == cache_sub.resolve()
    assert created.is_dir()
    if hasattr(os, 'geteuid'):
        assert (created.lstat().st_mode & 0o077) == 0
        assert (file_paths.get_cache_root().lstat().st_mode & 0o077) == 0

    # Reject existing regular file.
    not_a_dir = tmp_path / 'file_not_dir'
    not_a_dir.write_text('x', encoding='utf-8')
    with pytest.raises(PermissionError, match='not a directory'):
        file_paths.ensure_private_cache_dir(not_a_dir)

    # Reject dangerous roots.
    with pytest.raises(ValueError, match='dangerous root'):
        file_paths.ensure_private_cache_dir(Path.cwd())

    if hasattr(os, 'geteuid'):
        unsafe_dir = tmp_path / 'shared_cache'
        unsafe_dir.mkdir(mode=0o755)
        unsafe_dir.chmod(0o755)
        with pytest.raises(PermissionError, match='group/others'):
            file_paths.ensure_private_cache_dir(unsafe_dir, auto_chmod=False)

        tightened = file_paths.ensure_private_cache_dir(
            unsafe_dir, auto_chmod=True
        )
        assert tightened == unsafe_dir.resolve()
        assert stat.S_IMODE(unsafe_dir.lstat().st_mode) == 0o700

        # No-op fchmod (e.g. FAT/FUSE) is detected via post-fchmod fstat.
        unsafe_dir.chmod(0o755)
        monkeypatch.setattr(file_paths.os, 'fchmod', lambda _fd, _mode: None)
        with pytest.raises(PermissionError, match='Failed to restrict'):
            file_paths.ensure_private_cache_dir(unsafe_dir, auto_chmod=True)


@pytest.mark.unit
def test_sanitize_json_cycles_decimal_numpy_time_overflow_and_keys() -> None:
    """sanitize_json_value handles cycles, Decimal, datetime64, & keys."""
    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError, match='Circular reference'):
        file_paths.sanitize_json_value(cyclic)

    cyclic_dict: dict[str, object] = {}
    cyclic_dict['self'] = cyclic_dict
    with pytest.raises(ValueError, match='Circular reference'):
        file_paths.sanitize_json_value(cyclic_dict)

    # Shared non-cyclic reference is allowed.
    shared = [1, 2]
    assert file_paths.sanitize_json_value({'a': shared, 'b': shared}) == {
        'a': [1, 2],
        'b': [1, 2],
    }

    payload = {
        'dec_ok': Decimal('1.25'),
        'dec_nan': Decimal('NaN'),
        'dec_snan': Decimal('sNaN'),
        'dec_inf': Decimal('Infinity'),
        'dec_big': Decimal('1e400'),
        'dt': np.datetime64('2025-01-02'),
        'dt_nat': np.datetime64('NaT'),
        'td': np.timedelta64(3, 'D'),
        'td_nat': np.timedelta64('NaT'),
        'overflow': Fraction(10**400, 1),
        np.int64(7): 'int-key',
        float('nan'): 'nan-key',
        Decimal('Infinity'): 'inf-key',
        PurePosixPath('p/q'): 'path-key',
    }
    sanitized = file_paths.sanitize_json_value(payload)
    assert sanitized['dec_ok'] == 1.25
    assert sanitized['dec_nan'] is None
    assert sanitized['dec_snan'] is None
    assert sanitized['dec_inf'] is None
    assert sanitized['dec_big'] is None
    assert sanitized['dt'] == '2025-01-02'
    assert sanitized['dt_nat'] is None
    assert sanitized['td'] == '3 days'
    assert sanitized['td_nat'] is None
    assert sanitized['overflow'] is None
    assert sanitized[7] == 'int-key'
    assert sanitized['nan'] == 'nan-key'
    assert sanitized['Infinity'] == 'inf-key'
    assert sanitized['p/q'] == 'path-key'
    # Strict JSON serialization succeeds cleanly.
    json.loads(file_paths.dumps_strict_json(payload, sanitize=True))


@pytest.mark.unit
def test_sanitize_json_numpy_temporal_arrays_and_object_cycles() -> None:
    """Temporal ndarrays become strings/None; self-referential arrays fail."""
    payload = {
        'dt_1d': np.array(['2025-01-01', 'NaT'], dtype='datetime64[D]'),
        'dt_ns': np.array(
            [['2025-01-01T00:00:00.000000001']], dtype='datetime64[ns]'
        ),
        'dt_0d': np.array('2025-06-15', dtype='datetime64[D]'),
        'dt_0d_nat': np.array('NaT', dtype='datetime64[ns]'),
        'td_1d': np.array([2, 'NaT'], dtype='timedelta64[D]'),
        'dt_empty': np.empty((0, 2), dtype='datetime64[D]'),
        'dt_masked_1d': np.ma.masked_array(
            np.array(
                ['2025-01-01', '2025-01-02', 'NaT'], dtype='datetime64[D]'
            ),
            mask=[False, True, False],
        ),
        'dt_masked_0d': np.ma.masked_array(
            np.datetime64('2025-01-03'), mask=True
        ),
        'dt_unmasked_0d': np.ma.masked_array(
            np.datetime64('2025-01-04'), mask=False
        ),
        'dt_masked_2d': np.ma.masked_array(
            np.array(
                [['2025-01-05', '2025-01-06'], ['NaT', '2025-01-07']],
                dtype='datetime64[D]',
            ),
            mask=[[True, False], [False, False]],
        ),
        'td_masked_1d': np.ma.masked_array(
            np.array([4, 5], dtype='timedelta64[D]'), mask=[True, False]
        ),
        'dt_matrix': np.matrix([['2025-01-01']], dtype='datetime64[D]'),
        'td_matrix': np.matrix([[3, 'NaT']], dtype='timedelta64[D]'),
    }
    sanitized = file_paths.sanitize_json_value(payload)
    assert sanitized == {
        'dt_1d': ['2025-01-01', None],
        'dt_ns': [['2025-01-01T00:00:00.000000001']],
        'dt_0d': '2025-06-15',
        'dt_0d_nat': None,
        'td_1d': ['2 days', None],
        'dt_empty': [],
        'dt_masked_1d': ['2025-01-01', None, None],
        'dt_masked_0d': None,
        'dt_unmasked_0d': '2025-01-04',
        'dt_masked_2d': [[None, '2025-01-06'], [None, '2025-01-07']],
        'td_masked_1d': [None, '5 days'],
        'dt_matrix': [['2025-01-01']],
        'td_matrix': [['3 days', None]],
    }
    assert (
        json.loads(file_paths.dumps_strict_json(payload, sanitize=True))
        == sanitized
    )

    arr_0d = np.empty((), dtype=object)
    arr_0d[()] = arr_0d
    with pytest.raises(ValueError, match='Circular reference'):
        file_paths.sanitize_json_value(arr_0d)

    arr_1d = np.empty(1, dtype=object)
    arr_1d[0] = arr_1d
    with pytest.raises(ValueError, match='Circular reference'):
        file_paths.sanitize_json_value(arr_1d)


@pytest.mark.unit
def test_resolve_atomic_write_mode_strips_special_bits_and_missing_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_resolve_atomic_write_mode masks 0o777 and missing HOME is handled."""
    target = tmp_path / 'f.txt'
    target.write_text('x', encoding='utf-8')
    real_st = target.lstat()
    vals = list(real_st)
    vals[stat.ST_MODE] = stat.S_IFREG | 0o4755
    monkeypatch.setattr(Path, 'lstat', lambda _self: os.stat_result(vals))
    assert file_paths._resolve_atomic_write_mode(target, None) == 0o755  # noqa: SLF001
    monkeypatch.undo()

    monkeypatch.setattr(
        Path,
        'home',
        classmethod(lambda _cls: (_ for _ in ()).throw(RuntimeError('no'))),
    )
    assert file_paths.is_dangerous_root(Path('/')) is True
    sub = tmp_path / 'no_home_cache'
    assert file_paths.ensure_private_cache_dir(sub) == sub.resolve()
    monkeypatch.setattr(
        Path,
        'expanduser',
        lambda _self: (_ for _ in ()).throw(RuntimeError('no home')),
    )
    assert file_paths.is_dangerous_root('~/sub') is True
