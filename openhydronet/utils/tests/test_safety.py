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

"""Unit tests for shared safety helpers in ``openhydronet.utils.safety``."""

from __future__ import annotations

import errno
import ipaddress
import os
import socket
import stat
import sys
import tempfile
from pathlib import Path, PureWindowsPath
from unittest import mock

import pytest

from openhydronet.utils import safety


def _symlink_or_skip(link: Path, target: Path) -> None:
    """Create a symlink or skip the test on restricted Windows setups."""
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip('Symlinks are not permitted in this environment')


@pytest.mark.unit
def test_validate_safe_directory_helpful_message_and_system_subtrees() -> None:
    """Verify cwd/home/temp raise helpful guidance and /usr/share is blocked."""
    for user_root in (
        Path.cwd(),
        Path.home(),
        Path(tempfile.gettempdir()),
    ):
        with pytest.raises(
            ValueError,
            match=r'dangerous root.*Pass a dedicated subdirectory instead',
        ):
            safety.validate_safe_directory(user_root, label='--output-dir')

    with pytest.raises(ValueError, match='system directory'):
        safety.validate_safe_directory(Path('/usr/share/foo'), label='out')
    if sys.platform != 'win32':
        with pytest.raises(ValueError, match='system directory'):
            safety.validate_safe_directory(Path('/etc/foo'), label='out')


@pytest.mark.unit
def test_rejects_windows_drive_relative_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify drive-relative paths like ``C:foo`` are rejected."""

    class _FakeWinPath(PureWindowsPath):
        def expanduser(self) -> _FakeWinPath:
            return self

    monkeypatch.setattr(safety, 'Path', _FakeWinPath)
    with pytest.raises(ValueError, match='drive-relative'):
        safety.assert_no_symlink_components('C:relative/dir', label='dir')
    with pytest.raises(ValueError, match='drive-relative'):
        safety.validate_safe_directory('C:relative/dir', label='dir')


@pytest.mark.unit
def test_ssrf_blocks_cgnat_nat64_6to4_teredo_and_local_domains() -> None:
    """Verify extended non-public IP ranges and local domains are blocked."""
    for bad_url in (
        'https://100.64.0.1/data.zip',
        'https://localhost./secret',
        'https://foo.localhost/secret',
        'https://printer.local/secret',
        'simplecache::https://example.com/data.zip',
        'https://user:pass@example.com/data.zip',
    ):
        with pytest.raises(
            ValueError, match=r'localhost|public IP|::|credentials'
        ):
            safety.validate_public_https_url(bad_url)

    for non_public_ip in (
        '100.64.0.1',
        '64:ff9b::169.254.169.254',
        '64:ff9b:1::10.0.0.1',
        '2002:0a00:0001::1',  # 6to4 wrapping 10.0.0.1
        '2001:0000:4136:e378:8000:63bf:f5ff:fffe',  # Teredo client 10.0.0.1
    ):
        addr = ipaddress.ip_address(non_public_ip)
        assert safety._is_non_public_address(addr)  # noqa: SLF001

    assert not safety._is_non_public_address(  # noqa: SLF001
        ipaddress.ip_address('93.184.216.34')
    )


@pytest.mark.unit
def test_resolve_public_https_ips_returns_deduped_validated_ips() -> None:
    """Verify resolve_public_https_ips returns validated URL and unique IPs."""
    with mock.patch(
        'socket.getaddrinfo',
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('93.184.216.34', 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, '', ('93.184.216.34', 443)),
            (
                socket.AF_INET6,
                socket.SOCK_STREAM,
                6,
                '',
                ('2606:2800:220:1:248:1893:25c8:1946', 443, 0, 0),
            ),
        ],
    ):
        url, ips = safety.resolve_public_https_ips('https://example.com/a.zip')
    assert url == 'https://example.com/a.zip'
    assert ips == ('93.184.216.34', '2606:2800:220:1:248:1893:25c8:1946')

    with (
        mock.patch(
            'socket.getaddrinfo',
            return_value=[
                (
                    socket.AF_INET6,
                    socket.SOCK_STREAM,
                    6,
                    '',
                    ('64:ff9b::169.254.169.254', 443, 0, 0),
                )
            ],
        ),
        pytest.raises(ValueError, match='non-public IP'),
    ):
        safety.resolve_public_https_ips('https://nat64.example.com/a.zip')


@pytest.mark.unit
def test_validate_regular_file(tmp_path: Path) -> None:
    """validate_regular_file accepts regular files & rejects links/dirs/FIFO."""
    reg = tmp_path / 'data.bin'
    reg.write_bytes(b'abc')
    assert safety.validate_regular_file(reg) == reg.resolve()

    with pytest.raises(FileNotFoundError):
        safety.validate_regular_file(tmp_path / 'missing.bin')

    sub = tmp_path / 'subdir'
    sub.mkdir()
    with pytest.raises(ValueError, match='regular file'):
        safety.validate_regular_file(sub)

    if hasattr(os, 'mkfifo'):
        fifo = tmp_path / 'pipe.fifo'
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match='regular file'):
            safety.validate_regular_file(fifo)

    link = tmp_path / 'link.bin'
    _symlink_or_skip(link, reg)
    with pytest.raises(ValueError, match='symlink'):
        safety.validate_regular_file(link)

    link_dir = tmp_path / 'link_dir'
    _symlink_or_skip(link_dir, sub)
    (sub / 'inner.bin').write_bytes(b'1')
    with pytest.raises(ValueError, match='symlink'):
        safety.validate_regular_file(link_dir / 'inner.bin')


@pytest.mark.unit
def test_read_nofollow_regular_bytes_bounds_and_missing(
    tmp_path: Path,
) -> None:
    """read_nofollow_regular_bytes enforces size bounds and missing_ok."""
    reg = tmp_path / 'payload.bin'
    reg.write_bytes(b'hello world')

    assert safety.read_nofollow_regular_bytes(reg) == b'hello world'
    assert (
        safety.read_nofollow_regular_bytes(reg, max_bytes=11) == b'hello world'
    )
    data, st = safety.read_nofollow_regular_bytes(reg, return_stat=True)
    assert data == b'hello world'
    assert stat.S_ISREG(st.st_mode)
    assert st.st_size == 11

    with pytest.raises(ValueError, match='maximum allowed size'):
        safety.read_nofollow_regular_bytes(reg, max_bytes=10, label='payload')

    with pytest.raises(ValueError, match='max_bytes'):
        safety.read_nofollow_regular_bytes(reg, max_bytes=-1)
    with pytest.raises(ValueError, match='max_bytes'):
        safety.read_nofollow_regular_bytes(
            reg,
            max_bytes=True,  # type: ignore[arg-type]
        )

    # Simulate file growing between fstat() and read().
    real_fstat = os.fstat

    def _small_fstat(fd: int) -> os.stat_result:
        st_real = real_fstat(fd)
        values = list(st_real)
        values[stat.ST_SIZE] = 4
        return os.stat_result(values)

    with (
        mock.patch.object(safety.os, 'fstat', side_effect=_small_fstat),
        pytest.raises(ValueError, match='maximum allowed size'),
    ):
        safety.read_nofollow_regular_bytes(reg, max_bytes=5, label='growing')

    missing = tmp_path / 'nope.bin'
    with pytest.raises(FileNotFoundError):
        safety.read_nofollow_regular_bytes(missing)
    assert safety.read_nofollow_regular_bytes(missing, missing_ok=True) is None
    assert safety.read_nofollow_regular_bytes(
        missing, missing_ok=True, return_stat=True
    ) == (None, None)


@pytest.mark.unit
def test_read_nofollow_regular_bytes_symlinks_and_non_regular(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """read_nofollow_regular_bytes rejects symlinks, ELOOP, dirs, and FIFOs."""
    reg = tmp_path / 'payload.bin'
    reg.write_bytes(b'hello')

    sub = tmp_path / 'dir_target'
    sub.mkdir()
    with pytest.raises(ValueError, match='non-regular'):
        safety.read_nofollow_regular_bytes(sub)
    if hasattr(os, 'mkfifo'):
        fifo = tmp_path / 'read.fifo'
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match='non-regular'):
            safety.read_nofollow_regular_bytes(fifo)

    monkeypatch.setattr(
        safety,
        'open_nofollow_regular_fd',
        mock.MagicMock(side_effect=OSError(errno.ELOOP, 'Too many links')),
    )
    with pytest.raises(ValueError, match='Refusing to open symlink'):
        safety.read_nofollow_regular_bytes(reg)
    monkeypatch.undo()

    link = tmp_path / 'sym.bin'
    _symlink_or_skip(link, reg)
    with pytest.raises(ValueError, match='symlink'):
        safety.read_nofollow_regular_bytes(link)
    with pytest.raises(ValueError, match='symlink'):
        safety.read_nofollow_regular_bytes(link, check_ancestors=False)

    real_dir = tmp_path / 'real_dir'
    real_dir.mkdir()
    inner = real_dir / 'f.bin'
    inner.write_bytes(b'ok')
    link_dir = tmp_path / 'sym_dir'
    _symlink_or_skip(link_dir, real_dir)
    with pytest.raises(ValueError, match='symlink'):
        safety.read_nofollow_regular_bytes(link_dir / 'f.bin')
    assert (
        safety.read_nofollow_regular_bytes(
            link_dir / 'f.bin', check_ancestors=False
        )
        == b'ok'
    )


@pytest.mark.unit
def test_assert_safe_sqlite_path(tmp_path: Path) -> None:
    """assert_safe_sqlite_path rejects symlink/non-regular DB or sidecars."""
    db_path = tmp_path / 'cache.sqlite3'
    assert safety.assert_safe_sqlite_path(db_path) == db_path.resolve()

    db_path.write_bytes(b'db')
    wal_path = Path(f'{db_path}-wal')
    wal_path.write_bytes(b'wal')
    assert safety.assert_safe_sqlite_path(db_path) == db_path.resolve()

    # Directory at -shm is rejected.
    shm_path = Path(f'{db_path}-shm')
    shm_path.mkdir()
    with pytest.raises(ValueError, match='non-regular'):
        safety.assert_safe_sqlite_path(db_path)
    shm_path.rmdir()

    if hasattr(os, 'mkfifo'):
        journal_fifo = Path(f'{db_path}-journal')
        os.mkfifo(journal_fifo)
        with pytest.raises(ValueError, match='non-regular'):
            safety.assert_safe_sqlite_path(db_path)
        journal_fifo.unlink()

    # Symlink at -wal is rejected (even if dangling).
    wal_path.unlink()
    _symlink_or_skip(wal_path, tmp_path / 'outside_target')
    with pytest.raises(ValueError, match='symlink'):
        safety.assert_safe_sqlite_path(db_path)
    wal_path.unlink()

    # Symlinked DB file is rejected.
    sym_db = tmp_path / 'sym.sqlite3'
    _symlink_or_skip(sym_db, db_path)
    with pytest.raises(ValueError, match='symlink'):
        safety.assert_safe_sqlite_path(sym_db)


@pytest.mark.unit
def test_safe_rmtree_containment_and_files(tmp_path: Path) -> None:
    """safe_rmtree enforces root containment, direct_child_only, allow_file."""
    root = tmp_path / 'root'
    root.mkdir()
    child = root / 'child'
    nested = child / 'grandchild'
    nested.mkdir(parents=True)
    (nested / 'file.txt').write_text('data', encoding='utf-8')

    with pytest.raises(ValueError, match='direct child'):
        safety.safe_rmtree(nested, root=root, direct_child_only=True)
    assert nested.exists()

    safety.safe_rmtree(nested, root=root, direct_child_only=False)
    assert not nested.exists()
    assert child.exists()

    safety.safe_rmtree(child, root=root, direct_child_only=True)
    assert not child.exists()

    # Missing target is a clean no-op.
    safety.safe_rmtree(root / 'does_not_exist', root=root)

    f = root / 'single.txt'
    f.write_text('x', encoding='utf-8')
    with pytest.raises(ValueError, match='non-directory'):
        safety.safe_rmtree(f, root=root, allow_file=False)
    assert f.exists()
    safety.safe_rmtree(f, root=root, allow_file=True)
    assert not f.exists()

    if hasattr(os, 'mkfifo'):
        fifo = root / 'pipe.fifo'
        os.mkfifo(fifo)
        with pytest.raises(ValueError, match='non-directory'):
            safety.safe_rmtree(fifo, root=root, allow_file=True)
        fifo.unlink()


@pytest.mark.unit
def test_safe_rmtree_rejects_symlinks_and_dangerous_roots(
    tmp_path: Path,
) -> None:
    """safe_rmtree blocks escapes, symlinks, traversal, and system dirs."""
    root = tmp_path / 'root'
    root.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()

    with pytest.raises(ValueError, match='root'):
        safety.safe_rmtree(root, root=root)
    with pytest.raises(ValueError, match='outside root'):
        safety.safe_rmtree(outside, root=root)
    with pytest.raises(ValueError, match=r'parent traversal|\.\.'):
        safety.safe_rmtree(root / 'a' / '..' / 'b', root=root)
    with pytest.raises(ValueError, match=r'parent traversal|\.\.'):
        safety.safe_rmtree(root / 'a', root=root / 'sub' / '..')
    with pytest.raises(ValueError, match='dangerous root'):
        safety.safe_rmtree(Path.cwd())
    if sys.platform != 'win32':
        with pytest.raises(ValueError, match='system directory'):
            safety.safe_rmtree(
                Path('/etc/openhydronet_test_dir'), root=Path('/etc')
            )

    real_sub = root / 'real_sub'
    real_sub.mkdir()
    sym_target = root / 'sym_target'
    dangling = root / 'dangling'
    sym_root = tmp_path / 'sym_root'
    _symlink_or_skip(sym_target, outside)
    _symlink_or_skip(dangling, tmp_path / 'nonexistent')
    _symlink_or_skip(sym_root, root)

    with pytest.raises(ValueError, match='symlink'):
        safety.safe_rmtree(sym_target, root=root)
    with pytest.raises(ValueError, match='symlink'):
        safety.safe_rmtree(dangling, root=root)
    with pytest.raises(ValueError, match='symlink'):
        safety.safe_rmtree(sym_target / 'inner', root=root)
    with pytest.raises(ValueError, match='symlink'):
        safety.safe_rmtree(real_sub, root=sym_root)
    assert outside.exists()
    assert real_sub.exists()
