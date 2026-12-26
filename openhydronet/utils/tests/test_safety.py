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
import requests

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

    if sys.platform == 'win32':
        sysroot = os.environ.get('SYSTEMROOT', r'C:\Windows')
        with pytest.raises(ValueError, match='system directory'):
            safety.validate_safe_directory(
                Path(sysroot) / 'System32', label='out'
            )
    else:
        for sys_path in (Path('/usr/share/foo'), Path('/etc/foo')):
            with pytest.raises(ValueError, match='system directory'):
                safety.validate_safe_directory(sys_path, label='out')


@pytest.mark.unit
def test_rejects_windows_drive_relative_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify drive-relative paths like ``C:foo`` are rejected."""

    class _FakeWinPath(PureWindowsPath):
        def expanduser(self) -> _FakeWinPath:
            return self

        def resolve(self) -> _FakeWinPath:
            return self

    monkeypatch.setattr(safety, 'Path', _FakeWinPath)
    for bad in ('C:relative/dir', '\\driveless\\rooted'):
        with pytest.raises(ValueError, match='drive-relative'):
            safety.assert_no_symlink_components(bad, label='dir')
        with pytest.raises(ValueError, match='drive-relative'):
            safety.validate_safe_directory(bad, label='dir')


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
    assert safety._is_non_public_address(  # noqa: SLF001
        ipaddress.ip_address('fec0::1')
    )
    assert safety._is_non_public_address(  # noqa: SLF001
        ipaddress.ip_address('2001:20::1')
    )
    assert safety._is_non_public_ip('93.184.216.34%eth0')  # noqa: SLF001
    assert safety._is_non_public_ip('fe80::1%eth0')  # noqa: SLF001


@pytest.mark.unit
def test_ssrf_zone_id_noncanonical_ipv4_backslash_and_double_colon() -> None:
    """Block zone IDs, backslashes, non-canonical IPv4, & scoped :: bypasses."""
    for bad_url in (
        'https://[fe80::1%25eth0]/secret',
        'https://127.0.0.%31/secret',
        'https://example.com\\@127.0.0.1/secret',
        'https://127.1/secret',
        'https://2130706433/secret',
        'https://0x7f000001/secret',
        'https://0177.0.0.1/secret',
        'https://[fec0::1]/secret',
        'https://[2001:20::1]/secret',
        'https://example.com::443/secret',
        'https://[2001:4860:4860::8888]::443/secret',
        'https://[::1]/secret',
    ):
        with pytest.raises(ValueError, match=r'.'):
            safety.validate_public_https_url(bad_url, resolve_dns=False)

    # Bracketed public IPv6 literals and :: inside the path/query are allowed.
    assert (
        safety.validate_public_https_url(
            'https://[2001:4860:4860::8888]/dns-query', resolve_dns=False
        )
        == 'https://[2001:4860:4860::8888]/dns-query'
    )
    assert (
        safety.validate_public_https_url(
            'https://example.com/v1/items::all?k=a::b', resolve_dns=False
        )
        == 'https://example.com/v1/items::all?k=a::b'
    )

    with (
        mock.patch(
            'socket.getaddrinfo',
            return_value=[
                (
                    socket.AF_INET6,
                    socket.SOCK_STREAM,
                    6,
                    '',
                    ('2606:2800:220:1:248:1893:25c8:1946%eth0', 443, 0, 0),
                )
            ],
        ),
        pytest.raises(ValueError, match='non-public IP'),
    ):
        safety.resolve_public_https_ips('https://zone.example.com/a')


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


@pytest.mark.unit
def test_windows_eacces_dir_macos_tmp_root_and_missing_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify Win32 EACCES dir mapping, darwin prefix scope, & HOME errors."""
    sub = tmp_path / 'a_dir'
    sub.mkdir()
    reg = tmp_path / 'a_file'
    reg.write_bytes(b'x')

    monkeypatch.setattr(safety.sys, 'platform', 'win32')
    assert safety._os_boundary_prefixes() == frozenset()  # noqa: SLF001
    monkeypatch.setattr(
        safety,
        'open_nofollow_regular_fd',
        mock.MagicMock(side_effect=PermissionError(errno.EACCES, 'denied')),
    )
    with pytest.raises(ValueError, match='non-regular'):
        safety.read_nofollow_regular_bytes(sub)
    with pytest.raises(PermissionError):
        safety.read_nofollow_regular_bytes(reg)
    monkeypatch.undo()

    # Non-darwin returns empty boundary prefixes; darwin includes /tmp.
    monkeypatch.setattr(safety.sys, 'platform', 'linux')
    assert safety._os_boundary_prefixes() == frozenset()  # noqa: SLF001
    monkeypatch.setattr(safety.sys, 'platform', 'darwin')
    assert Path('/', 'tmp') in safety._os_boundary_prefixes()  # noqa: SLF001

    # safe_rmtree allows an OS-boundary symlink root on darwin.
    fake_tmp = tmp_path / 'fake_tmp'
    fake_real = tmp_path / 'fake_real'
    fake_real.mkdir()
    child = fake_real / 'victim'
    child.mkdir()
    _symlink_or_skip(fake_tmp, fake_real)
    monkeypatch.setattr(
        safety, '_os_boundary_prefixes', lambda: frozenset({fake_tmp})
    )
    safety.safe_rmtree(fake_tmp / 'victim', root=fake_tmp)
    assert not child.exists()
    monkeypatch.undo()

    # RuntimeError from Path.home() does not crash _user_root_dirs().
    monkeypatch.setattr(
        Path,
        'home',
        classmethod(lambda _cls: (_ for _ in ()).throw(RuntimeError('no'))),
    )
    assert Path.cwd().resolve() in safety._user_root_dirs()  # noqa: SLF001


@pytest.mark.unit
def test_pinned_https_adapter_sets_sni_and_assert_hostname() -> None:
    """PinnedHTTPSAdapter configures SNI and assert_hostname on poolmanager."""
    adapter = safety.PinnedHTTPSAdapter(server_hostname='example.com')
    try:
        kw = adapter.poolmanager.connection_pool_kw
        assert kw['server_hostname'] == 'example.com'
        assert kw['assert_hostname'] == 'example.com'
    finally:
        adapter.close()


@pytest.mark.unit
def test_open_pinned_https_stream_pins_redirects_and_strips_query() -> None:
    """open_pinned_https_stream pins IPs, disables trust_env, & strips query."""
    seen_calls: list[tuple[str, dict[str, str], bool]] = []
    closed_count = 0

    def _fake_get(
        self: requests.Session, url: str, **kwargs: object
    ) -> requests.Response:
        nonlocal closed_count
        hdrs = dict(kwargs['headers'])  # type: ignore[arg-type]
        seen_calls.append((url, hdrs, self.trust_env))
        assert kwargs['allow_redirects'] is False
        assert kwargs['stream'] is True
        resp = requests.Response()
        resp.url = url

        def _close() -> None:
            nonlocal closed_count
            closed_count += 1

        resp.close = _close  # type: ignore[method-assign]
        if url.startswith('https://93.184.216.34/'):
            resp.status_code = 302
            resp.headers['Location'] = 'https://cdn.example.net/file?tok=hop2'
        elif 'err' in url:
            resp.status_code = 500
        elif 'loop' in url:
            resp.status_code = 302
            resp.headers['Location'] = 'https://cdn.example.net/loop?tok=secret'
        else:
            resp.status_code = 200
            resp._content = b'ok'  # noqa: SLF001
        return resp

    def _fake_resolve(
        url: str, *, label: str = 'https:// URL'
    ) -> tuple[str, tuple[str, ...]]:
        del label
        if 'cdn.example.net' in url:
            return url, ('198.51.100.10',)
        return url, ('93.184.216.34',)

    with (
        mock.patch.object(
            safety, 'resolve_public_https_ips', side_effect=_fake_resolve
        ),
        mock.patch.object(requests.Session, 'get', new=_fake_get),
    ):
        with safety.open_pinned_https_stream(
            'https://example.com/start?api_key=s1',
            headers={'Authorization': 'Bearer x', 'Host': 'spoofed.evil'},
        ) as resp:
            assert resp.status_code == 200
        assert len(seen_calls) == 2
        assert seen_calls[0][0] == 'https://93.184.216.34/start?api_key=s1'
        assert seen_calls[0][1]['Host'] == 'example.com'
        assert seen_calls[0][2] is False
        assert seen_calls[1][0] == 'https://198.51.100.10/file?tok=hop2'
        assert 'Authorization' not in seen_calls[1][1]
        assert closed_count == 2

        with (
            pytest.raises(requests.HTTPError) as http_exc,
            safety.open_pinned_https_stream(
                'https://cdn.example.net/err?secret=abc#frag'
            ),
        ):
            pass
        assert 'secret=abc' not in str(http_exc.value)
        assert 'frag' not in str(http_exc.value)

        with (
            pytest.raises(OSError, match='Exceeded 1 redirects') as loop_exc,
            safety.open_pinned_https_stream(
                'https://cdn.example.net/loop?secret=xyz#frag', max_redirects=1
            ),
        ):
            pass
        assert 'secret=xyz' not in str(loop_exc.value)
        assert 'frag' not in str(loop_exc.value)


@pytest.mark.unit
def test_open_pinned_https_stream_ssl_no_retry_and_redacts_errors() -> None:
    """SSLError does not fail over; RequestExceptions keep type & redact URL."""
    raw_url = 'https://example.com/data?token=topsecret#frag'
    pinned_leak = 'https://93.184.216.34/data?token=topsecret'
    leaky_req = requests.Request('GET', pinned_leak).prepare()

    # SSLError must not retry across remaining IPs.
    attempts: list[str] = []

    def _ssl_fail(
        self: requests.Session, url: str, **kwargs: object
    ) -> requests.Response:
        del self, kwargs
        attempts.append(url)
        raise requests.exceptions.SSLError(
            f'cert mismatch for {pinned_leak}', request=leaky_req
        )

    with (
        mock.patch.object(
            safety,
            'resolve_public_https_ips',
            return_value=(raw_url, ('93.184.216.34', '198.51.100.10')),
        ),
        mock.patch.object(requests.Session, 'get', new=_ssl_fail),
        pytest.raises(requests.exceptions.SSLError) as ssl_exc,
        safety.open_pinned_https_stream(raw_url),
    ):
        pass
    assert attempts == [pinned_leak]
    assert 'topsecret' not in str(ssl_exc.value)
    assert '93.184.216.34' not in str(ssl_exc.value)
    assert ssl_exc.value.__cause__ is None
    assert ssl_exc.value.request is None

    # ConnectTimeout, ReadTimeout, and custom RequestException keep semantics.
    for exc_cls in (
        requests.ConnectTimeout,
        requests.ReadTimeout,
        requests.ConnectionError,
    ):
        with (
            mock.patch.object(
                safety,
                'resolve_public_https_ips',
                return_value=(raw_url, ('93.184.216.34',)),
            ),
            mock.patch.object(
                requests.Session,
                'get',
                side_effect=exc_cls(f'boom {pinned_leak}', request=leaky_req),
            ),
            pytest.raises(exc_cls) as err_info,
            safety.open_pinned_https_stream(raw_url),
        ):
            pass
        assert type(err_info.value) is exc_cls
        assert 'https://example.com/data' in str(err_info.value)
        assert 'topsecret' not in str(err_info.value)
        assert '93.184.216.34' not in str(err_info.value)
        assert err_info.value.__cause__ is None
        assert err_info.value.request is None
    assert issubclass(requests.ConnectTimeout, requests.Timeout)


@pytest.mark.unit
def test_open_pinned_https_stream_redacts_mixed_quote_query() -> None:
    """Validation errors strip queries containing both quote characters."""
    bad_url = 'http://example.com/path?tok=a\'b"c#sec'
    with (
        pytest.raises(ValueError, match='must use https://') as exc_info,
        safety.open_pinned_https_stream(bad_url),
    ):
        pass
    msg = str(exc_info.value)
    assert 'tok=' not in msg
    assert 'sec' not in msg
    assert 'http://example.com/path' in msg


@pytest.mark.unit
def test_raise_for_status_redacted_scrubs_attached_response() -> None:
    """_raise_for_status_redacted attaches a scrubbed Response copy."""
    pinned_url = 'https://93.184.216.34/secret?token=abc#frag'
    safe_url = 'https://example.com/secret'
    resp = requests.Response()
    resp.status_code = 403
    resp.reason = 'Forbidden'
    resp.url = pinned_url
    resp.headers['Content-Type'] = 'application/json'
    resp.headers['Set-Cookie'] = 'sid=supersecret; HttpOnly'
    resp.request = requests.Request(
        'GET',
        pinned_url,
        headers={'Authorization': 'Bearer tok', 'Cookie': 'sid=supersecret'},
    ).prepare()
    resp.history = [requests.Response()]
    resp._content = b'{"leak": true}'  # noqa: SLF001

    with pytest.raises(requests.HTTPError) as exc_info:
        safety._raise_for_status_redacted(resp, safe_url)  # noqa: SLF001

    err = exc_info.value
    assert err.__cause__ is None
    assert err.request is None
    assert err.response is not None
    assert err.response is not resp
    assert err.response.status_code == 403
    assert err.response.reason == 'Forbidden'
    assert err.response.url == safe_url
    assert err.response.request is None
    assert err.response.history == []
    assert err.response.headers.get('Content-Type') == 'application/json'
    assert 'set-cookie' not in {k.lower() for k in err.response.headers}
    assert err.response.content == b''
    assert err.response.text == ''
    assert list(err.response.iter_content()) == []
    err.response.close()
    with err.response as scoped:
        assert scoped is err.response
    # Original response object is not mutated.
    assert resp.url == pinned_url
    assert resp.request is not None
    assert 'Set-Cookie' in resp.headers


@pytest.mark.unit
def test_assert_not_system_directory(tmp_path: Path) -> None:
    """assert_not_system_directory rejects OS dirs and allows .. and links."""
    if sys.platform != 'win32':
        for sys_dir in (Path('/etc'), Path('/etc/sub'), Path('/usr/bin')):
            with pytest.raises(ValueError, match='system directory'):
                safety.assert_not_system_directory(sys_dir, label='store')
        for exact_dir in (Path('/'), Path('/var'), Path('/usr')):
            with pytest.raises(ValueError, match='protected directory'):
                safety.assert_not_system_directory(exact_dir, label='store')

    real_dir = tmp_path / 'real' / 'sub'
    real_dir.mkdir(parents=True)
    safety.assert_not_system_directory(real_dir / '..' / 'sub', label='store')
    sym_parent = tmp_path / 'sym'
    _symlink_or_skip(sym_parent, tmp_path / 'real')
    safety.assert_not_system_directory(sym_parent / 'sub', label='store')
    if sys.platform != 'win32':
        sym_etc = tmp_path / 'sym_etc'
        _symlink_or_skip(sym_etc, Path('/etc'))
        with pytest.raises(ValueError, match='system directory'):
            safety.assert_not_system_directory(sym_etc / 'sub', label='store')
    with (
        mock.patch.object(Path, 'resolve', side_effect=OSError('loop')),
        pytest.raises(ValueError, match='Cannot resolve store'),
    ):
        safety.assert_not_system_directory(real_dir, label='store')
