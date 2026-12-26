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

"""Tests for Zarr storage and GCS utilities."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import tempfile
import types
import warnings
from pathlib import Path, PureWindowsPath

import aiohttp
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from openhydronet.multimet import utils as mm_utils
from openhydronet.multimet.utils import gcs as gcs_utils
from openhydronet.multimet.utils import storage
from openhydronet.multimet.utils.storage import (
    decode_basin_id,
    is_remote_target,
    normalize_utc_date,
    parse_cf_time_coordinate,
    positive_int,
    resolve_zarr_target,
)

pytestmark = pytest.mark.unit


def _install_fake_gcsfs(monkeypatch: pytest.MonkeyPatch, fs_cls: type) -> None:
    """Register a stub ``gcsfs`` module providing ``GCSFileSystem``."""
    fake_mod = types.ModuleType('gcsfs')
    fake_mod.GCSFileSystem = fs_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'gcsfs', fake_mod)


def _write_2d_store(
    target: Path, values: list[list[float]], dates: pd.DatetimeIndex
) -> str:
    """Write a minimal ``(time, x)`` Zarr store for resume tests."""
    storage.write_dataset_batch_to_zarr(
        xr.Dataset(
            {'v': (['time', 'x'], values)},
            coords={'time': dates, 'x': [0, 1]},
        ),
        str(target),
        is_initial_write=True,
        consolidated=False,
    )
    return str(target)


class TestTargetResolution:
    """Verify remote URI, POSIX local, and Windows target classification."""

    @pytest.mark.parametrize(
        ('raw', 'expected'),
        [
            (
                'gs://example-bucket/daily.zarr',
                ('gs://example-bucket/daily.zarr', True),
            ),
            ('s3://bucket/x.zarr', ('s3://bucket/x.zarr', True)),
            ('gcs://bucket/x.zarr', ('gcs://bucket/x.zarr', True)),
            ('/data/out/daily.zarr', ('/data/out/daily.zarr', False)),
            ('./daily.zarr', ('./daily.zarr', False)),
            ('../daily.zarr', ('../daily.zarr', False)),
            ('daily.zarr', ('daily.zarr', False)),
            ('output/daily.zarr', ('output/daily.zarr', False)),
            ('~/daily.zarr', ('~/daily.zarr', False)),
            (
                'file:///data/daily.zarr',
                (os.path.normpath('/data/daily.zarr'), False),
            ),
            (
                r'C:\Users\runneradmin\AppData\Local\Temp\pytest-0\daily.zarr',
                (
                    r'C:\Users\runneradmin\AppData\Local\Temp\pytest-0\daily.zarr',
                    False,
                ),
            ),
            (
                r'C:/Users/runneradmin/daily.zarr',
                (r'C:/Users/runneradmin/daily.zarr', False),
            ),
            (r'D:\data\daily.zarr', (r'D:\data\daily.zarr', False)),
            (
                r'\\fileserver\share\daily.zarr',
                (r'\\fileserver\share\daily.zarr', False),
            ),
            (r'.\output\daily.zarr', (r'.\output\daily.zarr', False)),
        ],
    )
    def test_resolve_zarr_target(
        self, raw: str, expected: tuple[str, bool]
    ) -> None:
        """Verify target resolution across remote, local, and Windows paths."""
        assert resolve_zarr_target(raw) == expected

    def test_drive_letter_is_local_and_empty_rejected(self) -> None:
        """Verify Windows drive letters stay local and empty target fails."""
        assert is_remote_target(r'C:\data\daily.zarr') is False
        with pytest.raises(ValueError, match='non-empty'):
            resolve_zarr_target('')

    @pytest.mark.parametrize(
        'bad_target',
        [
            'simplecache::gs://bucket/x.zarr',
            'memory::/tmp/x.zarr',
            'gs://bad::host/x.zarr',
            's3://bucket/x.zarr::file:///etc/passwd',
            'https://[2606:4700::1]a::b/x.zarr',
        ],
    )
    def test_rejects_fsspec_chaining(self, bad_target: str) -> None:
        """Verify fsspec '::' protocol chaining is rejected."""
        with pytest.raises(ValueError, match='::'):
            resolve_zarr_target(bad_target)

    @pytest.mark.parametrize(
        'bad_target',
        [
            'az://c/x.zarr',
            'http://example.com/x.zarr',
            'memory://x.zarr',
            'zip://x.zarr',
            'ftp://example.com/x.zarr',
        ],
    )
    def test_rejects_disallowed_schemes(self, bad_target: str) -> None:
        """Verify URI schemes outside the allowlist are rejected."""
        with pytest.raises(ValueError, match='Unsupported Zarr target scheme'):
            resolve_zarr_target(bad_target)

    def test_file_uri_decoding_and_host_rejection(self) -> None:
        """Verify file:// decodes percent-escapes and rejects remote hosts."""
        assert resolve_zarr_target('file:///data/my%20store/daily.zarr') == (
            os.path.normpath('/data/my store/daily.zarr'),
            False,
        )
        assert resolve_zarr_target('file://localhost/data/daily.zarr') == (
            os.path.normpath('/data/daily.zarr'),
            False,
        )
        for bad_file in (
            'file://evil.example/share/daily.zarr',
            'file://user@localhost/data/daily.zarr',
            'file://localhost:80/data/daily.zarr',
            'file:///data/daily.zarr?x=1',
            'file://',
        ):
            with pytest.raises(ValueError, match='file://'):
                resolve_zarr_target(bad_file)

    def test_https_target_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify https:// allows public IPv6/hosts and rejects private IPs."""
        assert resolve_zarr_target('https://[2606:4700::1]/daily.zarr') == (
            'https://[2606:4700::1]/daily.zarr',
            True,
        )
        with pytest.raises(ValueError, match='public IP'):
            resolve_zarr_target('https://[::1]/daily.zarr')
        with pytest.raises(ValueError, match='public IP'):
            resolve_zarr_target('https://127.0.0.1/daily.zarr')
        monkeypatch.setattr(
            storage,
            'validate_public_https_url',
            lambda url, **_kw: url,
        )
        assert resolve_zarr_target('https://example.com/daily.zarr') == (
            'https://example.com/daily.zarr',
            True,
        )


class TestCFTimeCoordinateParsing:
    """Verify CF time coordinate decoding across units, epochs, and errors."""

    def test_parses_hours_and_preserves_time_of_day(self) -> None:
        """Verify CF unit parsing preserves non-midnight epoch time-of-day."""
        hours_idx = parse_cf_time_coordinate(
            np.array([0, 24, 48], dtype=np.int64),
            {'units': 'hours since 2024-01-01 00:00:00'},
        )
        assert list(hours_idx) == list(
            pd.date_range('2024-01-01', '2024-01-03')
        )

        noon_idx = parse_cf_time_coordinate(
            np.array([0, 1], dtype=np.int64),
            {'units': 'days since 2024-01-01 12:00:00'},
        )
        assert list(noon_idx) == [
            pd.Timestamp('2024-01-01 12:00:00'),
            pd.Timestamp('2024-01-02 12:00:00'),
        ]

        sec_idx = parse_cf_time_coordinate(
            np.array([0, 3600], dtype=np.int64),
            {'units': 's since 2024-01-01 00:00:00'},
        )
        assert list(sec_idx) == [
            pd.Timestamp('2024-01-01 00:00:00'),
            pd.Timestamp('2024-01-01 01:00:00'),
        ]

    def test_rejects_numeric_time_without_units(self) -> None:
        """Verify numeric time arrays without CF units raise ValueError."""
        with pytest.raises(ValueError, match='lacks a valid CF'):
            parse_cf_time_coordinate(np.array([0, 1, 2], dtype=np.int64), {})


class TestZarrStorageAndResume:
    """Verify Zarr inspection, open, batch/in-place writes, and resume."""

    def test_append_preserves_and_reconsolidates_root_attrs(
        self, tmp_path: Path
    ) -> None:
        """Verify append keeps custom attrs and reconsolidates metadata."""
        target = str(tmp_path / 'consolidated.zarr')

        def _batch(date: str, title: str) -> xr.Dataset:
            return xr.Dataset(
                {'v': (['time'], [1.0])},
                coords={'time': [pd.Timestamp(date)]},
                attrs={'title': title},
            )

        storage.write_dataset_batch_to_zarr(
            _batch('2025-01-01', 'old title'),
            target,
            is_initial_write=True,
            consolidated=True,
        )
        root = zarr.open_group(target, mode='r+')
        root.attrs['custom_attr'] = 'kept_on_consolidate'

        storage.write_dataset_batch_to_zarr(
            _batch('2025-01-02', 'new title'),
            target,
            is_initial_write=False,
            consolidated=True,
        )
        with storage.open_zarr_store(target) as opened:
            assert opened.attrs['custom_attr'] == 'kept_on_consolidate'
            assert opened.attrs['title'] == 'new title'

    def test_write_zarr_v3_avoids_consolidated_warning_and_v2_consolidates(
        self, tmp_path: Path
    ) -> None:
        """Verify v3 skips consolidated=True while v2 retains .zmetadata."""
        ds1 = xr.Dataset(
            {'v': (['time'], [1.0])},
            coords={'time': [pd.Timestamp('2025-01-01')]},
        )
        ds2 = xr.Dataset(
            {'v': (['time'], [2.0])},
            coords={'time': [pd.Timestamp('2025-01-02')]},
        )
        v3_target = str(tmp_path / 'v3.zarr')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            storage.write_dataset_batch_to_zarr(
                ds1, v3_target, is_initial_write=True, consolidated=True
            )
            storage.write_dataset_batch_to_zarr(
                ds2, v3_target, is_initial_write=False, consolidated=True
            )
        assert not [
            w for w in caught if type(w.message).__name__ == 'ZarrUserWarning'
        ]
        assert storage.inspect_zarr_store(v3_target)[1:4] == (
            False,
            True,
            False,
        )

        v2_target = str(tmp_path / 'v2.zarr')
        ds1.to_zarr(v2_target, mode='w', zarr_format=2, consolidated=True)
        root = zarr.open_group(v2_target, mode='r+')
        root.attrs['kept'] = 'yes'
        storage.write_dataset_batch_to_zarr(
            ds2, v2_target, is_initial_write=False, consolidated=True
        )
        assert storage.inspect_zarr_store(v2_target)[1:4] == (False, True, True)
        with xr.open_zarr(v2_target, consolidated=True) as opened:
            assert opened.attrs['kept'] == 'yes'
            assert len(opened['time']) == 2

    def test_inspect_zarr_store_overwrite_refuses_symlink(
        self, tmp_path: Path
    ) -> None:
        """Verify overwrite=True refuses deleting a leaf symlink store."""
        victim = tmp_path / 'victim.zarr'
        victim.mkdir()
        (victim / '.zgroup').write_text('{"zarr_format": 2}', encoding='utf-8')
        sentinel = victim / 'keep.txt'
        sentinel.write_text('precious', encoding='utf-8')
        link = tmp_path / 'link.zarr'
        link.symlink_to(victim, target_is_directory=True)

        with pytest.raises(ValueError, match='symlink'):
            storage.inspect_zarr_store(str(link), overwrite=True)
        assert sentinel.read_text(encoding='utf-8') == 'precious'

    def test_remove_local_store_dir_dotdot_symlink_parent_and_guards(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify .. and symlinked ancestors succeed while unsafe paths fail."""
        # 1. Relative '../daily.zarr' succeeds for overwrite and direct removal.
        work = tmp_path / 'work'
        work.mkdir()
        rel_store = tmp_path / 'daily.zarr'
        rel_store.mkdir()
        (rel_store / '.zgroup').write_text(
            '{"zarr_format": 2}', encoding='utf-8'
        )
        monkeypatch.chdir(work)
        _, is_remote, exists, has_cons, _ = storage.inspect_zarr_store(
            '../daily.zarr', overwrite=True
        )
        assert (is_remote, exists, has_cons) == (False, False, False)
        assert not rel_store.exists()

        # 2. Store under a symlinked ancestor directory succeeds.
        real_parent = tmp_path / 'real_data'
        real_parent.mkdir()
        sym_parent = tmp_path / 'mnt_data'
        sym_parent.symlink_to(real_parent, target_is_directory=True)
        nested_store = real_parent / 'sym_daily.zarr'
        nested_store.mkdir()
        (nested_store / '.zgroup').write_text(
            '{"zarr_format": 2}', encoding='utf-8'
        )
        storage.inspect_zarr_store(
            str(sym_parent / 'sym_daily.zarr'), overwrite=True
        )
        assert not nested_store.exists()
        assert real_parent.is_dir()

        # 3. Missing path is a safe no-op.
        storage.remove_local_store_dir(tmp_path / 'missing.zarr')

        # 4. Leaf symlink, regular file, empty string, and roots are rejected.
        victim = tmp_path / 'victim.zarr'
        victim.mkdir()
        (victim / 'keep.txt').write_text('safe', encoding='utf-8')
        leaf_link = tmp_path / 'leaf_link.zarr'
        leaf_link.symlink_to(victim, target_is_directory=True)
        with pytest.raises(ValueError, match='symlink'):
            storage.remove_local_store_dir(leaf_link)
        assert (victim / 'keep.txt').read_text(encoding='utf-8') == 'safe'

        reg_file = tmp_path / 'not_a_dir.zarr'
        reg_file.write_text('file', encoding='utf-8')
        with pytest.raises(ValueError, match='non-directory'):
            storage.remove_local_store_dir(reg_file)
        assert reg_file.is_file()

        for bad in ('', '   '):
            with pytest.raises(ValueError, match='non-empty'):
                storage.remove_local_store_dir(bad)

        for root in (
            Path('/'),
            Path.home(),
            Path(tempfile.gettempdir()),
            work,
        ):
            with pytest.raises(ValueError, match='dangerous root'):
                storage.remove_local_store_dir(root)

        if sys.platform != 'win32':
            rmtree_calls: list[object] = []
            monkeypatch.setattr(storage.shutil, 'rmtree', rmtree_calls.append)
            for sys_path in (Path('/etc'), Path('/var'), Path('/usr/bin')):
                with pytest.raises(
                    ValueError, match=r'system directory|protected directory'
                ):
                    storage.remove_local_store_dir(sys_path)
            sym_etc = tmp_path / 'sym_etc'
            sym_etc.symlink_to(Path('/etc'), target_is_directory=True)
            with pytest.raises(ValueError, match='system directory'):
                storage.remove_local_store_dir(sym_etc / 'sub')
            assert rmtree_calls == []

    def test_non_axis_zero_time_chunk_order(self, tmp_path: Path) -> None:
        """Verify time_chunk_size applies to the time axis even when axis!=0."""
        target = str(tmp_path / 'non_axis0.zarr')
        ds = xr.Dataset(
            {'v': (['x', 'time'], np.ones((4, 6), dtype=np.float32))},
            coords={
                'x': np.arange(4),
                'time': pd.date_range('2025-01-01', periods=6),
            },
        )
        storage.write_dataset_batch_to_zarr(
            ds,
            target,
            is_initial_write=True,
            consolidated=False,
            time_chunk_size=2,
        )
        arr = zarr.open_group(target, mode='r')['v']
        assert arr.chunks == (4, 2)

    def test_plan_archive_resume_validations(self, tmp_path: Path) -> None:
        """Verify resume rejects trailing NaNs, interior gaps, and gaps."""
        trailing = _write_2d_store(
            tmp_path / 'trailing_nan.zarr',
            [[1.0, 2.0], [np.nan, np.nan]],
            pd.date_range('2025-01-01', '2025-01-02'),
        )
        with pytest.raises(ValueError, match='trailing NaN'):
            storage.plan_archive_resume(
                trailing, pd.date_range('2025-01-01', '2025-01-03')
            )

        interior = _write_2d_store(
            tmp_path / 'interior_gap.zarr',
            [[1.0, 2.0], [3.0, 4.0]],
            pd.DatetimeIndex(['2025-01-01', '2025-01-03']),
        )
        with pytest.raises(ValueError, match='strictly contiguous daily'):
            storage.plan_archive_resume(
                interior, pd.date_range('2025-01-01', '2025-01-04')
            )

        valid_store = _write_2d_store(
            tmp_path / 'valid.zarr',
            [[1.0, 2.0], [3.0, 4.0]],
            pd.date_range('2025-01-01', '2025-01-02'),
        )
        with pytest.raises(ValueError, match='expected 2025-01-03'):
            storage.plan_archive_resume(
                valid_store, pd.date_range('2025-01-04', '2025-01-05')
            )
        with pytest.raises(ValueError, match='append_dates are not strictly'):
            storage.plan_archive_resume(
                valid_store,
                pd.DatetimeIndex(['2025-01-03', '2025-01-05']),
            )

    def test_in_place_writes_empty_noop_errors_and_scale_factor(
        self, tmp_path: Path
    ) -> None:
        """Verify empty no-op, date/coord checks, and CF scale_factor."""
        # Empty batch is a safe no-op even on a non-existent path.
        empty_batch = xr.Dataset(
            {'v': (['time', 'x'], np.empty((0, 2), dtype=np.float32))},
            coords={'time': pd.DatetimeIndex([]), 'x': [0, 1]},
        )
        storage.write_dataset_batch_in_place(
            empty_batch, str(tmp_path / 'never_created.zarr')
        )
        assert not (tmp_path / 'never_created.zarr').exists()

        # CF packed int16 scale_factor is preserved across region updates.
        packed = str(tmp_path / 'packed.zarr')
        init_ds = xr.Dataset(
            {
                'v': (
                    ['time', 'latitude', 'longitude'],
                    np.full((2, 2, 2), 1.25, dtype=np.float32),
                )
            },
            coords={
                'time': pd.date_range('2025-01-01', periods=2),
                'latitude': [-10.0, 10.0],
                'longitude': [-20.0, 20.0],
            },
        )
        init_ds.to_zarr(
            packed,
            mode='w',
            consolidated=False,
            encoding={
                'v': {
                    'dtype': 'int16',
                    'scale_factor': 0.01,
                    'add_offset': 0.0,
                    '_FillValue': -9999,
                }
            },
        )
        update_ds = xr.Dataset(
            {
                'v': (
                    ['time', 'latitude', 'longitude'],
                    np.full((1, 2, 2), 3.45, dtype=np.float32),
                )
            },
            coords={
                'time': [pd.Timestamp('2025-01-02')],
                'latitude': [-10.0, 10.0],
                'longitude': [-20.0, 20.0],
            },
        )
        storage.write_dataset_batch_in_place(update_ds, packed)

        with storage.open_zarr_store(packed) as opened:
            assert np.allclose(opened['v'].isel(time=0).to_numpy(), 1.25)
            assert np.allclose(opened['v'].isel(time=1).to_numpy(), 3.45)
        raw_v = zarr.open_group(packed, mode='r')['v']
        assert raw_v.dtype == np.int16
        assert raw_v.attrs['scale_factor'] == pytest.approx(0.01)

        missing_date = update_ds.assign_coords(
            time=[pd.Timestamp('2025-01-05')]
        )
        with pytest.raises(ValueError, match='Dates not found'):
            storage.write_dataset_batch_in_place(missing_date, packed)

        flipped_lat = update_ds.assign_coords(latitude=[10.0, -10.0])
        with pytest.raises(ValueError, match='latitude'):
            storage.write_dataset_batch_in_place(flipped_lat, packed)
        with pytest.raises(ValueError, match='latitude'):
            storage.write_dataset_batch_to_zarr(
                flipped_lat, packed, is_initial_write=False, consolidated=False
            )

    def test_inspect_and_open_zarr_v2_v3_and_gcs_trailing_slash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify v2/v3 metadata probing, missing open error, and GCS slash."""
        v2_store = tmp_path / 'zgroup_only.zarr'
        v2_store.mkdir()
        (v2_store / '.zgroup').write_text(
            '{"zarr_format": 2}', encoding='utf-8'
        )
        assert storage.inspect_zarr_store(str(v2_store))[1:4] == (
            False,
            True,
            False,
        )

        v3_cons = tmp_path / 'v3_cons.zarr'
        v3_cons.mkdir()
        (v3_cons / 'zarr.json').write_text(
            json.dumps(
                {'zarr_format': 3, 'consolidated_metadata': {'metadata': {}}}
            ),
            encoding='utf-8',
        )
        assert storage.inspect_zarr_store(str(v3_cons))[1:4] == (
            False,
            True,
            True,
        )

        v3_uncons = tmp_path / 'v3_uncons.zarr'
        v3_uncons.mkdir()
        (v3_uncons / 'zarr.json').write_text(
            json.dumps({'zarr_format': 3}), encoding='utf-8'
        )
        assert storage.inspect_zarr_store(str(v3_uncons))[1:4] == (
            False,
            True,
            False,
        )

        with pytest.raises(FileNotFoundError, match='does not exist'):
            storage.open_zarr_store(tmp_path / 'does_not_exist.zarr')

        # Trailing slash on gs:// URI must be stripped before mapper & probe.
        mapper_paths: list[str] = []
        probed_paths: list[str] = []

        class _FakeMapper:
            def __init__(self, fs: object, root: str) -> None:
                self.fs = fs
                self.root = root

        class _FakeGCSFS:
            def get_mapper(self, path: str) -> _FakeMapper:
                mapper_paths.append(path)
                return _FakeMapper(self, path)

            def exists(self, path: str) -> bool:
                probed_paths.append(path)
                return path == 'example-bucket/store/zarr.json'

            def cat_file(self, path: str) -> bytes:
                assert path == 'example-bucket/store/zarr.json'
                return json.dumps(
                    {
                        'zarr_format': 3,
                        'consolidated_metadata': {'metadata': {}},
                    }
                ).encode('utf-8')

        _install_fake_gcsfs(monkeypatch, _FakeGCSFS)

        _, is_remote, exists, has_cons, _ = storage.inspect_zarr_store(
            'gs://example-bucket/store/'
        )
        assert (is_remote, exists, has_cons) == (True, True, True)
        assert mapper_paths == ['example-bucket/store']
        assert all('//' not in p for p in probed_paths)

    def test_managed_cache_dir_safety_and_root_rejection(
        self, tmp_path: Path
    ) -> None:
        """Verify non-destructive cleanup and rejection of empty/root paths."""
        user_dir = tmp_path / 'existing_cache'
        user_dir.mkdir()
        preexisting = user_dir / 'keep_me.txt'
        preexisting.write_text('important user data', encoding='utf-8')

        with storage.managed_cache_dir(
            str(user_dir), cleanup_cache=True, prefix='test_'
        ) as cache_path:
            (Path(cache_path) / 'downloaded.nc').write_text(
                't', encoding='utf-8'
            )
            new_subdir = Path(cache_path) / 'new_subdir'
            new_subdir.mkdir()
            (new_subdir / 'nested.bin').write_bytes(b'123')

        assert preexisting.read_text(encoding='utf-8') == 'important user data'
        assert not (user_dir / 'downloaded.nc').exists()
        assert not (user_dir / 'new_subdir').exists()

        for bad_cache in (
            '',
            '   ',
            '/',
            str(Path.home()),
            tempfile.gettempdir(),
            str(Path.cwd()),
        ):
            with (
                pytest.raises(ValueError, match=r'cache_dir|dangerous root'),
                storage.managed_cache_dir(bad_cache, cleanup_cache=True),
            ):
                pass


class TestGcsUtilities:
    """Verify GCS traversal guards, wildcards, rollback, and project cfg."""

    def test_gcs_slip_rejection_in_download_and_sync(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify '..' object keys are rejected in download and sync helpers."""

        class _MaliciousGCSFS:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def exists(self, path: str) -> bool:
                del path
                return True

            def find(self, path: str) -> list[str]:
                del path
                return ['example-bucket/prefix/../escape.txt']

            def get_file(self, remote: str, local: str) -> None:
                del remote
                Path(local).write_bytes(b'pwned')

        _install_fake_gcsfs(monkeypatch, _MaliciousGCSFS)

        with pytest.raises(ValueError, match='Unsafe path segment'):
            gcs_utils.download_directory_from_gcs(
                'gs://example-bucket/prefix', tmp_path / 'dl_dest'
            )
        with pytest.raises(ValueError, match='Unsafe path segment'):
            gcs_utils.sync_gcs_directory(
                'gs://example-bucket/prefix', tmp_path / 'sync_dest'
            )
        assert not (tmp_path / 'escape.txt').exists()

    def test_gcs_directory_download_and_sync_skip_folder_placeholders(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify 0-byte GCS folder placeholder objects are safely skipped."""

        class _PlaceholderGCSFS:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def exists(self, path: str) -> bool:
                del path
                return True

            def find(self, path: str) -> list[str]:
                del path
                return [
                    'example-bucket/prefix',
                    'example-bucket/prefix/subdir/',
                    'example-bucket/prefix/subdir/data.txt',
                ]

            def get_file(self, remote: str, local: str) -> None:
                assert remote.endswith('data.txt')
                Path(local).write_text('ok', encoding='utf-8')

        _install_fake_gcsfs(monkeypatch, _PlaceholderGCSFS)

        dl_dir = gcs_utils.download_directory_from_gcs(
            'gs://example-bucket/prefix', tmp_path / 'dl_ok'
        )
        assert (dl_dir / 'subdir' / 'data.txt').read_text(
            encoding='utf-8'
        ) == 'ok'

        sync_dir = gcs_utils.sync_gcs_directory(
            'gs://example-bucket/prefix', tmp_path / 'sync_ok'
        )
        assert (sync_dir / 'subdir' / 'data.txt').read_text(
            encoding='utf-8'
        ) == 'ok'

    def test_wildcard_gcs_path_exists_and_timeout_forwarding(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify wildcard checks use fs.glob and timeouts forward to gcsfs."""
        captured_kwargs: list[dict[str, object]] = []
        glob_calls: list[str] = []

        class _FakeGCSFS:
            def __init__(self, **kwargs: object) -> None:
                captured_kwargs.append(kwargs)

            def exists(self, path: str) -> bool:
                del path
                return True

            def glob(self, pattern: str) -> list[str]:
                glob_calls.append(pattern)
                return ['example-bucket/data/a.nc']

            def get(self, remote: str, local: str) -> None:
                del remote
                Path(local).write_bytes(b'ok-bytes')

        _install_fake_gcsfs(monkeypatch, _FakeGCSFS)

        assert (
            gcs_utils.gcs_path_exists('gs://example-bucket/data/*.nc') is True
        )
        assert glob_calls == ['example-bucket/data/*.nc']

        out = gcs_utils.download_file_from_gcs(
            'gs://example-bucket/file.txt', tmp_path / 'file.txt', timeout=42
        )
        assert out.read_bytes() == b'ok-bytes'
        assert captured_kwargs[-1]['timeout'] == 42
        assert captured_kwargs[-1]['requests_timeout'] == 42

    def test_directory_download_swap_rollback_restores_original(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify backup-rename recovery restores dest_dir if swap fails."""
        dest = tmp_path / 'target_dir'
        dest.mkdir()
        (dest / 'existing.txt').write_text('original', encoding='utf-8')

        class _FakeGCSFS:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def exists(self, path: str) -> bool:
                del path
                return True

            def find(self, path: str) -> list[str]:
                del path
                return ['example-bucket/dir/new.txt']

            def get_file(self, remote: str, local: str) -> None:
                del remote
                Path(local).write_text('replacement', encoding='utf-8')

        _install_fake_gcsfs(monkeypatch, _FakeGCSFS)

        orig_rename = Path.rename

        def _failing_rename(self: Path, target: Path) -> Path:
            if self.name.endswith('.tmp') and target == dest:
                raise OSError('simulated rename failure')
            return orig_rename(self, target)

        monkeypatch.setattr(Path, 'rename', _failing_rename)

        with pytest.raises(OSError, match='simulated rename failure'):
            gcs_utils.download_directory_from_gcs(
                'gs://example-bucket/dir', dest
            )
        assert (dest / 'existing.txt').read_text(encoding='utf-8') == 'original'
        assert not list(tmp_path.glob('*.tmp'))

    def test_configure_gcp_project_preserves_quota_project_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify configure_gcp_project does not delete quota project env."""
        monkeypatch.setenv('GOOGLE_CLOUD_QUOTA_PROJECT', 'quota-proj')
        monkeypatch.delenv('GOOGLE_CLOUD_PROJECT', raising=False)
        monkeypatch.delenv('CLOUDSDK_CORE_PROJECT', raising=False)

        configured = gcs_utils.configure_gcp_project('billing-proj')
        assert configured == 'billing-proj'
        assert os.environ['GOOGLE_CLOUD_PROJECT'] == 'billing-proj'
        assert os.environ['CLOUDSDK_CORE_PROJECT'] == 'billing-proj'
        assert os.environ['GOOGLE_CLOUD_QUOTA_PROJECT'] == 'quota-proj'

    def test_gcs_path_helpers_handle_windows_paths_and_backslashes(
        self,
    ) -> None:
        """Verify PureWindowsPath and backslash GCS URIs normalize cleanly."""
        win_gs = PureWindowsPath('gs://bucket/path/to/file')
        win_gcs = PureWindowsPath('gcs://bucket/path')
        assert gcs_utils.is_gcs_path(win_gs) is True
        assert gcs_utils.is_gcs_path(win_gcs) is True
        assert gcs_utils.is_gcs_path(r'gs:\bucket\path') is True
        assert gcs_utils.is_gcs_path(r'gcs:\bucket\path') is True
        assert gcs_utils.is_gcs_path(r'C:\Users\runner\data') is False

        assert (
            gcs_utils.normalize_gcs_path(win_gs) == 'gs://bucket/path/to/file'
        )
        assert gcs_utils.normalize_gcs_path(win_gcs) == 'gcs://bucket/path'
        assert (
            gcs_utils.normalize_gcs_path(r'gs:\bucket\path')
            == 'gs://bucket/path'
        )
        assert (
            gcs_utils.normalize_gcs_path(r'gcs:\bucket\path')
            == 'gcs://bucket/path'
        )
        assert (
            gcs_utils.normalize_gcs_path(r'C:\Users\runner\data')
            == r'C:\Users\runner\data'
        )

    def test_cleanup_protects_descendants_of_protected_paths(
        self, tmp_path: Path
    ) -> None:
        """Verify cleanup_created_paths never deletes inside protected dirs."""
        protected_root = tmp_path / 'protected_root'
        protected_root.mkdir()
        nested_target = protected_root / 'nested_staging'

        with storage.cleanup_created_paths(
            [nested_target], protected_paths=[protected_root]
        ):
            nested_target.mkdir()
            (nested_target / 'keep.txt').write_text('safe', encoding='utf-8')

        assert (nested_target / 'keep.txt').read_text(
            encoding='utf-8'
        ) == 'safe'

    def test_inspect_zarr_store_refuses_bucket_root_overwrite(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify remote overwrite=True refuses deleting a GCS bucket root."""
        rm_called: list[str] = []

        class _BucketRootFS:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def exists(self, path: str) -> bool:
                return path.endswith('/.zgroup')

            def get_mapper(self, root: str) -> object:
                return types.SimpleNamespace(fs=self, root=root)

            def rm(self, path: str, *, recursive: bool = False) -> None:
                del recursive
                rm_called.append(path)

        _install_fake_gcsfs(monkeypatch, _BucketRootFS)

        with pytest.raises(ValueError, match='GCS bucket root'):
            storage.inspect_zarr_store('gs://example-bucket', overwrite=True)
        assert rm_called == []

    def test_make_gcs_filesystem_token_and_aiohttp_timeout_and_split(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify make_gcs_filesystem forwards auth/aiohttp args and split."""
        captured: list[dict[str, object]] = []

        class _CapturingFS:
            def __init__(self, **kwargs: object) -> None:
                captured.append(kwargs)

        _install_fake_gcsfs(monkeypatch, _CapturingFS)

        mm_utils.make_gcs_filesystem(
            token='anon',  # noqa: S106
            project='demo-proj',
            timeout=30,
            aiohttp_timeout={'total': 45, 'sock_read': 15},
            session_kwargs={'trust_env': True},
        )
        assert captured[-1]['token'] == 'anon'  # noqa: S105
        assert captured[-1]['project'] == 'demo-proj'
        assert captured[-1]['timeout'] == 30
        assert captured[-1]['requests_timeout'] == 30
        sess_kw = captured[-1]['session_kwargs']
        assert isinstance(sess_kw, dict)
        assert sess_kw['trust_env'] is True
        assert isinstance(sess_kw['timeout'], aiohttp.ClientTimeout)
        assert sess_kw['timeout'].total == 45
        assert sess_kw['timeout'].sock_read == 15

        assert gcs_utils.split_local_or_gcs('gs://b/a') == (None, 'gs://b/a')
        assert gcs_utils.split_local_or_gcs('gs://b/a', 'gs://b/explicit') == (
            None,
            'gs://b/explicit',
        )
        assert gcs_utils.split_local_or_gcs('/local/dir', 'gs://b/a') == (
            Path('/local/dir'),
            'gs://b/a',
        )
        assert gcs_utils.split_local_or_gcs(None, None) == (None, None)


class TestSharedStoragePrimitives:
    """Verify normalize_utc_date, positive_int, decode_basin_id, & cleanup."""

    def test_normalize_utc_date_variants_and_rejections(self) -> None:
        """Verify UTC midnight normalization and NaT/None/bool rejections."""
        expected = pd.Timestamp('2025-03-15')
        tz_plus3 = datetime.timezone(datetime.timedelta(hours=3))
        for raw in (
            '2025-03-15',
            '2025-03-15 18:30:00',
            '2025-03-16 01:00:00+03:00',
            datetime.date(2025, 3, 15),
            datetime.datetime(2025, 3, 15, 22, 0),  # noqa: DTZ001
            datetime.datetime(2025, 3, 16, 1, 0, tzinfo=tz_plus3),
            pd.Timestamp('2025-03-15T12:00:00Z'),
            np.datetime64('2025-03-15'),
        ):
            res = normalize_utc_date(raw)
            assert res == expected
            assert res.tzinfo is None

        for bad in (
            None,
            True,
            False,
            pd.NaT,
            'NaT',
            '',
            '   ',
            np.datetime64('NaT'),
            float('nan'),
        ):
            with pytest.raises(ValueError, match='Invalid date value'):
                normalize_utc_date(bad)  # type: ignore[arg-type]

    def test_positive_int_and_decode_basin_id(self) -> None:
        """Verify positive_int validator and byte/string basin ID decoding."""
        assert positive_int('1') == 1
        assert positive_int('42') == 42
        for bad in ('0', '-3', 'abc', True, False):
            with pytest.raises(argparse.ArgumentTypeError):
                positive_int(bad)  # type: ignore[arg-type]

        assert decode_basin_id(b'camels_01013500') == 'camels_01013500'
        assert decode_basin_id(np.bytes_(b'hybas_712')) == 'hybas_712'
        assert decode_basin_id('us_01') == 'us_01'
        assert decode_basin_id(12345) == '12345'
        assert mm_utils.normalize_utc_date is normalize_utc_date
        assert mm_utils.positive_int is positive_int
        assert mm_utils.decode_basin_id is decode_basin_id

    def test_remove_created_cache_files_extra_dirs_safety(
        self, tmp_path: Path
    ) -> None:
        """Verify extra_dirs removes real caches but never symlinks/roots."""
        real_dir = tmp_path / 'downloaded_gdb'
        real_dir.mkdir()
        (real_dir / 'layer.bin').write_bytes(b'data')
        real_file = tmp_path / 'downloaded.parquet'
        real_file.write_bytes(b'pq')

        victim_dir = tmp_path / 'victim_dir'
        victim_dir.mkdir()
        sentinel = victim_dir / 'keep.txt'
        sentinel.write_text('precious', encoding='utf-8')
        symlink_dir = tmp_path / 'gdb_symlink'
        symlink_dir.symlink_to(victim_dir, target_is_directory=True)

        storage.remove_created_cache_files(
            set(),
            extra_dirs=(
                real_dir,
                real_file,
                symlink_dir,
                Path('/'),
                Path.cwd(),
            ),
        )
        assert not real_dir.exists()
        assert not real_file.exists()
        assert symlink_dir.is_symlink()
        assert sentinel.read_text(encoding='utf-8') == 'precious'
