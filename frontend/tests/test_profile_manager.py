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
"""Unit tests for `ProfileManager`."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import pytest

from frontend import config, profile_manager
from frontend.profile_manager import (
    ProfileManager,
    _safe_rmtree,
    _sanitize_username,
    get_profile_manager,
)


def _sample_feature(
    basin_id: str = 'us_03338780', name: str = 'Sample River'
) -> dict[str, object]:
    """Build a minimal valid GeoJSON Feature dictionary."""
    return {
        'type': 'Feature',
        'id': basin_id,
        'properties': {
            'catchment_id': basin_id,
            'name': name,
            'area_km2': 125.0,
        },
        'geometry': {
            'type': 'Polygon',
            'coordinates': [
                [
                    [-87.0, 40.0],
                    [-86.5, 40.0],
                    [-86.5, 40.5],
                    [-87.0, 40.0],
                ]
            ],
        },
    }


@pytest.mark.unit
class ProfileManagerTest(unittest.TestCase):
    """Verify profile creation, isolation, security, and concurrency."""

    def setUp(self) -> None:
        """Create a temporary profiles directory and `ProfileManager`."""
        super().setUp()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.profiles_root = Path(self.temp_dir.name) / 'profiles'
        self.pm = ProfileManager(profiles_dir=self.profiles_root)

    def tearDown(self) -> None:
        """Clean up the temporary profiles directory."""
        self.temp_dir.cleanup()
        super().tearDown()

    @pytest.mark.unit
    def test_guest_default_state(self) -> None:
        """Verify the default session starts as `guest` with no watersheds."""
        assert self.pm.active_username == 'guest'
        info = self.pm.get_profile_info()
        assert info['username'] == 'guest'
        assert info['is_guest']
        assert self.pm.load_watersheds() == []

    @pytest.mark.unit
    def test_login_and_persistence(self) -> None:
        """Verify profile login, default empty email, and watershed saving."""
        info = self.pm.login_profile(
            username='test_user',
            email='test_user@example.com',
            display_name='Test Hydrologist',
        )
        assert self.pm.active_username == 'test_user'
        assert info['username'] == 'test_user'
        assert info['email'] == 'test_user@example.com'
        assert info['display_name'] == 'Test Hydrologist'
        assert not info['is_guest']

        sample_features = [
            _sample_feature('us_03338780', 'Wabash River at Lafayette')
        ]
        assert self.pm.save_watersheds(sample_features)

        loaded = self.pm.load_watersheds('test_user')
        assert len(loaded) == 1
        assert loaded[0]['properties']['catchment_id'] == 'us_03338780'

        profiles = self.pm.list_profiles()
        assert any(p['username'] == 'test_user' for p in profiles)
        user_prof = next(p for p in profiles if p['username'] == 'test_user')
        assert user_prof['watersheds_count'] == 1

    @pytest.mark.unit
    def test_logout_and_switch_profile(self) -> None:
        """Verify per-user watershed isolation and logout to `guest`."""
        self.pm.login_profile(username='user1', email='user1@example.com')
        self.pm.save_watersheds([{'type': 'Feature', 'id': 'feat1'}])

        self.pm.login_profile(username='user2', email='user2@example.com')
        self.pm.save_watersheds(
            [
                {'type': 'Feature', 'id': 'feat2_a'},
                {'type': 'Feature', 'id': 'feat2_b'},
            ]
        )

        assert len(self.pm.load_watersheds('user1')) == 1
        assert len(self.pm.load_watersheds('user2')) == 2

        guest_info = self.pm.logout_profile()
        assert guest_info['username'] == 'guest'
        assert self.pm.active_username == 'guest'
        assert self.pm.load_watersheds('guest') == []

    @pytest.mark.unit
    def test_organized_directories(self) -> None:
        """Verify standard profile subdirectories are provisioned on login."""
        info = self.pm.login_profile(username='test_user')
        assert info['email'] == ''
        poly_dir = self.pm.get_polygons_dir('test_user')
        attr_dir = self.pm.get_attributes_dir('test_user')
        hist_dir = self.pm.get_historical_dir('test_user')
        fc_dir = self.pm.get_forecast_dir('test_user')
        rt_legacy = self.pm.get_realtime_dir('test_user')
        rt_v2 = self.pm.get_realtime_dir_v2('test_user')

        assert poly_dir.exists()
        assert attr_dir.exists()
        assert hist_dir.exists()
        assert fc_dir.exists()
        assert poly_dir.name == 'polygons'
        assert attr_dir.name == 'attributes'
        assert fc_dir.name == 'forecast'
        assert rt_legacy == fc_dir
        assert rt_v2 == self.pm.get_profile_dir('test_user') / 'realtime'

    @pytest.mark.unit
    def test_guest_data_kept_during_session_and_cleared_on_restart(
        self,
    ) -> None:
        """Verify guest data persists in-session and is wiped on restart."""
        guest_poly = self.pm.get_polygons_dir('guest')
        dummy_file = guest_poly / 'temp.geojson'
        dummy_file.write_text('dummy', encoding='utf-8')
        cache_file = (
            self.pm.get_profile_dir('guest') / 'some_cache' / 'cached.json'
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text('{}', encoding='utf-8')
        self.pm.save_watersheds(
            [{'type': 'Feature', 'id': 'guest_feat'}],
            username='guest',
        )
        assert len(self.pm.load_watersheds('guest')) == 1

        self.pm.login_profile(username='test_user')
        assert len(self.pm.load_watersheds('guest')) == 1
        self.pm.logout_profile()
        assert self.pm.active_username == 'guest'
        assert len(self.pm.load_watersheds('guest')) == 1
        assert dummy_file.exists()

        other_pm = ProfileManager(profiles_dir=self.profiles_root)
        assert len(other_pm.load_watersheds('guest')) == 1

        new_pm = ProfileManager(profiles_dir=self.profiles_root)
        new_pm.clear_guest_data()
        assert new_pm.load_watersheds('guest') == []
        assert not dummy_file.exists()
        assert not cache_file.exists()
        assert new_pm.get_polygons_dir('guest').exists()
        assert new_pm.account_exists('test_user')

    @pytest.mark.unit
    def test_create_account(self) -> None:
        """Verify explicit account creation and duplicate/invalid rejection."""
        info = self.pm.create_account(
            'New_User',
            email='new@example.com',
            display_name='New User',
        )
        assert info['username'] == 'new_user'
        assert info['display_name'] == 'New User'
        assert info['email'] == 'new@example.com'
        assert not info['is_guest']
        assert self.pm.active_username == 'new_user'
        assert self.pm.account_exists('new_user')
        assert self.pm.load_watersheds('new_user') == []

        with pytest.raises(FileExistsError):
            self.pm.create_account('new_user')
        for bad_name in (
            '',
            '   ',
            'guest',
            'GUEST',
            '..',
            '%%%',
            'CON',
            'foo.',
            'foo ',
        ):
            with pytest.raises(ValueError, match=r'.+'):
                self.pm.create_account(bad_name)

    @pytest.mark.unit
    def test_create_account_preserves_preexisting_folder(self) -> None:
        """Verify `create_account` never deletes a pre-existing user folder."""
        leftover = self.pm.get_polygons_dir('reused_name') / 'old.geojson'
        leftover.write_text('old', encoding='utf-8')
        assert not self.pm.account_exists('reused_name')
        self.pm.create_account('reused_name')
        assert leftover.exists()

    @pytest.mark.unit
    def test_strict_login_requires_existing_account(self) -> None:
        """Verify `create_if_missing=False` raises `LookupError` if absent."""
        with pytest.raises(LookupError):
            self.pm.login_profile('nobody', create_if_missing=False)
        assert self.pm.active_username == 'guest'
        assert not (self.profiles_root / 'nobody').exists()

        self.pm.create_account('somebody')
        self.pm.logout_profile()
        info = self.pm.login_profile('somebody', create_if_missing=False)
        assert info['username'] == 'somebody'
        self.pm.login_profile('guest', create_if_missing=False)
        assert self.pm.active_username == 'guest'

    @pytest.mark.unit
    def test_list_profiles_only_lists_guest_and_accounts(self) -> None:
        """Verify scratch folders without `profile.json` are excluded."""
        assert [p['username'] for p in self.pm.list_profiles()] == ['guest']
        self.pm.get_profile_dir('scratch_folder')
        self.pm.create_account('real_user')
        names = sorted(p['username'] for p in self.pm.list_profiles())
        assert names == ['guest', 'real_user']

    @pytest.mark.unit
    def test_username_cannot_escape_profiles_folder(self) -> None:
        """Verify traversal, reserved, and trailing-dot/space names fail."""
        bad_names = (
            '..',
            '.',
            '../outside',
            '.hidden',
            'a/b',
            'a\\b',
            'CON',
            'con.txt',
            'PRN',
            'AUX',
            'NUL',
            'COM1',
            'lpt9.json',
            'foo.',
            'foo ',
            'foo\t',
        )
        for name in bad_names:
            with pytest.raises(ValueError, match=r'.+'):
                _sanitize_username(name)
            with pytest.raises(ValueError, match=r'.+'):
                self.pm.get_profile_dir(name)

    @pytest.mark.unit
    def test_path_traversal_rejected_for_basin_product_and_model(self) -> None:
        """Verify basin_id, product, and model_slug reject traversal."""
        self.pm.create_account('tester')
        for bad_basin in ('../etc', 'a/b', 'a\\b', '..', '.', 'CON', 'basin.'):
            with pytest.raises(ValueError, match=r'.+'):
                self.pm.get_forecasts_dir('tester', basin_id=bad_basin)
            with pytest.raises(ValueError, match=r'.+'):
                self.pm.save_watersheds(
                    [{'type': 'Feature', 'id': bad_basin}],
                    username='tester',
                )
        for bad_prod in ('../foo', 'a/b', 'a\\b', '..', '', '   ', 'CON'):
            with pytest.raises(ValueError, match=r'.+'):
                self.pm.get_dynamics_dir('tester', product=bad_prod)
            with pytest.raises(ValueError, match=r'.+'):
                self.pm.get_dynamics_zarr_path('tester', product=bad_prod)
            with pytest.raises(ValueError, match=r'.+'):
                self.pm.get_realtime_dynamics_zarr_path(
                    'tester', product=bad_prod
                )
        for bad_slug in (
            '../evil',
            'a/b',
            'hot_start',
            'runs',
            'CON',
            'mod.',
        ):
            with pytest.raises(ValueError, match=r'.+'):
                self.pm.get_user_model_dir(bad_slug, 'tester')

    @pytest.mark.unit
    def test_dangerous_roots_and_cwe377_shared_models_rejected(self) -> None:
        """Verify dangerous roots fail and `/tmp/shared/models` is avoided."""
        for bad_root in (
            Path('/'),
            Path(tempfile.gettempdir()),
            Path.home(),
            Path.cwd(),
        ):
            with pytest.raises(ValueError, match=r'.+'):
                ProfileManager(profiles_dir=bad_root)

        with pytest.raises(ValueError, match=r'.+'):
            ProfileManager(
                profiles_dir=self.profiles_root,
                global_models_dir=Path(tempfile.gettempdir()),
            )

        custom_global = Path(self.temp_dir.name) / 'custom_shared_models'
        pm_custom = ProfileManager(
            profiles_dir=self.profiles_root,
            global_models_dir=custom_global,
        )
        assert pm_custom.get_global_models_dir() == custom_global

        # When profiles_dir sits directly under /tmp, never derive
        # /tmp/shared/models (CWE-377); fall back to SHARED_MODELS_DIR.
        direct_tmp_profiles = Path(
            tempfile.mkdtemp(prefix='ohn_cwe377_profiles_')
        )
        try:
            pm_tmp = ProfileManager(profiles_dir=direct_tmp_profiles)
            assert pm_tmp.global_models_dir == config.SHARED_MODELS_DIR
            assert (
                pm_tmp.global_models_dir
                != Path(tempfile.gettempdir()) / 'shared' / 'models'
            )
        finally:
            _safe_rmtree(direct_tmp_profiles, root=Path(tempfile.gettempdir()))

    @pytest.mark.unit
    def test_symlink_profiles_files_and_safe_rmtree_rejected(self) -> None:
        """Verify symlinks cannot be accessed, overwritten, or deleted."""
        outside = Path(self.temp_dir.name) / 'outside'
        outside.mkdir(parents=True, exist_ok=True)
        sentinel = outside / 'keep.txt'
        sentinel.write_text('precious', encoding='utf-8')

        link_profile = self.profiles_root / 'evil_user'
        link_profile.symlink_to(outside, target_is_directory=True)
        assert not self.pm.account_exists('evil_user')
        with pytest.raises(ValueError, match=r'.+'):
            self.pm.get_profile_dir('evil_user')
        assert all(
            p['username'] != 'evil_user' for p in self.pm.list_profiles()
        )

        # Target symlink, symlink ancestor, outside root, root itself, and `/`
        with pytest.raises(ValueError, match=r'.+'):
            _safe_rmtree(link_profile, root=self.profiles_root)
        with pytest.raises(ValueError, match=r'.+'):
            _safe_rmtree(link_profile / 'nested', root=self.profiles_root)
        with pytest.raises(ValueError, match=r'.+'):
            _safe_rmtree(outside, root=self.profiles_root)
        with pytest.raises(ValueError, match=r'.+'):
            _safe_rmtree(self.profiles_root, root=self.profiles_root)
        with pytest.raises(ValueError, match=r'.+'):
            _safe_rmtree(Path('/'), root=Path('/'))
        assert sentinel.exists()

        # Symlink target file refuses atomic overwrite
        self.pm.create_account('victim')
        meta_file = self.profiles_root / 'victim' / 'profile.json'
        meta_file.unlink()
        meta_file.symlink_to(sentinel)
        with pytest.raises(ValueError, match=r'.+'):
            self.pm.save_settings({'default_weather_source': 'era5'}, 'victim')
        assert sentinel.read_text(encoding='utf-8') == 'precious'

    @pytest.mark.unit
    def test_pretrained_model_symlink_conflict_and_dangling_recovery(
        self,
    ) -> None:
        """Verify dangling symlinks are replaced and real dirs preserved."""
        fake_repo_models = Path(self.temp_dir.name) / 'repo_pretrained'
        m_good = fake_repo_models / 'model_a'
        m_conflict = fake_repo_models / 'model_b'
        for mdir in (m_good, m_conflict):
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / 'config.yml').write_text('model: lstm\n', encoding='utf-8')

        global_dir = Path(self.temp_dir.name) / 'global_models'
        global_dir.mkdir(parents=True, exist_ok=True)

        # Dangling symlink for model_a should be replaced cleanly
        dangling = global_dir / 'model_a'
        dangling.symlink_to(
            Path(self.temp_dir.name) / 'missing_target',
            target_is_directory=True,
        )
        # Real directory conflict for model_b must not be overwritten
        conflict_dir = global_dir / 'model_b'
        conflict_dir.mkdir(parents=True, exist_ok=True)
        local_marker = conflict_dir / 'local_only.txt'
        local_marker.write_text('keep', encoding='utf-8')

        with mock.patch.object(
            profile_manager, 'REPO_PRETRAINED_MODELS_DIR', fake_repo_models
        ):
            ProfileManager._sync_pretrained_model_links(global_dir)  # noqa: SLF001

        assert dangling.is_symlink()
        assert dangling.resolve() == m_good.resolve()
        assert not conflict_dir.is_symlink()
        assert local_marker.read_text(encoding='utf-8') == 'keep'

    @pytest.mark.unit
    def test_delete_account(self) -> None:
        """Verify `delete_account` removes the account folder and resets."""
        self.pm.create_account('keeper')
        self.pm.create_account('doomed')
        self.pm.save_watersheds(
            [{'type': 'Feature', 'id': 'f1'}],
            username='doomed',
        )
        model_file = (
            self.pm.get_model_runs_dir('doomed') / 'run1' / 'weights.pt'
        )
        model_file.parent.mkdir(parents=True, exist_ok=True)
        model_file.write_text('weights', encoding='utf-8')

        assert self.pm.delete_account('Doomed') == 'doomed'
        assert self.pm.active_username == 'guest'
        assert not (self.profiles_root / 'doomed').exists()
        assert not self.pm.account_exists('doomed')
        names = sorted(p['username'] for p in self.pm.list_profiles())
        assert names == ['guest', 'keeper']

        self.pm.create_account('other')
        self.pm.login_profile('keeper', create_if_missing=False)
        self.pm.delete_account('other')
        assert self.pm.active_username == 'keeper'
        assert self.pm.account_exists('keeper')

        self.pm.create_account('doomed')
        assert self.pm.load_watersheds('doomed') == []
        assert not model_file.exists()

    @pytest.mark.unit
    def test_delete_account_rejects_guest_and_unknown_names(self) -> None:
        """Verify `delete_account` rejects `guest` and non-existent accounts."""
        self.pm.save_watersheds(
            [{'type': 'Feature', 'id': 'g1'}],
            username='guest',
        )
        for bad_name in ('', '   ', 'guest', 'GUEST', '..'):
            with pytest.raises(ValueError, match=r'.+'):
                self.pm.delete_account(bad_name)
        with pytest.raises(LookupError):
            self.pm.delete_account('nobody')
        self.pm.get_profile_dir('scratch_folder')
        with pytest.raises(LookupError):
            self.pm.delete_account('scratch_folder')
        assert len(self.pm.load_watersheds('guest')) == 1
        assert self.pm.active_username == 'guest'

    @pytest.mark.unit
    def test_save_settings_targets_named_profile_without_switching(
        self,
    ) -> None:
        """Verify `save_settings(username=...)` leaves the active profile alone.

        The `/api/profile/settings` handler relies on this contract so that a
        request for one account can never rewrite another account's
        ``profile.json`` through the process-global active profile.
        """
        self.pm.create_account('writer')
        self.pm.create_account('active')
        assert self.pm.active_username == 'active'

        info = self.pm.save_settings(
            {'default_hydro_dataset': 'merit-hydro'},
            username='writer',
        )
        assert info['username'] == 'writer'
        assert info['settings']['default_hydro_dataset'] == 'merit-hydro'
        assert info['settings']['default_weather_source'] == 'cpc'
        assert self.pm.active_username == 'active'

        on_disk = json.loads(
            (self.profiles_root / 'writer' / 'profile.json').read_text(
                encoding='utf-8'
            )
        )
        assert on_disk['settings']['default_hydro_dataset'] == 'merit-hydro'
        assert (
            self.pm.get_profile_info('active')['settings'][
                'default_hydro_dataset'
            ]
            == 'hydroatlas'
        )

    @pytest.mark.unit
    def test_corrupt_profile_files_isolated_during_listing(self) -> None:
        """Verify corrupt JSON in one profile never crashes listing others."""
        self.pm.create_account('healthy')
        self.pm.save_watersheds([_sample_feature('b1')], username='healthy')

        self.pm.create_account('corrupt_user')
        (self.profiles_root / 'corrupt_user' / 'profile.json').write_text(
            '{broken json', encoding='utf-8'
        )
        (
            self.pm.get_polygons_dir('corrupt_user') / 'watersheds.json'
        ).write_text('{broken', encoding='utf-8')

        profiles = self.pm.list_profiles()
        names = {p['username'] for p in profiles}
        assert {'guest', 'healthy', 'corrupt_user'} <= names
        healthy = next(p for p in profiles if p['username'] == 'healthy')
        assert healthy['watersheds_count'] == 1

    @pytest.mark.unit
    def test_concurrent_account_creation_and_watershed_updates(self) -> None:
        """Verify thread safety of create_account, rename, save, and init."""
        barrier = threading.Barrier(8)
        results: list[str] = []
        errors: list[type[BaseException]] = []
        lock = threading.Lock()

        def _try_create() -> None:
            barrier.wait()
            try:
                info = self.pm.create_account('race_user')
                with lock:
                    results.append(info['username'])
            except FileExistsError:
                with lock:
                    errors.append(FileExistsError)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_try_create) for _ in range(8)]
            for fut in futs:
                fut.result()

        assert results == ['race_user']
        assert len(errors) == 7

        # Concurrent rename_watershed & save_watersheds & profile switching
        self.pm.create_account('owner')
        self.pm.create_account('other_user')
        self.pm.save_watersheds(
            [_sample_feature('b_shared', 'Initial')], username='owner'
        )
        self.pm.save_watersheds(
            [_sample_feature('b_other', 'Other')], username='other_user'
        )
        self.pm.login_profile('owner', create_if_missing=False)

        def _rename_worker(idx: int) -> None:
            self.pm.rename_watershed(
                'b_shared', f'Renamed {idx}', username='owner'
            )

        def _switch_worker(idx: int) -> None:
            target = 'owner' if idx % 2 == 0 else 'other_user'
            self.pm.login_profile(target, create_if_missing=False)

        def _save_worker(idx: int) -> None:
            self.pm.save_watersheds(
                [_sample_feature('b_other', f'Other {idx}')],
                username='other_user',
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = (
                [pool.submit(_rename_worker, i) for i in range(10)]
                + [pool.submit(_switch_worker, i) for i in range(10)]
                + [pool.submit(_save_worker, i) for i in range(10)]
            )
            for fut in futures:
                fut.result()

        owner_ws = self.pm.load_watersheds('owner')
        assert len(owner_ws) == 1
        assert owner_ws[0]['properties']['name'].startswith('Renamed ')
        other_ws = self.pm.load_watersheds('other_user')
        assert len(other_ws) == 1
        assert other_ws[0]['id'] == 'b_other'

    @pytest.mark.unit
    def test_get_profile_manager_singleton_thread_safe(self) -> None:
        """Verify concurrent `get_profile_manager()` returns one instance."""
        isolated = Path(self.temp_dir.name) / 'singleton_profiles'
        with (
            mock.patch.dict(
                os.environ, {'OPENHYDRONET_PROFILES_DIR': str(isolated)}
            ),
            mock.patch.object(profile_manager, '_GLOBAL_PROFILE_MANAGER', None),
        ):
            barrier = threading.Barrier(6)

            def _fetch() -> ProfileManager:
                barrier.wait()
                return get_profile_manager()

            with ThreadPoolExecutor(max_workers=6) as pool:
                instances = [
                    f.result() for f in [pool.submit(_fetch) for _ in range(6)]
                ]
            assert len({id(inst) for inst in instances}) == 1
            assert instances[0].profiles_dir == isolated


if __name__ == '__main__':
    unittest.main()
