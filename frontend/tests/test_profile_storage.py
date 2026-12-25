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
"""Unit tests for the 13-category OpenHydroNet storage architecture."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from frontend import config
from frontend import profile_manager as pm
from frontend.profile_manager import ProfileManager, find_zarr_dirs
from frontend.tests.conftest import make_symlink

_EXPECTED_BASINS_COUNT = 3
_EXPECTED_INVENTORY_POLYGONS = 2
_EXPECTED_INVENTORY_VARS = 4
_EXPECTED_TIMESTEPS = 10
_AREA_TOL = 1e-2


def _make_feature(
    basin_id: str,
    *,
    area_km2: float = 100.0,
    name: str | None = None,
) -> dict[str, object]:
    """Build a valid GeoJSON Polygon Feature for ``basin_id``."""
    return {
        'type': 'Feature',
        'id': basin_id,
        'properties': {
            'id': basin_id,
            'name': name or f'Basin {basin_id}',
            'area_km2': area_km2,
        },
        'geometry': {
            'type': 'Polygon',
            'coordinates': [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]],
        },
    }


@pytest.mark.unit
class ProfileStorageArchitectureTest(unittest.TestCase):
    """Test the 13-category storage directories, accessors, and pruning."""

    def setUp(self) -> None:
        """Create an isolated temporary profiles directory."""
        super().setUp()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.profiles_root = Path(self.temp_dir.name) / 'users'
        self.pm = ProfileManager(profiles_dir=self.profiles_root)

    def test_config_shared_and_legacy_constants_preserved(self) -> None:
        """Verify shared and legacy directory constants in frontend.config."""
        for attr in (
            'BASE_DIR',
            'DATA_DIR',
            'POLYGONS_DIR',
            'ATTRIBUTES_DIR',
            'HISTORICAL_DIR',
            'FORECAST_DIR',
            'REALTIME_DIR',
            'ARCHIVES_DIR',
            'BASE_LAYERS_DIR',
            'DEM_DIR',
            'RIVER_NETWORKS_DIR',
            'HYDRO_BASINS_DIR',
            'CLIMATOLOGY_DIR',
            'STATIC_DIR',
            'HYDRO_DATASETS',
            'WEATHER_CONFIG',
        ):
            assert hasattr(config, attr), (
                f'Missing legacy config constant: {attr}'
            )

        assert isinstance(config.FLOOD_FORECASTING_REPO_DIR, Path)
        assert config.SHARED_DIR == config.DATA_DIR / 'shared'
        assert config.SHARED_DEMS_DIR == config.SHARED_DIR / 'dems'
        assert config.SHARED_HYDROATLAS_DIR == config.SHARED_DIR / 'hydroatlas'
        assert (
            config.SHARED_HYDRORIVERS_DIR == config.SHARED_DIR / 'hydrorivers'
        )
        assert (
            config.SHARED_HYDROFABRICS_DIR == config.SHARED_DIR / 'hydrofabrics'
        )
        assert (
            config.SHARED_GRIDDED_ARCHIVES_DIR
            == config.SHARED_DIR / 'gridded_archives'
        )
        assert (
            config.SHARED_WEATHER_TILES_CACHE_DIR
            == config.SHARED_DIR / 'weather_tiles_cache'
        )
        assert config.SHARED_MODELS_DIR == config.SHARED_DIR / 'models'
        assert config.SHARED_MAAS_CACHE_DIR == config.SHARED_DIR / 'maas_cache'
        assert config.USERS_DIR == config.DATA_DIR / 'users'

    def test_ensure_flood_forecasting_on_sys_path(self) -> None:
        """Verify ensure_flood_forecasting_on_sys_path inserts repo and src."""
        fake_repo = Path(self.temp_dir.name) / 'fake_flood_forecasting'
        fake_src = fake_repo / 'src'
        fake_src.mkdir(parents=True, exist_ok=True)
        orig_sys_path = list(sys.path)
        try:
            result = config.ensure_flood_forecasting_on_sys_path(
                repo_dir=fake_repo
            )
            assert result is True
            assert str(fake_repo) in sys.path
            assert str(fake_src) in sys.path

            missing_repo = Path(self.temp_dir.name) / 'nonexistent_repo'
            assert (
                config.ensure_flood_forecasting_on_sys_path(
                    repo_dir=missing_repo
                )
                is False
            )
        finally:
            sys.path[:] = orig_sys_path

    def test_extend_multimet_package_path_validates_multimet_dir(self) -> None:
        """Verify extend_multimet_package_path checks for a multimet package."""
        repo_with_multimet = Path(self.temp_dir.name) / 'repo_with_multimet'
        pkg_dir = repo_with_multimet / 'openhydronet' / 'multimet'
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / '__init__.py').write_text('', encoding='utf-8')
        orig_sys_path = list(sys.path)
        try:
            assert (
                config.extend_multimet_package_path(repo_dir=repo_with_multimet)
                is True
            )
            assert str(repo_with_multimet) in sys.path

            empty_repo = Path(self.temp_dir.name) / 'empty_repo'
            empty_repo.mkdir(parents=True, exist_ok=True)
            assert (
                config.extend_multimet_package_path(repo_dir=empty_repo)
                is False
            )

            missing_repo = (
                Path(self.temp_dir.name) / 'lonely' / 'flood-forecasting'
            )
            assert (
                config.extend_multimet_package_path(repo_dir=missing_repo)
                is False
            )
        finally:
            sys.path[:] = orig_sys_path

    def test_13_category_directory_provisioning_and_accessors(self) -> None:
        """Verify all 13 category directories and 21 accessor methods."""
        self.pm.login_profile('ministry_kenya')
        p_dir = self.pm.get_profile_dir('ministry_kenya')

        for legacy_sub in (
            'polygons',
            'attributes',
            'historical',
            'forecast',
            'archives',
        ):
            assert (p_dir / legacy_sub).is_dir()

        expected_subdirs = [
            p_dir / 'catchments' / 'shapes',
            p_dir / 'catchments' / 'zonal_weights',
            p_dir / 'catchments' / 'basin_lists',
            p_dir / 'statics' / 'caravan_csv',
            p_dir / 'dynamics' / 'ERA5_LAND',
            p_dir / 'dynamics' / 'CPC',
            p_dir / 'dynamics' / 'IMERG',
            p_dir / 'dynamics' / 'HRES',
            p_dir / 'dynamics' / 'GRAPHCAST',
            p_dir / 'realtime' / 'dynamics' / 'ERA5_LAND',
            p_dir / 'realtime' / 'dynamics' / 'CPC',
            p_dir / 'realtime' / 'dynamics' / 'IMERG',
            p_dir / 'realtime' / 'dynamics' / 'HRES',
            p_dir / 'realtime' / 'dynamics' / 'GRAPHCAST',
            p_dir / 'realtime' / 'scenarios',
            p_dir / 'targets' / 'uploads',
            p_dir / 'assimilation' / 'uploads',
            p_dir / 'assimilation' / 'da_states',
            p_dir / 'models' / 'hot_start',
            p_dir / 'models' / 'runs',
            p_dir / 'forecasts',
            p_dir / 'maas' / 'snapshots',
            p_dir / 'jobs',
        ]
        for directory in expected_subdirs:
            assert directory.is_dir(), (
                f'Expected directory not provisioned: {directory}'
            )

        assert (
            self.pm.get_catchments_dir('ministry_kenya') == p_dir / 'catchments'
        )
        assert (
            self.pm.get_catchment_shapes_dir('ministry_kenya')
            == p_dir / 'catchments' / 'shapes'
        )
        assert (
            self.pm.get_zonal_weights_dir('ministry_kenya')
            == p_dir / 'catchments' / 'zonal_weights'
        )
        assert (
            self.pm.get_basin_lists_dir('ministry_kenya')
            == p_dir / 'catchments' / 'basin_lists'
        )
        assert self.pm.get_statics_dir('ministry_kenya') == p_dir / 'statics'
        assert (
            self.pm.get_statics_zarr_path('ministry_kenya')
            == p_dir / 'statics' / 'attributes.zarr'
        )
        assert self.pm.get_dynamics_dir('ministry_kenya') == p_dir / 'dynamics'
        assert (
            self.pm.get_dynamics_dir('ministry_kenya', 'cpc')
            == p_dir / 'dynamics' / 'CPC'
        )
        assert (
            self.pm.get_dynamics_zarr_path('ministry_kenya', 'era5_land')
            == p_dir / 'dynamics' / 'ERA5_LAND' / 'timeseries.zarr'
        )
        assert self.pm.get_realtime_dir('ministry_kenya') == p_dir / 'forecast'
        assert (
            self.pm.get_realtime_dir_v2('ministry_kenya') == p_dir / 'realtime'
        )
        assert (
            self.pm.get_realtime_dynamics_zarr_path(
                'ministry_kenya', 'graphcast'
            )
            == p_dir / 'realtime' / 'dynamics' / 'GRAPHCAST' / 'timeseries.zarr'
        )
        assert self.pm.get_targets_dir('ministry_kenya') == p_dir / 'targets'
        assert (
            self.pm.get_targets_zarr_path('ministry_kenya')
            == p_dir / 'targets' / 'streamflow.zarr'
        )
        assert (
            self.pm.get_return_periods_path('ministry_kenya')
            == p_dir / 'targets' / 'return_periods.json'
        )
        assert (
            self.pm.get_assimilation_dir('ministry_kenya')
            == p_dir / 'assimilation'
        )
        assert (
            self.pm.get_assimilation_zarr_path('ministry_kenya')
            == p_dir / 'assimilation' / 'streamflow_realtime.zarr'
        )
        assert (
            self.pm.get_da_states_dir('ministry_kenya')
            == p_dir / 'assimilation' / 'da_states'
        )
        assert self.pm.get_models_dir('ministry_kenya') == p_dir / 'models'
        assert (
            self.pm.get_hot_start_dir('ministry_kenya')
            == p_dir / 'models' / 'hot_start'
        )
        assert (
            self.pm.get_model_runs_dir('ministry_kenya')
            == p_dir / 'models' / 'runs'
        )
        assert (
            self.pm.get_forecasts_dir('ministry_kenya') == p_dir / 'forecasts'
        )
        assert (
            self.pm.get_forecasts_dir('ministry_kenya', basin_id='tana_01')
            == p_dir / 'forecasts' / 'tana_01'
        )
        assert (p_dir / 'forecasts' / 'tana_01' / 'history').is_dir()
        assert self.pm.get_jobs_dir('ministry_kenya') == p_dir / 'jobs'

    def test_save_watersheds_syncs_per_basin_geojson_and_basin_lists(
        self,
    ) -> None:
        """Verify per-basin GeoJSON shapes and disjoint train/val/test split."""
        self.pm.login_profile('hydro_agency')
        features = [
            {
                'type': 'Feature',
                'id': 'basin_alpha',
                'properties': {'name': 'Alpha River', 'area_km2': 320.5},
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [
                        [
                            [36.0, -1.0],
                            [36.5, -1.0],
                            [36.5, -0.5],
                            [36.0, -1.0],
                        ]
                    ],
                },
            },
            {
                'type': 'Feature',
                'properties': {'basin_id': 'basin_beta', 'SUB_AREA': 510.0},
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [
                        [
                            [37.0, -1.0],
                            [37.5, -1.0],
                            [37.5, -0.5],
                            [37.0, -1.0],
                        ]
                    ],
                },
            },
            {
                'type': 'Feature',
                'properties': {'HYBAS_ID': 1120034560, 'UP_AREA': 1240.0},
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [
                        [
                            [38.0, -1.0],
                            [38.5, -1.0],
                            [38.5, -0.5],
                            [38.0, -1.0],
                        ]
                    ],
                },
            },
        ]

        assert (
            self.pm.save_watersheds(features, username='hydro_agency') is True
        )

        poly_ws = self.pm.get_polygons_dir('hydro_agency') / 'watersheds.json'
        catch_ws = (
            self.pm.get_catchments_dir('hydro_agency') / 'watersheds.geojson'
        )
        assert poly_ws.exists()
        assert catch_ws.exists()

        catch_fc = json.loads(catch_ws.read_text(encoding='utf-8'))
        assert catch_fc['type'] == 'FeatureCollection'
        assert len(catch_fc['features']) == _EXPECTED_BASINS_COUNT

        shapes_dir = self.pm.get_catchment_shapes_dir('hydro_agency')
        expected_ids = ['basin_alpha', 'basin_beta', '1120034560']
        for bid in expected_ids:
            sfile = shapes_dir / f'{bid}.geojson'
            assert sfile.exists(), f'Missing per-basin shape file: {sfile}'
            sdata = json.loads(sfile.read_text(encoding='utf-8'))
            assert sdata['type'] == 'Feature'
            assert sdata['id'] == bid
            assert sdata['properties']['basin_id'] == bid

        lists_dir = self.pm.get_basin_lists_dir('hydro_agency')
        for full_list_file in ('all_basins.txt', 'basins.txt'):
            fpath = lists_dir / full_list_file
            assert fpath.exists()
            lines = [
                line.strip()
                for line in fpath.read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            assert lines == expected_ids

        split_sets: dict[str, set[str]] = {}
        for split_file in (
            'train_basins.txt',
            'val_basins.txt',
            'test_basins.txt',
        ):
            fpath = lists_dir / split_file
            assert fpath.exists()
            lines = [
                line.strip()
                for line in fpath.read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            assert len(lines) == 1
            split_sets[split_file] = set(lines)

        assert split_sets['train_basins.txt'].isdisjoint(
            split_sets['val_basins.txt']
        )
        assert split_sets['train_basins.txt'].isdisjoint(
            split_sets['test_basins.txt']
        )
        assert split_sets['val_basins.txt'].isdisjoint(
            split_sets['test_basins.txt']
        )
        assert (
            split_sets['train_basins.txt']
            | split_sets['val_basins.txt']
            | split_sets['test_basins.txt']
        ) == set(expected_ids)

        # Stale per-basin shape file is removed when watershed list is updated.
        self.pm.save_watersheds(features[:1], username='hydro_agency')
        assert (shapes_dir / 'basin_alpha.geojson').exists()
        assert not (shapes_dir / 'basin_beta.geojson').exists()
        assert not (shapes_dir / '1120034560.geojson').exists()
        assert (lists_dir / 'all_basins.txt').read_text(
            encoding='utf-8'
        ).strip().splitlines() == ['basin_alpha']

    def test_guest_cleanup_wipes_13_category_artifacts(self) -> None:
        """Verify clear_guest_data removes guest artifacts across folders."""
        self.pm.save_watersheds(
            [_make_feature('guest_basin_99', area_km2=100.0)],
            username='guest',
        )
        dummy_target = (
            self.pm.get_targets_dir('guest')
            / 'uploads'
            / 'guest_basin_99_historical.csv'
        )
        dummy_target.write_text(
            'date,discharge_cms\n2020-01-01,10.0\n', encoding='utf-8'
        )
        dummy_job = self.pm.get_jobs_dir('guest') / 'job_123.json'
        dummy_job.write_text('{}', encoding='utf-8')

        assert dummy_target.exists()
        assert dummy_job.exists()
        assert (
            self.pm.get_catchment_shapes_dir('guest') / 'guest_basin_99.geojson'
        ).exists()

        self.pm.clear_guest_data()
        assert not dummy_target.exists()
        assert not dummy_job.exists()
        assert not (
            self.pm.get_catchment_shapes_dir('guest') / 'guest_basin_99.geojson'
        ).exists()
        assert (
            self.pm.get_basin_lists_dir('guest') / 'all_basins.txt'
        ).read_text(encoding='utf-8') == ''
        assert self.pm.load_watersheds('guest') == []

    def test_get_account_summary_inventory(self) -> None:
        """Verify account summary aggregates polygons, attributes, and Zarrs."""
        self.pm.login_profile('acct_test_user')
        features = [
            {
                'type': 'Feature',
                'id': 'basin_001',
                'properties': {
                    'id': 'basin_001',
                    'name': 'Test Basin 1',
                    'area_km2': 450.25,
                    'source': 'delineated',
                    'dataset': 'merit_hydro',
                    'outlet_lat': 40.12,
                    'outlet_lon': -86.45,
                },
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [
                        [
                            [-86.5, 40.0],
                            [-86.0, 40.0],
                            [-86.0, 40.5],
                            [-86.5, 40.0],
                        ]
                    ],
                },
            },
            {
                'type': 'Feature',
                'id': 'basin_002',
                'properties': {
                    'id': 'basin_002',
                    'name': 'Test Basin 2',
                    'area_km2': 820.75,
                    'source': 'uploaded',
                    'dataset': 'custom_upload',
                },
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [
                        [
                            [-85.5, 40.0],
                            [-85.0, 40.0],
                            [-85.0, 40.5],
                            [-85.5, 40.0],
                        ]
                    ],
                },
            },
        ]
        self.pm.save_watersheds(features, username='acct_test_user')

        attr_csv = (
            self.pm.get_attributes_dir('acct_test_user')
            / 'caravan_hydroatlas_attributes.csv'
        )
        df_attr = pd.DataFrame(
            {
                'ele_mt_sav': [210.5, 340.0],
                'slp_dg_sav': [1.8, 3.2],
                'pre_mm_syr': [980.0, 1120.0],
                'area_km2': [450.25, 820.75],
            },
            index=pd.Index(['basin_001', 'basin_002'], name='basin_id'),
        )
        df_attr.to_csv(attr_csv)

        hist_zarr = (
            self.pm.get_historical_dir('acct_test_user')
            / 'historical_training_master.zarr'
        )
        dates = pd.date_range(
            '2022-01-01', periods=_EXPECTED_TIMESTEPS, freq='D'
        )
        ds_hist = xr.Dataset(
            {
                'total_precipitation_sum': (
                    ('basin', 'date'),
                    np.ones(
                        (_EXPECTED_INVENTORY_POLYGONS, _EXPECTED_TIMESTEPS),
                        dtype=np.float32,
                    ),
                ),
                'temperature_2m_mean': (
                    ('basin', 'date'),
                    np.full(
                        (_EXPECTED_INVENTORY_POLYGONS, _EXPECTED_TIMESTEPS),
                        15.0,
                        dtype=np.float32,
                    ),
                ),
                'area': (
                    ('basin',),
                    np.array([450.25, 820.75], dtype=np.float32),
                ),
            },
            coords={'basin': ['basin_001', 'basin_002'], 'date': dates},
            attrs={
                'source_dataset': 'ERA5_LAND',
                'temporal_resolution': '1D',
            },
        )
        ds_hist.to_zarr(hist_zarr, mode='w', zarr_format=2, consolidated=True)

        rp_path = self.pm.get_return_periods_path('acct_test_user')
        rp_path.write_text(
            json.dumps(
                {
                    'basin_001': {
                        'return_periods_cms': {'Q2': 50.0, 'Q10': 120.0}
                    }
                }
            ),
            encoding='utf-8',
        )

        summary = self.pm.get_account_summary('acct_test_user')
        assert summary['username'] == 'acct_test_user'
        assert summary['is_guest'] is False

        totals = summary['totals']
        assert totals['polygon_count'] == _EXPECTED_INVENTORY_POLYGONS
        assert abs(totals['total_area_km2'] - 1271.0) < _AREA_TOL
        assert totals['attribute_basin_count'] == _EXPECTED_INVENTORY_POLYGONS
        assert totals['attribute_variable_count'] == _EXPECTED_INVENTORY_VARS
        assert totals['historical_store_count'] == 1

        coverage = {row['basin_id']: row for row in summary['basin_coverage']}
        assert 'basin_001' in coverage
        assert 'basin_002' in coverage
        assert coverage['basin_001']['has_polygon'] is True
        assert coverage['basin_001']['has_attributes'] is True
        assert coverage['basin_001']['has_historical'] is True
        assert coverage['basin_001']['has_return_periods'] is True
        assert coverage['basin_002']['has_return_periods'] is False

        hist_stores = summary['historical_training']['stores']
        assert len(hist_stores) == 1
        assert hist_stores[0]['source_dataset'] == 'ERA5_LAND'
        assert hist_stores[0]['n_timesteps'] == _EXPECTED_TIMESTEPS
        assert hist_stores[0]['start_date'] == '2022-01-01'
        assert hist_stores[0]['end_date'] == '2022-01-10'
        assert 'total_precipitation_sum' in hist_stores[0]['dynamic_variables']

        # Deleting basin_002 cascades to attributes CSV and Zarr stores
        self.pm.save_watersheds(features[:1], username='acct_test_user')
        after_summary = self.pm.get_account_summary('acct_test_user')
        after_totals = after_summary['totals']
        assert after_totals['polygon_count'] == 1
        assert after_totals['attributes_basins_count'] == 1
        assert after_totals['historical_basins_count'] == 1
        assert [r['basin_id'] for r in after_summary['basin_coverage']] == [
            'basin_001'
        ]
        df_after = pd.read_csv(attr_csv, index_col=0)
        assert list(df_after.index.astype(str)) == ['basin_001']

    def test_leading_zero_usgs_basin_ids_preserved_across_csv_and_summary(
        self,
    ) -> None:
        """Verify leading-zero USGS IDs (`01013500`) survive pruning & scans."""
        self.pm.login_profile('usgs_user')
        f1 = _make_feature('01013500', area_km2=2250.0)
        f2 = _make_feature('02024600', area_km2=1100.0)
        self.pm.save_watersheds([f1, f2], username='usgs_user')

        # Named ID column CSV
        attr_csv = self.pm.get_attributes_dir('usgs_user') / 'attrs.csv'
        attr_csv.write_text(
            'basin_id,ele_mt_sav,slp_dg_sav\n'
            '01013500,250.5,3.2\n'
            '02024600,410.0,4.8\n',
            encoding='utf-8',
        )
        # Fallback col-0 unnamed index CSV
        fallback_csv = self.pm.get_statics_dir('usgs_user') / 'fallback.csv'
        fallback_csv.write_text(
            'site_code,pre_mm_syr\n01013500,950.0\n02024600,800.0\n',
            encoding='utf-8',
        )
        # Target upload CSV with leading-zero basin IDs
        upload_csv = (
            self.pm.get_targets_dir('usgs_user') / 'uploads' / 'streamflow.csv'
        )
        upload_csv.write_text(
            'basin_id,date,discharge_cms\n'
            '01013500,2022-01-01,12.5\n'
            '02024600,2022-01-01,8.0\n',
            encoding='utf-8',
        )

        summary_before = self.pm.get_account_summary('usgs_user')
        assert '01013500' in summary_before['attributes']['basins']

        # Prune 02024600; 01013500 must NOT be coerced to int 1013500 & dropped
        self.pm.save_watersheds([f1], username='usgs_user')
        assert attr_csv.exists()
        assert fallback_csv.exists()
        assert upload_csv.exists()
        assert '01013500' in attr_csv.read_text(encoding='utf-8')
        assert '02024600' not in attr_csv.read_text(encoding='utf-8')
        assert '01013500' in fallback_csv.read_text(encoding='utf-8')
        assert '01013500' in upload_csv.read_text(encoding='utf-8')

        summary_after = self.pm.get_account_summary('usgs_user')
        assert summary_after['attributes']['basins'] == ['01013500']
        assert summary_after['totals']['attributes_basins_count'] == 1

    def test_json_pruning_preserves_siblings_and_delimited_tokens(self) -> None:
        """Verify sibling metadata keys, unrelated JSONs, and token bounds."""
        self.pm.login_profile('prune_user')
        self.pm.save_watersheds(
            [_make_feature('basin_1'), _make_feature('basin_10')],
            username='prune_user',
        )

        attr_json = self.pm.get_attributes_dir('prune_user') / 'results.json'
        attr_json.write_text(
            json.dumps(
                {
                    'source': 'caravan',
                    'version': 2,
                    'results_by_id': {
                        'basin_1': {'ele_mt_sav': 100.0},
                        'basin_10': {'ele_mt_sav': 200.0},
                    },
                }
            ),
            encoding='utf-8',
        )
        unrelated_meta = (
            self.pm.get_attributes_dir('prune_user') / 'schema_metadata.json'
        )
        unrelated_meta.write_text(
            json.dumps({'schema_version': 2, 'columns': ['ele_mt_sav']}),
            encoding='utf-8',
        )
        zw_dir = self.pm.get_zonal_weights_dir('prune_user')
        keep_w = zw_dir / 'basin_1_weights.npz'
        drop_w = zw_dir / 'basin_10_weights.npz'
        keep_w.write_bytes(b'w1')
        drop_w.write_bytes(b'w10')

        self.pm.save_watersheds(
            [_make_feature('basin_1')], username='prune_user'
        )

        pruned = json.loads(attr_json.read_text(encoding='utf-8'))
        assert pruned['source'] == 'caravan'
        assert pruned['version'] == 2
        assert list(pruned['results_by_id'].keys()) == ['basin_1']
        assert unrelated_meta.exists()
        assert keep_w.exists()
        assert not drop_w.exists()

        # Even when all basins are removed, unrelated metadata JSON survives
        self.pm.save_watersheds([], username='prune_user')
        assert unrelated_meta.exists()

    def test_zarr_v2_and_v3_pruning_chunks_and_rollback(self) -> None:
        """Verify Zarr v2/v3 format, chunking, and 3-way rollback safety."""
        self.pm.login_profile('zarr_user')
        f1 = _make_feature('01013500')
        f2 = _make_feature('02024600')
        self.pm.save_watersheds([f1, f2], username='zarr_user')
        dates = pd.date_range('2023-01-01', periods=20, freq='D')

        # Zarr v2 with bytes basin coords
        v2_path = self.pm.get_dynamics_zarr_path('zarr_user', 'ERA5_LAND')
        ds_v2 = xr.Dataset(
            {'precip': (('basin', 'date'), np.ones((2, 20), dtype=np.float32))},
            coords={
                'basin': np.array([b'01013500', b'02024600']),
                'date': dates,
            },
        )
        ds_v2.to_zarr(v2_path, mode='w', zarr_format=2, consolidated=True)

        # Zarr v3 with object/string basin coords
        v3_path = self.pm.get_dynamics_zarr_path('zarr_user', 'CPC')
        ds_v3 = xr.Dataset(
            {'precip': (('basin', 'date'), np.ones((2, 20), dtype=np.float32))},
            coords={
                'basin': pd.Index(['01013500', '02024600'], dtype=object),
                'date': dates,
            },
        )
        ds_v3.to_zarr(v3_path, mode='w', zarr_format=3, consolidated=False)

        # Verify bytes decoding before pruning
        info_v2 = self.pm.inspect_zarr_store(
            v2_path, self.pm.get_profile_dir('zarr_user')
        )
        assert info_v2['basins'] == ['01013500', '02024600']

        # Prune 02024600
        self.pm.save_watersheds([f1], username='zarr_user')

        # v2 stays v2 with sensible date chunking (not date=1!)
        assert (v2_path / '.zgroup').is_file()
        assert not (v2_path / 'zarr.json').exists()
        with xr.open_zarr(
            v2_path, consolidated=True, decode_timedelta=False
        ) as loaded_v2:
            assert [
                b.decode('utf-8') if isinstance(b, bytes) else str(b)
                for b in loaded_v2.coords['basin'].to_numpy()
            ] == ['01013500']
            assert loaded_v2['precip'].encoding['chunks'][1] == 20

        # v3 stays v3 with sensible date chunking (not date=1!)
        assert (v3_path / 'zarr.json').is_file()
        assert not (v3_path / '.zgroup').exists()
        with xr.open_zarr(
            v3_path, consolidated=False, decode_timedelta=False
        ) as loaded_v3:
            assert list(loaded_v3.coords['basin'].to_numpy()) == ['01013500']
            assert loaded_v3['precip'].encoding['chunks'][1] == 20

        # Verify 3-way rollback preserves original store on swap failure
        ds_v2.to_zarr(v2_path, mode='w', zarr_format=2, consolidated=True)
        real_replace = Path.replace
        calls = {'count': 0}

        def _failing_second_replace(self_path: Path, target: Path) -> Path:
            if '.tmp_prune' in self_path.name and target == v2_path:
                calls['count'] += 1
                raise OSError('simulated swap error')
            return real_replace(self_path, target)

        with mock.patch.object(Path, 'replace', _failing_second_replace):
            self.pm.prune_basin_data(
                username='zarr_user', keep_basin_ids={'01013500'}
            )

        assert calls['count'] == 1
        assert v2_path.is_dir()
        assert not any(v2_path.parent.glob(f'.{v2_path.name}.tmp_prune*'))
        assert not any(v2_path.parent.glob(f'.{v2_path.name}.bak*'))
        with xr.open_zarr(
            v2_path, consolidated=True, decode_timedelta=False
        ) as rolled_back:
            assert len(rolled_back.coords['basin']) == 2

    def test_zarr_v3_cache_invalidation_and_eviction(self) -> None:
        """Verify v3 nested mtime invalidates cache and mutations evict it."""
        self.pm.login_profile('cache_user')
        p_dir = self.pm.get_profile_dir('cache_user')
        v3_path = self.pm.get_dynamics_zarr_path('cache_user', 'IMERG')
        dates = pd.date_range('2024-01-01', periods=5, freq='D')
        xr.Dataset(
            {'precip': (('basin', 'date'), np.ones((1, 5), dtype=np.float32))},
            coords={'basin': pd.Index(['b1'], dtype=object), 'date': dates},
        ).to_zarr(v3_path, mode='w', zarr_format=3, consolidated=False)

        meta1 = self.pm.inspect_zarr_store(v3_path, p_dir)
        assert meta1['basins'] == ['b1']

        # Bump nested array zarr.json mtime past max sibling mtime
        child_meta = v3_path / 'precip' / 'zarr.json'
        sig1 = pm.zarr_cache_signature(v3_path)
        st = child_meta.stat()
        newer_ns = max(sig1[3], st.st_mtime_ns) + 1_000_000_000
        os.utime(child_meta, ns=(st.st_atime_ns, newer_ns))
        sig2 = pm.zarr_cache_signature(v3_path)
        assert sig2 != sig1

        # Verify prune_basin_data and delete_account evict cache entries
        self.pm.inspect_zarr_store(v3_path, p_dir)
        resolved_v3 = str(v3_path.resolve())
        assert resolved_v3 in pm._ZARR_INSPECT_CACHE  # noqa: SLF001
        self.pm.prune_basin_data(username='cache_user', keep_basin_ids={'b1'})
        assert resolved_v3 not in pm._ZARR_INSPECT_CACHE  # noqa: SLF001

        self.pm.inspect_zarr_store(v3_path, p_dir)
        assert resolved_v3 in pm._ZARR_INSPECT_CACHE  # noqa: SLF001
        self.pm.delete_account('cache_user')
        assert resolved_v3 not in pm._ZARR_INSPECT_CACHE  # noqa: SLF001

    def test_find_zarr_dirs_ignores_symlinks_and_loops(self) -> None:
        """Verify find_zarr_dirs ignores symlinked stores and dir loops."""
        self.pm.login_profile('symlink_user')
        external_zarr = Path(self.temp_dir.name) / 'external.zarr'
        external_zarr.mkdir(parents=True, exist_ok=True)
        (external_zarr / '.zgroup').write_text('{}', encoding='utf-8')
        hist_dir = self.pm.get_historical_dir('symlink_user')
        make_symlink(hist_dir / 'linked.zarr', external_zarr)
        make_symlink(hist_dir / 'loop_link', hist_dir)
        assert find_zarr_dirs(hist_dir) == []

    def test_data_integrity_2d_valid_time_nan_inf_corrupt_and_dupes(
        self,
    ) -> None:
        """Verify 2D valid_time, NaN/Inf cleaning, corrupt files, and dupes."""
        self.pm.login_profile('integrity_user')
        p_dir = self.pm.get_profile_dir('integrity_user')
        # Duplicate basin ID + NaN/Inf area
        features = [
            _make_feature('b1', area_km2=float('nan')),
            _make_feature('b1', area_km2=150.0, name='B1 Updated'),
            _make_feature('b2', area_km2=float('inf')),
        ]
        self.pm.save_watersheds(features, username='integrity_user')

        # CSV with NaN/Inf values
        attr_csv = self.pm.get_attributes_dir('integrity_user') / 'attrs.csv'
        attr_csv.write_text(
            'basin_id,ele_mt_sav,slp_dg_sav\nb1,250.0,inf\nb2,nan,-inf\n',
            encoding='utf-8',
        )
        # Corrupt return periods and corrupt Zarr store
        self.pm.get_return_periods_path('integrity_user').write_text(
            '{corrupt', encoding='utf-8'
        )
        bad_zarr = self.pm.get_historical_dir('integrity_user') / 'bad.zarr'
        bad_zarr.mkdir(parents=True, exist_ok=True)
        (bad_zarr / '.zgroup').write_text('{broken', encoding='utf-8')

        # 2D valid_time forecast Zarr store
        fc_zarr = self.pm.get_forecast_dir('integrity_user') / 'fc_2d.zarr'
        vt_2d = np.array(
            [
                pd.date_range('2024-05-01', periods=4, freq='D'),
                pd.date_range('2024-05-02', periods=4, freq='D'),
            ]
        )
        ds_fc = xr.Dataset(
            {
                'tp': (
                    ('basin', 'issue', 'lead_time'),
                    np.ones((2, 2, 4), dtype=np.float32),
                )
            },
            coords={
                'basin': ['b1', 'b2'],
                'valid_time': (('issue', 'lead_time'), vt_2d),
            },
        )
        ds_fc.to_zarr(fc_zarr, mode='w', zarr_format=2, consolidated=True)

        summary = self.pm.get_account_summary('integrity_user')
        # Strict JSON serialization succeeds (zero NaN/Inf anywhere!)
        serialized = json.dumps(summary, allow_nan=False)
        assert serialized
        assert summary['totals']['polygon_count'] == 2
        assert abs(summary['totals']['total_area_km2'] - 150.0) < _AREA_TOL

        fc_stores = summary['realtime_forecasts']['stores']
        assert len(fc_stores) == 1
        assert fc_stores[0]['start_date'] == '2024-05-01'
        assert fc_stores[0]['end_date'] == '2024-05-05'
        assert fc_stores[0]['n_timesteps'] == 5
        assert p_dir.is_dir()

    def test_account_tab_dom_elements_in_index_html(self) -> None:
        """Verify required Account tab DOM elements exist in index.html."""
        index_path = config.STATIC_DIR / 'index.html'
        html = index_path.read_text(encoding='utf-8')
        required_snippets = [
            'data-tab="tab-account"',
            'id="accountTabBtn"',
            'id="navAccountBadge"',
            'id="tab-account"',
            'id="accountTabProfileSelect"',
            'id="accountBasinsSection"',
            'id="accountClearAllBasinsBtn"',
            'id="accountBasinCoverageTableBody"',
            'id="accountPolygonsContainer"',
            'id="accountAttributesContainer"',
            'id="accountHistoricalContainer"',
            'id="accountRealtimeAndModelsContainer"',
            'async function loadAccountSummary(',
            'function renderAccountSummaryUI(',
            'function deleteAccountBasin(',
            'function clearAccountBasins(',
        ]
        for snippet in required_snippets:
            assert snippet in html, (
                f'Missing Account Tab element in index.html: {snippet}'
            )
        assert '>0 models</dd>' in html
        assert "countLabel(uniqueUserModelsCount, 'model', 'models')" in html
        assert '>0 model runs</dd>' not in html

    def test_global_vs_user_models_storage_and_unique_count(self) -> None:
        """Verify global vs per-account models and (slug, id) deduplication."""
        global_dir = self.pm.get_global_models_dir()
        assert global_dir == self.profiles_root.parent / 'shared' / 'models'

        # Seed a global model available to all accounts
        g_model = global_dir / 'global_pretrained_v1'
        g_model.mkdir(parents=True, exist_ok=True)
        (g_model / 'config.yml').write_text('model: lstm\n', encoding='utf-8')
        (g_model / 'model_epoch010.pt').write_bytes(b'global_weights')

        self.pm.login_profile('alice')
        self.pm.login_profile('bob')

        # Neither alice nor bob has any user models yet
        alice_summary_0 = self.pm.get_account_summary('alice')
        assert alice_summary_0['totals']['models_count'] == 0
        assert alice_summary_0['totals']['user_models_count'] == 0
        assert alice_summary_0['totals']['global_models_count'] == 1

        # Add two unique models to alice's account sharing the same display name
        alice_m1 = self.pm.get_user_model_dir('tuned_basin_a', 'alice')
        alice_m1.mkdir(parents=True, exist_ok=True)
        (alice_m1 / 'config.yml').write_text('model: lstm\n', encoding='utf-8')
        (alice_m1 / 'model_epoch002.pt').write_bytes(b'alice_w1')
        (alice_m1 / 'model_meta.json').write_text(
            json.dumps(
                {
                    'model_id': 'user_tuned_basin_a',
                    'name': 'Shared Display Name',
                    'label': 'Tuned Basin A (Epoch 2)',
                }
            ),
            encoding='utf-8',
        )

        # Duplicate in legacy models/runs/ with same slug should be deduplicated
        alice_m1_dup = self.pm.get_model_runs_dir('alice') / 'tuned_basin_a'
        alice_m1_dup.mkdir(parents=True, exist_ok=True)
        (alice_m1_dup / 'config.yml').write_text(
            'model: lstm\n', encoding='utf-8'
        )
        (alice_m1_dup / 'model_epoch001.pt').write_bytes(b'dup_w1')

        # Second unique model with same display name must NOT be collapsed!
        alice_m2 = self.pm.get_user_model_dir('tuned_basin_b', 'alice')
        alice_m2.mkdir(parents=True, exist_ok=True)
        (alice_m2 / 'config.yml').write_text('model: lstm\n', encoding='utf-8')
        (alice_m2 / 'model_epoch005.pt').write_bytes(b'alice_w2')
        (alice_m2 / 'model_meta.json').write_text(
            json.dumps(
                {
                    'model_id': 'user_tuned_basin_b',
                    'name': 'Shared Display Name',
                }
            ),
            encoding='utf-8',
        )

        # Empty directory inside models/runs should not be counted as a model
        (self.pm.get_model_runs_dir('alice') / 'empty_scratch').mkdir(
            parents=True, exist_ok=True
        )

        expected_unique_models = 2
        alice_summary = self.pm.get_account_summary('alice')
        assert alice_summary['totals']['models_count'] == expected_unique_models
        assert (
            alice_summary['totals']['user_models_count']
            == expected_unique_models
        )
        assert alice_summary['totals']['global_models_count'] == 1
        assert [
            m['run_id'] for m in alice_summary['models']['user_models']
        ] == [
            'tuned_basin_a',
            'tuned_basin_b',
        ]

        # Bob's account still has 0 user models
        bob_summary = self.pm.get_account_summary('bob')
        assert bob_summary['totals']['models_count'] == 0
        assert bob_summary['totals']['user_models_count'] == 0
        assert bob_summary['totals']['global_models_count'] == 1
        self._assert_tuning_and_forecast_model_selectors()

    def _assert_tuning_and_forecast_model_selectors(self) -> None:
        """Verify tuning and forecast selectors list global and user models."""
        from frontend import (  # noqa: PLC0415
            finetune_service,
            realtime_forecast_service,
        )

        with (
            mock.patch.object(
                finetune_service,
                'get_profile_manager',
                return_value=self.pm,
            ),
            mock.patch.object(
                realtime_forecast_service.profile_manager,
                'get_profile_manager',
                return_value=self.pm,
            ),
        ):
            alice_ft_ids = {
                str(m['model_id'])
                for m in finetune_service.list_finetune_models('alice')
            }
            assert {
                'global_pretrained_v1',
                'user_tuned_basin_a',
                'user_tuned_basin_b',
            } <= alice_ft_ids

            alice_fc_ids = {
                str(m['id'])
                for m in realtime_forecast_service.list_forecast_models('alice')
            }
            assert {
                'global_pretrained_v1',
                'user_tuned_basin_a',
                'user_tuned_basin_b',
            } <= alice_fc_ids

            bob_ft_ids = {
                str(m['model_id'])
                for m in finetune_service.list_finetune_models('bob')
            }
            assert 'global_pretrained_v1' in bob_ft_ids
            assert 'user_tuned_basin_a' not in bob_ft_ids

            bob_fc_ids = {
                str(m['id'])
                for m in realtime_forecast_service.list_forecast_models('bob')
            }
            assert 'global_pretrained_v1' in bob_fc_ids
            assert 'user_tuned_basin_a' not in bob_fc_ids

    def test_get_account_summary_readonly_and_zarr_v3_statics_clean(
        self,
    ) -> None:
        """Verify summary never prunes/writes and ignores Zarr v3 internals."""
        self.pm.login_profile('readonly_user')
        self.pm.save_watersheds([_make_feature('b1')], username='readonly_user')

        # Seed extra basin b2 in dynamics Zarr, attributes CSV, and return
        # periods JSON (using results_by_id structure)
        dates = pd.date_range('2024-01-01', periods=5, freq='D')
        dyn_zarr = self.pm.get_dynamics_zarr_path('readonly_user', 'ERA5_LAND')
        xr.Dataset(
            {'precip': (('basin', 'date'), np.ones((2, 5), dtype=np.float32))},
            coords={'basin': ['b1', 'b2'], 'date': dates},
        ).to_zarr(dyn_zarr, mode='w', zarr_format=2, consolidated=True)

        attr_csv = self.pm.get_attributes_dir('readonly_user') / 'attrs.csv'
        attr_csv.write_text(
            'basin_id,ele_mt_sav\nb1,100.0\nb2,200.0\n', encoding='utf-8'
        )
        rp_path = self.pm.get_return_periods_path('readonly_user')
        rp_path.write_text(
            json.dumps(
                {
                    'source': 'test',
                    'results_by_id': {
                        'b1': {'Q2': 45.0},
                        'b2': {'Q2': 80.0},
                    },
                }
            ),
            encoding='utf-8',
        )

        # Seed a Zarr v3 store at statics/attributes.zarr (contains zarr.json)
        statics_zarr = self.pm.get_statics_zarr_path('readonly_user')
        xr.Dataset(
            {'ele_mt_sav': (('basin',), np.array([100.0], dtype=np.float32))},
            coords={'basin': pd.Index(['b1'], dtype=object)},
        ).to_zarr(statics_zarr, mode='w', zarr_format=3, consolidated=False)
        assert (statics_zarr / 'zarr.json').is_file()

        # Remove watersheds.geojson so summary must stay strictly read-only
        catch_ws = (
            self.pm.get_catchments_dir('readonly_user') / 'watersheds.geojson'
        )
        catch_ws.unlink()
        assert not catch_ws.exists()

        summary = self.pm.get_account_summary('readonly_user')

        # Strictly read-only: watersheds.geojson NOT recreated, b2 NOT pruned
        assert not catch_ws.exists()
        with xr.open_zarr(
            dyn_zarr, consolidated=True, decode_timedelta=False
        ) as ds_after:
            assert list(ds_after.coords['basin'].to_numpy()) == ['b1', 'b2']
        assert 'b2' in attr_csv.read_text(encoding='utf-8')
        assert (
            'b2'
            in json.loads(rp_path.read_text(encoding='utf-8'))['results_by_id']
        )

        # Zarr v3 internal zarr.json files must NOT pollute attributes['files']
        attr_files = summary['attributes']['files']
        assert any(f['filename'] == 'attributes.zarr' for f in attr_files)
        assert not any(
            'zarr.json' in f['filename'] or 'zarr.json' in f['rel_path']
            for f in attr_files
        )

        # has_return_periods recognizes results_by_id entries
        coverage = {row['basin_id']: row for row in summary['basin_coverage']}
        assert coverage['b1']['has_return_periods'] is True

    def test_rename_watershed_skips_pruning_and_handles_non_dict_props(
        self,
    ) -> None:
        """Verify rename_watershed uses prune=False and preserves Zarrs."""
        self.pm.login_profile('rename_user')
        self.pm.save_watersheds(
            [_make_feature('b1', name='Original Name')],
            username='rename_user',
        )

        # Add an extra basin in Zarr that would be pruned if prune=True ran
        dates = pd.date_range('2024-02-01', periods=4, freq='D')
        dyn_zarr = self.pm.get_dynamics_zarr_path('rename_user', 'ERA5_LAND')
        xr.Dataset(
            {'precip': (('basin', 'date'), np.ones((2, 4), dtype=np.float32))},
            coords={'basin': ['b1', 'b_extra'], 'date': dates},
        ).to_zarr(dyn_zarr, mode='w', zarr_format=2, consolidated=True)

        with mock.patch.object(
            self.pm, 'save_watersheds', wraps=self.pm.save_watersheds
        ) as spy_save:
            renamed = self.pm.rename_watershed(
                'b1', 'Renamed River', username='rename_user'
            )

        assert renamed['properties']['name'] == 'Renamed River'
        spy_save.assert_called_once()
        assert spy_save.call_args.kwargs.get('prune') is False

        loaded = self.pm.load_watersheds('rename_user')
        assert loaded[0]['properties']['name'] == 'Renamed River'
        with xr.open_zarr(
            dyn_zarr, consolidated=True, decode_timedelta=False
        ) as ds_after:
            assert list(ds_after.coords['basin'].to_numpy()) == [
                'b1',
                'b_extra',
            ]

        # Non-dict properties in stored GeoJSON does not crash rename_watershed
        ws_file = self.pm.get_polygons_dir('rename_user') / 'watersheds.json'
        ws_file.write_text(
            json.dumps(
                {
                    'type': 'FeatureCollection',
                    'features': [
                        {'type': 'Feature', 'id': 'b1', 'properties': None}
                    ],
                }
            ),
            encoding='utf-8',
        )
        re_renamed = self.pm.rename_watershed(
            'b1', 'Recovered Name', username='rename_user'
        )
        assert re_renamed['properties']['name'] == 'Recovered Name'

    def test_prune_zarr_store_non_dimension_basin_coord(self) -> None:
        """Verify pruning works when basin coord is a non-dimension coord."""
        self.pm.login_profile('nondim_user')
        p_dir = self.pm.get_profile_dir('nondim_user')
        z_path = self.pm.get_dynamics_zarr_path('nondim_user', 'ERA5_LAND')
        dates = pd.date_range('2024-01-01', periods=3, freq='D')
        xr.Dataset(
            {'precip': (('station', 'date'), np.ones((2, 3), dtype='float32'))},
            coords={
                'basin': ('station', ['b1', 'b2']),
                'date': dates,
            },
        ).to_zarr(z_path, mode='w', zarr_format=2, consolidated=True)

        self.pm._prune_zarr_store(z_path, p_dir, {'b2'})  # noqa: SLF001
        with xr.open_zarr(
            z_path, consolidated=True, decode_timedelta=False
        ) as ds_after:
            assert list(ds_after.coords['basin'].to_numpy()) == ['b2']
            assert ds_after.sizes['station'] == 1

    def test_inspect_zarr_store_locks_cache_miss(self) -> None:
        """Verify cache-miss inspect acquires zarr_path_lock outside cache."""
        self.pm.login_profile('lock_user')
        p_dir = self.pm.get_profile_dir('lock_user')
        z_path = self.pm.get_dynamics_zarr_path('lock_user', 'ERA5_LAND')
        xr.Dataset(
            {'precip': (('basin',), np.array([1.0], dtype='float32'))},
            coords={'basin': ['b1']},
        ).to_zarr(z_path, mode='w', zarr_format=2, consolidated=True)
        acquired: list[tuple[Path, bool]] = []
        real_lock = pm.zarr_path_lock

        def _spy_lock(path: Path) -> object:
            acquired.append(
                (path, pm._ZARR_INSPECT_LOCK.locked())  # noqa: SLF001
            )
            return real_lock(path)

        with mock.patch.object(pm, 'zarr_path_lock', side_effect=_spy_lock):
            meta = self.pm.inspect_zarr_store(z_path, p_dir)
            assert meta['basins'] == ['b1']
            assert acquired == [(z_path, False)]
            self.pm.inspect_zarr_store(z_path, p_dir)
            assert len(acquired) == 1


if __name__ == '__main__':
    unittest.main()
