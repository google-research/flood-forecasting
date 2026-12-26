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

"""Tests for the Real-Time Forecasting & Data Assimilation Tab and Service."""

from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import json
import shutil
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
import tqdm as tqdm_mod
import xarray as xr

from frontend import (
    profile_manager,
    realtime_forecast_service,
)
from frontend._model_catalog import read_profile_static_csv_attributes
from frontend._zarr_common import atomic_write_zarr_v2
from frontend.config import FLOOD_FORECASTING_REPO_DIR
from frontend.server import OpenHydroNetHandler
from frontend.tests.conftest import make_symlink
from openhydronet.model.datautils.scaler import Scaler
from openhydronet.model.modelzoo import get_model
from openhydronet.model.utils.config import Config
from openhydronet.multimet.utils import cpc as cpc_utils

TEST_USER = 'test_fc_realtime_user'
TEST_BASIN = 'camels_01022500'
TEST_BASIN_2 = 'camels_01031500'
HTTP_OK = 200
HTTP_BAD_REQUEST = 400
EXPECTED_NOWCAST_LEN = 14
EXPECTED_FORECAST_LEN = 10
SPINUP_DAYS = 365
PRETRAINED_MODEL_ID = 'google-floodhub-settings-110-epochs'
PRETRAINED_CHECKPOINT_NAME = 'model_epoch110.pt'
PRETRAINED_LEAD_TIME_DAYS = 7

SYNTHETIC_MODEL_ID = 'synthetic-mean-embedding-forecast-lstm'
SYNTHETIC_USER_MODEL_SLUG = 'synthetic_forecast_lstm'
SYNTHETIC_USER_MODEL_ID = f'user_{SYNTHETIC_USER_MODEL_SLUG}'
SYNTHETIC_LEAD_TIME_DAYS = 7
SYNTHETIC_HIDDEN_SIZE = 8
SYNTHETIC_SEED = 42
SYNTHETIC_SCALER_BASINS = 16
SYNTHETIC_SCALER_DAYS = 120
SYNTHETIC_HINDCAST_INPUTS: dict[str, list[str]] = {
    'hres': ['hres_temperature_2m', 'hres_total_precipitation'],
    'imerg': ['imerg_precipitation'],
    'cpc': ['cpc_precipitation'],
}
SYNTHETIC_FORECAST_INPUTS: dict[str, list[str]] = {
    'hres': ['hres_temperature_2m', 'hres_total_precipitation'],
    'graphcast': ['graphcast_temperature_2m', 'graphcast_total_precipitation'],
}
# Static attribute name -> (min, max) of the synthetic scaler training sample.
SYNTHETIC_STATIC_ATTRIBUTE_RANGES: dict[str, tuple[float, float]] = {
    'area': (50.0, 5000.0),
    'aridity_ERA5_LAND': (0.3, 2.0),
    'aridity_FAO_PM': (0.3, 2.0),
    'frac_snow': (0.0, 0.6),
    'moisture_index_ERA5_LAND': (-0.8, 0.8),
    'moisture_index_FAO_PM': (-0.8, 0.8),
    'p_mean': (1.0, 6.0),
    'pet_mean_ERA5_LAND': (1.0, 5.0),
    'pet_mean_FAO_PM': (1.0, 5.0),
}

TEST_WATERSHED_FEATURE = {
    'type': 'Feature',
    'id': TEST_BASIN,
    'properties': {
        'catchment_id': TEST_BASIN,
        'name': 'Narraguagus River at Cherryfield, ME',
        'area_km2': 573.6,
        'source': 'delineated',
    },
    'geometry': {
        'type': 'Polygon',
        'coordinates': [
            [
                [-68.05, 44.60],
                [-67.85, 44.60],
                [-67.85, 44.80],
                [-68.05, 44.80],
                [-68.05, 44.60],
            ]
        ],
    },
}

TEST_WATERSHED_FEATURE_2 = {
    'type': 'Feature',
    'id': TEST_BASIN_2,
    'properties': {
        'catchment_id': TEST_BASIN_2,
        'name': 'Piscataquis River near Dover-Foxcroft, ME',
        'area_km2': 771.8,
        'source': 'delineated',
    },
    'geometry': {
        'type': 'Polygon',
        'coordinates': [
            [
                [-69.30, 45.10],
                [-69.10, 45.10],
                [-69.10, 45.25],
                [-69.30, 45.25],
                [-69.30, 45.10],
            ]
        ],
    },
}


def _populate_synthetic_static_attributes(
    pm: profile_manager.ProfileManager,
    username: str = TEST_USER,
) -> None:
    """Write explicit Caravan static attributes CSV for test basins."""
    attr_dir = pm.get_caravan_attributes_dir(username)
    attr_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [
            {
                'gauge_id': TEST_BASIN,
                'area': 573.6,
                'aridity_ERA5_LAND': 0.55,
                'aridity_FAO_PM': 0.62,
                'frac_snow': 0.24,
                'moisture_index_ERA5_LAND': 0.45,
                'moisture_index_FAO_PM': 0.39,
                'p_mean': 3.45,
                'pet_mean_ERA5_LAND': 1.85,
                'pet_mean_FAO_PM': 2.10,
            },
            {
                'gauge_id': TEST_BASIN_2,
                'area': 771.8,
                'aridity_ERA5_LAND': 0.51,
                'aridity_FAO_PM': 0.58,
                'frac_snow': 0.29,
                'moisture_index_ERA5_LAND': 0.49,
                'moisture_index_FAO_PM': 0.42,
                'p_mean': 3.62,
                'pet_mean_ERA5_LAND': 1.75,
                'pet_mean_FAO_PM': 2.00,
            },
        ]
    )
    df.to_csv(attr_dir / 'caravan_hydroatlas_attributes.csv', index=False)


def _populate_pretrained_static_attributes(
    pm: profile_manager.ProfileManager,
    username: str,
) -> None:
    """Write every static attribute required by the shipped FloodHub run.

    Each attribute takes the training-period ``mean`` stored in the run's
    ``scaler.zarr`` (an average training basin), so ``TEST_BASIN`` has a
    complete, finite attribute row without copying a real Caravan table.
    """
    run_dir = realtime_forecast_service.DEFAULT_MODEL_RUN_DIR
    attr_features = list(Config(run_dir / 'config.yml').static_attributes)
    with xr.open_zarr(run_dir / 'scaler.zarr') as raw_scaler:
        scaler_ds = raw_scaler.load()
    row: dict[str, object] = {'gauge_id': TEST_BASIN, 'area': 573.6}
    for attr in attr_features:
        row[attr] = float(scaler_ds[attr].sel(parameter='mean'))
    attr_dir = pm.get_caravan_attributes_dir(username)
    attr_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        attr_dir / 'caravan_hydroatlas_attributes.csv', index=False
    )


def _write_synthetic_model_run_dir(  # noqa: PLR0913
    run_dir: Path,
    *,
    head: str = 'regression',
    tester_sample_reduction: str = 'mean',
    clip_targets_to_zero: list[str] | None = None,
    negative_sample_handling: str | None = None,
    hindcast_inputs: dict[str, list[str]] | None = None,
    forecast_inputs: dict[str, list[str]] | None = None,
) -> Path:
    """Write a hermetic ``MeanEmbeddingForecastLSTM`` run directory.

    The directory holds what ``run train`` writes: ``scaler.zarr`` computed by
    the real ``Scaler`` from a seeded synthetic training sample, a seeded
    randomly initialised ``model_epoch001.pt`` checkpoint, and ``config.yml``.
    No training is performed because these tests exercise forecast-service
    mechanics (state gating, Cold/Hot-Start parity, ``NaN`` propagation,
    What-If overrides) rather than forecast skill.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SYNTHETIC_SEED)
    basins = [f'basin_{i:02d}' for i in range(SYNTHETIC_SCALER_BASINS)]
    dates = pd.date_range('2020-01-01', periods=SYNTHETIC_SCALER_DAYS, freq='D')
    dyn_shape = (len(basins), len(dates))
    dyn_dims = ('basin', 'date')

    hc_inputs = hindcast_inputs or SYNTHETIC_HINDCAST_INPUTS
    fc_inputs = forecast_inputs or SYNTHETIC_FORECAST_INPUTS
    dynamic_features = sorted(
        {
            *(f for feats in hc_inputs.values() for f in feats),
            *(f for feats in fc_inputs.values() for f in feats),
        }
    )
    sample: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for feat in dynamic_features:
        if 'temperature' in feat:
            values = rng.normal(10.0, 9.0, size=dyn_shape)  # deg C
        else:
            values = rng.gamma(0.8, 5.0, size=dyn_shape)  # mm/day
        sample[feat] = (dyn_dims, values.astype(np.float32))
    sample['streamflow'] = (
        dyn_dims,
        rng.gamma(4.0, 0.5, size=dyn_shape).astype(np.float32),  # mm/day
    )
    for attr, (low, high) in SYNTHETIC_STATIC_ATTRIBUTE_RANGES.items():
        sample[attr] = (
            ('basin',),
            rng.uniform(low, high, size=len(basins)).astype(np.float32),
        )
    sample_ds = xr.Dataset(sample, coords={'basin': basins, 'date': dates})

    scaler = Scaler(
        scaler_dir=run_dir, calculate_scaler=True, dataset=sample_ds
    )
    scaler.scaler = scaler.scaler.compute()
    scaler.check_zero_scale()
    atomic_write_zarr_v2(scaler.scaler, run_dir / 'scaler.zarr', chunk_spec={})

    embedding = {
        'type': 'fc',
        'hiddens': [SYNTHETIC_HIDDEN_SIZE],
        'activation': ['tanh'],
        'dropout': 0.0,
    }
    cfg_dict: dict[str, object] = {
        'experiment_name': SYNTHETIC_MODEL_ID,
        'run_dir': run_dir,
        'dataset': 'multimet',
        'model': 'mean_embedding_forecast_lstm',
        'head': head,
        'output_activation': 'linear',
        'output_dropout': 0.0,
        'hidden_size': SYNTHETIC_HIDDEN_SIZE,
        'seq_length': SPINUP_DAYS,
        'lead_time': SYNTHETIC_LEAD_TIME_DAYS,
        'forecast_overlap': SPINUP_DAYS,
        'predict_last_n': SYNTHETIC_LEAD_TIME_DAYS + 1,
        'timestep_counter': True,
        'static_attributes': list(SYNTHETIC_STATIC_ATTRIBUTE_RANGES),
        'hindcast_inputs': hc_inputs,
        'forecast_inputs': fc_inputs,
        'target_variables': ['streamflow'],
        'statics_embedding': dict(embedding),
        'hindcast_embedding': dict(embedding),
        'forecast_embedding': dict(embedding),
        'tester_sample_reduction': tester_sample_reduction,
        'clip_targets_to_zero': (
            list(clip_targets_to_zero)
            if clip_targets_to_zero is not None
            else ['streamflow']
        ),
        'device': 'cpu',
        'seed': SYNTHETIC_SEED,
        'compile': False,
    }
    if head in ('cmal', 'cmal_deterministic'):
        cfg_dict['n_distributions'] = 3
        cfg_dict['loss'] = 'cmalloss'
        cfg_dict['negative_sample_handling'] = (
            negative_sample_handling or 'clip'
        )
    cfg = Config(cfg_dict)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SYNTHETIC_SEED)
        model = get_model(cfg)
    model.eval()
    torch.save(model.state_dict(), run_dir / 'model_epoch001.pt')
    cfg.dump_config(run_dir)
    return run_dir


def _write_nowcast_zarr_stores(
    rt_dyn_dir: Path,
    basin_ids: list[str],
    nowcast_dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> None:
    """Write synthetic CPC and IMERG nowcast Zarr stores with trailing NaNs."""
    n_basins = len(basin_ids)
    cpc_precip = rng.uniform(
        0.0, 18.0, size=(n_basins, len(nowcast_dates))
    ).astype(np.float32)
    cpc_precip[:, -2:] = np.nan
    cpc_ds = xr.Dataset(
        {
            'cpc_precipitation': (('basin', 'date'), cpc_precip),
            'cpc_missing_fraction': (
                ('basin', 'date'),
                np.where(np.isnan(cpc_precip), 1.0, 0.0).astype(np.float32),
            ),
        },
        coords={'basin': basin_ids, 'date': nowcast_dates.to_numpy()},
    )
    cpc_path = rt_dyn_dir / 'CPC' / 'timeseries.zarr'
    if cpc_path.exists():
        shutil.rmtree(cpc_path)
    cpc_path.parent.mkdir(parents=True, exist_ok=True)
    cpc_ds.to_zarr(cpc_path, mode='w', zarr_format=2, consolidated=True)

    imerg_precip = rng.uniform(
        0.0, 22.0, size=(n_basins, len(nowcast_dates))
    ).astype(np.float32)
    imerg_precip[:, -1] = np.nan
    imerg_ds = xr.Dataset(
        {
            'imerg_precipitation': (('basin', 'date'), imerg_precip),
            'imerg_missing_fraction': (
                ('basin', 'date'),
                np.where(np.isnan(imerg_precip), 1.0, 0.0).astype(np.float32),
            ),
        },
        coords={'basin': basin_ids, 'date': nowcast_dates.to_numpy()},
    )
    imerg_path = rt_dyn_dir / 'IMERG' / 'timeseries.zarr'
    if imerg_path.exists():
        shutil.rmtree(imerg_path)
    imerg_path.parent.mkdir(parents=True, exist_ok=True)
    imerg_ds.to_zarr(imerg_path, mode='w', zarr_format=2, consolidated=True)


def _write_hres_zarr_store(
    rt_dyn_dir: Path,
    basin_ids: list[str],
    all_dates: pd.DatetimeIndex,
    t0: pd.Timestamp,
    rng: np.random.Generator,
) -> None:
    """Write synthetic HRES 3D Zarr store with kPa surface pressure."""
    n_basins = len(basin_ids)
    lead_times = pd.to_timedelta(
        np.arange(1, EXPECTED_FORECAST_LEN + 1), unit='D'
    )
    hres_vars = [
        'hres_temperature_2m',
        'hres_total_precipitation',
        'hres_surface_net_solar_radiation',
        'hres_surface_net_thermal_radiation',
        'hres_surface_pressure',
        'hres_specific_humidity',
        'hres_u_component_of_wind_10m',
        'hres_v_component_of_wind_10m',
    ]
    hres_data = {}
    t0_idx = int(np.where(all_dates == t0)[0][0])
    for v in hres_vars:
        arr = np.full(
            (n_basins, len(all_dates), EXPECTED_FORECAST_LEN),
            np.nan,
            dtype=np.float32,
        )
        if 'temperature' in v:
            arr[:, : t0_idx + 1, 0] = rng.uniform(
                2.0, 16.0, size=(n_basins, t0_idx + 1)
            )
            arr[:, t0_idx, :] = np.linspace(8.0, 14.5, EXPECTED_FORECAST_LEN)
        elif 'precipitation' in v:
            arr[:, : t0_idx + 1, 0] = rng.uniform(
                0.0, 15.0, size=(n_basins, t0_idx + 1)
            )
            arr[:, t0_idx, :] = np.array(
                [3.5, 12.0, 25.0, 8.0, 1.5, 0.0, 4.0, 9.5, 2.0, 0.5],
                dtype=np.float32,
            )
        elif 'pressure' in v:
            arr[:, : t0_idx + 1, 0] = 101.325
            arr[:, t0_idx, :] = 101.2
        else:
            arr[:, : t0_idx + 1, 0] = rng.uniform(
                0.5, 5.0, size=(n_basins, t0_idx + 1)
            )
            arr[:, t0_idx, :] = rng.uniform(
                0.5, 5.0, size=(n_basins, EXPECTED_FORECAST_LEN)
            )
        hres_data[v] = (('basin', 'date', 'lead_time'), arr)

    hres_ds = xr.Dataset(
        hres_data,
        coords={
            'basin': basin_ids,
            'date': all_dates.to_numpy(),
            'lead_time': lead_times.to_numpy(),
        },
    )
    hres_path = rt_dyn_dir / 'HRES' / 'timeseries.zarr'
    if hres_path.exists():
        shutil.rmtree(hres_path)
    hres_path.parent.mkdir(parents=True, exist_ok=True)
    hres_ds.to_zarr(hres_path, mode='w', zarr_format=2, consolidated=True)


def _populate_synthetic_realtime_zarr_stores(
    profile_dir: Path,
    basin_id: str | list[str] = TEST_BASIN,
    issue_date_str: str = '2026-03-30',
    *,
    include_extra_forecast_streams: bool = True,
) -> None:
    """Populate real-time Zarr stores with canonical variable names."""
    basin_ids = [basin_id] if isinstance(basin_id, str) else list(basin_id)
    n_basins = len(basin_ids)
    t0 = pd.Timestamp(issue_date_str)
    start_date = t0 - pd.Timedelta(days=SPINUP_DAYS)
    end_date = t0 + pd.Timedelta(days=EXPECTED_FORECAST_LEN - 1)
    nowcast_dates = pd.date_range(
        start_date, t0 - pd.Timedelta(days=1), freq='D'
    )
    all_dates = pd.date_range(start_date, end_date, freq='D')

    rt_dyn_dir = profile_dir / 'realtime' / 'dynamics'
    rt_dyn_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    _write_nowcast_zarr_stores(rt_dyn_dir, basin_ids, nowcast_dates, rng)
    _write_hres_zarr_store(rt_dyn_dir, basin_ids, all_dates, t0, rng)

    if not include_extra_forecast_streams:
        return

    lead_times = pd.to_timedelta(
        np.arange(1, EXPECTED_FORECAST_LEN + 1), unit='D'
    )
    t0_idx = int(np.where(all_dates == t0)[0][0])
    for prod_name, prefix in [
        ('ECMWF_AIFS', 'aifs'),
        ('NOAA_GFS', 'gfs'),
        ('GRAPHCAST', 'graphcast'),
    ]:
        p_arr = np.full(
            (n_basins, len(all_dates), EXPECTED_FORECAST_LEN),
            np.nan,
            dtype=np.float32,
        )
        t_arr = np.full(
            (n_basins, len(all_dates), EXPECTED_FORECAST_LEN),
            np.nan,
            dtype=np.float32,
        )
        p_arr[:, : t0_idx + 1, 0] = rng.uniform(
            0.0, 12.0, size=(n_basins, t0_idx + 1)
        )
        t_arr[:, : t0_idx + 1, 0] = rng.uniform(
            3.0, 15.0, size=(n_basins, t0_idx + 1)
        )
        p_arr[:, t0_idx, :] = np.linspace(1.0, 18.0, EXPECTED_FORECAST_LEN)
        t_arr[:, t0_idx, :] = np.linspace(6.0, 15.0, EXPECTED_FORECAST_LEN)
        if prod_name in ('ECMWF_AIFS', 'NOAA_GFS'):
            p_arr[:, t0_idx, 8] = np.nan
        extra_ds = xr.Dataset(
            {
                f'{prefix}_total_precipitation': (
                    ('basin', 'date', 'lead_time'),
                    p_arr,
                ),
                f'{prefix}_temperature_2m': (
                    ('basin', 'date', 'lead_time'),
                    t_arr,
                ),
            },
            coords={
                'basin': basin_ids,
                'date': all_dates.to_numpy(),
                'lead_time': lead_times.to_numpy(),
            },
        )
        extra_path = rt_dyn_dir / prod_name / 'timeseries.zarr'
        if extra_path.exists():
            shutil.rmtree(extra_path)
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        extra_ds.to_zarr(extra_path, mode='w', zarr_format=2, consolidated=True)


def _write_single_variable_product_store(
    rt_dyn_dir: Path,
    prod_name: str,
    basin_ids: list[str],
    dates: np.ndarray,
    *,
    with_lead_time: bool = False,
) -> Path:
    """Write a minimal ``<PRODUCT>/timeseries.zarr`` store with given dates.

    The single data variable is the product's canonical precipitation name.
    """
    if with_lead_time:
        var_name = realtime_forecast_service.FORECAST_PRODUCTS_METADATA[
            prod_name
        ]['precip_var']
    else:
        var_name = realtime_forecast_service.NOWCAST_PRODUCTS_METADATA[
            prod_name
        ]['var_name']
    n_basins = len(basin_ids)
    coords: dict[str, object] = {'basin': basin_ids, 'date': dates}
    if with_lead_time:
        lead_times = pd.to_timedelta(
            np.arange(1, EXPECTED_FORECAST_LEN + 1), unit='D'
        ).to_numpy()
        coords['lead_time'] = lead_times
        values = np.ones(
            (n_basins, len(dates), EXPECTED_FORECAST_LEN), dtype=np.float32
        )
        dims: tuple[str, ...] = ('basin', 'date', 'lead_time')
    else:
        values = np.ones((n_basins, len(dates)), dtype=np.float32)
        dims = ('basin', 'date')
    ds = xr.Dataset({var_name: (dims, values)}, coords=coords)
    store_path = rt_dyn_dir / prod_name / 'timeseries.zarr'
    if store_path.exists():
        shutil.rmtree(store_path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(store_path, mode='w', zarr_format=2, consolidated=True)
    return store_path


@pytest.mark.unit
class RealtimeForecastTabTest(unittest.TestCase):
    """End-to-end unit tests for the Real-Time Forecasting Tab & Service."""

    @classmethod
    def setUpClass(cls) -> None:
        """Start an isolated HTTP server and write the synthetic model run."""
        cls.model_run_tmp = tempfile.mkdtemp(prefix='openhydronet_test_model_')
        cls.model_run_dir = _write_synthetic_model_run_dir(
            Path(cls.model_run_tmp) / SYNTHETIC_MODEL_ID
        )
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), OpenHydroNetHandler)
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, daemon=True
        )
        cls.thread.start()
        time.sleep(0.1)

    @classmethod
    def tearDownClass(cls) -> None:
        """Shut down the isolated HTTP server and remove the model run."""
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5.0)
        shutil.rmtree(cls.model_run_tmp)

    def setUp(self) -> None:
        """Initialize an isolated user profile with watersheds and statics."""
        self.pm = profile_manager.get_profile_manager()
        method_hash = hashlib.sha256(
            self._testMethodName.encode('utf-8')
        ).hexdigest()[:12]
        self.test_user = f'fc_test_{method_hash}'
        self.profile_dir = self.pm.get_profile_dir(self.test_user)
        if self.profile_dir.exists():
            shutil.rmtree(self.profile_dir)
        self.profile_dir = self.pm.get_profile_dir(self.test_user)
        self.pm.save_watersheds(
            [TEST_WATERSHED_FEATURE, TEST_WATERSHED_FEATURE_2],
            username=self.test_user,
        )
        _populate_synthetic_static_attributes(self.pm, username=self.test_user)
        user_model_dir = self.pm.get_user_model_dir(
            SYNTHETIC_USER_MODEL_SLUG, self.test_user
        )
        shutil.copytree(self.model_run_dir, user_model_dir)

    def tearDown(self) -> None:
        """Clean up the isolated user profile directory."""
        if self.profile_dir.exists():
            shutil.rmtree(self.profile_dir)

    def _request(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict]:
        """Issue an HTTP request against the local test server."""
        headers = {'X-User-Profile': self.test_user}
        data = None
        if body is not None:
            data = json.dumps(body).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        elif method.upper() == 'POST':
            data = b'{}'
            headers['Content-Type'] = 'application/json'
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60)
        try:
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode('utf-8')
            status = resp.status
        finally:
            conn.close()
        return status, json.loads(raw)

    def _post_run_model(self, body: dict) -> tuple[int, dict]:
        """POST ``/api/forecast/run-model`` against the seeded user model."""
        return self._request(
            'POST',
            '/api/forecast/run-model',
            {'model_id': SYNTHETIC_USER_MODEL_ID, **body},
        )

    def test_ui_html_contains_simplified_forecast_controls_and_legacy_ids(
        self,
    ) -> None:
        """Verify #tab-forecasting has multi-catchment and legacy IDs."""
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60)
        try:
            conn.request('GET', '/')
            resp = conn.getresponse()
            html = resp.read().decode('utf-8')
        finally:
            conn.close()

        required_ids = [
            'tab-forecasting',
            'fcCatchmentSelectorList',
            'fcSelectAllBasinsBtn',
            'fcSelectNoneBasinsBtn',
            'fcSelectedCatchmentCountBadge',
            'fcInputProductsChecklist',
            'fcModeColdBtn',
            'fcModeHotBtn',
            'fcIssueDateText',
            'fcSavedStateDateText',
            'fcExpectedStateDateText',
            'fcStateValidationBanner',
            'fcFetchRealtimeBtn',
            'fcRunModelBtn',
            'fcRunBlockedReason',
            'fcNowcastProductSelect',
            'fcForecastProductSelect',
            'fcForecastVariableSelect',
            'fcHydroCatchmentTabs',
            'whatIfHyetographCanvas',
            'masterHydrographCanvas',
            'fcHydroPeakBadge',
            'fetchForecastBtn',
            'executionModeSelect',
            'modelCheckpointSelect',
            'fcBasinSelect',
            'fcForcingLegendContainer',
            'fcForcingLegendGrid',
        ]
        for dom_id in required_ids:
            assert f'id="{dom_id}"' in html, f'Missing DOM ID: {dom_id}'

        assert 'id="fcLeadTimeInspectorContainer"' not in html
        assert 'id="fcLeadTimeSummaryTable"' not in html
        assert 'Drag forecast bars/points to edit' not in html

        for expected_token in [
            'for="fcBasinSelect"',
            'fcIssueDateBoundaryPlugin',
            'buildSharedForecastTimeline',
            'bridgeHandoffAtT0',
            'LEFT_AXIS_WIDTH',
            'RIGHT_AXIS_WIDTH',
            'yRightAlign',
            'renderForcingLegend',
        ]:
            assert expected_token in html, (
                f'Missing expected UI token: {expected_token}'
            )

        sidebar_end = html.index(
            '</aside>', html.index('id="forecastingSidebar"')
        )
        basin_select_pos = html.index('id="fcBasinSelect"')
        assert basin_select_pos > sidebar_end

        default_model_id = realtime_forecast_service.DEFAULT_MODEL_RUN_DIR.name
        assert (
            f'<option value="{default_model_id}" selected>{default_model_id}'
            '</option>' in html
        )
        assert '5-basin-example' not in html

    def test_default_model_is_shipped_pretrained_floodhub_checkpoint(
        self,
    ) -> None:
        """Verify the default run dir is the pretrained FloodHub checkpoint."""
        run_dir = realtime_forecast_service.DEFAULT_MODEL_RUN_DIR
        assert run_dir == (
            FLOOD_FORECASTING_REPO_DIR
            / 'pretrained-models'
            / PRETRAINED_MODEL_ID
        )
        assert (run_dir / 'config.yml').is_file()
        assert (run_dir / 'scaler.zarr').is_dir()
        assert [p.name for p in sorted(run_dir.glob('model_epoch*.pt'))] == [
            PRETRAINED_CHECKPOINT_NAME
        ]

        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
        )
        _populate_pretrained_static_attributes(self.pm, username=self.test_user)

        # No model_run_dir in the request: the service must load the shipped
        # checkpoint, its scaler, and its 84 static attributes end-to-end.
        code, res = self._request(
            'POST',
            '/api/forecast/run-model',
            {'catchment_id': TEST_BASIN, 'mode': 'coldstart'},
        )
        assert code == HTTP_OK, f'Default-model cold-start failed: {res}'
        assert res['status'] == 'success'
        assert res['model_id'] == PRETRAINED_MODEL_ID
        assert res['checkpoint_path'] == str(
            run_dir / PRETRAINED_CHECKPOINT_NAME
        )
        assert res['lead_time_days'] == PRETRAINED_LEAD_TIME_DAYS
        assert len(res['forecast']) == PRETRAINED_LEAD_TIME_DAYS
        assert res['saved_state']['state_date'] == '2026-03-29'
        discharge = np.array(
            [pt['discharge_cms'] for pt in res['forecast']], dtype=np.float64
        )
        assert np.all(np.isfinite(discharge))
        assert np.all(discharge >= 0.0)
        for pt in res['forecast']:
            q05 = pt['q05_cms']
            q25 = pt['q25_cms']
            q50 = pt['discharge_cms']
            q75 = pt['q75_cms']
            q95 = pt['q95_cms']
            for qv in (q05, q25, q50, q75, q95):
                assert qv is not None
                assert np.isfinite(qv)
            assert 0.0 <= q05 <= q25 <= q50 <= q75 <= q95

    def test_multi_stream_discovery_and_strict_no_fake_data_nan_preservation(
        self,
    ) -> None:
        """Verify multi-stream discovery, variable metadata, and NaNs."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
        )

        status_code, payload = self._request(
            'GET', f'/api/forecast/status?catchment_id={TEST_BASIN}'
        )
        assert status_code == HTTP_OK
        assert payload['status'] == 'success'
        assert payload['issue_date'] == '2026-03-30'
        assert payload['expected_state_date'] == '2026-03-29'

        nowcast_products = payload['nowcast_products']
        for prod_key in ('CPC', 'IMERG', 'HRES_1D'):
            assert prod_key in nowcast_products

        cpc_series = nowcast_products['CPC']['series']
        assert len(cpc_series) == EXPECTED_NOWCAST_LEN
        assert cpc_series[-1]['date'] == '2026-03-29'
        assert cpc_series[-1]['precip_mm'] is None
        assert cpc_series[-2]['precip_mm'] is None
        assert cpc_series[-3]['precip_mm'] is not None

        imerg_series = nowcast_products['IMERG']['series']
        assert len(imerg_series) == EXPECTED_NOWCAST_LEN
        assert imerg_series[-1]['precip_mm'] is None
        assert imerg_series[-2]['precip_mm'] is not None

        forecast_products = payload['forecast_products']
        for fc_key in ('HRES', 'ECMWF_AIFS', 'NOAA_GFS'):
            assert fc_key in forecast_products

        hres_prod = forecast_products['HRES']
        assert hres_prod['default_variable_mode'] == 'precip_and_temp'
        assert hres_prod['has_precip'] is True
        assert hres_prod['has_temp'] is True
        hres_var_names = {v['name'] for v in hres_prod['variables']}
        assert {
            'hres_total_precipitation',
            'hres_temperature_2m',
            'hres_surface_net_solar_radiation',
            'hres_surface_pressure',
            'hres_u_component_of_wind_10m',
        }.issubset(hres_var_names)

        hres_fc = hres_prod['series']
        assert len(hres_fc) == EXPECTED_FORECAST_LEN
        assert hres_fc[0]['lead_time_days'] == 1
        assert hres_fc[0]['date'] == '2026-03-30'
        assert hres_fc[0]['is_issue_date'] is True
        assert hres_fc[0]['precip_mm'] == pytest.approx(3.5, abs=1e-3)
        assert hres_fc[0]['temperature_c'] == pytest.approx(8.0, abs=1e-3)
        assert hres_fc[0]['values']['hres_surface_pressure'] == pytest.approx(
            101.2, abs=1e-2
        )
        assert hres_fc[-1]['lead_time_days'] == EXPECTED_FORECAST_LEN
        assert hres_fc[-1]['date'] == '2026-04-08'
        assert hres_fc[-1]['is_issue_date'] is False
        assert hres_fc[-1]['temperature_c'] == pytest.approx(14.5, abs=1e-3)

        assert len(hres_prod['hindcast_series']) == EXPECTED_NOWCAST_LEN
        assert (
            'hres_surface_net_solar_radiation'
            in hres_prod['hindcast_series'][-1]['values']
        )

        aifs_fc = forecast_products['ECMWF_AIFS']['series']
        assert aifs_fc[8]['precip_mm'] is None
        assert aifs_fc[8]['temperature_c'] is not None

    def test_state_date_validation_and_cold_to_hot_start_model_execution(
        self,
    ) -> None:
        """Verify Hot-Start blocking when state is missing/stale and parity."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
        )

        # 1. With no saved state file, Hot-Start must be blocked
        code, status_payload = self._request(
            'GET',
            f'/api/forecast/status?catchment_id={TEST_BASIN}'
            f'&model_id={SYNTHETIC_USER_MODEL_ID}',
        )
        assert code == HTTP_OK
        assert status_payload['saved_state']['exists'] is False
        assert status_payload['is_state_from_previous_day'] is False
        assert status_payload['can_run_hotstart'] is False
        assert status_payload['can_run_coldstart'] is True

        code, blocked_res = self._post_run_model(
            {'catchment_id': TEST_BASIN, 'mode': 'hotstart'},
        )
        assert code == HTTP_BAD_REQUEST
        assert (
            'cannot run model in hot-start mode'
            in blocked_res['message'].lower()
        )

        # 2. If a saved state file is outside the 365-day hindcast window, block
        state_path = realtime_forecast_service.get_state_file_path(
            self.test_user, TEST_BASIN, model_id=SYNTHETIC_USER_MODEL_ID
        )
        state_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            state_path,
            h_n=np.zeros((1, 1, 64), dtype=np.float32),
            c_n=np.zeros((1, 1, 64), dtype=np.float32),
            date=np.array('2024-01-01', dtype='U10'),
        )
        code, stale_status = self._request(
            'GET',
            f'/api/forecast/status?catchment_id={TEST_BASIN}'
            f'&model_id={SYNTHETIC_USER_MODEL_ID}',
        )
        assert code == HTTP_OK
        assert stale_status['saved_state']['exists'] is True
        assert stale_status['saved_state']['state_date'] == '2024-01-01'
        assert stale_status['is_state_from_previous_day'] is False
        assert stale_status['can_run_hotstart'] is False

        code, stale_run_res = self._post_run_model(
            {'catchment_id': TEST_BASIN, 'mode': 'hotstart'},
        )
        assert code == HTTP_BAD_REQUEST
        assert '2024-01-01' in stale_run_res['message']
        assert '2026-03-29' in stale_run_res['message']

        # 3. Run Cold-Start model: saves state stamped 2026-03-29
        code, cold_res = self._post_run_model(
            {'catchment_id': TEST_BASIN, 'mode': 'coldstart'},
        )
        assert code == HTTP_OK, f'Cold-start failed: {cold_res}'
        assert cold_res['status'] == 'success'
        assert cold_res['mode'] == 'coldstart'
        assert cold_res['issue_date'] == '2026-03-30'
        assert len(cold_res['forecast']) == cold_res['lead_time_days']
        assert len(cold_res['hindcast_tail']) > 0
        assert cold_res['saved_state']['state_date'] == '2026-03-29'
        assert cold_res['post_run_status']['is_state_from_previous_day'] is True
        assert cold_res['post_run_status']['can_run_hotstart'] is True

        # Deterministic regression head must NOT fabricate quantile spreads
        for pt in cold_res['forecast']:
            assert pt['q05_cms'] is None
            assert pt['q25_cms'] is None
            assert pt['q75_cms'] is None
            assert pt['q95_cms'] is None

        # 4. Run Hot-Start model: should succeed and match Cold-Start forecast
        code, hot_res = self._post_run_model(
            {'catchment_id': TEST_BASIN, 'mode': 'hotstart'},
        )
        assert code == HTTP_OK, f'Hot-start failed: {hot_res}'
        assert hot_res['status'] == 'success'
        assert hot_res['mode'] == 'hotstart'
        assert len(hot_res['forecast']) == hot_res['lead_time_days']

        cold_q = [pt['discharge_cms'] for pt in cold_res['forecast']]
        hot_q = [pt['discharge_cms'] for pt in hot_res['forecast']]
        np.testing.assert_allclose(cold_q, hot_q, rtol=1e-4, atol=1e-4)

    def test_hotstart_advances_lagging_state_from_t0_minus_2_to_t0_minus_1(
        self,
    ) -> None:
        """Verify Hot-Start advances a state from t0-2 days to t0-1 day."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
        )

        # First run Cold-Start to obtain a valid state array structure
        code, _ = self._post_run_model(
            {'catchment_id': TEST_BASIN, 'mode': 'coldstart'},
        )
        assert code == HTTP_OK

        # Re-stamp the state file on disk as t0 - 2 days (2026-03-28)
        state_path = realtime_forecast_service.get_state_file_path(
            self.test_user, TEST_BASIN, model_id=SYNTHETIC_USER_MODEL_ID
        )
        with np.load(state_path, allow_pickle=False) as st_npz:
            payload = {k: st_npz[k] for k in st_npz.files}
        payload['date'] = np.array('2026-03-28', dtype='U10')
        np.savez_compressed(state_path, **payload)

        # Status should allow Hot-Start because 2026-03-28 is within window
        code, status_res = self._request(
            'GET',
            f'/api/forecast/status?catchment_id={TEST_BASIN}'
            f'&model_id={SYNTHETIC_USER_MODEL_ID}',
        )
        assert code == HTTP_OK
        assert status_res['saved_state']['state_date'] == '2026-03-28'
        assert status_res['is_state_from_previous_day'] is False
        assert status_res['can_run_hotstart'] is True

        # Running Hot-Start should advance state through 2026-03-29 and save it
        code, hot_res = self._post_run_model(
            {'catchment_id': TEST_BASIN, 'mode': 'hotstart'},
        )
        assert code == HTTP_OK, f'Incremental Hot-Start failed: {hot_res}'
        assert hot_res['saved_state']['state_date'] == '2026-03-29'
        assert len(hot_res['forecast']) == hot_res['lead_time_days']
        assert all(
            pt['discharge_cms'] is not None for pt in hot_res['forecast']
        )

        inspected = realtime_forecast_service.inspect_saved_state(
            self.test_user, TEST_BASIN, model_id=SYNTHETIC_USER_MODEL_ID
        )
        assert inspected['state_date'] == '2026-03-29'

    def test_all_nan_hres_forecast_inputs_yield_nan_discharge_predictions(
        self,
    ) -> None:
        """Verify all-NaN forecast inputs produce NaN discharge, not 0-fill."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
            include_extra_forecast_streams=False,
        )

        # Overwrite HRES forecast on t0 (2026-03-30) with all NaNs
        hres_path = (
            self.profile_dir
            / 'realtime'
            / 'dynamics'
            / 'HRES'
            / 'timeseries.zarr'
        )
        with xr.open_zarr(hres_path, consolidated=False) as raw_hres:
            ds = raw_hres.load()
        t0 = pd.Timestamp('2026-03-30')
        for var_name in ds.data_vars:
            ds[var_name].loc[{'date': t0}] = np.nan
        shutil.rmtree(hres_path)
        ds.to_zarr(hres_path, mode='w', zarr_format=2, consolidated=True)

        res = realtime_forecast_service.run_forecast_model(
            username=self.test_user,
            catchment_id=TEST_BASIN,
            mode='coldstart',
            requested_issue_date='2026-03-30',
            model_run_dir=self.model_run_dir,
        )
        assert res['status'] == 'success'
        assert res['peak_discharge_cms'] is None
        for pt in res['forecast']:
            assert pt['discharge_cms'] is None
            assert pt['discharge_mm_day'] is None

    def test_missing_basin_static_attributes_raises_key_error(self) -> None:
        """Verify missing basin static attributes raise KeyError."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
        )
        # Remove the profile static attributes CSV so TEST_BASIN is missing
        attr_dir = self.pm.get_caravan_attributes_dir(self.test_user)
        if attr_dir.exists():
            shutil.rmtree(attr_dir)

        with pytest.raises(KeyError, match=TEST_BASIN):
            realtime_forecast_service.run_forecast_model(
                username=self.test_user,
                catchment_id=TEST_BASIN,
                mode='coldstart',
                requested_issue_date='2026-03-30',
                model_run_dir=self.model_run_dir,
            )

    def test_multi_catchment_selection_and_strict_yesterday_state_gating(
        self,
    ) -> None:
        """Verify multi-catchment batch status, fetch, and forecast gating."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=[TEST_BASIN, TEST_BASIN_2],
            issue_date_str='2026-03-30',
        )

        # Give TEST_BASIN 2026-03-29 state, TEST_BASIN_2 stale 2024-01-01 state
        state_path_1 = realtime_forecast_service.get_state_file_path(
            self.test_user, TEST_BASIN, model_id=SYNTHETIC_USER_MODEL_ID
        )
        state_path_2 = realtime_forecast_service.get_state_file_path(
            self.test_user, TEST_BASIN_2, model_id=SYNTHETIC_USER_MODEL_ID
        )
        state_path_1.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            state_path_1,
            h_n=np.zeros((1, 1, 64), dtype=np.float32),
            c_n=np.zeros((1, 1, 64), dtype=np.float32),
            date=np.array('2026-03-29', dtype='U10'),
        )
        np.savez(
            state_path_2,
            h_n=np.zeros((1, 1, 64), dtype=np.float32),
            c_n=np.zeros((1, 1, 64), dtype=np.float32),
            date=np.array('2024-01-01', dtype='U10'),
        )

        code, multi_status = self._request(
            'GET',
            f'/api/forecast/status?catchment_id={TEST_BASIN}'
            f'&catchment_ids={TEST_BASIN},{TEST_BASIN_2}'
            f'&model_id={SYNTHETIC_USER_MODEL_ID}',
        )
        assert code == HTTP_OK
        assert multi_status['all_selected_have_previous_day_state'] is False
        assert multi_status['can_run_hotstart'] is False
        assert multi_status['can_fetch_hotstart'] is False
        missing_ids = [
            item['catchment_id']
            for item in multi_status['missing_or_stale_state_catchments']
        ]
        assert TEST_BASIN_2 in missing_ids
        assert TEST_BASIN not in missing_ids
        assert (
            multi_status['missing_or_stale_state_catchments'][0]['state_date']
            == '2024-01-01'
        )

        code, blocked_fetch = self._request(
            'POST',
            '/api/forecast/fetch-realtime',
            {
                'catchment_id': TEST_BASIN,
                'catchment_ids': [TEST_BASIN, TEST_BASIN_2],
                'mode': 'hotstart',
                'model_id': SYNTHETIC_USER_MODEL_ID,
            },
        )
        assert code == HTTP_BAD_REQUEST
        assert TEST_BASIN_2 in blocked_fetch['message']
        assert '2024-01-01' in blocked_fetch['message']

        code, blocked_run = self._post_run_model(
            {
                'catchment_id': TEST_BASIN,
                'catchment_ids': [TEST_BASIN, TEST_BASIN_2],
                'mode': 'hotstart',
            },
        )
        assert code == HTTP_BAD_REQUEST
        assert TEST_BASIN_2 in blocked_run['message']
        assert '2024-01-01' in blocked_run['message']

        # Run Cold-Start across both catchments simultaneously
        code, batch_cold = self._post_run_model(
            {
                'catchment_id': TEST_BASIN,
                'catchment_ids': [TEST_BASIN, TEST_BASIN_2],
                'mode': 'coldstart',
            },
        )
        assert code == HTTP_OK, f'Batch cold-start failed: {batch_cold}'
        assert batch_cold['catchment_ids'] == [TEST_BASIN, TEST_BASIN_2]
        assert TEST_BASIN in batch_cold['results_by_id']
        assert TEST_BASIN_2 in batch_cold['results_by_id']
        assert (
            batch_cold['results_by_id'][TEST_BASIN_2]['saved_state'][
                'state_date'
            ]
            == '2026-03-29'
        )

        # Now Hot-Start across both catchments must succeed
        code, batch_hot = self._post_run_model(
            {
                'catchment_id': TEST_BASIN,
                'catchment_ids': [TEST_BASIN, TEST_BASIN_2],
                'mode': 'hotstart',
            },
        )
        assert code == HTTP_OK, f'Batch hot-start failed: {batch_hot}'
        assert batch_hot['mode'] == 'hotstart'
        for cid in (TEST_BASIN, TEST_BASIN_2):
            cold_q = [
                pt['discharge_cms']
                for pt in batch_cold['results_by_id'][cid]['forecast']
            ]
            hot_q = [
                pt['discharge_cms']
                for pt in batch_hot['results_by_id'][cid]['forecast']
            ]
            np.testing.assert_allclose(cold_q, hot_q, rtol=1e-4, atol=1e-4)

    def test_fetch_realtime_endpoint_calls_multimet_realtime_with_mode(
        self,
    ) -> None:
        """Verify POST /api/forecast/fetch-realtime with HTTP boundary mock."""

        def _fake_cpc_http_download(
            url: str, dest_path: str, **_kwargs: object
        ) -> str:
            del url
            dates = pd.date_range('2026-03-25', '2026-03-30', freq='D')
            precip = np.full((len(dates), 360, 720), 4.2, dtype=np.float32)
            ds = xr.Dataset(
                {'precip': (('time', 'lat', 'lon'), precip)},
                coords={
                    'time': dates,
                    'lat': cpc_utils.EXPECTED_PSL_LATS,
                    'lon': cpc_utils.EXPECTED_PSL_LONS,
                },
            )
            Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
            ds.to_netcdf(dest_path)
            return str(dest_path)

        with (
            mock.patch(
                'openhydronet.multimet.utils.cpc.is_cached_cpc_netcdf_usable',
                return_value=False,
            ),
            mock.patch(
                'openhydronet.multimet.utils.cpc.download_http_file',
                side_effect=_fake_cpc_http_download,
            ) as mock_http_dl,
        ):
            code, fetch_res = self._request(
                'POST',
                '/api/forecast/fetch-realtime',
                {
                    'catchment_id': TEST_BASIN,
                    'catchment_ids': [TEST_BASIN, TEST_BASIN_2],
                    'mode': 'coldstart',
                    'reference_date': '2026-03-30',
                    'products': ['CPC'],
                    'lookback_days': 3,
                    'overwrite': True,
                },
            )
            assert code == HTTP_OK, f'Fetch endpoint failed: {fetch_res}'
            assert fetch_res['status'] == 'success'
            assert fetch_res['fetch_summary']['mode'] == 'coldstart'
            assert fetch_res['fetch_summary']['catchment_ids'] == [
                TEST_BASIN,
                TEST_BASIN_2,
            ]
            assert 'CPC' in fetch_res['fetch_summary']['products_written']
            mock_http_dl.assert_called_once()

    def test_profile_watershed_hydration_across_tabs(self) -> None:
        """Verify all profile basins (delineated + uploaded with id) hydrate."""
        uploaded_feature_only_id = {
            'type': 'Feature',
            'properties': {
                'id': 'us_03338780',
                'source': 'uploaded',
                'AREA': 43.2,
            },
            'geometry': {
                'type': 'Polygon',
                'coordinates': [
                    [
                        [-86.9, 40.3],
                        [-86.8, 40.3],
                        [-86.8, 40.4],
                        [-86.9, 40.4],
                        [-86.9, 40.3],
                    ]
                ],
            },
        }
        self.pm.save_watersheds(
            [
                TEST_WATERSHED_FEATURE,
                TEST_WATERSHED_FEATURE_2,
                uploaded_feature_only_id,
            ],
            username=self.test_user,
        )
        loaded = self.pm.load_watersheds(username=self.test_user)
        assert len(loaded) == 3
        cids = [f['properties'].get('catchment_id') for f in loaded]
        assert cids == [TEST_BASIN, TEST_BASIN_2, 'us_03338780']

        code, ws_resp = self._request(
            'GET', f'/api/watersheds?username={self.test_user}'
        )
        assert code == HTTP_OK
        assert [
            f['properties'].get('catchment_id') for f in ws_resp['features']
        ] == [TEST_BASIN, TEST_BASIN_2, 'us_03338780']

        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')
        assert 'updateWatershedListUI' not in html
        assert 'await fetchCurrentProfile();' in html
        assert (
            "if (typeof renderGeoCatchmentSelector === 'function') "
            'renderGeoCatchmentSelector();' in html
        )
        assert (
            "if (typeof loadPersistedExtractedAttributes === 'function') "
            'await loadPersistedExtractedAttributes();' in html
        )
        assert (
            "if (typeof syncForecastTabBasin === 'function') "
            'syncForecastTabBasin();' in html
        )

    def test_what_if_scenario_precip_and_temp_overrides_and_ui_controls(
        self,
    ) -> None:
        """Verify What-If overrides modify trajectories without saving state."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
        )

        # 1. Run baseline unmodified Cold-Start forecast
        code, base_res = self._post_run_model(
            {'catchment_id': TEST_BASIN, 'mode': 'coldstart'},
        )
        assert code == HTTP_OK, f'Baseline run failed: {base_res}'
        base_q = np.array([pt['discharge_cms'] for pt in base_res['forecast']])

        state_path = realtime_forecast_service.get_state_file_path(
            self.test_user, TEST_BASIN, model_id=SYNTHETIC_USER_MODEL_ID
        )
        mtime_before = state_path.stat().st_mtime_ns

        # 2. Run What-If Scenario #1 with increased precip and temp
        code, whatif_1 = self._post_run_model(
            {
                'catchment_id': TEST_BASIN,
                'mode': 'coldstart',
                'precip_overrides': {
                    '2026-03-30': 75.0,
                    '2026-03-31': 90.0,
                    '__temp_overrides__': {
                        '2026-03-30': 24.5,
                        '2026-03-31': 25.0,
                    },
                    '__is_what_if__': True,
                },
                'temp_overrides': {'2026-03-30': 24.5, '2026-03-31': 25.0},
                'is_what_if': True,
            },
        )
        assert code == HTTP_OK, f'What-If #1 failed: {whatif_1}'
        assert whatif_1.get('is_what_if') is True
        q_whatif_1 = np.array(
            [pt['discharge_cms'] for pt in whatif_1['forecast']]
        )
        assert not np.allclose(base_q, q_whatif_1)
        assert state_path.stat().st_mtime_ns == mtime_before

        # 3. Run What-If Scenario #2 with per-product overrides
        code, whatif_2 = self._post_run_model(
            {
                'catchment_id': TEST_BASIN,
                'mode': 'coldstart',
                'product_overrides': {
                    'HRES': {
                        'precip': {'2026-04-01': 120.0, '2026-04-02': 110.0},
                        'temp': {'2026-04-01': 5.0},
                    },
                },
                'precip_overrides': {
                    '2026-04-01': 120.0,
                    '2026-04-02': 110.0,
                    '__product_overrides__': {
                        'HRES': {
                            'precip': {
                                '2026-04-01': 120.0,
                                '2026-04-02': 110.0,
                            },
                            'temp': {'2026-04-01': 5.0},
                        },
                    },
                    '__is_what_if__': True,
                },
                'is_what_if': True,
            },
        )
        assert code == HTTP_OK, f'What-If #2 failed: {whatif_2}'
        q_whatif_2 = np.array(
            [pt['discharge_cms'] for pt in whatif_2['forecast']]
        )
        assert not np.allclose(base_q, q_whatif_2)
        assert not np.allclose(q_whatif_1, q_whatif_2)

        # 4. Verify frontend HTML/JS structure for What-If controls
        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')
        for token in (
            'FC_NOWCAST_PRECIP_PALETTE',
            'FC_FORECAST_PRECIP_PALETTE',
            'FC_FORECAST_TEMP_PALETTE',
            'getCrossStitchedBarPattern(pal.bg, pal.border)',
            'minBarLength: 7',
            'fcWhatIfDragHandlePlugin',
            'initWhatIfChartDragging',
            'enabled: false',
            'id="fcRunWhatIfBtn"',
            'id="fcResetWhatIfInputsBtn"',
            'id="fcWhatIfScenariosBar"',
            'id="fcWhatIfScenariosList"',
            'fc-whatif-toggle-cb',
            'fc-whatif-delete-btn',
            'hindcast_precip: 1',
            'forecast_precip: 2',
            'hindcast_temp: 3',
            'forecast_temp: 4',
        ):
            assert token in html

    def test_upload_realtime_streamflow_csv_and_return_periods(self) -> None:
        """Verify uploading a streamflow CSV, preserving NaNs, and plotting."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
        )

        # 1. Upload 2-column CSV with valid values, missing, and sentinel -999
        csv_text = (
            'date,discharge_cms\n'
            '2026-03-27,14.2\n'
            '2026-03-28,\n'
            '2026-03-29,-999\n'
            '2026-03-30,28.5\n'
        )
        code, upload_res = self._request(
            'POST',
            '/api/forecast/upload-streamflow',
            {
                'catchment_id': TEST_BASIN,
                'filename': 'gauge_obs.csv',
                'csv_content': csv_text,
            },
        )
        assert code == HTTP_OK, f'CSV upload failed: {upload_res}'
        assert upload_res['status'] == 'success'
        obs_series = upload_res['observed_streamflow']
        assert len(obs_series) == 4
        by_date = {pt['date']: pt['discharge_cms'] for pt in obs_series}
        assert by_date['2026-03-27'] == pytest.approx(14.2)
        assert by_date['2026-03-28'] is None
        assert by_date['2026-03-29'] is None
        assert by_date['2026-03-30'] == pytest.approx(28.5)

        # Verify assimilation/streamflow_realtime.zarr preserves NaNs
        zarr_path = (
            self.profile_dir / 'assimilation' / 'streamflow_realtime.zarr'
        )
        assert zarr_path.exists()
        with xr.open_zarr(zarr_path, consolidated=False) as ds_obs:
            assert TEST_BASIN in ds_obs['basin'].to_numpy()
            q_vals = ds_obs['streamflow'].sel(basin=TEST_BASIN).to_numpy()
            assert np.isnan(q_vals[1])
            assert np.isnan(q_vals[2])
            assert np.isclose(q_vals[0], 14.2)
            assert np.isclose(q_vals[3], 28.5)

        # 2. Verify /api/forecast/status returns observed_streamflow
        code, status_res = self._request(
            'GET', f'/api/forecast/status?catchment_id={TEST_BASIN}'
        )
        assert code == HTTP_OK
        assert status_res['has_observed_streamflow'] is True
        assert len(status_res['observed_streamflow']) == 4
        assert 'return_periods' in status_res

        # 3. Verify running model includes observed_streamflow without nudging
        code, run_res = self._post_run_model(
            {'catchment_id': TEST_BASIN, 'mode': 'coldstart'}
        )
        assert code == HTTP_OK
        assert run_res['has_observed_streamflow'] is True
        assert len(run_res['observed_streamflow']) == 4
        assert 'return_periods' in run_res

        # 4. Clear uploaded CSV and confirm status resets
        code, clear_res = self._request(
            'POST',
            '/api/forecast/clear-streamflow',
            {'catchment_id': TEST_BASIN},
        )
        assert code == HTTP_OK
        assert clear_res['status'] == 'success'
        assert clear_res['observed_streamflow'] == []

        code, status_after = self._request(
            'GET', f'/api/forecast/status?catchment_id={TEST_BASIN}'
        )
        assert code == HTTP_OK
        assert status_after['has_observed_streamflow'] is False
        assert status_after['observed_streamflow'] == []

        # 5. Verify frontend HTML/JS tokens for CSV upload & return periods
        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')
        for token in (
            'id="fcUploadStreamflowCsvBtn"',
            'id="fcStreamflowCsvInput"',
            'id="fcClearStreamflowCsvBtn"',
            'id="fcStreamflowCsvStatus"',
            'OBSERVED STREAMFLOW (CSV)',
            '/api/forecast/upload-streamflow',
            '/api/forecast/clear-streamflow',
            'fcReturnPeriodLinesPlugin',
            'if (t.value > yMax || t.value < yMin) return;',
        ):
            assert token in html

    def test_csv_validation_collision_and_issue_date_regressions(self) -> None:
        """Verify CSV validation, collision-free IDs, and tail fallback."""
        # 1. Invalid CSV payloads must return HTTP 400 with clear errors
        bad_payloads = [
            'col_a,col_b\n2026-03-27,10.0\n',
            'date,discharge_cms\nnot-a-date,10.0\n',
            'date,discharge_cms\n2026-03-27,"12,5"\n',
            'date,discharge_cms\n2026-03-27,10.0\n2026-03-27,15.0\n',
        ]
        for bad_csv in bad_payloads:
            code, err_res = self._request(
                'POST',
                '/api/forecast/upload-streamflow',
                {
                    'catchment_id': TEST_BASIN,
                    'csv_content': bad_csv,
                },
            )
            assert code == HTTP_BAD_REQUEST, f'Expected 400 for {bad_csv!r}'
            assert err_res['status'] == 'error'

        # 2. Multi-basin CSV upload returns observed_by_id for every basin
        multi_csv = (
            'basin,date,streamflow\n'
            f'{TEST_BASIN},2026-03-28,11.0\n'
            f'{TEST_BASIN_2},2026-03-28,22.5\n'
        )
        code, multi_res = self._request(
            'POST',
            '/api/forecast/upload-streamflow',
            {
                'catchment_id': TEST_BASIN,
                'csv_content': multi_csv,
            },
        )
        assert code == HTTP_OK
        assert TEST_BASIN in multi_res['observed_by_id']
        assert TEST_BASIN_2 in multi_res['observed_by_id']
        assert multi_res['observed_by_id'][TEST_BASIN_2][0][
            'discharge_cms'
        ] == pytest.approx(22.5)

        # 3. Disjoint date window on load_realtime_streamflow_series returns []
        disjoint = realtime_forecast_service.load_realtime_streamflow_series(
            self.test_user,
            TEST_BASIN,
            start_date='2025-01-01',
            end_date='2025-01-10',
        )
        assert disjoint == []

        # 4. Basin IDs that sanitize to similar ASCII stems never collide
        realtime_forecast_service.upload_realtime_streamflow_csv(
            self.test_user,
            catchment_id='a.b',
            csv_content='date,q\n2026-03-28,5.0\n',
        )
        realtime_forecast_service.upload_realtime_streamflow_csv(
            self.test_user,
            catchment_id='ab',
            csv_content='date,q\n2026-03-28,99.0\n',
        )
        s_dot = realtime_forecast_service.load_realtime_streamflow_series(
            self.test_user, 'a.b'
        )
        s_plain = realtime_forecast_service.load_realtime_streamflow_series(
            self.test_user, 'ab'
        )
        assert s_dot[0]['discharge_cms'] == pytest.approx(5.0)
        assert s_plain[0]['discharge_cms'] == pytest.approx(99.0)

        # 5. Invalid requested_issue_date returns HTTP 400 / raises ValueError
        code, bad_status = self._request(
            'GET',
            f'/api/forecast/status?catchment_id={TEST_BASIN}&issue_date=bad-date',
        )
        assert code == HTTP_BAD_REQUEST
        assert bad_status['status'] == 'error'
        with pytest.raises(ValueError, match='Invalid issue_date'):
            realtime_forecast_service.get_realtime_status(
                self.test_user,
                TEST_BASIN,
                requested_issue_date='bad-date',
            )

        # 6. 40-date HRES store where the last 14 dates are all-NaN resolves
        # the last valid date (2026-01-20) instead of the final store date
        dates_40 = pd.date_range('2026-01-01', periods=40, freq='D')
        leads = pd.timedelta_range('1D', periods=10, freq='D')
        arr = np.full((1, 40, 10), np.nan, dtype=np.float32)
        arr[:, :20, :] = 3.0
        hres_40_path = self.profile_dir / 'test_hres_40.zarr'
        ds_40 = xr.Dataset(
            data_vars={
                'hres_total_precipitation': (
                    ['basin', 'date', 'lead_time'],
                    arr,
                ),
            },
            coords={
                'basin': [TEST_BASIN],
                'date': dates_40,
                'lead_time': leads,
            },
        )
        ds_40.to_zarr(hres_40_path, mode='w', zarr_format=2, consolidated=True)
        latest_valid = (
            realtime_forecast_service._extract_latest_issue_from_store(  # noqa: SLF001
                hres_40_path,
                TEST_BASIN,
            )
        )
        assert latest_valid is not None
        assert latest_valid.strftime('%Y-%m-%d') == '2026-01-20'

        # 7. Return period normalization handles rp_2, 25yr, nested dicts,
        # and ignores bare integer keys and booleans
        pm = profile_manager.get_profile_manager()
        ws = [
            {
                **TEST_WATERSHED_FEATURE,
                'properties': {
                    **TEST_WATERSHED_FEATURE['properties'],
                    'rp_2': 45.0,
                    '2': 9999.0,
                    'return_period_5': True,
                    'return_periods_cms': {'25yr': 180.5, '10': 95.0},
                },
            }
        ]
        pm.save_watersheds(ws, username=self.test_user)
        rps = realtime_forecast_service.load_basin_return_periods(
            self.test_user, TEST_BASIN
        )
        assert rps['return_period_2'] == pytest.approx(45.0)
        assert rps['return_period_10'] == pytest.approx(95.0)
        assert rps['return_period_25'] == pytest.approx(180.5)
        assert 'return_period_5' not in rps

    def test_realtime_fetch_progress_endpoint_and_ui_indicators(self) -> None:
        """Verify live per-product fetch progress tracking and UI bindings."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
        )
        realtime_forecast_service._init_user_fetch_progress(  # noqa: SLF001
            user_key=self.test_user,
            target_ids=[TEST_BASIN],
            norm_mode='coldstart',
            requested_products=['HRES', 'IMERG', 'CPC'],
            spinup_days=365,
        )
        realtime_forecast_service._handle_fetch_progress_event(  # noqa: SLF001
            self.test_user,
            {
                'event': 'product_start',
                'product': 'HRES',
                'product_index': 0,
                'total_products': 3,
                'start_date': '2025-03-30',
                'end_date': '2026-03-30',
                'window_days': 366,
            },
        )
        # Pre-loop Zarr check via Dask must not jump HRES progress to 99.5%
        realtime_forecast_service._handle_fetch_progress_event(  # noqa: SLF001
            self.test_user,
            {
                'event': 'dask_step',
                'source': 'dask',
                'current': 1,
                'total': 1,
                'unit': 'chunks',
            },
        )
        realtime_forecast_service._handle_fetch_progress_event(  # noqa: SLF001
            self.test_user,
            {
                'event': 'bar_step',
                'source': 'tqdm',
                'current': 14,
                'total': 366,
                'unit': 'init_date',
                'desc': 'HRES OpenData',
                'rate': 0.1,
                'eta_seconds': 3520.0,
                'bar_id': 101,
            },
        )
        code, early_prog = self._request(
            'GET',
            f'/api/forecast/fetch-progress?catchment_id={TEST_BASIN}&username={self.test_user}',
        )
        assert code == HTTP_OK
        assert early_prog['products']['HRES']['current'] == 14
        assert early_prog['products']['HRES']['total'] == 366
        assert early_prog['products']['HRES']['percent'] == pytest.approx(3.8)
        assert early_prog['overall_percent'] == pytest.approx(1.3)

        realtime_forecast_service._handle_fetch_progress_event(  # noqa: SLF001
            self.test_user,
            {
                'event': 'bar_step',
                'source': 'tqdm',
                'current': 183,
                'total': 366,
                'unit': 'init_date',
                'desc': 'HRES OpenData',
                'rate': 4.5,
                'eta_seconds': 40.7,
                'bar_id': 101,
            },
        )

        code, prog_res = self._request(
            'GET',
            f'/api/forecast/fetch-progress?catchment_id={TEST_BASIN}&username={self.test_user}',
        )
        assert code == HTTP_OK
        assert prog_res['active'] is True
        assert prog_res['current_product'] == 'HRES'
        assert prog_res['products']['HRES']['status'] == 'downloading'
        assert prog_res['products']['HRES']['current'] == 183
        assert prog_res['products']['HRES']['total'] == 366
        assert prog_res['products']['HRES']['percent'] == pytest.approx(50.0)
        assert prog_res['products']['IMERG']['status'] == 'queued'
        assert prog_res['products_disk_status']['HRES']['ready_on_disk'] is True

        realtime_forecast_service._handle_fetch_progress_event(  # noqa: SLF001
            self.test_user,
            {
                'event': 'product_complete',
                'product': 'HRES',
                'product_index': 0,
                'total_products': 3,
            },
        )
        realtime_forecast_service._handle_fetch_progress_event(  # noqa: SLF001
            self.test_user,
            {'event': 'complete'},
        )
        code, done_res = self._request(
            'GET',
            f'/api/forecast/fetch-progress?catchment_id={TEST_BASIN}&username={self.test_user}',
        )
        assert code == HTTP_OK
        assert done_res['active'] is False
        assert done_res['status'] == 'completed'
        assert done_res['overall_percent'] == pytest.approx(100.0)

        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')
        for token in (
            'id="fcProdStatusBadge_HRES"',
            'id="fcProdProgressBar_IMERG"',
            'id="fcProdProgressBar_CPC"',
            'id="fcLiveFetchBanner"',
            'renderForecastFetchProgressUI',
            'pollForecastFetchProgressOnce',
            'id="fcRunProgressBox"',
            'id="fcRunOverallBarFill"',
            'id="fcRunBasinsProgressList"',
            'renderForecastRunProgressUI',
            'pollForecastRunProgressOnce',
        ):
            assert token in html

        # Verify per-basin model run progress tracking and endpoint
        realtime_forecast_service._init_user_run_progress(  # noqa: SLF001
            user_key=self.test_user,
            target_ids=[TEST_BASIN, TEST_BASIN_2],
            norm_mode='coldstart',
            model_id=SYNTHETIC_MODEL_ID,
            issue_date_str='2026-03-30',
        )
        realtime_forecast_service._update_user_run_progress_step(  # noqa: SLF001
            self.test_user,
            event='basin_start',
            basin_id=TEST_BASIN,
            basin_index=0,
        )
        code, run_prog = self._request(
            'GET',
            f'/api/forecast/run-progress?catchment_id={TEST_BASIN}&username={self.test_user}',
        )
        assert code == HTTP_OK
        assert run_prog['active'] is True
        assert run_prog['current_basin'] == TEST_BASIN
        assert run_prog['basins'][TEST_BASIN]['status'] == 'running'
        assert run_prog['basins'][TEST_BASIN_2]['status'] == 'queued'

        realtime_forecast_service._update_user_run_progress_step(  # noqa: SLF001
            self.test_user,
            event='basin_complete',
            basin_id=TEST_BASIN,
            basin_index=0,
            basin_elapsed=0.45,
            peak_discharge_cms=42.5,
            peak_date='2026-04-01',
        )
        code, run_prog_mid = self._request(
            'GET',
            f'/api/forecast/run-progress?catchment_id={TEST_BASIN}&username={self.test_user}',
        )
        assert code == HTTP_OK
        assert run_prog_mid['completed_basins_count'] == 1
        assert run_prog_mid['overall_percent'] == pytest.approx(50.0)
        assert run_prog_mid['basins'][TEST_BASIN]['status'] == 'completed'

    def test_data_assimilation_nudging_postprocessing_and_ui_controls(
        self,
    ) -> None:
        """Verify AR(1) nudging post-processing and expandable DA UI."""
        # 1. Direct mathematical verification of AR(1) residual-persistence
        # nudging strictly anchored to pre-issue causal observations:
        # Q_hat_PP(t + k) = max(0, Q_hat_base(t + k) + alpha * rho^k * e_anchor)
        issue_date = '2026-03-30'
        hindcast_tail = [
            {'date': '2026-03-27', 'discharge_cms': 10.0},
            {'date': '2026-03-28', 'discharge_cms': 12.0},
            {'date': '2026-03-29', 'discharge_cms': 15.0},
        ]
        forecast_series = [
            {'date': '2026-03-30', 'lead_day': 1, 'discharge_cms': 20.0},
            {'date': '2026-03-31', 'lead_day': 2, 'discharge_cms': 18.0},
            {'date': '2026-04-01', 'lead_day': 3, 'discharge_cms': 14.0},
        ]
        obs_series = [
            {'date': '2026-03-27', 'discharge_cms': 20.0},  # residual +10.0
            {'date': '2026-03-28', 'discharge_cms': 22.0},  # residual +10.0
            {'date': '2026-03-29', 'discharge_cms': 35.0},  # residual +20.0
        ]

        res = realtime_forecast_service.compute_nudging_postprocessing(
            forecast_series=forecast_series,
            hindcast_series=hindcast_tail,
            observed_series=obs_series,
            issue_date=issue_date,
            rho=0.65,
            alpha=1.0,
            window_days=1,
        )
        assert res['applied'] is True
        assert res['anchor_date'] == '2026-03-29'
        assert res['residual_cms'] == pytest.approx(20.0)
        nudged = {pt['date']: pt for pt in res['nudged_series']}
        # k=0: 15.0 + 1.0 * (0.65^0) * 20.0 = 35.0 (matches gauge when alpha=1)
        assert nudged['2026-03-29']['discharge_cms'] == pytest.approx(35.0)
        # k=1: 20.0 + 1.0 * (0.65^1) * 20.0 = 33.0
        assert nudged['2026-03-30']['discharge_cms'] == pytest.approx(33.0)
        # k=2: 18.0 + 1.0 * (0.65^2) * 20.0 = 18.0 + 8.45 = 26.45
        assert nudged['2026-03-31']['discharge_cms'] == pytest.approx(26.45)

        # Verify window_days=3 averages the 3 pre-issue residuals: 40 / 3
        res_w3 = realtime_forecast_service.compute_nudging_postprocessing(
            forecast_series=forecast_series,
            hindcast_series=hindcast_tail,
            observed_series=obs_series,
            issue_date=issue_date,
            rho=0.5,
            alpha=0.5,
            window_days=3,
        )
        assert res_w3['residual_cms'] == pytest.approx(40.0 / 3.0, abs=1e-2)
        nudged_w3 = {pt['date']: pt for pt in res_w3['nudged_series']}
        assert nudged_w3['2026-03-29']['discharge_cms'] == pytest.approx(
            15.0 + 0.5 * (40.0 / 3.0), abs=1e-2
        )

        # Verify non-negativity clamp when residual is strongly negative
        obs_low = [{'date': '2026-03-29', 'discharge_cms': 0.5}]
        res_clamp = realtime_forecast_service.compute_nudging_postprocessing(
            forecast_series=[
                {'date': '2026-03-30', 'lead_day': 1, 'discharge_cms': 5.0},
            ],
            hindcast_series=[{'date': '2026-03-29', 'discharge_cms': 25.0}],
            observed_series=obs_low,
            issue_date=issue_date,
            rho=0.9,
            alpha=1.0,
            window_days=1,
        )
        nudged_clamp = {pt['date']: pt for pt in res_clamp['nudged_series']}
        assert nudged_clamp['2026-03-30']['discharge_cms'] == 0.0

        # 2. Verify /api/forecast/assimilate HTTP endpoint with uploaded obs
        csv_text = (
            'date,streamflow_cms\n'
            '2026-03-27,25.0\n'
            '2026-03-28,30.0\n'
            '2026-03-29,27.0\n'
        )
        code, up_res = self._request(
            'POST',
            '/api/forecast/upload-streamflow',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'filename': 'gauge_obs.csv',
                'csv_content': csv_text,
            },
        )
        assert code == HTTP_OK
        assert up_res['status'] == 'success'

        code, da_res = self._request(
            'POST',
            '/api/forecast/assimilate',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'method': 'nudging',
                'rho': 0.65,
                'alpha': 1.0,
                'window_days': 1,
                'issue_date': '2026-03-30',
                'forecast_series': forecast_series,
                'hindcast_series': hindcast_tail,
            },
        )
        assert code == HTTP_OK
        assert da_res['status'] == 'success'
        assert da_res['method'] == 'nudging'
        assert da_res['applied'] is True
        assert da_res['anchor_date'] == '2026-03-29'
        assert da_res['residual_cms'] == pytest.approx(12.0, abs=1e-2)
        nudged_api = {pt['date']: pt for pt in da_res['nudged_series']}
        assert nudged_api['2026-03-29']['discharge_cms'] == pytest.approx(
            27.0, abs=1e-2
        )

    def test_variational_data_assimilation_and_ui_tokens(self) -> None:
        """Verify 4D-Var Embedding Data Assimilation and DA UI controls."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        expected_obs_days = 10
        var_csv_lines = [
            'date,streamflow_cms',
            *[
                f'2026-03-{day:02d},{35.0 + (day - 20) * 1.5:.1f}'
                for day in range(20, 20 + expected_obs_days)
            ],
        ]
        code, up_var_res = self._request(
            'POST',
            '/api/forecast/upload-streamflow',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'filename': 'gauge_obs_window.csv',
                'csv_content': '\n'.join(var_csv_lines) + '\n',
            },
        )
        assert code == HTTP_OK
        assert up_var_res['status'] == 'success'

        code, var_res = self._request(
            'POST',
            '/api/forecast/assimilate',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'method': 'variational',
                'issue_date': '2026-03-30',
                'window_days': expected_obs_days,
                'regularization_weight': 0.15,
                'initial_learning_rate': 0.03,
                'epochs': 20,
                'loss': 'MSE',
                'assimilation_components': [
                    'static_embedding',
                    'hindcast_embedding',
                ],
                'model_id': SYNTHETIC_USER_MODEL_ID,
            },
        )
        assert code == HTTP_OK
        assert var_res['status'] == 'success'
        assert var_res['method'] == 'variational'
        assert var_res['applied'] is True
        assert var_res['n_valid_obs'] == expected_obs_days
        assert var_res['prior_window_rmse_cms'] is not None
        assert var_res['assimilated_window_rmse_cms'] is not None
        assert (
            var_res['assimilated_window_rmse_cms']
            < var_res['prior_window_rmse_cms']
        )
        assert var_res['component_shifts']['static_embedding'] > 0.0
        assert var_res['component_shifts']['hindcast_embedding'] > 0.0
        assert len(var_res['forecast']) == SYNTHETIC_LEAD_TIME_DAYS
        assert len(var_res['hindcast_tail']) > 0
        assert len(var_res['nudged_series']) == len(
            var_res['hindcast_tail']
        ) + len(var_res['forecast'])

        # Verify expandable DA menu and interactive visual controls
        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')
        for token in (
            'id="fcDaSection"',
            'id="fcDaToggleHeaderBtn"',
            'id="fcDaCollapsibleBody"',
            'id="fcDaMethodNudgingBtn"',
            'id="fcDaMethodVariationalBtn"',
            'id="fcDaCurveCanvas"',
            'id="fcDaVariationalPanel"',
            'id="fcDaVarCanvas"',
            'fc-da-var-comp-chip',
            'fc-da-var-loss-chip',
            'id="fcDaVarRunBtn"',
            'id="fcDaVarResetBtn"',
            'id="fcDaActiveToggleBtn"',
            'updateDaControlsUI',
            'initDaCurveCanvasDragging',
            'renderDaCurveCanvas',
            'renderDaVariationalCanvas',
            'runVariationalAssimilationForBasin',
            'computeBasinNudgedHydrograph',
            'initHydrographNudgingDrag',
            'NUDGED FORECAST',
            'VARIATIONAL DA (',
            'Start Variational DA',
            'id="fcHydroLegendSubpanel"',
            'renderHydrographLegend',
            'let fcDaAccordionExpanded = true;',
            'userSetEnabled: false',
        ):
            assert token in html
        assert 'let fcDaAccordionExpanded = false;' not in html
        assert '4D-Var' not in html
        assert '4D-VAR' not in html

    def test_daily_forecast_persistence_and_ttl_expiration(self) -> None:
        """Daily forecasts persist across refresh and auto-expire after TTL."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        # 1. Before running the model, cached_forecast is None
        code, st_initial = self._request(
            'GET',
            f'/api/forecast/status?catchment_id={TEST_BASIN}'
            f'&username={self.test_user}&model_id={SYNTHETIC_USER_MODEL_ID}',
        )
        assert code == HTTP_OK
        assert st_initial['cached_forecast'] is None
        assert st_initial['forecast_cache_ttl_seconds'] == 4 * 3600

        # 2. Run Cold-Start daily forecast
        code, run_res = self._request(
            'POST',
            '/api/forecast/run-model',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'mode': 'coldstart',
                'model_id': SYNTHETIC_USER_MODEL_ID,
            },
        )
        assert code == HTTP_OK
        assert run_res['status'] == 'success'
        assert len(run_res['forecast']) == SYNTHETIC_LEAD_TIME_DAYS
        assert len(run_res['hindcast_tail']) > 0

        # 3. Simulate refresh: GET /api/forecast/status returns cached_forecast
        code, st_after = self._request(
            'GET',
            f'/api/forecast/status?catchment_id={TEST_BASIN}'
            f'&username={self.test_user}&model_id={SYNTHETIC_USER_MODEL_ID}',
        )
        assert code == HTTP_OK
        cached = st_after['cached_forecast']
        assert cached is not None
        assert cached['catchment_id'] == TEST_BASIN
        assert len(cached['forecast']) == SYNTHETIC_LEAD_TIME_DAYS
        assert len(cached['hindcast_tail']) == len(run_res['hindcast_tail'])
        assert cached['cached_at_unix'] > 0
        assert cached['expires_at_unix'] > cached['cached_at_unix']
        assert st_after['cached_forecasts_by_id'][TEST_BASIN] is not None

        # 4. Run Hot-Start and verify hindcast_tail from Cold-Start is kept
        code, hot_res = self._request(
            'POST',
            '/api/forecast/run-model',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'mode': 'hotstart',
                'model_id': SYNTHETIC_USER_MODEL_ID,
            },
        )
        assert code == HTTP_OK
        assert hot_res['status'] == 'success'
        code, st_hot = self._request(
            'GET',
            f'/api/forecast/status?catchment_id={TEST_BASIN}'
            f'&username={self.test_user}&model_id={SYNTHETIC_USER_MODEL_ID}',
        )
        assert code == HTTP_OK
        assert st_hot['cached_forecast'] is not None
        assert len(st_hot['cached_forecast']['hindcast_tail']) == len(
            run_res['hindcast_tail']
        )

        # 5. Simulate TTL expiration after 4+ hours: cache file is auto-deleted
        cache_path = realtime_forecast_service.get_daily_forecast_cache_path(
            self.test_user, TEST_BASIN, run_res['model_id']
        )
        assert cache_path.exists()
        raw_cache = json.loads(cache_path.read_text(encoding='utf-8'))
        raw_cache['cached_at_unix'] = time.time() - (4 * 3600 + 60)
        cache_path.write_text(json.dumps(raw_cache), encoding='utf-8')

        expired_load = realtime_forecast_service.load_cached_daily_forecast(
            self.test_user, TEST_BASIN, run_res['model_id']
        )
        assert expired_load is None
        assert not cache_path.exists()

        # 6. Verify frontend localStorage persistence & 4-hour TTL helpers
        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')
        for token in (
            'FC_DAILY_FORECAST_TTL_MS = 4 * 60 * 60 * 1000',
            'savePersistedForecastsToStorage',
            'restorePersistedForecastsFromStorage',
            'pruneExpiredDailyForecasts',
            'cached_forecasts_by_id',
            'let fcDaStateByBasin = {};',
        ):
            assert token in html
        assert 'const fcDaStateByBasin' not in html

    def test_cancel_realtime_fetch_and_tab_activity_spinner_and_drag_markup(
        self,
    ) -> None:
        """Verify cancel-fetch endpoint, tab spinners, and draggable tabs."""
        # 1. POST /api/forecast/cancel-fetch sets cancelled status in progress
        code, cancel_res = self._request(
            'POST',
            '/api/forecast/cancel-fetch',
            {'username': self.test_user},
        )
        assert code == HTTP_OK
        assert cancel_res['status'] == 'cancelled'
        assert cancel_res['progress']['status'] == 'cancelled'

        code_p, prog = self._request(
            'GET',
            f'/api/forecast/fetch-progress?username={self.test_user}',
        )
        assert code_p == HTTP_OK
        assert prog['status'] == 'cancelled'

        # 2. POST /api/jobs/cancel cancels active background jobs
        code_j, jobs_cancel_res = self._request(
            'POST',
            '/api/jobs/cancel',
            {'cancel_all': True},
        )
        assert code_j == HTTP_OK
        assert jobs_cancel_res['status'] == 'cancelled'

        # 3. Verify frontend markup for tab activity spinners, draggable tabs,
        # and Stop Download controls
        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')
        for token in (
            'tab-activity-spinner',
            'data-tab-spinner="tab-weather"',
            'data-tab-spinner="tab-maas"',
            'data-tab-spinner="tab-delineation"',
            'data-tab-spinner="tab-geo-features"',
            'data-tab-spinner="tab-training"',
            'data-tab-spinner="tab-finetuning"',
            'data-tab-spinner="tab-forecasting"',
            'draggable="true"',
            'initDraggableTabBar',
            'syncAllTabActivityIndicators',
            'stopAllActiveDownloads',
            'stopActiveForecastDownload',
            'id="globalStopDownloadsBtn"',
            'id="fcCancelFetchBtn"',
            'id="fcLiveBannerStopBtn"',
            'id="stopHistJobBtn"',
        ):
            assert token in html

    def test_async_polled_fetch_realtime_and_self_healing_zarr_open(
        self,
    ) -> None:
        """Verify async_poll realtime fetch and self-healing Zarr store open."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=TEST_BASIN,
            issue_date_str='2026-03-30',
        )
        cpc_store = (
            self.profile_dir
            / 'realtime'
            / 'dynamics'
            / 'CPC'
            / 'timeseries.zarr'
        )
        with xr.open_zarr(cpc_store, consolidated=False) as ds0:
            orig_basins = [str(b) for b in ds0.coords['basin'].to_numpy()]
        cpc_za = cpc_store / 'cpc_precipitation' / '.zarray'
        za_doc = json.loads(cpc_za.read_text(encoding='utf-8'))
        za_doc['shape'][0] = len(orig_basins) + 2
        cpc_za.write_text(json.dumps(za_doc), encoding='utf-8')
        realtime_forecast_service._ZARR_META_CACHE.clear()  # noqa: SLF001
        realtime_forecast_service._ZARR_WINDOW_CACHE.clear()  # noqa: SLF001

        # Self-healing open via /api/forecast/status repairs mismatched .zarray
        code_st, st_payload = self._request(
            'GET',
            f'/api/forecast/status?catchment_id={TEST_BASIN}&username={self.test_user}',
        )
        assert code_st == HTTP_OK
        assert st_payload['status'] == 'success'
        with xr.open_zarr(cpc_store, consolidated=False) as ds:
            assert [str(b) for b in ds.coords['basin'].to_numpy()] == (
                orig_basins
            )
            assert ds['cpc_precipitation'].shape[0] == len(orig_basins)

        # Verify async_poll=True returns immediately when fetch completes fast
        with mock.patch(
            'frontend.server.fetch_realtime_for_basin',
            return_value={
                'status': 'success',
                'catchment_id': TEST_BASIN,
                'issue_date': '2026-03-30',
            },
        ):
            code_fast, fast_res = self._request(
                'POST',
                '/api/forecast/fetch-realtime',
                {
                    'username': self.test_user,
                    'catchment_id': TEST_BASIN,
                    'mode': 'coldstart',
                    'async_poll': True,
                },
            )
        assert code_fast == HTTP_OK
        assert fast_res['status'] == 'success'

        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')
        for token in (
            'safeParseJsonResponse',
            'waitForBackgroundFetchCompletion',
            'async_poll: true',
        ):
            assert token in html

    def test_iterative_variational_da_continuation_progress_and_inspector(
        self,
    ) -> None:
        """Verify iterative variational DA, continuation, branching, and UI."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        expected_obs_days = 10
        var_csv_lines = [
            'date,streamflow_cms',
            *[
                f'2026-03-{day:02d},{35.0 + (day - 20) * 1.5:.1f}'
                for day in range(20, 20 + expected_obs_days)
            ],
        ]
        code, _ = self._request(
            'POST',
            '/api/forecast/upload-streamflow',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'filename': 'gauge_obs_iter.csv',
                'csv_content': '\n'.join(var_csv_lines) + '\n',
            },
        )
        assert code == HTTP_OK

        # 1. Fresh run for 3 steps (Steps 0..3)
        first_steps = 3
        code, run1 = self._request(
            'POST',
            '/api/forecast/assimilate',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'method': 'variational',
                'issue_date': '2026-03-30',
                'window_days': expected_obs_days,
                'regularization_weight': 0.20,
                'initial_learning_rate': 0.02,
                'epochs': first_steps,
                'reset': True,
                'continue_session': False,
                'model_id': SYNTHETIC_USER_MODEL_ID,
            },
        )
        assert code == HTTP_OK
        assert run1['status'] == 'success'
        assert run1['base_step'] == 0
        assert run1['current_step'] == first_steps
        assert run1['steps_ran'] == first_steps
        assert len(run1['epoch_history']) == first_steps + 1
        assert [h['step'] for h in run1['epoch_history']] == [0, 1, 2, 3]
        assert run1['epoch_history'][0]['reg_loss'] == pytest.approx(0.0)
        assert (
            run1['epoch_history'][3]['window_rmse_cms']
            < run1['epoch_history'][0]['window_rmse_cms']
        )

        # 2. Check GET /api/forecast/assimilate-progress reflects completed run
        code_p, prog = self._request(
            'GET',
            f'/api/forecast/assimilate-progress?catchment_id={TEST_BASIN}&username={self.test_user}',
        )
        assert code_p == HTTP_OK
        assert prog['status'] == 'completed'
        assert prog['current_step'] == first_steps
        assert prog['overall_percent'] == pytest.approx(100.0)

        # 3. Continue session for +2 steps with modified lr & reg weight
        extra_steps = 2
        total_after_continue = first_steps + extra_steps
        code, run2 = self._request(
            'POST',
            '/api/forecast/assimilate',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'method': 'variational',
                'issue_date': '2026-03-30',
                'window_days': expected_obs_days,
                'regularization_weight': 0.10,
                'initial_learning_rate': 0.015,
                'epochs': extra_steps,
                'continue_session': True,
                'reset': False,
                'model_id': SYNTHETIC_USER_MODEL_ID,
            },
        )
        assert code == HTTP_OK
        assert run2['base_step'] == first_steps
        assert run2['current_step'] == total_after_continue
        assert run2['steps_ran'] == extra_steps
        assert [h['step'] for h in run2['epoch_history']] == [
            0,
            1,
            2,
            3,
            4,
            5,
        ]
        assert run2['epoch_history'][4]['learning_rate'] == pytest.approx(0.015)

        # 4. Branch from earlier inspected Step 2 for +2 steps
        branch_from = 2
        branch_end = branch_from + extra_steps
        code, run3 = self._request(
            'POST',
            '/api/forecast/assimilate',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'method': 'variational',
                'issue_date': '2026-03-30',
                'window_days': expected_obs_days,
                'regularization_weight': 0.05,
                'initial_learning_rate': 0.025,
                'epochs': extra_steps,
                'continue_session': True,
                'from_step': branch_from,
                'model_id': SYNTHETIC_USER_MODEL_ID,
            },
        )
        assert code == HTTP_OK
        assert run3['base_step'] == branch_from
        assert run3['current_step'] == branch_end
        assert [h['step'] for h in run3['epoch_history']] == [0, 1, 2, 3, 4]

        # 5. Verify POST /api/forecast/cancel-assimilate endpoint
        code_c, cancel_res = self._request(
            'POST',
            '/api/forecast/cancel-assimilate',
            {'username': self.test_user},
        )
        assert code_c == HTTP_OK
        assert cancel_res['status'] == 'cancelled'

        # 6. Verify frontend tokens for manual & visual iterative 4D-Var UI
        html_path = (
            Path(__file__).resolve().parent.parent / 'static' / 'index.html'
        )
        html = html_path.read_text(encoding='utf-8')
        for token in (
            'id="fcDaVarContinueBtn"',
            'id="fcDaVarProgressBox"',
            'id="fcDaVarProgressBarFill"',
            'id="fcDaVarStopBtn"',
            'id="fcDaVarStepsInput"',
            'id="fcDaVarLrInput"',
            'id="fcDaVarWindowInput"',
            'id="fcDaVarRegInput"',
            'id="fcDaVarInspectorBox"',
            'id="fcDaVarLossCanvas"',
            'id="fcDaVarStepSlider"',
            'id="fcDaVarStepPrevBtn"',
            'id="fcDaVarStepNextBtn"',
            'id="fcDaVarStepReadout"',
            'renderDaVariationalLossChart',
            'selectVariationalInspectedStep',
            'getActiveVariationalStepEntry',
            'stopActiveVariationalAssimilation',
            '/api/forecast/assimilate-progress',
            '/api/forecast/cancel-assimilate',
        ):
            assert token in html

    def test_variational_da_continue_requires_session_and_known_step(
        self,
    ) -> None:
        """Continue/branch never restart silently; early stopping works."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        csv_lines = [
            'date,streamflow_cms',
            *[f'2026-03-{day:02d},{40.0 + day:.1f}' for day in range(20, 30)],
        ]
        code, _ = self._request(
            'POST',
            '/api/forecast/upload-streamflow',
            {
                'username': self.test_user,
                'catchment_id': TEST_BASIN,
                'filename': 'gauge_obs_session.csv',
                'csv_content': '\n'.join(csv_lines) + '\n',
            },
        )
        assert code == HTTP_OK
        base_body = {
            'username': self.test_user,
            'catchment_id': TEST_BASIN,
            'method': 'variational',
            'issue_date': '2026-03-30',
            'window_days': 10,
            'epochs': 2,
            'model_id': SYNTHETIC_USER_MODEL_ID,
        }

        # 1. Continue without any server-side session must fail loudly
        #    instead of silently restarting from Step 0.
        code, res = self._request(
            'POST',
            '/api/forecast/assimilate',
            {**base_body, 'continue_session': True, 'reset': False},
        )
        assert code == HTTP_BAD_REQUEST
        assert 'No Variational DA session' in res['message']

        # 2. A fresh run creates the session (Steps 0..2).
        code, run1 = self._request(
            'POST',
            '/api/forecast/assimilate',
            {**base_body, 'continue_session': False, 'reset': True},
        )
        assert code == HTTP_OK
        assert run1['applied'] is True
        assert run1['current_step'] == 2
        assert run1['stop_reason'] is None

        # 3. Branching from a step that was never run must fail loudly
        #    instead of silently continuing from the latest step.
        code, res = self._request(
            'POST',
            '/api/forecast/assimilate',
            {**base_body, 'continue_session': True, 'from_step': 7},
        )
        assert code == HTTP_BAD_REQUEST
        assert 'Step 7 is not available' in res['message']
        assert 'available steps: 0..2' in res['message']

        # 4. Continuing from the current step still works after the rejected
        #    requests (the session was not corrupted by them).
        code, run2 = self._request(
            'POST',
            '/api/forecast/assimilate',
            {**base_body, 'continue_session': True, 'epochs': 1},
        )
        assert code == HTTP_OK
        assert run2['base_step'] == 2
        assert run2['current_step'] == 3
        assert [h['step'] for h in run2['epoch_history']] == [0, 1, 2, 3]

        # 5. early_stopping_tolerance is honoured: an enormous tolerance means
        #    the prior already satisfies the criterion, so no step is taken
        #    and the run reports why it stopped.
        code, run3 = self._request(
            'POST',
            '/api/forecast/assimilate',
            {
                **base_body,
                'continue_session': False,
                'reset': True,
                'epochs': 3,
                'early_stopping_tolerance': 1.0e6,
            },
        )
        assert code == HTTP_OK
        assert run3['applied'] is True
        assert run3['steps_ran'] == 0
        assert run3['current_step'] == 0
        assert run3['stop_reason'] == 'converged'
        assert [h['step'] for h in run3['epoch_history']] == [0]
        code_p, prog = self._request(
            'GET',
            f'/api/forecast/assimilate-progress?catchment_id={TEST_BASIN}&username={self.test_user}',
        )
        assert code_p == HTTP_OK
        assert prog['status'] == 'completed'
        assert prog['active'] is False
        assert prog['stop_reason'] == 'converged'
        assert 'converged' in prog['message']

    def test_fetch_progress_disk_readiness_flags_stale_zarr_stores(
        self,
    ) -> None:
        """Stale stores are reported, NaT/empty date axes never crash."""
        rt_dyn_dir = self.profile_dir / 'realtime' / 'dynamics'
        rt_dyn_dir.mkdir(parents=True, exist_ok=True)
        newest = pd.Timestamp('2026-03-30')
        day = pd.Timedelta(days=1)
        progress_url = (
            f'/api/forecast/fetch-progress?catchment_id={TEST_BASIN}'
            f'&username={self.test_user}'
        )

        def write_store(
            prod_name: str,
            last_date: pd.Timestamp,
            *,
            with_lead_time: bool = False,
        ) -> None:
            dates = pd.date_range(end=last_date, periods=5, freq='D')
            _write_single_variable_product_store(
                rt_dyn_dir,
                prod_name,
                [TEST_BASIN],
                dates.to_numpy(),
                with_lead_time=with_lead_time,
            )

        # 1. Every store ends on the same date: all ready, none stale. A
        #    nowcast product lagging 3 days (publication latency) is still
        #    current; the reference is the newest store on disk.
        write_store('HRES', newest, with_lead_time=True)
        write_store('CPC', newest)
        write_store('IMERG', newest - 3 * day)
        code, prog = self._request('GET', progress_url)
        assert code == HTTP_OK
        disk = prog['products_disk_status']
        for prod_name in ('HRES', 'CPC', 'IMERG'):
            assert disk[prod_name]['store_exists'] is True
            assert disk[prod_name]['ready_on_disk'] is True
            assert disk[prod_name]['stale_on_disk'] is False
        assert disk['HRES']['last_date'] == '2026-03-30'
        assert disk['IMERG']['last_date'] == '2026-03-27'
        assert set(prog['completed_products']) >= {'HRES', 'CPC', 'IMERG'}

        # 2. A nowcast store more than 5 days behind the newest store and a
        #    forecast store one issue date behind are both stale, not ready.
        write_store('IMERG', newest - 6 * day)
        write_store('HRES', newest - day, with_lead_time=True)
        code, prog = self._request('GET', progress_url)
        assert code == HTTP_OK
        disk = prog['products_disk_status']
        assert disk['CPC']['ready_on_disk'] is True
        assert disk['IMERG']['ready_on_disk'] is False
        assert disk['IMERG']['stale_on_disk'] is True
        assert disk['IMERG']['last_date'] == '2026-03-24'
        assert disk['HRES']['ready_on_disk'] is False
        assert disk['HRES']['stale_on_disk'] is True
        assert disk['HRES']['last_date'] == '2026-03-29'
        assert disk['HRES']['basins_count'] == 1
        assert 'IMERG' not in prog['completed_products']
        assert 'HRES' not in prog['completed_products']

        # 3. A trailing NaT date or an empty date axis must not raise, must
        #    not lose the basin list, and reports an unknown last date.
        nat_dates = np.array(
            ['2026-03-28', '2026-03-29', 'NaT'], dtype='datetime64[ns]'
        )
        _write_single_variable_product_store(
            rt_dyn_dir, 'CPC', [TEST_BASIN], nat_dates
        )
        _write_single_variable_product_store(
            rt_dyn_dir,
            'IMERG',
            [TEST_BASIN],
            np.array([], dtype='datetime64[ns]'),
        )
        code, prog = self._request('GET', progress_url)
        assert code == HTTP_OK
        disk = prog['products_disk_status']
        for prod_name in ('CPC', 'IMERG'):
            assert disk[prod_name]['store_exists'] is True
            assert disk[prod_name]['basins_count'] == 1
            assert disk[prod_name]['last_date'] is None
            assert disk[prod_name]['ready_on_disk'] is False
            assert disk[prod_name]['stale_on_disk'] is False
        # The only dated store left defines the reference, so it is current.
        assert disk['HRES']['ready_on_disk'] is True
        assert disk['HRES']['stale_on_disk'] is False

    def test_thread_safety_model_lock_and_state_restoration(self) -> None:
        """Concurrent inference serializes safely and restores model state."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir,
            basin_id=[TEST_BASIN, TEST_BASIN_2],
            issue_date_str='2026-03-30',
        )
        baseline = realtime_forecast_service.run_forecast_model(
            username=self.test_user,
            catchment_id=TEST_BASIN,
            mode='coldstart',
            requested_issue_date='2026-03-30',
            model_run_dir=self.model_run_dir,
        )
        base_q = [pt['discharge_cms'] for pt in baseline['forecast']]

        def _worker(mode: str) -> list[float]:
            res = realtime_forecast_service.run_forecast_model(
                username=self.test_user,
                catchment_id=TEST_BASIN,
                mode=mode,
                requested_issue_date='2026-03-30',
                model_run_dir=self.model_run_dir,
            )
            return [pt['discharge_cms'] for pt in res['forecast']]

        modes = ['hotstart', 'coldstart', 'hotstart', 'coldstart']
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(_worker, modes))
        for q_vals in outputs:
            np.testing.assert_allclose(q_vals, base_q, rtol=1e-4, atol=1e-4)

        bundle = realtime_forecast_service._load_forecast_model_bundle(  # noqa: SLF001
            run_dir=self.model_run_dir
        )
        model = bundle['model']
        assert model.seq_length == SPINUP_DAYS
        assert '_preloaded_state' not in model.__dict__

        # Simulate exception during Hot-Start forward pass -> state restored
        with (
            mock.patch.object(
                model, 'forward', side_effect=RuntimeError('boom')
            ),
            pytest.raises(RuntimeError, match='boom'),
        ):
            realtime_forecast_service.run_forecast_model(
                username=self.test_user,
                catchment_id=TEST_BASIN,
                mode='hotstart',
                requested_issue_date='2026-03-30',
                model_run_dir=self.model_run_dir,
            )
        assert model.seq_length == SPINUP_DAYS
        assert '_preloaded_state' not in model.__dict__

        # Bounded LRU eviction on per-user progress dicts
        cap = realtime_forecast_service._MAX_USER_STATE_ENTRIES  # noqa: SLF001
        for i in range(cap + 10):
            realtime_forecast_service._init_user_run_progress(  # noqa: SLF001
                user_key=f'lru_user_{i}',
                target_ids=[TEST_BASIN],
                norm_mode='coldstart',
                model_id=SYNTHETIC_USER_MODEL_ID,
                issue_date_str='2026-03-30',
            )
        assert (
            len(realtime_forecast_service._RUN_PROGRESS_BY_USER) <= cap  # noqa: SLF001
        )

    def test_variational_da_nse_and_cmal_losses(self) -> None:
        """Variational DA works with 3D NSE target stds and CMAL head loss."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        obs = [
            {'date': f'2026-03-{day:02d}', 'discharge_cms': 30.0 + day}
            for day in range(20, 30)
        ]

        nse_res = (
            realtime_forecast_service.run_variational_assimilation_for_basin(
                username=self.test_user,
                catchment_id=TEST_BASIN,
                issue_date='2026-03-30',
                window_days=10,
                regularization_weight=0.1,
                initial_learning_rate=0.03,
                epochs=5,
                loss='NSE',
                reset=True,
                observed_series=obs,
                model_run_dir=self.model_run_dir,
            )
        )
        assert nse_res['applied'] is True
        assert nse_res['loss'] == 'NSE'
        assert nse_res['steps_ran'] == 5
        assert (
            nse_res['assimilated_window_rmse_cms']
            < nse_res['prior_window_rmse_cms']
        )

        # Synthetic CMAL model run for CMAL variational DA + quantile output
        with tempfile.TemporaryDirectory(prefix='cmal_da_') as tmp_dir:
            cmal_dir = _write_synthetic_model_run_dir(
                Path(tmp_dir) / 'synthetic-cmal-model',
                head='cmal',
                tester_sample_reduction='median',
            )
            run_var_da = (
                realtime_forecast_service.run_variational_assimilation_for_basin
            )
            cmal_res = run_var_da(
                username=self.test_user,
                catchment_id=TEST_BASIN,
                issue_date='2026-03-30',
                window_days=10,
                regularization_weight=0.1,
                initial_learning_rate=0.02,
                epochs=4,
                loss='CMAL',
                reset=True,
                observed_series=obs,
                model_run_dir=cmal_dir,
            )
            assert cmal_res['applied'] is True
            assert cmal_res['loss'] == 'CMAL'
            assert cmal_res['steps_ran'] == 4
            for pt in cmal_res['forecast']:
                assert (
                    0.0
                    <= pt['q05_cms']
                    <= pt['q25_cms']
                    <= pt['q75_cms']
                    <= pt['q95_cms']
                )
            realtime_forecast_service.evict_forecast_model_cache(cmal_dir)

    def test_data_assimilation_never_leaks_t0_or_future_observations(
        self,
    ) -> None:
        """Neither nudging nor variational DA leaks t0 or post-issue obs."""
        issue_date = '2026-03-30'
        hindcast = [{'date': '2026-03-29', 'discharge_cms': 15.0}]
        forecast = [
            {'date': '2026-03-30', 'discharge_cms': 20.0},
            {'date': '2026-03-31', 'discharge_cms': 22.0},
        ]

        # 1. Nudging with ONLY t0 and t0+1 obs must NOT apply (no fallback)
        future_only_obs = [
            {'date': '2026-03-30', 'discharge_cms': 500.0},
            {'date': '2026-03-31', 'discharge_cms': 900.0},
        ]
        res_future_only = (
            realtime_forecast_service.compute_nudging_postprocessing(
                forecast_series=forecast,
                hindcast_series=hindcast,
                observed_series=future_only_obs,
                issue_date=issue_date,
            )
        )
        assert res_future_only['applied'] is False
        assert res_future_only['anchor_date'] is None

        # 2. Adding future obs alongside pre-issue obs must not alter output
        causal_obs = [{'date': '2026-03-29', 'discharge_cms': 25.0}]
        res_causal = realtime_forecast_service.compute_nudging_postprocessing(
            forecast_series=forecast,
            hindcast_series=hindcast,
            observed_series=causal_obs,
            issue_date=issue_date,
        )
        res_with_future = (
            realtime_forecast_service.compute_nudging_postprocessing(
                forecast_series=forecast,
                hindcast_series=hindcast,
                observed_series=[*causal_obs, *future_only_obs],
                issue_date=issue_date,
            )
        )
        assert res_with_future['anchor_date'] == '2026-03-29'
        assert res_with_future['forecast'] == res_causal['forecast']

        # 3. Variational DA with ONLY t0/post-t0 obs skips (no 1-day shift)
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, issue_date
        )
        var_future_only = (
            realtime_forecast_service.run_variational_assimilation_for_basin(
                username=self.test_user,
                catchment_id=TEST_BASIN,
                issue_date=issue_date,
                epochs=3,
                reset=True,
                observed_series=future_only_obs,
                model_run_dir=self.model_run_dir,
            )
        )
        assert var_future_only['applied'] is False
        assert var_future_only['n_valid_obs'] == 0

        # 4. Adding future obs alongside pre-issue obs does not change DA result
        var_causal = (
            realtime_forecast_service.run_variational_assimilation_for_basin(
                username=self.test_user,
                catchment_id=TEST_BASIN,
                issue_date=issue_date,
                epochs=2,
                reset=True,
                observed_series=causal_obs,
                model_run_dir=self.model_run_dir,
            )
        )
        var_with_future = (
            realtime_forecast_service.run_variational_assimilation_for_basin(
                username=self.test_user,
                catchment_id=TEST_BASIN,
                issue_date=issue_date,
                epochs=2,
                reset=True,
                observed_series=[*causal_obs, *future_only_obs],
                model_run_dir=self.model_run_dir,
            )
        )
        assert var_with_future['forecast'] == var_causal['forecast']

    def test_ensemble_products_mean_selection_and_4d_safety(self) -> None:
        """GEFS/IFS_ENS/AIFS_ENS pick *_mean and skip 4D/stat/dewpoint vars."""
        rt_dyn = self.profile_dir / 'realtime' / 'dynamics'
        t0 = pd.Timestamp('2026-03-30')
        dates = pd.date_range('2026-03-20', '2026-04-02', freq='D')
        leads = pd.to_timedelta(np.arange(1, 8), unit='D')
        members = np.arange(4, dtype=np.int64)

        for prod_dir, prefix in (
            ('NOAA_GEFS', 'gefs'),
            ('ECMWF_IFS_ENS', 'ifs_ens'),
            ('ECMWF_AIFS_ENS', 'aifs_ens'),
        ):
            shape_3d = (1, len(dates), len(leads))
            shape_4d = (1, len(dates), len(leads), len(members))
            ds = xr.Dataset(
                {
                    # Place 4D, std, and dewpoint FIRST to verify filtering
                    f'{prefix}_total_precipitation_ensemble': (
                        ('basin', 'date', 'lead_time', 'ensemble_member'),
                        np.full(shape_4d, 99.0, dtype=np.float32),
                    ),
                    f'{prefix}_total_precipitation_std': (
                        ('basin', 'date', 'lead_time'),
                        np.full(shape_3d, 77.0, dtype=np.float32),
                    ),
                    f'{prefix}_dewpoint_temperature_2m_mean': (
                        ('basin', 'date', 'lead_time'),
                        np.full(shape_3d, -5.0, dtype=np.float32),
                    ),
                    f'{prefix}_total_precipitation_mean': (
                        ('basin', 'date', 'lead_time'),
                        np.full(shape_3d, 11.5, dtype=np.float32),
                    ),
                    f'{prefix}_temperature_2m_mean': (
                        ('basin', 'date', 'lead_time'),
                        np.full(shape_3d, 14.2, dtype=np.float32),
                    ),
                },
                coords={
                    'basin': [TEST_BASIN],
                    'date': dates.to_numpy(),
                    'lead_time': leads.to_numpy(),
                    'ensemble_member': members,
                },
            )
            store = rt_dyn / prod_dir / 'timeseries.zarr'
            store.parent.mkdir(parents=True, exist_ok=True)
            ds.to_zarr(store, mode='w', zarr_format=2, consolidated=True)

            latest = realtime_forecast_service._extract_latest_issue_from_store(  # noqa: SLF001
                store, TEST_BASIN
            )
            assert latest is not None
            assert latest.strftime('%Y-%m-%d') == '2026-04-02'

        # Also write DYNAMICAL_IMERG 2D nowcast store
        dimerg_store = rt_dyn / 'DYNAMICAL_IMERG' / 'timeseries.zarr'
        dimerg_store.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {
                'dynamical_imerg_precipitation': (
                    ('basin', 'date'),
                    np.full((1, len(dates)), 6.25, dtype=np.float32),
                )
            },
            coords={'basin': [TEST_BASIN], 'date': dates.to_numpy()},
        ).to_zarr(dimerg_store, mode='w', zarr_format=2, consolidated=True)

        streams = (
            realtime_forecast_service.extract_multi_stream_precipitation_series(
                self.test_user, TEST_BASIN, t0, lookback_days=5
            )
        )
        for prod_dir, prefix in (
            ('NOAA_GEFS', 'gefs'),
            ('ECMWF_IFS_ENS', 'ifs_ens'),
            ('ECMWF_AIFS_ENS', 'aifs_ens'),
        ):
            fc = streams['forecast_products'][prod_dir]
            assert fc['precip_var'] == f'{prefix}_total_precipitation_mean'
            assert fc['temp_var'] == f'{prefix}_temperature_2m_mean'
            assert fc['series'][0]['precip_mm'] == pytest.approx(11.5)
            assert fc['series'][0]['temperature_c'] == pytest.approx(14.2)
            assert all(
                not v['name'].endswith('_ensemble') for v in fc['variables']
            )
        assert 'DYNAMICAL_IMERG' in streams['nowcast_products']
        assert streams['nowcast_products']['DYNAMICAL_IMERG']['series'][-1][
            'precip_mm'
        ] == pytest.approx(6.25)

    def test_compound_and_aliased_product_tensor_assembly(self) -> None:
        """Compound & aliased store directories populate finite tensors."""
        rt_dyn = self.profile_dir / 'realtime' / 'dynamics'
        t0 = pd.Timestamp('2026-03-30')
        dates = pd.date_range(
            t0 - pd.Timedelta(days=SPINUP_DAYS),
            t0 + pd.Timedelta(days=6),
            freq='D',
        )
        # Deliberately unsorted lead times + non-midnight timestamp at t0
        unsorted_leads = pd.to_timedelta([3, 1, 2, 5, 4, 7, 6], unit='D')
        dates_with_noon = dates + pd.Timedelta(hours=12)

        for prod_dir, var_map in (
            (
                'ECMWF_AIFS',
                {
                    'aifs_total_precipitation': 4.0,
                    'aifs_temperature_2m': 12.0,
                },
            ),
            (
                'NOAA_GFS',
                {
                    'gfs_total_precipitation': 5.0,
                    'gfs_temperature_2m': 11.0,
                },
            ),
            (
                'NOAA_GEFS',
                {
                    'gefs_total_precipitation_mean': 6.0,
                    'gefs_total_precipitation_std': 1.5,
                    'gefs_temperature_2m_mean': 10.0,
                },
            ),
            (
                'ECMWF_IFS_ENS',
                {
                    'ifs_ens_total_precipitation_mean': 7.0,
                    'ifs_ens_dewpoint_temperature_2m_mean': 3.0,
                },
            ),
            (
                'ECMWF_AIFS_ENS',
                {'aifs_ens_total_precipitation_mean': 8.0},
            ),
        ):
            ds = xr.Dataset(
                {
                    v: (
                        ('basin', 'date', 'lead_time'),
                        np.full(
                            (1, len(dates), len(unsorted_leads)),
                            val,
                            dtype=np.float32,
                        ),
                    )
                    for v, val in var_map.items()
                },
                coords={
                    'basin': [TEST_BASIN],
                    'date': dates_with_noon.to_numpy(),
                    'lead_time': unsorted_leads.to_numpy(),
                },
            )
            store = rt_dyn / prod_dir / 'timeseries.zarr'
            store.parent.mkdir(parents=True, exist_ok=True)
            ds.to_zarr(store, mode='w', zarr_format=2, consolidated=True)

        dimerg_store = rt_dyn / 'DYNAMICAL_IMERG' / 'timeseries.zarr'
        dimerg_store.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(
            {
                'dynamical_imerg_precipitation': (
                    ('basin', 'date'),
                    np.full((1, len(dates)), 3.0, dtype=np.float32),
                )
            },
            coords={'basin': [TEST_BASIN], 'date': dates.to_numpy()},
        ).to_zarr(dimerg_store, mode='w', zarr_format=2, consolidated=True)

        hc_inputs = {
            'aifs': ['aifs_total_precipitation', 'aifs_temperature_2m'],
            'gfs': ['gfs_total_precipitation', 'gfs_temperature_2m'],
            'gefs': [
                'gefs_total_precipitation_mean',
                'gefs_total_precipitation_std',
                'gefs_temperature_2m_mean',
            ],
            'ifs_ens': [
                'ifs_ens_total_precipitation_mean',
                'ifs_ens_dewpoint_temperature_2m_mean',
            ],
            'aifs_ens': ['aifs_ens_total_precipitation_mean'],
            'dynamical_imerg': ['dynamical_imerg_precipitation'],
        }
        fc_inputs = {
            k: v for k, v in hc_inputs.items() if k != 'dynamical_imerg'
        }

        with tempfile.TemporaryDirectory(prefix='compound_prods_') as tmp_dir:
            comp_dir = _write_synthetic_model_run_dir(
                Path(tmp_dir) / 'compound-model',
                hindcast_inputs=hc_inputs,
                forecast_inputs=fc_inputs,
            )
            bundle = realtime_forecast_service._load_forecast_model_bundle(  # noqa: SLF001
                run_dir=comp_dir
            )
            overrides = realtime_forecast_service._unpack_override_payloads(  # noqa: SLF001
                precip_overrides={'2026-03-30': 50.0},
                temp_overrides={'2026-03-30': 25.0},
                product_overrides={
                    'NOAA_GEFS': {'precip': {'2026-03-31': 80.0}}
                },
            )
            model_in, _, _, _ = (
                realtime_forecast_service._assemble_inference_tensors(  # noqa: SLF001
                    self.test_user, TEST_BASIN, t0, bundle, overrides
                )
            )
            # Every aliased/compound forecast tensor must be finite (not NaN)
            for feat, tensor in model_in['x_d_forecast'].items():
                assert torch.isfinite(tensor).all(), f'All-NaN/NaN for {feat}'
            # Hindcast-only dynamical_imerg must be finite on hindcast window
            dimerg_t = model_in['x_d_hindcast']['dynamical_imerg_precipitation']
            assert torch.isfinite(dimerg_t[:, :SPINUP_DAYS, :]).all()
            # Dewpoint and _std must NOT be mutated by What-If overrides
            no_ov = realtime_forecast_service.OverrideConfig()
            base_in, _, _, _ = (
                realtime_forecast_service._assemble_inference_tensors(  # noqa: SLF001
                    self.test_user, TEST_BASIN, t0, bundle, no_ov
                )
            )
            torch.testing.assert_close(
                model_in['x_d_forecast'][
                    'ifs_ens_dewpoint_temperature_2m_mean'
                ],
                base_in['x_d_forecast']['ifs_ens_dewpoint_temperature_2m_mean'],
            )
            torch.testing.assert_close(
                model_in['x_d_forecast']['gefs_total_precipitation_std'],
                base_in['x_d_forecast']['gefs_total_precipitation_std'],
            )
            # GEFS precip mean MUST reflect NOAA_GEFS alias override on day 2
            assert not torch.allclose(
                model_in['x_d_forecast']['gefs_total_precipitation_mean'][
                    :, SPINUP_DAYS + 1, :
                ],
                base_in['x_d_forecast']['gefs_total_precipitation_mean'][
                    :, SPINUP_DAYS + 1, :
                ],
            )
            realtime_forecast_service.evict_forecast_model_cache(comp_dir)

    def test_da_does_not_truncate_long_uploaded_streamflow_csv(
        self,
    ) -> None:
        """DA loads >90-row CSVs without truncating pre-issue observations."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        # Upload 150 daily rows: 30 before issue_date and 120 after issue_date.
        # Last 90 rows are all post-issue; DA must still find pre-issue obs.
        dates = pd.date_range('2026-03-01', periods=150, freq='D')
        lines = ['date,streamflow'] + [
            f'{d.strftime("%Y-%m-%d")},{25.0 + (i % 10):.1f}'
            for i, d in enumerate(dates)
        ]
        realtime_forecast_service.upload_realtime_streamflow_csv(
            self.test_user,
            TEST_BASIN,
            '\n'.join(lines) + '\n',
        )

        hc = [{'date': '2026-03-29', 'discharge_cms': 12.0}]
        fc = [{'date': '2026-03-30', 'discharge_cms': 15.0}]
        nudge_res = realtime_forecast_service.run_data_assimilation_for_basin(
            username=self.test_user,
            catchment_id=TEST_BASIN,
            method='nudging',
            issue_date='2026-03-30',
            forecast_series=fc,
            hindcast_series=hc,
        )
        assert nudge_res['applied'] is True
        assert nudge_res['anchor_date'] == '2026-03-29'

        var_res = (
            realtime_forecast_service.run_variational_assimilation_for_basin(
                username=self.test_user,
                catchment_id=TEST_BASIN,
                issue_date='2026-03-30',
                window_days=10,
                epochs=2,
                reset=True,
                model_run_dir=self.model_run_dir,
            )
        )
        assert var_res['applied'] is True
        assert var_res['n_valid_obs'] == 10
        assert var_res['anchor_date'] == '2026-03-29'

    def test_security_checkpoints_and_edge_cases(
        self,
    ) -> None:
        """Verify path traversal, unknown model, checkpoints, and hardening."""
        # 1. Path traversal & unknown model_id never fall back to default model
        with pytest.raises(ValueError, match='Invalid model_id'):
            realtime_forecast_service.resolve_forecast_model_run_dir(
                '../escape'
            )
        with pytest.raises(
            FileNotFoundError, match='Unknown forecast model_id'
        ):
            realtime_forecast_service.resolve_forecast_model_run_dir(
                'nonexistent-model-xyz'
            )

        # 2. No phantom 'training' models; metadata tables are immutable
        catalog = realtime_forecast_service.list_forecast_models(self.test_user)
        assert all(m['status'] == 'ready' for m in catalog)
        assert all('no-graphcast' not in m['id'] for m in catalog)
        pretrained = next(
            (m for m in catalog if m['id'] == PRETRAINED_MODEL_ID), None
        )
        assert pretrained is not None
        assert pretrained['label'] == (
            'FloodHub Settings (Pretrained · 110 Epochs)'
        )
        assert pretrained['short_label'] == 'Pretrained · 110 Epochs'
        with pytest.raises(TypeError):
            realtime_forecast_service.FORECAST_PRODUCTS_METADATA['X'] = {}  # type: ignore[index]
        with pytest.raises(TypeError):
            realtime_forecast_service.NOWCAST_PRODUCTS_METADATA['X'] = {}  # type: ignore[index]

        # Directory literally named models/user_foo resolves cleanly
        literal_user_dir = self.pm.get_models_dir(self.test_user) / 'user_foo'
        shutil.copytree(self.model_run_dir, literal_user_dir)
        resolved_literal = (
            realtime_forecast_service.resolve_forecast_model_run_dir(
                'user_foo', username=self.test_user
            )
        )
        assert resolved_literal == literal_user_dir.resolve()
        updated_catalog = realtime_forecast_service.list_forecast_models(
            self.test_user
        )
        assert any(m['id'] == 'user_foo' for m in updated_catalog)

        # 3. Numeric checkpoint sort: model_epoch1000.pt > model_epoch999.pt
        with tempfile.TemporaryDirectory(prefix='ckpt_num_') as tmp_dir:
            num_dir = _write_synthetic_model_run_dir(
                Path(tmp_dir) / 'numeric-ckpt-model'
            )
            src_ckpt = num_dir / 'model_epoch001.pt'
            shutil.copy2(src_ckpt, num_dir / 'model_epoch999.pt')
            shutil.copy2(src_ckpt, num_dir / 'model_epoch1000.pt')
            src_ckpt.unlink()
            bundle = realtime_forecast_service._load_forecast_model_bundle(  # noqa: SLF001
                run_dir=num_dir
            )
            assert Path(bundle['checkpoint_path']).name == 'model_epoch1000.pt'
            realtime_forecast_service.evict_forecast_model_cache(num_dir)

        # 4. Custom model_run_dir derives effective_model_id from dir name
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        custom_res = realtime_forecast_service.run_forecast_model(
            username=self.test_user,
            catchment_id=TEST_BASIN,
            mode='coldstart',
            requested_issue_date='2026-03-30',
            model_run_dir=self.model_run_dir,
        )
        assert custom_res['model_id'] == self.model_run_dir.name

    def test_hardening_corrupt_files_nudging_zero_cache_and_csv_caps(
        self,
    ) -> None:
        """Verify corrupt file resilience, zero-base nudging, and CSV caps."""
        # 1. Corrupt saved state & corrupt return_periods.json fail gracefully
        bad_state = realtime_forecast_service.get_state_file_path(
            self.test_user, TEST_BASIN, model_id='corrupt_model'
        )
        bad_state.parent.mkdir(parents=True, exist_ok=True)
        bad_state.write_bytes(b'not-a-valid-npz-archive')
        inspected = realtime_forecast_service.inspect_saved_state(
            self.test_user, TEST_BASIN, model_id='corrupt_model'
        )
        assert inspected['exists'] is False

        rp_path = self.pm.get_return_periods_path(self.test_user)
        rp_path.parent.mkdir(parents=True, exist_ok=True)
        rp_path.write_text('{invalid json', encoding='utf-8')
        assert (
            realtime_forecast_service.load_basin_return_periods(
                self.test_user, TEST_BASIN
            )
            == {}
        )

        # 6. Nudging mm/day conversion when base_q == 0.0 & non-finite guard
        nudge_zero = realtime_forecast_service.compute_nudging_postprocessing(
            forecast_series=[
                {
                    'date': '2026-03-30',
                    'discharge_cms': 0.0,
                    'discharge_mm_day': 0.0,
                }
            ],
            hindcast_series=[
                {
                    'date': '2026-03-29',
                    'discharge_cms': 10.0,
                    'discharge_mm_day': 2.0,
                }
            ],
            observed_series=[{'date': '2026-03-29', 'discharge_cms': 20.0}],
            issue_date='2026-03-30',
            rho=0.5,
            alpha=1.0,
        )
        assert nudge_zero['forecast'][0]['discharge_cms'] == pytest.approx(5.0)
        assert nudge_zero['forecast'][0]['discharge_mm_day'] == pytest.approx(
            1.0
        )
        with pytest.raises(ValueError, match='finite number'):
            realtime_forecast_service.compute_nudging_postprocessing(
                forecast_series=[], rho=float('nan')
            )

        # 7. save_cached_daily_forecast does not copy hindcast_tail across dates
        realtime_forecast_service.save_cached_daily_forecast(
            self.test_user,
            TEST_BASIN,
            {
                'issue_date': '2026-03-29',
                'hindcast_tail': [{'date': '2026-03-28', 'discharge_cms': 5.0}],
                'forecast': [],
            },
            model_id='cache_gate_model',
        )
        saved_next = realtime_forecast_service.save_cached_daily_forecast(
            self.test_user,
            TEST_BASIN,
            {
                'issue_date': '2026-03-30',
                'hindcast_tail': [],
                'forecast': [],
            },
            model_id='cache_gate_model',
        )
        assert saved_next['hindcast_tail'] == []

        # 8. CSV DoS cap rejects >100-year date span
        span_csv = 'date,streamflow\n1900-01-01,10.0\n2026-01-01,12.0\n'
        span_err = realtime_forecast_service.validate_streamflow_csv_request(
            span_csv, TEST_BASIN
        )
        assert span_err is not None
        assert '100 years' in span_err

        # 9. Refcounted tqdm hook restores tqdm.tqdm cleanly on exit
        orig_tqdm = tqdm_mod.tqdm
        with realtime_forecast_service._tqdm_progress_hook():  # noqa: SLF001
            assert (
                tqdm_mod.tqdm is realtime_forecast_service._TrackedTqdm  # noqa: SLF001
            )
        assert tqdm_mod.tqdm is orig_tqdm

        # 10. CSV column count cap & bounded column preview in error messages
        too_many_cols = ','.join(f'col_{i}' for i in range(65))
        wide_csv = f'{too_many_cols}\n' + ','.join(['1'] * 65) + '\n'
        wide_err = realtime_forecast_service.validate_streamflow_csv_request(
            wide_csv, TEST_BASIN
        )
        assert wide_err is not None
        assert '64 columns' in wide_err

        long_col = 'x' * 200
        bad_cols = ','.join([long_col, *(f'extra_{i}' for i in range(20))])
        bad_hdr_csv = f'{bad_cols}\n' + ','.join(['1'] * 21) + '\n'
        hdr_err = realtime_forecast_service.validate_streamflow_csv_request(
            bad_hdr_csv, TEST_BASIN
        )
        assert hdr_err is not None
        assert long_col not in hdr_err
        assert '+9 more' in hdr_err

        # 11. Excluded ensemble summary suffixes (_p50, _min_mean, _max_mean)
        # are skipped by fallback variable selection and What-If overrides
        picked_temp = realtime_forecast_service._pick_fallback_var(  # noqa: SLF001
            [
                'gefs_temperature_2m_p50',
                'gefs_temperature_2m_min_mean',
                'gefs_temperature_2m_max_mean',
                'gefs_temperature_2m_mean',
            ],
            kind='temp',
        )
        assert picked_temp == 'gefs_temperature_2m_mean'
        for excluded_feat in (
            'gefs_total_precipitation_p50',
            'gefs_temperature_2m_min_mean',
            'gefs_temperature_2m_max_mean',
        ):
            assert (
                realtime_forecast_service._classify_override_var_kind(  # noqa: SLF001
                    excluded_feat
                )
                is None
            )

    def test_symlink_inside_user_models_dir_rejected(self) -> None:
        """Symlinks in user models dir or leaf config/checkpoint are denied."""
        sym_path = self.pm.get_models_dir(self.test_user) / 'evil_link'
        make_symlink(sym_path, self.model_run_dir)
        with pytest.raises(ValueError, match='symlink'):
            realtime_forecast_service.resolve_forecast_model_run_dir(
                'user_evil_link', username=self.test_user
            )

        with tempfile.TemporaryDirectory(prefix='leaf_sym_') as tmp_dir:
            tmp_root = Path(tmp_dir)
            cfg_sym_dir = tmp_root / 'cfg_sym_model'
            shutil.copytree(self.model_run_dir, cfg_sym_dir)
            (cfg_sym_dir / 'config.yml').unlink()
            make_symlink(
                cfg_sym_dir / 'config.yml', self.model_run_dir / 'config.yml'
            )
            with pytest.raises(ValueError, match='symlink'):
                realtime_forecast_service._load_forecast_model_bundle(  # noqa: SLF001
                    run_dir=cfg_sym_dir
                )

            ckpt_sym_dir = tmp_root / 'ckpt_sym_model'
            shutil.copytree(self.model_run_dir, ckpt_sym_dir)
            (ckpt_sym_dir / 'model_epoch001.pt').unlink()
            make_symlink(
                ckpt_sym_dir / 'model_epoch001.pt',
                self.model_run_dir / 'model_epoch001.pt',
            )
            with pytest.raises(ValueError, match='symlink'):
                realtime_forecast_service._load_forecast_model_bundle(  # noqa: SLF001
                    run_dir=ckpt_sym_dir
                )

    def test_variational_da_continue_static_only_preserves_progress(
        self,
    ) -> None:
        """Continuing a static_embedding run does not jump back to Step 0."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        obs_series = [
            {'date': f'2026-03-{day:02d}', 'discharge_cms': 45.0 + (day - 20)}
            for day in range(20, 30)
        ]

        run1 = realtime_forecast_service.run_variational_assimilation_for_basin(
            username=self.test_user,
            catchment_id=TEST_BASIN,
            issue_date='2026-03-30',
            window_days=10,
            regularization_weight=0.0,
            initial_learning_rate=0.05,
            epochs=8,
            loss='MSE',
            assimilation_components=['static_embedding'],
            continue_session=False,
            reset=True,
            observed_series=obs_series,
            model_run_dir=self.model_run_dir,
        )
        step0 = run1['epoch_history'][0]
        step8 = run1['epoch_history'][-1]
        assert step8['total_loss'] < step0['total_loss']
        assert step8['window_rmse_cms'] < step0['window_rmse_cms']

        run2 = realtime_forecast_service.run_variational_assimilation_for_basin(
            username=self.test_user,
            catchment_id=TEST_BASIN,
            issue_date='2026-03-30',
            window_days=10,
            regularization_weight=0.0,
            initial_learning_rate=1e-5,
            epochs=2,
            loss='MSE',
            assimilation_components=['static_embedding'],
            continue_session=True,
            reset=False,
            observed_series=obs_series,
            model_run_dir=self.model_run_dir,
        )
        step9 = run2['epoch_history'][9]
        step10 = run2['epoch_history'][10]
        # Tiny lr continuation must not jump backward toward Step 0
        assert step9['total_loss'] <= step8['total_loss'] + 1e-4
        assert step10['total_loss'] <= step8['total_loss'] + 1e-4
        assert step9['window_rmse_cms'] <= step8['window_rmse_cms'] + 0.05
        assert step10['window_rmse_cms'] <= step8['window_rmse_cms'] + 0.05

        # Switching to a dynamic component on continue also starts smoothly
        run3 = realtime_forecast_service.run_variational_assimilation_for_basin(
            username=self.test_user,
            catchment_id=TEST_BASIN,
            issue_date='2026-03-30',
            window_days=10,
            regularization_weight=0.0,
            initial_learning_rate=1e-5,
            epochs=1,
            loss='MSE',
            assimilation_components=['hindcast_embedding'],
            continue_session=True,
            reset=False,
            observed_series=obs_series,
            model_run_dir=self.model_run_dir,
        )
        step11 = run3['epoch_history'][-1]
        assert step11['total_loss'] <= step10['total_loss'] + 1e-4
        assert step11['window_rmse_cms'] <= step10['window_rmse_cms'] + 0.05

    def test_nudging_causal_filter_timestamped_latest_and_none_issue_dates(
        self,
    ) -> None:
        """Timestamped ISO, 'latest', and None issue dates never leak t0."""
        hindcast = [{'date': '2026-03-29', 'discharge_cms': 15.0}]
        forecast = [
            {'date': '2026-03-30', 'discharge_cms': 20.0},
            {'date': '2026-03-31', 'discharge_cms': 22.0},
        ]
        causal_obs = [{'date': '2026-03-29', 'discharge_cms': 25.0}]
        future_only_obs = [
            {'date': '2026-03-30T00:00:00Z', 'discharge_cms': 500.0},
            {'date': '2026-03-31', 'discharge_cms': 900.0},
        ]

        baseline_causal = (
            realtime_forecast_service.compute_nudging_postprocessing(
                forecast_series=forecast,
                hindcast_series=hindcast,
                observed_series=causal_obs,
                issue_date='2026-03-30',
            )
        )

        for req_issue in ('2026-03-30T00:00:00Z', 'latest', None):
            direct_future = (
                realtime_forecast_service.compute_nudging_postprocessing(
                    forecast_series=forecast,
                    hindcast_series=hindcast,
                    observed_series=future_only_obs,
                    issue_date=req_issue,
                )
            )
            assert direct_future['applied'] is False
            assert direct_future['anchor_date'] is None

            direct_mixed = (
                realtime_forecast_service.compute_nudging_postprocessing(
                    forecast_series=forecast,
                    hindcast_series=hindcast,
                    observed_series=[*causal_obs, *future_only_obs],
                    issue_date=req_issue,
                )
            )
            assert direct_mixed['anchor_date'] == '2026-03-29'
            assert direct_mixed['forecast'] == baseline_causal['forecast']

            api_future = (
                realtime_forecast_service.run_data_assimilation_for_basin(
                    username=self.test_user,
                    catchment_id=TEST_BASIN,
                    method='nudging',
                    issue_date=req_issue,
                    forecast_series=forecast,
                    hindcast_series=hindcast,
                    observed_series=future_only_obs,
                )
            )
            assert api_future['applied'] is False
            assert api_future['anchor_date'] is None
            assert api_future['issue_date'] == '2026-03-30'

            # Unsorted forecast_series must still infer the earliest date (t0).
            api_unsorted = (
                realtime_forecast_service.run_data_assimilation_for_basin(
                    username=self.test_user,
                    catchment_id=TEST_BASIN,
                    method='nudging',
                    issue_date=req_issue,
                    forecast_series=list(reversed(forecast)),
                    hindcast_series=hindcast,
                    observed_series=future_only_obs,
                )
            )
            assert api_unsorted['applied'] is False
            assert api_unsorted['anchor_date'] is None
            assert api_unsorted['issue_date'] == '2026-03-30'

            api_mixed = (
                realtime_forecast_service.run_data_assimilation_for_basin(
                    username=self.test_user,
                    catchment_id=TEST_BASIN,
                    method='nudging',
                    issue_date=req_issue,
                    forecast_series=forecast,
                    hindcast_series=hindcast,
                    observed_series=[*causal_obs, *future_only_obs],
                )
            )
            assert api_mixed['anchor_date'] == '2026-03-29'
            assert api_mixed['issue_date'] == '2026-03-30'
            assert api_mixed['forecast'] == baseline_causal['forecast']

        # Also verify resolving 'latest' / None without supplied forecast_series
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        for req_issue in ('latest', None):
            store_future = (
                realtime_forecast_service.run_data_assimilation_for_basin(
                    username=self.test_user,
                    catchment_id=TEST_BASIN,
                    method='nudging',
                    issue_date=req_issue,
                    observed_series=future_only_obs,
                    model_run_dir=self.model_run_dir,
                )
            )
            assert store_future['applied'] is False
            assert store_future['anchor_date'] is None
            assert store_future['issue_date'] == '2026-03-30'

    def test_aifs_ens_not_shadowed_and_realtime_store_precedence(self) -> None:
        """aifs_ens list features resolve cleanly and realtime beats stale."""
        t0 = pd.Timestamp('2026-03-30')
        dates = pd.date_range(
            t0 - pd.Timedelta(days=SPINUP_DAYS),
            t0 + pd.Timedelta(days=6),
            freq='D',
        )
        leads = pd.to_timedelta(np.arange(1, 8), unit='D')

        def _write_fc_store(
            store_path: Path, var_vals: dict[str, float]
        ) -> None:
            ds = xr.Dataset(
                {
                    v: (
                        ('basin', 'date', 'lead_time'),
                        np.full(
                            (1, len(dates), len(leads)),
                            val,
                            dtype=np.float32,
                        ),
                    )
                    for v, val in var_vals.items()
                },
                coords={
                    'basin': [TEST_BASIN],
                    'date': dates.to_numpy(),
                    'lead_time': leads.to_numpy(),
                },
            )
            store_path.parent.mkdir(parents=True, exist_ok=True)
            ds.to_zarr(store_path, mode='w', zarr_format=2, consolidated=True)

        rt_dyn = self.profile_dir / 'realtime' / 'dynamics'
        hist_dyn = self.profile_dir / 'dynamics'

        # Fresh realtime stores under short names (AIFS, GFS) + AIFS_ENS
        _write_fc_store(
            rt_dyn / 'AIFS' / 'timeseries.zarr',
            {'aifs_total_precipitation': 10.0},
        )
        _write_fc_store(
            rt_dyn / 'AIFS_ENS' / 'timeseries.zarr',
            {'aifs_ens_total_precipitation_mean': 25.0},
        )
        _write_fc_store(
            rt_dyn / 'GFS' / 'timeseries.zarr',
            {'gfs_total_precipitation': 14.0},
        )
        # Stale historical stores under aliased names (ECMWF_AIFS, NOAA_GFS)
        _write_fc_store(
            hist_dyn / 'ECMWF_AIFS' / 'timeseries.zarr',
            {'aifs_total_precipitation': 999.0},
        )
        _write_fc_store(
            hist_dyn / 'NOAA_GFS' / 'timeseries.zarr',
            {'gfs_total_precipitation': 888.0},
        )

        # List-form config causes group_features_list to group aifs_ens_* under
        # 'aifs'; longest-prefix resolution must still read from AIFS_ENS.
        list_feats = [
            'aifs_total_precipitation',
            'aifs_ens_total_precipitation_mean',
            'gfs_total_precipitation',
        ]
        with tempfile.TemporaryDirectory(prefix='aifs_prec_') as tmp_dir:
            run_dir = _write_synthetic_model_run_dir(
                Path(tmp_dir) / 'aifs-prec-model',
                hindcast_inputs={
                    'aifs': ['aifs_total_precipitation'],
                    'aifs_ens': ['aifs_ens_total_precipitation_mean'],
                    'gfs': ['gfs_total_precipitation'],
                },
                forecast_inputs={
                    'aifs': ['aifs_total_precipitation'],
                    'aifs_ens': ['aifs_ens_total_precipitation_mean'],
                    'gfs': ['gfs_total_precipitation'],
                },
            )
            bundle = realtime_forecast_service._load_forecast_model_bundle(  # noqa: SLF001
                run_dir=run_dir
            )
            # Force list-form inputs on cfg so group_features_list puts
            # aifs_ens_total_precipitation_mean inside group 'aifs'
            bundle['cfg'].update_config(
                {
                    'hindcast_inputs': list_feats,
                    'forecast_inputs': list_feats,
                }
            )
            no_ov = realtime_forecast_service.OverrideConfig()
            model_in, _, _, _ = (
                realtime_forecast_service._assemble_inference_tensors(  # noqa: SLF001
                    self.test_user, TEST_BASIN, t0, bundle, no_ov
                )
            )
            scaler_ds = bundle['scaler'].scaler
            for feat, expected_val in (
                ('aifs_total_precipitation', 10.0),
                ('aifs_ens_total_precipitation_mean', 25.0),
                ('gfs_total_precipitation', 14.0),
            ):
                t = model_in['x_d_forecast'][feat]
                assert torch.isfinite(t).all(), f'Non-finite tensor for {feat}'
                center = float(
                    scaler_ds[feat].sel(parameter='center').to_numpy()
                )
                scale = float(scaler_ds[feat].sel(parameter='scale').to_numpy())
                unscaled = float(t[0, SPINUP_DAYS, 0].item()) * scale + center
                assert unscaled == pytest.approx(expected_val, abs=1e-3)
            realtime_forecast_service.evict_forecast_model_cache(run_dir)

    def test_p1_symlink_unlink_and_corrupt_saved_state_date(self) -> None:
        """Symlinks are never unlinked and corrupt state dates fail cleanly."""
        with tempfile.TemporaryDirectory(prefix='p1_sym_') as tmp_dir:
            tmp_root = Path(tmp_dir)
            victim_csv = tmp_root / 'victim.csv'
            victim_csv.write_text(
                'date,streamflow\n2026-03-29,5.0\n', encoding='utf-8'
            )
            sym_csv = realtime_forecast_service.get_assimilation_csv_path(
                self.test_user, 'sym_basin'
            )
            make_symlink(sym_csv, victim_csv)
            with pytest.raises(ValueError, match='symlink'):
                realtime_forecast_service.clear_realtime_streamflow_csv(
                    self.test_user, 'sym_basin'
                )
            assert victim_csv.exists()
            sym_csv.unlink()

            victim_json = tmp_root / 'victim_cache.json'
            victim_json.write_text(
                json.dumps({'cached_at_unix': 0, 'forecast': []}),
                encoding='utf-8',
            )
            sym_cache = realtime_forecast_service.get_daily_forecast_cache_path(
                self.test_user, 'sym_cache_basin'
            )
            make_symlink(sym_cache, victim_json)
            assert (
                realtime_forecast_service.load_cached_daily_forecast(
                    self.test_user, 'sym_cache_basin', ttl_seconds=60.0
                )
                is None
            )
            assert victim_json.exists()
            sym_cache.unlink()

        bad_path = realtime_forecast_service.get_state_file_path(
            self.test_user, TEST_BASIN, model_id=SYNTHETIC_USER_MODEL_ID
        )
        bad_path.parent.mkdir(parents=True, exist_ok=True)
        zeros = np.zeros((1, 1, SYNTHETIC_HIDDEN_SIZE), dtype=np.float32)
        np.savez(
            bad_path,
            h_hindcast=zeros,
            c_hindcast=zeros,
            h_forecast=zeros,
            c_forecast=zeros,
            date=np.array('not-a-date', dtype='U10'),
        )
        status = realtime_forecast_service.get_realtime_status(
            self.test_user,
            TEST_BASIN,
            requested_issue_date='2026-03-30',
            model_id=SYNTHETIC_USER_MODEL_ID,
        )
        assert status['can_run_hotstart'] is False
        assert status['can_fetch_hotstart'] is False
        assert (
            realtime_forecast_service._is_state_date_valid_for_hotstart(  # noqa: SLF001
                'not-a-date', pd.Timestamp('2026-03-29')
            )
            is False
        )
        bundle = realtime_forecast_service._load_forecast_model_bundle(  # noqa: SLF001
            run_dir=self.model_run_dir
        )
        with pytest.raises(ValueError, match='invalid or missing state date'):
            realtime_forecast_service._execute_model_forward_and_save_state(  # noqa: SLF001
                bundle['model'],
                {},
                bad_path,
                pd.Timestamp('2026-03-29'),
                norm_mode='hotstart',
                is_what_if=False,
            )

    def test_p1_multi_user_da_session_isolation(self) -> None:
        """CSV edits and Zarr invalidation only prune matching DA sessions."""
        sessions = realtime_forecast_service._DA_SESSIONS_BY_KEY  # noqa: SLF001
        k_u1_b1 = (
            self.test_user,
            TEST_BASIN,
            SYNTHETIC_USER_MODEL_ID,
            '2026-03-30',
        )
        k_u1_b2 = (
            self.test_user,
            TEST_BASIN_2,
            SYNTHETIC_USER_MODEL_ID,
            '2026-03-30',
        )
        k_u2_b1 = (
            'other_isolated_user',
            TEST_BASIN,
            SYNTHETIC_USER_MODEL_ID,
            '2026-03-30',
        )
        try:
            for key in (k_u1_b1, k_u1_b2, k_u2_b1):
                sessions[key] = {'current_step': 1}
            realtime_forecast_service.upload_realtime_streamflow_csv(
                self.test_user,
                TEST_BASIN,
                'date,streamflow\n2026-03-29,12.0\n',
            )
            assert k_u1_b1 not in sessions
            assert k_u1_b2 in sessions
            assert k_u2_b1 in sessions

            sessions[k_u1_b1] = {'current_step': 1}
            realtime_forecast_service.clear_realtime_streamflow_csv(
                self.test_user, TEST_BASIN
            )
            assert k_u1_b1 not in sessions
            assert k_u1_b2 in sessions
            assert k_u2_b1 in sessions

            sessions[k_u1_b1] = {'current_step': 1}
            realtime_forecast_service._invalidate_zarr_caches(self.test_user)  # noqa: SLF001
            assert k_u1_b1 not in sessions
            assert k_u1_b2 not in sessions
            assert k_u2_b1 in sessions
        finally:
            for key in (k_u1_b1, k_u1_b2, k_u2_b1):
                sessions.pop(key, None)

    def test_p1_variational_da_setup_failure_and_user_lock(self) -> None:
        """Direct variational DA setup failures close progress and serialize."""
        with pytest.raises(FileNotFoundError):
            realtime_forecast_service.run_variational_assimilation_for_basin(
                self.test_user,
                TEST_BASIN,
                issue_date='2026-03-30',
                model_id='user_missing_model_xyz',
            )
        prog = realtime_forecast_service.get_variational_assimilation_progress(
            self.test_user
        )
        assert prog['active'] is False
        assert prog['status'] == 'error'

        state_lock = threading.Lock()
        active_cnt = 0
        max_concurrent = 0

        def _slow_fail(*_args: object, **_kwargs: object) -> dict[str, object]:
            nonlocal active_cnt, max_concurrent
            with state_lock:
                active_cnt += 1
                max_concurrent = max(max_concurrent, active_cnt)
            try:
                time.sleep(0.05)
                raise RuntimeError('setup boom')
            finally:
                with state_lock:
                    active_cnt -= 1

        def _call() -> str:
            with pytest.raises(RuntimeError, match='setup boom'):
                realtime_forecast_service.run_variational_assimilation_for_basin(
                    self.test_user,
                    TEST_BASIN,
                    issue_date='2026-03-30',
                    model_run_dir=self.model_run_dir,
                )
            return 'ok'

        with (
            mock.patch.object(
                realtime_forecast_service,
                '_load_forecast_model_bundle',
                side_effect=_slow_fail,
            ),
            concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
        ):
            assert list(pool.map(lambda _: _call(), range(2))) == ['ok', 'ok']
        assert max_concurrent == 1
        prog_after = (
            realtime_forecast_service.get_variational_assimilation_progress(
                self.test_user
            )
        )
        assert prog_after['active'] is False
        assert prog_after['status'] == 'error'

    def test_p1_variational_da_iso_dates_scaler_and_nudging_area(self) -> None:
        """Check ISO date norm, scaler validation, and nudging area_km2."""
        _populate_synthetic_realtime_zarr_stores(
            self.profile_dir, TEST_BASIN, '2026-03-30'
        )
        obs = [
            {'date': '2026-03-28T00:00:00Z', 'discharge_cms': 25.0},
            {'date': '2026-03-29T12:30:00+02:00', 'discharge_cms': 30.0},
        ]
        res = realtime_forecast_service.run_variational_assimilation_for_basin(
            self.test_user,
            TEST_BASIN,
            issue_date='2026-03-30',
            window_days=5,
            epochs=1,
            reset=True,
            observed_series=obs,
            model_run_dir=self.model_run_dir,
        )
        assert res['applied'] is True
        assert res['n_valid_obs'] == 2
        assert res['anchor_date'] == '2026-03-29'

        with tempfile.TemporaryDirectory(prefix='bad_scaler_') as tmp_dir:
            bad_dir = Path(tmp_dir) / 'bad-scaler-model'
            shutil.copytree(self.model_run_dir, bad_dir)
            bundle = realtime_forecast_service._load_forecast_model_bundle(  # noqa: SLF001
                run_dir=bad_dir
            )
            try:
                bundle['scaler'].scaler['streamflow'].loc[
                    {'parameter': 'scale'}
                ] = 0.0
                with pytest.raises(ValueError, match='Invalid scaler'):
                    realtime_forecast_service.run_variational_assimilation_for_basin(
                        self.test_user,
                        TEST_BASIN,
                        issue_date='2026-03-30',
                        window_days=5,
                        epochs=1,
                        reset=True,
                        observed_series=obs,
                        model_run_dir=bad_dir,
                    )
            finally:
                realtime_forecast_service.evict_forecast_model_cache(bad_dir)

        nudge = realtime_forecast_service.run_data_assimilation_for_basin(
            self.test_user,
            TEST_BASIN,
            method='nudging',
            issue_date='2026-03-30',
            rho=0.5,
            alpha=1.0,
            hindcast_series=[
                {
                    'date': '2026-03-29',
                    'discharge_cms': 0.0,
                    'discharge_mm_day': 0.0,
                }
            ],
            forecast_series=[
                {
                    'date': '2026-03-30',
                    'discharge_cms': 0.0,
                    'discharge_mm_day': 0.0,
                }
            ],
            observed_series=[{'date': '2026-03-29', 'discharge_cms': 10.0}],
        )
        expected_mm = 5.0 / (573.6 * 1000.0 / 86400.0)
        assert nudge['applied'] is True
        assert nudge['forecast'][0]['discharge_cms'] == pytest.approx(5.0)
        assert nudge['forecast'][0]['discharge_mm_day'] == pytest.approx(
            expected_mm, rel=1e-3
        )

    def test_model_catalog_leading_zero_csv_and_progress_store(self) -> None:
        """Static CSV reader preserves leading-zero IDs; stores stay bound."""
        with tempfile.TemporaryDirectory(prefix='usgs_csv_') as tmp_dir:
            csv_dir = Path(tmp_dir)
            (csv_dir / 'attrs.csv').write_text(
                'basin_id,area,label\n01022500,573.6,gage\n', encoding='utf-8'
            )
            parsed = read_profile_static_csv_attributes([csv_dir], '01022500')
            assert parsed == {'area': 573.6, 'label': 'gage'}
        assert (
            realtime_forecast_service._FETCH_PROGRESS_BY_USER  # noqa: SLF001
            is realtime_forecast_service._FETCH_PROGRESS.by_user  # noqa: SLF001
        )
        assert (
            realtime_forecast_service._RUN_PROGRESS_BY_USER  # noqa: SLF001
            is realtime_forecast_service._RUN_PROGRESS.by_user  # noqa: SLF001
        )
        assert (
            realtime_forecast_service._DA_PROGRESS_BY_USER  # noqa: SLF001
            is realtime_forecast_service._DA_PROGRESS.by_user  # noqa: SLF001
        )

        # _TrackedTqdm skips cancel check when handler is None or on bar_close,
        # and inspect_saved_state rejects a raw .npy array file.
        with mock.patch.object(
            realtime_forecast_service,
            'check_current_job_cancelled',
            side_effect=RuntimeError('must not trigger'),
        ):
            realtime_forecast_service._FETCH_THREAD_LOCAL.progress_handler = (  # noqa: SLF001
                None
            )
            bar = realtime_forecast_service._TrackedTqdm(total=1, disable=True)  # noqa: SLF001
            bar.update(1)
            bar.close()

            bar2 = realtime_forecast_service._TrackedTqdm(total=1, disable=True)  # noqa: SLF001
            bar2._oh_handler = lambda _ev: None  # noqa: SLF001
            bar2.close()

        # evict_forecast_model_cache prunes DA sessions & bumps _DA_SESSION_GEN.
        rfs = realtime_forecast_service
        gen_before = rfs._DA_SESSION_GEN  # noqa: SLF001
        rfs._DA_SESSIONS_BY_KEY[('u', 'b', 'm', '2026-01-01')] = {'x': 1}  # noqa: SLF001
        rfs.evict_forecast_model_cache()
        assert gen_before < rfs._DA_SESSION_GEN  # noqa: SLF001
        assert not rfs._DA_SESSIONS_BY_KEY  # noqa: SLF001

    def test_round3_readonly_helpers_and_bar_close_cancel(self) -> None:
        """Read-only helpers skip mkdir; bar_close ignores cancel_ev."""
        rfs = realtime_forecast_service
        pm = profile_manager.get_profile_manager()
        ghost = 'ghost_r3_readonly_user'
        ghost_dir = pm.profiles_dir / ghost
        assert not ghost_dir.exists()
        assert rfs.load_basin_return_periods(ghost, 'b1') == {}
        assert not ghost_dir.exists()
        with pytest.raises(KeyError):
            rfs._load_static_attributes_for_basin(ghost, 'b1', ['area'])  # noqa: SLF001
        assert not ghost_dir.exists()

        cancel_ev = threading.Event()
        cancel_ev.set()
        rfs._FETCH_PROGRESS.pop('r3_bar_user')  # noqa: SLF001
        rfs._handle_fetch_progress_event(  # noqa: SLF001
            'r3_bar_user', {'event': 'bar_close'}, cancel_ev=cancel_ev
        )
        rfs._init_user_fetch_progress(  # noqa: SLF001
            'r3_bar_user', ['b1'], 'coldstart', ['ERA5_LAND'], 1
        )
        try:
            rfs._FETCH_PROGRESS.update(  # noqa: SLF001
                'r3_bar_user',
                lambda st: st.update(
                    current_product='ERA5_LAND',
                    status='cancelling',
                    message='Cancelling...',
                ),
            )
            before_bar_close = rfs._FETCH_PROGRESS.snapshot('r3_bar_user', {})  # noqa: SLF001
            rfs._handle_fetch_progress_event(  # noqa: SLF001
                'r3_bar_user',
                {'event': 'bar_close', 'current': 1, 'total': 1},
                cancel_ev=cancel_ev,
            )
            assert (
                rfs._FETCH_PROGRESS.by_user['r3_bar_user'] == before_bar_close  # noqa: SLF001
            )
            with pytest.raises(rfs.RealtimeFetchCancelledError):
                rfs._handle_fetch_progress_event(  # noqa: SLF001
                    'r3_bar_user', {'event': 'bar_step'}, cancel_ev=cancel_ev
                )
        finally:
            rfs._FETCH_PROGRESS.pop('r3_bar_user')  # noqa: SLF001


if __name__ == '__main__':
    unittest.main()
