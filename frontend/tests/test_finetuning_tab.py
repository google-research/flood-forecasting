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

"""Tests for the Fine Tuning Tab, separated UI tabs, and fine-tuning service."""

from __future__ import annotations

import http.client
import json
import shutil
import tempfile
import threading
import unittest
import warnings
import zipfile
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from frontend import (
    finetune_service,
    profile_manager,
    realtime_forecast_service,
)
from frontend._zarr_common import atomic_write_zarr_v2
from frontend.config import STATIC_DIR
from frontend.jobs import JobCancelledError
from frontend.server import OpenHydroNetHandler
from frontend.tests.conftest import make_symlink
from openhydronet.model.datautils.scaler import Scaler
from openhydronet.model.modelzoo import get_model
from openhydronet.model.utils.config import Config

if TYPE_CHECKING:
    from collections.abc import Sequence

TEST_USER = 'test_ft_user'
TEST_BASIN = 'camels_01022500'
SYNTH_MODEL_RUN = 'synthetic_reg'
SYNTH_MODEL_ID = f'user_{SYNTH_MODEL_RUN}'
HTTP_OK = 200
HTTP_BAD_REQUEST = 400
EXPECTED_NUM_DAYS = 10
EXPECTED_LEAD_TIME = 7
EXPECTED_STEP1_EPOCH = 2
EXPECTED_STEP1_HISTORY_LEN = 3
EXPECTED_STEP2_EPOCH = 3
EXPECTED_STEP2_HISTORY_LEN = 4
MIN_EXPECTED_MODELS = 2
DEFAULT_TEST_DAYS = 48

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


class _DOMInspector(HTMLParser):
    """Lightweight HTML parser that records elements by id and ancestor ids."""

    _VOID_TAGS: ClassVar[set[str]] = {
        'area',
        'base',
        'br',
        'col',
        'embed',
        'hr',
        'img',
        'input',
        'link',
        'meta',
        'param',
        'source',
        'track',
        'wbr',
    }

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[tuple[str, dict[str, str | None]]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self.tab_buttons: list[dict[str, str | None]] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attr_map = dict(attrs)
        el_id = attr_map.get('id')
        ancestor_ids = [
            a.get('id') for _, a in self.stack if a.get('id') is not None
        ]
        if el_id:
            self.by_id[el_id] = {
                'tag': tag,
                'attrs': attr_map,
                'ancestor_ids': ancestor_ids,
            }
        if tag == 'button' and attr_map.get('data-tab'):
            self.tab_buttons.append(attr_map)
        if tag not in self._VOID_TAGS:
            self.stack.append((tag, attr_map))

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self.stack) - 1, -1, -1):
            if self.stack[idx][0] == tag:
                del self.stack[idx:]
                break


def _populate_test_watershed_and_attrs(
    username: str = TEST_USER,
    basin_id: str = TEST_BASIN,
    area_km2: float = 573.6,
) -> None:
    """Populate a test watershed and Caravan static attributes in profile."""
    pm = profile_manager.get_profile_manager()
    feat = {
        **TEST_WATERSHED_FEATURE,
        'id': basin_id,
        'properties': {
            **TEST_WATERSHED_FEATURE['properties'],
            'catchment_id': basin_id,
            'area_km2': area_km2,
        },
    }
    pm.save_watersheds([feat], username=username)
    attr_dir = pm.get_caravan_attributes_dir(username)
    attr_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [
            {
                'gauge_id': basin_id,
                'area': area_km2,
                'aridity_ERA5_LAND': 0.55,
                'aridity_FAO_PM': 0.62,
                'frac_snow': 0.24,
                'moisture_index_ERA5_LAND': 0.45,
                'moisture_index_FAO_PM': 0.39,
                'p_mean': 3.45,
                'pet_mean_ERA5_LAND': 1.85,
                'pet_mean_FAO_PM': 2.10,
            }
        ]
    )
    df.to_csv(attr_dir / 'attributes_caravan_camels.csv', index=False)


def _write_synthetic_model_dir(
    run_dir: Path,
    run_name: str = SYNTH_MODEL_RUN,
    *,
    clip_targets_to_zero: Sequence[str] = (),
    learning_rate_epochs_drop: int | None = None,
) -> Path:
    """Create a lightweight hermetic pretrained model at ``run_dir``."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    dummy_ds = xr.Dataset(
        {
            'era5_precip': (
                ('sample',),
                np.array([1.0, 3.0, 5.0], dtype=np.float32),
            ),
            'area': (
                ('sample',),
                np.array([100.0, 500.0, 900.0], dtype=np.float32),
            ),
            'p_mean': (
                ('sample',),
                np.array([2.0, 3.5, 5.0], dtype=np.float32),
            ),
            'streamflow': (
                ('sample',),
                np.array([0.5, 2.5, 6.0], dtype=np.float32),
            ),
        }
    )
    scaler = Scaler(
        scaler_dir=run_dir,
        calculate_scaler=True,
        custom_normalization={},
        dataset=dummy_ds,
    )
    assert scaler.scaler is not None
    scaler_ds = scaler.scaler.compute().astype(np.float32)
    atomic_write_zarr_v2(scaler_ds, run_dir / 'scaler.zarr', chunk_spec={})

    cfg_dict: dict[str, object] = {
        'experiment_name': run_name,
        'run_dir': str(run_dir),
        'base_run_dir': str(run_dir),
        'dataset': 'multimet',
        'model': 'mean_embedding_forecast_lstm',
        'head': 'regression',
        'output_activation': 'linear',
        'loss': 'MSE',
        'optimizer': 'Adam',
        'initial_learning_rate': 1e-3,
        'learning_rate_strategy': 'ConstantLR',
        'batch_size': 32,
        'epochs': 1,
        'hidden_size': 8,
        'seq_length': 14,
        'forecast_overlap': 14,
        'lead_time': EXPECTED_LEAD_TIME,
        'predict_last_n': EXPECTED_LEAD_TIME,
        'hindcast_inputs': {'era5': ['era5_precip']},
        'forecast_inputs': {'era5': ['era5_precip']},
        'static_attributes': ['area', 'p_mean'],
        'target_variables': ['streamflow'],
        'clip_targets_to_zero': list(clip_targets_to_zero),
        'statics_embedding': {'type': 'fc', 'hiddens': [8]},
        'dynamics_embedding': {'type': 'fc', 'hiddens': [8]},
        'nan_handling_method': 'masked_mean',
        'nan_handling_pos_encoding': True,
        'initial_forget_bias': 3,
        'dropout': 0.0,
        'device': 'cpu',
        'compile': False,
        'seed': 42,
    }
    if learning_rate_epochs_drop is not None:
        cfg_dict['learning_rate_epochs_drop'] = learning_rate_epochs_drop
    cfg = Config(cfg_dict, dev_mode=True)
    cfg.dump_config(folder=run_dir)
    torch.manual_seed(42)
    model = get_model(cfg).to(torch.device('cpu'))
    torch.save(model.state_dict(), run_dir / 'model_epoch001.pt')
    return run_dir


def _seed_hermetic_user_model(
    username: str = TEST_USER,
    run_name: str = SYNTH_MODEL_RUN,
    *,
    clip_targets_to_zero: Sequence[str] = (),
    learning_rate_epochs_drop: int | None = None,
) -> Path:
    """Seed a lightweight hermetic pretrained user model in ``models/runs``."""
    pm = profile_manager.get_profile_manager()
    run_dir = pm.get_model_runs_dir(username) / run_name
    return _write_synthetic_model_dir(
        run_dir,
        run_name=run_name,
        clip_targets_to_zero=clip_targets_to_zero,
        learning_rate_epochs_drop=learning_rate_epochs_drop,
    )


def _seed_hermetic_global_model(
    model_name: str = 'hermetic_global_reg',
) -> Path:
    """Seed a hermetic global model so tests never require host pretraineds."""
    pm = profile_manager.get_profile_manager()
    g_dir = pm.get_global_models_dir() / model_name
    return _write_synthetic_model_dir(g_dir, run_name=model_name)


def _build_test_csv_strings(
    num_days: int = DEFAULT_TEST_DAYS,
    lead_time: int = EXPECTED_LEAD_TIME,
    *,
    start_date: str = '2021-01-01',
    precip_override: dict[tuple[int, int], float] | None = None,
    streamflow_offset: float = 0.0,
) -> dict[str, str]:
    """Build deterministic test CSV strings for precip, temp, and streamflow."""
    dates = pd.date_range(start_date, periods=num_days, freq='D')
    header = 'date,' + ','.join(f'lead_{k}' for k in range(1, lead_time + 1))
    p_rows = [header]
    t_rows = [header]
    q_rows = [header]
    overrides = precip_override or {}
    for idx, dt in enumerate(dates):
        d_str = dt.strftime('%Y-%m-%d')
        p_vals = [
            f'{overrides.get((idx, k), max(0.0, 3.0 * np.sin(0.2 * (idx + k)) + 2.0)):.3f}'  # noqa: E501
            for k in range(lead_time)
        ]
        t_vals = [
            f'{12.0 + 6.0 * np.cos(0.1 * (idx + k)):.3f}'
            for k in range(lead_time)
        ]
        q_vals = [
            f'{max(0.0, 2.5 + 0.8 * np.sin(0.2 * (idx + k - 1)) + streamflow_offset):.3f}'  # noqa: E501
            for k in range(lead_time)
        ]
        p_rows.append(f'{d_str},' + ','.join(p_vals))
        t_rows.append(f'{d_str},' + ','.join(t_vals))
        q_rows.append(f'{d_str},' + ','.join(q_vals))
    return {
        'precip': '\n'.join(p_rows),
        'temp': '\n'.join(t_rows),
        'streamflow': '\n'.join(q_rows),
    }


def _upload_all_test_csvs(
    username: str = TEST_USER,
    basin_id: str = TEST_BASIN,
    num_days: int = DEFAULT_TEST_DAYS,
    lead_time: int = EXPECTED_LEAD_TIME,
    *,
    precip_override: dict[tuple[int, int], float] | None = None,
) -> dict[str, str]:
    """Upload precip, temp, and streamflow CSVs for a test basin."""
    csv_map = _build_test_csv_strings(
        num_days=num_days,
        lead_time=lead_time,
        precip_override=precip_override,
    )
    for dtype, content in csv_map.items():
        units = 'degC' if dtype == 'temp' else 'mm/day'
        finetune_service.upload_finetune_csv(
            username=username,
            basin_id=basin_id,
            data_type=dtype,
            csv_content=content,
            filename=f'{dtype}.csv',
            units=units,
            target_lead_time=lead_time,
        )
    return csv_map


@pytest.mark.unit
class FineTuningDOMTests(unittest.TestCase):
    """Verify Training and Fine Tuning tabs are separated and complete."""

    def test_training_and_finetuning_tabs_are_separated(self) -> None:
        """Verify #tab-training and #tab-finetuning exist with controls."""
        html_text = (STATIC_DIR / 'index.html').read_text(encoding='utf-8')
        inspector = _DOMInspector()
        inspector.feed(html_text)

        tab_targets = [btn.get('data-tab') for btn in inspector.tab_buttons]
        assert 'tab-training' in tab_targets
        assert 'tab-finetuning' in tab_targets
        assert 'tab-training' in inspector.by_id
        assert 'tab-finetuning' in inspector.by_id
        assert 'ftLoadSampleDataBtn' not in inspector.by_id
        assert 'ftBasinIdInput' not in inspector.by_id

        required_ft_ids = [
            'ftModelSelect',
            'ftBasinSelect',
            'ftBasinLoadingBadge',
            'ftGlobalForcingCard',
            'ftGlobalArchiveBadge',
            'ftGlobalCoverageSummaryText',
            'ftGlobalProductBadgesList',
            'ftExtractGlobalForcingBtn',
            'ftCancelGlobalExtractBtn',
            'ftGlobalExtractProgressBox',
            'ftForcingModeSelect',
            'ftDisplayUnitsSelect',
            'ftPrecipFileInput',
            'ftUploadPrecipBtn',
            'ftTempFileInput',
            'ftUploadTempBtn',
            'ftStreamflowFileInput',
            'ftUploadStreamflowBtn',
            'ftStreamflowUnitsSelect',
            'ftBasinAreaInput',
            'ftDownloadTemplateBtn',
            'ftClearDataBtn',
            'ftSplitRatioSlider',
            'ftSplitRatioLabel',
            'ftTrainDateRangeText',
            'ftValDateRangeText',
            'ftEpochsPerStepInput',
            'ftLearningRateInput',
            'ftLossSelect',
            'ftLrStrategySelect',
            'ftBatchSizeInput',
            'ftTunableComponentsList',
            'ftPresetLocalHeadBtn',
            'ftPresetDecoderBtn',
            'ftPresetAllBtn',
            'ftRunEpochsBtn',
            'ftResetSessionBtn',
            'ftEpochScrubber',
            'ftSaveEpochModelBtn',
            'ftSaveModelPromptBox',
            'ftSaveModelNameInput',
            'ftConfirmSaveModelBtn',
            'ftCancelSaveModelBtn',
            'ftGlobalProductsStatusStrip',
            'ftForcingLegendContainer',
            'ftForcingLegendGrid',
            'ftInputForcingCanvas',
            'ftHydrographCanvas',
            'ftHydrographLoadingOverlay',
            'ftHydrographLoadingTitle',
            'ftHydrographLoadingSubtitle',
            'ftHydrographLoadingEpochCounter',
            'ftHydrographLoadingBarFill',
            'ftLossCurveCanvas',
            'ftEpochHistoryTableBody',
        ]
        for el_id in required_ft_ids:
            assert el_id in inspector.by_id, f'Missing #{el_id} in HTML'
            assert 'tab-finetuning' in inspector.by_id[el_id]['ancestor_ids'], (
                f'#{el_id} must be inside #tab-finetuning'
            )

        for train_id in (
            'trainingSidebar',
            'extractHistBtn',
            'trainBaseCheckpoint',
        ):
            assert train_id in inspector.by_id
            assert 'tab-training' in inspector.by_id[train_id]['ancestor_ids']


@pytest.mark.unit
class FineTuneServiceUnitTests(unittest.TestCase):
    """Unit tests for CSV validation, model inventory, and safety guards."""

    def setUp(self) -> None:
        """Prepare isolated test basin and clean workspace."""
        _populate_test_watershed_and_attrs(TEST_USER)
        finetune_service.clear_finetune_data(TEST_USER, TEST_BASIN)

    def test_parse_time_by_lead_csv_matrix_and_daily(self) -> None:
        """Verify 7-lead CSV and 1-column CSV (with NaNs at leads 2..7)."""
        dates = pd.date_range('2018-01-01', periods=EXPECTED_NUM_DAYS, freq='D')
        rows = ['date,lead_1,lead_2,lead_3,lead_4,lead_5,lead_6,lead_7']
        for i, dt in enumerate(dates):
            vals = [f'{float(i + lead):.2f}' for lead in range(1, 8)]
            rows.append(f'{dt.strftime("%Y-%m-%d")},' + ','.join(vals))
        matrix_csv = '\n'.join(rows)

        parsed_dates, matrix, parsed_leads = (
            finetune_service.parse_time_by_lead_csv(
                matrix_csv, target_lead_time=EXPECTED_LEAD_TIME
            )
        )
        assert len(parsed_dates) == EXPECTED_NUM_DAYS
        assert len(parsed_leads) == EXPECTED_LEAD_TIME
        assert matrix.shape == (EXPECTED_NUM_DAYS, EXPECTED_LEAD_TIME)
        np.testing.assert_allclose(matrix[0, 0], 1.0)
        np.testing.assert_allclose(matrix[0, 6], 7.0)

        daily_rows = ['date,streamflow']
        for i, dt in enumerate(dates):
            daily_rows.append(f'{dt.strftime("%Y-%m-%d")},{float(i) * 0.5:.2f}')
        d_dates, d_mat, d_leads = finetune_service.parse_time_by_lead_csv(
            '\n'.join(daily_rows), target_lead_time=EXPECTED_LEAD_TIME
        )
        assert len(d_dates) == EXPECTED_NUM_DAYS
        assert d_leads == [1]
        assert d_mat.shape == (EXPECTED_NUM_DAYS, EXPECTED_LEAD_TIME)
        np.testing.assert_allclose(d_mat[0, 0], 0.0)
        np.testing.assert_allclose(d_mat[1, 0], 0.5)
        assert np.all(np.isnan(d_mat[:, 1:]))

    def test_parse_time_by_lead_csv_strict_validation_and_iso_dates(
        self,
    ) -> None:
        """Verify malformed/ambiguous/non-UTC CSVs raise without warnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with pytest.raises(ValueError, match='empty'):
                finetune_service.parse_time_by_lead_csv('')

            with pytest.raises(ValueError, match='explicit date column'):
                finetune_service.parse_time_by_lead_csv(
                    'station_id,lead_1\n01022500,1.2\n'
                )

            with pytest.raises(ValueError, match='unparseable date'):
                finetune_service.parse_time_by_lead_csv(
                    'date,lead_1\nnot-a-date,1.0\n2020-01-02,2.0\n'
                )

            with pytest.raises(ValueError, match='unparseable date'):
                finetune_service.parse_time_by_lead_csv(
                    'date,lead_1\n01/02/2020,1.0\n01/03/2020,2.0\n'
                )

            with pytest.raises(ValueError, match='Non-UTC timezone'):
                finetune_service.parse_time_by_lead_csv(
                    'date,lead_1\n2020-01-01T00:00:00+02:00,1.0\n'
                )

            with pytest.raises(ValueError, match='Sub-daily timestamps'):
                finetune_service.parse_time_by_lead_csv(
                    'date,lead_1\n2020-01-01T06:00:00Z,1.0\n'
                )

            with pytest.raises(ValueError, match='duplicate dates'):
                finetune_service.parse_time_by_lead_csv(
                    'date,lead_1\n2020-01-01,1.0\n2020-01-01,2.0\n'
                )

            with pytest.raises(ValueError, match='non-numeric'):
                finetune_service.parse_time_by_lead_csv(
                    'date,lead_1\n2020-01-01,1.0\n2020-01-02,ERR\n'
                )

            with pytest.raises(ValueError, match='Unrecognized lead column'):
                finetune_service.parse_time_by_lead_csv(
                    'date,lead_1,foo_col\n2020-01-01,1.0,2.0\n'
                )

            with pytest.raises(ValueError, match='Invalid lead column'):
                finetune_service.parse_time_by_lead_csv(
                    'date,lead_0\n2020-01-01,1.0\n'
                )

        assert not caught, (
            f'Unexpected warnings: {[str(w.message) for w in caught]}'
        )

    def test_nonfinite_csv_and_overflow_rejected(self) -> None:
        """Reject inf/-inf/float32-overflow CSVs and NaN/Inf JSON writes."""
        for bad_val in ('inf', '-inf', 'Infinity', '-Infinity'):
            with pytest.raises(ValueError, match='non-finite'):
                finetune_service.parse_time_by_lead_csv(
                    f'date,lead_1\n2020-01-01,1.0\n2020-01-02,{bad_val}\n'
                )

        with pytest.raises(ValueError, match='exceeds float32 range'):
            finetune_service.parse_time_by_lead_csv(
                'date,lead_1\n2020-01-01,1.0\n2020-01-02,1e40\n'
            )

        pm = profile_manager.get_profile_manager()
        bad_json = pm.get_profile_dir(TEST_USER) / 'bad.json'
        with pytest.raises(ValueError, match='Out of range float values'):
            finetune_service._atomic_write_json(  # noqa: SLF001
                bad_json, {'x': float('inf')}
            )
        assert not bad_json.exists()

    def test_leading_zero_usgs_basin_id_preserved(self) -> None:
        """Leading-zero USGS ID '01022500' survives CSV & statics reads."""
        usgs_id = '01022500'
        _populate_test_watershed_and_attrs(
            TEST_USER, basin_id=usgs_id, area_km2=573.6
        )
        csv_text = (
            'basin,date,streamflow\n'
            f'{usgs_id},2022-01-01,10.0\n'
            f'{usgs_id},2022-01-02,20.0\n'
        )
        res = finetune_service.upload_finetune_csv(
            username=TEST_USER,
            basin_id=usgs_id,
            data_type='streamflow',
            csv_content=csv_text,
            filename='usgs_01022500.csv',
            units='m3/s',
        )
        assert res['basin_id'] == usgs_id
        assert res['basins_uploaded'] == [usgs_id]
        assert res['area_km2'] == pytest.approx(573.6)

        static_attrs = (
            finetune_service._load_profile_static_attributes_for_basin(  # noqa: SLF001
                TEST_USER, usgs_id
            )
        )
        assert static_attrs['area'] == pytest.approx(573.6)
        assert static_attrs['p_mean'] == pytest.approx(3.45)

    def test_upload_csv_physical_unit_mismatch_and_overlap_validation(
        self,
    ) -> None:
        """Verify units, basin mismatch rejection, and pre-write overlap."""
        neg_csv = 'date,lead_1\n2020-01-01,-1.5\n2020-01-02,2.0\n'
        with pytest.raises(ValueError, match='cannot be negative'):
            finetune_service.upload_finetune_csv(
                TEST_USER, TEST_BASIN, 'precip', neg_csv
            )
        with pytest.raises(ValueError, match='cannot be negative'):
            finetune_service.upload_finetune_csv(
                TEST_USER, TEST_BASIN, 'streamflow', neg_csv
            )

        valid_csv = 'date,lead_1\n2020-01-01,10.0\n2020-01-02,12.0\n'
        with pytest.raises(ValueError, match='Unsupported streamflow units'):
            finetune_service.upload_finetune_csv(
                TEST_USER, TEST_BASIN, 'streamflow', valid_csv, units='ft3/s'
            )
        with pytest.raises(ValueError, match='area_km2'):
            finetune_service.upload_finetune_csv(
                TEST_USER,
                'unknown_basin_without_polygon_area',
                'streamflow',
                valid_csv,
                units='m3/s',
            )

        # Explicit basin=OTHER_BASIN not in clipped watersheds must be rejected.
        mismatch_csv = (
            'basin,date,streamflow\n'
            'OTHER_UNLISTED_BASIN,2020-01-01,10.0\n'
            'OTHER_UNLISTED_BASIN,2020-01-02,12.0\n'
        )
        with pytest.raises(ValueError, match='does not match target basin'):
            finetune_service.upload_finetune_csv(
                TEST_USER, TEST_BASIN, 'streamflow', mismatch_csv, units='m3/s'
            )

        res_auto_area = finetune_service.upload_finetune_csv(
            username=TEST_USER,
            basin_id=TEST_BASIN,
            data_type='streamflow',
            csv_content=valid_csv,
            filename='q_m3s_auto.csv',
            units='m3/s',
        )
        assert res_auto_area['units'] == 'mm/day'
        assert res_auto_area['area_km2'] == pytest.approx(573.6)
        assert res_auto_area['mean_val'] == pytest.approx(
            11.0 * 86.4 / 573.6, abs=1e-3
        )

        # Non-overlapping upload must fail BEFORE overwriting .npz/upload_meta.
        finetune_service.upload_finetune_csv(
            TEST_USER, TEST_BASIN, 'precip', valid_csv, units='mm/day'
        )
        disjoint_temp = 'date,lead_1\n2025-01-01,15.0\n2025-01-02,16.0\n'
        with pytest.raises(ValueError, match='no overlapping date range'):
            finetune_service.upload_finetune_csv(
                TEST_USER, TEST_BASIN, 'temp', disjoint_temp, units='degC'
            )
        raw_dir = (
            finetune_service._basin_data_root(TEST_USER, TEST_BASIN)  # noqa: SLF001
            / 'raw_arrays'
        )
        assert not (raw_dir / 'temp.npz').exists()

    def test_2d_imerg_preserves_nan_for_future_leads_no_oracle_backfill(
        self,
    ) -> None:
        """2D IMERG keeps NaN for leads k >= 1 (no future leakage)."""
        pm = profile_manager.get_profile_manager()
        imerg_zarr = (
            pm.get_realtime_dynamics_dir(TEST_USER)
            / 'IMERG'
            / 'timeseries.zarr'
        )
        dates = pd.date_range('2024-01-01', periods=20, freq='D')
        daily_precip = np.arange(1.0, 21.0, dtype=np.float32)
        ds_imerg = xr.Dataset(
            {
                'imerg_precipitation': (
                    ('basin', 'date'),
                    daily_precip[np.newaxis, :],
                )
            },
            coords={
                'basin': np.array([TEST_BASIN], dtype=object),
                'date': dates,
            },
        )
        atomic_write_zarr_v2(
            ds_imerg, imerg_zarr, chunk_spec={'basin': 1, 'date': 20}
        )

        res = finetune_service._read_zarr_basin_lead_matrix(  # noqa: SLF001
            imerg_zarr, TEST_BASIN, 'imerg_precipitation', EXPECTED_LEAD_TIME
        )
        assert res is not None
        out_dates, mat = res
        assert len(out_dates) == 20
        np.testing.assert_allclose(mat[:, 0], daily_precip)
        assert np.all(np.isnan(mat[:, 1:]))

        # 3D store with a NaN at lead >= 2 must also remain NaN, not backfilled.
        hres_zarr = (
            pm.get_realtime_dynamics_dir(TEST_USER) / 'HRES' / 'timeseries.zarr'
        )
        mat_3d = np.full((1, 20, EXPECTED_LEAD_TIME), 4.0, dtype=np.float32)
        mat_3d[0, 5, 2] = np.nan
        ds_hres = xr.Dataset(
            {
                'hres_total_precipitation': (
                    ('basin', 'date', 'lead_time'),
                    mat_3d,
                )
            },
            coords={
                'basin': np.array([TEST_BASIN], dtype=object),
                'date': dates,
                'lead_time': np.arange(1, EXPECTED_LEAD_TIME + 1),
            },
        )
        atomic_write_zarr_v2(
            ds_hres,
            hres_zarr,
            chunk_spec={
                'basin': 1,
                'date': 20,
                'lead_time': EXPECTED_LEAD_TIME,
            },
        )
        res_3d = finetune_service._read_zarr_basin_lead_matrix(  # noqa: SLF001
            hres_zarr,
            TEST_BASIN,
            'hres_total_precipitation',
            EXPECTED_LEAD_TIME,
        )
        assert res_3d is not None
        assert np.isnan(res_3d[1][5, 2])

    def test_path_traversal_small_area_bytes_coord_and_nonnumeric_statics(
        self,
    ) -> None:
        """Reject ../ traversal, tiny areas, bytes coords, & str vars."""
        with pytest.raises(ValueError, match='Invalid basin_id'):
            finetune_service._require_safe_id('../escape', 'basin_id')  # noqa: SLF001

        pm = profile_manager.get_profile_manager()
        tiny_basin = 'tiny_catchment_01'
        _populate_test_watershed_and_attrs(
            TEST_USER, basin_id=tiny_basin, area_km2=0.0025
        )
        clipped = finetune_service.list_user_clipped_basins(TEST_USER)
        assert clipped[0]['area_km2'] == pytest.approx(0.0025, rel=1e-6)

        # Bytes basin coordinate + non-numeric string var in attributes.zarr
        statics_zarr = pm.get_statics_zarr_path(TEST_USER)
        ds_stat = xr.Dataset(
            {
                'area': (('basin',), np.array([0.0025], dtype=np.float32)),
                'region_name': (
                    ('basin',),
                    np.array(['alpine'], dtype=object),
                ),
            },
            coords={'basin': np.array([b'01022500'])},
        )
        ds_stat.to_zarr(
            statics_zarr, mode='w', zarr_format=2, consolidated=True
        )
        attrs = finetune_service._read_statics_zarr_for_basin(  # noqa: SLF001
            statics_zarr, '01022500'
        )
        assert attrs == {'area': pytest.approx(0.0025)}

        with pytest.raises(ValueError, match='Invalid model_id'):
            finetune_service._resolve_model_dir('../escape', TEST_USER)  # noqa: SLF001

    def test_clipped_user_basins_clean_names_and_auto_area(self) -> None:
        """Verify clipped basins strip catchment_hydroatlas_* and have area."""
        _seed_hermetic_user_model(TEST_USER)
        pm = profile_manager.get_profile_manager()
        hydroatlas_cid = 'catchment_hydroatlas_HYRIV_70689198_35212_81698'
        named_feat = {
            'type': 'Feature',
            'id': hydroatlas_cid,
            'properties': {
                'catchment_id': hydroatlas_cid,
                'name': 'Broad River near Boiling Springs, NC (USGS 02151500)',
                'area_km2': 2249.8,
                'source': 'delineated',
            },
            'geometry': TEST_WATERSHED_FEATURE['geometry'],
        }
        pm.save_watersheds(
            [named_feat, TEST_WATERSHED_FEATURE], username=TEST_USER
        )

        clipped = finetune_service.list_user_clipped_basins(TEST_USER)
        assert len(clipped) == MIN_EXPECTED_MODELS
        assert clipped[0]['basin_id'] == hydroatlas_cid
        assert (
            clipped[0]['name']
            == 'Broad River near Boiling Springs, NC (USGS 02151500)'
        )
        assert 'catchment_hydroatlas_' not in str(clipped[0]['name'])
        assert clipped[0]['area_km2'] == pytest.approx(2249.8)

        ws = finetune_service.get_finetune_workspace_status(
            username=TEST_USER,
            basin_id='',
            model_id=SYNTH_MODEL_ID,
        )
        assert ws['basin_id'] == hydroatlas_cid
        assert (
            ws['basin_name']
            == 'Broad River near Boiling Springs, NC (USGS 02151500)'
        )
        assert ws['basin_area_km2'] == pytest.approx(2249.8)
        assert len(ws['user_basins']) == MIN_EXPECTED_MODELS

    def test_list_finetune_models_strict_resolution_and_safe_inspection(
        self,
    ) -> None:
        """Verify inventory, cache deepcopy, loss rules, & corrupt fallback."""
        _seed_hermetic_user_model(TEST_USER)
        _seed_hermetic_global_model('hermetic_global_reg')

        assert (
            finetune_service.PRETRAINED_MODEL_DIRS[0][1]
            == 'Google FloodHub Pretrained (110 Epochs)'
        )

        models = finetune_service.list_finetune_models(TEST_USER)
        model_ids = {m['model_id'] for m in models}
        assert SYNTH_MODEL_ID in model_ids
        assert 'hermetic_global_reg' in model_ids
        assert '5-basin-example' not in model_ids
        assert not hasattr(finetune_service, 'SUPPORTED_LOSSES')

        # Check bundled pretrained model only if present in checkout.
        bundled_dir = finetune_service.PRETRAINED_MODEL_DIRS[0][2]
        if (bundled_dir / 'config.yml').is_file():
            assert 'google-floodhub-settings-110-epochs' in model_ids

        synth_entry = next(m for m in models if m['model_id'] == SYNTH_MODEL_ID)
        assert synth_entry['available'] is True
        assert 'WMSE' not in synth_entry['allowed_losses']
        assert synth_entry['allowed_losses'] == ['MSE', 'NSE', 'RMSE']

        for m in models:
            if not m.get('available', True):
                continue
            assert 'tunable_component_names' in m
            comp_names = {c['name'] for c in m['tunable_components']}
            assert 'head' in comp_names
            assert 'forecast_lstm' in comp_names
            assert 'hindcast_lstm' in comp_names
            sub_ids = {
                sub['id']
                for c in m['tunable_components']
                for sub in c.get('subcomponents', [])
            }
            assert 'shared_embeddings_fc.local_forcing' in sub_ids

        # Mutating returned inspection dict must not pollute cache.
        synth_entry['allowed_losses'].append('MUTATED')
        fresh = next(
            m
            for m in finetune_service.list_finetune_models(TEST_USER)
            if m['model_id'] == SYNTH_MODEL_ID
        )
        assert 'MUTATED' not in fresh['allowed_losses']

        # Corrupt model directory is marked unavailable without fabricated CMAL.
        pm = profile_manager.get_profile_manager()
        broken_dir = pm.get_user_model_dir('broken_model', TEST_USER)
        broken_dir.mkdir(parents=True, exist_ok=True)
        (broken_dir / 'config.yml').write_text(
            'model: unknown_arch\n', encoding='utf-8'
        )
        (broken_dir / 'model_epoch001.pt').write_bytes(b'corrupt')
        broken_entry = finetune_service._safe_inspect_model_from_run_dir(  # noqa: SLF001
            'user_broken_model', 'Broken', broken_dir
        )
        assert broken_entry is not None
        assert broken_entry['available'] is False
        assert broken_entry['head'] is None
        assert broken_entry['hidden_size'] is None

        with pytest.raises(FileNotFoundError, match='Unknown model_id'):
            finetune_service.get_finetune_workspace_status(
                TEST_USER, TEST_BASIN, model_id='non_existent_model_id'
            )

        with pytest.raises(ValueError, match='Invalid user model_id'):
            finetune_service.get_finetune_workspace_status(
                TEST_USER, TEST_BASIN, model_id='user_../escape'
            )

        for reserved_id in ('user_runs', 'user_hot_start'):
            with pytest.raises(ValueError, match='Invalid user model_id'):
                finetune_service._resolve_model_dir(reserved_id, TEST_USER)  # noqa: SLF001

    def test_wmse_and_hyperparameter_upper_bounds_rejected(self) -> None:
        """Reject WMSE loss, batch_size > 512, learning_rate > 1.0."""
        _seed_hermetic_user_model(TEST_USER)
        with pytest.raises(ValueError, match='not compatible'):
            finetune_service.run_finetune_epochs(
                TEST_USER, TEST_BASIN, SYNTH_MODEL_ID, loss='WMSE'
            )
        with pytest.raises(ValueError, match='batch_size'):
            finetune_service.run_finetune_epochs(
                TEST_USER, TEST_BASIN, SYNTH_MODEL_ID, batch_size=513
            )
        with pytest.raises(ValueError, match='learning_rate'):
            finetune_service.run_finetune_epochs(
                TEST_USER, TEST_BASIN, SYNTH_MODEL_ID, learning_rate=1.5
            )

    def test_optimizer_restore_rejects_torchscript(self) -> None:
        """Reject TorchScript archives on optimizer state load."""
        run_dir = _seed_hermetic_user_model(TEST_USER)
        opt_path = run_dir / 'optimizer_state_epoch001.pt'
        with zipfile.ZipFile(opt_path, 'w') as zf:
            zf.writestr('archive/constants.pkl', b'fake')

        dummy_param = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.Adam([dummy_param], lr=1e-3)
        sched = torch.optim.lr_scheduler.ConstantLR(
            opt, factor=1.0, total_iters=1
        )
        with pytest.raises(ValueError, match='TorchScript archive'):
            finetune_service._restore_optimizer_state(  # noqa: SLF001
                run_dir,
                1,
                opt,
                sched,
                ['head'],
                requested_lr=1e-3,
                lr_explicit=False,
            )

    def test_optimizer_restore_rejects_symlinks(self) -> None:
        """Reject symlinked optimizer checkpoint files."""
        run_dir = _seed_hermetic_user_model(TEST_USER)
        opt_path = run_dir / 'optimizer_state_epoch001.pt'
        target_file = run_dir / 'real_opt.pt'
        torch.save({'optimizer': {}}, target_file)
        make_symlink(opt_path, target_file)

        dummy_param = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.Adam([dummy_param], lr=1e-3)
        sched = torch.optim.lr_scheduler.ConstantLR(
            opt, factor=1.0, total_iters=1
        )
        with pytest.raises(ValueError, match='symlink'):
            finetune_service._restore_optimizer_state(  # noqa: SLF001
                run_dir,
                1,
                opt,
                sched,
                ['head'],
                requested_lr=1e-3,
                lr_explicit=False,
            )

    def test_inspect_model_rejects_symlinked_config_yml(self) -> None:
        """Reject symlinked leaf config.yml during model inspection."""
        run_dir = _seed_hermetic_user_model(TEST_USER, run_name='sym_cfg_model')
        cfg_path = run_dir / 'config.yml'
        external_cfg = run_dir.parent / 'external_config.yml'
        external_cfg.write_text(
            cfg_path.read_text(encoding='utf-8'), encoding='utf-8'
        )
        cfg_path.unlink()
        make_symlink(cfg_path, external_cfg)
        with pytest.raises(ValueError, match='symlink'):
            finetune_service._inspect_model_from_run_dir(  # noqa: SLF001
                'user_sym_cfg_model', 'Symlink Config Model', run_dir
            )

    def test_save_model_skips_symlinked_legacy_run_dir_outside_profile(
        self,
    ) -> None:
        """Symlinked models/runs/<slug> external target is never deleted."""
        _seed_hermetic_user_model(TEST_USER)
        pm = profile_manager.get_profile_manager()
        with tempfile.TemporaryDirectory() as external_tmp:
            external_dir = Path(external_tmp) / 'outside_target'
            external_dir.mkdir(parents=True, exist_ok=True)
            sentinel = external_dir / 'keep.txt'
            sentinel.write_text('must survive', encoding='utf-8')

            raw_legacy_link = (
                pm.get_model_runs_dir(TEST_USER) / 'external_target_slug'
            )
            make_symlink(raw_legacy_link, external_dir)

            saved = finetune_service.save_finetune_checkpoint_to_inventory(
                username=TEST_USER,
                basin_id=TEST_BASIN,
                model_id=SYNTH_MODEL_ID,
                epoch=0,
                model_name='External Target Slug',
            )
            assert saved['status'] == 'saved'
            assert saved['saved_model_id'] == 'user_external_target_slug'
            assert external_dir.is_dir()
            assert sentinel.read_text(encoding='utf-8') == 'must survive'
            assert raw_legacy_link.is_symlink()

    def test_save_user_prefixed_model_name_lists_and_resolves(self) -> None:
        """Saving 'User Narraguagus Model' lists & resolves cleanly."""
        _seed_hermetic_user_model(TEST_USER)
        pm = profile_manager.get_profile_manager()

        with pytest.raises(ValueError, match='alphanumeric'):
            finetune_service.save_finetune_checkpoint_to_inventory(
                username=TEST_USER,
                basin_id=TEST_BASIN,
                model_id=SYNTH_MODEL_ID,
                epoch=0,
                model_name='user_',
            )

        saved = finetune_service.save_finetune_checkpoint_to_inventory(
            username=TEST_USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epoch=0,
            model_name='User Narraguagus Model',
        )
        assert saved['status'] == 'saved'
        saved_id = str(saved['saved_model_id'])
        assert saved_id == 'user_narraguagus_model'
        assert pm.get_user_model_dir('narraguagus_model', TEST_USER).is_dir()

        listed_ids = [
            m['model_id']
            for m in finetune_service.list_finetune_models(TEST_USER)
        ]
        assert saved_id in listed_ids

        resolved_label, resolved_dir = finetune_service._resolve_model_dir(  # noqa: SLF001
            saved_id, TEST_USER
        )
        assert resolved_label == 'User Narraguagus Model (Epoch 0)'
        assert (
            resolved_dir
            == pm.get_user_model_dir('narraguagus_model', TEST_USER).resolve()
        )

        ws = finetune_service.get_finetune_workspace_status(
            TEST_USER, TEST_BASIN, model_id=saved_id
        )
        assert ws['model_id'] == saved_id

    def test_recommended_lookback_days_clamped_for_multidecade_csv(
        self,
    ) -> None:
        """Multi-decade streamflow CSV caps recommended_lookback_days."""
        _seed_hermetic_user_model(TEST_USER)
        old_csv = 'date,streamflow\n1950-01-01,2.0\n1950-01-02,2.5\n'
        finetune_service.upload_finetune_csv(
            username=TEST_USER,
            basin_id=TEST_BASIN,
            data_type='streamflow',
            csv_content=old_csv,
            filename='historical_1950.csv',
            units='mm/day',
        )
        ws = finetune_service.get_finetune_workspace_status(
            TEST_USER, TEST_BASIN, model_id=SYNTH_MODEL_ID
        )
        assert ws['global_forcing_status']['recommended_lookback_days'] == 18250

    def test_switch_to_constant_lr_syncs_base_lrs(self) -> None:
        """Switching from StepLR to ConstantLR syncs base_lrs to restored LR."""
        run_dir = _seed_hermetic_user_model(TEST_USER, run_name='lr_sync_model')
        param = torch.nn.Parameter(torch.zeros(2))
        opt_prev = torch.optim.Adam([param], lr=1e-3)
        sched_prev = torch.optim.lr_scheduler.StepLR(
            opt_prev, step_size=1, gamma=0.5
        )
        opt_prev.step()
        sched_prev.step()
        assert opt_prev.param_groups[0]['lr'] == pytest.approx(5e-4)

        opt_path = run_dir / 'optimizer_state_epoch001.pt'
        finetune_service._save_optimizer_state(  # noqa: SLF001
            opt_path,
            opt_prev,
            sched_prev,
            unfrozen_parts=['head'],
            requested_lr=1e-3,
        )

        opt_new = torch.optim.Adam([param], lr=1e-3)
        sched_new = torch.optim.lr_scheduler.ConstantLR(
            opt_new, factor=1.0, total_iters=1
        )
        finetune_service._restore_optimizer_state(  # noqa: SLF001
            run_dir,
            1,
            opt_new,
            sched_new,
            ['head'],
            requested_lr=1e-3,
            lr_explicit=True,
        )
        assert opt_new.param_groups[0]['lr'] == pytest.approx(5e-4)
        assert sched_new.base_lrs == [pytest.approx(5e-4)]
        opt_new.step()
        sched_new.step()
        assert opt_new.param_groups[0]['lr'] == pytest.approx(5e-4)

    def test_nonfinite_grad_norm_skips_optimizer_step(self) -> None:
        """Non-finite gradient norm skips optimizer.step() cleanly."""

        class _ExplodingGradModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor([2.0]))

            def pre_model_hook(
                self, batch: dict[str, object], *, is_train: bool
            ) -> dict[str, object]:
                _ = is_train
                return batch

            def forward(
                self, batch: dict[str, object]
            ) -> dict[str, torch.Tensor]:
                scale = batch['scale']
                assert isinstance(scale, torch.Tensor)
                return {'y_hat': self.w * scale}

        def _nan_grad_loss(
            output: dict[str, torch.Tensor], batch: dict[str, object]
        ) -> tuple[torch.Tensor, None]:
            _ = batch
            val = output['y_hat'].sum()
            val.register_hook(lambda _g: torch.tensor(float('nan')))
            return val, None

        model = _ExplodingGradModel()
        opt = torch.optim.SGD([model.w], lr=0.1)
        cfg = mock.MagicMock()
        cfg.clip_gradient_norm = None
        cfg.allow_subsequent_nan_losses = 0
        fake_loader = [{'scale': torch.tensor([1.0])}]
        with pytest.raises(RuntimeError, match='Gradient norm was non-finite'):
            finetune_service._train_single_epoch(  # noqa: SLF001
                model,
                fake_loader,  # type: ignore[arg-type]
                opt,
                _nan_grad_loss,  # type: ignore[arg-type]
                cfg,
            )
        assert float(model.w.item()) == pytest.approx(2.0)

    def test_missing_static_attributes_raises_instead_of_scaler_fallback(
        self,
    ) -> None:
        """Verify missing basin static attributes raise FileNotFoundError."""
        _seed_hermetic_user_model(TEST_USER)
        unlisted_basin = 'unlisted_basin_999'
        _upload_all_test_csvs(TEST_USER, unlisted_basin, num_days=48)
        with pytest.raises(
            FileNotFoundError, match='Static attributes for basin'
        ):
            finetune_service.run_finetune_epochs(
                username=TEST_USER,
                basin_id=unlisted_basin,
                model_id=SYNTH_MODEL_ID,
                epochs=1,
            )

    def test_upload_streamflow_csv_with_basin_column_and_multi_basin(
        self,
    ) -> None:
        """Verify basin,date,streamflow CSV auto-switches or multi-uploads."""
        pm = profile_manager.get_profile_manager()
        basin_b = 'catchment_hydroatlas_HYRIV_70582588_39475_80998'
        feat_b = {
            'type': 'Feature',
            'id': basin_b,
            'properties': {
                'catchment_id': basin_b,
                'name': 'Georges Creek at Franklin, MD (USGS 01599000)',
                'area_km2': 187.5,
                'source': 'delineated',
            },
            'geometry': TEST_WATERSHED_FEATURE['geometry'],
        }
        pm.save_watersheds([TEST_WATERSHED_FEATURE, feat_b], username=TEST_USER)
        finetune_service.clear_finetune_data(TEST_USER, basin_b)

        single_basin_csv = (
            'basin,date,streamflow\n'
            f'{basin_b},2025-04-01,10.0\n'
            f'{basin_b},2025-04-02,20.0\n'
        )
        res_single = finetune_service.upload_finetune_csv(
            username=TEST_USER,
            basin_id=TEST_BASIN,
            data_type='streamflow',
            csv_content=single_basin_csv,
            filename='usgs_01599000_streamflow.csv',
            units='m3/s',
        )
        assert res_single['basin_id'] == basin_b
        assert res_single['area_km2'] == pytest.approx(187.5)
        assert res_single['mean_val'] == pytest.approx(
            15.0 * 86.4 / 187.5, abs=1e-3
        )

        multi_basin_csv = (
            'basin,date,streamflow\n'
            f'{TEST_BASIN},2025-04-01,10.0\n'
            f'{TEST_BASIN},2025-04-02,12.0\n'
            f'{basin_b},2025-04-01,5.0\n'
            f'{basin_b},2025-04-02,7.0\n'
        )
        res_multi = finetune_service.upload_finetune_csv(
            username=TEST_USER,
            basin_id=TEST_BASIN,
            data_type='streamflow',
            csv_content=multi_basin_csv,
            filename='usgs_all_basins_streamflow.csv',
            units='m3/s',
        )
        assert set(res_multi['basins_uploaded']) == {TEST_BASIN, basin_b}
        assert res_multi['basin_id'] == TEST_BASIN

    def test_streamflow_only_upload_falls_back_to_realtime_dynamics_forcing(
        self,
    ) -> None:
        """Verify streamflow-only CSV uses realtime/dynamics/HRES forcing."""
        _seed_hermetic_user_model(TEST_USER)
        pm = profile_manager.get_profile_manager()
        rt_dyn_dir = pm.get_realtime_dir(TEST_USER) / 'dynamics'
        rt_hres_zarr = rt_dyn_dir / 'HRES' / 'timeseries.zarr'
        rt_hres_zarr.parent.mkdir(parents=True, exist_ok=True)
        try:
            dates = pd.date_range(
                '2025-01-01', periods=DEFAULT_TEST_DAYS, freq='D'
            )
            leads = np.arange(1, EXPECTED_LEAD_TIME + 1, dtype=np.int64)
            t_idx = np.arange(len(dates), dtype=np.float32)[
                np.newaxis, :, np.newaxis
            ]
            p_mm = np.full(
                (1, len(dates), EXPECTED_LEAD_TIME), 5.0, dtype=np.float32
            ) + 0.008 * np.sin(0.3 * t_idx)
            t_degc = np.full(
                (1, len(dates), EXPECTED_LEAD_TIME), 15.0, dtype=np.float32
            ) + 2.0 * np.cos(0.2 * t_idx)
            ds_rt = xr.Dataset(
                {
                    'hres_total_precipitation': (
                        ('basin', 'date', 'lead_time'),
                        p_mm,
                    ),
                    'hres_temperature_2m': (
                        ('basin', 'date', 'lead_time'),
                        t_degc,
                    ),
                },
                coords={
                    'basin': np.array([TEST_BASIN], dtype=object),
                    'date': dates.to_numpy().astype('datetime64[ns]'),
                    'lead_time': leads,
                },
            )
            ds_rt.to_zarr(
                rt_hres_zarr, mode='w', zarr_format=2, consolidated=True
            )

            _upload_all_test_csvs(
                TEST_USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
            )
            ws_local = finetune_service.get_finetune_workspace_status(
                username=TEST_USER,
                basin_id=TEST_BASIN,
                model_id=SYNTH_MODEL_ID,
                forcing_mode='local_only',
            )
            assert ws_local['data_ready'] is True
            finetune_service.clear_finetune_data(TEST_USER, TEST_BASIN)

            q_rows = ['basin,date,streamflow']
            for i, dt in enumerate(dates):
                d_str = dt.strftime('%Y-%m-%d')
                q_rows.append(f'{TEST_BASIN},{d_str},{10.0 + 0.2 * i:.2f}')
            finetune_service.upload_finetune_csv(
                username=TEST_USER,
                basin_id=TEST_BASIN,
                data_type='streamflow',
                csv_content='\n'.join(q_rows),
                filename='usgs_streamflow.csv',
                units='m3/s',
            )

            ws = finetune_service.get_finetune_workspace_status(
                username=TEST_USER,
                basin_id=TEST_BASIN,
                model_id=SYNTH_MODEL_ID,
            )
            assert ws['data_ready'] is True
            assert ws['forcing_mode'] == 'global_only'
            assert ws['global_forcing_status']['has_basin_archive'] is True
            assert (
                ws['global_forcing_status']['fully_covers_streamflow'] is True
            )
            assert (
                'HRES'
                in ws['global_forcing_status']['available_global_products']
            )
            assert ws['timeseries']['input_products']['HRES']['has_precip']
            assert ws['timeseries']['input_products']['HRES']['has_temp']
            assert len(ws['timeseries']['dates']) == len(dates)
            assert np.allclose(ws['timeseries']['precip'], 5.0, atol=1e-2)
            assert np.allclose(
                ws['timeseries']['precip_global'], 5.0, atol=1e-2
            )
            assert ws['timeseries']['precip_local'] == []
            assert len(ws['timeseries']['streamflow_sim_base']) == len(dates)
            assert ws['session']['epoch_history'] == []
            assert ws['partition']['total_days'] == len(dates)

            step_global = finetune_service.run_finetune_epochs(
                username=TEST_USER,
                basin_id=TEST_BASIN,
                model_id=SYNTH_MODEL_ID,
                epochs=1,
                forcing_mode='global_only',
            )
            assert step_global['session']['current_epoch'] == 1
            assert len(step_global['session']['epoch_history']) == (
                EXPECTED_STEP1_EPOCH
            )
            prog = finetune_service.get_finetune_run_progress(
                TEST_USER, TEST_BASIN, model_id=SYNTH_MODEL_ID
            )
            assert (prog['status'], prog['step_epoch'], prog['percent']) == (
                'completed',
                1,
                pytest.approx(100.0),
            )
            # Backward-compatible call without model_id also resolves.
            prog_compat = finetune_service.get_finetune_run_progress(
                TEST_USER, TEST_BASIN
            )
            assert prog_compat['status'] == 'completed'
        finally:
            shutil.rmtree(rt_dyn_dir, ignore_errors=True)

    def test_select_scaler_source_prefers_base_for_epoch0(self) -> None:
        """prefer_base=True picks base_run_dir scaler even with local keys."""
        pm = profile_manager.get_profile_manager()
        root = pm.get_profile_dir(TEST_USER) / 'scaler_pref_test'
        base_dir = root / 'base'
        sess_dir = root / 'sess'
        for path, val in (
            (base_dir / 'scaler.zarr', 1.0),
            (sess_dir / 'run' / 'scaler.zarr', 99.0),
        ):
            ds = xr.Dataset(
                {
                    'local_precipitation': (
                        ('p',),
                        np.array([val], np.float32),
                    ),
                    'local_temperature': (('p',), np.array([val], np.float32)),
                },
                coords={'p': ['center']},
            )
            atomic_write_zarr_v2(
                ds, path, chunk_spec={}, coerce_string_coords=True
            )
        ep0_src = finetune_service._select_scaler_source_for_save(  # noqa: SLF001
            base_dir, sess_dir, has_local_weights=True, prefer_base=True
        )
        ep1_src = finetune_service._select_scaler_source_for_save(  # noqa: SLF001
            base_dir, sess_dir, has_local_weights=True, prefer_base=False
        )
        assert ep0_src == (base_dir / 'scaler.zarr').resolve()
        assert ep1_src == (sess_dir / 'run' / 'scaler.zarr').resolve()

    def test_symlink_and_corrupt_json_and_attr_dir_guards(self) -> None:
        """Corrupt/symlinked JSON and symlinked attr dirs are rejected."""
        _seed_hermetic_user_model(TEST_USER)
        pm = profile_manager.get_profile_manager()
        data_root = finetune_service._basin_data_root(TEST_USER, TEST_BASIN)  # noqa: SLF001
        sess_dir = finetune_service._session_root(  # noqa: SLF001
            TEST_USER, TEST_BASIN, SYNTH_MODEL_ID
        )
        data_root.mkdir(parents=True, exist_ok=True)
        sess_dir.mkdir(parents=True, exist_ok=True)

        # Corrupt upload_meta.json and session_state.json do not crash status.
        (data_root / 'upload_meta.json').write_text('{bad', encoding='utf-8')
        (sess_dir / 'session_state.json').write_text('{bad', encoding='utf-8')
        ws = finetune_service.get_finetune_workspace_status(
            TEST_USER, TEST_BASIN, SYNTH_MODEL_ID
        )
        assert ws['upload_meta'] == {}
        assert ws['session']['current_epoch'] == 0

        # Epoch-0 save tolerates corrupt session_state.json.
        saved = finetune_service.save_finetune_checkpoint_to_inventory(
            TEST_USER, TEST_BASIN, SYNTH_MODEL_ID, 0, 'Corrupt State Save'
        )
        assert saved['status'] == 'saved'

        with tempfile.TemporaryDirectory() as ext_tmp:
            ext_root = Path(ext_tmp)
            secret_json = ext_root / 'secret.json'
            secret_json.write_text('{"leaked": "yes"}', encoding='utf-8')
            meta_link = data_root / 'upload_meta.json'
            meta_link.unlink()
            make_symlink(meta_link, secret_json)
            assert finetune_service._read_json_dict(meta_link) == {}  # noqa: SLF001
            with pytest.raises(ValueError, match='symlink'):
                finetune_service._atomic_write_json(meta_link, {'ok': 1})  # noqa: SLF001
            assert json.loads(secret_json.read_text(encoding='utf-8')) == {
                'leaked': 'yes'
            }
            meta_link.unlink()

            # Symlinked attributes directory is skipped directly by service,
            # and ProfileManager also blocks symlinked caravan_csv subdir.
            ext_attrs = ext_root / 'ext_attrs'
            ext_attrs.mkdir()
            (ext_attrs / 'a.csv').write_text(
                f'gauge_id,secret_attr\n{TEST_BASIN},123.0\n', encoding='utf-8'
            )
            linked_attrs = ext_root / 'linked_attrs'
            make_symlink(linked_attrs, ext_attrs)
            with mock.patch.object(
                pm, 'get_caravan_attributes_dir', return_value=linked_attrs
            ):
                loaded_attrs = (
                    finetune_service._load_profile_static_attributes_for_basin(  # noqa: SLF001
                        TEST_USER, TEST_BASIN
                    )
                )
            assert 'secret_attr' not in loaded_attrs

    def test_evaluate_dataset_predictions_weights_loss_by_batch_size(
        self,
    ) -> None:
        """Mean evaluation loss weights each batch by its sample count."""

        class _FakeModel(torch.nn.Module):
            def pre_model_hook(
                self, batch: dict[str, object], *, is_train: bool
            ) -> dict[str, object]:
                _ = is_train
                return batch

            def forward(self, batch: dict[str, object]) -> dict[str, object]:
                return batch

            def point_prediction(
                self, output: dict[str, object]
            ) -> torch.Tensor:
                pred = output['pred']
                assert isinstance(pred, torch.Tensor)
                return pred

        dates = pd.date_range('2022-01-01', periods=4, freq='D')
        b1_dates = np.array([[dates[0]], [dates[1]], [dates[2]]])
        b2_dates = np.array([[dates[3]]])
        fake_batches = [
            {'pred': torch.ones((3, 1, 1)), 'loss': 1.0, 'date': b1_dates},
            {'pred': torch.ones((1, 1, 1)), 'loss': 5.0, 'date': b2_dates},
        ]
        scaler = mock.MagicMock()
        scaler.scaler = xr.Dataset(
            {'streamflow': (('parameter',), np.array([0.0, 1.0]))},
            coords={'parameter': ['center', 'scale']},
        )
        ds = mock.MagicMock()
        ds.lead_time = 1
        ctx = finetune_service._EpochEvalContext(  # noqa: SLF001
            model=_FakeModel(),
            train_eval_ds=ds,
            val_ds=ds,
            loss_obj=lambda out, _xs: (torch.tensor(out['loss']), None),  # type: ignore[arg-type]
            scaler=scaler,
            common_dates=dates,
            obs_series=np.ones(4, dtype=np.float32),
            train_mask=np.array([True, True, False, False]),
            val_mask=np.array([False, False, True, True]),
            lead_time=1,
            unfrozen_parts=[],
        )
        with mock.patch.object(
            finetune_service, '_make_loader', return_value=fake_batches
        ):
            mean_loss, _, _ = finetune_service._evaluate_dataset_predictions(  # noqa: SLF001
                ctx, ds
            )
        # (3 * 1.0 + 1 * 5.0) / 4 == 2.0 (unweighted would be 3.0).
        assert mean_loss == pytest.approx(2.0)

    def test_nondict_list_inputs_and_handoff_lstm_compatibility(self) -> None:
        """List configs group compound prefixes & Handoff omits local key."""
        pm = profile_manager.get_profile_manager()
        root = pm.get_profile_dir(TEST_USER) / 'list_cfg_test'
        root.mkdir(parents=True, exist_ok=True)
        base_cfg = Config(
            {
                'experiment_name': 'handoff_test',
                'run_dir': str(root),
                'base_run_dir': str(root),
                'dataset': 'multimet',
                'model': 'handoff_forecast_lstm',
                'head': 'regression',
                'loss': 'MSE',
                'optimizer': 'Adam',
                'initial_learning_rate': 1e-3,
                'learning_rate_strategy': 'ConstantLR',
                'batch_size': 8,
                'epochs': 1,
                'hidden_size': 8,
                'seq_length': 14,
                'forecast_overlap': 7,
                'lead_time': 3,
                'predict_last_n': 3,
                'hindcast_inputs': ['era5_land_total_precipitation_sum'],
                'forecast_inputs': ['era5_land_total_precipitation_sum'],
                'static_attributes': ['area'],
                'target_variables': ['streamflow'],
                'statics_embedding': {'type': 'fc', 'hiddens': [8]},
                'hindcast_embedding': {'type': 'fc', 'hiddens': [8]},
                'forecast_embedding': {'type': 'fc', 'hiddens': [8]},
                'state_handoff_network': {
                    'type': 'fc',
                    'hiddens': [8],
                    'activation': 'tanh',
                    'dropout': 0.0,
                },
                'output_activation': 'linear',
                'output_dropout': 0.0,
                'initial_forget_bias': 3,
                'device': 'cpu',
                'compile': False,
            },
            dev_mode=True,
        )
        partition: dict[str, object] = {
            'effective_seq_length': 10,
            'train_start_date': '2022-01-01',
            'train_end_date': '2022-01-20',
            'validation_start_date': '2022-01-23',
            'validation_end_date': '2022-02-10',
        }
        ft_cfg = finetune_service._build_finetune_config(  # noqa: SLF001
            base_cfg,
            base_run_dir=root,
            run_dir=root / 'run',
            zarr_root=root / 'zarr',
            global_dyn_dir=root / 'global',
            attr_path=root / 'attr.zarr',
            partition=partition,
            lead_time=3,
            lr_val=1e-3,
            loss_val='MSE',
            lr_strat_val='ConstantLR',
            bs_val=8,
            include_local_forcing=False,
        )
        assert list(ft_cfg.hindcast_inputs) == [
            'era5_land_total_precipitation_sum'
        ]
        assert list(ft_cfg.forecast_inputs) == [
            'era5_land_total_precipitation_sum'
        ]
        assert ft_cfg.forecast_overlap == 7

        # Interleaved flat list order and forecast_overlap=0 are preserved;
        # include_local_forcing=True is rejected on HandoffForecastLSTM.
        interleaved = ['era5_precip', 'cpc_precip', 'era5_temp']
        cfg_zero = Config(
            {
                **base_cfg.as_dict(),
                'forecast_overlap': 0,
                'hindcast_inputs': list(interleaved),
                'forecast_inputs': list(interleaved),
            },
            dev_mode=True,
        )
        ft_zero = finetune_service._build_finetune_config(  # noqa: SLF001
            cfg_zero,
            base_run_dir=root,
            run_dir=root / 'run_z',
            zarr_root=root / 'zarr',
            global_dyn_dir=root / 'global',
            attr_path=root / 'attr.zarr',
            partition=partition,
            lead_time=3,
            lr_val=1e-3,
            loss_val='MSE',
            lr_strat_val='ConstantLR',
            bs_val=8,
            include_local_forcing=False,
        )
        assert ft_zero.hindcast_inputs == interleaved
        assert ft_zero.forecast_inputs == interleaved
        assert ft_zero.forecast_overlap == 0
        with pytest.raises(ValueError, match='local forcing'):
            finetune_service._build_finetune_config(  # noqa: SLF001
                cfg_zero,
                base_run_dir=root,
                run_dir=root / 'run_bad',
                zarr_root=root / 'zarr',
                global_dyn_dir=root / 'global',
                attr_path=root / 'attr.zarr',
                partition=partition,
                lead_time=3,
                lr_val=1e-3,
                loss_val='MSE',
                lr_strat_val='ConstantLR',
                bs_val=8,
                include_local_forcing=True,
            )

        # HandoffForecastLSTM has no shared_embeddings_fc (grp_mod is None).
        dummy_ds = xr.Dataset(
            {
                'era5_land_total_precipitation_sum': (
                    ('sample',),
                    np.array([1.0, 2.0], dtype=np.float32),
                ),
                'area': (('sample',), np.array([10.0, 20.0], dtype=np.float32)),
                'streamflow': (
                    ('sample',),
                    np.array([0.5, 1.5], dtype=np.float32),
                ),
            }
        )
        scaler = Scaler(
            scaler_dir=root,
            calculate_scaler=True,
            custom_normalization={},
            dataset=dummy_ds,
        )
        assert scaler.scaler is not None
        atomic_write_zarr_v2(
            scaler.scaler.compute().astype(np.float32),
            root / 'scaler.zarr',
            chunk_spec={},
            coerce_string_coords=True,
        )
        base_cfg.dump_config(folder=root)
        model = get_model(base_cfg)
        torch.save(model.state_dict(), root / 'model_epoch001.pt')
        spec = finetune_service._build_finetune_modules_spec(  # noqa: SLF001
            ['shared_embeddings_fc.local_forcing'], model
        )
        assert spec == {'forecast_head': True}

        info = finetune_service._inspect_model_from_run_dir(  # noqa: SLF001
            'handoff_test',
            'Handoff',
            root,
            extra_local_products={
                'local_forcing': ['local_precipitation', 'local_temperature']
            },
        )
        assert info['base_hindcast_products'] == ['era5_land']
        assert finetune_service._default_finetune_modules_for_model(info) == [  # noqa: SLF001
            'forecast_head'
        ]

        # _iter_product_zarrs prioritizes folder order ahead of base dir order,
        # and ERA5_LAND includes era5land_total_precipitation.
        era5_spec = next(
            s
            for s in finetune_service._FINETUNE_INPUT_PRODUCT_SPECS  # noqa: SLF001
            if s.product == 'ERA5_LAND'
        )
        assert 'era5land_total_precipitation' in era5_spec.precip_vars
        rt_cpc = (
            pm.get_realtime_dynamics_dir(TEST_USER) / 'CPC' / 'timeseries.zarr'
        )
        hist_hres = pm.get_dynamics_dir(TEST_USER) / 'HRES' / 'timeseries.zarr'
        for zp in (rt_cpc, hist_hres):
            zp.mkdir(parents=True, exist_ok=True)
            (zp / '.zgroup').write_text('{"zarr_format": 2}', encoding='utf-8')
        ordered = [
            folder
            for folder, _ in finetune_service._iter_product_zarrs(  # noqa: SLF001
                TEST_USER, ('HRES', 'CPC')
            )
        ]
        assert ordered.index('HRES') < ordered.index('CPC')

    def test_downgrade_to_global_only_reloads_forcing_and_digest(self) -> None:
        """Downgrade reloads global forcing, Zarr stores, dates, and digest."""
        user = 'test_ft_downgrade_user'
        _populate_test_watershed_and_attrs(user)
        _seed_hermetic_user_model(user)
        finetune_service.clear_finetune_data(user, TEST_BASIN)

        dates = pd.date_range('2021-01-01', periods=DEFAULT_TEST_DAYS, freq='D')
        shape = (len(dates), EXPECTED_LEAD_TIME)
        raw_uploaded = {
            'precip': (dates, np.full(shape, 1.0, dtype=np.float32)),
            'temp': (dates, np.full(shape, 2.0, dtype=np.float32)),
            'streamflow': (dates, np.full((len(dates), 1), 0.5, np.float32)),
        }
        rt_p = (dates, np.full(shape, 9.0, dtype=np.float32), 'ERA5')
        rt_t = (dates, np.full(shape, 15.0, dtype=np.float32), 'ERA5')

        class _NoLocalModel:
            dynamic_embedding_modules = ()

        def _prep(
            rt_pair: dict[str, object],
            mode: str | None,
            *,
            has_global: object = True,
        ) -> tuple[object, list[pd.DatetimeIndex]]:
            seen_dates: list[pd.DatetimeIndex] = []
            with tempfile.TemporaryDirectory(prefix='r4_dg_') as tmp_run:
                tmp = Path(tmp_run)
                with (
                    mock.patch.object(
                        finetune_service,
                        '_load_raw_uploaded_arrays',
                        return_value=raw_uploaded,
                    ),
                    mock.patch.object(
                        finetune_service,
                        '_extract_realtime_forcing_pair',
                        return_value=rt_pair,
                    ),
                    mock.patch.object(
                        finetune_service,
                        'get_model_class',
                        return_value=_NoLocalModel,
                    ),
                    mock.patch.object(
                        finetune_service,
                        '_prepare_finetune_zarr_stores',
                        side_effect=lambda _u, _c, _b, d, **_kw: (
                            seen_dates.append(d)
                            or (tmp / 'gdyn', tmp / 'attr.zarr')
                        ),
                    ),
                    mock.patch.object(
                        finetune_service,
                        '_has_native_global_inputs',
                        **{'side_effect': has_global}
                        if isinstance(has_global, list)
                        else {'return_value': has_global},
                    ),
                    mock.patch.object(
                        finetune_service,
                        '_build_finetune_config',
                        return_value=mock.MagicMock(),
                    ),
                    mock.patch.object(
                        finetune_service, '_prepare_leak_free_scaler'
                    ),
                ):
                    bundle = finetune_service._prepare_finetune_run_config(  # noqa: SLF001
                        user, TEST_BASIN, SYNTH_MODEL_ID, tmp, forcing_mode=mode
                    )
            return bundle, seen_dates

        rt_both = {'precip': rt_p, 'temp': rt_t}
        go_bundle, _ = _prep(rt_both, 'global_only')
        statics = finetune_service._load_profile_static_attributes_for_basin(  # noqa: SLF001
            user, TEST_BASIN
        )
        stale_digest = finetune_service._compute_input_data_digest(  # noqa: SLF001
            'global_only', raw_uploaded, statics
        )
        ws_loaded = finetune_service._load_uploaded_arrays(  # noqa: SLF001
            user,
            TEST_BASIN,
            target_lead_time=EXPECTED_LEAD_TIME,
            forcing_mode='global_only',
            raw_uploaded=raw_uploaded,
            precomputed_rt=(rt_p, rt_t),
        )
        local_zarr = (
            finetune_service._basin_data_root(user, TEST_BASIN)  # noqa: SLF001
            / 'zarr_store'
            / 'local_dyn'
            / 'LOCAL_FORCING'
            / 'timeseries.zarr'
        )
        for req_mode in ('global_and_local', None):
            bundle, _ = _prep(rt_both, req_mode)
            assert bundle.include_local is False
            assert bundle.resolved_forcing_mode == 'global_only'
            assert bundle.input_data_digest == go_bundle.input_data_digest
            assert bundle.input_data_digest != stale_digest
            with xr.open_zarr(local_zarr, decode_timedelta=False) as ds_loc:
                assert np.allclose(ds_loc['local_precipitation'].to_numpy(), 9)
            state = {
                'forcing_mode': 'global_only',
                'input_data_digest': bundle.input_data_digest,
                'epoch_history': [{'epoch': 1}],
            }
            with mock.patch.object(
                finetune_service, '_wipe_session_artifacts'
            ) as wipe_mock:
                out = finetune_service._reset_stale_session_if_digest_changed(  # noqa: SLF001
                    (user, TEST_BASIN, SYNTH_MODEL_ID),
                    state,
                    'global_only',
                    ws_loaded,
                    target_lead_time=EXPECTED_LEAD_TIME,
                )
            wipe_mock.assert_not_called()
            assert out == state

        # Shifted global dates refresh partition and global Zarr stores.
        rt_dates = dates[10:]
        rt_shifted = {
            'precip': (
                rt_dates,
                np.full((len(rt_dates), EXPECTED_LEAD_TIME), 9.0, np.float32),
                'ERA5',
            ),
            'temp': (
                rt_dates,
                np.full((len(rt_dates), EXPECTED_LEAD_TIME), 15.0, np.float32),
                'ERA5',
            ),
        }
        go_sh, _ = _prep(rt_shifted, 'global_only')
        dg_sh, seen = _prep(rt_shifted, 'global_and_local')
        assert dg_sh.common_dates.equals(rt_dates)
        assert dg_sh.partition == go_sh.partition
        assert dg_sh.input_data_digest == go_sh.input_data_digest
        assert len(seen) == 2
        assert seen[0].equals(dates)
        assert seen[1].equals(rt_dates)
        with pytest.raises(ValueError, match='does not support local forcing'):
            _prep(rt_shifted, 'global_and_local', has_global=[True, False])

        # Missing rt_p with has_native_global=True matches global_only error.
        for req_mode in ('global_only', 'global_and_local'):
            with pytest.raises(
                ValueError, match='Streamflow and input forcing data'
            ):
                _prep({'precip': None, 'temp': rt_t}, req_mode)


@pytest.mark.integration
class FineTuneWorkflowIntegrationTests(unittest.TestCase):
    """Integration tests for interactive fine-tuning workflows and saves."""

    _USER = 'test_ft_workflow_user'

    def setUp(self) -> None:
        """Prepare test basin, hermetic model, and clean workspace."""
        _populate_test_watershed_and_attrs(self._USER)
        _seed_hermetic_user_model(self._USER)
        finetune_service.clear_finetune_data(self._USER, TEST_BASIN)

    def test_local_forcing_scaler_invariant_to_validation_window_spike(
        self,
    ) -> None:
        """10000.0 spike on date >= validation_start_date never leaks."""
        _upload_all_test_csvs(
            self._USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
        )
        ws = finetune_service.get_finetune_workspace_status(
            self._USER, TEST_BASIN, SYNTH_MODEL_ID, split_ratio=0.70
        )
        part = ws['partition']
        dates = pd.date_range('2021-01-01', periods=DEFAULT_TEST_DAYS, freq='D')
        train_end = pd.Timestamp(str(part['train_end_date']))
        val_start = pd.Timestamp(str(part['validation_start_date']))

        finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epochs=1,
            split_ratio=0.70,
        )
        pm = profile_manager.get_profile_manager()
        scaler_path = (
            pm.get_profile_dir(self._USER)
            / 'finetune_workspace'
            / TEST_BASIN
            / SYNTH_MODEL_ID
            / 'run'
            / 'scaler.zarr'
        )
        with xr.open_zarr(scaler_path, decode_timedelta=False) as ds_clean:
            clean_center = float(
                ds_clean['local_precipitation'].sel(parameter='center').values
            )
            clean_scale = float(
                ds_clean['local_precipitation'].sel(parameter='scale').values
            )

        # Inject 10000.0 strictly on date >= validation_start_date AND on
        # issue_date == train_end at lead >= 2 (crossing train_end_date).
        overrides: dict[tuple[int, int], float] = {}
        for idx, dt in enumerate(dates):
            if dt >= val_start:
                for k in range(EXPECTED_LEAD_TIME):
                    overrides[(idx, k)] = 10000.0
            elif dt == train_end:
                for k in range(1, EXPECTED_LEAD_TIME):
                    overrides[(idx, k)] = 10000.0

        finetune_service.clear_finetune_data(self._USER, TEST_BASIN)
        _upload_all_test_csvs(
            self._USER,
            TEST_BASIN,
            num_days=DEFAULT_TEST_DAYS,
            precip_override=overrides,
        )
        finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epochs=1,
            split_ratio=0.70,
        )
        with xr.open_zarr(scaler_path, decode_timedelta=False) as ds_spiked:
            spiked_center = float(
                ds_spiked['local_precipitation'].sel(parameter='center').values
            )
            spiked_scale = float(
                ds_spiked['local_precipitation'].sel(parameter='scale').values
            )

        assert spiked_center == pytest.approx(clean_center, rel=0.0, abs=1e-6)
        assert spiked_scale == pytest.approx(clean_scale, rel=0.0, abs=1e-6)

    def test_interactive_pause_resume_and_module_freezing(self) -> None:
        """Verify freezing, StepLR, best_epoch, split_ratio=None, & digest."""
        _upload_all_test_csvs(
            self._USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
        )

        status_70 = finetune_service.get_finetune_workspace_status(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            split_ratio=0.70,
        )
        status_85 = finetune_service.get_finetune_workspace_status(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            split_ratio=0.85,
        )
        assert status_70['data_ready']
        part_70 = status_70['partition']
        assert part_70['split_date'] < status_85['partition']['split_date']
        gap_days = (
            pd.Timestamp(part_70['validation_start_date'])
            - pd.Timestamp(part_70['train_end_date'])
        ).days
        assert gap_days == EXPECTED_LEAD_TIME

        # split_ratio=None must cleanly default to 0.70.
        step1 = finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epochs=EXPECTED_STEP1_EPOCH,
            learning_rate=5e-3,
            loss='MSE',
            learning_rate_strategy='ConstantLR',
            batch_size=16,
            finetune_modules=['head', 'shared_embeddings_fc.local_forcing'],
            split_ratio=None,
        )
        assert step1['session']['status'] == 'paused'
        assert step1['session']['current_epoch'] == EXPECTED_STEP1_EPOCH
        assert step1['session']['best_epoch'] is not None
        assert step1['session']['best_val_loss'] is not None
        history1 = step1['session']['epoch_history']
        assert len(history1) == EXPECTED_STEP1_HISTORY_LEN
        assert [e['epoch'] for e in history1] == [0, 1, 2]

        pm = profile_manager.get_profile_manager()
        base_ckpt = (
            pm.get_model_runs_dir(self._USER)
            / SYNTH_MODEL_RUN
            / 'model_epoch001.pt'
        )
        sess_run_dir = (
            pm.get_profile_dir(self._USER)
            / 'finetune_workspace'
            / TEST_BASIN
            / SYNTH_MODEL_ID
            / 'run'
        )
        ft_ckpt_2 = sess_run_dir / 'model_epoch002.pt'
        opt_ckpt_2 = sess_run_dir / 'optimizer_state_epoch002.pt'
        assert ft_ckpt_2.is_file()
        assert opt_ckpt_2.is_file()

        base_sd = torch.load(base_ckpt, map_location='cpu', weights_only=True)
        ft_sd = torch.load(ft_ckpt_2, map_location='cpu', weights_only=True)
        for key, base_tensor in base_sd.items():
            if key.startswith(('hindcast_lstm.', 'forecast_lstm.')):
                torch.testing.assert_close(
                    ft_sd[key], base_tensor, rtol=0.0, atol=0.0
                )
        assert not torch.equal(
            ft_sd['head.net.0.weight'], base_sd['head.net.0.weight']
        )

        step2 = finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epochs=1,
            learning_rate=5e-4,
            loss='NSE',
            learning_rate_strategy='StepLR',
            batch_size=16,
            finetune_modules=['head', 'forecast_lstm'],
            split_ratio=0.70,
        )
        assert step2['session']['status'] == 'paused'
        assert step2['session']['current_epoch'] == EXPECTED_STEP2_EPOCH
        history2 = step2['session']['epoch_history']
        assert len(history2) == EXPECTED_STEP2_HISTORY_LEN
        assert [e['epoch'] for e in history2] == [0, 1, 2, 3]
        assert history2[-1]['learning_rate'] == pytest.approx(5e-4)

        with pytest.raises(KeyError, match='Unknown finetune module'):
            finetune_service.run_finetune_epochs(
                username=self._USER,
                basin_id=TEST_BASIN,
                model_id=SYNTH_MODEL_ID,
                epochs=1,
                finetune_modules=['non_existent_layer'],
            )

        # Re-uploading modified streamflow resets stale session cleanly.
        modified_csv = _build_test_csv_strings(
            num_days=DEFAULT_TEST_DAYS, streamflow_offset=5.0
        )['streamflow']
        finetune_service.upload_finetune_csv(
            username=self._USER,
            basin_id=TEST_BASIN,
            data_type='streamflow',
            csv_content=modified_csv,
            filename='streamflow_v2.csv',
            units='mm/day',
        )
        ws_after_reupload = finetune_service.get_finetune_workspace_status(
            self._USER, TEST_BASIN, SYNTH_MODEL_ID
        )
        assert ws_after_reupload['session']['current_epoch'] == 0
        assert ws_after_reupload['session']['epoch_history'] == []

        reset_res = finetune_service.reset_finetune_session(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
        )
        assert reset_res['session']['current_epoch'] == 0
        assert reset_res['session']['epoch_history'] == []
        assert reset_res['data_ready']
        assert (
            finetune_service.get_finetune_run_progress(
                self._USER, TEST_BASIN, model_id=SYNTH_MODEL_ID
            )['status']
            == 'idle'
        )

    def test_steplr_pause_resume_preserves_decayed_lr_and_caps_drop(
        self,
    ) -> None:
        """StepLR caps huge drop=200 & preserves decayed LR on resume."""
        _seed_hermetic_user_model(
            self._USER,
            run_name='steplr_model',
            learning_rate_epochs_drop=200,
        )
        _upload_all_test_csvs(
            self._USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
        )
        step1 = finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id='user_steplr_model',
            epochs=5,
            learning_rate=1e-3,
            loss='MSE',
            learning_rate_strategy='StepLR',
            batch_size=32,
            finetune_modules=['head', 'shared_embeddings_fc.local_forcing'],
        )
        # After 5 epochs (capped 200 -> 5), StepLR decays LR by 0.5 -> 5e-4.
        assert step1['session']['epoch_history'][-1][
            'next_learning_rate'
        ] == pytest.approx(5e-4)

        # Resume with same requested learning_rate=1e-3 -> keeps decayed 5e-4!
        step2 = finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id='user_steplr_model',
            epochs=1,
            learning_rate=1e-3,
            loss='MSE',
            learning_rate_strategy='StepLR',
            batch_size=32,
            finetune_modules=['head', 'shared_embeddings_fc.local_forcing'],
        )
        assert step2['session']['epoch_history'][-1][
            'learning_rate'
        ] == pytest.approx(5e-4)

        # Explicitly changing learning_rate=2e-3 overrides the decayed LR!
        step3 = finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id='user_steplr_model',
            epochs=1,
            learning_rate=2e-3,
            loss='MSE',
            learning_rate_strategy='StepLR',
            batch_size=32,
            finetune_modules=['head', 'shared_embeddings_fc.local_forcing'],
        )
        assert step3['session']['epoch_history'][-1][
            'learning_rate'
        ] == pytest.approx(2e-3)

    def test_cancellation_and_clip_targets_to_zero(self) -> None:
        """Cancellation stops cleanly; clip_targets_to_zero >= 0."""
        _seed_hermetic_user_model(
            self._USER,
            run_name='clipped_model',
            clip_targets_to_zero=['streamflow'],
        )
        _upload_all_test_csvs(
            self._USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
        )

        # Cooperative cancellation leaves no orphan epoch checkpoint.
        with (
            mock.patch.object(
                finetune_service,
                'check_current_job_cancelled',
                side_effect=JobCancelledError('cancelled in test'),
            ),
            pytest.raises(JobCancelledError),
        ):
            finetune_service.run_finetune_epochs(
                username=self._USER,
                basin_id=TEST_BASIN,
                model_id='user_clipped_model',
                epochs=2,
            )
        prog = finetune_service.get_finetune_run_progress(
            self._USER, TEST_BASIN, model_id='user_clipped_model'
        )
        assert prog['status'] == 'cancelled'

        # Verify clip_targets_to_zero clips all unscaled predictions >= 0.0.
        res = finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id='user_clipped_model',
            epochs=1,
            learning_rate=1e-3,
        )
        preds = [
            v
            for v in res['session']['epoch_history'][-1]['streamflow_sim_lead1']
            if v is not None
        ]
        assert preds
        assert all(v >= 0.0 for v in preds)

    def test_epoch0_baseline_excludes_untrained_local_forcing(self) -> None:
        """Epoch 0 baseline with global inputs skips untrained local."""
        pm = profile_manager.get_profile_manager()
        era5_zarr = pm.get_dynamics_dir(self._USER) / 'ERA5' / 'timeseries.zarr'
        dates = pd.date_range('2021-01-01', periods=DEFAULT_TEST_DAYS, freq='D')
        era5_p = np.full(
            (1, len(dates), EXPECTED_LEAD_TIME), 3.0, dtype=np.float32
        )
        era5_t = np.full(
            (1, len(dates), EXPECTED_LEAD_TIME), 14.0, dtype=np.float32
        )
        ds_era5 = xr.Dataset(
            {
                'era5_precip': (('basin', 'date', 'lead_time'), era5_p),
                'era5_total_precipitation': (
                    ('basin', 'date', 'lead_time'),
                    era5_p,
                ),
                'era5_temperature_2m': (('basin', 'date', 'lead_time'), era5_t),
            },
            coords={
                'basin': np.array([TEST_BASIN], dtype=object),
                'date': dates,
                'lead_time': np.arange(1, EXPECTED_LEAD_TIME + 1),
            },
        )
        atomic_write_zarr_v2(
            ds_era5,
            era5_zarr,
            chunk_spec={
                'basin': 1,
                'date': len(dates),
                'lead_time': EXPECTED_LEAD_TIME,
            },
        )
        _upload_all_test_csvs(
            self._USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
        )

        ws_global = finetune_service.get_finetune_workspace_status(
            self._USER, TEST_BASIN, SYNTH_MODEL_ID, forcing_mode='global_only'
        )
        ws_both = finetune_service.get_finetune_workspace_status(
            self._USER,
            TEST_BASIN,
            SYNTH_MODEL_ID,
            forcing_mode='global_and_local',
        )
        assert (
            ws_global['timeseries']['streamflow_sim_base']
            == (ws_both['timeseries']['streamflow_sim_base'])
        )

    def test_status_preview_forcing_mode_preserves_trained_session(
        self,
    ) -> None:
        """Read-only status preview with different forcing_mode keeps run."""
        pm = profile_manager.get_profile_manager()
        era5_zarr = pm.get_dynamics_dir(self._USER) / 'ERA5' / 'timeseries.zarr'
        dates = pd.date_range('2021-01-01', periods=DEFAULT_TEST_DAYS, freq='D')
        era5_p = np.full(
            (1, len(dates), EXPECTED_LEAD_TIME), 3.0, dtype=np.float32
        )
        era5_t = np.full(
            (1, len(dates), EXPECTED_LEAD_TIME), 14.0, dtype=np.float32
        )
        ds_era5 = xr.Dataset(
            {
                'era5_precip': (('basin', 'date', 'lead_time'), era5_p),
                'era5_total_precipitation': (
                    ('basin', 'date', 'lead_time'),
                    era5_p,
                ),
                'era5_temperature_2m': (('basin', 'date', 'lead_time'), era5_t),
            },
            coords={
                'basin': np.array([TEST_BASIN], dtype=object),
                'date': dates,
                'lead_time': np.arange(1, EXPECTED_LEAD_TIME + 1),
            },
        )
        atomic_write_zarr_v2(
            ds_era5,
            era5_zarr,
            chunk_spec={
                'basin': 1,
                'date': len(dates),
                'lead_time': EXPECTED_LEAD_TIME,
            },
        )
        _upload_all_test_csvs(
            self._USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
        )

        trained = finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epochs=1,
            forcing_mode='global_and_local',
        )
        assert trained['session']['current_epoch'] == 1
        assert len(trained['session']['epoch_history']) == EXPECTED_STEP1_EPOCH

        sess_dir = (
            pm.get_profile_dir(self._USER)
            / 'finetune_workspace'
            / TEST_BASIN
            / SYNTH_MODEL_ID
        )
        ckpt_path = sess_dir / 'run' / 'model_epoch001.pt'
        state_path = sess_dir / 'session_state.json'
        assert ckpt_path.is_file()
        assert state_path.is_file()

        # Previewing global_only must NOT wipe the trained session or ckpts.
        ws_preview = finetune_service.get_finetune_workspace_status(
            self._USER,
            TEST_BASIN,
            SYNTH_MODEL_ID,
            forcing_mode='global_only',
        )
        assert ws_preview['forcing_mode'] == 'global_only'
        assert ws_preview['session']['current_epoch'] == 1
        assert len(ws_preview['session']['epoch_history']) == (
            EXPECTED_STEP1_EPOCH
        )
        assert ckpt_path.is_file()
        assert state_path.is_file()

        ws_restored = finetune_service.get_finetune_workspace_status(
            self._USER,
            TEST_BASIN,
            SYNTH_MODEL_ID,
            forcing_mode='global_and_local',
        )
        assert ws_restored['session']['current_epoch'] == 1
        assert len(ws_restored['session']['epoch_history']) == (
            EXPECTED_STEP1_EPOCH
        )

        # Saving epoch 0 of a base model without local weights records
        # global_only in model_meta.json even after global_and_local training.
        ep0_save = finetune_service.save_finetune_checkpoint_to_inventory(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epoch=0,
            model_name='Epoch Zero Snapshot',
        )
        assert ep0_save['meta']['uses_local_forcing'] is False
        assert ep0_save['meta']['forcing_mode'] == 'global_only'

        # Saving epoch 0 of a base model WITH local weights and no
        # model_meta.json forcing_mode falls back to global_and_local rather
        # than inheriting a stale sess_state['forcing_mode'].
        sess_state_path = (
            finetune_service._session_root(  # noqa: SLF001
                self._USER, TEST_BASIN, SYNTH_MODEL_ID
            )
            / 'session_state.json'
        )
        orig_sess_text = sess_state_path.read_text(encoding='utf-8')
        try:
            patched = json.loads(orig_sess_text)
            patched['forcing_mode'] = 'local_only'
            sess_state_path.write_text(json.dumps(patched), encoding='utf-8')
            with (
                mock.patch.object(
                    finetune_service,
                    '_state_dict_has_local_forcing',
                    return_value=True,
                ),
                mock.patch.object(
                    finetune_service, 'read_model_meta', return_value={}
                ),
            ):
                ep0_loc = (
                    finetune_service.save_finetune_checkpoint_to_inventory(
                        username=self._USER,
                        basin_id=TEST_BASIN,
                        model_id=SYNTH_MODEL_ID,
                        epoch=0,
                        model_name='Epoch Zero Local Fallback',
                    )
                )
            assert ep0_loc['meta']['forcing_mode'] == 'global_and_local'
        finally:
            sess_state_path.write_text(orig_sess_text, encoding='utf-8')

        # Baseline cache signature for a ghost user must not create its dir.
        self._assert_round3_ghost_sig_and_downgrade()

    def _assert_round3_ghost_sig_and_downgrade(self) -> None:
        pm = profile_manager.get_profile_manager()
        ghost = 'ghost_r3_ft_sig'
        assert not (pm.profiles_dir / ghost).exists()
        finetune_service._compute_baseline_cache_signature(  # noqa: SLF001
            (ghost, TEST_BASIN, SYNTH_MODEL_ID), 'global_only', {}
        )
        assert not (pm.profiles_dir / ghost).exists()

        # Downgrading include_local=False on a model without local-forcing
        # support also updates resolved_forcing_mode to 'global_only'.
        class _NoLocalModel:
            dynamic_embedding_modules = ()

        with (
            tempfile.TemporaryDirectory(prefix='r3_downgrade_') as tmp_run,
            mock.patch.object(
                finetune_service,
                'get_model_class',
                return_value=_NoLocalModel,
            ),
            mock.patch.object(
                finetune_service,
                '_has_native_global_inputs',
                return_value=True,
            ),
            mock.patch.object(
                finetune_service,
                '_build_finetune_config',
                return_value=mock.MagicMock(),
            ),
            mock.patch.object(finetune_service, '_prepare_leak_free_scaler'),
        ):
            bundle = finetune_service._prepare_finetune_run_config(  # noqa: SLF001
                self._USER,
                TEST_BASIN,
                SYNTH_MODEL_ID,
                Path(tmp_run),
                forcing_mode='global_and_local',
            )
        assert bundle.include_local is False
        assert bundle.resolved_forcing_mode == 'global_only'

    def _assert_same_slug_and_rollback(self) -> None:
        pm = profile_manager.get_profile_manager()
        legacy_base = pm.get_model_runs_dir(self._USER) / SYNTH_MODEL_RUN
        assert legacy_base.is_dir()
        same_slug_res = finetune_service.save_finetune_checkpoint_to_inventory(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epoch=2,
            model_name=SYNTH_MODEL_RUN,
        )
        assert same_slug_res['status'] == 'saved'
        migrated_dir = pm.get_user_model_dir(SYNTH_MODEL_RUN, self._USER)
        assert (migrated_dir / 'model_epoch002.pt').is_file()
        assert (migrated_dir / 'config.yml').is_file()
        assert (migrated_dir / 'scaler.zarr').is_dir()
        assert not legacy_base.exists()

        # Verify 3-way rollback preserves existing target_dir on swap failure.
        real_replace = Path.replace

        def _fail_stage_swap(self_p: Path, dst_p: Path) -> Path:
            if '.tmp' in self_p.name and dst_p == migrated_dir:
                raise OSError('Simulated atomic swap failure')
            return real_replace(self_p, dst_p)

        with (
            mock.patch.object(Path, 'replace', _fail_stage_swap),
            pytest.raises(OSError, match='Simulated atomic swap failure'),
        ):
            finetune_service.save_finetune_checkpoint_to_inventory(
                username=self._USER,
                basin_id=TEST_BASIN,
                model_id=SYNTH_MODEL_ID,
                epoch=1,
                model_name=SYNTH_MODEL_RUN,
            )
        assert (migrated_dir / 'model_epoch002.pt').is_file()

    def test_save_finetune_checkpoint_to_inventory_and_consistency(
        self,
    ) -> None:
        """Save checkpoint cleanly with same-slug safety & consistency."""
        _upload_all_test_csvs(
            self._USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
        )
        finetune_service.run_finetune_epochs(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epochs=2,
            learning_rate=5e-3,
            loss='MSE',
            learning_rate_strategy='ConstantLR',
            batch_size=16,
            finetune_modules=['head', 'shared_embeddings_fc.local_forcing'],
            split_ratio=0.70,
        )
        pm = profile_manager.get_profile_manager()
        ft_ckpt_2 = (
            pm.get_profile_dir(self._USER)
            / 'finetune_workspace'
            / TEST_BASIN
            / SYNTH_MODEL_ID
            / 'run'
            / 'model_epoch002.pt'
        )
        ft_sd = torch.load(ft_ckpt_2, map_location='cpu', weights_only=True)

        saved_info = finetune_service.save_finetune_checkpoint_to_inventory(
            username=self._USER,
            basin_id=TEST_BASIN,
            model_id=SYNTH_MODEL_ID,
            epoch=2,
            model_name='My Saved Basin Model',
        )
        assert saved_info['status'] == 'saved'
        saved_id = str(saved_info['saved_model_id'])
        assert saved_id == 'user_my_saved_basin_model'

        # Exported config.yml, scaler.zarr, state_dict, & meta match.
        expected_user_dir = pm.get_user_model_dir(
            'my_saved_basin_model', self._USER
        )
        saved_cfg = Config(expected_user_dir / 'config.yml', dev_mode=True)
        assert 'local_forcing' in saved_cfg.hindcast_inputs
        assert 'local_forcing' in saved_cfg.forecast_inputs
        with xr.open_zarr(
            expected_user_dir / 'scaler.zarr', decode_timedelta=False
        ) as saved_scaler_ds:
            assert 'local_precipitation' in saved_scaler_ds.data_vars
            assert 'local_temperature' in saved_scaler_ds.data_vars
        saved_meta = json.loads(
            (expected_user_dir / 'model_meta.json').read_text(encoding='utf-8')
        )
        assert saved_meta['uses_local_forcing'] is True
        assert saved_meta['forcing_mode'] in (
            'local_only',
            'global_and_local',
        )

        ft_models = finetune_service.list_finetune_models(self._USER)
        ft_saved = next(
            (m for m in ft_models if m['model_id'] == saved_id), None
        )
        assert ft_saved is not None
        assert ft_saved['label'] == 'My Saved Basin Model (Epoch 2)'

        fc_models = realtime_forecast_service.list_forecast_models(self._USER)
        fc_saved = next((m for m in fc_models if m['id'] == saved_id), None)
        assert fc_saved is not None
        assert fc_saved['label'] == 'My Saved Basin Model (Epoch 2)'
        assert fc_saved['available'] is True

        bundle = realtime_forecast_service._load_forecast_model_bundle(  # noqa: SLF001
            model_id=saved_id,
            username=self._USER,
        )
        assert 'model_epoch002.pt' in bundle['checkpoint_path']
        saved_head_w = bundle['model'].state_dict()['head.net.0.weight']
        torch.testing.assert_close(
            saved_head_w.cpu(),
            ft_sd['head.net.0.weight'].cpu(),
            rtol=0.0,
            atol=0.0,
        )
        assert expected_user_dir.is_dir()
        assert (expected_user_dir / 'model_epoch002.pt').is_file()
        assert not (
            pm.get_global_models_dir() / 'my_saved_basin_model'
        ).exists()

        other_user_models = finetune_service.list_finetune_models(
            'other_isolated_user'
        )
        assert all(m['model_id'] != saved_id for m in other_user_models)

        acct_summary = pm.get_account_summary(self._USER)
        assert acct_summary['totals']['models_count'] == 2
        assert acct_summary['totals']['user_models_count'] == 2

        self._assert_same_slug_and_rollback()

    def test_stale_reset_unlinks_state_and_omitted_resume_preserves_session(
        self,
    ) -> None:
        """Stale reset removes session_state.json; omitted opts resume."""
        pm = profile_manager.get_profile_manager()
        era5_zarr = pm.get_dynamics_dir(self._USER) / 'ERA5' / 'timeseries.zarr'
        dates = pd.date_range('2021-01-01', periods=DEFAULT_TEST_DAYS, freq='D')
        era5_p = np.full(
            (1, len(dates), EXPECTED_LEAD_TIME), 3.0, dtype=np.float32
        )
        era5_t = np.full(
            (1, len(dates), EXPECTED_LEAD_TIME), 14.0, dtype=np.float32
        )
        atomic_write_zarr_v2(
            xr.Dataset(
                {
                    'era5_precip': (('basin', 'date', 'lead_time'), era5_p),
                    'era5_total_precipitation': (
                        ('basin', 'date', 'lead_time'),
                        era5_p,
                    ),
                    'era5_temperature_2m': (
                        ('basin', 'date', 'lead_time'),
                        era5_t,
                    ),
                },
                coords={
                    'basin': np.array([TEST_BASIN], dtype=object),
                    'date': dates,
                    'lead_time': np.arange(1, EXPECTED_LEAD_TIME + 1),
                },
            ),
            era5_zarr,
            chunk_spec={
                'basin': 1,
                'date': len(dates),
                'lead_time': EXPECTED_LEAD_TIME,
            },
        )
        _upload_all_test_csvs(
            self._USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
        )

        # Start with non-default split_ratio=0.85 and forcing_mode=global_only.
        step1 = finetune_service.run_finetune_epochs(
            self._USER,
            TEST_BASIN,
            SYNTH_MODEL_ID,
            epochs=1,
            split_ratio=0.85,
            forcing_mode='global_only',
        )
        assert step1['session']['current_epoch'] == 1
        assert step1['session']['forcing_mode'] == 'global_only'
        split_date_1 = step1['partition']['split_date']

        # Resume omitting split_ratio and forcing_mode -> must NOT wipe!
        step2 = finetune_service.run_finetune_epochs(
            self._USER, TEST_BASIN, SYNTH_MODEL_ID, epochs=1
        )
        assert step2['session']['current_epoch'] == EXPECTED_STEP1_EPOCH
        assert step2['session']['forcing_mode'] == 'global_only'
        assert step2['partition']['split_date'] == split_date_1

        # Changing split_ratio then failing before epoch 1 must unlink state.
        sess_dir = finetune_service._session_root(  # noqa: SLF001
            self._USER, TEST_BASIN, SYNTH_MODEL_ID
        )
        state_path = sess_dir / 'session_state.json'
        assert state_path.is_file()
        with (
            mock.patch.object(
                finetune_service,
                'check_current_job_cancelled',
                side_effect=JobCancelledError('cancel after stale wipe'),
            ),
            pytest.raises(JobCancelledError),
        ):
            finetune_service.run_finetune_epochs(
                self._USER,
                TEST_BASIN,
                SYNTH_MODEL_ID,
                epochs=1,
                split_ratio=0.5,
            )
        assert not state_path.exists()
        assert not (sess_dir / 'run' / 'model_epoch001.pt').exists()

        # Corrupt session_state.json and baseline cache are tolerated on run.
        state_path.write_text('{bad', encoding='utf-8')
        (sess_dir / 'baseline_eval_cache.json').write_text(
            '{bad', encoding='utf-8'
        )
        recovered = finetune_service.run_finetune_epochs(
            self._USER, TEST_BASIN, SYNTH_MODEL_ID, epochs=1
        )
        assert recovered['session']['current_epoch'] == 1

    def test_epoch0_export_of_finetuned_base_uses_base_scaler(self) -> None:
        """Exporting epoch 0 of a fine-tuned model keeps base scaler.zarr."""
        _upload_all_test_csvs(
            self._USER, TEST_BASIN, num_days=DEFAULT_TEST_DAYS
        )
        finetune_service.run_finetune_epochs(
            self._USER, TEST_BASIN, SYNTH_MODEL_ID, epochs=1
        )
        saved_base = finetune_service.save_finetune_checkpoint_to_inventory(
            self._USER, TEST_BASIN, SYNTH_MODEL_ID, 1, 'Finetuned Base'
        )
        base_id = str(saved_base['saved_model_id'])
        pm = profile_manager.get_profile_manager()
        base_scaler_path = (
            pm.get_user_model_dir('finetuned_base', self._USER) / 'scaler.zarr'
        )
        with xr.open_zarr(base_scaler_path, decode_timedelta=False) as ds_base:
            base_center = float(
                ds_base['local_precipitation'].sel(parameter='center').values
            )

        # Shift precip and overwrite session scaler with a sentinel value so
        # picking sess_dir/run/scaler.zarr would diverge from base_center.
        finetune_service.run_finetune_epochs(
            self._USER, TEST_BASIN, base_id, epochs=1
        )
        sess_scaler_path = (
            finetune_service._session_root(self._USER, TEST_BASIN, base_id)  # noqa: SLF001
            / 'run'
            / 'scaler.zarr'
        )
        with xr.open_zarr(sess_scaler_path, decode_timedelta=False) as ds_sess:
            modified = ds_sess.load().copy(deep=True)
        modified['local_precipitation'].loc[{'parameter': 'center'}] = 999.0
        atomic_write_zarr_v2(
            modified, sess_scaler_path, chunk_spec={}, coerce_string_coords=True
        )

        # Export epoch 0 -> must pair base_run_dir's scaler, not 999.0.
        finetune_service.save_finetune_checkpoint_to_inventory(
            self._USER, TEST_BASIN, base_id, 0, 'Finetuned Base Ep0'
        )
        ep0_scaler_path = (
            pm.get_user_model_dir('finetuned_base_ep0', self._USER)
            / 'scaler.zarr'
        )
        with xr.open_zarr(ep0_scaler_path, decode_timedelta=False) as ds_ep0:
            ep0_center = float(
                ds_ep0['local_precipitation'].sel(parameter='center').values
            )
        assert ep0_center == pytest.approx(base_center, abs=1e-6)


@pytest.mark.integration
class FineTuningHTTPServerTests(unittest.TestCase):
    """End-to-end HTTP API tests for `/api/finetune/*` endpoints."""

    _USER = 'test_ft_http_user'
    server: ClassVar[ThreadingHTTPServer]
    port: ClassVar[int]
    server_thread: ClassVar[threading.Thread]

    @classmethod
    def setUpClass(cls) -> None:
        """Start local HTTP server for fine-tuning endpoint tests."""
        super().setUpClass()
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), OpenHydroNetHandler)
        cls.port = cls.server.server_port
        cls.server_thread = threading.Thread(
            target=cls.server.serve_forever, daemon=True
        )
        cls.server_thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        """Shut down local HTTP server."""
        cls.server.shutdown()
        cls.server_thread.join(timeout=5.0)
        cls.server.server_close()
        super().tearDownClass()

    def setUp(self) -> None:
        """Seed isolated profile watershed, attributes, and synthetic models."""
        super().setUp()
        _populate_test_watershed_and_attrs(self._USER)
        _seed_hermetic_user_model(self._USER)
        _seed_hermetic_global_model('hermetic_http_global')

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60)
        try:
            headers = {'X-User-Profile': self._USER}
            body = None
            if payload is not None:
                body = json.dumps(payload).encode('utf-8')
                headers['Content-Type'] = 'application/json'
            elif method == 'POST':
                headers['Content-Type'] = 'application/json'
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode('utf-8')
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def test_http_endpoints_lifecycle(self) -> None:
        """Test /api/finetune/* HTTP routes from CSV upload to reset."""
        finetune_service.clear_finetune_data(self._USER, TEST_BASIN)

        status, data = self._request('GET', '/api/finetune/models')
        assert status == HTTP_OK
        assert len(data.get('models', [])) >= MIN_EXPECTED_MODELS

        csv_map = _build_test_csv_strings(num_days=DEFAULT_TEST_DAYS)
        for dtype, content in csv_map.items():
            st_up, up_res = self._request(
                'POST',
                '/api/finetune/upload-csv',
                {
                    'basin_id': TEST_BASIN,
                    'model_id': SYNTH_MODEL_ID,
                    'data_type': dtype,
                    'filename': f'{dtype}.csv',
                    'csv_content': content,
                    'units': 'degC' if dtype == 'temp' else 'mm/day',
                },
            )
            assert st_up == HTTP_OK
            assert up_res['status'] == 'uploaded'

        status, ws = self._request(
            'GET',
            f'/api/finetune/status?basin_id={TEST_BASIN}'
            f'&model_id={SYNTH_MODEL_ID}&split_ratio=0.80',
        )
        assert status == HTTP_OK
        assert ws['data_ready']
        assert ws['partition']['split_ratio'] == pytest.approx(0.80, abs=0.03)

        status, run_res = self._request(
            'POST',
            '/api/finetune/run',
            {
                'basin_id': TEST_BASIN,
                'model_id': SYNTH_MODEL_ID,
                'epochs': 1,
                'learning_rate': 0.001,
                'loss': 'MSE',
                'learning_rate_strategy': 'ConstantLR',
                'batch_size': 16,
                'finetune_modules': [
                    'head',
                    'shared_embeddings_fc.local_forcing',
                ],
                'split_ratio': 0.80,
            },
        )
        assert status == HTTP_OK
        assert run_res['session']['current_epoch'] == 1
        assert len(run_res['session']['epoch_history']) == EXPECTED_STEP1_EPOCH

        st_prog, prog_res = self._request(
            'GET',
            f'/api/finetune/run-progress?basin_id={TEST_BASIN}',
        )
        assert st_prog == HTTP_OK
        assert prog_res['status'] == 'completed'
        assert prog_res['step_epoch'] == 1
        assert prog_res['total_step_epochs'] == 1
        assert prog_res['percent'] == pytest.approx(100.0)

        st_save, save_res = self._request(
            'POST',
            '/api/finetune/save-model',
            {
                'basin_id': TEST_BASIN,
                'model_id': SYNTH_MODEL_ID,
                'epoch': 1,
                'model_name': 'Narraguagus Tuned Ep 1',
            },
        )
        assert st_save == HTTP_OK
        assert save_res['status'] == 'saved'
        assert save_res['saved_model_id'] == 'user_narraguagus_tuned_ep_1'
        ft_ids = [m['model_id'] for m in save_res.get('models', [])]
        assert 'user_narraguagus_tuned_ep_1' in ft_ids
        fc_ids = [m['id'] for m in save_res.get('forecast_models', [])]
        assert 'user_narraguagus_tuned_ep_1' in fc_ids
        fc_entry = next(
            m
            for m in save_res['forecast_models']
            if m['id'] == 'user_narraguagus_tuned_ep_1'
        )
        assert fc_entry['label'] == 'Narraguagus Tuned Ep 1 (Epoch 1)'
        assert fc_entry['available'] is True

        status, reset_res = self._request(
            'POST',
            '/api/finetune/reset',
            {
                'basin_id': TEST_BASIN,
                'model_id': SYNTH_MODEL_ID,
            },
        )
        assert status == HTTP_OK
        assert reset_res['session']['current_epoch'] == 0

        status, clear_res = self._request(
            'POST',
            '/api/finetune/clear-data',
            {
                'basin_id': TEST_BASIN,
                'model_id': SYNTH_MODEL_ID,
            },
        )
        assert status == HTTP_OK
        assert not clear_res['workspace']['data_ready']
