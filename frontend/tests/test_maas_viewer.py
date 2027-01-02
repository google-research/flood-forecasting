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

"""Hermetic unit tests for `frontend.maas_viewer` consensus and viewer views."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any
from unittest import mock

import numpy as np
import pytest
import requests
from shapely.geometry import Polygon

from frontend.maas_pyramids import UNASSESSED_COLOR
from frontend.maas_viewer import (
    MaaSViewer,
    build_aligned_timeline,
    build_consensus_row,
    build_flood_summary,
    reach_exceedance_summary,
    spread_confidence,
)
from frontend.maas_viewer.consensus import _normalize_timestamp
from frontend.tests.conftest import make_symlink
from openhydronet.maas.config import MaaSConfig
from openhydronet.maas.fetcher import MaaSDataFetcher
from openhydronet.maas.floodhub import parse_floodhub_forecast_response
from openhydronet.maas.glofas import parse_glofas_forecast_response
from openhydronet.multimet.catchment_delineation import VectorCatchment

_HTTP_OK = 200
_N_DAYS = 3
_TEST_LAT = 38.6270
_TEST_LON = -90.1994
_FIXED_NOW = datetime(2099, 6, 1, 12, 0, tzinfo=UTC)
_FIXED_DAYS: tuple[str, ...] = tuple(
    (_FIXED_NOW + timedelta(days=i)).strftime('%Y-%m-%d')
    for i in range(_N_DAYS)
)

# Return-period levels chosen so each native series peaks in a different class:
#   control peak 90 (< 2-yr), median peak 150 (>= 2-yr), mean peak 260 (>= 5-yr)
_RPS: MappingProxyType[str, Any] = MappingProxyType(
    {
        'return_period_2': 100.0,
        'return_period_5': 200.0,
        'return_period_20': 400.0,
        'return_period_100': 800.0,
        'status': 'live',
        'source': 'unit_test_rp',
    }
)
_PEAKS: MappingProxyType[str, float] = MappingProxyType(
    {'control': 90.0, 'median': 150.0, 'mean': 260.0}
)
_RANKS: MappingProxyType[str, int] = MappingProxyType(
    {'control': 0, 'median': 1, 'mean': 2}
)
_UNIT_SQUARE = Polygon(
    [
        (-90.25, 38.60),
        (-90.15, 38.60),
        (-90.15, 38.70),
        (-90.25, 38.70),
        (-90.25, 38.60),
    ]
)


def _open_meteo_payload() -> dict[str, Any]:
    """Build a deterministic Open-Meteo `/v1/flood` JSON payload."""
    fracs = [(i + 1) / _N_DAYS for i in range(_N_DAYS)]
    return {
        'latitude': _TEST_LAT,
        'longitude': _TEST_LON,
        'daily': {
            'time': list(_FIXED_DAYS),
            'river_discharge': [_PEAKS['control'] * f for f in fracs],
            'river_discharge_median': [_PEAKS['median'] * f for f in fracs],
            'river_discharge_mean': [_PEAKS['mean'] * f for f in fracs],
            'river_discharge_p25': [0.8 * _PEAKS['median'] * f for f in fracs],
            'river_discharge_p75': [1.2 * _PEAKS['median'] * f for f in fracs],
            'river_discharge_min': [0.5 * _PEAKS['median'] * f for f in fracs],
            'river_discharge_max': [2.0 * _PEAKS['median'] * f for f in fracs],
        },
    }


def _glofas_forecast() -> dict[str, Any]:
    """Build a live GloFAS forecast via `parse_glofas_forecast_response`."""
    fc = parse_glofas_forecast_response(
        _open_meteo_payload(), lat=_TEST_LAT, lon=_TEST_LON
    )
    fc['return_periods'] = dict(_RPS)
    return fc


def _floodhub_forecast(
    *,
    unit: str = 'CUBIC_METERS_PER_SECOND',
    values: tuple[float, ...] = (60.0, 120.0, 160.0),
    thresholds: dict[str, float] | None = None,
    severity: str = 'WARNING',
) -> dict[str, Any]:
    """Build a normalized FloodHub forecast using `openhydronet.maas` parser."""
    gauge_id = 'hybas_71200001'
    ranges = [
        {
            'forecastStartTime': f'{day}T00:00:00Z',
            'value': val,
        }
        for day, val in zip(_FIXED_DAYS, values, strict=True)
    ]
    forecast_payload = {
        'forecasts': {
            gauge_id: {
                'forecasts': [
                    {
                        'issuedTime': _FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
                        'forecastRanges': ranges,
                    }
                ]
            }
        }
    }
    metadata_payload = {
        'gaugeModels': [
            {
                'gaugeId': gauge_id,
                'gaugeValueUnit': unit,
                'thresholds': thresholds or {},
            }
        ]
    }
    fc = parse_floodhub_forecast_response(
        forecast_payload, metadata_payload, gauge_id, now_utc=_FIXED_NOW
    )
    fc.update(
        {
            'severity': severity,
            'trend': 'RISING',
            'severity_source': 'derived_from_forecast_and_thresholds',
        }
    )
    return fc


def _make_config(
    tmp_path: Path, *, use_cache: bool = True, floodhub_api_key: str = ''
) -> MaaSConfig:
    """Create a hermetic `MaaSConfig` rooted inside `tmp_path`."""
    return MaaSConfig(
        cache_dir=tmp_path / 'cache',
        river_networks_dir=tmp_path / 'river_networks',
        floodhub_api_key=floodhub_api_key,
        use_cache=use_cache,
    )


def _json_response_stub(payload: dict[str, Any]) -> requests.Response:
    """Create an autospecced `requests.Response` stub returning `payload`."""
    raw = json.dumps(payload).encode('utf-8')
    resp = mock.create_autospec(requests.Response, instance=True)
    resp.status_code = _HTTP_OK
    resp.url = 'https://flood-api.open-meteo.com/v1/flood'
    resp.history = []
    resp.headers = {'Content-Type': 'application/json'}
    resp.encoding = 'utf-8'
    resp.raise_for_status.return_value = None
    resp.iter_content.side_effect = lambda **_kw: iter([raw])
    resp.json.return_value = payload
    resp.close.return_value = None
    return resp


def _stub_bundle(
    *,
    models: dict[str, Any],
    return_periods: dict[str, Any] | None = None,
    peaks: dict[str, Any] | None = None,
    virtual_station: object = ...,
    glofas_reference: str = 'control',
) -> dict[str, Any]:
    """Construct a minimal `MaaSDataFetcher.fetch_forecasts` return bundle."""
    bundle: dict[str, Any] = {
        'location': {
            'lat': _TEST_LAT,
            'lon': _TEST_LON,
            'gauge_id': None,
            'river_id': None,
            'reach_id': 'HYRIV_41000001',
        },
        'reaches': {
            'probe': {'lat': _TEST_LAT, 'lon': _TEST_LON},
            'floodhub': {'gauge_id': None, 'reach_id': 'HYRIV_41000001'},
            'glofas': {'cell_center_lat': 38.625, 'cell_center_lon': -90.175},
            'geoglows': {'river_id': None},
        },
        'models': models,
        'return_periods': return_periods or {'glofas': None, 'geoglows': None},
        'thresholds': {'unit': 'm³/s'},
        'peaks': peaks or {},
        'meta': {'glofas_reference': glofas_reference},
    }
    if virtual_station is not ...:
        bundle['virtual_station'] = virtual_station
    return bundle


@pytest.mark.unit
class TestGlofasReferenceConsistency:
    """Hydrograph, consensus, and exceedance must all use one GloFAS series."""

    @pytest.mark.parametrize('reference', ['control', 'median', 'mean'])
    def test_reach_exceedance_uses_selected_reference(
        self, reference: str
    ) -> None:
        """Verify the GloFAS exceedance peak comes from the chosen series."""
        summary = reach_exceedance_summary(
            _glofas_forecast(),
            _RPS,
            None,
            None,
            glofas_reference=reference,
        )
        gl = summary['per_model']['glofas']
        assert gl['peak_flow'] == pytest.approx(_PEAKS[reference])
        assert gl['rank'] == _RANKS[reference]
        assert gl['reference'] == reference
        assert summary['glofas_reference'] == reference
        assert summary['governing_model'] == 'glofas'
        assert summary['rank'] == _RANKS[reference]
        json.dumps(summary, allow_nan=False)

    def test_reach_exceedance_defaults_to_control_and_rejects_unknown(
        self,
    ) -> None:
        """Verify the default is the control run and bad names raise."""
        summary = reach_exceedance_summary(_glofas_forecast(), _RPS, None, None)
        assert summary['per_model']['glofas']['reference'] == 'control'
        assert summary['per_model']['glofas']['peak_flow'] == pytest.approx(
            _PEAKS['control']
        )
        with pytest.raises(ValueError, match='Unsupported GloFAS reference'):
            reach_exceedance_summary(
                _glofas_forecast(), _RPS, None, None, glofas_reference='p75'
            )

    @pytest.mark.parametrize('reference', ['control', 'median', 'mean'])
    def test_timeline_central_tracks_reference_and_keeps_all_series(
        self, reference: str
    ) -> None:
        """Verify `central` follows the reference while all 3 series ship."""
        tl = build_aligned_timeline(
            ['glofas'],
            None,
            fh_is_q=True,
            gl_fc=_glofas_forecast(),
            gg_fc=None,
            glofas_reference=reference,
        )
        gl = tl['series']['glofas']
        field = {
            'control': 'deterministic',
            'median': 'median',
            'mean': 'mean',
        }[reference]
        assert gl['reference'] == reference
        assert gl['central'] == gl[field]
        assert gl['central'][-1] == pytest.approx(_PEAKS[reference])
        assert gl['deterministic'][-1] == pytest.approx(_PEAKS['control'])
        assert gl['median'][-1] == pytest.approx(_PEAKS['median'])
        assert gl['mean'][-1] == pytest.approx(_PEAKS['mean'])

    @pytest.mark.parametrize('reference', ['control', 'median', 'mean'])
    def test_render_forecast_view_is_consistent_across_outputs(
        self, tmp_path: Path, reference: str
    ) -> None:
        """Verify one reference drives consensus, exceedance, and timeline."""
        cfg = _make_config(tmp_path)

        def fake_get(
            _self: requests.Session,
            _url: str,
            **_kwargs: object,
        ) -> requests.Response:
            return _json_response_stub(_open_meteo_payload())

        with (
            MaaSViewer(cfg) as viewer,
            mock.patch(
                'requests.Session.get', autospec=True, side_effect=fake_get
            ),
            mock.patch.object(
                viewer.fetcher.glofas,
                'fetch_reanalysis_return_periods',
                autospec=True,
                return_value=dict(_RPS),
            ),
        ):
            view = viewer.render_forecast_view(
                _TEST_LAT,
                _TEST_LON,
                requested_models=['glofas'],
                glofas_reference=reference,
            )

        json.dumps(view, allow_nan=False)
        assert view['glofas_reference']['key'] == reference
        assert [o['key'] for o in view['glofas_reference']['options']] == [
            'control',
            'median',
            'mean',
        ]
        row = next(r for r in view['consensus'] if r['model'] == 'glofas')
        assert row['reference'] == reference
        assert row['peak_flow'] == pytest.approx(_PEAKS[reference])
        assert row['exceedance_rank'] == _RANKS[reference]
        exceed = view['reach_exceedance']['per_model']['glofas']
        assert exceed['peak_flow'] == pytest.approx(_PEAKS[reference])
        assert exceed['rank'] == _RANKS[reference]
        gl_tl = view['timeline']['series']['glofas']
        assert gl_tl['reference'] == reference
        assert max(v for v in gl_tl['central'] if v is not None) == (
            pytest.approx(_PEAKS[reference])
        )
        expected_exceeding = 1 if _RANKS[reference] >= 1 else 0
        assert view['flood_summary']['models_exceeding_2yr'] == (
            expected_exceeding
        )

    def test_render_forecast_view_rejects_unknown_reference(
        self, tmp_path: Path
    ) -> None:
        """Verify an unknown reference fails before any network request."""
        cfg = _make_config(tmp_path)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch('requests.Session.get', autospec=True) as get_mock,
            pytest.raises(ValueError, match='Unsupported GloFAS reference'),
        ):
            viewer.render_forecast_view(
                _TEST_LAT,
                _TEST_LON,
                requested_models=['glofas'],
                glofas_reference='ensemble',
            )
        get_mock.assert_not_called()


@pytest.mark.unit
class TestReachExceedanceAndConsensusSafety:
    """Verify unassessed/ocean cells never escalate and tie-breaks work."""

    def test_missing_return_periods_never_escalates_to_extreme(self) -> None:
        """Rank -1 must yield explicit Not assessed, never 100-Yr+ Extreme."""
        summary = reach_exceedance_summary(
            _glofas_forecast(), None, None, None, glofas_reference='median'
        )
        assert summary['rank'] == -1
        assert summary['label'] == 'Not assessed'
        assert summary['risk_level'] == 'UNKNOWN'
        assert summary['return_period'] is None
        assert summary['color'] == UNASSESSED_COLOR
        assert summary['governing_model'] is None
        assert summary['per_model']['glofas']['rank'] == -1
        assert summary['per_model']['glofas']['return_period_yrs'] is None
        json.dumps(summary, allow_nan=False)

    def test_non_monotonic_return_periods_never_emit_rp_years(self) -> None:
        """Non-monotonic RPs must keep rank=-1 and return_period_yrs=None."""
        bad_rps = {
            'return_period_2': 200.0,
            'return_period_5': 100.0,
            'return_period_20': 400.0,
        }
        summary = reach_exceedance_summary(
            _glofas_forecast(), bad_rps, None, None, glofas_reference='mean'
        )
        assert summary['rank'] == -1
        assert summary['governing_model'] is None
        assert summary['per_model']['glofas']['return_period_yrs'] is None

        row = build_consensus_row(
            'glofas',
            'live',
            260.0,
            _FIXED_DAYS[-1],
            bad_rps,
            'bad_rp',
            'High',
            available=True,
        )
        assert row['exceedance_rank'] == -1
        assert row['return_period_yrs'] is None

    def test_ocean_masked_glofas_is_excluded_and_unassessed(self) -> None:
        """Unavailable or all-None GloFAS cells record in `excluded_models`."""
        ocean_payload = {
            'daily': {
                'time': list(_FIXED_DAYS),
                'river_discharge': [None, None, None],
                'river_discharge_median': [None, None, None],
                'river_discharge_mean': [None, None, None],
                'river_discharge_p25': [None, None, None],
                'river_discharge_p75': [None, None, None],
                'river_discharge_min': [None, None, None],
                'river_discharge_max': [None, None, None],
            }
        }
        ocean_fc = parse_glofas_forecast_response(
            ocean_payload, lat=0.0, lon=0.0
        )
        assert ocean_fc['available'] is False

        summary = reach_exceedance_summary(ocean_fc, _RPS, None, None)
        assert summary['rank'] == -1
        assert summary['label'] == 'Not assessed'
        assert summary['risk_level'] == 'UNKNOWN'
        assert summary['governing_model'] is None
        assert summary['excluded_models'] == ['glofas']
        assert summary['per_model'] == {}

        # Also test available=True with all-None selected field -> peak is None.
        all_none_available = {
            'available': True,
            'status': 'live',
            'data': [
                {'time': d, 'discharge_deterministic': None}
                for d in _FIXED_DAYS
            ],
        }
        summary2 = reach_exceedance_summary(
            all_none_available, _RPS, None, None
        )
        assert summary2['rank'] == -1
        assert summary2['excluded_models'] == ['glofas']

    def test_equal_rank_tie_breaks_by_highest_return_period_years(self) -> None:
        """Equal exceedance ranks select the model with higher RP years."""
        # GloFAS median peak=150 -> rank 1 with _RPS (2yr=100, 5yr=200).
        # GEOGLOWS flow_med peak=190 -> also rank 1, but closer to 5-yr RP.
        gg_fc = {
            'available': True,
            'status': 'live',
            'data': [
                {'time': _FIXED_DAYS[0], 'flow_med': 100.0},
                {'time': _FIXED_DAYS[1], 'flow_med': 190.0},
            ],
        }
        summary = reach_exceedance_summary(
            _glofas_forecast(), _RPS, gg_fc, _RPS, glofas_reference='median'
        )
        assert summary['rank'] == 1
        assert summary['governing_model'] == 'geoglows'
        assert (
            summary['per_model']['geoglows']['return_period_yrs']
            > summary['per_model']['glofas']['return_period_yrs']
        )

    def test_assessed_model_governs_when_peer_is_unassessed(self) -> None:
        """One unassessed model (`rank=-1`) does not block an assessed peer."""
        gg_fc = {
            'available': True,
            'status': 'live',
            'data': [{'time': _FIXED_DAYS[0], 'flow_med': 50.0}],
        }
        summary = reach_exceedance_summary(
            _glofas_forecast(), None, gg_fc, _RPS, glofas_reference='mean'
        )
        assert summary['rank'] == 0
        assert summary['label'] == 'Normal'
        assert summary['governing_model'] == 'geoglows'
        assert summary['per_model']['glofas']['rank'] == -1
        assert summary['per_model']['glofas']['return_period_yrs'] is None

    @pytest.mark.parametrize('bad_peak', [math.nan, math.inf, -math.inf, -5.0])
    def test_build_consensus_row_sanitizes_nonfinite_and_negative_peaks(
        self, bad_peak: float
    ) -> None:
        """Non-finite or negative peaks serialize as `None` (strict JSON)."""
        row = build_consensus_row(
            'glofas',
            'live',
            bad_peak,
            _FIXED_DAYS[0],
            _RPS,
            'unit_test_rp',
            'Medium',
            available=True,
        )
        assert row['peak_flow'] is None
        assert row['peak_time'] is None
        assert row['exceedance_rank'] == -1
        assert row['return_period_yrs'] is None
        json.dumps(row, allow_nan=False)

    @pytest.mark.parametrize(
        'case',
        [
            (100.0, 90.0, 110.0, True, 'High'),
            (100.0, 80.0, 120.0, True, 'Medium'),
            (100.0, 40.0, 120.0, True, 'Low'),
            (100.0, 90.0, 110.0, False, 'Low'),
            (math.inf, 10.0, 20.0, True, 'Medium'),
            (-math.inf, 10.0, 20.0, True, 'Medium'),
            (100.0, math.nan, 120.0, True, 'Medium'),
            (100.0, 150.0, 50.0, True, 'Medium'),
            (0.0, 0.0, 0.0, True, 'Medium'),
            (-10.0, -20.0, -5.0, True, 'Medium'),
            (None, 10.0, 20.0, True, 'Medium'),
            (True, 0.0, 1.0, True, 'Medium'),
        ],
    )
    def test_spread_confidence_edge_cases(
        self,
        case: tuple[Any, Any, Any, bool, str],
    ) -> None:
        """Verify `spread_confidence` handles Inf/NaN/inverted/non-pos."""
        central, p25, p75, live, expected = case
        assert spread_confidence(central, p25, p75, live=live) == expected

    def test_build_flood_summary_excludes_unassessed_and_handles_fh_meta(
        self,
    ) -> None:
        """Unassessed rows must not inflate denominators or max rank."""
        assessed_normal = build_consensus_row(
            'glofas',
            'live',
            50.0,
            _FIXED_DAYS[0],
            _RPS,
            'rp',
            'High',
            available=True,
        )
        unassessed_neg1 = build_consensus_row(
            'geoglows',
            'live',
            200.0,
            _FIXED_DAYS[0],
            None,
            None,
            'Medium',
            available=True,
        )
        unassessed_none = {
            'model': 'extra',
            'name': 'Extra',
            'available': True,
            'independent': True,
            'status': 'live',
            'exceedance_rank': None,
            'exceedance_label': None,
            'risk_level': 'UNKNOWN',
        }
        unavail_fh = {
            'available': False,
            'status': 'unavailable',
            'data': [],
        }

        summary = build_flood_summary(
            [assessed_normal, unassessed_neg1, unassessed_none], unavail_fh
        )
        assert summary['independent_models_evaluated'] == 1
        assert summary['models_exceeding_2yr'] == 0
        assert summary['max_exceedance_rank'] == 0
        assert summary['agreement'] == (
            '0 of 1 independent models forecast ≥ 2-yr exceedance'
        )
        assert summary['overall_risk_level'] == 'NORMAL'
        assert summary['floodhub_severity'] == 'UNAVAILABLE'

        # Zero assessed models -> max_exceedance_rank is None (never -1).
        zero_assessed = build_flood_summary(
            [unassessed_neg1, unassessed_none],
            None,
            fh_status={
                'severity': 'DANGER',
                'trend': 'RISING',
                'severity_source': 'floodhub_flood_status',
            },
        )
        assert zero_assessed['independent_models_evaluated'] == 0
        assert zero_assessed['max_exceedance_rank'] is None
        assert zero_assessed['return_period_exceedance'] == 'Unknown'
        assert zero_assessed['floodhub_severity'] == 'DANGER'
        assert zero_assessed['floodhub_trend'] == 'RISING'
        assert (
            zero_assessed['floodhub_severity_source'] == 'floodhub_flood_status'
        )


@pytest.mark.unit
class TestTimelineAndFloodHubUnits:
    """Verify timeline normalization, FloodHub units, and member alignment."""

    def test_timeline_converts_nonzero_utc_offsets_and_skips_unrequested(
        self,
    ) -> None:
        """TZ offsets convert to UTC; unrequested models don't pollute dates."""
        fh_fc = {
            'available': True,
            'status': 'live',
            'value_type': 'discharge_m3s',
            'unit': 'CUBIC_METERS_PER_SECOND',
            'data': [
                {'time': '2099-06-01T14:00:00+02:00', 'discharge': 42.0},
                {'time': '2099-06-02T09:00:00-03:00', 'discharge': 55.0},
            ],
        }
        gl_fc = _glofas_forecast()

        tl = build_aligned_timeline(
            ['floodhub'], fh_fc, gl_fc=gl_fc, gg_fc=None, fh_is_q=True
        )
        assert tl['dates'] == [
            '2099-06-01T12:00:00Z',
            '2099-06-02T12:00:00Z',
        ]
        assert list(tl['series']) == ['floodhub']
        assert tl['series']['floodhub']['central'] == [42.0, 55.0]
        assert tl['series']['floodhub']['unit'] == 'm³/s'
        assert tl['series']['floodhub']['axis'] == 'discharge'
        assert tl['status']['glofas'] is None

    def test_timeline_handles_mismatched_member_lengths_and_48h_cadence(
        self,
    ) -> None:
        """Mismatched member lengths never crash; 48h cadence is not 'daily'."""
        gl_fc = {
            'available': True,
            'status': 'live',
            'data': [
                {
                    'time': '2099-06-01',
                    'discharge_deterministic': 10.0,
                    'discharge_median': 12.0,
                    'discharge_mean': 13.0,
                },
                {
                    'time': '2099-06-03',
                    'discharge_deterministic': 20.0,
                    'discharge_median': 22.0,
                    'discharge_mean': 23.0,
                },
                {
                    'time': '2099-06-05',
                    'discharge_deterministic': 30.0,
                    'discharge_median': 32.0,
                    'discharge_mean': 33.0,
                },
            ],
            'ensemble_members': {
                'member01': [11.0],  # shorter than data
                'member02': [12.0, 22.0, 32.0, 42.0],  # longer than data
            },
        }
        tl = build_aligned_timeline(['glofas'], None, gl_fc=gl_fc)
        gl = tl['series']['glofas']
        assert gl['cadence'] == '2-daily'
        assert gl['members']['member01'] == [11.0, None, None]
        assert gl['members']['member02'] == [12.0, 22.0, 32.0]
        json.dumps(tl, allow_nan=False)

    @pytest.mark.parametrize(
        ('unit_token', 'expected_unit', 'expected_axis', 'expected_field'),
        [
            ('CUBIC_METERS_PER_SECOND', 'm³/s', 'discharge', 'discharge'),
            ('METERS', 'm', 'stage', 'water_level_m'),
            ('GAUGE_VALUE_UNIT_UNSPECIFIED', 'unknown', 'unknown', 'value'),
        ],
    )
    def test_floodhub_units_in_timeline_and_render_forecast_view(
        self,
        tmp_path: Path,
        unit_token: str,
        expected_unit: str,
        expected_axis: str,
        expected_field: str,
    ) -> None:
        """Discharge, stage, and unknown FloodHub gauges never KeyError."""
        fh_fc = _floodhub_forecast(
            unit=unit_token,
            values=(2.0, 4.0, 6.0),
            thresholds={
                'warningLevel': 5.0,
                'dangerLevel': 8.0,
                'extremeDangerLevel': 12.0,
            },
            severity='WARNING',
        )
        tl = build_aligned_timeline(['floodhub'], fh_fc)
        assert tl['unit'] == expected_unit
        fh_tl = tl['series']['floodhub']
        assert fh_tl['unit'] == expected_unit
        assert fh_tl['axis'] == expected_axis
        assert fh_tl[expected_field] == [2.0, 4.0, 6.0]
        assert fh_tl['central'] == [2.0, 4.0, 6.0]

        bundle = _stub_bundle(models={'floodhub': fh_fc})
        cfg = _make_config(tmp_path)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch.object(
                viewer.fetcher,
                'fetch_forecasts',
                autospec=True,
                return_value=bundle,
            ),
        ):
            view = viewer.render_forecast_view(
                _TEST_LAT, _TEST_LON, requested_models=['floodhub']
            )
        json.dumps(view, allow_nan=False)
        row = view['consensus'][0]
        assert row['unit'] == expected_unit
        assert row['value_type'] == expected_axis
        assert row['peak_flow'] == pytest.approx(6.0)
        # Missing quality_verified defaults to False -> 'Medium'.
        assert row['confidence'] == 'Medium'
        assert view['timeline']['unit'] == expected_unit
        assert view['thresholds_by_model']['floodhub']['unit'] == expected_unit

    def test_floodhub_missing_unit_fails_closed_and_severity_only_and_override(
        self, tmp_path: Path
    ) -> None:
        """Missing unit fails closed; severity_only & override stay synced."""
        # 1. Fail closed when unit is missing even if value_type says discharge.
        missing_unit_fc = {
            'model': 'google_floodhub',
            'available': True,
            'status': 'live',
            'value_type': 'discharge_m3s',
            'unit': None,
            'thresholds': {'warning_2yr': math.nan, 'danger_5yr': math.inf},
            'severity': 'DANGER',
            'severity_source': 'floodhub_flood_status',
            'trend': 'RISING',
            'data': [{'time': _FIXED_DAYS[0], 'discharge': 25.0}],
        }
        bundle = _stub_bundle(
            models={'floodhub': missing_unit_fc},
            virtual_station=None,
        )
        cfg = _make_config(tmp_path)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch.object(
                viewer.fetcher,
                'fetch_forecasts',
                autospec=True,
                return_value=bundle,
            ),
        ):
            view = viewer.render_forecast_view(
                _TEST_LAT,
                _TEST_LON,
                reach_id='   ',
                requested_models=['floodhub'],
            )
        json.dumps(view, allow_nan=False)
        row = view['consensus'][0]
        assert row['unit'] == 'unknown'
        assert row['value_type'] == 'unknown'
        # Live severity override updates BOTH risk_level and exceedance_label.
        assert row['risk_level'] == 'SEVERE'
        assert row['exceedance_rank'] == 2
        assert row['exceedance_label'] == 'Danger level (FloodHub official)'
        assert view['thresholds_by_model']['floodhub']['warning_2yr'] is None
        assert view['thresholds_by_model']['floodhub']['danger_5yr'] is None
        assert view['thresholds_by_model']['floodhub']['unit'] == 'unknown'
        assert view['virtual_station']['hydrorivers_reach'] == 'HYRIV_41000001'

        # 2. severity_only gauge never calls daily_series even with empty data.
        sev_only_fc = {
            'model': 'google_floodhub',
            'available': False,
            'status': 'unavailable',
            'value_type': 'water_level_m',
            'unit': 'METERS',
            'severity': 'WARNING',
            'severity_source': 'floodhub_flood_status',
            'trend': 'STEADY',
            'quality_verified': True,
            'data': [{'time': _FIXED_DAYS[0]}],  # intentionally missing keys
        }
        bundle2 = _stub_bundle(models={'floodhub': sev_only_fc})
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch.object(
                viewer.fetcher,
                'fetch_forecasts',
                autospec=True,
                return_value=bundle2,
            ),
        ):
            view2 = viewer.render_forecast_view(
                _TEST_LAT, _TEST_LON, requested_models=['floodhub']
            )
        json.dumps(view2, allow_nan=False)
        row2 = view2['consensus'][0]
        assert row2['status'] == 'severity_only'
        assert row2['available'] is True
        assert row2['confidence'] == 'High'
        assert row2['risk_level'] == 'WARNING'
        assert row2['exceedance_rank'] == 1
        assert row2['exceedance_label'] == 'Warning level (FloodHub official)'

    def test_missing_p25_p75_handled_gracefully_in_ensemble_consensus(
        self, tmp_path: Path
    ) -> None:
        """Missing quartile columns in GloFAS/GEOGLOWS never raise KeyError."""
        gg_fc = {
            'model': 'geoglows',
            'available': True,
            'status': 'live',
            'data': [
                {'time': _FIXED_DAYS[0], 'flow_med': 120.0},
                {'time': _FIXED_DAYS[1], 'flow_med': 180.0},
            ],
            'return_periods': dict(_RPS),
        }
        bundle = _stub_bundle(
            models={'geoglows': gg_fc},
            return_periods={'glofas': None, 'geoglows': dict(_RPS)},
        )
        cfg = _make_config(tmp_path)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch.object(
                viewer.fetcher,
                'fetch_forecasts',
                autospec=True,
                return_value=bundle,
            ),
        ):
            view = viewer.render_forecast_view(
                _TEST_LAT, _TEST_LON, requested_models=['geoglows']
            )
        json.dumps(view, allow_nan=False)
        row = view['consensus'][0]
        assert row['peak_flow'] == pytest.approx(180.0)
        assert row['confidence'] == 'Medium'

    def test_normalize_timestamp_enforces_separator_lowercase_z_and_overflow(
        self,
    ) -> None:
        """Reject invalid separators/overflows and accept lowercase `z`."""
        # Lowercase 'z' with 'T', 't', and space separators normalize to 'Z'.
        assert (
            _normalize_timestamp('2099-06-01T12:00:00z')
            == '2099-06-01T12:00:00Z'
        )
        assert (
            _normalize_timestamp('2099-06-01t15:30:00z')
            == '2099-06-01T15:30:00Z'
        )
        assert (
            _normalize_timestamp('2099-06-02 06:00:00z')
            == '2099-06-02T06:00:00Z'
        )

        # Malformed date/time separators (e.g. '+' instead of 'T'/'t'/' ')
        # must be rejected instead of misparsed as naive 02:00 AM.
        for bad_ts in (
            '2026-01-01+02:00',
            '2026-01-01-05:00',
            '2026-01-01_12:00:00Z',
            '9999-12-31T23:00:00-02:00',
            '0001-01-01T00:30:00+02:00',
            '2099-06-01T00:00:00.' + '0' * 100 + 'Z',
        ):
            with pytest.raises(ValueError, match='ISO-8601'):
                _normalize_timestamp(bad_ts)

    def test_timeline_validates_models_mixed_members_and_subminute_cadence(
        self,
    ) -> None:
        """Reject bare string `models`, sort int/str members, format <18s."""
        with pytest.raises(TypeError, match='bare string'):
            build_aligned_timeline('glofas', None, gl_fc=_glofas_forecast())
        with pytest.raises(ValueError, match='Unknown model'):
            build_aligned_timeline(['bogus'], None)
        with pytest.raises(ValueError, match='non-empty'):
            build_aligned_timeline([], None)

        gl_fc = {
            'available': True,
            'status': 'live',
            'data': [
                {
                    'time': '2099-06-01T00:00:00z',
                    'discharge_deterministic': 10.0,
                    'discharge_median': 11.0,
                    'discharge_mean': 12.0,
                },
                {
                    'time': '2099-06-01T00:00:10z',
                    'discharge_deterministic': 20.0,
                    'discharge_median': 21.0,
                    'discharge_mean': 22.0,
                },
                {
                    'time': '2099-06-01T00:00:20z',
                    'discharge_deterministic': 30.0,
                    'discharge_median': 31.0,
                    'discharge_mean': 32.0,
                },
            ],
            'ensemble_members': {
                2: [2.0, 4.0, 6.0],
                '10': [10.0, 20.0, 30.0],
                1: [1.0, 2.0, 3.0],
                'member_a': [5.0, 6.0, 7.0],
            },
        }
        tl = build_aligned_timeline(['glofas'], None, gl_fc=gl_fc)
        gl = tl['series']['glofas']
        assert list(gl['members']) == ['1', '10', '2', 'member_a']
        assert gl['cadence'] == '10-second'
        assert gl['cadence'] != '0-hourly'
        json.dumps(tl, allow_nan=False)

        # Sub-hourly (15-minute) cadence formats cleanly as '15-minute'.
        fh_15m = {
            'available': True,
            'status': 'live',
            'value_type': 'water_level_m',
            'unit': 'METERS',
            'data': [
                {'time': '2099-06-01T00:00:00Z', 'water_level_m': 1.2},
                {'time': '2099-06-01T00:15:00Z', 'water_level_m': 1.3},
                {'time': '2099-06-01T00:30:00Z', 'water_level_m': 1.4},
            ],
        }
        tl_15m = build_aligned_timeline(['floodhub'], fh_15m)
        assert tl_15m['series']['floodhub']['cadence'] == '15-minute'

    def test_render_forecast_view_sanitizes_bundle_thresholds_and_unavail_unit(
        self, tmp_path: Path
    ) -> None:
        """`base_bundle['thresholds']` drops NaN/Inf; unavail FH is unknown."""
        unavail_fh = {
            'model': 'google_floodhub',
            'available': False,
            'status': 'unavailable',
            'data': [],
        }
        bundle = _stub_bundle(models={'floodhub': unavail_fh})
        bundle['thresholds'] = {
            'warning_2yr': 100.0,
            'danger_5yr': math.nan,
            'extreme_20yr': math.inf,
            'extreme_100yr': -math.inf,
            'extra_float': np.float64('nan'),
            'unit': 'm³/s',
            'source': 'unit_test',
        }
        cfg = _make_config(tmp_path)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch.object(
                viewer.fetcher,
                'fetch_forecasts',
                autospec=True,
                return_value=bundle,
            ),
        ):
            view = viewer.render_forecast_view(
                _TEST_LAT, _TEST_LON, requested_models=['floodhub']
            )
        json.dumps(view, allow_nan=False)
        assert view['thresholds']['warning_2yr'] == pytest.approx(100.0)
        assert view['thresholds']['danger_5yr'] is None
        assert view['thresholds']['extreme_20yr'] is None
        assert view['thresholds']['extreme_100yr'] is None
        assert view['thresholds']['extra_float'] is None
        assert view['thresholds']['source'] == 'unit_test'
        row = view['consensus'][0]
        assert row['available'] is False
        assert row['unit'] == 'unknown'
        assert view['thresholds_by_model']['floodhub'] is None


@pytest.mark.unit
class TestMaaSViewerLifecycleAndWatersheds:
    """Verify viewer lifecycle, input validation, caching, and hydrofabrics."""

    def test_lifecycle_closes_owned_fetcher_but_not_injected_fetcher(
        self, tmp_path: Path
    ) -> None:
        """`close()` closes owned fetcher only, and closes closable cache."""
        cfg = _make_config(tmp_path)
        with MaaSViewer(cfg) as owned_viewer:
            owned_fetcher = owned_viewer.fetcher
            assert owned_viewer._owns_fetcher is True  # noqa: SLF001
        with pytest.raises(RuntimeError, match='closed'):
            owned_fetcher.resolve_reaches(_TEST_LAT, _TEST_LON)

        with MaaSDataFetcher(cfg) as external_fetcher:
            viewer = MaaSViewer(cfg, fetcher=external_fetcher)
            fake_cache = mock.MagicMock()
            viewer.watershed_cache = fake_cache
            viewer.close()
            fake_cache.close.assert_called_once_with()
            # External fetcher remains open after viewer.close().
            reaches = external_fetcher.resolve_reaches(_TEST_LAT, _TEST_LON)
            assert reaches['probe']['lat'] == pytest.approx(_TEST_LAT)

    @pytest.mark.parametrize(
        ('bad_lat', 'bad_lon', 'exc_type'),
        [
            (True, -90.0, TypeError),
            (38.0, False, TypeError),
            (np.bool_(1), -90.0, TypeError),
            (math.nan, -90.0, ValueError),
            (38.0, math.inf, ValueError),
            (999.0, -90.0, ValueError),
            (38.0, -181.0, ValueError),
        ],
    )
    def test_invalid_coordinates_rejected_in_forecast_and_watershed(
        self,
        tmp_path: Path,
        bad_lat: object,
        bad_lon: object,
        exc_type: type[Exception],
    ) -> None:
        """Reject bool/np.bool_/NaN/Inf/out-of-range coords upfront."""
        cfg = _make_config(tmp_path)
        with MaaSViewer(cfg) as viewer:
            with pytest.raises(exc_type, match=r'lat|lon'):
                viewer.render_forecast_view(
                    bad_lat,  # type: ignore[arg-type]
                    bad_lon,  # type: ignore[arg-type]
                )
            with pytest.raises(exc_type, match=r'lat|lon'):
                viewer.render_watershed_polygon(
                    bad_lat,  # type: ignore[arg-type]
                    bad_lon,  # type: ignore[arg-type]
                    fabric='glofas_cell',
                )

    def test_invalid_fabric_and_gauge_id_rejected(self, tmp_path: Path) -> None:
        """Non-string fabric/geofabric and unsafe gauge_id raise ValueError."""
        cfg = _make_config(tmp_path)
        with MaaSViewer(cfg) as viewer:
            with pytest.raises(ValueError, match='fabric'):
                viewer.render_watershed_polygon(
                    _TEST_LAT,
                    _TEST_LON,
                    fabric=123,  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError, match='geofabric'):
                viewer.render_watershed_polygon(
                    _TEST_LAT,
                    _TEST_LON,
                    geofabric=['glofas_cell'],  # type: ignore[arg-type]
                )
            for bad_gid in ('.', '..', '../etc/passwd', 'bad id!', 'a' * 129):
                with pytest.raises(ValueError, match='gauge_id'):
                    viewer.render_watershed_polygon(
                        _TEST_LAT,
                        _TEST_LON,
                        fabric='hydroatlas_full',
                        gauge_id=bad_gid,
                    )
                with pytest.raises(ValueError, match='gauge_id'):
                    viewer.render_forecast_view(
                        _TEST_LAT, _TEST_LON, gauge_id=bad_gid
                    )

    def test_watershed_glofas_cell(self, tmp_path: Path) -> None:
        """`glofas_cell` returns a strict-JSON GeoJSON polygon feature."""
        cfg = _make_config(tmp_path)
        with MaaSViewer(cfg) as viewer:
            feat = viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric='glofas_cell'
            )
        assert feat['type'] == 'Feature'
        assert feat['properties']['fabric'] == 'glofas_cell'
        json.dumps(feat, allow_nan=False)

    def test_watershed_merit_reach_separates_comid_and_linkno_and_caches(
        self, tmp_path: Path
    ) -> None:
        """`merit_reach` keeps COMID != LINKNO and uses SQLiteCache."""
        vc = VectorCatchment(
            geometry=_UNIT_SQUARE,
            area_km2=42.7,
            unit_ids=[71023456],
            outlet_unit_id=71023456,
            dataset='merit-hydro',
            mode='unit_catchment',
        )
        fake_vec = mock.MagicMock()
        fake_vec.layer.try_locate_unit.return_value = 71023456
        fake_vec.delineate_unit_catchment.return_value = vc

        cfg = _make_config(tmp_path, use_cache=True)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch(
                'frontend.maas_viewer.viewer.get_vector_delineator',
                autospec=True,
                return_value=fake_vec,
            ),
        ):
            feat1 = viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric='merit_reach', river_id=760069805
            )
            feat2 = viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric='merit_reach', river_id=760069805
            )

        json.dumps(feat1, allow_nan=False)
        assert feat1 == feat2
        assert fake_vec.delineate_unit_catchment.call_count == 1
        props = feat1['properties']
        assert props['fabric'] == 'merit_reach'
        assert props['comid'] == 71023456
        assert props['linkno'] == 760069805
        assert props['comid'] != props['linkno']
        assert props['area_km2'] == pytest.approx(42.7)
        assert props['delineation_mode'] == 'unit_catchment'

    def test_watershed_merit_reach_fallback_and_mode_propagation(
        self, tmp_path: Path
    ) -> None:
        """Network error on `fetch_river_id` falls back to local MERIT."""
        fallback_feature = {
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [list(_UNIT_SQUARE.exterior.coords)],
            },
            'properties': {
                'catchment_id': 'catchment_merit_71023456',
                'outlet_unit_id': 71023456,
                'area_km2': 19.3,
                'delineation_mode': 'official_ridgeline',
                'requested_delineation_mode': 'unit_catchment',
                'mode_fallback': True,
            },
        }
        cfg = _make_config(tmp_path, use_cache=False)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch.object(
                viewer.fetcher.geoglows,
                'fetch_river_id',
                autospec=True,
                side_effect=requests.ConnectionError('offline'),
            ),
            mock.patch(
                'frontend.maas_viewer.viewer.get_vector_delineator',
                autospec=True,
                return_value=None,
            ),
            mock.patch(
                'frontend.maas_viewer.viewer.HydroDelineator',
                autospec=True,
            ) as delin_cls,
        ):
            delin_cls.return_value.delineate_catchment.return_value = (
                fallback_feature
            )
            feat = viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric='merit_reach'
            )

        json.dumps(feat, allow_nan=False)
        assert not (cfg.cache_dir / 'maas_watershed_cache.sqlite').exists()
        props = feat['properties']
        assert props['comid'] == 71023456
        assert props['linkno'] is None
        assert props['delineation_mode'] == 'official_ridgeline'
        assert props['requested_delineation_mode'] == 'unit_catchment'
        assert props['mode_fallback'] is True

    @pytest.mark.parametrize(
        ('fabric', 'expected_mode'),
        [
            ('hydroatlas_unit', 'unit_catchment'),
            ('hydroatlas_full', 'official_ridgeline'),
        ],
    )
    def test_watershed_hydroatlas_caching_and_mode_propagation(
        self, tmp_path: Path, fabric: str, expected_mode: str
    ) -> None:
        """Verify HydroATLAS unit/full caching, `use_cache`, & mode metadata."""
        fake_res = {
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [list(_UNIT_SQUARE.exterior.coords)],
            },
            'properties': {
                'area_km2': 123.45,
                'upstream_reaches_count': 4,
                'reach_attributes': {'hydrobasins_unit': 7120000001},
                'delineation_mode': expected_mode,
                'requested_delineation_mode': 'exact_pour_point',
                'mode_fallback': True,
            },
        }

        # 1. With use_cache=True, second call at same coords hits SQLiteCache;
        #    different coords with same gauge_id do NOT collide (no poisoning).
        cfg_cached = _make_config(tmp_path / 'cached', use_cache=True)
        with (
            MaaSViewer(cfg_cached) as viewer,
            mock.patch(
                'frontend.maas_viewer.viewer.HydroDelineator',
                autospec=True,
            ) as delin_cls,
        ):
            delin_cls.return_value.delineate_catchment.return_value = fake_res
            feat1 = viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric=fabric, gauge_id='hybas_7120000001'
            )
            feat2 = viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric=fabric, gauge_id='hybas_7120000001'
            )
            feat_other_loc = viewer.render_watershed_polygon(
                _TEST_LAT + 1.0,
                _TEST_LON,
                fabric=fabric,
                gauge_id='hybas_7120000001',
            )
            assert delin_cls.return_value.delineate_catchment.call_count == 2

        json.dumps(feat1, allow_nan=False)
        assert feat1 == feat2
        assert feat_other_loc['properties']['fabric'] == fabric
        props = feat1['properties']
        assert props['area_km2'] == pytest.approx(123.5)
        assert props['hybas_id'] == 7120000001
        assert props['delineation_mode'] == expected_mode
        assert props['requested_delineation_mode'] == 'exact_pour_point'
        assert props['mode_fallback'] is True

        # 2. With use_cache=False, never reads or writes SQLite cache.
        cfg_uncached = _make_config(tmp_path / 'uncached', use_cache=False)
        with (
            MaaSViewer(cfg_uncached) as viewer_nc,
            mock.patch(
                'frontend.maas_viewer.viewer.HydroDelineator',
                autospec=True,
            ) as delin_cls_nc,
        ):
            delin_cls_nc.return_value.delineate_catchment.return_value = (
                fake_res
            )
            viewer_nc.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric=fabric
            )
            viewer_nc.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric=fabric
            )
            assert delin_cls_nc.return_value.delineate_catchment.call_count == 2
        assert not (
            cfg_uncached.cache_dir / 'maas_watershed_cache.sqlite'
        ).exists()

    def test_watershed_rejects_nonfinite_area_km2(self, tmp_path: Path) -> None:
        """Non-finite `area_km2` from delineation raises ValueError."""
        bad_res = {
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [list(_UNIT_SQUARE.exterior.coords)],
            },
            'properties': {'area_km2': math.nan},
        }
        cfg = _make_config(tmp_path, use_cache=False)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch(
                'frontend.maas_viewer.viewer.HydroDelineator',
                autospec=True,
            ) as delin_cls,
        ):
            delin_cls.return_value.delineate_catchment.return_value = bad_res
            with pytest.raises(ValueError, match='area_km2'):
                viewer.render_watershed_polygon(
                    _TEST_LAT, _TEST_LON, fabric='hydroatlas_full'
                )

    def test_watershed_cache_prunes_oldest_entries_beyond_cap(
        self, tmp_path: Path
    ) -> None:
        """Watershed SQLiteCache evicts oldest rows beyond the entry cap."""
        fake_res = {
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [list(_UNIT_SQUARE.exterior.coords)],
            },
            'properties': {'area_km2': 10.0},
        }
        cfg = _make_config(tmp_path, use_cache=True)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch(
                'frontend.maas_viewer.viewer._WATERSHED_CACHE_MAX_ENTRIES', 2
            ),
            mock.patch(
                'frontend.maas_viewer.viewer.HydroDelineator',
                autospec=True,
            ) as delin_cls,
        ):
            delin_cls.return_value.delineate_catchment.return_value = fake_res
            for i in range(3):
                viewer.render_watershed_polygon(
                    _TEST_LAT + i, _TEST_LON, fabric='hydroatlas_unit'
                )
            # Oldest entry (i=0) was pruned, so requesting it delineates again;
            # newest entry (i=2) remains cached.
            viewer.render_watershed_polygon(
                _TEST_LAT + 2, _TEST_LON, fabric='hydroatlas_unit'
            )
            assert delin_cls.return_value.delineate_catchment.call_count == 3
            viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric='hydroatlas_unit'
            )
            assert delin_cls.return_value.delineate_catchment.call_count == 4

    def test_watershed_cache_constant_clock_evicts_oldest_not_newest(
        self, tmp_path: Path
    ) -> None:
        """Equal `created_at` timestamps evict oldest row via `rowid DESC`."""
        fake_res = {
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [list(_UNIT_SQUARE.exterior.coords)],
            },
            'properties': {'area_km2': 10.0},
        }
        cfg = _make_config(tmp_path, use_cache=True)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch(
                'openhydronet.maas.fetcher.time.time',
                return_value=1_700_000_000.0,
            ),
            mock.patch(
                'frontend.maas_viewer.viewer._WATERSHED_CACHE_MAX_ENTRIES', 2
            ),
            mock.patch(
                'frontend.maas_viewer.viewer.HydroDelineator',
                autospec=True,
            ) as delin_cls,
        ):
            delin_cls.return_value.delineate_catchment.return_value = fake_res
            for i in range(3):
                viewer.render_watershed_polygon(
                    _TEST_LAT + i, _TEST_LON, fabric='hydroatlas_unit'
                )
            assert delin_cls.return_value.delineate_catchment.call_count == 3

            # Newest (i=2) and second-newest (i=1) must remain cached.
            viewer.render_watershed_polygon(
                _TEST_LAT + 2, _TEST_LON, fabric='hydroatlas_unit'
            )
            viewer.render_watershed_polygon(
                _TEST_LAT + 1, _TEST_LON, fabric='hydroatlas_unit'
            )
            assert delin_cls.return_value.delineate_catchment.call_count == 3

            # Oldest (i=0) must have been evicted, forcing re-delineation.
            viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric='hydroatlas_unit'
            )
            assert delin_cls.return_value.delineate_catchment.call_count == 4

    def test_watershed_cache_rejects_nonregular_sidecar(
        self, tmp_path: Path
    ) -> None:
        """Non-regular SQLite sidecar path (directory) is rejected."""
        cfg = _make_config(tmp_path, use_cache=True)
        cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        db_path = cfg.cache_dir / 'maas_watershed_cache.sqlite'
        (cfg.cache_dir / f'{db_path.name}-wal').mkdir()

        with (
            mock.patch(
                'frontend.maas_viewer.viewer.MaaSDataFetcher', autospec=True
            ) as fetcher_cls,
            pytest.raises(ValueError, match='non-regular'),
        ):
            MaaSViewer(cfg)
        fetcher_cls.assert_not_called()

    def test_watershed_cache_rejects_symlink_db_and_sidecars(
        self, tmp_path: Path
    ) -> None:
        """Symlinked DB or `-wal`/`-shm`/`-journal` sidecars raise."""
        victim = tmp_path / 'victim.txt'
        victim.write_text('untouched', encoding='utf-8')

        # 1. Symlinked DB present at __init__ fails before creating fetcher.
        cfg_init = _make_config(tmp_path / 'init_sym', use_cache=True)
        cfg_init.cache_dir.mkdir(parents=True, exist_ok=True)
        make_symlink(cfg_init.cache_dir / 'maas_watershed_cache.sqlite', victim)
        with (
            mock.patch(
                'frontend.maas_viewer.viewer.MaaSDataFetcher', autospec=True
            ) as fetcher_cls,
            pytest.raises(ValueError, match='symlink'),
        ):
            MaaSViewer(cfg_init)
        fetcher_cls.assert_not_called()
        assert victim.read_text(encoding='utf-8') == 'untouched'

        # 2. Symlinked sidecars (-wal, -shm, -journal) planted after init.
        cfg_sidecar = _make_config(tmp_path / 'sidecar_sym', use_cache=True)
        fake_feat = {
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [list(_UNIT_SQUARE.exterior.coords)],
            },
            'properties': {'area_km2': 10.0},
        }
        with MaaSViewer(cfg_sidecar) as viewer:
            viewer._put_watershed_cache('k0', fake_feat)  # noqa: SLF001
            db_path = viewer.watershed_cache.db_path
            for suffix in ('-wal', '-shm', '-journal'):
                sidecar = db_path.parent / f'{db_path.name}{suffix}'
                if sidecar.exists() or sidecar.is_symlink():
                    sidecar.unlink()
                make_symlink(sidecar, victim)
                try:
                    with pytest.raises(ValueError, match='symlink'):
                        viewer._get_watershed_cache('k0')  # noqa: SLF001
                    with pytest.raises(ValueError, match='symlink'):
                        viewer._put_watershed_cache('k1', fake_feat)  # noqa: SLF001
                finally:
                    sidecar.unlink()
        assert victim.read_text(encoding='utf-8') == 'untouched'

    def test_whitespace_fabric_outlet_unit_id_fallback_and_river_id_validation(
        self, tmp_path: Path
    ) -> None:
        """Whitespace fabric defaults, hybas falls back, river_id checked."""
        fake_res = {
            'type': 'Feature',
            'geometry': {
                'type': 'Polygon',
                'coordinates': [list(_UNIT_SQUARE.exterior.coords)],
            },
            'properties': {
                'area_km2': 55.0,
                'outlet_unit_id': 7120009999,
                'reach_attributes': {},
            },
        }
        cfg = _make_config(tmp_path, use_cache=False)
        with (
            MaaSViewer(cfg) as viewer,
            mock.patch(
                'frontend.maas_viewer.viewer.HydroDelineator',
                autospec=True,
            ) as delin_cls,
        ):
            delin_cls.return_value.delineate_catchment.return_value = fake_res
            feat_ws = viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric='   ', gauge_id='hybas_fallback'
            )
            feat_empty = viewer.render_watershed_polygon(
                _TEST_LAT, _TEST_LON, fabric='', gauge_id='hybas_fallback'
            )
            assert feat_ws['properties']['fabric'] == 'hydroatlas_full'
            assert feat_ws == feat_empty
            # HydroATLAS hybas_id falls back to props['outlet_unit_id'].
            assert feat_ws['properties']['hybas_id'] == 7120009999

            # Bad river_id types/values raise cleanly in both entry points.
            for bad_type in (True, False, np.bool_(1), 3.14, [760069805]):
                with pytest.raises(TypeError, match='river_id'):
                    viewer.render_forecast_view(
                        _TEST_LAT,
                        _TEST_LON,
                        river_id=bad_type,  # type: ignore[arg-type]
                    )
                with pytest.raises(TypeError, match='river_id'):
                    viewer.render_watershed_polygon(
                        _TEST_LAT,
                        _TEST_LON,
                        fabric='glofas_cell',
                        river_id=bad_type,  # type: ignore[arg-type]
                    )

            with pytest.raises(ValueError, match='river_id'):
                viewer.render_forecast_view(
                    _TEST_LAT,
                    _TEST_LON,
                    river_id='not-a-number',  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError, match='river_id'):
                viewer.render_watershed_polygon(
                    _TEST_LAT,
                    _TEST_LON,
                    fabric='glofas_cell',
                    river_id='not-a-number',  # type: ignore[arg-type]
                )

            # Numeric string river_id is accepted cleanly.
            feat_gl = viewer.render_watershed_polygon(
                _TEST_LAT,
                _TEST_LON,
                fabric='glofas_cell',
                river_id='760069805',  # type: ignore[arg-type]
            )
            assert feat_gl['properties']['fabric'] == 'glofas_cell'


@pytest.mark.unit
class TestMaaSReferenceUiHooks:
    """The MaaS tab exposes the reference selector and cadence tooltips."""

    def test_index_html_has_reference_selector_and_cadence_notes(
        self,
    ) -> None:
        """Verify the selector labels, query parameter, and tooltip hooks."""
        html_text = (
            Path(__file__).resolve().parents[1] / 'static' / 'index.html'
        ).read_text(encoding='utf-8')
        assert 'id="maasGlofasReferenceSelect"' in html_text
        assert 'GloFAS Reference:' in html_text
        for label in (
            'Control (Unperturbed)',
            'Ensemble Median',
            'Ensemble Mean',
        ):
            assert label in html_text
        assert 'setMaaSGlofasReference' in html_text
        assert '&glofas_reference=' in html_text
        assert 'maasGlofasReferenceTrace' in html_text
        assert "geoglows: '3-hourly instantaneous'" in html_text
        assert "glofas: 'daily mean'" in html_text

    def test_index_html_has_prediction_dots_and_strict_dot_locking(
        self,
    ) -> None:
        """Verify prediction dots on river map and strict dot locking hooks."""
        html_text = (
            Path(__file__).resolve().parents[1] / 'static' / 'index.html'
        ).read_text(encoding='utf-8')
        assert 'MAAS_PREDICTION_DOTS_MIN_ZOOM = 8' in html_text
        assert 'maasPredictionPointsByModel' in html_text
        assert 'deriveMaaSPredictionPointsFromFeatures' in html_text
        assert 'getMaaSPredictionPointsForModel' in html_text
        assert 'ensureMaaSPredictionPointsForModel' in html_text
        assert 'zoom >= MAAS_PREDICTION_DOTS_MIN_ZOOM' in html_text
        assert 'L.circleMarker([ptLat, ptLon]' in html_text
        assert 'gProps.prediction_points' in html_text
