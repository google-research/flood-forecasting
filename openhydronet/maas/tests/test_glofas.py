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

"""Offline unit tests for `openhydronet.maas.glofas` reference series & Zarr."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openhydronet.maas.config import GLOFAS_RES_DEG
from openhydronet.maas.glofas import (
    DEFAULT_GLOFAS_REFERENCE,
    GLOFAS_REFERENCE_FIELDS,
    GloFASClient,
    _reanalysis_period_label,
    compute_glofas_reanalysis_return_periods,
    describe_glofas_reference,
    extract_glofas_zarr_series,
    glofas_reference_field,
    normalize_glofas_reference,
    parse_glofas_forecast_response,
)
from openhydronet.maas.networks import glofas_cell_center
from openhydronet.maas.tests.conftest import (
    build_daily_discharge_series,
    build_glofas_forecast_payload,
    mock_response,
)

if TYPE_CHECKING:
    from pathlib import Path

_LAT = 38.6270
_LON = -90.1994


def _write_glofas_archive(
    path: Path,
    *,
    extra_dims: dict[str, int] | None = None,
    lon_0_360: bool = False,
    time_dim: str = 'time',
    include_nat: bool = False,
) -> None:
    """Write a small synthetic GloFAS archive around the LISFLOOD cell."""
    cell_lat, cell_lon = glofas_cell_center(_LAT, _LON, GLOFAS_RES_DEG)
    lats = cell_lat + GLOFAS_RES_DEG * np.arange(-1, 2)
    lons = cell_lon + GLOFAS_RES_DEG * np.arange(-1, 2)
    if lon_0_360:
        lons = np.mod(lons, 360.0)
    time_coord = (
        pd.date_range('2020-01-01', periods=4, freq='D').to_numpy().copy()
    )
    if include_nat:
        time_coord[1] = np.datetime64('NaT')
    extras = dict(extra_dims or {})
    dims = [time_dim, *extras, 'latitude', 'longitude']
    shape = [4, *extras.values(), 3, 3]
    data = np.zeros(shape, dtype=np.float32)
    scales = {'step': 100.0, 'number': 10.0}
    for flat_idx in np.ndindex(*shape[:-2]):
        day, *extra_idx = flat_idx
        value = 1000.0 * (day + 1)
        for name, idx in zip(extras, extra_idx, strict=True):
            value += scales.get(name, 0.0) * idx
        data[(*flat_idx, 1, 1)] = value
    coords: dict[str, object] = {
        time_dim: time_coord,
        'latitude': lats,
        'longitude': lons,
        **{name: np.arange(size) for name, size in extras.items()},
    }
    ds = xr.Dataset({'dis24': (dims, data)}, coords=coords)
    if path.suffix == '.nc':
        ds.to_netcdf(path)
    else:
        ds.to_zarr(path, mode='w', zarr_format=2, consolidated=True)


@pytest.mark.unit
class TestGlofasReferenceSeries:
    """Tests the native GloFAS reference-series selection helpers."""

    def test_reference_fields_default_describe_and_validation(self) -> None:
        """Verify native series, descriptor options, and invalid rejection."""
        assert GLOFAS_REFERENCE_FIELDS == {
            'control': 'discharge_deterministic',
            'median': 'discharge_median',
            'mean': 'discharge_mean',
        }
        assert DEFAULT_GLOFAS_REFERENCE == 'control'
        assert normalize_glofas_reference(None) == 'control'
        assert normalize_glofas_reference(' Median ') == 'median'
        assert glofas_reference_field('MEAN') == 'discharge_mean'

        desc = describe_glofas_reference('median')
        assert desc['key'] == 'median'
        assert desc['field'] == 'discharge_median'
        assert desc['label'] == 'Ensemble Median'
        assert [o['key'] for o in desc['options']] == [
            'control',
            'median',
            'mean',
        ]
        assert {o['label'] for o in desc['options']} == {
            'Control (Unperturbed)',
            'Ensemble Median',
            'Ensemble Mean',
        }

        for bad in ('p75', ''):
            with pytest.raises(ValueError, match='Unsupported GloFAS'):
                normalize_glofas_reference(bad)
        with pytest.raises(TypeError, match='must be a string'):
            normalize_glofas_reference(1)  # type: ignore[arg-type]


@pytest.mark.unit
class TestGlofasForecastClientAndReanalysis:
    """Tests GloFAS forecast parsing, HTTP client options, and reanalysis."""

    def test_parse_glofas_forecast_validation_and_reanalysis(self) -> None:
        """Verify forecast parsing, null handling, schema checks, & RPs."""
        raw_glofas = build_glofas_forecast_payload(
            times=['2026-04-01', '2026-04-02', '2026-04-03']
        )
        parsed = parse_glofas_forecast_response(raw_glofas, _LAT, _LON)
        assert parsed['status'] == 'live'
        assert len(parsed['data']) == 3
        assert parsed['data'][2]['discharge_deterministic'] == pytest.approx(
            3050.0
        )
        assert set(parsed['ensemble_members']) == {'member01', 'member02'}

        mock_sess = mock.MagicMock()
        mock_sess.get.return_value = mock_response(200, json_payload=raw_glofas)
        client = GloFASClient(session=mock_sess)
        fetched = client.fetch_forecast(_LAT, _LON, forecast_days=15)
        assert fetched['status'] == 'live'
        assert mock_sess.get.call_args.kwargs['params']['ensemble'] == 'true'

        parsed_null = parse_glofas_forecast_response(
            {
                'daily': {
                    **raw_glofas['daily'],
                    'river_discharge': [2250.0, None, 3050.0],
                    'river_discharge_member01': [1800.0, None, 2400.0],
                }
            },
            _LAT,
            _LON,
        )
        assert parsed_null['data'][1]['discharge_deterministic'] is None
        assert parsed_null['ensemble_members']['member01'][1] is None

        missing_det = {
            'daily': {
                k: v
                for k, v in raw_glofas['daily'].items()
                if k != 'river_discharge'
            }
        }
        with pytest.raises(KeyError, match='river_discharge'):
            parse_glofas_forecast_response(missing_det, _LAT, _LON)
        with pytest.raises(ValueError, match='Length mismatch'):
            parse_glofas_forecast_response(
                {
                    'daily': {
                        **raw_glofas['daily'],
                        'river_discharge_member01': [1800.0, 2100.0],
                    }
                },
                _LAT,
                _LON,
            )
        with pytest.raises(TypeError, match='Expected sequence'):
            parse_glofas_forecast_response(
                {
                    'daily': {
                        **raw_glofas['daily'],
                        'river_discharge_member01': 'invalid',
                    }
                },
                _LAT,
                _LON,
            )

        times, discharges = build_daily_discharge_series(
            start_year=2010, n_years=12
        )
        rp = compute_glofas_reanalysis_return_periods(
            {
                'latitude': 38.625,
                'longitude': -90.175,
                'daily': {'time': times, 'river_discharge': discharges},
            },
            end_year=2021,
        )
        assert rp is not None
        assert rp['return_period_100'] > rp['return_period_2'] > 0.0

    def test_glofas_client_mount_http_and_timeout_forwarding(self) -> None:
        """Verify https:// omits http:// adapter and timeout_s forwards."""
        with GloFASClient() as https_client:
            assert https_client._mount_http is False  # noqa: SLF001
            assert 'https://' in https_client.session.adapters
            assert 'http://' not in https_client.session.adapters
        with GloFASClient(
            base_url='HTTPS://flood-api.open-meteo.com/v1/flood'
        ) as upper_https:
            assert upper_https.base_url == (
                'https://flood-api.open-meteo.com/v1/flood'
            )
            assert upper_https._mount_http is False  # noqa: SLF001
            assert 'http://' not in upper_https.session.adapters
        with GloFASClient(base_url='http://127.0.0.1:8080/flood') as http_cli:
            assert 'http://' in http_cli.session.adapters

        times, values = build_daily_discharge_series(
            start_year=2010, n_years=10
        )
        reanalysis = {
            'latitude': 38.625,
            'longitude': -90.175,
            'daily': {'time': times, 'river_discharge': values},
        }
        mock_sess = mock.MagicMock()
        mock_sess.get.return_value = mock_response(200, json_payload=reanalysis)
        client = GloFASClient(timeout_s=10.0, session=mock_sess)

        client.fetch_reanalysis_payload(38.625, -90.175, timeout_s=45.0)
        assert mock_sess.get.call_args.kwargs['timeout'] == 45.0

        rp = client.fetch_reanalysis_return_periods(
            38.625, -90.175, end_year=2019, method='gumbel', timeout_s=55.0
        )
        assert rp is not None
        assert mock_sess.get.call_args.kwargs['timeout'] == 55.0

    def test_ocean_all_none_period_labels_and_dry_constant_cells(self) -> None:
        """Verify ocean masking, custom period labels, & dry/constant None."""
        ocean_payload = {
            'latitude': 25.025,
            'longitude': -40.025,
            'daily': {
                'time': ['2026-04-01', '2026-04-02', '2026-04-03'],
                'river_discharge': [None, None, None],
                'river_discharge_mean': [None, None, None],
                'river_discharge_median': [None, None, None],
                'river_discharge_max': [None, None, None],
                'river_discharge_min': [None, None, None],
                'river_discharge_p25': [None, None, None],
                'river_discharge_p75': [None, None, None],
            },
        }
        parsed = parse_glofas_forecast_response(ocean_payload, 25.0, -40.0)
        assert parsed['available'] is False
        assert parsed['status'] == 'unavailable'
        assert parsed['grid_lat'] == pytest.approx(25.025)
        assert parsed['grid_lon'] == pytest.approx(-40.025)

        assert _reanalysis_period_label('1995-01-01', 2006) == '1995-2006'
        assert (
            _reanalysis_period_label('1995-06-15', 2006)
            == '1995-06-15 to 2006-12-31'
        )
        assert (
            _reanalysis_period_label('custom-start', 2006)
            == 'custom-start to 2006-12-31'
        )
        assert _reanalysis_period_label('  ', 2006) == '1984-2006'

        times, values = build_daily_discharge_series(
            start_year=1995, n_years=12
        )
        # Actual valid data starts mid-year (1995-06-15..2006-12-31): earlier
        # values are None, so period & source reflect the actual valid window.
        mid_values: list[float | None] = [
            None if t < '1995-06-15' else v
            for t, v in zip(times, values, strict=True)
        ]
        rp_mid = compute_glofas_reanalysis_return_periods(
            {
                'latitude': 38.625,
                'longitude': -90.175,
                'daily': {'time': times, 'river_discharge': mid_values},
            },
            end_year=2006,
            method='gema',
            start_date='1995-01-01',
        )
        assert rp_mid is not None
        assert rp_mid['period'] == '1995-06-15 to 2006-12-31'
        assert '1995-06-15 to 2006-12-31' in rp_mid['source']

        # Requested 1984..2025 with valid data 1997-01-01..2025-12-31 reports
        # the actual valid year span 1997-2025.
        full_dates = pd.date_range('1984-01-01', '2025-12-31', freq='D')
        full_times = [d.strftime('%Y-%m-%d') for d in full_dates]
        full_vals: list[float | None] = [
            None
            if d.year < 1997
            else round(
                1000.0
                + 150.0 * (d.year - 1997)
                + (500.0 if d.dayofyear == 150 else 0.0),
                2,
            )
            for d in full_dates
        ]
        rp_actual = compute_glofas_reanalysis_return_periods(
            {
                'latitude': 38.625,
                'longitude': -90.175,
                'daily': {'time': full_times, 'river_discharge': full_vals},
            },
            end_year=2025,
            method='gumbel',
            start_date='1984-01-01',
        )
        assert rp_actual is not None
        assert rp_actual['period'] == '1997-2025'
        assert '1997-2025' in rp_actual['source']

        for const_flow in (0.0, 25.0):
            assert (
                compute_glofas_reanalysis_return_periods(
                    {
                        'latitude': 22.025,
                        'longitude': 15.025,
                        'daily': {
                            'time': times,
                            'river_discharge': [const_flow] * len(times),
                        },
                    },
                    end_year=2006,
                    method='gema',
                )
                is None
            )


@pytest.mark.unit
class TestExtractGlofasZarrSeries:
    """Tests `step` / `number` / NaN coordinate handling in Zarr extraction."""

    def test_time_only_and_lon_360_valid_time_nat_skip(
        self, tmp_path: Path
    ) -> None:
        """Verify plain archive, `[0, 360)` lons, `valid_time`, & `NaT` skip."""
        _write_glofas_archive(tmp_path / 'glofas.zarr')
        records = extract_glofas_zarr_series(
            tmp_path / 'glofas.zarr', _LAT, _LON
        )
        assert [r['time'] for r in records] == [
            '2020-01-01',
            '2020-01-02',
            '2020-01-03',
            '2020-01-04',
        ]
        assert [r['discharge'] for r in records] == [
            1000.0,
            2000.0,
            3000.0,
            4000.0,
        ]

        archive_360 = tmp_path / 'glofas_360.zarr'
        _write_glofas_archive(
            archive_360, lon_0_360=True, time_dim='valid_time', include_nat=True
        )
        rec_360 = extract_glofas_zarr_series(archive_360, _LAT, _LON)
        assert [r['time'] for r in rec_360] == [
            '2020-01-01',
            '2020-01-03',
            '2020-01-04',
        ]
        assert [r['discharge'] for r in rec_360] == [1000.0, 3000.0, 4000.0]

    def test_nan_coordinates_partial_succeeds_and_all_nan_raises(
        self, tmp_path: Path
    ) -> None:
        """Verify partial-NaN uses nanargmin; all-NaN raises ValueError."""
        cell_lat, cell_lon = glofas_cell_center(_LAT, _LON, GLOFAS_RES_DEG)
        times = pd.date_range('2020-01-01', periods=2, freq='D')

        partial_path = tmp_path / 'partial_nan.zarr'
        data = np.zeros((2, 3, 3), dtype=np.float32)
        data[:, 1, 1] = [1234.0, 2345.0]
        xr.Dataset(
            {'dis24': (('time', 'latitude', 'longitude'), data)},
            coords={
                'time': times,
                'latitude': np.array([np.nan, cell_lat, np.nan]),
                'longitude': np.array([np.nan, cell_lon, np.nan]),
            },
        ).to_zarr(partial_path, mode='w', zarr_format=2, consolidated=True)
        recs = extract_glofas_zarr_series(partial_path, _LAT, _LON)
        assert [r['discharge'] for r in recs] == [1234.0, 2345.0]

        all_nan_path = tmp_path / 'all_nan.zarr'
        xr.Dataset(
            {
                'dis24': (
                    ('time', 'latitude', 'longitude'),
                    np.zeros((2, 2, 2), dtype=np.float32),
                )
            },
            coords={
                'time': times,
                'latitude': np.array([np.nan, np.nan]),
                'longitude': np.array([cell_lon, cell_lon + GLOFAS_RES_DEG]),
            },
        ).to_zarr(all_nan_path, mode='w', zarr_format=2, consolidated=True)
        with pytest.raises(ValueError, match='no finite'):
            extract_glofas_zarr_series(all_nan_path, _LAT, _LON)

    def test_step_number_and_unexpected_dimensions(
        self, tmp_path: Path
    ) -> None:
        """Verify explicit `step`/`number` slicing and extra-dim rejection."""
        fc_path = tmp_path / 'fc.zarr'
        _write_glofas_archive(fc_path, extra_dims={'step': 3})
        with pytest.raises(ValueError, match=r'`step` dimension.*`step_index`'):
            extract_glofas_zarr_series(fc_path, _LAT, _LON)
        with pytest.raises(TypeError, match='must be an integer'):
            extract_glofas_zarr_series(fc_path, _LAT, _LON, step_index=True)
        assert [
            r['discharge']
            for r in extract_glofas_zarr_series(
                fc_path, _LAT, _LON, step_index=2
            )
        ] == [1200.0, 2200.0, 3200.0, 4200.0]
        with pytest.raises(ValueError, match='out of range'):
            extract_glofas_zarr_series(fc_path, _LAT, _LON, step_index=3)

        ens_nc = tmp_path / 'ens.nc'
        _write_glofas_archive(ens_nc, extra_dims={'number': 2})
        with pytest.raises(
            ValueError, match=r'`number` dimension.*`member_index`'
        ):
            extract_glofas_zarr_series(ens_nc, _LAT, _LON)
        with pytest.raises(TypeError, match='must be an integer'):
            extract_glofas_zarr_series(ens_nc, _LAT, _LON, member_index=False)
        assert [
            r['discharge']
            for r in extract_glofas_zarr_series(
                ens_nc, _LAT, _LON, member_index=1
            )
        ] == [1010.0, 2010.0, 3010.0, 4010.0]

        both = tmp_path / 'ens_fc.zarr'
        _write_glofas_archive(both, extra_dims={'step': 3, 'number': 2})
        assert [
            r['discharge']
            for r in extract_glofas_zarr_series(
                both, _LAT, _LON, step_index=1, member_index=1
            )
        ] == [1110.0, 2110.0, 3110.0, 4110.0]

        odd = tmp_path / 'odd.zarr'
        _write_glofas_archive(odd, extra_dims={'surface': 1})
        with pytest.raises(
            ValueError, match=r"Unexpected dimensions \('time', 'surface'\)"
        ):
            extract_glofas_zarr_series(odd, _LAT, _LON)

    def test_missing_timestep_stays_nan(self, tmp_path: Path) -> None:
        """Verify a missing timestep is returned as `NaN`, never filled."""
        _write_glofas_archive(tmp_path / 'gap.zarr')
        with xr.open_zarr(tmp_path / 'gap.zarr') as ds:
            patched = ds['dis24'].to_numpy().copy()
            dims = ds['dis24'].dims
            coords = {k: v.to_numpy() for k, v in ds.coords.items()}
        patched[2, 1, 1] = np.nan
        xr.Dataset({'dis24': (dims, patched)}, coords=coords).to_zarr(
            tmp_path / 'gap_nan.zarr',
            mode='w',
            zarr_format=2,
            consolidated=True,
        )
        records = extract_glofas_zarr_series(
            tmp_path / 'gap_nan.zarr', _LAT, _LON
        )
        assert math.isnan(records[2]['discharge'])
        assert records[3]['discharge'] == 4000.0
