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
"""Unit tests for HRES extractor (WB2, ECMWF Open Data, GRIB2, and routing)."""

from __future__ import annotations

import json
import logging
import struct
import sys
import types
from typing import TYPE_CHECKING, Self

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from openhydronet.multimet.timeseries_extractors._common import (
    normalize_source_mode,
)
from openhydronet.multimet.timeseries_extractors.config import (
    PRODUCT_BANDS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.hres import (
    OPEN_DATA_GRID_SHAPE,
    HRESExtractor,
    _select_wb2_tp,
    deaccumulate,
    decode_grib2_message,
    parse_ecmwf_index,
)
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = pytest.mark.unit


def _make_raw_ieee_grib2(
    values: np.ndarray,
    *,
    category: int = 0,
    number: int = 0,
    surface_type: int = 1,
    include_section7: bool = True,
) -> bytes:
    """Build a minimal uncompressed IEEE float GRIB2 message for unit tests."""
    header = b'GRIB' + b'\x00' * 12
    sec4_body = bytearray(23)
    sec4_body[4] = 0
    sec4_body[9] = category
    sec4_body[10] = number
    sec4_body[22] = surface_type
    sec4 = struct.pack('>IB', len(sec4_body), 4) + bytes(sec4_body[5:])
    sec5 = struct.pack('>IB', 11, 5) + b'\x00' * 4 + struct.pack('>H', 4)
    sec6 = struct.pack('>IB', 6, 6) + bytes([255])
    parts = [header, sec4, sec5, sec6]
    if include_section7:
        payload = np.asarray(values, dtype='>f4').tobytes()
        sec7 = struct.pack('>IB', 5 + len(payload), 7) + payload
        parts.append(sec7)
    parts.append(b'7777')
    return b''.join(parts)


def _make_wb2_dataset(
    dates: Sequence[str],
    *,
    lon_lat_order: bool = True,
    tp_var: str = 'total_precipitation_24hr',
) -> xr.Dataset:
    """Build a synthetic WeatherBench 2 HRES dataset on [0, 360) longitudes."""
    lats = np.linspace(-90.0, 90.0, 721, dtype=np.float64)
    lons_360 = np.linspace(0.0, 359.75, 1440, dtype=np.float64)
    times = pd.to_datetime(dates)
    lead_hours = np.arange(0, 241, 6, dtype=np.int64)
    leads = np.array(
        [np.timedelta64(int(h), 'h') for h in lead_hours],
        dtype='timedelta64[ns]',
    )
    n_t, n_l, n_lat, n_lon = len(times), len(leads), len(lats), len(lons_360)

    lons_180 = np.where(lons_360 > 180.0, lons_360 - 360.0, lons_360)
    # Distinct spatial pattern across prime meridian and central Europe:
    # lon_180 < 3 -> 285 K, 3 <= lon_180 < 7 -> 290 K, lon_180 >= 7 -> 295 K
    t2m_lon = np.where(
        lons_180 < 3.0, 285.15, np.where(lons_180 < 7.0, 290.15, 295.15)
    ).astype(np.float32)
    t2m = np.broadcast_to(
        t2m_lon[None, None, None, :], (n_t, n_l, n_lat, n_lon)
    ).copy()
    sp = np.full((n_t, n_l, n_lat, n_lon), 101000.0, dtype=np.float32)

    if tp_var == 'total_precipitation_24hr':
        # 0.004 m per 24h -> 4.0 mm/day
        tp = np.full((n_t, n_l, n_lat, n_lon), 0.004, dtype=np.float32)
    elif tp_var == 'total_precipitation_6hr':
        # 0.001 m per 6h -> 4.0 mm/day
        tp = np.full((n_t, n_l, n_lat, n_lon), 0.001, dtype=np.float32)
    else:
        # Cumulative meters: 0.004 m * (lead_hour / 24)
        tp_lead = (lead_hours / 24.0 * 0.004).astype(np.float32)
        tp = np.broadcast_to(
            tp_lead[None, :, None, None], (n_t, n_l, n_lat, n_lon)
        ).copy()

    if lon_lat_order:
        dims = ('time', 'prediction_timedelta', 'longitude', 'latitude')
        t2m = np.transpose(t2m, (0, 1, 3, 2))
        sp = np.transpose(sp, (0, 1, 3, 2))
        tp = np.transpose(tp, (0, 1, 3, 2))
    else:
        dims = ('time', 'prediction_timedelta', 'latitude', 'longitude')

    return xr.Dataset(
        {
            '2m_temperature': (dims, t2m),
            'surface_pressure': (dims, sp),
            tp_var: (dims, tp),
        },
        coords={
            'time': times,
            'prediction_timedelta': leads,
            'latitude': lats,
            'longitude': lons_360,
        },
    )


class _MinimalOpenDataFS:
    """Hermetic in-memory ECMWF Open Data FS supporting optional missing rad."""

    def __init__(
        self,
        available_dates: Sequence[str],
        *,
        include_radiation: bool = True,
        steps: Sequence[int] = (24, 48, 72, 96, 120, 144, 168, 192, 216, 240),
    ):
        self.available_dates = {
            pd.to_datetime(d).strftime('%Y%m%d') for d in available_dates
        }
        self.include_radiation = include_radiation
        self.steps = set(steps)
        self._cache: dict[int, tuple[bytes, bytes]] = {}
        self.cat_calls: int = 0

    @staticmethod
    def _parse(path: str) -> tuple[str, int]:
        fname = path.rsplit('/', 1)[-1]
        return fname[:8], int(fname.split('-')[1].rstrip('h'))

    def exists(self, path: str) -> bool:
        date_str, step = self._parse(path)
        return date_str in self.available_dates and step in self.steps

    def _build_step(self, step: int) -> tuple[bytes, bytes]:
        if step in self._cache:
            return self._cache[step]
        days = step / 24.0
        params: list[tuple[str, int, int, int, float]] = [
            ('2t', 0, 0, 1, 293.15),
            ('sp', 3, 0, 1, 100000.0),
            ('tp', 1, 193, 1, 0.005 * days),
        ]
        if self.include_radiation:
            params.extend(
                [
                    ('ssr', 4, 9, 1, 200.0 * 86400.0 * days),
                    ('str', 5, 5, 1, -50.0 * 86400.0 * days),
                ]
            )
        lines: list[str] = []
        blobs: list[bytes] = []
        offset = 0
        for name, cat, num, surf, val in params:
            grid = np.full(OPEN_DATA_GRID_SHAPE, val, dtype=np.float32)
            msg = _make_raw_ieee_grib2(
                grid, category=cat, number=num, surface_type=surf
            )
            lines.append(
                json.dumps(
                    {
                        'param': name,
                        'levtype': 'sfc',
                        'step': str(step),
                        '_offset': offset,
                        '_length': len(msg),
                    }
                )
            )
            blobs.append(msg)
            offset += len(msg)
        res = (('\n'.join(lines) + '\n').encode('utf-8'), b''.join(blobs))
        self._cache[step] = res
        return res

    def cat(
        self, paths: Sequence[str], *, on_error: str = 'raise'
    ) -> dict[str, bytes]:
        self.cat_calls += 1
        out: dict[str, bytes] = {}
        for path in paths:
            date_str, step = self._parse(path)
            if date_str not in self.available_dates or step not in self.steps:
                if on_error == 'omit':
                    continue
                raise FileNotFoundError(path)
            out[path] = self._build_step(step)[0]
        return out

    def cat_ranges(
        self, paths: Sequence[str], starts: Sequence[int], ends: Sequence[int]
    ) -> list[bytes]:
        out: list[bytes] = []
        for path, start, end in zip(paths, starts, ends, strict=True):
            _, step = self._parse(path)
            out.append(self._build_step(step)[1][start:end])
        return out


def test_decode_grib2_message_invalid_section5(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify section 5 template validation."""
    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.hres._has_module',
        lambda _name: False,
    )
    grib_header = b'GRIB' + b'\x00' * 12
    sec5 = struct.pack('>IB', 11, 5) + b'\x00' * 4 + b'\x00\x05'
    raw_bytes = grib_header + sec5 + b'7777'
    with pytest.raises(
        ValueError, match='Unsupported GRIB2 Section 5 template: 5'
    ):
        decode_grib2_message(raw_bytes, (1, 1), param='2t')


def test_decode_grib2_message_invalid_section6(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify section 6 bitmap validation."""
    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.hres._has_module',
        lambda _name: False,
    )
    grib_header = b'GRIB' + b'\x00' * 12
    sec6 = struct.pack('>IB', 6, 6) + b'\x00'
    raw_bytes = grib_header + sec6 + b'7777'
    with pytest.raises(
        ValueError, match='Unsupported GRIB2 Section 6 bitmap indicator: 0'
    ):
        decode_grib2_message(raw_bytes, (1, 1), param='2t')


def test_decode_grib2_message_missing_section7_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing Section 7 in raw IEEE fallback raises ValueError."""
    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.hres._has_module',
        lambda _name: False,
    )
    raw = _make_raw_ieee_grib2(
        np.ones((2, 2), dtype=np.float32), include_section7=False
    )
    with pytest.raises(ValueError, match='missing Section 7'):
        decode_grib2_message(raw, (2, 2), param='2t', context='unit')


def test_decode_grib2_eccodes_releases_handle_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """eccodes.codes_release is called in finally even if codes_get fails."""
    released: list[int] = []
    fake_eccodes = types.ModuleType('eccodes')
    fake_eccodes.codes_new_from_message = lambda _raw: 42  # type: ignore[attr-defined]
    fake_eccodes.codes_release = released.append  # type: ignore[attr-defined]

    def _boom(_gid: int, key: str) -> str:
        if key == 'shortName':
            raise RuntimeError('corrupt key')
        return ''

    fake_eccodes.codes_get = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'eccodes', fake_eccodes)
    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.hres._has_module',
        lambda name: name == 'eccodes',
    )

    with pytest.raises(RuntimeError, match='corrupt key'):
        decode_grib2_message(b'GRIBdummy7777', (1, 1), param='2t')
    assert released == [42]


@pytest.mark.parametrize(
    ('grib_unit', 'raw_val', 'expected_m'),
    [
        ('[m]', 0.005, 0.005),
        ('[kg/(m^2)]', 5.0, 0.005),
        ('[mm]', 5.0, 0.005),
    ],
)
def test_decode_grib2_rasterio_tp_unit_scaling(
    monkeypatch: pytest.MonkeyPatch,
    grib_unit: str,
    raw_val: float,
    expected_m: float,
) -> None:
    """GRIB_UNIT [m] vs [kg/(m^2)]/[mm] normalizes tp to meters cleanly."""

    class _FakeDataset:
        nodata = None

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _band: int) -> np.ndarray:
            return np.full((2, 2), raw_val, dtype=np.float32)

        def tags(self, _band: int) -> dict[str, str]:
            return {
                'GRIB_UNIT': grib_unit,
                'GRIB_PDS_TEMPLATE_NUMBERS': '1 8 2 0 0 0 0 0 1 0 0 0 0 1',
            }

    class _FakeMemFile:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def open(self) -> _FakeDataset:
            return _FakeDataset()

    fake_rio_io = types.ModuleType('rasterio.io')
    fake_rio_io.MemoryFile = _FakeMemFile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'rasterio.io', fake_rio_io)
    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.hres._has_module',
        lambda name: name == 'rasterio',
    )
    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.hres._has_grib2_grid_section',
        lambda _b: True,
    )

    arr = decode_grib2_message(b'GRIBdummy7777', (2, 2), param='tp')
    np.testing.assert_allclose(arr, expected_m, rtol=1e-6)


def test_parse_ecmwf_index_and_size_cap() -> None:
    """parse_ecmwf_index extracts surface ranges and rejects oversized blobs."""
    idx_text = '\n'.join(
        [
            json.dumps(
                {'param': '2t', 'levtype': 'sfc', '_offset': 0, '_length': 100}
            ),
            json.dumps(
                {
                    'param': '2t',
                    'levtype': 'pl',
                    '_offset': 100,
                    '_length': 50,
                }
            ),
            json.dumps(
                {
                    'param': 'tp',
                    'levtype': 'sfc',
                    '_offset': 150,
                    '_length': 200,
                }
            ),
        ]
    )
    parsed = parse_ecmwf_index(idx_text, {'2t', 'tp'})
    assert parsed == {'2t': (0, 100), 'tp': (150, 350)}

    huge_idx = json.dumps(
        {
            'param': 'tp',
            'levtype': 'sfc',
            '_offset': 0,
            '_length': 128 * 1024 * 1024,
        }
    )
    with pytest.raises(ValueError, match='Invalid GRIB2 byte range'):
        parse_ecmwf_index(huge_idx, {'tp'})


def test_deaccumulate_contiguous_and_non_contiguous() -> None:
    """Deaccumulate validates contiguous lead_days and clips negatives."""
    acc = np.array([[[1.0]], [[3.0]], [[2.5]]], dtype=np.float32)
    daily = deaccumulate(acc, clip_negative=True, lead_days=[1, 2, 3])
    np.testing.assert_allclose(daily[:, 0, 0], [1.0, 2.0, 0.0])

    with pytest.raises(ValueError, match='contiguous lead days'):
        deaccumulate(acc, lead_days=[1, 3, 4])


def test_wb2_lon_lat_orientation_greenwich_split_and_day_parity() -> None:
    """WB2 handles (longitude, latitude) layout, Greenwich split, & parity."""
    basins = gpd.GeoDataFrame(
        {
            'basin_id': ['greenwich', 'rhine_w', 'rhine_e'],
            'geometry': [
                box(-0.5, 51.0, 0.7, 51.8),
                box(5.0, 50.0, 5.5, 50.5),
                box(8.0, 49.0, 8.5, 49.5),
            ],
        },
        crs='EPSG:4326',
    ).set_index('basin_id')

    ds_wb2 = _make_wb2_dataset(
        ['2022-06-01', '2022-06-02'],
        lon_lat_order=True,
        tp_var='total_precipitation_24hr',
    )
    ext = HRESExtractor(data_dir=ds_wb2, source='wb2')

    out_range = ext.extract_for_basins(
        basins, start_date='2022-06-01', end_date='2022-06-02'
    )
    assert set(PRODUCT_BANDS[Product.HRES]).issubset(set(out_range.data_vars))
    assert 'hres_missing_fraction' in out_range.data_vars
    np.testing.assert_allclose(
        out_range['hres_temperature_2m'].sel(basin='greenwich'),
        12.0,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        out_range['hres_temperature_2m'].sel(basin='rhine_w'), 17.0, atol=1e-4
    )
    np.testing.assert_allclose(
        out_range['hres_temperature_2m'].sel(basin='rhine_e'), 22.0, atol=1e-4
    )
    np.testing.assert_allclose(
        out_range['hres_surface_pressure'], 101.0, atol=1e-4
    )
    np.testing.assert_allclose(
        out_range['hres_total_precipitation'], 4.0, atol=1e-4
    )
    np.testing.assert_allclose(
        out_range['hres_missing_fraction'], 0.0, atol=1e-6
    )

    out_day = ext.extract_day('2022-06-01', basins)
    assert 'hres_missing_fraction' in out_day
    for var in out_range.data_vars:
        np.testing.assert_allclose(
            out_day[var],
            out_range[var].isel(date=0).to_numpy(),
            equal_nan=True,
        )


def test_wb2_precomputed_weights_crop_and_placeholder_mismatch() -> None:
    """WB2 crops matching precomputed weights and raises on placeholder fail."""
    basins = gpd.GeoDataFrame(
        {'basin_id': ['b1'], 'geometry': [box(5.0, 50.0, 5.5, 50.5)]},
        crs='EPSG:4326',
    ).set_index('basin_id')
    ds_wb2 = _make_wb2_dataset(
        ['2022-06-01'], lon_lat_order=True, tp_var='total_precipitation_6hr'
    )
    ext = HRESExtractor(data_dir=ds_wb2, source='wb2')

    # Precomputed weights covering a wider box around b1
    wide_lats = np.arange(48.0, 53.01, 0.25)
    wide_lons = np.arange(3.0, 8.01, 0.25)
    wm = ZonalWeightMatrix.from_geodataframe(
        basins, wide_lats, wide_lons, cell_res_lat=0.25, cell_res_lon=0.25
    )

    out_wm = ext.extract_for_basins(
        basins,
        start_date='2022-06-01',
        end_date='2022-06-01',
        weights_matrix=wm,
    )
    np.testing.assert_allclose(
        out_wm['hres_total_precipitation'], 4.0, atol=1e-4
    )

    # Off-grid mismatched weights + placeholder None geometry must raise
    bad_wm = ZonalWeightMatrix.from_geodataframe(
        basins,
        np.arange(10.1, 12.11, 0.25),
        np.arange(10.1, 12.11, 0.25),
        cell_res_lat=0.25,
        cell_res_lon=0.25,
    )
    placeholder_gdf = gpd.GeoDataFrame(
        {'geometry': [None]}, index=basins.index, crs='EPSG:4326'
    )
    with pytest.raises(ValueError, match='cannot be aligned'):
        ext.extract_for_basins(
            placeholder_gdf,
            start_date='2022-06-01',
            end_date='2022-06-01',
            weights_matrix=bad_wm,
            use_bounding_box=False,
        )


def test_open_data_missing_radiation_and_missing_day_graceful(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Missing ssr/str (2024-02-29..03-05) and gap days return NaN cleanly."""
    basins = gpd.GeoDataFrame(
        {'basin_id': ['b1'], 'geometry': [box(5.0, 50.0, 5.5, 50.5)]},
        crs='EPSG:4326',
    ).set_index('basin_id')
    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.hres._has_module',
        lambda _name: False,
    )

    # 1. Early Open Data date (2024-03-01) with no ssr/str in index
    fs_no_rad = _MinimalOpenDataFS(['2024-03-01'], include_radiation=False)
    ext = HRESExtractor(source='open_data', fs=fs_no_rad)
    with caplog.at_level(logging.WARNING):
        out = ext.extract_for_basins_open_data(
            basins, start_date='2024-03-01', end_date='2024-03-01'
        )
    np.testing.assert_allclose(out['hres_temperature_2m'], 20.0, atol=1e-3)
    np.testing.assert_allclose(out['hres_total_precipitation'], 5.0, atol=1e-3)
    assert np.all(np.isnan(out['hres_surface_net_solar_radiation']))
    assert np.all(np.isnan(out['hres_surface_net_thermal_radiation']))
    np.testing.assert_allclose(out['hres_missing_fraction'], 0.0, atol=1e-6)
    assert fs_no_rad.cat_calls == 1

    # 2. Gap day (no published run) returns all-NaN with missing_fraction=1.0
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        out_gap = ext.extract_for_basins_open_data(
            basins, start_date='2024-03-02', end_date='2024-03-02'
        )
    assert np.all(np.isnan(out_gap['hres_temperature_2m']))
    np.testing.assert_allclose(out_gap['hres_missing_fraction'], 1.0)
    assert 'not published' in caplog.text


def test_hres_source_validation_and_routing() -> None:
    """Unknown/removed sources raise ValueError; archive/public route well."""
    with pytest.raises(ValueError, match='Invalid source'):
        HRESExtractor(source='bogus_source')

    with pytest.raises(ValueError, match='Unsupported HRES source'):
        HRESExtractor(source='local')

    assert normalize_source_mode(Product.HRES, 'public') == 'public'

    ext_arch = HRESExtractor(
        data_dir='gs://example-bucket/hres_0p1.zarr', source='archive'
    )
    assert ext_arch.source == 'archive'
    assert ext_arch.lats is None
    assert ext_arch.lons is None

    ext_pub = HRESExtractor(source='public')
    assert ext_pub.source == 'public'
    assert ext_pub.lats.shape == (721,)
    assert ext_pub.lons.shape == (1440,)


def test_hres_public_routing_open_data_gap_and_mixed_ranges(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """B4: source='public' splits WB2, gap (no GCS probes), and Open Data."""
    basins = gpd.GeoDataFrame(
        {'geometry': [box(-100.0, 35.0, -99.0, 36.0)]},
        index=pd.Index(['b1'], name='basin'),
        crs='EPSG:4326',
    )

    class _NoProbeFS:
        def exists(self, path: str) -> bool:
            raise AssertionError(f'Unexpected GCS probe on gap date: {path}')

    ext_pub = HRESExtractor(source='public', fs=_NoProbeFS())

    # 1. Pure coverage gap (2023-01-11..2024-02-28): zero GCS probes + warning
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ds_gap = ext_pub.extract_for_basins(
            basins, start_date='2023-06-01', end_date='2023-06-03'
        )
    assert ds_gap.sizes['date'] == 3
    assert np.all(np.isnan(ds_gap['hres_temperature_2m'].to_numpy()))
    np.testing.assert_allclose(ds_gap['hres_missing_fraction'].to_numpy(), 1.0)
    assert 'Public HRES coverage gap' in caplog.text

    # 2. Mixed WB2 + gap range (2023-01-05..2023-01-12): 6 WB2 days + 2 gap days
    wb2_calls: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def _fake_wb2(
        _basins: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        **_kw: object,
    ) -> xr.Dataset:
        s = pd.Timestamp(start_date)
        e = pd.Timestamp(end_date)
        wb2_calls.append((s, e))
        dates = pd.date_range(s, e, freq='D')
        leads = pd.to_timedelta(range(1, 11), unit='D')
        shape = (len(_basins), len(dates), len(leads))
        data_vars = {
            band: (
                ['basin', 'date', 'lead_time'],
                np.full(shape, 15.0, dtype=np.float32),
            )
            for band in PRODUCT_BANDS[Product.HRES]
        }
        data_vars['hres_missing_fraction'] = (
            ['basin', 'date', 'lead_time'],
            np.zeros(shape, dtype=np.float32),
        )
        return xr.Dataset(
            data_vars=data_vars,
            coords={
                'basin': [str(b) for b in _basins.index],
                'date': dates.to_numpy(),
                'lead_time': leads.to_numpy(),
            },
        )

    od_calls: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def _fake_open_data(
        _basins: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        **_kw: object,
    ) -> xr.Dataset:
        s = pd.Timestamp(start_date)
        e = pd.Timestamp(end_date)
        od_calls.append((s, e))
        dates = pd.date_range(s, e, freq='D')
        leads = pd.to_timedelta(range(1, 11), unit='D')
        shape = (len(_basins), len(dates), len(leads))
        data_vars = {
            band: (
                ['basin', 'date', 'lead_time'],
                np.full(shape, 20.0, dtype=np.float32),
            )
            for band in PRODUCT_BANDS[Product.HRES]
        }
        data_vars['hres_missing_fraction'] = (
            ['basin', 'date', 'lead_time'],
            np.zeros(shape, dtype=np.float32),
        )
        return xr.Dataset(
            data_vars=data_vars,
            coords={
                'basin': [str(b) for b in _basins.index],
                'date': dates.to_numpy(),
                'lead_time': leads.to_numpy(),
            },
        )

    monkeypatch.setattr(ext_pub, 'extract_for_basins_wb2', _fake_wb2)
    monkeypatch.setattr(
        ext_pub, 'extract_for_basins_open_data', _fake_open_data
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ds_mixed = ext_pub.extract_for_basins(
            basins, start_date='2023-01-05', end_date='2023-01-12'
        )
    assert wb2_calls == [
        (pd.Timestamp('2023-01-05'), pd.Timestamp('2023-01-10'))
    ]
    assert od_calls == []
    assert ds_mixed.sizes['date'] == 8
    np.testing.assert_allclose(
        ds_mixed['hres_temperature_2m'].to_numpy()[:, :6, :], 15.0
    )
    assert np.all(
        np.isnan(ds_mixed['hres_temperature_2m'].to_numpy()[:, 6:, :])
    )
    np.testing.assert_allclose(
        ds_mixed['hres_missing_fraction'].to_numpy()[:, 6:, :], 1.0
    )
    assert 'Public HRES coverage gap' in caplog.text

    # 3. 2024+ range routes directly to Open Data
    ds_od = ext_pub.extract_for_basins(
        basins, start_date='2024-05-01', end_date='2024-05-02'
    )
    assert od_calls == [
        (pd.Timestamp('2024-05-01'), pd.Timestamp('2024-05-02'))
    ]
    np.testing.assert_allclose(ds_od['hres_temperature_2m'].to_numpy(), 20.0)


def test_wb2_select_tp_lead_day_1_with_nan_0h() -> None:
    """B4: _select_wb2_tp returns finite lead day 1 even when 0h is NaN."""
    lead_hours = np.array([0.0, 24.0, 48.0], dtype=np.float64)
    tp_reduced = np.array([[np.nan, 12.5, 20.0]], dtype=np.float32)
    tp_miss = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    res_day1 = _select_wb2_tp(
        tp_reduced, tp_miss, lead_hours, 'total_precipitation', lt_day=1
    )
    assert res_day1 is not None
    vals1, miss1 = res_day1
    np.testing.assert_allclose(vals1, [12.5], atol=1e-5)
    np.testing.assert_allclose(miss1, [0.0], atol=1e-5)

    res_day2 = _select_wb2_tp(
        tp_reduced, tp_miss, lead_hours, 'total_precipitation', lt_day=2
    )
    assert res_day2 is not None
    vals2, miss2 = res_day2
    np.testing.assert_allclose(vals2, [7.5], atol=1e-5)
    np.testing.assert_allclose(miss2, [0.0], atol=1e-5)


def test_hres_zero_buffer_weights_wb2_and_open_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-buffered cached weights work in WB2 and Open Data."""
    basins = gpd.GeoDataFrame(
        {'geometry': [box(-80.1, 35.1, -79.4, 35.6)]},
        index=pd.Index(['b1'], name='basin'),
        crs='EPSG:4326',
    )
    ext_od = HRESExtractor(source='open_data')
    lat_mask = (ext_od.lats >= 35.0) & (ext_od.lats <= 35.75)
    lon_mask = (ext_od.lons >= -80.25) & (ext_od.lons <= -79.25)
    wm_lats = ext_od.lats[lat_mask]
    wm_lons = ext_od.lons[lon_mask]
    wm = ZonalWeightMatrix.from_geodataframe(
        basins, wm_lats, wm_lons, cell_res_lat=0.25, cell_res_lon=0.25
    )

    wb2_lats = np.arange(34.0, 37.01, 0.25, dtype=np.float64)
    wb2_lons = np.arange(-81.0, -78.01, 0.25, dtype=np.float64) % 360.0
    times = pd.date_range('2023-01-05', periods=1, freq='D')
    deltas = pd.to_timedelta([0, 24], unit='h')
    shape = (len(times), len(deltas), len(wb2_lats), len(wb2_lons))
    wb2_ds = xr.Dataset(
        data_vars={
            '2m_temperature': (
                ['time', 'prediction_timedelta', 'latitude', 'longitude'],
                np.full(shape, 285.15, dtype=np.float32),
            ),
            'surface_pressure': (
                ['time', 'prediction_timedelta', 'latitude', 'longitude'],
                np.full(shape, 101300.0, dtype=np.float32),
            ),
            'total_precipitation_24hr': (
                ['time', 'prediction_timedelta', 'latitude', 'longitude'],
                np.full(shape, 0.005, dtype=np.float32),
            ),
        },
        coords={
            'time': times,
            'prediction_timedelta': deltas,
            'latitude': wb2_lats,
            'longitude': wb2_lons,
        },
    )
    ds_wb2 = HRESExtractor(
        data_dir=wb2_ds, source='wb2'
    ).extract_for_basins_wb2(
        basins,
        start_date='2023-01-05',
        end_date='2023-01-05',
        weights_matrix=wm,
        use_bounding_box=True,
    )
    np.testing.assert_allclose(
        ds_wb2['hres_temperature_2m'].to_numpy()[:, 0, 0], [12.0], atol=1e-3
    )

    captured: dict[str, object] = {}

    def _fake_run_od(
        _date_idx: pd.DatetimeIndex,
        data_dict: dict[str, np.ndarray],
        missing_fraction: np.ndarray,
        matrix: ZonalWeightMatrix,
        _expected_bands: Sequence[str],
        *_rest: object,
    ) -> None:
        captured['matrix'] = matrix
        captured['lat_idx'] = _rest[3]
        captured['lon_idx'] = _rest[4]
        data_dict['hres_temperature_2m'][:] = 18.0
        missing_fraction[:] = 0.0

    monkeypatch.setattr(ext_od, '_run_open_data_days', _fake_run_od)
    monkeypatch.setattr(ext_od, '_get_open_data_fs', object)
    ds_od = ext_od.extract_for_basins_open_data(
        basins,
        start_date='2024-03-06',
        end_date='2024-03-06',
        weights_matrix=wm,
        use_bounding_box=True,
    )
    mat = captured['matrix']
    assert isinstance(mat, ZonalWeightMatrix)
    assert len(mat.lats) == len(wm_lats)
    assert len(mat.lons) == len(wm_lons)
    assert len(captured['lat_idx']) == len(wm_lats)  # type: ignore[arg-type]
    assert len(captured['lon_idx']) == len(wm_lons)  # type: ignore[arg-type]
    np.testing.assert_allclose(ds_od['hres_temperature_2m'].to_numpy(), 18.0)


def test_hres_public_concat_clears_unavailable_radiation_attrs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3-way public concat clears WB2 unavailable attrs on >= 2024-03-06."""
    basins = gpd.GeoDataFrame(
        {'geometry': [box(-80.1, 35.1, -79.4, 35.6)]},
        index=pd.Index(['b1'], name='basin'),
        crs='EPSG:4326',
    )
    ext_pub = HRESExtractor(source='public')

    def _fake_wb2(
        _b: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        **_kw: object,
    ) -> xr.Dataset:
        dates = pd.date_range(
            pd.Timestamp(start_date), pd.Timestamp(end_date), freq='D'
        )
        leads = pd.to_timedelta(range(1, 11), unit='D')
        s = (len(_b), len(dates), len(leads))
        rad_bands = {
            'hres_surface_net_solar_radiation',
            'hres_surface_net_thermal_radiation',
        }
        dvars = {
            band: (
                ['basin', 'date', 'lead_time'],
                np.full(
                    s, np.nan if band in rad_bands else 10.0, dtype=np.float32
                ),
                {'status': 'unavailable', 'comment': 'Unavailable in WB2'}
                if band in rad_bands
                else {},
            )
            for band in PRODUCT_BANDS[Product.HRES]
        }
        dvars['hres_missing_fraction'] = (
            ['basin', 'date', 'lead_time'],
            np.zeros(s, dtype=np.float32),
            {},
        )
        return xr.Dataset(
            data_vars=dvars,
            coords={
                'basin': [str(x) for x in _b.index],
                'date': dates.to_numpy(),
                'lead_time': leads.to_numpy(),
            },
        )

    def _fake_od(
        _b: gpd.GeoDataFrame,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        **_kw: object,
    ) -> xr.Dataset:
        dates = pd.date_range(
            pd.Timestamp(start_date), pd.Timestamp(end_date), freq='D'
        )
        leads = pd.to_timedelta(range(1, 11), unit='D')
        s = (len(_b), len(dates), len(leads))
        dvars = {
            band: (
                ['basin', 'date', 'lead_time'],
                np.full(s, 25.0, dtype=np.float32),
            )
            for band in PRODUCT_BANDS[Product.HRES]
        }
        dvars['hres_missing_fraction'] = (
            ['basin', 'date', 'lead_time'],
            np.zeros(s, dtype=np.float32),
        )
        return xr.Dataset(
            data_vars=dvars,
            coords={
                'basin': [str(x) for x in _b.index],
                'date': dates.to_numpy(),
                'lead_time': leads.to_numpy(),
            },
        )

    monkeypatch.setattr(ext_pub, 'extract_for_basins_wb2', _fake_wb2)
    monkeypatch.setattr(ext_pub, 'extract_for_basins_open_data', _fake_od)
    ds_pub = ext_pub.extract_for_basins(
        basins, start_date='2023-01-10', end_date='2024-03-06'
    )
    for rad_band in (
        'hres_surface_net_solar_radiation',
        'hres_surface_net_thermal_radiation',
    ):
        assert 'status' not in ds_pub[rad_band].attrs
        assert 'comment' not in ds_pub[rad_band].attrs


def test_hres_open_data_prefix_and_bounded_index_reader() -> None:
    """Verify exported hres_open_data_prefix and bounded index reader."""
    import io  # noqa: PLC0415

    from openhydronet.multimet.timeseries_extractors.hres import (  # noqa: PLC0415
        hres_open_data_prefix,
        read_ecmwf_index_bytes,
    )

    assert (
        hres_open_data_prefix('2025-03-04', bucket='gs://ecmwf-open-data/')
        == 'ecmwf-open-data/20250304/00z/ifs/0p25/oper/20250304000000'
    )

    class _FakeOpenFS:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def open(self, _path: str, _mode: str = 'rb') -> io.BytesIO:
            return io.BytesIO(self._payload)

    assert (
        read_ecmwf_index_bytes('x.index', fs=_FakeOpenFS(b'ok'), max_bytes=16)  # type: ignore[arg-type]
        == b'ok'
    )
    with pytest.raises(ValueError, match='exceeds maximum allowed size'):
        read_ecmwf_index_bytes(
            'x.index',
            fs=_FakeOpenFS(b'x' * 32),  # type: ignore[arg-type]
            max_bytes=16,
        )


def test_hres_wb2_close_partial_6h_and_lead_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pruned WB2 closes parent, 6h needs 4 steps, bad leads raise."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        hres as hres_mod,
    )

    closed = {'count': 0}
    raw_ds = xr.Dataset(
        {
            '2m_temperature': (['x'], [280.0]),
            'unused_3d': (['x'], [1.0]),
        }
    )
    raw_ds.set_close(lambda: closed.__setitem__('count', closed['count'] + 1))
    monkeypatch.setattr(xr, 'open_zarr', lambda *_a, **_k: raw_ds)
    with hres_mod.open_wb2_hres_dataset('wb2_local.zarr') as pruned:
        assert list(pruned.data_vars) == ['2m_temperature']
    assert closed['count'] == 1

    # Partial 6-hourly day (only 3 of 4 steps) returns None.
    partial = hres_mod._select_wb2_tp(  # noqa: SLF001
        np.ones((1, 3), dtype=np.float32),
        np.zeros((1, 3), dtype=np.float32),
        np.array([6.0, 12.0, 18.0]),
        'total_precipitation_6hr',
        1,
    )
    assert partial is None

    ext = HRESExtractor(source='open_data')
    basins = gpd.GeoDataFrame(
        {'geometry': [box(5.0, 50.0, 5.5, 50.5)]},
        index=pd.Index(['b1'], name='basin'),
        crs='EPSG:4326',
    )
    with pytest.raises(ValueError, match='Unsupported lead_steps'):
        ext.extract_day('2025-03-04', basins, lead_steps=[12, 36])
