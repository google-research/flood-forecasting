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

"""Unit tests for real-time meteorological forcing fetcher."""

from __future__ import annotations

import base64
import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openhydronet.multimet.tests.conftest import (
    write_psl_netcdf,
    write_synthetic_imerg_nc4,
)
from openhydronet.multimet.timeseries_extractors.config import (
    PRODUCT_BANDS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.cpc import CPCExtractor
from openhydronet.multimet.timeseries_extractors.hres import (
    OPEN_DATA_GRID_SHAPE,
    HRESExtractor,
    decode_grib2_message,
    find_latest_hres_open_data_date,
)
from openhydronet.multimet.timeseries_extractors.realtime import (
    DEFAULT_COLDSTART_LOOKBACK_DAYS,
    RealtimeForcingFetcher,
    build_arg_parser,
    fetch_realtime_multimet,
    inspect_store_last_valid_date,
    read_hot_start_state_date,
)
from openhydronet.multimet.timeseries_extractors.realtime import (
    main as realtime_main,
)
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
)
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if TYPE_CHECKING:
    from collections.abc import Sequence

    import geopandas as gpd

pytestmark = pytest.mark.unit

# Standard WMO GRIB2 Section 0-6 headers for 0.25-deg global (721x1440)
# grid_ieee messages.
_GRIB2_IEEE_HEADERS: dict[str, bytes] = {
    '2t': base64.b64decode(
        'R1JJQv//AAIAAAAAAD9fKgAAABUBAGIAAAQAAQfXAxcMAAAAAgAAAEgDAAAP16AAAAAABv///////////////////wAABaAAAALRAAAAAP////8Dk4cAAAAAADAAAAAAAcnDgAAehIAAHoSAAAAAACIEAAAAAAAAAP+AAAAAAQAAAABnAAAAAAL///////8AAAAMBQAP16AABAEAAAAGBv8AP16FBw=='
    ),
    'sp': base64.b64decode(
        'R1JJQv//AAIAAAAAAD9fKgAAABUBAGIAAAQAAQfXAxcMAAAAAgAAAEgDAAAP16AAAAAABv///////////////////wAABaAAAALRAAAAAP////8Dk4cAAAAAADAAAAAAAcnDgAAehIAAHoSAAAAAACIEAAAAAAMAAP+AAAAAAQAAAAAB//////////////8AAAAMBQAP16AABAEAAAAGBv8AP16FBw=='
    ),
    'tp': base64.b64decode(
        'R1JJQv//AAIAAAAAAD9fQgAAABUBAGIAAAQBAQfXAxcMAAAAAgAAAEgDAAAP16AAAAAABv///////////////////wAABaAAAALRAAAAAP////8Dk4cAAAAAADAAAAAAAcnDgAAehIAAHoSAAAAAADoEAAAACAHBAP+AAAAAAQAAAAAB//////////////8H1wMXDAAAAQAAAAABAgEAAAAA/wAAAAAAAAAMBQAP16AABAEAAAAGBv8AP16FBw=='
    ),
    'ssr': base64.b64decode(
        'R1JJQv//wAIAAAAAAD9fKgAAABUBAGIAAAQAAQfXAxcMAAAAAgAAAEgDAAAP16AAAAAABv///////////////////wAABaAAAALRAAAAAP////8Dk4cAAAAAADAAAAAAAcnDgAAehIAAHoSAAAAAACIEAAAAALSwAP+AAAAAAQAAAAAB//////////////8AAAAMBQAP16AABAEAAAAGBv8AP16FBw=='
    ),
    'str': base64.b64decode(
        'R1JJQv//wAIAAAAAAD9fKgAAABUBAGIAAAQAAQfXAxcMAAAAAgAAAEgDAAAP16AAAAAABv///////////////////wAABaAAAALRAAAAAP////8Dk4cAAAAAADAAAAAAAcnDgAAehIAAHoSAAAAAACIEAAAAALSxAP+AAAAAAQAAAAAB//////////////8AAAAMBQAP16AABAEAAAAGBv8AP16FBw=='
    ),
}


def _encode_test_grib2_message(
    param: str,
    val_nh: float,
    val_sh: float,
    shape: tuple[int, int] = OPEN_DATA_GRID_SHAPE,
    nan_rows: slice | None = None,
) -> bytes:
    """Encode a WMO GRIB2 message on the 0.25-deg global grid (IEEE float32)."""
    if shape != OPEN_DATA_GRID_SHAPE:
        raise ValueError(f'Expected shape {OPEN_DATA_GRID_SHAPE}, got {shape}')
    header = _GRIB2_IEEE_HEADERS[param]
    arr = np.full(shape, val_nh, dtype='>f4')
    # In raw ECMWF GRIB2, row 0 is +90N and row 720 is -90S.
    arr[shape[0] // 2 + 1 :, :] = val_sh
    if nan_rows is not None:
        arr[nan_rows, :] = np.nan
    return header + arr.tobytes() + b'7777'


def _physical_values_for_param_and_step(
    param: str, step: int
) -> tuple[float, float]:
    """Return deterministic (Northern, Southern Hemisphere) WMO values."""
    days_elapsed = step / 24.0
    if param == '2t':
        return 293.15, 250.0
    if param == 'sp':
        return 101325.0, 50000.0
    if param == 'tp':
        return 0.005 * days_elapsed, 0.0
    if param == 'ssr':
        return 200.0 * 86400.0 * days_elapsed, 0.0
    if param == 'str':
        return -50.0 * 86400.0 * days_elapsed, 0.0
    raise ValueError(f'Unexpected param {param!r}')


class FakeECMWFOpenDataFS:
    """In-memory mock of gs://ecmwf-open-data serving ecCodes GRIB2 bytes."""

    _STEP_CACHE: ClassVar[dict[int, tuple[bytes, bytes]]] = {}
    _PARAMS: ClassVar[tuple[str, ...]] = ('2t', 'sp', 'tp', 'ssr', 'str')
    _LOCK: ClassVar[threading.RLock] = threading.RLock()

    def __init__(
        self,
        available_dates: Sequence[str],
        published_steps: Sequence[int] | None = None,
        custom_step_values: dict[tuple[str, int], tuple[float, float]]
        | None = None,
    ) -> None:
        """Initialize mock ECMWF Open Data filesystem."""
        self.available_dates = {
            pd.to_datetime(d).strftime('%Y%m%d') for d in available_dates
        }
        self.published_steps = (
            set(published_steps)
            if published_steps is not None
            else set(range(24, 241, 24))
        )
        self.custom_step_values = custom_step_values or {}
        self._local_step_cache: dict[int, tuple[bytes, bytes]] = {}
        self.requested_index_paths: list[str] = []
        self.requested_grib_ranges: list[tuple[str, int, int]] = []

    def _parse_date_and_step(self, path: str) -> tuple[str, int]:
        fname = path.rsplit('/', 1)[-1]
        date_str = fname[:8]
        step_part = fname.split('-')[1]
        step = int(step_part.rstrip('h'))
        return date_str, step

    def exists(self, path: str) -> bool:
        """Return True if ``path`` exists in the mock open-data store."""
        date_str, step = self._parse_date_and_step(path)
        return date_str in self.available_dates and step in self.published_steps

    def _get_step_index_and_grib(self, step: int) -> tuple[bytes, bytes]:
        with self._LOCK:
            if not self.custom_step_values and step in self._STEP_CACHE:
                return self._STEP_CACHE[step]
            if step in self._local_step_cache:
                return self._local_step_cache[step]

            lines: list[str] = []
            chunks: list[bytes] = []
            offset = 0
            for param in self._PARAMS:
                if (param, step) in self.custom_step_values:
                    val_nh, val_sh = self.custom_step_values[(param, step)]
                else:
                    val_nh, val_sh = _physical_values_for_param_and_step(
                        param, step
                    )
                msg = _encode_test_grib2_message(param, val_nh, val_sh)
                lines.append(
                    json.dumps(
                        {
                            'param': param,
                            'levtype': 'sfc',
                            'step': str(step),
                            '_offset': offset,
                            '_length': len(msg),
                        }
                    )
                )
                chunks.append(msg)
                offset += len(msg)

            idx_bytes = ('\n'.join(lines) + '\n').encode('utf-8')
            grib_bytes = b''.join(chunks)
            if not self.custom_step_values:
                self._STEP_CACHE[step] = (idx_bytes, grib_bytes)
            else:
                self._local_step_cache[step] = (idx_bytes, grib_bytes)
            return idx_bytes, grib_bytes

    def cat(self, paths: Sequence[str]) -> dict[str, Any]:
        """Return mock GRIB2 index bytes for each path."""
        out: dict[str, Any] = {}
        for p in paths:
            with self._LOCK:
                self.requested_index_paths.append(p)
            date_str, step = self._parse_date_and_step(p)
            if (
                date_str not in self.available_dates
                or step not in self.published_steps
            ):
                raise FileNotFoundError(p)
            idx_bytes, _ = self._get_step_index_and_grib(step)
            out[p] = idx_bytes
        return out

    def cat_ranges(
        self, paths: Sequence[str], starts: Sequence[int], ends: Sequence[int]
    ) -> list[bytes]:
        """Return mock GRIB2 byte slices for each requested range."""
        blobs: list[bytes] = []
        for p, s, e in zip(paths, starts, ends, strict=True):
            with self._LOCK:
                self.requested_grib_ranges.append((p, s, e))
            date_str, step = self._parse_date_and_step(p)
            if (
                date_str not in self.available_dates
                or step not in self.published_steps
            ):
                raise FileNotFoundError(p)
            _, grib_bytes = self._get_step_index_and_grib(step)
            blobs.append(grib_bytes[s:e])
        return blobs


def test_decode_grib2_message_bitmap_and_param_validation() -> None:
    """Verify GRIB2 decoding, bitmap NaN conversion, and param validation."""
    msg = _encode_test_grib2_message(
        '2t',
        val_nh=290.0,
        val_sh=260.0,
        nan_rows=slice(100, 120),
    )
    decoded = decode_grib2_message(
        msg, OPEN_DATA_GRID_SHAPE, param='2t', context='test_bitmap'
    )
    assert decoded.shape == OPEN_DATA_GRID_SHAPE
    assert np.all(np.isnan(decoded[100:120, :]))
    assert np.allclose(decoded[:100, :], 290.0, atol=1e-2)
    assert np.allclose(decoded[361:, :], 260.0, atol=1e-2)

    with pytest.raises(ValueError, match=r'GRIB2 parameter mismatch'):
        decode_grib2_message(
            msg, OPEN_DATA_GRID_SHAPE, param='tp', context='wrong_param'
        )


def test_find_latest_hres_open_data_date() -> None:
    """Verify walking backwards to find newest published 00z run."""
    fs = FakeECMWFOpenDataFS(available_dates=['2026-09-25', '2026-09-26'])
    latest = find_latest_hres_open_data_date(
        reference_date='2026-09-28',
        max_lookback_days=5,
        fs=fs,
    )
    assert latest == pd.Timestamp('2026-09-26')

    with pytest.raises(
        FileNotFoundError, match=r'No published ECMWF Open Data'
    ):
        find_latest_hres_open_data_date(
            reference_date='2026-10-15',
            max_lookback_days=3,
            fs=fs,
        )


def test_hres_open_data_extraction_and_spinup_1d_optimization(
    us_basins_gdf: gpd.GeoDataFrame,
) -> None:
    """Verify GRIB2 decoding, unit conversion, and spinup_only_before."""
    fs = FakeECMWFOpenDataFS(
        available_dates=['2026-09-25', '2026-09-26', '2026-09-27']
    )
    ext = HRESExtractor(source='open_data', fs=fs)

    ds = ext.extract_for_basins(
        us_basins_gdf,
        start_date='2026-09-25',
        end_date='2026-09-28',
        spinup_only_before='2026-09-27',
    )

    assert ds['hres_temperature_2m'].shape == (len(us_basins_gdf), 4, 10)

    for d_idx in (0, 1):
        assert np.allclose(
            ds['hres_temperature_2m'].to_numpy()[:, d_idx, 0], 20.0, atol=1e-2
        )
        assert np.allclose(
            ds['hres_surface_pressure'].to_numpy()[:, d_idx, 0],
            101.325,
            atol=1e-2,
        )
        assert np.allclose(
            ds['hres_total_precipitation'].to_numpy()[:, d_idx, 0],
            5.0,
            atol=1e-2,
        )
        assert np.allclose(
            ds['hres_surface_net_solar_radiation'].to_numpy()[:, d_idx, 0],
            200.0,
            atol=1e-1,
        )
        assert np.allclose(
            ds['hres_surface_net_thermal_radiation'].to_numpy()[:, d_idx, 0],
            -50.0,
            atol=1e-1,
        )
        assert np.all(
            np.isnan(ds['hres_temperature_2m'].to_numpy()[:, d_idx, 1:])
        )
        assert np.all(
            np.isnan(ds['hres_total_precipitation'].to_numpy()[:, d_idx, 1:])
        )
        assert np.allclose(
            ds['hres_missing_fraction'].to_numpy()[:, d_idx, 0], 0.0, atol=1e-4
        )
        assert np.allclose(
            ds['hres_missing_fraction'].to_numpy()[:, d_idx, 1:], 1.0, atol=1e-4
        )

    assert np.allclose(
        ds['hres_temperature_2m'].to_numpy()[:, 2, :], 20.0, atol=1e-2
    )
    assert np.allclose(
        ds['hres_surface_pressure'].to_numpy()[:, 2, :], 101.325, atol=1e-2
    )
    assert np.allclose(
        ds['hres_total_precipitation'].to_numpy()[:, 2, :], 5.0, atol=1e-2
    )
    assert np.allclose(
        ds['hres_surface_net_solar_radiation'].to_numpy()[:, 2, :],
        200.0,
        atol=1e-1,
    )
    assert np.allclose(
        ds['hres_surface_net_thermal_radiation'].to_numpy()[:, 2, :],
        -50.0,
        atol=1e-1,
    )
    assert np.allclose(
        ds['hres_missing_fraction'].to_numpy()[:, 2, :], 0.0, atol=1e-4
    )

    assert np.all(np.isnan(ds['hres_temperature_2m'].to_numpy()[:, 3, :]))
    assert np.allclose(
        ds['hres_missing_fraction'].to_numpy()[:, 3, :], 1.0, atol=1e-4
    )

    assert len([p for p in fs.requested_index_paths if '/20260925/' in p]) == 1
    assert len([p for p in fs.requested_index_paths if '/20260926/' in p]) == 1
    assert len([p for p in fs.requested_index_paths if '/20260927/' in p]) == 10


def test_hres_open_data_subdaily_averaging_and_incomplete_run_errors(
    us_basins_gdf: gpd.GeoDataFrame,
) -> None:
    """Verify sub-daily 3h averaging and FileNotFoundError on partial runs."""
    subdaily_steps = [3, 6, 9, 12, 15, 18, 21, 24]
    custom_vals: dict[tuple[str, int], tuple[float, float]] = {}
    for idx, step in enumerate(subdaily_steps):
        temp_k = 283.15 if idx % 2 == 0 else 303.15
        custom_vals[('2t', step)] = (temp_k, 250.0)

    fs = FakeECMWFOpenDataFS(
        available_dates=['2026-09-25'],
        published_steps=subdaily_steps,
        custom_step_values=custom_vals,
    )
    ext = HRESExtractor(source='open_data', fs=fs)
    ds = ext.extract_for_basins_open_data(
        us_basins_gdf,
        start_date='2026-09-25',
        end_date='2026-09-25',
        spinup_only_before='2026-09-26',
    )
    assert np.allclose(
        ds['hres_temperature_2m'].to_numpy()[:, 0, 0], 20.0, atol=1e-2
    )
    assert np.allclose(
        ds['hres_total_precipitation'].to_numpy()[:, 0, 0], 5.0, atol=1e-2
    )

    ds_unpub = ext.extract_for_basins_open_data(
        us_basins_gdf,
        start_date='2026-10-01',
        end_date='2026-10-02',
    )
    assert np.all(np.isnan(ds_unpub['hres_temperature_2m'].to_numpy()))
    assert np.allclose(ds_unpub['hres_missing_fraction'].to_numpy(), 1.0)

    with pytest.raises(
        FileNotFoundError, match=r'Incomplete ECMWF Open Data HRES run'
    ):
        ext.extract_for_basins_open_data(
            us_basins_gdf,
            start_date='2026-09-25',
            end_date='2026-09-25',
            spinup_only_before=None,
        )


def test_read_hot_start_state_date_from_file_and_dir(tmp_path: Path) -> None:
    """Verify reading saved hot-start timestamps and raising on bad inputs."""
    state_dir = tmp_path / 'hot_start'
    state_dir.mkdir()

    with pytest.raises(FileNotFoundError, match=r'No \.npz hot-start state'):
        read_hot_start_state_date(state_dir)

    bad_txt = tmp_path / 'not_npz.txt'
    bad_txt.write_text('hello', encoding='utf-8')
    with pytest.raises(ValueError, match=r'Expected a \.npz hot-start state'):
        read_hot_start_state_date(bad_txt)

    bad_npz = tmp_path / 'missing_date_key.npz'
    np.savez(bad_npz, h=np.zeros((1, 64)))
    with pytest.raises(
        ValueError, match=r'does not contain any recognized date key'
    ):
        read_hot_start_state_date(bad_npz)

    f1 = state_dir / 'state_basin_1.npz'
    f2 = state_dir / 'state_basin_2.npz'
    np.savez(f1, h=np.zeros((1, 64)), date=np.array('2026-09-24'))
    np.savez(f2, h=np.zeros((1, 64)), last_date=np.array('2026-09-22'))

    assert read_hot_start_state_date(f1) == pd.Timestamp('2026-09-24')
    assert read_hot_start_state_date(state_dir) == pd.Timestamp('2026-09-22')


def test_coldstart_and_hotstart_end_to_end_workflow(  # noqa: PLR0915 - E2E test
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test Cold-Start followed by Hot-Start incremental append & healing."""
    basin_ids = [str(b) for b in us_basins_gdf.index]
    out_dir = tmp_path / 'realtime_forcing'
    cpc_cache_dir = tmp_path / 'cpc_cache'
    imerg_cache_dir = tmp_path / 'imerg_cache'
    monkeypatch.setenv('MULTIMET_IMERG_CACHE', str(imerg_cache_dir))

    all_dates = [f'2026-09-{d:02d}' for d in range(21, 28)]
    fs = FakeECMWFOpenDataFS(available_dates=all_dates)

    minx, miny, maxx, maxy = us_basins_gdf.total_bounds
    imerg_lats = np.arange(
        np.ceil(maxy) + 1.0, np.floor(miny) - 1.0, -0.1, dtype=np.float32
    )
    imerg_lons = np.arange(
        np.floor(minx) - 1.0, np.ceil(maxx) + 1.0, 0.1, dtype=np.float32
    )

    cpc_state = {'run': 1}

    def _fake_imerg_download(
        url: str, target_path: str, **_kwargs: object
    ) -> str:
        del url
        is_run1_trailing = cpc_state['run'] == 1 and '20260925' in str(
            target_path
        )
        daily_mm = (
            float('nan')
            if is_run1_trailing
            else (4.0 if cpc_state['run'] == 1 else 8.0)
        )
        t_path = Path(target_path)
        t_path.parent.mkdir(parents=True, exist_ok=True)
        write_synthetic_imerg_nc4(
            t_path,
            fill_value=daily_mm,
            transpose_dims=False,
            include_time=False,
            lats=imerg_lats,
            lons=imerg_lons,
        )
        return target_path

    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.imerg.download_daily_imerg',
        _fake_imerg_download,
    )

    def _fake_cpc_download(
        url: str, target_path: str, **_kwargs: object
    ) -> str:
        del url
        t_path = Path(target_path)
        t_path.parent.mkdir(parents=True, exist_ok=True)
        if cpc_state['run'] == 1:
            dates = pd.date_range('2026-09-21', '2026-09-25', freq='D')
            write_psl_netcdf(t_path.parent, 2026, dates, fill_value=3.0)
            with xr.open_dataset(t_path) as ds_tmp:
                ds_mod = ds_tmp.load()
            ds_mod['precip'].to_numpy()[:-1] = 3.0
            ds_mod['precip'].to_numpy()[-1] = np.nan
            ds_mod.to_netcdf(t_path)
        else:
            dates = pd.date_range('2026-09-21', '2026-09-27', freq='D')
            write_psl_netcdf(t_path.parent, 2026, dates, fill_value=6.0)
            with xr.open_dataset(t_path) as ds_tmp:
                ds_mod = ds_tmp.load()
            ds_mod['precip'].to_numpy()[:] = 6.0
            ds_mod.to_netcdf(t_path)
        return target_path

    monkeypatch.setattr(
        'openhydronet.multimet.utils.cpc.download_http_file', _fake_cpc_download
    )

    cold_res = fetch_realtime_multimet(
        basins=us_basins_gdf,
        output_dir=out_dir,
        mode='coldstart',
        reference_date='2026-09-25',
        lookback_days=4,
        full_forecast_days=1,
        cpc_cache_dir=str(cpc_cache_dir),
        hres_fs=fs,
    )
    assert set(cold_res.keys()) == {'HRES', 'IMERG', 'CPC'}
    assert cold_res.reference_date == pd.Timestamp('2026-09-25')
    assert cold_res.product_windows['HRES'] == (
        pd.Timestamp('2026-09-21'),
        pd.Timestamp('2026-09-25'),
    )

    with xr.open_zarr(cold_res['HRES']) as ds_hres_1:
        assert len(ds_hres_1['date']) == 5
        assert np.all(
            ~np.isnan(ds_hres_1['hres_temperature_2m'].to_numpy()[:, :4, 0])
        )
        assert np.all(
            np.isnan(ds_hres_1['hres_temperature_2m'].to_numpy()[:, :4, 1:])
        )
        assert np.allclose(
            ds_hres_1['hres_missing_fraction'].to_numpy()[:, :4, 0], 0.0
        )
        assert np.allclose(
            ds_hres_1['hres_missing_fraction'].to_numpy()[:, :4, 1:], 1.0
        )
        assert np.all(
            ~np.isnan(ds_hres_1['hres_temperature_2m'].to_numpy()[:, 4, :])
        )
        assert np.allclose(
            ds_hres_1['hres_missing_fraction'].to_numpy()[:, 4, :], 0.0
        )

    with xr.open_zarr(cold_res['IMERG']) as ds_imerg_1:
        assert len(ds_imerg_1['date']) == 5
        assert np.allclose(
            ds_imerg_1['imerg_precipitation'].to_numpy()[:, :4], 4.0, atol=1e-3
        )
        assert np.all(
            np.isnan(ds_imerg_1['imerg_precipitation'].to_numpy()[:, 4])
        )
        assert np.allclose(
            ds_imerg_1['imerg_missing_fraction'].to_numpy()[:, :4], 0.0
        )
        assert np.allclose(
            ds_imerg_1['imerg_missing_fraction'].to_numpy()[:, 4], 1.0
        )

    with xr.open_zarr(cold_res['CPC']) as ds_cpc_1:
        assert len(ds_cpc_1['date']) == 5
        assert np.allclose(
            ds_cpc_1['cpc_precipitation'].to_numpy()[:, :4], 3.0, atol=1e-3
        )
        assert np.all(np.isnan(ds_cpc_1['cpc_precipitation'].to_numpy()[:, 4]))
        assert np.allclose(
            ds_cpc_1['cpc_missing_fraction'].to_numpy()[:, :4], 0.0
        )
        assert np.allclose(
            ds_cpc_1['cpc_missing_fraction'].to_numpy()[:, 4], 1.0
        )

    writer = MultiMetZarrWriter(out_dir)
    assert inspect_store_last_valid_date(
        writer, Product.IMERG, basin_ids
    ) == pd.Timestamp('2026-09-24')
    assert inspect_store_last_valid_date(
        writer, Product.CPC, basin_ids
    ) == pd.Timestamp('2026-09-24')
    assert inspect_store_last_valid_date(
        writer, Product.HRES, basin_ids
    ) == pd.Timestamp('2026-09-25')

    cpc_state['run'] = 2
    hot_res = fetch_realtime_multimet(
        basins=us_basins_gdf,
        output_dir=out_dir,
        mode='hotstart',
        reference_date='2026-09-27',
        full_forecast_days=1,
        cpc_cache_dir=str(cpc_cache_dir),
        hres_fs=fs,
    )
    assert hot_res.product_windows['IMERG'] == (
        pd.Timestamp('2026-09-24'),
        pd.Timestamp('2026-09-27'),
    )
    assert hot_res.product_windows['CPC'] == (
        pd.Timestamp('2026-09-24'),
        pd.Timestamp('2026-09-27'),
    )
    assert hot_res.product_windows['HRES'] == (
        pd.Timestamp('2026-09-25'),
        pd.Timestamp('2026-09-27'),
    )

    with xr.open_zarr(hot_res['IMERG']) as ds_imerg_2:
        assert len(ds_imerg_2['date']) == 7
        assert np.allclose(
            ds_imerg_2['imerg_precipitation'].to_numpy()[:, :4], 4.0, atol=1e-3
        )
        assert np.allclose(
            ds_imerg_2['imerg_precipitation'].to_numpy()[:, 4:], 8.0, atol=1e-3
        )
        assert np.allclose(ds_imerg_2['imerg_missing_fraction'].to_numpy(), 0.0)

    with xr.open_zarr(hot_res['CPC']) as ds_cpc_2:
        assert len(ds_cpc_2['date']) == 7
        assert np.allclose(
            ds_cpc_2['cpc_precipitation'].to_numpy()[:, :4], 3.0, atol=1e-3
        )
        assert np.allclose(
            ds_cpc_2['cpc_precipitation'].to_numpy()[:, 4:], 6.0, atol=1e-3
        )
        assert np.allclose(ds_cpc_2['cpc_missing_fraction'].to_numpy(), 0.0)

    with xr.open_zarr(hot_res['HRES']) as ds_hres_2:
        assert len(ds_hres_2['date']) == 7
        assert np.all(
            ~np.isnan(ds_hres_2['hres_temperature_2m'].to_numpy()[:, 4, :])
        )
        assert np.allclose(
            ds_hres_2['hres_missing_fraction'].to_numpy()[:, 4, :], 0.0
        )
        assert np.all(
            ~np.isnan(ds_hres_2['hres_temperature_2m'].to_numpy()[:, 5, 0])
        )
        assert np.all(
            ~np.isnan(ds_hres_2['hres_temperature_2m'].to_numpy()[:, 6, :])
        )


def test_inspect_store_last_valid_date_checks_all_bands_and_all_basins(
    tmp_path: Path,
) -> None:
    """Verify inspect_store_last_valid_date checks secondary bands & basins."""
    writer = MultiMetZarrWriter(tmp_path / 'strict_check')
    basins = ['basin_1', 'basin_2']
    dates = pd.date_range('2026-09-21', '2026-09-23', freq='D')
    leads = pd.to_timedelta(range(1, 11), unit='D')

    data_vars = {}
    for band in PRODUCT_BANDS[Product.HRES]:
        arr = np.ones((2, 3, 10), dtype=np.float32)
        if band == 'hres_surface_net_thermal_radiation':
            arr[:, 2, :] = np.nan
        elif band == 'hres_temperature_2m':
            arr[1, 1, 4] = np.nan
        data_vars[band] = (['basin', 'date', 'lead_time'], arr)
    data_vars['hres_missing_fraction'] = (
        ['basin', 'date', 'lead_time'],
        np.zeros((2, 3, 10), dtype=np.float32),
    )

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            'basin': basins,
            'date': dates.to_numpy(),
            'lead_time': leads.to_numpy(),
        },
    )
    writer.write_or_append(ds, Product.HRES)

    assert inspect_store_last_valid_date(
        writer, Product.HRES, basins, require_all_leads_on_last_date=False
    ) == pd.Timestamp('2026-09-22')
    assert inspect_store_last_valid_date(
        writer, Product.HRES, basins, require_all_leads_on_last_date=True
    ) == pd.Timestamp('2026-09-21')


def test_default_coldstart_lookback_and_validation_errors(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """Verify 365-day default lookback and validation on bad arguments."""
    with pytest.raises(ValueError, match=r'Invalid imerg_source'):
        RealtimeForcingFetcher(tmp_path, imerg_source='auto')

    fetcher = RealtimeForcingFetcher(tmp_path)
    basin_ids = [str(b) for b in us_basins_gdf.index]
    ref_dt = pd.Timestamp('2026-09-27')
    start_dt, end_dt = fetcher.plan_product_window(
        Product.HRES,
        basin_ids=basin_ids,
        reference_date=ref_dt,
        mode='coldstart',
    )
    assert end_dt == ref_dt
    assert (end_dt - start_dt).days == DEFAULT_COLDSTART_LOOKBACK_DAYS == 365
    assert start_dt == pd.Timestamp('2025-09-27')

    with pytest.raises(
        FileNotFoundError, match=r'Weights cache path does not exist'
    ):
        fetcher.fetch(
            us_basins_gdf,
            mode='hotstart',
            reference_date='2026-09-27',
            products=['HRES'],
            weights_cache=str(tmp_path / 'nonexistent_weights.npz'),
        )


def test_cli_arg_parser_and_main(
    tmp_path: Path,
    us_basins_geojson_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI kebab-case & snake_case parsing, execution, and exit 1."""
    out_dir = tmp_path / 'cli_out'

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            '--basins-path',
            str(us_basins_geojson_path),
            '--output-dir',
            str(out_dir),
            '--mode',
            'coldstart',
            '--reference-date',
            '2026-09-27',
            '--lookback-days',
            '2',
            '--products',
            'HRES',
        ]
    )
    assert args.mode == 'coldstart'
    assert args.reference_date == '2026-09-27'
    assert args.lookback_days == 2

    fs = FakeECMWFOpenDataFS(
        available_dates=['2026-09-25', '2026-09-26', '2026-09-27']
    )
    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.hres.HRESExtractor._get_open_data_fs',
        lambda _self: fs,
    )

    rc = realtime_main(
        [
            '--basins_path',
            str(us_basins_geojson_path),
            '--output_dir',
            str(out_dir),
            '--mode',
            'coldstart',
            '--reference_date',
            '2026-09-27',
            '--lookback_days',
            '2',
            '--products',
            'HRES',
        ]
    )
    assert rc == 0
    assert isinstance(rc, int)

    hres_store = MultiMetZarrWriter(out_dir).get_store_path(Product.HRES)
    with xr.open_zarr(hres_store) as ds_cli:
        assert len(ds_cli['date']) == 3
        assert pd.Timestamp(ds_cli['date'].to_numpy()[0]) == pd.Timestamp(
            '2026-09-25'
        )
        assert pd.Timestamp(ds_cli['date'].to_numpy()[-1]) == pd.Timestamp(
            '2026-09-27'
        )

    res = fetch_realtime_multimet(
        basins=us_basins_geojson_path,
        output_dir=tmp_path / 'api_out',
        mode='coldstart',
        reference_date='2026-09-27',
        lookback_days=2,
        products=['HRES'],
        hres_fs=fs,
    )
    assert 'HRES' in res
    summary = res.summary()
    assert summary['mode'] == 'coldstart'
    assert summary['reference_date'] == '2026-09-27'
    assert summary['start_date'] == '2026-09-25'
    assert summary['end_date'] == '2026-09-27'

    rc_bad_prod = realtime_main(
        [
            '--basins-path',
            str(us_basins_geojson_path),
            '--output-dir',
            str(out_dir),
            '--products',
            'NOT_A_PRODUCT',
            '--reference-date',
            '2026-09-27',
        ]
    )
    assert rc_bad_prod == 1
    assert 'Error:' in capsys.readouterr().err

    rc_bad_id = realtime_main(
        [
            '--basins-path',
            str(us_basins_geojson_path),
            '--output-dir',
            str(out_dir),
            '--products',
            'HRES',
            '--reference-date',
            '2026-09-27',
            '--id-column',
            'nonexistent_id_col',
        ]
    )
    assert rc_bad_id == 1
    assert 'Error:' in capsys.readouterr().err

    with pytest.raises(SystemExit) as bad_lb_exc:
        parser.parse_args(
            [
                '--basins-path',
                str(us_basins_geojson_path),
                '--output-dir',
                str(out_dir),
                '--lookback-days',
                '0',
            ]
        )
    assert bad_lb_exc.value.code == 2

    with pytest.raises(SystemExit) as bad_ff_exc:
        parser.parse_args(
            [
                '--basins-path',
                str(us_basins_geojson_path),
                '--output-dir',
                str(out_dir),
                '--full-forecast-days',
                '-1',
            ]
        )
    assert bad_ff_exc.value.code == 2


def test_hotstart_backfill_new_basins_uses_coldstart_lookback(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify newly added basins in hotstart receive 365-day spin-up."""
    out_dir = tmp_path / 'hotstart_backfill'
    existing_gdf = us_basins_gdf.iloc[:2]
    all_gdf = us_basins_gdf.iloc[:3]
    existing_ids = [str(b) for b in existing_gdf.index]
    new_id = str(all_gdf.index[2])

    writer = MultiMetZarrWriter(out_dir)
    seed_dates = pd.date_range('2026-09-20', '2026-09-25', freq='D')
    seed_ds = xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['basin', 'date'],
                np.full(
                    (len(existing_ids), len(seed_dates)), 2.0, dtype=np.float32
                ),
            ),
            'cpc_missing_fraction': (
                ['basin', 'date'],
                np.zeros(
                    (len(existing_ids), len(seed_dates)), dtype=np.float32
                ),
            ),
        },
        coords={'basin': existing_ids, 'date': seed_dates.to_numpy()},
    )
    writer.write_or_append(seed_ds, Product.CPC)

    fetcher = RealtimeForcingFetcher(out_dir)
    extract_calls: list[tuple[list[str], pd.Timestamp, pd.Timestamp]] = []

    def _fake_extract(
        prod_name: str,
        basins_gdf: gpd.GeoDataFrame,
        start_dt: pd.Timestamp,
        end_dt: pd.Timestamp,
        reference_dt: pd.Timestamp,
        **_kwargs: object,
    ) -> xr.Dataset:
        del prod_name, reference_dt
        b_ids = [str(b) for b in basins_gdf.index]
        extract_calls.append((b_ids, start_dt, end_dt))
        dates = pd.date_range(start_dt, end_dt, freq='D')
        return xr.Dataset(
            data_vars={
                'cpc_precipitation': (
                    ['basin', 'date'],
                    np.full((len(b_ids), len(dates)), 5.0, dtype=np.float32),
                ),
                'cpc_missing_fraction': (
                    ['basin', 'date'],
                    np.zeros((len(b_ids), len(dates)), dtype=np.float32),
                ),
            },
            coords={'basin': b_ids, 'date': dates.to_numpy()},
        )

    monkeypatch.setattr(fetcher, '_extract_product_dataset', _fake_extract)

    res = fetcher.fetch(
        basins=all_gdf,
        mode='hotstart',
        reference_date='2026-09-27',
        products=['CPC'],
    )

    assert len(extract_calls) == 2
    assert extract_calls[0] == (
        [new_id],
        pd.Timestamp('2025-09-27'),
        pd.Timestamp('2026-09-24'),
    )
    assert extract_calls[1] == (
        [str(b) for b in all_gdf.index],
        pd.Timestamp('2026-09-25'),
        pd.Timestamp('2026-09-27'),
    )
    assert res.product_windows['CPC'] == (
        pd.Timestamp('2025-09-27'),
        pd.Timestamp('2026-09-27'),
    )

    with xr.open_zarr(res['CPC']) as ds_out:
        assert len(ds_out['basin']) == 3
        assert pd.Timestamp(ds_out['date'].to_numpy()[0]) == pd.Timestamp(
            '2025-09-27'
        )
        assert pd.Timestamp(ds_out['date'].to_numpy()[-1]) == pd.Timestamp(
            '2026-09-27'
        )
        assert np.allclose(
            ds_out['cpc_precipitation'].sel(basin=new_id).to_numpy(), 5.0
        )
        assert np.allclose(
            ds_out['cpc_precipitation']
            .sel(basin=existing_ids[0], date=slice('2026-09-20', '2026-09-25'))
            .to_numpy(),
            2.0,
        )


def test_realtime_weights_cache_rejects_swapped_basins_and_still_backfills(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify B3: swapped weights are rejected and backfill still runs."""
    out_dir = tmp_path / 'weights_b3'
    existing_gdf = us_basins_gdf.iloc[:2]
    all_gdf = us_basins_gdf.iloc[:3]
    existing_ids = [str(b) for b in existing_gdf.index]
    new_id = str(all_gdf.index[2])

    # Build a valid CPC weight matrix for all_gdf, then swap its basin_ids!
    cpc_ext = CPCExtractor(source='psl', cache_dir=str(tmp_path / 'cpc_cache'))
    swapped_gdf = all_gdf.iloc[::-1]
    swapped_weights = ZonalWeightMatrix.from_geodataframe(
        swapped_gdf,
        cpc_ext.lats,
        cpc_ext.lons,
        cell_res_lat=0.5,
        cell_res_lon=0.5,
    )
    weights_path = tmp_path / 'swapped_weights.npz'
    swapped_weights.save(str(weights_path))

    # Validation helper must reject the swapped-order weight matrix.
    assert (
        RealtimeForcingFetcher._validate_weights_for_extractor(  # noqa: SLF001
            swapped_weights, all_gdf, cpc_ext, 'CPC'
        )
        is None
    )

    # Seed existing store for first 2 basins and verify passing weights_cache
    # STILL triggers 365-day backfill for new_id.
    writer = MultiMetZarrWriter(out_dir)
    seed_dates = pd.date_range('2026-09-20', '2026-09-25', freq='D')
    seed_ds = xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['basin', 'date'],
                np.full(
                    (len(existing_ids), len(seed_dates)), 2.0, dtype=np.float32
                ),
            ),
            'cpc_missing_fraction': (
                ['basin', 'date'],
                np.zeros(
                    (len(existing_ids), len(seed_dates)), dtype=np.float32
                ),
            ),
        },
        coords={'basin': existing_ids, 'date': seed_dates.to_numpy()},
    )
    writer.write_or_append(seed_ds, Product.CPC)

    fetcher = RealtimeForcingFetcher(out_dir)
    extract_calls: list[tuple[list[str], pd.Timestamp, pd.Timestamp]] = []

    def _fake_extract(
        prod_name: str,
        basins_gdf: gpd.GeoDataFrame,
        start_dt: pd.Timestamp,
        end_dt: pd.Timestamp,
        reference_dt: pd.Timestamp,
        **_kwargs: object,
    ) -> xr.Dataset:
        del prod_name, reference_dt
        b_ids = [str(b) for b in basins_gdf.index]
        extract_calls.append((b_ids, start_dt, end_dt))
        dates = pd.date_range(start_dt, end_dt, freq='D')
        return xr.Dataset(
            data_vars={
                'cpc_precipitation': (
                    ['basin', 'date'],
                    np.full((len(b_ids), len(dates)), 7.0, dtype=np.float32),
                ),
                'cpc_missing_fraction': (
                    ['basin', 'date'],
                    np.zeros((len(b_ids), len(dates)), dtype=np.float32),
                ),
            },
            coords={'basin': b_ids, 'date': dates.to_numpy()},
        )

    monkeypatch.setattr(fetcher, '_extract_product_dataset', _fake_extract)

    fetcher.fetch(
        basins=all_gdf,
        mode='hotstart',
        reference_date='2026-09-27',
        products=['CPC'],
        weights_cache=str(weights_path),
    )
    assert len(extract_calls) == 2
    assert extract_calls[0] == (
        [new_id],
        pd.Timestamp('2025-09-27'),
        pd.Timestamp('2026-09-24'),
    )


def test_tz_aware_reference_date_and_interior_gap_and_optional_band(
    tmp_path: Path,
) -> None:
    """Verify I5: tz-aware reference_date, interior NaN gap, optional band."""
    fetcher = RealtimeForcingFetcher(tmp_path / 'tz_test')
    tz_ref = pd.Timestamp('2026-09-27T06:00:00+02:00')
    resolved = fetcher.resolve_reference_date(tz_ref)
    assert resolved == pd.Timestamp('2026-09-27')
    assert resolved.tzinfo is None

    # Interior NaN gap within the 14-day tail window must back up before gap.
    writer_gap = MultiMetZarrWriter(tmp_path / 'interior_gap')
    dates = pd.date_range('2026-09-10', periods=16, freq='D')
    precip = np.full((2, 16), 3.0, dtype=np.float32)
    miss = np.zeros((2, 16), dtype=np.float32)
    # Interior gap on 2026-09-20 (index 10) while 2026-09-21..25 are valid.
    precip[1, 10] = np.nan
    miss[1, 10] = 1.0
    ds_gap = xr.Dataset(
        data_vars={
            'cpc_precipitation': (['basin', 'date'], precip),
            'cpc_missing_fraction': (['basin', 'date'], miss),
        },
        coords={'basin': ['b1', 'b2'], 'date': dates.to_numpy()},
    )
    writer_gap.write_or_append(ds_gap, Product.CPC)
    assert inspect_store_last_valid_date(
        writer_gap, Product.CPC, basin_ids=['b1', 'b2']
    ) == pd.Timestamp('2026-09-19')

    # Tail-window optional band test: cpc_num_stations populated ONLY in earlier
    # history (not in the 14-day tail) must not force full-history failure.
    writer_opt = MultiMetZarrWriter(tmp_path / 'optional_tail')
    precip_opt = np.full((1, 20), 4.0, dtype=np.float32)
    stations_opt = np.full((1, 20), np.nan, dtype=np.float32)
    stations_opt[0, :3] = 5.0
    miss_opt = np.zeros((1, 20), dtype=np.float32)
    dates_opt = pd.date_range('2026-01-01', periods=20, freq='D')
    ds_opt = xr.Dataset(
        data_vars={
            'cpc_precipitation': (['basin', 'date'], precip_opt),
            'cpc_num_stations': (['basin', 'date'], stations_opt),
            'cpc_missing_fraction': (['basin', 'date'], miss_opt),
        },
        coords={'basin': ['b1'], 'date': dates_opt.to_numpy()},
    )
    writer_opt.write_or_append(ds_opt, Product.CPC)
    assert inspect_store_last_valid_date(
        writer_opt, Product.CPC, basin_ids=['b1']
    ) == pd.Timestamp('2026-01-20')


def test_inspect_store_last_valid_date_ignores_permanently_masked_basin(
    tmp_path: Path,
) -> None:
    """Verify permanently masked basins do not trigger infinite re-downloads."""
    writer = MultiMetZarrWriter(tmp_path / 'masked_basin_store')
    dates = pd.date_range('2026-01-01', periods=20, freq='D')

    precip = np.full((2, 20), np.nan, dtype=np.float32)
    precip[0, :19] = 4.0
    miss = np.ones((2, 20), dtype=np.float32)
    miss[0, :19] = 0.0
    ds = xr.Dataset(
        data_vars={
            'cpc_precipitation': (['basin', 'date'], precip),
            'cpc_missing_fraction': (['basin', 'date'], miss),
        },
        coords={
            'basin': ['basin_valid', 'basin_ocean'],
            'date': dates.to_numpy(),
        },
    )
    writer.write_or_append(ds, Product.CPC)

    last_dt = inspect_store_last_valid_date(
        writer, Product.CPC, basin_ids=['basin_valid', 'basin_ocean']
    )
    assert last_dt == pd.Timestamp('2026-01-19')

    # A basin with valid earlier history (days 0..4) that became NaN in the
    # 14-day tail is NOT permanently masked and must back up to day 4.
    writer_gap = MultiMetZarrWriter(tmp_path / 'temporary_gap_store')
    precip_gap = np.full((2, 20), np.nan, dtype=np.float32)
    precip_gap[0, :] = 4.0
    precip_gap[1, :5] = 3.0
    miss_gap = np.ones((2, 20), dtype=np.float32)
    miss_gap[0, :] = 0.0
    miss_gap[1, :5] = 0.0
    ds_gap = xr.Dataset(
        data_vars={
            'cpc_precipitation': (['basin', 'date'], precip_gap),
            'cpc_missing_fraction': (['basin', 'date'], miss_gap),
        },
        coords={
            'basin': ['basin_ok', 'basin_gap'],
            'date': dates.to_numpy(),
        },
    )
    writer_gap.write_or_append(ds_gap, Product.CPC)
    assert inspect_store_last_valid_date(
        writer_gap, Product.CPC, basin_ids=['basin_ok', 'basin_gap']
    ) == pd.Timestamp('2026-01-05')

    # An unpopulated newly appended basin (missing_fraction all-NaN from an
    # interrupted run) must NOT be misclassified as permanently masked.
    writer_unpop = MultiMetZarrWriter(tmp_path / 'unpopulated_basin_store')
    precip_unpop = np.full((2, 20), np.nan, dtype=np.float32)
    precip_unpop[0, :] = 4.0
    miss_unpop = np.full((2, 20), np.nan, dtype=np.float32)
    miss_unpop[0, :] = 0.0
    ds_unpop = xr.Dataset(
        data_vars={
            'cpc_precipitation': (['basin', 'date'], precip_unpop),
            'cpc_missing_fraction': (['basin', 'date'], miss_unpop),
        },
        coords={
            'basin': ['basin_ok', 'basin_unpopulated'],
            'date': dates.to_numpy(),
        },
    )
    writer_unpop.write_or_append(ds_unpop, Product.CPC)
    assert (
        inspect_store_last_valid_date(
            writer_unpop,
            Product.CPC,
            basin_ids=['basin_ok', 'basin_unpopulated'],
        )
        is None
    )


def test_backfill_new_basins_does_not_truncate_long_existing_catchup(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
) -> None:
    """I8: _backfill_new_basins preserves existing catch-up > 365 days."""
    out_dir = tmp_path / 'long_catchup'
    existing_gdf = us_basins_gdf.iloc[:2]
    all_gdf = us_basins_gdf.iloc[:3]
    existing_ids = [str(b) for b in existing_gdf.index]

    writer = MultiMetZarrWriter(out_dir)
    # Existing basins stopped 400 days before reference_date (2026-09-27).
    old_dates = pd.date_range('2025-08-20', '2025-08-23', freq='D')
    seed_ds = xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['basin', 'date'],
                np.full(
                    (len(existing_ids), len(old_dates)), 2.0, dtype=np.float32
                ),
            ),
            'cpc_missing_fraction': (
                ['basin', 'date'],
                np.zeros((len(existing_ids), len(old_dates)), dtype=np.float32),
            ),
        },
        coords={'basin': existing_ids, 'date': old_dates.to_numpy()},
    )
    writer.write_or_append(seed_ds, Product.CPC)

    fetcher = RealtimeForcingFetcher(out_dir)
    ref_dt = pd.Timestamp('2026-09-27')
    active_start, window_start = fetcher._backfill_new_basins(  # noqa: SLF001
        prod_name='CPC',
        prod_enum=Product.CPC,
        basins_gdf=all_gdf,
        basin_ids=[str(b) for b in all_gdf.index],
        start_dt=pd.Timestamp('2026-09-20'),
        ref_dt=ref_dt,
        mode='hotstart',
        lookback_days=None,
        state_dt=None,
        spinup_only_lead_1d=True,
        full_forecast_days=2,
    )
    assert active_start == pd.Timestamp('2025-08-23')
    assert window_start == pd.Timestamp('2025-08-23')


def test_realtime_fetch_overwrite_replaces_larger_store(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fetch(..., overwrite=True) replaces a larger store cleanly."""
    out_dir = tmp_path / 'overwrite_store'
    big_gdf = us_basins_gdf.iloc[:3]
    small_gdf = us_basins_gdf.iloc[:1]
    big_ids = [str(b) for b in big_gdf.index]
    small_ids = [str(b) for b in small_gdf.index]

    writer = MultiMetZarrWriter(out_dir)
    big_dates = pd.date_range('2026-01-01', '2026-01-05', freq='D')
    seed_ds = xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['basin', 'date'],
                np.full((len(big_ids), len(big_dates)), 5.0, dtype=np.float32),
            ),
            'cpc_missing_fraction': (
                ['basin', 'date'],
                np.zeros((len(big_ids), len(big_dates)), dtype=np.float32),
            ),
        },
        coords={'basin': big_ids, 'date': big_dates.to_numpy()},
    )
    writer.write_or_append(seed_ds, Product.CPC)

    fetcher = RealtimeForcingFetcher(out_dir)
    captured_dates: list[pd.DatetimeIndex] = []

    def _fake_extract(
        _prod_name: str,
        *,
        basins_gdf: gpd.GeoDataFrame,
        start_dt: pd.Timestamp,
        end_dt: pd.Timestamp,
        **_kw: object,
    ) -> xr.Dataset:
        dates = pd.date_range(start_dt, end_dt, freq='D')
        captured_dates.append(dates)
        b_ids = [str(b) for b in basins_gdf.index]
        return xr.Dataset(
            data_vars={
                'cpc_precipitation': (
                    ['basin', 'date'],
                    np.full((len(b_ids), len(dates)), 99.0, dtype=np.float32),
                ),
                'cpc_missing_fraction': (
                    ['basin', 'date'],
                    np.zeros((len(b_ids), len(dates)), dtype=np.float32),
                ),
            },
            coords={'basin': b_ids, 'date': dates.to_numpy()},
        )

    monkeypatch.setattr(fetcher, '_extract_product_dataset', _fake_extract)
    result = fetcher.fetch(
        small_gdf,
        products=['CPC'],
        mode='coldstart',
        reference_date='2026-01-04',
        lookback_days=2,
        overwrite=True,
    )

    assert len(captured_dates) == 1
    assert len(captured_dates[0]) < len(big_dates)
    with xr.open_zarr(result.stores['CPC']) as ds_out:
        assert list(ds_out['basin'].to_numpy()) == small_ids
        assert list(pd.DatetimeIndex(ds_out['date'].to_numpy())) == list(
            captured_dates[0]
        )
        np.testing.assert_allclose(ds_out['cpc_precipitation'].to_numpy(), 99.0)


def test_realtime_fetcher_closes_only_owned_dynamical_loaders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify close() closes created loaders and preserves caller-owned ones."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        realtime as rt_mod,
    )

    closed: list[str] = []

    class _FakeLoader:
        def __init__(self, dataset_id: str) -> None:
            self.dataset_id = dataset_id

        def close(self) -> None:
            closed.append(self.dataset_id)

    external = _FakeLoader('caller-owned')
    monkeypatch.setattr(rt_mod, 'DynamicalDataLoader', _FakeLoader)
    with RealtimeForcingFetcher(
        tmp_path / 'owned_loaders',
        dynamical_loaders={'GFS': external},  # type: ignore[dict-item]
    ) as fetcher:
        assert fetcher._get_dynamical_loader('GFS', 'unused') is external  # noqa: SLF001
        owned = fetcher._get_dynamical_loader('AIFS', 'aifs-ds')  # noqa: SLF001
        assert owned.dataset_id == 'aifs-ds'

    assert closed == ['aifs-ds']
