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

"""Unit tests for the MultiMet extractors in local serial execution."""

from __future__ import annotations

import gzip
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Self
from unittest import mock

import geopandas as gpd
import h5py
import netCDF4
import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

from openhydronet.multimet.timeseries_extractors._common import (
    DEFAULT_BBOX_BUFFER_DEGREES,
    align_or_build_weights,
    weights_match_extractor,
)
from openhydronet.multimet.timeseries_extractors.cpc import (
    MAX_CPC_DECOMPRESSED_BYTES,
    CPCExtractor,
)
from openhydronet.multimet.timeseries_extractors.dask_runner import (
    _build_parser as build_dask_parser,
)
from openhydronet.multimet.timeseries_extractors.era5_land import (
    ERA5LandExtractor,
)
from openhydronet.multimet.timeseries_extractors.imerg import (
    IMERGExtractor,
    download_daily_imerg,
    resolve_date_to_imerg_files,
)
from openhydronet.multimet.timeseries_extractors.realtime import (
    build_arg_parser as build_realtime_parser,
)
from openhydronet.multimet.timeseries_extractors.runner import (
    _build_parser as build_serial_parser,
)
from openhydronet.multimet.timeseries_extractors.runner import (
    extract_multimet_serial,
)
from openhydronet.multimet.utils.climate import calculate_fao_pm_pet
from openhydronet.multimet.utils.earthdata import EXPECTED_HHR_START_TOKENS
from openhydronet.multimet.utils.spatial import slice_coordinates_by_bounds
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import TracebackType

pytestmark = pytest.mark.unit


def _write_cpc_psl_file(
    nc_path: Path,
    dates: list[str],
    fill_per_day: list[float | None],
) -> None:
    """Write a synthetic NOAA PSL ``precip.{year}.nc`` file."""
    lats = np.arange(89.75, -90.0, -0.5, dtype=np.float32)
    lons = np.arange(0.25, 360.0, 0.5, dtype=np.float32)
    fill_val = np.float32(9.96921e36)

    with netCDF4.Dataset(nc_path, 'w') as ds:
        ds.createDimension('time', len(dates))
        ds.createDimension('lat', len(lats))
        ds.createDimension('lon', len(lons))
        t_var = ds.createVariable('time', 'f8', ('time',))
        t_var.units = 'hours since 1900-01-01 00:00:00'
        t_var.calendar = 'standard'
        t_var[:] = netCDF4.date2num(
            [pd.Timestamp(d).to_pydatetime() for d in dates],
            units=t_var.units,
            calendar=t_var.calendar,
        )
        lat_var = ds.createVariable('lat', 'f4', ('lat',))
        lat_var[:] = lats
        lon_var = ds.createVariable('lon', 'f4', ('lon',))
        lon_var[:] = lons
        p_var = ds.createVariable(
            'precip', 'f4', ('time', 'lat', 'lon'), fill_value=fill_val
        )
        arr = np.full(
            (len(dates), len(lats), len(lons)), fill_val, dtype=np.float32
        )
        for idx, val in enumerate(fill_per_day):
            if val is not None:
                arr[idx, :, :] = np.float32(val)
        p_var[:] = arr


def test_fao_pm_pet_ndarray() -> None:
    """Test FAO-56 Penman-Monteith PET formula on numpy arrays."""
    t2m_c = np.array([20.0, 30.0], dtype=np.float32)
    d2m_c = np.array([15.0, 20.0], dtype=np.float32)
    sp_kpa = np.array([101.325, 101.325], dtype=np.float32)
    ssr_jm2 = np.array([1.5e7, 2.0e7], dtype=np.float32)
    str_jm2 = np.array([-4.0e6, -5.0e6], dtype=np.float32)
    u10 = np.array([2.0, 3.0], dtype=np.float32)
    v10 = np.array([1.0, 2.0], dtype=np.float32)

    pet = calculate_fao_pm_pet(
        surface_pressure_kpa=sp_kpa,
        temperature_2m_c=t2m_c,
        dewpoint_temperature_2m_c=d2m_c,
        u_component_of_wind_10m=u10,
        v_component_of_wind_10m=v10,
        surface_net_solar_radiation_mean=ssr_jm2,
        surface_net_thermal_radiation_mean=str_jm2,
        radiation_units='J/m^2/day',
    )
    assert isinstance(pet, np.ndarray)
    assert pet.shape == (2,)
    assert np.all(pet > 0.0)
    assert pet[1] > pet[0]


def test_cpc_extractor_binary_parsing(tmp_path: Path) -> None:
    """Test CPCExtractor binary reading, scaling, and gauge count parsing."""
    shape = (360, 720)
    precip_data = np.full(shape, 150.0, dtype='<f4')  # 15.0 mm/day
    num_stations = np.full(shape, 7.0, dtype='<f4')  # 7 rain gauges per cell
    binary_content = precip_data.tobytes() + num_stations.tobytes()

    cpc_file = tmp_path / 'PRCP_CU_GAUGE_V1.0GLB_0.50deg.lnx.20200101'
    cpc_file.write_bytes(binary_content)

    precip_grid, stations_grid = CPCExtractor.parse_cpc_file_fields(
        str(cpc_file)
    )
    assert precip_grid.shape == (360, 720)
    assert stations_grid.shape == (360, 720)
    assert np.isclose(np.nanmean(precip_grid), 15.0, atol=1e-3)
    assert np.isclose(np.nanmean(stations_grid), 7.0, atol=1e-3)


def test_unknown_source_mode_raises_value_error() -> None:
    """Verify unknown source strings always raise ValueError."""
    with pytest.raises(ValueError, match='Invalid source'):
        CPCExtractor(source='nonexistent_source')

    with pytest.raises(ValueError, match='Invalid source'):
        IMERGExtractor(source='nonexistent_source')


def test_era5_land_grid_resolution_by_source() -> None:
    """Verify ERA5-Land enforces archive-only source on a 0.1 deg grid."""
    for forbidden_src in ('wb2', 'grib', 'public', 'local', 'upstream'):
        with pytest.raises(ValueError, match='Invalid source'):
            ERA5LandExtractor(source=forbidden_src)

    ext = ERA5LandExtractor(
        source='archive', data_dir='gs://bucket/era5_land.zarr'
    )
    assert ext.source == 'archive'
    assert ext.lats.shape == (1801,)
    assert ext.lons.shape == (3600,)
    assert np.isclose(abs(ext.lats[1] - ext.lats[0]), 0.1)
    assert np.isclose(abs(ext.lons[1] - ext.lons[0]), 0.1)

    ext_no_uri = ERA5LandExtractor()
    with pytest.raises(ValueError, match='explicit gridded archive'):
        ext_no_uri.extract_for_basins(
            basins_gdf=None,  # type: ignore[arg-type]
            start_date='2020-01-01',
            end_date='2020-01-02',
        )


def test_imerg_daily_extraction(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """Test IMERG extractor on synthetic daily NetCDF-4 file."""
    basin_ids = list(us_basins_gdf.index)
    with IMERGExtractor() as extractor:
        ds_mock = xr.Dataset(
            data_vars={
                'precipitation': (
                    ['lat', 'lon'],
                    np.full((1800, 3600), 8.5, dtype=np.float32),
                )
            },
            coords={
                'lat': extractor.lats,
                'lon': extractor.lons,
            },
        )
        nc_path = (
            tmp_path
            / '3B-DAY-E.MS.MRG.3IMERG.20200101-S000000-E235959.V07B.nc4'
        )
        ds_mock.to_netcdf(nc_path)

        res = extractor.extract_day_from_nc4(str(nc_path), us_basins_gdf)
        assert 'imerg_precipitation' in res
        vals = res['imerg_precipitation']
        assert len(vals) == len(basin_ids)
        assert np.allclose(vals, 8.5, atol=1e-3)


def test_imerg_extract_day_cleans_cache(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test extract_day deletes a newly downloaded cached NetCDF file."""
    cache_dir = tmp_path / 'cache'
    cache_dir.mkdir()
    monkeypatch.setenv('MULTIMET_IMERG_CACHE', str(cache_dir))

    with IMERGExtractor() as extractor:
        ds_mock = xr.Dataset(
            data_vars={
                'precipitation': (
                    ['lat', 'lon'],
                    np.full((1800, 3600), 5.0, dtype=np.float32),
                )
            },
            coords={
                'lat': extractor.lats,
                'lon': extractor.lons,
            },
        )
        nc_path = (
            cache_dir
            / '3B-DAY-E.MS.MRG.3IMERG.20200101-S000000-E235959.V07B.nc4'
        )

        def _fake_download_to_cache(dt: object) -> str:
            del dt
            ds_mock.to_netcdf(nc_path)
            return str(nc_path)

        monkeypatch.setattr(
            extractor, 'get_daily_file', _fake_download_to_cache
        )

        res = extractor.extract_day('2020-01-01', us_basins_gdf)
        assert 'imerg_precipitation' in res
        assert not nc_path.exists()


def test_imerg_extract_day_preserves_preexisting_and_prefix_sibling_files(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify extract_day preserves preexisting & prefix-sibling files."""
    cache_dir = tmp_path / 'cache'
    sibling_dir = tmp_path / 'cache_other'
    cache_dir.mkdir()
    sibling_dir.mkdir()
    monkeypatch.setenv('MULTIMET_IMERG_CACHE', str(cache_dir))

    with IMERGExtractor() as extractor:
        ds_mock = xr.Dataset(
            data_vars={
                'precipitation': (
                    ['lat', 'lon'],
                    np.full((1800, 3600), 5.0, dtype=np.float32),
                )
            },
            coords={
                'lat': extractor.lats,
                'lon': extractor.lons,
            },
        )

        preexisting = (
            cache_dir
            / '3B-DAY-E.MS.MRG.3IMERG.20200101-S000000-E235959.V07B.nc4'
        )
        ds_mock.to_netcdf(preexisting)
        monkeypatch.setattr(
            extractor, 'get_daily_file', lambda _dt: str(preexisting)
        )
        extractor.extract_day('2020-01-01', us_basins_gdf)
        assert preexisting.exists()

        sibling_file = (
            sibling_dir
            / '3B-DAY-E.MS.MRG.3IMERG.20200102-S000000-E235959.V07B.nc4'
        )

        def _fake_sibling(dt: object) -> str:
            del dt
            ds_mock.to_netcdf(sibling_file)
            return str(sibling_file)

        monkeypatch.setattr(extractor, 'get_daily_file', _fake_sibling)
        extractor.extract_day('2020-01-02', us_basins_gdf)
        assert sibling_file.exists()


def test_serial_runner_end_to_end(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    us_basins_geojson_path: Path,
) -> None:
    """Test extract_multimet_serial on synthetic data."""
    out_dir = tmp_path / 'multimet_serial_out'

    dates = pd.date_range('2020-01-01', periods=2, freq='D')
    basin_ids = list(us_basins_gdf.index)
    mock_cpc_ds = xr.Dataset(
        data_vars={
            'cpc_precipitation': (
                ['basin', 'date'],
                np.full((len(basin_ids), len(dates)), 7.0, dtype=np.float32),
            ),
        },
        coords={'basin': basin_ids, 'date': dates.to_numpy()},
    )

    with mock.patch.object(
        CPCExtractor, 'extract_for_basins', return_value=mock_cpc_ds
    ):
        stores = extract_multimet_serial(
            basins=us_basins_geojson_path,
            output_dir=out_dir,
            products=['CPC'],
            start_date='2020-01-01',
            end_date='2020-01-02',
            source='public',
        )
        assert 'CPC' in stores
        store_path = stores['CPC']
        assert Path(store_path).exists()

        with xr.open_zarr(store_path) as ds_read:
            assert 'cpc_precipitation' in ds_read.data_vars
            assert len(ds_read['date']) == 2
            assert len(ds_read['basin']) == len(basin_ids)
            assert np.allclose(ds_read['cpc_precipitation'].to_numpy(), 7.0)


def test_imerg_download_retry_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify download_daily_imerg retries on transient 503 errors."""
    dest_file = str(tmp_path / 'test_imerg.nc4')
    call_count = 0

    class MockResponse:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            self.reason = 'Service Unavailable'

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
        ) -> None:
            del exc_type, exc_val, exc_tb

        def raise_for_status(self) -> None:
            pass

        def iter_content(self, chunk_size: int = 8192) -> Iterator[bytes]:
            del chunk_size
            yield b'\x89HDF' + b'dummy netcdf content' * 100

    class MockSession:
        def get(self, url: str, **kwargs: object) -> MockResponse:
            del url, kwargs
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return MockResponse(503)
            return MockResponse(200)

    monkeypatch.setattr('time.sleep', lambda _s: None)
    download_daily_imerg(
        'https://fake.url/test.nc4',
        dest_file,
        session=MockSession(),  # type: ignore[arg-type]
    )
    assert call_count == 2
    assert Path(dest_file).exists()


def test_cpc_psl_masked_array_positive_fill_value_does_not_leak(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify netCDF4 MaskedArray positive _FillValue never leaks."""

    def _forbid_download(*args: object, **kwargs: object) -> str:
        del args, kwargs
        raise AssertionError('CPC masked test must read local cache only')

    monkeypatch.setattr(
        'openhydronet.multimet.utils.cpc.download_http_file', _forbid_download
    )

    cache_dir = tmp_path / 'cpc_masked'
    cache_dir.mkdir()
    _write_cpc_psl_file(
        cache_dir / 'precip.2020.nc',
        ['2020-01-01', '2020-01-02', '2020-01-03'],
        [12.0, None, 12.0],
    )

    ext = CPCExtractor(source='psl', cache_dir=str(cache_dir))
    out = ext.extract_for_basins(
        us_basins_gdf, start_date='2020-01-01', end_date='2020-01-03'
    )
    np.testing.assert_allclose(
        out['cpc_precipitation'].to_numpy()[:, 0], 12.0, atol=1e-3
    )
    assert np.all(np.isnan(out['cpc_precipitation'].to_numpy()[:, 1]))
    np.testing.assert_allclose(
        out['cpc_precipitation'].to_numpy()[:, 2], 12.0, atol=1e-3
    )
    np.testing.assert_allclose(
        out['cpc_missing_fraction'].to_numpy()[:, 0], 0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        out['cpc_missing_fraction'].to_numpy()[:, 1], 1.0, atol=1e-6
    )
    np.testing.assert_allclose(
        out['cpc_missing_fraction'].to_numpy()[:, 2], 0.0, atol=1e-6
    )


def test_cpc_psl_new_year_rollover_404_and_cached_503_fallback(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify New Year rollover 404 returns NaN and transient 503 uses cache."""
    cache_dir = tmp_path / 'cpc_rollover'
    cache_dir.mkdir()

    # 1. New Year rollover 404 within 7-day window -> leaves rollover days NaN.
    _write_cpc_psl_file(cache_dir / 'precip.2026.nc', ['2026-12-31'], [9.0])
    fake_now = pd.Timestamp('2027-01-03T12:00:00Z')
    monkeypatch.setattr(
        pd.Timestamp, 'now', classmethod(lambda _cls, _tz=None: fake_now)
    )

    def _fake_ensure_rollover(
        year: int,
        cache_dir: str | Path,
        url_template: str = '',
        *,
        required_end_date: object = None,
    ) -> str:
        del url_template, required_end_date
        if year == 2027:
            raise FileNotFoundError(
                'NOAA PSL CPC NetCDF for year 2027 not published (HTTP 404)'
            )
        return str(Path(cache_dir) / f'precip.{year}.nc')

    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.cpc.ensure_psl_cpc_netcdf',
        _fake_ensure_rollover,
    )
    ext = CPCExtractor(source='psl', cache_dir=str(cache_dir))
    ds_rollover = ext.extract_for_basins(
        us_basins_gdf, start_date='2026-12-31', end_date='2027-01-02'
    )
    np.testing.assert_allclose(
        ds_rollover['cpc_precipitation'].to_numpy()[:, 0], 9.0, atol=1e-3
    )
    assert np.all(np.isnan(ds_rollover['cpc_precipitation'].to_numpy()[:, 1:]))
    np.testing.assert_allclose(
        ds_rollover['cpc_missing_fraction'].to_numpy()[:, 1:], 1.0
    )

    # Historical 404 outside rollover window must still raise FileNotFoundError.
    def _fake_ensure_hist_404(*args: object, **kwargs: object) -> str:
        del args, kwargs
        raise FileNotFoundError('HTTP 404')

    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.cpc.ensure_psl_cpc_netcdf',
        _fake_ensure_hist_404,
    )
    with pytest.raises(FileNotFoundError):
        ext.extract_for_basins(
            us_basins_gdf, start_date='2020-01-01', end_date='2020-01-01'
        )

    # 2. Transient HTTP 503 with usable cached file falls back to cache.
    _write_cpc_psl_file(cache_dir / 'precip.2025.nc', ['2025-06-01'], [4.5])
    resp_503 = requests.Response()
    resp_503.status_code = 503

    def _fake_ensure_503(*args: object, **kwargs: object) -> str:
        del args, kwargs
        raise requests.HTTPError('503 Service Unavailable', response=resp_503)

    monkeypatch.setattr(
        'openhydronet.multimet.timeseries_extractors.cpc.ensure_psl_cpc_netcdf',
        _fake_ensure_503,
    )
    ds_fallback = ext.extract_for_basins(
        us_basins_gdf, start_date='2025-06-01', end_date='2025-06-02'
    )
    np.testing.assert_allclose(
        ds_fallback['cpc_precipitation'].to_numpy()[:, 0], 4.5, atol=1e-3
    )
    assert np.all(np.isnan(ds_fallback['cpc_precipitation'].to_numpy()[:, 1]))
    np.testing.assert_allclose(
        ds_fallback['cpc_missing_fraction'].to_numpy()[:, 1], 1.0
    )


def test_cpc_and_imerg_normalize_tz_aware_and_non_midnight_dates(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify tz-aware and non-midnight timestamps work in CPC & IMERG."""
    cache_dir = tmp_path / 'cpc_tz'
    cache_dir.mkdir()
    _write_cpc_psl_file(
        cache_dir / 'precip.2020.nc',
        ['2020-01-01', '2020-01-02'],
        [6.5, 8.0],
    )
    monkeypatch.setattr(
        'openhydronet.multimet.utils.cpc.download_http_file',
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError('no net')),
    )
    cpc_ext = CPCExtractor(source='psl', cache_dir=str(cache_dir))
    ds_cpc = cpc_ext.extract_for_basins(
        us_basins_gdf,
        start_date=pd.Timestamp('2020-01-01T15:30:00Z'),
        end_date=pd.Timestamp('2020-01-02T23:59:59+00:00'),
    )
    np.testing.assert_allclose(
        ds_cpc['cpc_precipitation'].to_numpy()[:, 0], 6.5, atol=1e-3
    )
    np.testing.assert_allclose(
        ds_cpc['cpc_precipitation'].to_numpy()[:, 1], 8.0, atol=1e-3
    )

    # Pre-cropped ZonalWeightMatrix with extract_day_from_psl + tz-aware dt
    sub_lats, sub_lons, _, _ = slice_coordinates_by_bounds(
        cpc_ext.lats, cpc_ext.lons, bounds=us_basins_gdf, buffer_degrees=0.5
    )
    cropped_matrix = ZonalWeightMatrix.from_geodataframe(
        us_basins_gdf, sub_lats, sub_lons, cell_res_lat=0.5, cell_res_lon=0.5
    )
    day_res = cpc_ext.extract_day_from_psl(
        pd.Timestamp('2020-01-01T18:45:00Z'), cropped_matrix
    )
    np.testing.assert_allclose(day_res['cpc_precipitation'], 6.5, atol=1e-3)

    # IMERG with tz-aware timestamps must not raise TypeError on lag_cutoff_dt
    with IMERGExtractor(source='gesdisc') as imerg_ext:
        nc_path = tmp_path / 'imerg_tz.nc4'
        xr.Dataset(
            data_vars={
                'precipitation': (
                    ['lat', 'lon'],
                    np.full((1800, 3600), 3.25, dtype=np.float32),
                )
            },
            coords={'lat': imerg_ext.lats, 'lon': imerg_ext.lons},
        ).to_netcdf(nc_path)
        monkeypatch.setattr(
            imerg_ext, 'get_daily_file', lambda _dt: str(nc_path)
        )
        ds_imerg = imerg_ext.extract_for_basins(
            us_basins_gdf,
            start_date=pd.Timestamp('2020-01-01T06:00:00Z'),
            end_date=pd.Timestamp('2020-01-02T18:00:00+00:00'),
        )
        np.testing.assert_allclose(
            ds_imerg['imerg_precipitation'].to_numpy(), 3.25, atol=1e-3
        )


def test_imerg_version_cutover_and_missing_file_lag_handling(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify V07B/V07C cutover, override, and 7-day lag missing handling."""
    with IMERGExtractor(source='gesdisc') as ext:
        assert ext._resolve_imerg_version_for_date('20260303') == 'V07B'  # noqa: SLF001
        assert ext._resolve_imerg_version_for_date('20260304') == 'V07C'  # noqa: SLF001
        assert ext._resolve_imerg_version_for_date('20260501') == 'V07C'  # noqa: SLF001

        # Within 7-day publication lag: missing file -> NaN & missing_frac=1.0
        today_utc = pd.Timestamp.now('UTC').tz_localize(None).floor('D')
        recent_str = (today_utc - pd.Timedelta(days=1)).strftime('%Y-%m-%d')

        def _raise_missing(_dt: object) -> str:
            raise FileNotFoundError('not published')

        monkeypatch.setattr(ext, 'get_daily_file', _raise_missing)
        ds_recent = ext.extract_for_basins(
            us_basins_gdf, start_date=recent_str, end_date=recent_str
        )
        assert np.all(np.isnan(ds_recent['imerg_precipitation'].to_numpy()))
        np.testing.assert_allclose(
            ds_recent['imerg_missing_fraction'].to_numpy(), 1.0
        )

        # Corrupt (non-HDF5/NetCDF) file in cache is ignored by local lookup
        bad_cache = tmp_path / 'bad_cache'
        bad_cache.mkdir()
        monkeypatch.setenv('MULTIMET_IMERG_CACHE', str(bad_cache))
        corrupt = (
            bad_cache
            / '3B-DAY-E.MS.MRG.3IMERG.20200105-S000000-E235959.V07B.nc4'
        )
        corrupt.write_bytes(b'<html>login page</html>' * 100)
        assert ext._find_local_daily_file('2020-01-05') is None  # noqa: SLF001

    with IMERGExtractor(source='gesdisc', imerg_version='V07D') as ext_override:
        assert (
            ext_override._resolve_imerg_version_for_date('20200101') == 'V07D'  # noqa: SLF001
        )

    # resolve_date_to_imerg_files includes .h5 and enforces exact date token
    month_dir = tmp_path / '202401'
    month_dir.mkdir()
    good_h5 = month_dir / '3B-HHR-E.MS.MRG.3IMERG.20240101-S000000.V07B.h5'
    good_h5.write_bytes(b'x')
    bad_tok = month_dir / '3B-HHR-E.MS.MRG.3IMERG.202401012-S000000.V07B.h5'
    bad_tok.write_bytes(b'x')
    resolved = resolve_date_to_imerg_files(str(tmp_path), '2024-01-01')
    assert resolved == [str(good_h5)]


def test_cpc_parse_gzip_bomb_rejected(tmp_path: Path) -> None:
    """Verify CPCExtractor.parse_cpc_file_fields caps decompressed gzip."""
    gz_path = tmp_path / 'oversized.gz'
    with gzip.open(gz_path, 'wb') as gz_f:
        gz_f.write(b'\x00' * (MAX_CPC_DECOMPRESSED_BYTES + 4096))

    with pytest.raises(ValueError, match='exceeds maximum allowed size'):
        CPCExtractor.parse_cpc_file_fields(str(gz_path))


def test_cpc_private_cache_dir_and_custom_data_dir_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CPC default cache is 0o700 under XDG_CACHE_HOME."""
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'xdg'))
    ext = CPCExtractor(
        source='psl',
        data_dir='https://mirror.example.org/cpc/precip.{year}.nc',
    )
    assert ext.cache_dir == str(tmp_path / 'xdg' / 'openhydronet' / 'cpc')
    mode = stat.S_IMODE(Path(ext.cache_dir).stat().st_mode)
    assert mode == 0o700
    assert (
        ext._psl_url_template()  # noqa: SLF001
        == 'https://mirror.example.org/cpc/precip.{year}.nc'
    )


def test_imerg_rejects_http_url_and_anchors_lag_cutoff_to_utc_today(
    us_basins_gdf: gpd.GeoDataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify IMERG enforces https:// and anchors lag cutoff to UTC today."""
    with pytest.raises(ValueError, match="use 'https://'"):
        IMERGExtractor(
            source='gesdisc',
            data_dir='http://insecure.example.org/imerg/',
        )

    with IMERGExtractor(source='gesdisc') as ext:

        def _raise_missing(_dt: object) -> str:
            raise FileNotFoundError('not published')

        monkeypatch.setattr(ext, 'get_daily_file', _raise_missing)
        with pytest.raises(FileNotFoundError, match='Missing IMERG daily'):
            ext.extract_for_basins(
                us_basins_gdf, start_date='2020-01-01', end_date='2020-01-01'
            )


def test_imerg_h5_validates_48_distinct_half_hours_and_caches_weights(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 48 distinct half-hour validation and single weight build."""
    with IMERGExtractor(source='gesdisc') as ext:
        basin_ids = list(us_basins_gdf.index)
        weights_dict = {
            b_id: ext.zonal_calc.compute_weights(
                b_id, us_basins_gdf.loc[b_id].geometry
            )
            for b_id in basin_ids
        }

        dup_files = [
            str(
                tmp_path
                / f'3B-HHR-E.MS.MRG.3IMERG.20240101-S000000.{i:04d}.V07B.RT-H5'
            )
            for i in range(48)
        ]
        res_dup = ext.extract_day_from_imerg_files(
            dup_files, basin_ids, weights_dict
        )
        assert np.all(np.isnan(res_dup['imerg_precipitation']))
        np.testing.assert_allclose(res_dup['imerg_missing_fraction'], 1.0)

        valid_files = []
        for idx, token in enumerate(sorted(EXPECTED_HHR_START_TOKENS)):
            fname = (
                f'3B-HHR-E.MS.MRG.3IMERG.20240101-S{token}.{idx:04d}.V07B.RT-H5'
            )
            fpath = tmp_path / fname
            with h5py.File(fpath, 'w') as h5:
                grp = h5.create_group('Grid')
                grp.create_dataset(
                    'precipitation',
                    data=np.full((3600, 1800), 1.0, dtype=np.float32),
                )
            valid_files.append(str(fpath))
        res_h5 = ext.extract_day_from_imerg_files(
            valid_files, basin_ids, weights_dict
        )
        np.testing.assert_allclose(
            res_h5['imerg_precipitation'], 24.0, atol=1e-3
        )

        build_count = 0
        orig_from_gdf = ZonalWeightMatrix.from_geodataframe

        def _counting_from_gdf(
            *args: object, **kwargs: object
        ) -> ZonalWeightMatrix:
            nonlocal build_count
            build_count += 1
            return orig_from_gdf(*args, **kwargs)

        monkeypatch.setattr(
            ZonalWeightMatrix, 'from_geodataframe', _counting_from_gdf
        )
        nc_path = tmp_path / 'daily.nc4'
        xr.Dataset(
            data_vars={
                'precipitation': (
                    ['lat', 'lon'],
                    np.full((1800, 3600), 6.0, dtype=np.float32),
                )
            },
            coords={'lat': ext.lats, 'lon': ext.lons},
        ).to_netcdf(nc_path)
        monkeypatch.setattr(ext, 'get_daily_file', lambda _dt: str(nc_path))

        ds_3d = ext.extract_for_basins(
            us_basins_gdf, start_date='2020-01-01', end_date='2020-01-03'
        )
        assert build_count == 1
        np.testing.assert_allclose(
            ds_3d['imerg_precipitation'].to_numpy(), 6.0, atol=1e-3
        )


def test_cli_parsers_reject_plaintext_earthdata_secret_flags(
    tmp_path: Path,
) -> None:
    """Verify CLI parsers reject plaintext Earthdata password/token flags."""
    basins_arg = str(tmp_path / 'b.geojson')
    out_arg = str(tmp_path / 'out')
    secret_kinds = ('password', 'token')

    base_serial = [
        '--basins_path',
        basins_arg,
        '--output_dir',
        out_arg,
        '--start_date',
        '2022-01-01',
        '--end_date',
        '2022-01-02',
    ]
    for kind in secret_kinds:
        flag = f'--earthdata_{kind}'
        with pytest.raises(SystemExit):
            build_serial_parser().parse_args([*base_serial, flag, 'secret'])

    base_dask = [
        '--basins-path',
        basins_arg,
        '--output-dir',
        out_arg,
        '--start-date',
        '2022-01-01',
        '--end-date',
        '2022-01-02',
    ]
    for sep in ('-', '_'):
        for kind in secret_kinds:
            flag = f'--earthdata{sep}{kind}'
            with pytest.raises(SystemExit):
                build_dask_parser().parse_args([*base_dask, flag, 'secret'])

    base_rt = ['--basins_path', basins_arg, '--output_dir', out_arg]
    for kind in secret_kinds:
        flag = f'--earthdata_{kind}'
        with pytest.raises(SystemExit):
            build_realtime_parser().parse_args([*base_rt, flag, 'secret'])


def test_local_cpc_and_imerg_use_precomputed_weights_with_placeholder_gdf(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """B2: local CPC binary & IMERG HDF5 honor precomputed weights_matrix."""
    placeholder_gdf = gpd.GeoDataFrame(
        {'geometry': [None] * len(us_basins_gdf)},
        index=us_basins_gdf.index,
        crs='EPSG:4326',
    )

    # 1. CPC local binary
    cpc_dir = tmp_path / 'cpc_bin'
    yr_dir = cpc_dir / '2020'
    yr_dir.mkdir(parents=True)
    precip_data = np.full((360, 720), 120.0, dtype='<f4')  # 12.0 mm
    stations_data = np.full((360, 720), 5.0, dtype='<f4')
    (yr_dir / 'PRCP_CU_GAUGE_V1.0GLB_0.50deg.lnx.20200101').write_bytes(
        precip_data.tobytes() + stations_data.tobytes()
    )

    cpc_ext = CPCExtractor(data_dir=str(cpc_dir), source='local')
    sub_lats, sub_lons, _, _ = slice_coordinates_by_bounds(
        cpc_ext.lats,
        cpc_ext.lons,
        us_basins_gdf,
        buffer_degrees=DEFAULT_BBOX_BUFFER_DEGREES,
    )
    cpc_wm = ZonalWeightMatrix.from_geodataframe(
        us_basins_gdf, sub_lats, sub_lons, cell_res_lat=0.5, cell_res_lon=0.5
    )
    ds_cpc = cpc_ext.extract_for_basins(
        placeholder_gdf,
        start_date='2020-01-01',
        end_date='2020-01-01',
        weights_matrix=cpc_wm,
    )
    np.testing.assert_allclose(
        ds_cpc['cpc_precipitation'].to_numpy(), 12.0, atol=1e-3
    )
    np.testing.assert_allclose(
        ds_cpc['cpc_num_stations'].to_numpy(), 5.0, atol=1e-3
    )
    np.testing.assert_allclose(
        ds_cpc['cpc_missing_fraction'].to_numpy(), 0.0, atol=1e-6
    )

    # 2. IMERG local half-hourly HDF5
    imerg_dir = tmp_path / 'imerg_h5'
    month_dir = imerg_dir / '202001'
    month_dir.mkdir(parents=True)
    for token in sorted(EXPECTED_HHR_START_TOKENS):
        fpath = month_dir / f'3B-HHR-E.MS.MRG.3IMERG.20200101-S{token}.V07B.h5'
        with h5py.File(fpath, 'w') as hf:
            grp = hf.create_group('Grid')
            grp.create_dataset(
                'precipitation',
                data=np.full((1, 3600, 1800), 1.0, dtype=np.float32),
            )

    with IMERGExtractor(data_dir=str(imerg_dir), source='local') as imerg_ext:
        i_lats, i_lons, _, _ = slice_coordinates_by_bounds(
            imerg_ext.lats,
            imerg_ext.lons,
            us_basins_gdf,
            buffer_degrees=DEFAULT_BBOX_BUFFER_DEGREES,
        )
        imerg_wm = ZonalWeightMatrix.from_geodataframe(
            us_basins_gdf, i_lats, i_lons, cell_res_lat=0.1, cell_res_lon=0.1
        )
        ds_imerg = imerg_ext.extract_for_basins(
            placeholder_gdf,
            start_date='2020-01-01',
            end_date='2020-01-01',
            weights_matrix=imerg_wm,
        )
    np.testing.assert_allclose(
        ds_imerg['imerg_precipitation'].to_numpy(), 24.0, atol=1e-3
    )
    np.testing.assert_allclose(
        ds_imerg['imerg_missing_fraction'].to_numpy(), 0.0, atol=1e-6
    )


def test_align_or_build_weights_detects_basin_id_order_mismatch(
    us_basins_gdf: gpd.GeoDataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    """B5: align_or_build_weights rejects or rebuilds on basin order drift."""
    assert len(us_basins_gdf) >= 2
    reversed_gdf = us_basins_gdf.iloc[::-1]
    lats = np.linspace(25.25, 49.75, 50, dtype=np.float64)
    lons = np.linspace(-124.75, -67.25, 116, dtype=np.float64)
    wm = ZonalWeightMatrix.from_geodataframe(
        us_basins_gdf, lats, lons, cell_res_lat=0.5, cell_res_lon=0.5
    )

    with pytest.raises(ValueError, match='basin_ids do not match'):
        align_or_build_weights(
            reversed_gdf, lats, lons, weights_matrix=wm, strict_weights=True
        )

    with caplog.at_level('WARNING'):
        rebuilt = align_or_build_weights(
            reversed_gdf,
            lats,
            lons,
            weights_matrix=wm,
            strict_weights=False,
            default_res=0.5,
        )
    assert list(rebuilt.basin_ids) == [str(b) for b in reversed_gdf.index]
    assert 'basin_ids do not match' in caplog.text


def test_saved_buffered_weights_match_and_work_in_cpc_and_imerg(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B6: 0.5-deg buffered weights reload cleanly in CPC and IMERG."""
    # CPC 0.5-deg buffered weight save + reload + PSL extraction
    cpc_ext = CPCExtractor(source='psl', cache_dir=str(tmp_path / 'cpc_cache'))
    c_lats, c_lons, _, _ = slice_coordinates_by_bounds(
        cpc_ext.lats,
        cpc_ext.lons,
        us_basins_gdf,
        buffer_degrees=DEFAULT_BBOX_BUFFER_DEGREES,
    )
    cpc_wm_path = tmp_path / 'cpc_weights.npz'
    ZonalWeightMatrix.from_geodataframe(
        us_basins_gdf, c_lats, c_lons, cell_res_lat=0.5, cell_res_lon=0.5
    ).save(str(cpc_wm_path))
    reloaded_cpc = ZonalWeightMatrix.load(str(cpc_wm_path))
    assert weights_match_extractor(
        reloaded_cpc, us_basins_gdf, cpc_ext.lats, cpc_ext.lons
    )

    nc_cpc = tmp_path / 'precip.2020.nc'
    with netCDF4.Dataset(nc_cpc, 'w') as nc:
        nc.createDimension('time', 1)
        nc.createDimension('lat', 360)
        nc.createDimension('lon', 720)
        t_var = nc.createVariable('time', 'f8', ('time',))
        t_var.units = 'hours since 1900-01-01 00:00:00'
        t_var[:] = [netCDF4.date2num(pd.Timestamp('2020-01-01'), t_var.units)]
        p_var = nc.createVariable('precip', 'f4', ('time', 'lat', 'lon'))
        p_var[0, :, :] = 4.25
    monkeypatch.setattr(
        cpc_ext, '_resolve_psl_netcdf_for_year', lambda *_a, **_kw: str(nc_cpc)
    )
    ds_cpc = cpc_ext.extract_for_basins(
        us_basins_gdf,
        start_date='2020-01-01',
        end_date='2020-01-01',
        weights_matrix=reloaded_cpc,
    )
    np.testing.assert_allclose(
        ds_cpc['cpc_precipitation'].to_numpy(), 4.25, atol=1e-3
    )

    # IMERG 0.5-deg buffered weight save + reload + GES DISC daily nc4
    with IMERGExtractor() as imerg_ext:
        i_lats, i_lons, _, _ = slice_coordinates_by_bounds(
            imerg_ext.lats,
            imerg_ext.lons,
            us_basins_gdf,
            buffer_degrees=DEFAULT_BBOX_BUFFER_DEGREES,
        )
        imerg_wm_path = tmp_path / 'imerg_weights.npz'
        ZonalWeightMatrix.from_geodataframe(
            us_basins_gdf, i_lats, i_lons, cell_res_lat=0.1, cell_res_lon=0.1
        ).save(str(imerg_wm_path))
        reloaded_imerg = ZonalWeightMatrix.load(str(imerg_wm_path))
        assert weights_match_extractor(
            reloaded_imerg, us_basins_gdf, imerg_ext.lats, imerg_ext.lons
        )

        nc_imerg = tmp_path / 'imerg_20200101.nc4'
        xr.Dataset(
            data_vars={
                'precipitation': (
                    ['lat', 'lon'],
                    np.full((1800, 3600), 9.5, dtype=np.float32),
                )
            },
            coords={'lat': imerg_ext.lats, 'lon': imerg_ext.lons},
        ).to_netcdf(nc_imerg)
        monkeypatch.setattr(
            imerg_ext, 'get_daily_file', lambda _dt: str(nc_imerg)
        )
        ds_imerg = imerg_ext.extract_for_basins(
            us_basins_gdf,
            start_date='2020-01-01',
            end_date='2020-01-01',
            weights_matrix=reloaded_imerg,
        )
    np.testing.assert_allclose(
        ds_imerg['imerg_precipitation'].to_numpy(), 9.5, atol=1e-3
    )


def test_local_cpc_and_imerg_missing_dir_or_zero_files_raise(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """B7: nonexistent data_dir or empty date range raises FileNotFoundError."""
    missing_dir = str(tmp_path / 'does_not_exist')
    cpc_missing = CPCExtractor(data_dir=missing_dir, source='local')
    with pytest.raises(FileNotFoundError, match='does not exist'):
        cpc_missing.extract_for_basins(
            us_basins_gdf, start_date='2020-01-01', end_date='2020-01-02'
        )

    empty_cpc = tmp_path / 'empty_cpc'
    empty_cpc.mkdir()
    cpc_empty = CPCExtractor(data_dir=str(empty_cpc), source='local')
    with pytest.raises(FileNotFoundError, match='No CPC binary files'):
        cpc_empty.extract_for_basins(
            us_basins_gdf, start_date='2020-01-01', end_date='2020-01-02'
        )

    with (
        IMERGExtractor(data_dir=missing_dir, source='local') as imerg_missing,
        pytest.raises(FileNotFoundError, match='does not exist'),
    ):
        imerg_missing.extract_for_basins(
            us_basins_gdf, start_date='2020-01-01', end_date='2020-01-02'
        )

    empty_imerg = tmp_path / 'empty_imerg'
    empty_imerg.mkdir()
    with (
        IMERGExtractor(
            data_dir=str(empty_imerg), source='local'
        ) as imerg_empty,
        pytest.raises(FileNotFoundError, match='No IMERG HDF5 files'),
    ):
        imerg_empty.extract_for_basins(
            us_basins_gdf, start_date='2020-01-01', end_date='2020-01-02'
        )


def test_cpc_binary_extract_day_with_matrix_and_default_weights(
    tmp_path: Path, us_basins_gdf: gpd.GeoDataFrame
) -> None:
    """CPC binary extract_day reduces with matrix or builds weights on omit."""
    yr_dir = tmp_path / '2020'
    yr_dir.mkdir()
    precip = np.full((360, 720), 45.0, dtype='<f4')  # 4.5 mm (0.1 mm units)
    stations = np.full((360, 720), 3.0, dtype='<f4')
    bin_path = yr_dir / 'PRCP_CU_GAUGE_V1.0GLB_0.50deg.lnx.20200105'
    bin_path.write_bytes(precip.tobytes() + stations.tobytes())

    with CPCExtractor(data_dir=str(tmp_path), source='binary') as ext:
        sub_lats, sub_lons, _, _ = slice_coordinates_by_bounds(
            ext.lats, ext.lons, bounds=us_basins_gdf, buffer_degrees=0.5
        )
        cropped = ZonalWeightMatrix.from_geodataframe(
            us_basins_gdf,
            sub_lats,
            sub_lons,
            cell_res_lat=0.5,
            cell_res_lon=0.5,
        )
        for mat in (cropped, None):
            res = ext.extract_day('2020-01-05', us_basins_gdf, matrix=mat)
            np.testing.assert_allclose(res['cpc_precipitation'], 4.5, atol=1e-3)
            np.testing.assert_allclose(res['cpc_num_stations'], 3.0, atol=1e-3)
            np.testing.assert_allclose(
                res['cpc_missing_fraction'], 0.0, atol=1e-6
            )


def test_imerg_gesdisc_extract_makes_single_fetch_per_day(
    tmp_path: Path,
    us_basins_gdf: gpd.GeoDataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IMERG GES DISC calls get_daily_file once/day without pre-flight probe."""
    with IMERGExtractor(source='gesdisc') as ext:
        nc_path = tmp_path / 'imerg_one_get.nc4'
        xr.Dataset(
            data_vars={
                'precipitation': (
                    ['lat', 'lon'],
                    np.full((1800, 3600), 2.5, dtype=np.float32),
                )
            },
            coords={'lat': ext.lats, 'lon': ext.lons},
        ).to_netcdf(nc_path)
        calls: list[object] = []

        def _counting_get(dt: object) -> str:
            calls.append(dt)
            return str(nc_path)

        monkeypatch.setattr(ext, 'get_daily_file', _counting_get)
        ds = ext.extract_for_basins(
            us_basins_gdf, start_date='2020-01-01', end_date='2020-01-02'
        )
        assert len(calls) == 2
        np.testing.assert_allclose(
            ds['imerg_precipitation'].to_numpy(), 2.5, atol=1e-3
        )
