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

"""Shared pytest fixtures, HTTP response stubs, and synthetic data builders."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pytest
import requests

from openhydronet.maas import floodhub, geoglows, networks
from openhydronet.maas.config import GLOFAS_NLON, GLOFAS_RES_DEG, MaaSConfig

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

_ST_LOUIS_LAT = 38.625
_ST_LOUIS_LON = -90.175
_DEFAULT_LINKNO = 720010511
_DEFAULT_HYBAS_L12 = 7120050010


class MockHTTPResponse:
    """Lightweight HTTP response stub supporting streaming & bounded reads."""

    def __init__(  # noqa: PLR0913
        self,
        status_code: int = 200,
        *,
        json_payload: object = None,
        content: bytes | None = None,
        chunks: Iterable[bytes] | None = None,
        headers: Mapping[str, str] | None = None,
        url: str = 'https://example.test/api',
        history: Iterable[object] = (),
        request_headers: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize the mock HTTP response with optional payload or stream."""
        self.status_code = status_code
        self.headers: dict[str, str] = dict(headers) if headers else {}
        self.url = url
        self.history: tuple[object, ...] = tuple(history)
        self.request = SimpleNamespace(
            headers=dict(request_headers) if request_headers else {}
        )
        self.closed = False
        self._json_payload = json_payload
        self._chunks = chunks
        if content is not None:
            self.content: bytes = bytes(content)
        elif json_payload is not None:
            self.content = json.dumps(json_payload).encode('utf-8')
        else:
            self.content = b''

    def iter_content(self, chunk_size: int = 65536) -> Iterator[bytes]:
        """Yield raw response body chunks for bounded streaming readers."""
        if self._chunks is not None:
            return iter(self._chunks)
        step = max(int(chunk_size), 1)
        data = self.content
        return (data[i : i + step] for i in range(0, len(data), step))

    def json(self) -> Any:  # noqa: ANN401
        """Return the configured JSON object or decode `self.content`."""
        if self._json_payload is not None:
            return self._json_payload
        return json.loads(self.content.decode('utf-8'))

    def raise_for_status(self) -> None:
        """Raise `requests.HTTPError` for 4xx/5xx status codes."""
        if self.status_code >= 400:
            raise requests.HTTPError(
                f'{self.status_code} Error for url: {self.url}',
                response=self,
            )

    def close(self) -> None:
        """Mark the response as closed."""
        self.closed = True

    def __enter__(self) -> Self:
        """Enter context manager and return self."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the response on context-manager exit."""
        self.close()


mock_response = MockHTTPResponse


def safe_symlink(link: Path, target: Path) -> None:
    """Create a symlink, skipping cleanly on Windows privilege errors."""
    try:
        link.symlink_to(target)
    except OSError:
        if os.name == 'nt':
            pytest.skip(
                'Symlink creation requires elevated privileges on Windows.'
            )
        raise


@pytest.fixture(autouse=True)
def _reset_maas_module_caches() -> Iterator[None]:
    """Clear process-wide MaaS module caches before and after every test."""

    def _clear_all() -> None:
        networks.clear_snap_index_cache()
        floodhub._CATALOG_MEM_CACHE.clear()  # noqa: SLF001
        geoglows._ZARR_RIVID_INDEX.clear()  # noqa: SLF001
        geoglows._GEOGLOWS_RP_TABLE.clear()  # noqa: SLF001
        with geoglows._GEOGLOWS_CACHE_LOCK:  # noqa: SLF001
            geoglows._ZARR_STORE_META.clear()  # noqa: SLF001

    _clear_all()
    yield
    _clear_all()


@pytest.fixture
def maas_config(tmp_path: Path) -> MaaSConfig:
    """Return an isolated `MaaSConfig` pointing inside `tmp_path`."""
    return MaaSConfig(
        cache_dir=tmp_path / 'cache',
        river_networks_dir=tmp_path / 'river_networks',
        floodhub_api_key='',
    )


def build_glofas_forecast_payload(
    *,
    lat: float = _ST_LOUIS_LAT,
    lon: float = _ST_LOUIS_LON,
    times: list[str] | None = None,
) -> dict[str, Any]:
    """Build a canonical Open-Meteo `/v1/flood` JSON forecast payload."""
    dates = times or ['2026-04-01', '2026-04-02']
    n = len(dates)
    lo = [1800.0 + 300.0 * i for i in range(n)]
    hi = [2900.0 + 500.0 * i for i in range(n)]
    return {
        'latitude': lat,
        'longitude': lon,
        'daily': {
            'time': dates,
            'river_discharge': [2250.0 + 400.0 * i for i in range(n)],
            'river_discharge_median': [2200.0 + 400.0 * i for i in range(n)],
            'river_discharge_mean': [2300.0 + 400.0 * i for i in range(n)],
            'river_discharge_min': lo,
            'river_discharge_p25': [2000.0 + 350.0 * i for i in range(n)],
            'river_discharge_p75': [2500.0 + 400.0 * i for i in range(n)],
            'river_discharge_max': hi,
            'river_discharge_member01': lo,
            'river_discharge_member02': hi,
        },
    }


def build_floodhub_forecast_payload(
    gauge_id: str = 'hybas_7120456780',
    *,
    values: list[float | str | None] | None = None,
    issued_time: str | None = None,
    start_times: list[str] | None = None,
) -> dict[str, Any]:
    """Build a canonical FloodHub `queryGaugeForecasts` JSON payload."""
    issued = issued_time or f'{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}'
    vals = values if values is not None else [8200.0, 9800.0]
    if start_times is None:
        base_dt = datetime.fromisoformat(issued)
        if base_dt.tzinfo is not None:
            base_dt = base_dt.astimezone(UTC)
        times = [
            f'{base_dt + timedelta(days=i):%Y-%m-%dT%H:%M:%SZ}'
            for i in range(len(vals))
        ]
    else:
        times = start_times
    return {
        'forecasts': {
            gauge_id: {
                'forecasts': [
                    {
                        'issuedTime': issued,
                        'forecastRanges': [
                            {'forecastStartTime': t, 'value': v}
                            for t, v in zip(times, vals, strict=True)
                        ],
                    }
                ]
            }
        }
    }


def build_floodhub_metadata_payload(
    gauge_id: str = 'hybas_7120456780',
    *,
    unit: str = 'CUBIC_METERS_PER_SECOND',
    warning: float | None = 8000.0,
    danger: float | None = 9500.0,
    extreme: float | None = 12000.0,
) -> dict[str, Any]:
    """Build a canonical FloodHub `gaugeModels:batchGet` JSON payload."""
    thresholds = {
        key: val
        for key, val in (
            ('warningLevel', warning),
            ('dangerLevel', danger),
            ('extremeDangerLevel', extreme),
        )
        if val is not None
    }
    return {
        'gaugeModels': [
            {
                'name': f'gaugeModels/{gauge_id}',
                'gaugeId': gauge_id,
                'gaugeValueUnit': unit,
                'thresholds': thresholds,
            }
        ]
    }


def build_geoglows_forecast_payload(
    *,
    times: list[str] | None = None,
) -> dict[str, Any]:
    """Build a canonical GEOGLOWS `/forecaststats/{river_id}` JSON payload."""
    ts = times or ['2026-04-01T00:00:00Z', '2026-04-02T00:00:00Z']
    n = len(ts)
    return {
        'datetime': ts,
        'flow_med': [2100.0 + 400.0 * i for i in range(n)],
        'flow_avg': [2120.0 + 400.0 * i for i in range(n)],
        'flow_min': [1750.0 + 300.0 * i for i in range(n)],
        'flow_25p': [1950.0 + 300.0 * i for i in range(n)],
        'flow_75p': [2400.0 + 400.0 * i for i in range(n)],
        'flow_max': [2750.0 + 450.0 * i for i in range(n)],
        'high_res': [2150.0 + 420.0 * i for i in range(n)],
        'ensemble_01': [1800.0 + 300.0 * i for i in range(n)],
        'ensemble_02': [2700.0 + 450.0 * i for i in range(n)],
    }


def build_daily_discharge_series(
    *,
    start_year: int = 2005,
    n_years: int = 15,
    days_per_year: int = 365,
    base_flow: float = 900.0,
    iso_timestamp: bool = False,
) -> tuple[list[str], list[float]]:
    """Build a multi-year daily discharge series with distinct UTC dates."""
    times: list[str] = []
    values: list[float] = []
    peak_day = min(150, max(days_per_year - 1, 1))
    for yr_idx in range(n_years):
        yr_start = date(start_year + yr_idx, 1, 1)
        for day_offset in range(days_per_year):
            cur = yr_start + timedelta(days=day_offset)
            times.append(
                f'{cur.isoformat()}T00:00:00Z'
                if iso_timestamp
                else cur.isoformat()
            )
            seasonal = 1.0 + 0.25 * math.sin(
                2.0 * math.pi * day_offset / max(days_per_year, 1)
            )
            val = (
                base_flow * 2.0 + 220.0 * yr_idx
                if day_offset == peak_day
                else base_flow * seasonal
            )
            values.append(round(val, 3))
    return times, values


def build_geoglows_retrospective_payload(
    river_id: int = _DEFAULT_LINKNO,
    *,
    start_year: int = 2005,
    n_years: int = 15,
) -> dict[str, Any]:
    """Build a canonical GEOGLOWS `/retrospectivedaily/{river_id}` payload."""
    times, values = build_daily_discharge_series(
        start_year=start_year, n_years=n_years, iso_timestamp=True
    )
    return {'datetime': times, str(river_id): values}


def write_floodhub_catalog_npz(
    path: Path, rows: Sequence[Mapping[str, Any]]
) -> Path:
    """Persist a synthetic FloodHub gauge catalog `.npz` sorted by gauge_id."""
    ordered = sorted(rows, key=lambda r: str(r['gauge_id']))
    gids = [str(r['gauge_id']) for r in ordered]
    max_len = max((len(g) for g in gids), default=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        gauge_id=np.array(gids, dtype=f'U{max_len}'),
        lat=np.array(
            [float(r.get('lat', 38.627)) for r in ordered], np.float32
        ),
        lon=np.array(
            [float(r.get('lon', -90.199)) for r in ordered], np.float32
        ),
        hybas_id=np.array(
            [int(r.get('hybas_id', 0)) for r in ordered], np.int64
        ),
        has_forecast=np.array(
            [bool(r.get('has_forecast', True)) for r in ordered], np.bool_
        ),
        quality_verified=np.array(
            [bool(r.get('quality_verified', True)) for r in ordered], np.bool_
        ),
        severity_rank=np.array(
            [int(r.get('severity_rank', 0)) for r in ordered], np.int8
        ),
        upstream_area_km2=np.array(
            [float(r.get('upstream_area_km2', 50000.0)) for r in ordered],
            np.float32,
        ),
    )
    return path


def _glofas_cell_lin(lat: float, lon: float) -> int:
    """Compute canonical LISFLOOD 0.05-deg linear cell index."""
    row = round((90.0 - lat) / GLOFAS_RES_DEG - 0.5)
    col = round((lon + 180.0) / GLOFAS_RES_DEG - 0.5) % GLOFAS_NLON
    return row * GLOFAS_NLON + col


def build_glofas_snap_index(
    *,
    lat: float = _ST_LOUIS_LAT,
    lon: float = _ST_LOUIS_LON,
    main_area: float = 1_800_000.0,
    trib_area: float = 250.0,
    cells: Sequence[tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Build a synthetic GloFAS snap-index dict sorted by `cell_lin`."""
    if cells is None:
        row = round((90.0 - lat) / GLOFAS_RES_DEG - 0.5)
        col = round((lon + 180.0) / GLOFAS_RES_DEG - 0.5) % GLOFAS_NLON
        raw_lins = [
            row * GLOFAS_NLON + col,
            row * GLOFAS_NLON + ((col + 1) % GLOFAS_NLON),
        ]
        raw_areas = [main_area, trib_area]
    else:
        raw_lins = [_glofas_cell_lin(c_lat, c_lon) for c_lat, c_lon, _ in cells]
        raw_areas = [area for _, _, area in cells]
    order = np.argsort(raw_lins)
    return {
        'cell_lin': np.array(raw_lins, dtype=np.int64)[order],
        'cell_area': np.array(raw_areas, dtype=np.float32)[order],
    }


def build_floodhub_snap_index(  # noqa: PLR0913
    *,
    hybas_id: int = _DEFAULT_HYBAS_L12,
    lats: Sequence[float] | None = None,
    lons: Sequence[float] | None = None,
    areas: Sequence[float] | None = None,
    hybas_ids: Sequence[int] | None = None,
    hyriv_ids: Sequence[int] | None = None,
    has_fc: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Build a synthetic FloodHub snap-index dict sorted by latitude."""
    r_lat = np.array([38.610, 38.626] if lats is None else lats, np.float32)
    n = len(r_lat)
    r_lon = np.array([-90.182, -90.179] if lons is None else lons, np.float32)
    r_area = np.array(
        [310.0, 1_790_000.0] if areas is None else areas, np.float32
    )
    r_hb = np.array(
        [7120000111, hybas_id] if hybas_ids is None else hybas_ids, np.int64
    )
    r_hyriv = np.array(
        range(70000101, 70000101 + n) if hyriv_ids is None else hyriv_ids,
        np.int32,
    )
    r_fc = np.array([True] * n if has_fc is None else has_fc, np.bool_)
    order = np.argsort(r_lat, kind='mergesort')
    return {
        'reach_lat': r_lat[order],
        'reach_lon': r_lon[order],
        'reach_hyriv_id': r_hyriv[order],
        'reach_hybas_l12': r_hb[order],
        'reach_area': r_area[order],
        'reach_has_fc': r_fc[order],
    }


def build_geoglows_snap_index(  # noqa: PLR0913
    *,
    linkno: int = _DEFAULT_LINKNO,
    lats: Sequence[float] | None = None,
    lons: Sequence[float] | None = None,
    areas: Sequence[float] | None = None,
    linknos: Sequence[int] | None = None,
    endpoints: Sequence[tuple[float, float, float, float]] | None = None,
) -> dict[str, Any]:
    """Build a synthetic GEOGLOWS snap-index dict sorted by latitude."""
    use_default = lats is None
    r_lat = np.array([38.61, 38.63] if use_default else lats, np.float32)
    r_lon = np.array([-90.19, -90.18] if lons is None else lons, np.float32)
    r_area = np.array(
        [450.0, 1_795_000.0] if areas is None else areas, np.float32
    )
    r_link = np.array(
        [720010510, linkno] if linknos is None else linknos, np.int32
    )
    order = np.argsort(r_lat, kind='mergesort')
    out: dict[str, Any] = {
        'reach_lat': r_lat[order],
        'reach_lon': r_lon[order],
        'reach_linkno': r_link[order],
        'reach_area': r_area[order],
    }
    eps = (
        [(-90.20, 38.60, -90.18, 38.62), (-90.19, 38.64, -90.17, 38.62)]
        if (use_default and endpoints is None)
        else endpoints
    )
    if eps is not None:
        out['reach_lon0'] = np.array([e[0] for e in eps], np.float32)[order]
        out['reach_lat0'] = np.array([e[1] for e in eps], np.float32)[order]
        out['reach_lon1'] = np.array([e[2] for e in eps], np.float32)[order]
        out['reach_lat1'] = np.array([e[3] for e in eps], np.float32)[order]
    return out


def write_snap_index_npz(path: Path, data: Mapping[str, Any]) -> Path:
    """Persist a synthetic snap-index mapping into a compressed `.npz` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dict(data))
    return path
