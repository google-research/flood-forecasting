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

"""Unit and integration tests for MaaS frontend adapter, viewer, and API."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, box

import frontend.config as _frontend_config
from frontend import maas_engine, maas_live_status
from frontend.delineator import reset_delineator_caches
from frontend.maas_live_status import (
    clear_live_status_cache,
    compute_live_flow_metrics,
    enrich_network_features_live,
    sample_glofas_ows_polyline,
    shutdown_live_status_executor,
)
from frontend.maas_networks import reset_maas_network_caches
from frontend.maas_pyramids import (
    FLOODHUB_PYRAMID_LOD,
    GEOGLOWS_LOD,
    GLOFAS_LOD,
    clear_pyramid_load_cache,
    pyramid_signature,
    save_network_pyramid,
)
from frontend.maas_viewer import (
    MaaSViewer,
    build_consensus_row,
    reach_exceedance_summary,
)
from frontend.maas_viewer.consensus import build_aligned_timeline
from frontend.river_indexer import reset_river_indexer_caches
from frontend.server import OpenHydroNetHandler
from openhydronet.maas.config import (
    GLOFAS_NLON,
    GLOFAS_RES_DEG,
    MaaSConfig,
    parse_finite_float,
)
from openhydronet.maas.floodhub import (
    FloodHubClient,
    parse_floodhub_forecast_response,
)
from openhydronet.maas.geoglows import lookup_cached_geoglows_return_periods
from openhydronet.maas.networks import clear_snap_index_cache
from openhydronet.maas.thresholds import (
    classify_exceedance,
    estimate_return_period_years,
)
from openhydronet.multimet.catchment_delineation import RES_DEG, TILE_CELLS

_HTTP_OK = 200
_HTTP_BAD_REQUEST = 400
_POLYGON_RING_LEN = 5
_SOUTH_D8 = 4
_WEST_D8 = 16
_EAST_D8 = 1
_MIN_CROSS_NETWORK_AREA_KM2 = 500000.0
_EXPECTED_NORMAL_MIN_PCT = 25.0
_EXPECTED_NORMAL_MAX_PCT = 75.0
_EXPECTED_HIGH_MAX_PCT = 90.0
_EXPECTED_WARN_MIN_PCT = 90.0
_EXPECTED_DANGER_MIN_PCT = 95.0
_EXPECTED_EXTREME_MIN_PCT = 99.0
_EXPECTED_RP100_MIN_PCT = 99.5
_EXPECTED_CURRENT_FH_FLOW = 120.0


def _populate_d8_basin(
    tile_arr: np.ndarray,
    center_row: int,
    center_col: int,
    half_width: int = 12,
) -> None:
    """Create a synthetic rectangular D8 drainage basin around `(row, col)`."""
    for r in range(center_row - half_width, center_row):
        for c in range(center_col - half_width, center_col + half_width + 1):
            tile_arr[r, c] = _SOUTH_D8
    for c in range(center_col - half_width, center_col):
        tile_arr[center_row, c] = _EAST_D8
    for c in range(center_col + 1, center_col + half_width + 1):
        tile_arr[center_row, c] = _WEST_D8


def _build_synthetic_maas_fixtures(root: Path) -> dict[str, Any]:
    """Build synthetic pyramids and hydrography fixtures in `root`."""
    river_dir = root / 'river_networks'
    cache_dir = root / 'cache'
    glofas_dir = river_dir / 'glofas_v4'
    geoglows_dir = river_dir / 'geoglows_v2'
    glofas_dir.mkdir(parents=True, exist_ok=True)
    geoglows_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    coords = np.array([[89.825, 23.925], [89.875, 23.875]], dtype=np.float32)
    offsets = np.array([0, 2], dtype=np.int64)
    bbox = np.array([[89.825, 23.875, 89.875, 23.925]], dtype=np.float32)
    amin = np.array([1480000.0], dtype=np.float32)
    amax = np.array([1480000.0], dtype=np.float32)

    gl_levels = [
        {
            'coords': coords,
            'offsets': offsets,
            'bbox': bbox,
            'amin': amin,
            'amax': amax,
        }
        for r in GLOFAS_LOD
        if r[2] is not None
    ]
    gl_row = round((90.0 - 23.875) / GLOFAS_RES_DEG - 0.5)
    gl_col = round((89.875 + 180.0) / GLOFAS_RES_DEG - 0.5)
    save_network_pyramid(
        glofas_dir / 'glofas_network_v1.npz',
        gl_levels,
        pyramid_signature(GLOFAS_LOD),
        cell_lin=np.array([gl_row * GLOFAS_NLON + gl_col], dtype=np.int64),
        cell_area=np.array([1480000.0], dtype=np.float32),
    )

    fh_levels = [
        {
            'coords': coords,
            'offsets': offsets,
            'bbox': bbox,
            'amin': amin,
            'amax': amax,
            'river_id': np.array([40001], dtype=np.int32),
            'hybas_l12': np.array([4120012340], dtype=np.int64),
            'has_forecast': np.array([1], dtype=np.uint8),
            'stream_order': np.array([8], dtype=np.int8),
        }
        for r in FLOODHUB_PYRAMID_LOD
        if r[2] is not None
    ]
    save_network_pyramid(
        glofas_dir / 'floodhub_network_v1.npz',
        fh_levels,
        pyramid_signature(FLOODHUB_PYRAMID_LOD),
        reach_lat=np.array([23.875], dtype=np.float32),
        reach_lon=np.array([89.875], dtype=np.float32),
        reach_hyriv_id=np.array([40001], dtype=np.int32),
        reach_hybas_l12=np.array([4120012340], dtype=np.int64),
        reach_area=np.array([1480000.0], dtype=np.float32),
    )

    gg_levels = [
        {
            'coords': coords,
            'offsets': offsets,
            'bbox': bbox,
            'amin': amin,
            'amax': amax,
            'river_id': np.array([720010511], dtype=np.int32),
        }
        for r in GEOGLOWS_LOD
        if r[2] is not None
    ]
    save_network_pyramid(
        geoglows_dir / 'geoglows_network_v1.npz',
        gg_levels,
        pyramid_signature(GEOGLOWS_LOD),
        reach_lat=np.array([23.875], dtype=np.float32),
        reach_lon=np.array([89.875], dtype=np.float32),
        reach_lon0=np.array([89.825], dtype=np.float32),
        reach_lat0=np.array([23.925], dtype=np.float32),
        reach_lon1=np.array([89.875], dtype=np.float32),
        reach_lat1=np.array([23.875], dtype=np.float32),
        reach_linkno=np.array([720010511], dtype=np.int32),
        reach_area=np.array([1480000.0], dtype=np.float32),
    )
    np.savez_compressed(
        geoglows_dir / 'geoglows_return_periods_v1.npz',
        river_id=np.array([720010511], dtype=np.int32),
        periods=np.array([2, 5, 10, 25, 50, 100], dtype=np.int32),
        gumbel=np.array(
            [[1800.0, 2400.0, 2900.0, 3700.0, 4200.0, 4900.0]],
            dtype=np.float32,
        ),
    )

    # Synthetic D8 tile n45w090.npy for (40.45, -86.95) and hydrography files
    dem_hs = root / 'dem_tiles' / 'hydrosheds_90m'
    dem_mh = root / 'dem_tiles' / 'merit_hydro_90m'
    dem_hs.mkdir(parents=True, exist_ok=True)
    dem_mh.mkdir(parents=True, exist_ok=True)
    tile = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    row_4045 = round((45.0 - 40.45) / RES_DEG)
    col_8695 = round((-86.95 - (-90.0)) / RES_DEG)
    _populate_d8_basin(tile, row_4045, col_8695, half_width=14)
    np.save(dem_hs / 'n45w090.npy', tile)
    np.save(dem_mh / 'n45w090.npy', tile)

    hr_dir = root / 'HydroRIVERS_v10_shp'
    hr_dir.mkdir(parents=True, exist_ok=True)
    hr_shp = hr_dir / 'HydroRIVERS_v10.shp'
    gpd.GeoDataFrame(
        {
            'HYRIV_ID': [70050001],
            'NEXT_DOWN': [0],
            'MAIN_RIV': [70050001],
            'LENGTH_KM': [6.5],
            'DIST_DN_KM': [0.0],
            'DIST_UP_KM': [12.0],
            'CATCH_SKM': [32.0],
            'UPLAND_SKM': [85.0],
            'DIS_AV_CMS': [4.2],
            'ORD_STRA': [4],
            'ORD_CLAS': [1],
            'ORD_FLOW': [5],
            'HYBAS_L12': [7120050010],
        },
        geometry=[
            LineString([(-86.96, 40.46), (-86.95, 40.45), (-86.94, 40.44)])
        ],
        crs='EPSG:4326',
    ).to_file(hr_shp)

    hb_dir = root / 'hydrobasins_lev12'
    hb_dir.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(
        {
            'HYBAS_ID': [7120050010],
            'NEXT_DOWN': [0],
            'NEXT_SINK': [7120050010],
            'MAIN_BAS': [7120050010],
            'DIST_SINK': [0.0],
            'DIST_MAIN': [0.0],
            'SUB_AREA': [85.0],
            'UP_AREA': [85.0],
            'PFAF_ID': [742101000100],
            'ENDO': [0],
            'COAST': [0],
            'ORDER_': [4],
            'SORT': [1],
        },
        geometry=[box(-87.05, 40.35, -86.85, 40.55)],
        crs='EPSG:4326',
    ).to_file(hb_dir / 'hybas_na_lev12_v1c.shp')

    merit_dir = root / 'merit_basins'
    merit_dir.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(
        {
            'COMID': [71000092],
            'unitarea': [42.5],
            'uparea': [120.0],
        },
        geometry=[box(90.60, 23.20, 90.68, 23.26)],
        crs='EPSG:4326',
    ).to_file(merit_dir / 'cat_pfaf_71_MERIT_Hydro_v07_Basins_v01.shp')
    gpd.GeoDataFrame(
        {
            'COMID': [71000092],
            'NextDownID': [0],
            'uparea': [120.0],
            'lengthkm': [5.0],
            'order': [4],
        },
        geometry=[LineString([(90.62, 23.22), (90.66, 23.24)])],
        crs='EPSG:4326',
    ).to_file(merit_dir / 'riv_pfaf_71_MERIT_Hydro_v07_Basins_v01.shp')

    return {
        'river_networks_dir': river_dir,
        'cache_dir': cache_dir,
        'dem_hs': dem_hs,
        'dem_mh': dem_mh,
        'hydrorivers_shp': hr_shp,
        'hydrobasins_dir': hb_dir,
        'merit_basins_dir': merit_dir,
    }


def _fake_requests_get(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: float | None = None,  # noqa: ARG001
    **kwargs: object,  # noqa: ARG001
) -> mock.MagicMock:
    """Hermetic HTTP GET responder for Open-Meteo, GEOGLOWS, and FloodHub."""
    today = datetime.now(UTC)
    resp = mock.MagicMock()
    resp.status_code = _HTTP_OK
    resp.raise_for_status.return_value = None
    prm = params or {}
    payload: dict[str, Any] = {'floodStatuses': []}

    if 'open-meteo.com' in url or '/v1/flood' in url:
        if 'start_date' in prm:
            years = list(range(1984, 2024))
            payload = {
                'latitude': float(prm.get('latitude', 23.875)),
                'longitude': float(prm.get('longitude', 89.875)),
                'daily': {
                    'time': [f'{yr}-07-15' for yr in years],
                    'river_discharge': [
                        1800.0 + 80.0 * (yr - 1984) for yr in years
                    ],
                },
            }
        else:
            days = [
                (today + timedelta(days=d)).strftime('%Y-%m-%d')
                for d in range(15)
            ]
            payload = {
                'daily': {
                    'time': days,
                    'river_discharge': [2250.0 + 100.0 * d for d in range(15)],
                    'river_discharge_mean': [
                        2250.0 + 100.0 * d for d in range(15)
                    ],
                    'river_discharge_median': [
                        2200.0 + 100.0 * d for d in range(15)
                    ],
                    'river_discharge_max': [
                        2900.0 + 130.0 * d for d in range(15)
                    ],
                    'river_discharge_min': [
                        1800.0 + 80.0 * d for d in range(15)
                    ],
                    'river_discharge_p25': [
                        2000.0 + 90.0 * d for d in range(15)
                    ],
                    'river_discharge_p75': [
                        2500.0 + 110.0 * d for d in range(15)
                    ],
                    'river_discharge_member01': [
                        1800.0 + 80.0 * d for d in range(15)
                    ],
                    'river_discharge_member02': [
                        2900.0 + 130.0 * d for d in range(15)
                    ],
                }
            }
    elif '/getriverid' in url:
        payload = {'river_id': 720010511}
    elif '/forecaststats/' in url:
        base_day = today.replace(hour=0, minute=0, second=0, microsecond=0)
        steps = 15 * 8
        extra_ts = (base_day + timedelta(hours=1)).strftime(
            '%Y-%m-%dT%H:%M:%S+00:00'
        )
        datetimes = [
            (base_day + timedelta(hours=3 * s)).strftime(
                '%Y-%m-%dT%H:%M:%S+00:00'
            )
            for s in range(steps)
        ] + [extra_ts]
        payload = {
            'datetime': datetimes,
            'flow_med': [2100.0 + 12.0 * s for s in range(steps)] + [''],
            'flow_avg': [2150.0 + 12.0 * s for s in range(steps)] + [''],
            'flow_min': [1750.0 + 9.0 * s for s in range(steps)] + [''],
            'flow_25p': [1950.0 + 10.5 * s for s in range(steps)] + [''],
            'flow_75p': [2400.0 + 13.0 * s for s in range(steps)] + [''],
            'flow_max': [2750.0 + 15.0 * s for s in range(steps)] + [''],
            'high_res': [2120.0 + 11.0 * s for s in range(steps)] + [''],
            'ensemble_01': [1750.0 + 9.0 * s for s in range(steps)] + [''],
            'ensemble_02': [2750.0 + 15.0 * s for s in range(steps)] + [''],
        }
    elif '/returnperiods/' in url:
        payload = {
            'return_period_2': 1800.0,
            'return_period_5': 2400.0,
            'return_period_10': 2900.0,
            'return_period_20': 3500.0,
            'return_period_50': 4200.0,
            'return_period_100': 4900.0,
        }
    elif 'gauges:queryGaugeForecasts' in url:
        gid = str(prm.get('gaugeIds') or 'hybas_7120012340')
        payload = {
            'forecasts': {
                gid: {
                    'forecasts': [
                        {
                            'issuedTime': today.strftime('%Y-%m-%dT00:00:00Z'),
                            'forecastRanges': [
                                {
                                    'forecastStartTime': (
                                        today + timedelta(days=d)
                                    ).strftime('%Y-%m-%dT00:00:00Z'),
                                    'forecastEndTime': (
                                        today + timedelta(days=d + 1)
                                    ).strftime('%Y-%m-%dT00:00:00Z'),
                                    'value': 1950.0 + 120.0 * d,
                                }
                                for d in range(7)
                            ],
                        }
                    ]
                }
            }
        }
    elif 'gaugeModels:batchGet' in url:
        payload = {
            'gaugeModels': [
                {
                    'gaugeValueUnit': 'CUBIC_METERS_PER_SECOND',
                    'thresholds': {
                        'warningLevel': 1800.0,
                        'dangerLevel': 2400.0,
                        'extremeDangerLevel': 3500.0,
                    },
                }
            ]
        }

    resp.json.return_value = payload
    return resp


def _fake_requests_post(
    url: str,  # noqa: ARG001
    json: dict[str, Any] | None = None,  # noqa: ARG001
    timeout: float | None = None,  # noqa: ARG001
    **kwargs: object,  # noqa: ARG001
) -> mock.MagicMock:
    """Hermetic HTTP POST responder for FloodHub area gauge search."""
    today = datetime.now(UTC)
    resp = mock.MagicMock()
    resp.status_code = _HTTP_OK
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        'floodStatuses': [
            {
                'gaugeId': 'hybas_4120012340',
                'gaugeLocation': {'latitude': 23.88, 'longitude': 89.88},
                'severity': 'NO_FLOODING',
                'forecastTrend': 'STEADY',
                'issuedTime': today.strftime('%Y-%m-%dT00:00:00Z'),
                'qualityVerified': True,
                'source': 'HYBAS',
            }
        ]
    }
    return resp


def _enter_hermetic_maas_context(
    stack: ExitStack,
    fixtures: dict[str, Any],
) -> None:
    """Patch config paths and HTTP session boundary onto `stack`."""
    import frontend.delineator as _delineator  # noqa: PLC0415

    dem_hs = fixtures['dem_hs']
    dem_mh = fixtures['dem_mh']
    hydro_paths = {
        'hydrorivers_shp': fixtures['hydrorivers_shp'],
        'hydrobasins_dir': fixtures['hydrobasins_dir'],
        'merit_basins_dir': fixtures['merit_basins_dir'],
        'merit_rivers_dir': fixtures['merit_basins_dir'],
        'merit_catchments_dir': fixtures['merit_basins_dir'],
    }
    test_cfg = MaaSConfig(
        cache_dir=fixtures['cache_dir'],
        river_networks_dir=fixtures['river_networks_dir'],
        floodhub_api_key='test-key',
    )
    stack.enter_context(
        mock.patch.object(
            _frontend_config,
            'RIVER_NETWORKS_DIR',
            fixtures['river_networks_dir'],
        )
    )
    stack.enter_context(
        mock.patch.object(_frontend_config, 'CACHE_DIR', fixtures['cache_dir'])
    )
    stack.enter_context(
        mock.patch.object(
            _frontend_config,
            'FLOODHUB_API_KEY_FILE',
            fixtures['cache_dir'] / 'missing_floodhub_api_key',
        )
    )
    stack.enter_context(
        mock.patch.object(
            maas_live_status,
            'load_default_floodhub_key',
            return_value='',
        )
    )
    stack.enter_context(
        mock.patch.object(
            maas_live_status,
            '_submit_worker_locked',
            return_value=mock.MagicMock(),
        )
    )
    stack.enter_context(
        mock.patch.dict(
            _frontend_config.DEM_TILE_LOCATIONS,
            {'hydrosheds_90m': (dem_hs,), 'merit_hydro_90m': (dem_mh,)},
        )
    )
    for target_mod in (_frontend_config, _delineator):
        stack.enter_context(
            mock.patch.object(
                target_mod,
                'resolve_dem_tiles_dir',
                side_effect=lambda dem_id='hydrosheds_90m': (
                    dem_mh if 'merit' in str(dem_id) else dem_hs
                ),
            )
        )
        stack.enter_context(
            mock.patch.object(
                target_mod,
                'resolve_hydrography_paths',
                return_value=hydro_paths,
            )
        )
    stack.enter_context(
        mock.patch.object(maas_engine, 'get_maas_config', return_value=test_cfg)
    )
    stack.enter_context(
        mock.patch('requests.Session.get', side_effect=_fake_requests_get)
    )
    stack.enter_context(
        mock.patch('requests.Session.post', side_effect=_fake_requests_post)
    )
    maas_engine.reset_maas_engine()
    shutdown_live_status_executor(wait=True)
    clear_live_status_cache(None)
    reset_maas_network_caches()
    reset_delineator_caches()
    reset_river_indexer_caches()
    clear_pyramid_load_cache()
    clear_snap_index_cache()


@pytest.mark.unit
class TestMaaSWatershedAndAdapter(unittest.TestCase):
    """Tests watershed polygon generation and `maas_engine` delegation."""

    _tmp_dir: tempfile.TemporaryDirectory[str]
    _stack: ExitStack

    @classmethod
    def setUpClass(cls) -> None:
        """Provision synthetic hydrography and pyramid fixtures."""
        super().setUpClass()
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._stack = ExitStack()
        fixtures = _build_synthetic_maas_fixtures(Path(cls._tmp_dir.name))
        _enter_hermetic_maas_context(cls._stack, fixtures)

    @classmethod
    def tearDownClass(cls) -> None:
        """Clean up synthetic fixtures and reset caches."""
        cls._stack.close()
        maas_engine.reset_maas_engine()
        shutdown_live_status_executor(wait=True)
        clear_live_status_cache(None)
        reset_maas_network_caches()
        reset_delineator_caches()
        reset_river_indexer_caches()
        clear_pyramid_load_cache()
        clear_snap_index_cache()
        cls._tmp_dir.cleanup()
        super().tearDownClass()

    def test_get_maas_watershed_polygon_glofas(self) -> None:
        """Verify GloFAS 0.05-deg cell watershed polygon."""
        feat = maas_engine.get_maas_watershed_polygon(
            23.23, 90.64, fabric='glofas_cell'
        )
        assert feat.get('type') == 'Feature'
        geom = feat.get('geometry', {})
        assert geom.get('type') == 'Polygon'
        assert len(geom.get('coordinates', [[]])[0]) == _POLYGON_RING_LEN
        props = feat.get('properties', {})
        assert props.get('fabric') == 'glofas_cell'
        assert props.get('area_km2', 0) > 0

    def test_get_maas_watershed_polygon_merit_and_hydroatlas(self) -> None:
        """Verify MERIT-Basins and HydroATLAS watershed polygons."""
        feat = maas_engine.get_maas_watershed_polygon(
            23.23, 90.64, fabric='merit_reach', river_id=71000092
        )
        assert feat.get('type') == 'Feature'
        assert feat.get('properties', {}).get('fabric') == 'merit_reach'

        unit_feat = maas_engine.get_maas_watershed_polygon(
            40.45, -86.95, fabric='hydroatlas_unit'
        )
        assert unit_feat.get('type') == 'Feature'
        assert (
            unit_feat.get('properties', {}).get('fabric') == 'hydroatlas_unit'
        )

        full_feat = maas_engine.get_maas_watershed_polygon(
            40.45, -86.95, fabric='hydroatlas_full'
        )
        assert full_feat.get('type') == 'Feature'
        assert (
            full_feat.get('properties', {}).get('fabric') == 'hydroatlas_full'
        )

        # Missing merit-hydro vector shapefiles must raise ValueError loudly
        # rather than silently substituting a different hydrofabric.
        with (
            mock.patch(
                'frontend.maas_viewer.viewer.get_vector_delineator',
                return_value=None,
            ),
            mock.patch(
                'frontend.delineator.get_vector_delineator',
                return_value=None,
            ),
            pytest.raises(ValueError, match='merit-hydro'),
        ):
            maas_engine.get_maas_watershed_polygon(
                40.45, -86.95, fabric='merit_reach', river_id=999999999
            )


@pytest.mark.unit
class TestMaaSContracts(unittest.TestCase):
    """Deterministic tests for `maas` and `frontend.maas_viewer` contracts."""

    @staticmethod
    def _iso(dt: datetime) -> str:
        return dt.strftime('%Y-%m-%dT%H:%M:%SZ')

    def _issue(
        self,
        issued: datetime,
        starts: list[datetime],
        values: list[Any],
    ) -> dict[str, Any]:
        return {
            'issuedTime': self._iso(issued),
            'forecastRanges': [
                {
                    'forecastStartTime': self._iso(s),
                    'forecastEndTime': self._iso(s + timedelta(days=1)),
                    'value': v,
                }
                for s, v in zip(starts, values, strict=False)
            ],
        }

    def test_parse_finite_float_rejects_nan_strings(self) -> None:
        """Verify NaN, Inf, and non-numeric strings return None."""
        for bad in (
            'NaN',
            'nan',
            'inf',
            '-Infinity',
            '',
            None,
            'abc',
            float('nan'),
        ):
            assert parse_finite_float(bad) is None, repr(bad)
        assert parse_finite_float('1.5') == 1.5
        assert parse_finite_float(2) == 2.0

    def test_estimate_return_period_years_consistent_with_levels(self) -> None:
        """Verify return-period interpolation agrees with exceedance ranks."""
        rps = {
            'return_period_2': 47.7,
            'return_period_5': 127.2,
            'return_period_20': 298.6,
            'status': 'live',
        }
        for below in (0.0, 0.6, 47.0, None):
            assert estimate_return_period_years(below, rps) is None
        assert (
            estimate_return_period_years(100.0, {'return_period_2': 50.0})
            is None
        )
        assert estimate_return_period_years(47.7, rps) == 2.0
        assert estimate_return_period_years(127.2, rps) == 5.0
        assert estimate_return_period_years(298.6, rps) == 20.0
        rp_mid = estimate_return_period_years(200.0, rps)
        assert rp_mid is not None
        assert 5.0 < rp_mid < 20.0
        rp_high = estimate_return_period_years(400.0, rps)
        assert rp_high is not None
        assert rp_high > 20.0
        assert estimate_return_period_years(1e9, rps) == 1000.0
        for q in (60.0, 150.0, 320.0):
            rank = classify_exceedance(q, rps)['rank']
            rp_est = estimate_return_period_years(q, rps)
            assert rp_est is not None
            assert rp_est >= {1: 2.0, 2: 5.0, 3: 20.0}[rank]

    def test_consensus_row_and_reach_exceedance_summary(self) -> None:
        """Verify live vs unavailable model consensus and reach exceedance."""
        rps = {
            'return_period_2': 0.5,
            'return_period_5': 1.0,
            'return_period_20': 2.0,
            'status': 'computed',
        }
        live = build_consensus_row(
            'geoglows',
            'live',
            58.0,
            '2026-09-30',
            rps,
            'src',
            'High',
            available=True,
        )
        assert live['risk_level'] == 'EXTREME'
        unavail = build_consensus_row(
            'geoglows',
            'unavailable',
            None,
            None,
            rps,
            'src',
            'N/A',
            available=False,
        )
        assert unavail['risk_level'] == 'UNKNOWN'
        assert unavail['exceedance_rank'] is None
        assert unavail['exceedance_label'] is None

        today = datetime.now(UTC)

        def forecast(status: str, key: str, value: float) -> dict[str, Any]:
            days = [
                (today + timedelta(days=i)).strftime('%Y-%m-%d')
                for i in range(3)
            ]
            return {
                'available': status == 'live',
                'status': status,
                'data': [{'time': d, key: value} for d in days],
            }

        geoglows_unavail = {
            'available': False,
            'status': 'unavailable',
            'data': [],
        }
        summary = reach_exceedance_summary(
            forecast('live', 'discharge_deterministic', 0.2),
            rps,
            geoglows_unavail,
            rps,
        )
        assert summary['governing_model'] == 'glofas'
        assert summary['rank'] == 0
        assert summary['excluded_models'] == ['geoglows']
        assert summary['glofas_reference'] == 'control'
        assert summary['per_model']['glofas']['reference'] == 'control'

    def test_floodhub_client_skips_nan_and_returns_unavailable(self) -> None:
        """Verify FloodHubClient skips NaN issues and never fabricates data."""
        now = datetime.now(UTC)
        gid = 'TEST_FH_GAUGE'
        starts = [now + timedelta(days=d) for d in range(3)]
        finite = self._issue(
            now - timedelta(hours=6), starts, [10.0, 20.5, 30.25]
        )
        nan_issue = self._issue(
            now - timedelta(hours=1), starts, ['NaN', 'NaN', 'NaN']
        )
        thresholds = {
            'warningLevel': 12.0,
            'dangerLevel': 'NaN',
            'extremeDangerLevel': 30.0,
        }

        session = mock.MagicMock()

        def fake_get(
            url: str,
            params: dict[str, Any] | None = None,  # noqa: ARG001
            timeout: float = 12.0,  # noqa: ARG001
            **_kwargs: object,
        ) -> mock.MagicMock:
            resp = mock.MagicMock()
            resp.status_code = _HTTP_OK
            if 'gauges:queryGaugeForecasts' in url:
                resp.json.return_value = {
                    'forecasts': {gid: {'forecasts': [finite, nan_issue]}}
                }
            elif 'gaugeModels:batchGet' in url:
                resp.json.return_value = {
                    'gaugeModels': [
                        {
                            'gaugeValueUnit': 'CUBIC_METERS_PER_SECOND',
                            'thresholds': thresholds,
                        }
                    ]
                }
            return resp

        session.get.side_effect = fake_get
        client = FloodHubClient(api_key='test-key', session=session)
        res = client.fetch_forecast(gid, now_utc=now)
        assert res['status'] == 'live'
        assert res['nan_issues_skipped'] == 1
        assert [p['discharge'] for p in res['data']] == [10.0, 20.5, 30.25]
        assert res['thresholds'] == {
            'warning_2yr': 12.0,
            'danger_5yr': None,
            'extreme_20yr': 30.0,
        }

        all_nan = [
            self._issue(now - timedelta(hours=h), starts, ['NaN'] * 3)
            for h in (12, 6, 1)
        ]
        session.get.side_effect = lambda url, **_kw: mock.MagicMock(
            status_code=_HTTP_OK,
            json=mock.MagicMock(
                return_value={'forecasts': {gid: {'forecasts': all_nan}}}
                if 'queryGaugeForecasts' in url
                else {'gaugeModels': []}
            ),
        )
        res_nan = client.fetch_forecast(gid, now_utc=now)
        assert not res_nan['available']
        assert res_nan['status'] == 'unavailable'
        assert res_nan['data'] == []
        assert res_nan['nan_issues_skipped'] == 3

    def test_maas_viewer_render_forecast_view(self) -> None:
        """Verify MaaSViewer renders forecasts by mocking HTTP boundary."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = MaaSConfig(
                cache_dir=tmp_path / 'cache',
                river_networks_dir=tmp_path / 'river_networks',
                floodhub_api_key='test-key',
            )
            with (
                mock.patch(
                    'requests.Session.get', side_effect=_fake_requests_get
                ),
                mock.patch(
                    'requests.Session.post', side_effect=_fake_requests_post
                ),
            ):
                viewer = MaaSViewer(cfg)
                view = viewer.render_forecast_view(
                    38.6270,
                    -90.1994,
                    gauge_id='hybas_7120012340',
                    requested_models=['floodhub', 'glofas', 'geoglows'],
                )
                assert set(view['models']) == {'floodhub', 'glofas', 'geoglows'}
                assert [r['model'] for r in view['consensus']] == [
                    'floodhub',
                    'glofas',
                    'geoglows',
                ]
                assert 'overall_risk_level' in view['flood_summary']
                timeline = view['timeline']
                assert len(timeline['dates']) > 0
                for key, series in timeline['series'].items():
                    assert 'central' in series, key
                    assert len(series['central']) == len(timeline['dates']), key
                assert 'status' in timeline


@pytest.mark.integration
class TestMaaSServerEndpoints(unittest.TestCase):
    """Integration tests for `/api/maas/*` HTTP endpoints."""

    _tmp_dir: tempfile.TemporaryDirectory[str]
    _stack: ExitStack
    server: ThreadingHTTPServer
    port: int
    thread: threading.Thread

    @classmethod
    def setUpClass(cls) -> None:
        """Provision synthetic pyramids, mock HTTP, and start test server."""
        super().setUpClass()
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp_dir.cleanup)
        cls._stack = ExitStack()
        cls.addClassCleanup(cls._stack.close)
        fixtures = _build_synthetic_maas_fixtures(Path(cls._tmp_dir.name))
        _enter_hermetic_maas_context(cls._stack, fixtures)

        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), OpenHydroNetHandler)
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, daemon=True
        )
        cls.thread.start()
        time.sleep(0.05)

    @classmethod
    def tearDownClass(cls) -> None:
        """Shut down test server and clean up synthetic fixtures."""
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5.0)
        maas_engine.reset_maas_engine()
        shutdown_live_status_executor(wait=True)
        clear_live_status_cache(None)
        reset_maas_network_caches()
        reset_delineator_caches()
        reset_river_indexer_caches()
        clear_pyramid_load_cache()
        clear_snap_index_cache()
        super().tearDownClass()

    def _get(
        self, path: str, timeout: float = 30.0
    ) -> tuple[int, dict[str, Any]]:
        url = f'http://127.0.0.1:{self.port}{path}'
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.status, json.loads(resp.read().decode('utf-8'))

    def test_api_maas_models(self) -> None:
        """Verify GET /api/maas/models returns all 3 model providers."""
        status, data = self._get('/api/maas/models')
        assert status == _HTTP_OK
        assert 'models' in data
        model_ids = [m['id'] for m in data['models']]
        assert model_ids == ['floodhub', 'glofas', 'geoglows']

    def test_api_maas_gauges(self) -> None:
        """Verify GET /api/maas/gauges queries FloodHub with standard bbox."""
        status, data = self._get(
            '/api/maas/gauges'
            '?min_lat=22.0&min_lon=88.0&max_lat=25.5&max_lon=91.5'
        )
        assert status == _HTTP_OK
        assert data['count'] == 1

        with mock.patch(
            'frontend.server.fetch_floodhub_gauges_bbox',
            return_value=[{'gauge_id': 'hybas_4120012340'}],
        ) as spy_gauges:
            status_bbox, data_bbox = self._get(
                '/api/maas/gauges?bbox=88.0,22.0,91.5,25.5'
            )
        assert status_bbox == _HTTP_OK
        assert data_bbox['count'] == 1
        spy_gauges.assert_called_once_with(22.0, 88.0, 25.5, 91.5)

    def test_api_maas_reaches(self) -> None:
        """Verify GET /api/maas/reaches resolves reaches and HYRIV_ routing."""
        status, data = self._get('/api/maas/reaches?lat=23.875&lon=89.875')
        assert status == _HTTP_OK
        assert 'glofas' in data
        assert 'geoglows' in data

        fake_fetcher = mock.MagicMock()
        fake_fetcher.resolve_reaches.return_value = {
            'glofas': {},
            'geoglows': {},
        }
        with mock.patch(
            'frontend.server.get_maas_fetcher', return_value=fake_fetcher
        ):
            status_hyriv, _ = self._get(
                '/api/maas/reaches?lat=23.875&lon=89.875&river_id=HYRIV_40001'
            )
        assert status_hyriv == _HTTP_OK
        assert fake_fetcher.resolve_reaches.call_args.kwargs['river_id'] is None
        assert (
            fake_fetcher.resolve_reaches.call_args.kwargs['reach_id']
            == 'HYRIV_40001'
        )

    def test_api_maas_watershed(self) -> None:
        """Verify GET /api/maas/watershed returns GeoJSON polygon."""
        status, data = self._get(
            '/api/maas/watershed?lat=23.23&lon=90.64&fabric=glofas_cell'
        )
        assert status == _HTTP_OK
        assert data.get('type') == 'Feature'
        assert data.get('properties', {}).get('fabric') == 'glofas_cell'

    def test_api_maas_forecast_http_boundary_mocked(self) -> None:
        """Verify GET /api/maas/forecast with HTTP boundary mocking."""
        status, data = self._get(
            '/api/maas/forecast'
            '?lat=32.756&lon=-117.252&gauge_id=hybas_7120012340'
        )
        assert status == _HTTP_OK
        assert set(data['models']) == {'floodhub', 'glofas', 'geoglows'}
        assert [r['model'] for r in data['consensus']] == [
            'floodhub',
            'glofas',
            'geoglows',
        ]
        assert 'glofas' in data['timeline']['series']
        tl_dates = data['timeline']['dates']
        gl_tl = data['timeline']['series']['glofas']
        assert gl_tl['cadence'] == 'daily'
        assert 'deterministic' in gl_tl
        assert 'median' in gl_tl
        assert 'members' in gl_tl
        assert set(gl_tl['members']) == {'member01', 'member02'}
        expected_glofas_days = 15
        expected_geoglows_steps = 120
        expected_floodhub_days = 7
        assert (
            sum(v is not None for v in gl_tl['deterministic'])
            == expected_glofas_days
        )
        assert gl_tl['deterministic'][0] == pytest.approx(2250.0)
        assert gl_tl['median'][0] == pytest.approx(2200.0)
        assert gl_tl['members']['member01'][0] == pytest.approx(1800.0)
        assert gl_tl['members']['member02'][0] == pytest.approx(2900.0)
        gg_tl = data['timeline']['series']['geoglows']
        assert gg_tl['cadence'] == '3-hourly'
        assert (
            sum(v is not None for v in gg_tl['central'])
            == expected_geoglows_steps
        )
        assert gg_tl['central'][0] == pytest.approx(2100.0)
        assert gg_tl['mean'][0] == pytest.approx(2150.0)
        assert gg_tl['deterministic'][0] == pytest.approx(2120.0)
        assert set(gg_tl['members']) == {'member01', 'member02'}
        assert gg_tl['members']['member01'][0] == pytest.approx(1750.0)
        assert gg_tl['members']['member02'][0] == pytest.approx(2750.0)
        fh_tl = data['timeline']['series']['floodhub']
        assert fh_tl['cadence'] == 'daily'
        assert (
            sum(v is not None for v in fh_tl['central'])
            == expected_floodhub_days
        )
        assert fh_tl['central'][0] == pytest.approx(1950.0)
        for idx, ts in enumerate(tl_dates):
            if not ts.endswith('T00:00:00Z'):
                assert gl_tl['deterministic'][idx] is None
                assert fh_tl['central'][idx] is None
                assert gg_tl['central'][idx] is not None

        status_sub, data_sub = self._get(
            '/api/maas/forecast?lat=32.756&lon=-117.252&models=glofas,geoglows'
        )
        assert status_sub == _HTTP_OK
        assert [r['model'] for r in data_sub['consensus']] == [
            'glofas',
            'geoglows',
        ]

    def test_api_maas_forecast_glofas_reference_query_param(self) -> None:
        """Verify `glofas_reference` switches the GloFAS series end-to-end."""
        expected_first = {'control': 2250.0, 'median': 2200.0, 'mean': 2250.0}
        for ref, first_value in expected_first.items():
            status, data = self._get(
                '/api/maas/forecast?lat=32.756&lon=-117.252&models=glofas'
                f'&glofas_reference={ref}'
            )
            assert status == _HTTP_OK
            assert data['glofas_reference']['key'] == ref
            gl_tl = data['timeline']['series']['glofas']
            assert gl_tl['reference'] == ref
            assert gl_tl['central'][0] == pytest.approx(first_value)
            gl_row = next(
                r for r in data['consensus'] if r['model'] == 'glofas'
            )
            assert gl_row['reference'] == ref
            assert data['reach_exceedance']['glofas_reference'] == ref
            # The consensus peak equals the maximum of the plotted central line.
            central_max = max(v for v in gl_tl['central'] if v is not None)
            assert gl_row['peak_flow'] == pytest.approx(central_max)
            assert data['reach_exceedance']['per_model']['glofas'][
                'peak_flow'
            ] == pytest.approx(central_max)

        status_default, data_default = self._get(
            '/api/maas/forecast?lat=32.756&lon=-117.252&models=glofas'
        )
        assert status_default == _HTTP_OK
        assert data_default['glofas_reference']['key'] == 'control'

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            self._get(
                '/api/maas/forecast?lat=32.756&lon=-117.252&models=glofas'
                '&glofas_reference=p75'
            )
        assert exc_info.value.code == _HTTP_BAD_REQUEST
        error_payload = json.loads(exc_info.value.read().decode('utf-8'))
        assert 'glofas_reference' in error_payload['error']

    def test_consensus_timeline_strict_validation_and_no_fallback(self) -> None:
        """Verify timeline alignment never imputes and validates inputs."""
        gl_fc = {
            'status': 'live',
            'data': [
                {
                    'time': '2026-04-01',
                    'discharge_deterministic': None,
                    'discharge_median': 9.0,
                    'discharge_mean': 9.5,
                    'discharge_p25': 8.0,
                    'discharge_p75': 11.0,
                    'discharge_min': 7.0,
                    'discharge_max': 12.0,
                },
                {
                    'time': '2026-04-02',
                    'discharge_deterministic': 10.5,
                    'discharge_median': 10.0,
                    'discharge_mean': 10.2,
                    'discharge_p25': 9.0,
                    'discharge_p75': 11.5,
                    'discharge_min': 8.0,
                    'discharge_max': 13.0,
                },
            ],
            'ensemble_members': {
                'member01': [7.0, 8.0],
                'member02': [None, None],
            },
        }
        tl = build_aligned_timeline(
            ['glofas'], None, fh_is_q=True, gl_fc=gl_fc, gg_fc=None
        )
        gl_s = tl['series']['glofas']
        assert gl_s['deterministic'] == [None, 10.5]
        assert gl_s['median'] == [9.0, 10.0]
        assert set(gl_s['members']) == {'member01', 'member02'}
        assert gl_s['members']['member02'] == [None, None]

        # Shorter member arrays align their common prefix and pad with None
        short_len_fc = {
            **gl_fc,
            'ensemble_members': {'member01': [7.0]},
        }
        tl_short = build_aligned_timeline(
            ['glofas'], None, fh_is_q=True, gl_fc=short_len_fc, gg_fc=None
        )
        assert tl_short['series']['glofas']['members']['member01'] == [
            7.0,
            None,
        ]

        # Valid ISO-8601 timezone offsets normalize to UTC
        tz_fc = {
            'status': 'live',
            'data': [{**gl_fc['data'][0], 'time': '2026-10-15T03:00:00+02:00'}],
        }
        tl_tz = build_aligned_timeline(
            ['glofas'], None, fh_is_q=True, gl_fc=tz_fc, gg_fc=None
        )
        assert tl_tz['dates'] == ['2026-10-15T01:00:00Z']

        # Malformed timestamps or non-string values must raise an error
        for bad_time in (
            '2026-10-15+02:00',
            '2026-10-15T03',
            'not a date at all!!',
            1760497200,
        ):
            bad_ts_fc = {
                'status': 'live',
                'data': [{**gl_fc['data'][0], 'time': bad_time}],
            }
            with pytest.raises((ValueError, TypeError), match='timestamp'):
                build_aligned_timeline(
                    ['glofas'], None, fh_is_q=True, gl_fc=bad_ts_fc, gg_fc=None
                )

    def test_api_maas_network_telescoping_all_models(self) -> None:
        """Verify GET /api/maas/network returns features for all 3 models."""
        for model in ('floodhub', 'glofas', 'geoglows'):
            status, data = self._get(
                f'/api/maas/network?model={model}&bbox=88.0,22.0,91.5,25.5&zoom=8'
            )
            assert status == _HTTP_OK
            assert data.get('type') == 'FeatureCollection'
            assert (data.get('properties') or {}).get('model') == model
            assert len(data.get('features') or []) > 0

    def test_api_maas_cross_network_reach_matching(self) -> None:
        """Verify 3-way cross-network reach snapping across pyramids."""
        for src_net in ('glofas', 'geoglows', 'floodhub'):
            status, data = self._get(
                '/api/maas/forecast'
                f'?lat=23.875&lon=89.875&network={src_net}'
                '&upstream_area_km2=1480000'
            )
            assert status == _HTTP_OK
            vs = data.get('virtual_station') or {}
            gl_area = (vs.get('glofas_cell') or {}).get(
                'upstream_area_km2'
            ) or 0
            gg_area = (vs.get('geoglows_reach') or {}).get(
                'upstream_area_km2'
            ) or 0
            fh_gauge = (vs.get('floodhub_gauge') or {}).get('gauge_id')
            fh_area = (vs.get('floodhub_gauge') or {}).get(
                'upstream_area_km2'
            ) or 0
            assert gl_area > _MIN_CROSS_NETWORK_AREA_KM2
            assert gg_area > _MIN_CROSS_NETWORK_AREA_KM2
            assert fh_gauge == 'hybas_4120012340'
            assert fh_area > _MIN_CROSS_NETWORK_AREA_KM2

        # Also verify snapping when upstream_area_km2 is omitted
        status_no_area, data_no_area = self._get(
            '/api/maas/forecast?lat=23.875&lon=89.875&network=geoglows'
        )
        assert status_no_area == _HTTP_OK
        reaches_no_area = data_no_area.get('reaches') or {}
        assert (reaches_no_area.get('floodhub') or {}).get(
            'gauge_id'
        ) == 'hybas_4120012340'
        assert (
            (reaches_no_area.get('glofas') or {}).get('upstream_area_km2') or 0
        ) > _MIN_CROSS_NETWORK_AREA_KM2

    def test_maas_multi_hydrofabric_ui_controls_present(self) -> None:
        """Verify multi-hydrofabric and ensemble UI hooks in index.html."""
        html_path = (
            Path(__file__).resolve().parents[1] / 'static' / 'index.html'
        )
        html_text = html_path.read_text(encoding='utf-8')
        assert 'selectedMaaSMapModels' in html_text
        assert 'toggleMaaSMapModel' in html_text
        assert 'updateMaaSSnappedReachMarkers' in html_text
        assert 'maasModelSubLayers' in html_text
        assert 'maasGlofasEnsembleEnabled' in html_text
        assert 'toggleMaaSGlofasEnsemble' in html_text
        assert 'appendMaaSGlofasEnsembleDatasets' in html_text
        assert 'maasGlofasRangeEnabled' in html_text
        assert 'toggleMaaSGlofasRange' in html_text
        assert 'appendMaaSGlofasRangeDatasets' in html_text
        assert 'maasGlofasSubmenuHtml' in html_text
        assert 'maasGeoglowsEnsembleEnabled' in html_text
        assert 'toggleMaaSGeoglowsEnsemble' in html_text
        assert 'appendMaaSGeoglowsEnsembleDatasets' in html_text
        assert 'maasGeoglowsRangeEnabled' in html_text
        assert 'toggleMaaSGeoglowsRange' in html_text
        assert 'appendMaaSGeoglowsRangeDatasets' in html_text
        assert 'maasGeoglowsSubmenuHtml' in html_text
        assert 'overrideMaaSModelReach' in html_text
        assert 'findNearestMaaSFeatureForModel' in html_text
        assert 'applyMaaSModelOverrideToData' in html_text
        assert 'toggleMaaSMovingModel' in html_text
        assert 'draggable: canMoveModelDots' in html_text
        assert 'drawMaaSThresholdMarkerShape' in html_text
        assert 'providerList.flatMap' in html_text

    def test_live_network_status_coloring(self) -> None:
        """Verify live flow percentile bins and exceedance rank coloring."""
        m_low = compute_live_flow_metrics(2.0, q2=200.0, q5=350.0, q20=600.0)
        assert m_low['flow_percentile'] < _EXPECTED_NORMAL_MIN_PCT
        assert m_low['exceedance_rank'] == 0

        m_norm = compute_live_flow_metrics(57.0, q2=200.0, q5=350.0, q20=600.0)
        assert m_norm['flow_percentile'] >= _EXPECTED_NORMAL_MIN_PCT
        assert m_norm['flow_percentile'] < _EXPECTED_NORMAL_MAX_PCT
        assert m_norm['exceedance_rank'] == 0

        m_high = compute_live_flow_metrics(150.0, q2=200.0, q5=350.0, q20=600.0)
        assert m_high['flow_percentile'] >= _EXPECTED_NORMAL_MAX_PCT
        assert m_high['flow_percentile'] < _EXPECTED_HIGH_MAX_PCT
        assert m_high['exceedance_rank'] == 0

        m_warn = compute_live_flow_metrics(240.0, q2=200.0, q5=350.0, q20=600.0)
        assert m_warn['flow_percentile'] >= _EXPECTED_WARN_MIN_PCT
        assert m_warn['exceedance_rank'] == 1

        m_danger = compute_live_flow_metrics(
            400.0, q2=200.0, q5=350.0, q20=600.0
        )
        assert m_danger['flow_percentile'] >= _EXPECTED_DANGER_MIN_PCT
        assert m_danger['exceedance_rank'] == 2

        m_ext = compute_live_flow_metrics(650.0, q2=200.0, q5=350.0, q20=600.0)
        assert m_ext['flow_percentile'] >= _EXPECTED_EXTREME_MIN_PCT
        assert m_ext['exceedance_rank'] == 3

        m_rp100 = compute_live_flow_metrics(
            1100.0, q2=200.0, q5=350.0, q20=600.0, q100=950.0
        )
        assert m_rp100['exceedance_rank'] == 4
        assert m_rp100['flow_percentile'] >= _EXPECTED_RP100_MIN_PCT

    def test_live_network_status_enrichment_and_rp_lookup(self) -> None:
        """Verify live FloodHub extraction, GEOGLOWS/GloFAS OWS, and RPs."""
        m_warn = compute_live_flow_metrics(240.0, q2=200.0, q5=350.0, q20=600.0)
        now_ref = datetime(2026, 10, 8, 12, 0, tzinfo=UTC)
        ranges = [
            {
                'forecastStartTime': '2026-10-08T00:00:00Z',
                'forecastEndTime': '2026-10-09T00:00:00Z',
                'value': 120.0,
            },
            {
                'forecastStartTime': '2026-10-12T00:00:00Z',
                'forecastEndTime': '2026-10-13T00:00:00Z',
                'value': 950.0,
            },
        ]
        parsed_fh = parse_floodhub_forecast_response(
            {
                'forecasts': {
                    'hybas_test': {
                        'forecasts': [
                            {
                                'issuedTime': '2026-10-08T06:00:00Z',
                                'forecastRanges': ranges,
                            }
                        ]
                    }
                }
            },
            {
                'gaugeModels': [
                    {
                        'gaugeId': 'hybas_test',
                        'gaugeValueUnit': 'CUBIC_METERS_PER_SECOND',
                        'thresholds': {
                            'warningLevel': 200.0,
                            'dangerLevel': 350.0,
                            'extremeDangerLevel': 600.0,
                        },
                    }
                ]
            },
            'hybas_test',
            now_utc=now_ref,
        )
        fh_entry = maas_live_status._extract_floodhub_entry_from_parsed(  # noqa: SLF001
            parsed_fh, now_ref
        )
        assert fh_entry is not None
        assert fh_entry['current_flow_m3s'] == pytest.approx(
            _EXPECTED_CURRENT_FH_FLOW
        )

        clear_live_status_cache(None)
        maas_live_status._STATE.live_status['geoglows']['760021611'] = m_warn  # noqa: SLF001
        feats = [
            {
                'type': 'Feature',
                'geometry': {
                    'type': 'LineString',
                    'coordinates': [[-90.0, 38.0], [-90.1, 38.1]],
                },
                'properties': {
                    'river_id': 760021611,
                    'upstream_area_km2': 50000.0,
                },
            }
        ]
        colored, pending = enrich_network_features_live(
            'geoglows', feats, trigger_fetch=False
        )
        assert colored == 1
        assert pending == 0
        assert feats[0]['properties']['exceedance_rank'] == 1
        assert (
            feats[0]['properties']['flow_percentile'] >= _EXPECTED_WARN_MIN_PCT
        )

        coarse_coords = [[89.5, 24.5], [89.875, 23.875]]
        fine_coords = [
            [89.5, 24.5],
            [89.62, 24.31],
            [89.74, 24.12],
            [89.875, 23.875],
        ]
        ows_grid = np.zeros((2700, 7200), dtype=np.uint8)
        r_idx = int((75.0 - 23.875) / 0.05)
        c_idx = int((89.875 - (-180.0)) / 0.05)
        ows_grid[r_idx, c_idx] = 2
        assert sample_glofas_ows_polyline(coarse_coords, ows_grid) == 2
        assert sample_glofas_ows_polyline(fine_coords, ows_grid) == 2

        rp_path = maas_live_status._find_geoglows_rp_file()  # noqa: SLF001
        assert rp_path is not None
        rp_info = lookup_cached_geoglows_return_periods(720010511, rp_path)
        assert rp_info is not None
        assert rp_info['return_period_2'] == pytest.approx(1800.0)


if __name__ == '__main__':
    unittest.main()
