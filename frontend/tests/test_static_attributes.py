# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the `frontend.static_attributes` adapter."""

from __future__ import annotations

import concurrent.futures
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import MappingProxyType
from typing import IO, Any
from unittest import mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
from shapely.geometry import box

import frontend.static_attributes as _static_attributes
from frontend.config import format_gcs_uri_config_hint
from frontend.static_attributes import (
    UnsupportedHydroATLASLevelError,
    build_attribute_card_payload,
    build_map_layer_geojson,
    build_schema_payload,
    card_payload_from_cache_entry,
    get_attributes_extractor,
    reset_attributes_extractor,
    resolve_app_static_extractor_paths,
    sanitize_for_json,
    zoom_to_hydroatlas_level,
)
from openhydronet.multimet.static_extractor import (
    CatchmentAttributes,
    StaticAttributesExtractor,
)

_EXPECTED_SUBBASIN_COUNT = 2
_EXPECTED_MIN_SCHEMA_ATTRS = 10
_EXPECTED_TEMP_C = 15.0
_EXPECTED_SLOPE_DEG = 15.0
_EXPECTED_ELEV_M = 500.0
_EXPECTED_LAND_COVER_CLASS = 2
_EXPECTED_TOTAL_AREA_KM2 = 100.0
_GCS_ENV_KEYS = (
    'HYDROATLAS_GDB_PATH',
    'ERA5_CLIMATE_CACHE_DIR',
    'ERA5_GRIDDED_ZARR_URI',
    'OPENHYDRONET_ERA5_ARCHIVE_URI',
    'OPENHYDRONET_HYDROATLAS_GCS_URI',
    'OPENHYDRONET_ERA5_CLIMATE_GCS_URI',
)


def build_synthetic_hydroatlas_fixtures(root: Path) -> tuple[Path, Path]:
    """Create synthetic HydroATLAS Level-12 GeoParquet and ERA5 fixtures.

    Args:
        root: Temporary directory root.

    Returns:
        Tuple of `(hydroatlas_dir, era5_climate_dir)`.
    """
    hydroatlas_dir = root / 'hydroatlas'
    subpoly_dir = hydroatlas_dir / 'subpolygons'
    subpoly_dir.mkdir(parents=True, exist_ok=True)

    hybas_ids = [7120000010, 7120000020]
    attr_df = pd.DataFrame(
        {
            'HYBAS_ID': hybas_ids,
            'NEXT_DOWN': [7120000020, 0],
            'SUB_AREA': [1200.0, 1100.0],
            'UP_AREA': [1200.0, 2300.0],
            'ele_mt_sav': [2600.0, 2400.0],
            'slp_dg_sav': [120.0, 95.0],
            'pre_mm_syr': [780.0, 720.0],
            'tmp_dc_syr': [45.0, 60.0],
            'ari_ix_sav': [85.0, 92.0],
            'cly_pc_sav': [18.0, 22.0],
            'snd_pc_sav': [48.0, 44.0],
            'slt_pc_sav': [34.0, 34.0],
            'for_pc_sse': [65.0, 55.0],
            'crp_pc_sse': [5.0, 10.0],
            'urb_pc_sse': [2.0, 4.0],
            'gwt_cm_sav': [180.0, 210.0],
            'swc_pc_syr': [52.0, 48.0],
            'inu_pc_smx': [2.0, 3.0],
            'glc_cl_smj': [1, 4],
            'wet_cl_smj': [2, -999],
            'clz_cl_smj': [14, 14],
            'lit_cl_smj': [5, 5],
            'dis_m3_pyr': [18.0, 35.0],
            'run_mm_syr': [310.0, 290.0],
        }
    )
    attr_df.to_parquet(
        hydroatlas_dir / 'hydro_atlas_lev12.parquet', index=False
    )

    subpoly_gdf = gpd.GeoDataFrame(
        {'HYBAS_ID': hybas_ids},
        geometry=[
            box(-106.6, 39.4, -106.1, 39.9),
            box(-106.1, 39.4, -105.7, 39.9),
        ],
        crs='EPSG:4326',
    )
    subpoly_gdf.to_parquet(subpoly_dir / 'hybas_na_lev12_v1c.geoparquet')

    era5_dir = root / 'era5_climate'
    era5_dir.mkdir(parents=True, exist_ok=True)
    climate_rows = [
        {
            'gauge_id': 'hybas_7120000010',
            'p_mean': 2.4,
            'pet_mean': 3.1,
            'pet_mean_ERA5_LAND': 2.8,
            'aridity': 1.29,
            'aridity_ERA5_LAND': 1.17,
            'frac_snow': 0.38,
            'moisture_index': -0.22,
            'moisture_index_ERA5_LAND': -0.15,
            'seasonality': 0.42,
            'seasonality_ERA5_LAND': 0.36,
            'high_prec_freq': 16.5,
            'high_prec_dur': 1.3,
            'low_prec_freq': 195.0,
            'low_prec_dur': 5.4,
        },
        {
            'gauge_id': 'hybas_7120000020',
            'p_mean': 2.1,
            'pet_mean': 3.3,
            'pet_mean_ERA5_LAND': 3.0,
            'aridity': 1.57,
            'aridity_ERA5_LAND': 1.43,
            'frac_snow': 0.32,
            'moisture_index': -0.36,
            'moisture_index_ERA5_LAND': -0.30,
            'seasonality': 0.46,
            'seasonality_ERA5_LAND': 0.40,
            'high_prec_freq': 14.2,
            'high_prec_dur': 1.2,
            'low_prec_freq': 210.0,
            'low_prec_dur': 6.1,
        },
    ]
    (era5_dir / 'na_climate_indices.txt').write_text(
        '\n'.join(json.dumps(r) for r in climate_rows) + '\n',
        encoding='utf-8',
    )
    return hydroatlas_dir, era5_dir


@pytest.mark.unit
class StaticAttributesAdapterTest(unittest.TestCase):
    """Test suite for `frontend.static_attributes`."""

    def test_sanitize_for_json(self) -> None:
        """Verify NaN/Inf, NumPy types, and recursion depth handling."""
        assert sanitize_for_json(np.nan) is None
        assert sanitize_for_json(float('inf')) is None
        assert sanitize_for_json(float('-inf')) is None
        assert sanitize_for_json({'a': np.nan, 'b': 1.5}) == {
            'a': None,
            'b': 1.5,
        }

        flag = True
        sanitized_bool = sanitize_for_json(np.bool_(flag))
        assert sanitized_bool is True
        assert type(sanitized_bool) is bool

        arr_result = sanitize_for_json(
            {
                'floats': np.array([1.25, np.nan, np.inf]),
                'flags': np.array([True, False], dtype=np.bool_),
                'scalar_0d': np.array(np.int64(7)),
                'nan_0d': np.array(np.nan),
                'matrix': np.array([[1.0, -np.inf], [2.0, 3.0]]),
            }
        )
        assert arr_result == {
            'floats': [1.25, None, None],
            'flags': [True, False],
            'scalar_0d': 7,
            'nan_0d': None,
            'matrix': [[1.0, None], [2.0, 3.0]],
        }
        assert all(type(v) is bool for v in arr_result['flags'])
        assert type(arr_result['scalar_0d']) is int
        json.dumps(arr_result)

        deep: list[object] = []
        cursor = deep
        for _ in range(40):
            nxt: list[object] = []
            cursor.append(nxt)
            cursor = nxt
        with pytest.raises(ValueError, match='maximum recursion depth'):
            sanitize_for_json(deep)

        cyclic: dict[str, object] = {}
        cyclic['self'] = cyclic
        with pytest.raises(ValueError, match='maximum recursion depth'):
            sanitize_for_json(cyclic, max_depth=8)

        proxy_result = sanitize_for_json(
            MappingProxyType(
                {
                    'val': np.float64(2.5),
                    'missing': np.nan,
                    'count': np.int64(3),
                }
            )
        )
        assert proxy_result == {'val': 2.5, 'missing': None, 'count': 3}
        assert type(proxy_result) is dict
        json.dumps(proxy_result)

        self_ref_0d = np.empty((), dtype=object)
        self_ref_0d[()] = self_ref_0d
        with pytest.raises(ValueError, match='maximum recursion depth'):
            sanitize_for_json(self_ref_0d, max_depth=8)

    def test_zoom_to_hydroatlas_level(self) -> None:
        """Verify slippy-map zoom mapping and clamping at extremes."""
        avail = [4, 5, 6, 8, 10, 12]
        assert zoom_to_hydroatlas_level(-1, avail) == 4
        assert zoom_to_hydroatlas_level(-100, avail) == 4
        assert zoom_to_hydroatlas_level(0, avail) == 4
        assert zoom_to_hydroatlas_level(3, avail) == 4
        assert zoom_to_hydroatlas_level(7, avail) == 8
        assert zoom_to_hydroatlas_level(15, avail) == 12
        assert zoom_to_hydroatlas_level(100, avail) == 12
        assert zoom_to_hydroatlas_level(float('nan'), avail) == 4
        assert zoom_to_hydroatlas_level(float('inf'), avail) == 4
        assert zoom_to_hydroatlas_level(float('-inf'), avail) == 4
        bool_zoom = True
        with pytest.raises(TypeError, match='bool'):
            zoom_to_hydroatlas_level(bool_zoom, avail)
        with pytest.raises(TypeError, match='bool'):
            zoom_to_hydroatlas_level(np.bool_(bool_zoom), avail)

    def test_build_schema_payload(self) -> None:
        """Verify attribute registry schema payload and source metadata."""
        payload = build_schema_payload()
        assert 'attributes' in payload
        assert 'attribute_list' in payload
        assert len(payload['attribute_list']) > _EXPECTED_MIN_SCHEMA_ATTRS
        assert (
            payload['extractor_source']
            == 'openhydronet.multimet.static_extractor'
        )
        assert all('source' in item for item in payload['attribute_list'])
        assert payload['attributes']['ele_mt_sav']['source'] == 'hydroatlas'
        assert payload['attributes']['p_mean']['source'] == 'era5_climate'
        assert payload['attributes']['basin_area']['source'] == 'derived'

    def test_build_attribute_card_payload(self) -> None:
        """Verify physical scaling and native int land-cover class."""
        res = CatchmentAttributes(
            catchment_id='test_id',
            attributes={
                'tmp_dc_syr': 150,
                'pre_mm_syr': 1200,
                'ele_mt_sav': 500,
                'slp_dg_sav': 150,
                'for_pc_sse': 60,
                'glc_cl_smj': np.float64(2.0),
            },
            area_km2=_EXPECTED_TOTAL_AREA_KM2,
            area_fraction_used_for_aggregation=1.0,
            subbasin_ids=(123, 456),
            subbasin_weights_km2=(50.0, 50.0),
            min_overlap_threshold_km2=0.0,
            era5_source='hybas',
        )
        payload = build_attribute_card_payload(res)

        assert payload['status'] == 'success'
        assert payload['catchment_id'] == 'test_id'
        assert (
            payload['intersected_subbasins_count'] == _EXPECTED_SUBBASIN_COUNT
        )
        assert payload['flat_attributes']['tmp_dc_syr'] == _EXPECTED_TEMP_C
        assert payload['flat_attributes']['slp_dg_sav'] == _EXPECTED_SLOPE_DEG
        assert payload['flat_attributes']['ele_mt_sav'] == _EXPECTED_ELEV_M
        assert (
            payload['flat_attributes']['glc_cl_smj']
            == _EXPECTED_LAND_COVER_CLASS
        )

        summary = payload['summary']
        assert summary['elevation_mean_m'] == _EXPECTED_ELEV_M
        assert summary['total_area_km2'] == _EXPECTED_TOTAL_AREA_KM2
        assert summary['subbasin_ids'] == [123, 456]
        assert (
            summary['dominant_land_cover_class'] == _EXPECTED_LAND_COVER_CLASS
        )
        assert type(summary['dominant_land_cover_class']) is int

        res_int64 = CatchmentAttributes(
            catchment_id='test_int64',
            attributes={'glc_cl_smj': np.int64(5)},
            area_km2=10.0,
            area_fraction_used_for_aggregation=1.0,
        )
        summary_int64 = build_attribute_card_payload(res_int64)['summary']
        assert summary_int64['dominant_land_cover_class'] == 5
        assert type(summary_int64['dominant_land_cover_class']) is int

        res_missing = CatchmentAttributes(
            catchment_id='test_missing',
            attributes={'glc_cl_smj': np.nan},
            area_km2=10.0,
            area_fraction_used_for_aggregation=1.0,
        )
        assert (
            build_attribute_card_payload(res_missing)['summary'][
                'dominant_land_cover_class'
            ]
            is None
        )

    def test_card_payload_from_cache_entry_round_trip_and_validation(
        self,
    ) -> None:
        """Verify cache-entry round-trips, fallbacks, and strict validation."""
        res = CatchmentAttributes(
            catchment_id='roundtrip_basin',
            attributes={
                'tmp_dc_syr': 150,
                'ele_mt_sav': 500,
                'glc_cl_smj': np.float64(2.0),
                'pre_mm_syr': np.nan,
            },
            area_km2=_EXPECTED_TOTAL_AREA_KM2,
            area_fraction_used_for_aggregation=0.95,
            subbasin_ids=(123, 456),
            subbasin_weights_km2=(60.0, 40.0),
        )
        payload = build_attribute_card_payload(res)
        rebuilt = card_payload_from_cache_entry('roundtrip_basin', payload)
        assert rebuilt == payload

        # Fallback via raw_attributes + summary with read-only MappingProxyType.
        summary_only_entry = MappingProxyType(
            {
                'raw_attributes': MappingProxyType(
                    {'tmp_dc_syr': 150, 'ele_mt_sav': 500, 'glc_cl_smj': 2}
                ),
                'summary': MappingProxyType(
                    {
                        'total_area_km2': _EXPECTED_TOTAL_AREA_KM2,
                        'subbasin_ids': [123, 456],
                        'subbasin_weights_km2': [60.0, 40.0],
                        'area_fraction_used_for_aggregation': 0.95,
                    }
                ),
            }
        )
        rebuilt_summary = card_payload_from_cache_entry(
            'summary_basin', summary_only_entry
        )
        assert rebuilt_summary['flat_attributes']['tmp_dc_syr'] == (
            _EXPECTED_TEMP_C
        )
        assert rebuilt_summary['area_km2'] == _EXPECTED_TOTAL_AREA_KM2
        assert rebuilt_summary['subbasin_ids'] == [123, 456]
        assert rebuilt_summary['subbasin_weights_km2'] == [60.0, 40.0]
        assert rebuilt_summary['area_fraction_used_for_aggregation'] == 0.95

        # Missing required provenance fails fast.
        with pytest.raises(ValueError, match='missing area_km2'):
            card_payload_from_cache_entry(
                'missing_area',
                {
                    'attributes': {'ele_mt_sav': 500.0},
                    'subbasin_ids': [123],
                    'subbasin_weights_km2': [50.0],
                    'area_fraction_used_for_aggregation': 1.0,
                },
            )
        with pytest.raises(ValueError, match='missing subbasin_weights_km2'):
            card_payload_from_cache_entry(
                'missing_weights',
                {
                    'attributes': {'ele_mt_sav': 500.0},
                    'area_km2': 50.0,
                    'subbasin_ids': [123],
                    'area_fraction_used_for_aggregation': 1.0,
                },
            )
        with pytest.raises(
            ValueError, match='missing area_fraction_used_for_aggregation'
        ):
            card_payload_from_cache_entry(
                'missing_fraction',
                {
                    'attributes': {'ele_mt_sav': 500.0},
                    'area_km2': 50.0,
                    'subbasin_ids': [123],
                    'subbasin_weights_km2': [50.0],
                },
            )

        # Invalid area_km2 (bool, negative, zero, non-finite) and attributes.
        bool_true = True
        for bad_area in (bool_true, np.bool_(bool_true), -1, 0.0, float('nan')):
            with pytest.raises(ValueError, match='invalid area_km2'):
                card_payload_from_cache_entry(
                    'bad_area',
                    {
                        'attributes': {'ele_mt_sav': 500.0},
                        'area_km2': bad_area,
                        'subbasin_ids': [123],
                        'subbasin_weights_km2': [50.0],
                        'area_fraction_used_for_aggregation': 1.0,
                    },
                )
        for bad_attrs in (None, ['ele_mt_sav'], 42):
            with pytest.raises(ValueError, match='invalid attributes'):
                card_payload_from_cache_entry(
                    'bad_attrs',
                    {
                        'attributes': bad_attrs,
                        'area_km2': 50.0,
                        'subbasin_ids': [123],
                        'subbasin_weights_km2': [50.0],
                        'area_fraction_used_for_aggregation': 1.0,
                    },
                )

    def test_hermetic_extractor_and_map_layer_with_openhydronet_fixtures(
        self,
    ) -> None:
        """Verify extraction and map-layer GeoJSON using synthetic fixtures."""
        self.addCleanup(reset_attributes_extractor)
        with tempfile.TemporaryDirectory() as tmp_dir:
            hydroatlas_dir, era5_dir = build_synthetic_hydroatlas_fixtures(
                Path(tmp_dir)
            )
            with mock.patch.dict(
                os.environ,
                {
                    'HYDROATLAS_GDB_PATH': str(hydroatlas_dir),
                    'ERA5_CLIMATE_CACHE_DIR': str(era5_dir),
                },
            ):
                reset_attributes_extractor()
                extractor = get_attributes_extractor()
                poly = box(-106.2, 39.5, -106.0, 39.7)
                res = extractor.extract_attributes_for_polygon(
                    poly,
                    catchment_id='openhydronet_test_basin',
                    era5_source='hybas',
                )
                card = build_attribute_card_payload(res)
                assert card['status'] == 'success'
                assert card['flat_attributes']['ele_mt_sav'] > 0
                assert card['flat_attributes']['p_mean'] > 0

                fc_elev = build_map_layer_geojson(
                    extractor,
                    (-106.5, 39.4, -105.8, 39.9),
                    zoom=10,
                    attribute='ele_mt_sav',
                )
                assert fc_elev['properties']['count'] == (
                    _EXPECTED_SUBBASIN_COUNT
                )
                fc_clim = build_map_layer_geojson(
                    extractor,
                    (-106.5, 39.4, -105.8, 39.9),
                    zoom=10,
                    attribute='p_mean',
                )
                assert fc_clim['properties']['count'] == (
                    _EXPECTED_SUBBASIN_COUNT
                )

    def test_get_attributes_extractor_explicit_gcs_opt_in_and_streaming(
        self,
    ) -> None:
        """Verify GCS defaults to None and streams only on explicit opt-in."""
        self.addCleanup(reset_attributes_extractor)
        reset_attributes_extractor()
        explicit_hydroatlas_uri = 'gs://test-bucket/ancillary/hydroatlas'
        explicit_era5_uri = 'gs://test-bucket/ancillary/era5_climate'

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            hydroatlas_dir, era5_dir = build_synthetic_hydroatlas_fixtures(root)
            empty_dir = root / 'empty_local_cache'
            gcs_prefix = explicit_hydroatlas_uri.replace('gs://', '').rstrip(
                '/'
            )
            era5_prefix = explicit_era5_uri.replace('gs://', '').rstrip('/')

            class _FakeGCSFileSystem:
                def _resolve_local(self, path: str) -> Path:
                    clean = path.replace('gs://', '').rstrip('/')
                    if clean == era5_prefix:
                        return era5_dir
                    if clean.startswith(f'{era5_prefix}/'):
                        return era5_dir / clean[len(era5_prefix) + 1 :]
                    if clean == gcs_prefix:
                        return hydroatlas_dir
                    if clean.startswith(f'{gcs_prefix}/'):
                        return hydroatlas_dir / clean[len(gcs_prefix) + 1 :]
                    return empty_dir / clean

                def exists(self, path: str) -> bool:
                    return self._resolve_local(path).exists()

                def ls(self, path: str) -> list[str]:
                    local_target = self._resolve_local(path)
                    clean = path.replace('gs://', '').rstrip('/')
                    return [
                        f'{clean}/{p.name}'
                        for p in sorted(local_target.iterdir())
                    ]

                def open(self, path: str, mode: str = 'rb') -> IO[Any]:
                    return self._resolve_local(path).open(mode)

                def cat_file(self, path: str) -> bytes:
                    return self._resolve_local(path).read_bytes()

            env_clean = {
                k: v for k, v in os.environ.items() if k not in _GCS_ENV_KEYS
            }
            with (
                mock.patch.dict(os.environ, env_clean, clear=True),
                mock.patch.object(
                    _static_attributes,
                    'OPENHYDRONET_HYDROATLAS_CACHE_DIR',
                    empty_dir / 'hydroatlas',
                ),
                mock.patch.object(
                    _static_attributes,
                    'OPENHYDRONET_DATA_CACHE_DIR',
                    empty_dir / 'data',
                ),
                mock.patch.object(
                    _static_attributes,
                    'OPENHYDRONET_ERA5_CLIMATE_CACHE_DIR',
                    empty_dir / 'era5_climate',
                ),
                mock.patch.object(
                    _static_attributes,
                    'SHARED_HYDROATLAS_DIR',
                    empty_dir / 'shared_hydroatlas',
                ),
                mock.patch.object(
                    _static_attributes,
                    'HYDRO_BASINS_DIR',
                    empty_dir / 'hydro_basins',
                ),
                mock.patch('gcsfs.GCSFileSystem', _FakeGCSFileSystem),
            ):
                # Without env opt-in, resolution ignores any import-time outer
                # shell GCS URIs and fails fast with config hint guidance.
                paths_unset = resolve_app_static_extractor_paths()
                assert paths_unset == {
                    'gdb_path': None,
                    'era5_cache_dir': None,
                    'gridded_era5_uri': None,
                    'gcs_gdb_uri': None,
                    'gcs_era5_climate_uri': None,
                }
                with pytest.raises(
                    ValueError,
                    match=(
                        r'OPENHYDRONET_HYDROATLAS_GCS_URI.*'
                        r'OPENHYDRONET_ERA5_CLIMATE_GCS_URI.*'
                        r'openhydronet\.multimet\.utils\.public_uri_hints'
                    ),
                ) as exc_info:
                    get_attributes_extractor()
                err_msg = str(exc_info.value)
                assert format_gcs_uri_config_hint('HYDROATLAS') in err_msg
                assert 'Tier-A' not in err_msg

                # Explicit opt-in via OPENHYDRONET_* env vars streams from GCS.
                with mock.patch.dict(
                    os.environ,
                    {
                        'OPENHYDRONET_HYDROATLAS_GCS_URI': (
                            explicit_hydroatlas_uri
                        ),
                        'OPENHYDRONET_ERA5_CLIMATE_GCS_URI': explicit_era5_uri,
                    },
                ):
                    paths = resolve_app_static_extractor_paths()
                    assert paths == {
                        'gdb_path': None,
                        'era5_cache_dir': None,
                        'gridded_era5_uri': None,
                        'gcs_gdb_uri': explicit_hydroatlas_uri,
                        'gcs_era5_climate_uri': explicit_era5_uri,
                    }
                    extractor = get_attributes_extractor()
                    assert extractor.no_download is True
                    assert extractor.gdb_path is None
                    assert extractor.gcs_gdb_uri == explicit_hydroatlas_uri
                    assert extractor.gcs_era5_climate_uri == explicit_era5_uri
                    poly = box(-106.2, 39.5, -106.0, 39.7)
                    res_gcs = extractor.extract_attributes_for_polygon(
                        poly,
                        catchment_id='gcs_streamed_basin',
                        era5_source='hybas',
                    )
                    card_gcs = build_attribute_card_payload(res_gcs)
                    assert card_gcs['status'] == 'success'
                    assert card_gcs['flat_attributes']['ele_mt_sav'] > 0
                    assert card_gcs['flat_attributes']['p_mean'] > 0

                    # Local GDB + ERA5_CLIMATE_CACHE_DIR=gs://... streams ERA5
                    # from GCS while keeping HydroATLAS on local Parquet.
                    reset_attributes_extractor()
                    with mock.patch.dict(
                        os.environ,
                        {
                            'HYDROATLAS_GDB_PATH': str(hydroatlas_dir),
                            'ERA5_CLIMATE_CACHE_DIR': explicit_era5_uri,
                        },
                    ):
                        extractor_mixed = get_attributes_extractor()
                        assert extractor_mixed.gdb_path == hydroatlas_dir
                        assert extractor_mixed.gcs_gdb_uri is None
                        assert extractor_mixed.era5_cache_dir is None
                        assert (
                            extractor_mixed.gcs_era5_climate_uri
                            == explicit_era5_uri
                        )
                        assert extractor_mixed.no_download is True
                        assert extractor_mixed.era5_loader is not None
                        res_mixed = (
                            extractor_mixed.extract_attributes_for_polygon(
                                poly,
                                catchment_id='mixed_local_gdb_gcs_era5',
                                era5_source='hybas',
                            )
                        )
                        card_mixed = build_attribute_card_payload(res_mixed)
                        assert (
                            card_mixed['flat_attributes']
                            == card_gcs['flat_attributes']
                        )

    def test_telescoping_multilevel_openfilegdb_and_level_validation(
        self,
    ) -> None:
        """Verify OpenFileGDB multi-level discovery and telescoping layers."""
        expected_l4_level = 4
        expected_l12_level = 12
        expected_l4_hybas_id = 4000001
        expected_l4_elev_m = 1800.0
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            gdb_path = root / 'BasinATLAS_v10.gdb'
            layer_opts = {'TARGET_ARCGIS_VERSION': 'ARCGIS_PRO_3_2_OR_LATER'}
            gdf_l4 = gpd.GeoDataFrame(
                {
                    'HYBAS_ID': [expected_l4_hybas_id],
                    'NEXT_DOWN': [0],
                    'SUB_AREA': [5000.0],
                    'UP_AREA': [5000.0],
                    'ele_mt_sav': [expected_l4_elev_m],
                    'pre_mm_syr': [750.0],
                },
                geometry=[box(-107.0, 39.0, -105.0, 41.0)],
                crs='EPSG:4326',
            )
            gdf_l12 = gpd.GeoDataFrame(
                {
                    'HYBAS_ID': [1200001, 1200002],
                    'NEXT_DOWN': [1200002, 0],
                    'SUB_AREA': [100.0, 120.0],
                    'UP_AREA': [100.0, 220.0],
                    'ele_mt_sav': [1750.0, 1850.0],
                    'pre_mm_syr': [720.0, 780.0],
                },
                geometry=[
                    box(-106.5, 39.5, -106.0, 40.0),
                    box(-106.0, 39.5, -105.5, 40.0),
                ],
                crs='EPSG:4326',
            )
            pyogrio.write_dataframe(
                gdf_l4,
                gdb_path,
                layer='BasinATLAS_v10_lev04',
                driver='OpenFileGDB',
                layer_options=layer_opts,
            )
            with pytest.raises(
                ValueError,
                match=r'Required HydroATLAS layer.*not found',
            ):
                StaticAttributesExtractor(gdb_path=gdb_path)

            pyogrio.write_dataframe(
                gdf_l12,
                gdb_path,
                layer='BasinATLAS_v10_lev12',
                driver='OpenFileGDB',
                append=True,
                layer_options=layer_opts,
            )

            extractor = StaticAttributesExtractor(gdb_path=gdb_path)
            assert extractor.available_levels == (
                expected_l4_level,
                expected_l12_level,
            )

            fc_z2 = build_map_layer_geojson(
                extractor,
                (-108.0, 38.0, -104.0, 42.0),
                zoom=2,
                attribute='ele_mt_sav',
            )
            assert fc_z2['properties']['level'] == expected_l4_level
            assert fc_z2['properties']['count'] == 1
            assert (
                fc_z2['features'][0]['properties']['HYBAS_ID']
                == expected_l4_hybas_id
            )
            assert (
                fc_z2['features'][0]['properties']['value']
                == expected_l4_elev_m
            )
            assert fc_z2['properties']['min_value'] == expected_l4_elev_m

            fc_z10 = build_map_layer_geojson(
                extractor,
                (-108.0, 38.0, -104.0, 42.0),
                zoom=10,
                attribute='ele_mt_sav',
            )
            assert fc_z10['properties']['level'] == expected_l12_level
            assert fc_z10['properties']['count'] == _EXPECTED_SUBBASIN_COUNT

            # Explicit coarse level for era5_climate attribute must fail fast.
            with pytest.raises(
                UnsupportedHydroATLASLevelError,
                match='only available at HydroATLAS level 12',
            ):
                build_map_layer_geojson(
                    extractor,
                    (-108.0, 38.0, -104.0, 42.0),
                    zoom=2,
                    attribute='p_mean',
                    level=expected_l4_level,
                )

            # Unconfigured era5_loader must raise ValueError cleanly.
            with pytest.raises(ValueError, match='no ERA5 climate source'):
                build_map_layer_geojson(
                    extractor,
                    (-108.0, 38.0, -104.0, 42.0),
                    zoom=10,
                    attribute='p_mean',
                )

            with pytest.raises(UnsupportedHydroATLASLevelError):
                extractor.read_subbasins(
                    (-108.0, 38.0, -104.0, 42.0),
                    level=True,  # type: ignore[arg-type]
                )
            with pytest.raises(UnsupportedHydroATLASLevelError):
                extractor.read_subbasins(
                    (-108.0, 38.0, -104.0, 42.0),
                    level=7,
                )

            # Single-level GeoParquet exposes only (12,) and rejects level 4.
            pq_path = root / 'single_level.parquet'
            gdf_l12.to_parquet(pq_path)
            pq_extractor = StaticAttributesExtractor(gdb_path=pq_path)
            assert pq_extractor.available_levels == (expected_l12_level,)
            with pytest.raises(UnsupportedHydroATLASLevelError):
                pq_extractor.read_subbasins(
                    (-108.0, 38.0, -104.0, 42.0),
                    level=expected_l4_level,
                )


@pytest.mark.unit
def test_gcs_era5_climate_uri_forwarding() -> None:
    """Verify gs:// URIs in GDB and ERA5 env vars forward to gcs_* kwargs."""
    reset_attributes_extractor()
    try:
        with (
            mock.patch(
                'frontend.static_attributes.StaticAttributesExtractor'
            ) as mock_ext,
            mock.patch.dict(
                os.environ,
                {
                    'HYDROATLAS_GDB_PATH': 'gs://bucket/gdb',
                    'ERA5_CLIMATE_CACHE_DIR': 'gs://bucket/era5',
                    'OPENHYDRONET_ERA5_CLIMATE_GCS_URI': 'gs://other/era5',
                    'ERA5_GRIDDED_ZARR_URI': '   ',
                    'OPENHYDRONET_ERA5_ARCHIVE_URI': '   ',
                },
            ),
        ):
            get_attributes_extractor()
            mock_ext.assert_called_once()
            kwargs = mock_ext.call_args.kwargs
            assert kwargs['gdb_path'] is None
            assert kwargs['gcs_gdb_uri'] == 'gs://bucket/gdb'
            assert kwargs['era5_cache_dir'] is None
            assert kwargs['gcs_era5_climate_uri'] == 'gs://bucket/era5'
            assert kwargs['gridded_era5_uri'] is None
            assert kwargs['no_download'] is True
    finally:
        reset_attributes_extractor()


@pytest.mark.unit
def test_era5_climate_cache_dir_gcs_forwarding_with_local_gdb(
    tmp_path: Path,
) -> None:
    """Verify ERA5_CLIMATE_CACHE_DIR=gs://... forwards when GDB is local."""
    reset_attributes_extractor()
    try:
        with (
            mock.patch(
                'frontend.static_attributes.StaticAttributesExtractor'
            ) as mock_ext,
            mock.patch.dict(
                os.environ,
                {
                    'HYDROATLAS_GDB_PATH': str(tmp_path),
                    'ERA5_CLIMATE_CACHE_DIR': 'gs://custom-bucket/era5',
                    'ERA5_GRIDDED_ZARR_URI': '  gs://custom-bucket/era5.zarr  ',
                },
            ),
        ):
            get_attributes_extractor()
            mock_ext.assert_called_once()
            kwargs = mock_ext.call_args.kwargs
            assert kwargs['gdb_path'] == tmp_path
            assert kwargs['gcs_gdb_uri'] is None
            assert kwargs['era5_cache_dir'] is None
            assert kwargs['gcs_era5_climate_uri'] == 'gs://custom-bucket/era5'
            assert kwargs['gridded_era5_uri'] == 'gs://custom-bucket/era5.zarr'
            assert kwargs['no_download'] is True
    finally:
        reset_attributes_extractor()


@pytest.mark.unit
def test_get_attributes_extractor_thread_safe_singleton(
    tmp_path: Path,
) -> None:
    """Verify concurrent calls construct StaticAttributesExtractor only once."""
    reset_attributes_extractor()
    barrier = threading.Barrier(4)
    init_calls = 0

    def _fake_ctor(**_kwargs: object) -> object:
        nonlocal init_calls
        init_calls += 1
        return object()

    try:
        with (
            mock.patch(
                'frontend.static_attributes.StaticAttributesExtractor',
                side_effect=_fake_ctor,
            ),
            mock.patch.dict(
                os.environ,
                {
                    'HYDROATLAS_GDB_PATH': str(tmp_path),
                    'ERA5_CLIMATE_CACHE_DIR': str(tmp_path),
                },
            ),
        ):

            def _worker() -> object:
                barrier.wait(timeout=10.0)
                return get_attributes_extractor()

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: _worker(), range(4)))
            assert init_calls == 1
            assert len({id(obj) for obj in results}) == 1
    finally:
        reset_attributes_extractor()


@pytest.mark.unit
def test_resolve_paths_requires_geoparquet_files_in_subpolygons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify local GeoParquet discovery ignores empty subpolygons/ dirs."""
    for key in _GCS_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    hydro_dir = tmp_path / 'hydroatlas'
    subpoly_dir = hydro_dir / 'subpolygons'
    subpoly_dir.mkdir(parents=True)
    (hydro_dir / 'hydro_atlas_lev12.parquet').write_bytes(b'stub')

    monkeypatch.setattr(
        _static_attributes, 'OPENHYDRONET_HYDROATLAS_CACHE_DIR', hydro_dir
    )
    monkeypatch.setattr(
        _static_attributes, 'OPENHYDRONET_DATA_CACHE_DIR', tmp_path / 'empty1'
    )
    monkeypatch.setattr(
        _static_attributes, 'SHARED_HYDROATLAS_DIR', tmp_path / 'empty2'
    )
    monkeypatch.setattr(
        _static_attributes, 'HYDRO_BASINS_DIR', tmp_path / 'empty3'
    )

    assert resolve_app_static_extractor_paths()['gdb_path'] is None

    (subpoly_dir / 'hybas_na_lev12_v1c.geoparquet').write_bytes(b'stub')
    assert resolve_app_static_extractor_paths()['gdb_path'] == hydro_dir


@pytest.mark.unit
def test_resolve_app_static_extractor_paths_rejects_incomplete_era5_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify path resolution ignores 10-column legacy ERA5 cache files."""
    monkeypatch.delenv('ERA5_CLIMATE_CACHE_DIR', raising=False)
    stale_dir = tmp_path / 'stale_era5'
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / 'na_climate_indices.txt').write_text(
        json.dumps({'gauge_id': 'hybas_712000001', 'p_mean': 3.5}) + '\n',
        encoding='utf-8',
    )
    monkeypatch.setattr(
        _static_attributes, 'OPENHYDRONET_ERA5_CLIMATE_CACHE_DIR', stale_dir
    )
    monkeypatch.setattr(
        _static_attributes, 'SHARED_HYDROATLAS_DIR', tmp_path / 'shared'
    )

    paths_stale = resolve_app_static_extractor_paths()
    assert paths_stale['era5_cache_dir'] is None

    complete_row = {
        'gauge_id': 'hybas_712000001',
        'p_mean': 3.5,
        'pet_mean': 2.1,
        'pet_mean_ERA5_LAND': 2.4,
        'aridity': 0.6,
        'aridity_ERA5_LAND': 0.68,
        'frac_snow': 0.1,
        'moisture_index': 0.4,
        'moisture_index_ERA5_LAND': 0.32,
        'seasonality': 0.25,
        'seasonality_ERA5_LAND': 0.28,
        'high_prec_freq': 12.0,
        'high_prec_dur': 1.3,
        'low_prec_freq': 180.0,
        'low_prec_dur': 4.2,
    }
    (stale_dir / 'na_climate_indices.txt').write_text(
        json.dumps(complete_row) + '\n',
        encoding='utf-8',
    )
    paths_complete = resolve_app_static_extractor_paths()
    assert paths_complete['era5_cache_dir'] == stale_dir


@pytest.mark.unit
def test_build_map_layer_geojson_masks_hydroatlas_nodata_sentinels(
    tmp_path: Path,
) -> None:
    """Verify HydroATLAS nodata sentinels are masked before unit scaling."""
    gdf = gpd.GeoDataFrame(
        {
            'HYBAS_ID': [712000001, 712000002, 712000003],
            'NEXT_DOWN': [0, 0, 0],
            'SUB_AREA': [100.0, 120.0, 140.0],
            'UP_AREA': [100.0, 120.0, 140.0],
            'tmp_dc_syr': [-999.0, -9999.0, -150.0],
            'ele_mt_sav': [-9999.0, -50.0, 1200.0],
            'glc_cl_smj': [-999, -1, 4],
            'wet_cl_smj': [-999, -1, 2],
        },
        geometry=[
            box(-106.5, 39.5, -106.2, 39.8),
            box(-106.2, 39.5, -105.9, 39.8),
            box(-105.9, 39.5, -105.6, 39.8),
        ],
        crs='EPSG:4326',
    )
    pq_path = tmp_path / 'nodata.parquet'
    gdf.to_parquet(pq_path)
    extractor = StaticAttributesExtractor(gdb_path=pq_path)
    bbox = (-106.6, 39.4, -105.5, 39.9)

    # Scaled continuous attribute: -999 / -9999 must become None (NOT -99.9°C),
    # while valid cold temperature -150 -> -15.0°C is preserved.
    fc_temp = build_map_layer_geojson(
        extractor, bbox, zoom=10, attribute='tmp_dc_syr'
    )
    temp_vals = [f['properties']['value'] for f in fc_temp['features']]
    assert temp_vals == [None, None, -15.0]
    assert fc_temp['properties']['min_value'] == -15.0
    assert fc_temp['properties']['max_value'] == -15.0
    assert fc_temp['properties']['mean_value'] == -15.0

    # Continuous unscaled attribute: -9999 -> None, valid -50.0 preserved.
    fc_ele = build_map_layer_geojson(
        extractor, bbox, zoom=10, attribute='ele_mt_sav'
    )
    ele_vals = [f['properties']['value'] for f in fc_ele['features']]
    assert ele_vals == [None, -50.0, 1200.0]
    assert fc_ele['properties']['min_value'] == -50.0
    assert fc_ele['properties']['max_value'] == 1200.0

    # Categorical attribute: values < 0 -> None, valid class preserved as int.
    fc_glc = build_map_layer_geojson(
        extractor, bbox, zoom=10, attribute='glc_cl_smj'
    )
    glc_vals = [f['properties']['value'] for f in fc_glc['features']]
    assert glc_vals == [None, None, 4]
    assert type(glc_vals[2]) is int
    assert fc_glc['properties']['min_value'] == 4.0

    # Wetland class: wet_cl_smj < 0 -> class 13 ("No wetland"), matching
    # openhydronet.multimet.static_extractor.
    fc_wet = build_map_layer_geojson(
        extractor, bbox, zoom=10, attribute='wet_cl_smj'
    )
    wet_vals = [f['properties']['value'] for f in fc_wet['features']]
    assert wet_vals == [13, 13, 2]
    assert all(type(v) is int for v in wet_vals)


@pytest.mark.unit
def test_build_map_layer_geojson_bbox_guard_and_attribute_validation() -> None:
    """Verify bbox/level guard and attribute checks run before reading data."""
    mock_extractor = mock.MagicMock()
    mock_extractor.available_levels = (4, 12)
    mock_extractor.era5_loader = object()

    # Global bbox at zoom=10 (level 12) must fail BEFORE read_subbasins().
    with pytest.raises(ValueError, match='exceeds maximum allowed span'):
        build_map_layer_geojson(
            mock_extractor,
            (-180.0, -90.0, 180.0, 90.0),
            zoom=10,
            attribute='ele_mt_sav',
        )
    mock_extractor.read_subbasins.assert_not_called()

    # Unknown and derived-only attributes must fail BEFORE read_subbasins().
    with pytest.raises(ValueError, match='Unknown static attribute'):
        build_map_layer_geojson(
            mock_extractor,
            (-106.5, 39.4, -105.8, 39.9),
            zoom=10,
            attribute='not_a_real_attribute',
        )
    with pytest.raises(ValueError, match='catchment-derived metric'):
        build_map_layer_geojson(
            mock_extractor,
            (-106.5, 39.4, -105.8, 39.9),
            zoom=10,
            attribute='basin_area',
        )
    mock_extractor.read_subbasins.assert_not_called()


@pytest.mark.unit
def test_build_map_layer_geojson_deduplicates_hybas_ids_before_merge() -> None:
    """Verify duplicate HYBAS_ID rows do not cause Cartesian merge blowup."""
    dup_gdf = gpd.GeoDataFrame(
        {
            'HYBAS_ID': [7120000010, 7120000010, 7120000020],
            'SUB_AREA': [1200.0, 1200.0, 1100.0],
            'UP_AREA': [1200.0, 1200.0, 2300.0],
        },
        geometry=[
            box(-106.6, 39.4, -106.1, 39.9),
            box(-106.6, 39.4, -106.1, 39.9),
            box(-106.1, 39.4, -105.7, 39.9),
        ],
        crs='EPSG:4326',
    )
    dup_clim = pd.DataFrame(
        {'p_mean': [2.4, 2.4, 2.1]},
        index=pd.Index(
            [7120000010, 7120000010, 7120000020],
            name='HYBAS_ID',
            dtype='int64',
        ),
    )

    mock_extractor = mock.MagicMock()
    mock_extractor.available_levels = (12,)
    mock_extractor.era5_loader = object()
    mock_extractor.read_subbasins.return_value = dup_gdf
    mock_extractor.read_subbasin_climate_indices.return_value = dup_clim

    fc = build_map_layer_geojson(
        mock_extractor,
        (-106.6, 39.4, -105.6, 39.9),
        zoom=10,
        attribute='p_mean',
    )
    assert fc['properties']['count'] == _EXPECTED_SUBBASIN_COUNT
    assert [f['properties']['HYBAS_ID'] for f in fc['features']] == [
        7120000010,
        7120000020,
    ]
    assert [f['properties']['value'] for f in fc['features']] == [2.4, 2.1]
    mock_extractor.read_subbasin_climate_indices.assert_called_once_with(
        [7120000010, 7120000020]
    )


@pytest.mark.unit
def test_era5_archive_uri_fallback_and_local_era5_clears_gcs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify OPENHYDRONET_ERA5_ARCHIVE_URI fallback and local ERA5 priority."""
    for key in _GCS_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        _static_attributes,
        'OPENHYDRONET_HYDROATLAS_CACHE_DIR',
        tmp_path / 'empty1',
    )
    monkeypatch.setattr(
        _static_attributes, 'OPENHYDRONET_DATA_CACHE_DIR', tmp_path / 'empty2'
    )
    monkeypatch.setattr(
        _static_attributes,
        'OPENHYDRONET_ERA5_CLIMATE_CACHE_DIR',
        tmp_path / 'empty3',
    )
    monkeypatch.setattr(
        _static_attributes, 'SHARED_HYDROATLAS_DIR', tmp_path / 'empty4'
    )
    monkeypatch.setattr(
        _static_attributes, 'HYDRO_BASINS_DIR', tmp_path / 'empty5'
    )

    monkeypatch.setenv(
        'OPENHYDRONET_ERA5_ARCHIVE_URI', '  gs://archive/era5.zarr  '
    )
    assert (
        resolve_app_static_extractor_paths()['gridded_era5_uri']
        == 'gs://archive/era5.zarr'
    )

    # ERA5_GRIDDED_ZARR_URI takes precedence over OPENHYDRONET_ERA5_ARCHIVE_URI.
    monkeypatch.setenv('ERA5_GRIDDED_ZARR_URI', 'gs://override/era5.zarr')
    assert (
        resolve_app_static_extractor_paths()['gridded_era5_uri']
        == 'gs://override/era5.zarr'
    )

    # Local ERA5 directory clears gcs_era5_climate_uri symmetrically with GDB.
    reset_attributes_extractor()
    local_gdb = tmp_path / 'local_gdb'
    local_era5 = tmp_path / 'local_era5'
    local_gdb.mkdir()
    local_era5.mkdir()
    try:
        with (
            mock.patch(
                'frontend.static_attributes.StaticAttributesExtractor'
            ) as mock_ext,
            mock.patch.dict(
                os.environ,
                {
                    'HYDROATLAS_GDB_PATH': str(local_gdb),
                    'OPENHYDRONET_HYDROATLAS_GCS_URI': 'gs://ignored/ha',
                    'ERA5_CLIMATE_CACHE_DIR': str(local_era5),
                    'OPENHYDRONET_ERA5_CLIMATE_GCS_URI': 'gs://ignored/era5',
                },
            ),
        ):
            get_attributes_extractor()
            mock_ext.assert_called_once()
            kwargs = mock_ext.call_args.kwargs
            assert kwargs['gdb_path'] == local_gdb
            assert kwargs['gcs_gdb_uri'] is None
            assert kwargs['era5_cache_dir'] == local_era5
            assert kwargs['gcs_era5_climate_uri'] is None
            assert kwargs['no_download'] is False
    finally:
        reset_attributes_extractor()


@pytest.mark.unit
def test_build_map_layer_geojson_normalizes_numpy_bbox_to_python_floats(
    tmp_path: Path,
) -> None:
    """Verify np.float32/np.int64 bboxes convert to Python floats end-to-end."""
    hydroatlas_dir, _ = build_synthetic_hydroatlas_fixtures(tmp_path)
    np_bbox = (
        np.float32(-106.5),
        np.int64(39),
        np.float32(-105.8),
        np.int64(40),
    )

    # Unit assertion: read_subbasins receives native Python floats.
    mock_extractor = mock.MagicMock()
    mock_extractor.available_levels = (12,)
    mock_extractor.read_subbasins.return_value = gpd.GeoDataFrame(
        columns=['HYBAS_ID', 'SUB_AREA', 'UP_AREA', 'ele_mt_sav', 'geometry'],
        geometry='geometry',
        crs='EPSG:4326',
    )
    build_map_layer_geojson(
        mock_extractor,
        np_bbox,  # type: ignore[arg-type]
        zoom=10,
        attribute='ele_mt_sav',
    )
    passed_bbox = mock_extractor.read_subbasins.call_args.args[0]
    assert len(passed_bbox) == 4
    assert all(type(coord) is float for coord in passed_bbox)

    # End-to-end assertion against real StaticAttributesExtractor strict check.
    real_extractor = StaticAttributesExtractor(gdb_path=hydroatlas_dir)
    fc = build_map_layer_geojson(
        real_extractor,
        np_bbox,  # type: ignore[arg-type]
        zoom=10,
        attribute='ele_mt_sav',
    )
    assert fc['properties']['count'] == _EXPECTED_SUBBASIN_COUNT


@pytest.mark.unit
def test_build_map_layer_geojson_invalid_bbox_and_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid bbox shapes/bounds fail fast and MAX_MAP_FEATURES caps."""
    mock_extractor = mock.MagicMock()
    mock_extractor.available_levels = (12,)

    with pytest.raises(ValueError, match='tuple of 4 floats'):
        build_map_layer_geojson(
            mock_extractor,
            (-106.5, 39.4, -105.8),  # type: ignore[arg-type]
            zoom=10,
            attribute='ele_mt_sav',
        )
    bool_false = False
    for bad_bbox in (
        (True, 39.4, -105.8, 39.9),
        (np.bool_(bool_false), 39.4, -105.8, 39.9),
        ('-106.5', 39.4, -105.8, 39.9),
    ):
        with pytest.raises(TypeError, match='must be numbers'):
            build_map_layer_geojson(
                mock_extractor,
                bad_bbox,  # type: ignore[arg-type]
                zoom=10,
                attribute='ele_mt_sav',
            )
    for non_finite in (
        (float('nan'), 39.4, -105.8, 39.9),
        (-106.5, 39.4, float('inf'), 39.9),
    ):
        with pytest.raises(ValueError, match='must be finite'):
            build_map_layer_geojson(
                mock_extractor,
                non_finite,
                zoom=10,
                attribute='ele_mt_sav',
            )
    for inverted in (
        (-105.8, 39.4, -106.5, 39.9),
        (-106.5, 39.9, -105.8, 39.4),
        (-106.5, 39.4, -106.5, 39.9),
    ):
        with pytest.raises(ValueError, match='min_lon < max_lon'):
            build_map_layer_geojson(
                mock_extractor,
                inverted,
                zoom=10,
                attribute='ele_mt_sav',
            )
    for out_of_range in (
        (-181.0, 39.4, -179.0, 39.9),
        (-106.5, 89.0, -105.8, 91.0),
    ):
        with pytest.raises(ValueError, match='out of geographic range'):
            build_map_layer_geojson(
                mock_extractor,
                out_of_range,
                zoom=10,
                attribute='ele_mt_sav',
            )
    mock_extractor.read_subbasins.assert_not_called()

    # MAX_MAP_FEATURES truncation sets truncated=True and caps output count.
    monkeypatch.setattr(_static_attributes, 'MAX_MAP_FEATURES', 2)
    many_gdf = gpd.GeoDataFrame(
        {
            'HYBAS_ID': [1, 2, 3, 4],
            'SUB_AREA': [10.0, 20.0, 30.0, 40.0],
            'UP_AREA': [10.0, 30.0, 60.0, 100.0],
            'ele_mt_sav': [100.0, 200.0, 300.0, 400.0],
        },
        geometry=[
            box(-106.5 + 0.1 * i, 39.4, -106.4 + 0.1 * i, 39.5)
            for i in range(4)
        ],
        crs='EPSG:4326',
    )
    mock_extractor.read_subbasins.return_value = many_gdf
    fc_trunc = build_map_layer_geojson(
        mock_extractor,
        (-106.6, 39.3, -106.0, 39.6),
        zoom=10,
        attribute='ele_mt_sav',
    )
    assert fc_trunc['properties']['truncated'] is True
    assert fc_trunc['properties']['count'] == 2
    assert len(fc_trunc['features']) == 2
    assert [f['properties']['HYBAS_ID'] for f in fc_trunc['features']] == [
        1,
        2,
    ]
