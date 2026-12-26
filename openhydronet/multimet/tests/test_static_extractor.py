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

"""Unit and integration tests for Caravan Static Attributes Extractor."""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import pickle
import sys
import warnings
from pathlib import Path, PureWindowsPath
from typing import Any
from unittest import mock

import gcsfs
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely.geometry
import xarray as xr
import zarr
from numcodecs import Blosc
from numpy.exceptions import ComplexWarning

from openhydronet.multimet.static_extractor import (
    ATTRIBUTE_CATEGORIES,
    ATTRIBUTE_DEFINITIONS,
    ATTRIBUTE_REGISTRY,
    CARAVAN_CLIMATE_ALIASES,
    CARAVAN_CLIMATE_COLUMNS,
    CONTINENT_MAP,
    MAJORITY_PROPERTIES,
    NAN_CLIMATE_METRICS,
    POUR_POINT_PROPERTIES,
    AttributeDefinition,
    CatchmentAttributes,
    ERA5ClimateLoader,
    ERA5GriddedExtractor,
    ERA5TimeseriesZarrLoader,
    StaticAttributesExtractor,
    UnknownAttributeWarning,
    UnsupportedHydroATLASLevelError,
    _hydroatlas_store,
    batch_runner,
    calculate_fao_pm_pet,
    calculate_knoben_moisture_and_seasonality,
    compute_caravan_climate_metrics,
    compute_climate_metrics_from_dataframe,
    compute_pour_point_properties,
    expand_caravan_climate_aliases,
    get_attribute_definition,
    to_physical_units,
    unknown_attribute_keys,
)
from openhydronet.multimet.static_extractor._hydroatlas_store import (
    HydroATLASStore,
)
from openhydronet.multimet.static_extractor.cli import main as cli_main
from openhydronet.multimet.static_extractor.cli import parse_args
from openhydronet.multimet.static_extractor.climate import (
    is_complete_climate_indices_file,
)
from openhydronet.multimet.static_extractor.extractor import (
    ExtractorSpec,
    _worker_extract_polygon,
    _WorkerExtractTask,
)
from openhydronet.multimet.static_extractor.tools import (
    regenerate_era5_climate_tables as regen,
)
from openhydronet.multimet.utils import gcs as mm_gcs
from openhydronet.multimet.utils.storage import (
    cleanup_created_paths,
    is_dangerous_root,
)

pytestmark = pytest.mark.unit

_SYNTHETIC_ERA5_BANDS: tuple[tuple[str, float, dict[str, Any]], ...] = (
    ('era5land_total_precipitation', 0.004, {'units': 'm'}),
    ('era5land_temperature_2m', 18.0 + 273.15, {'units': 'K'}),
    ('era5land_dewpoint_temperature_2m', 12.0 + 273.15, {'units': 'K'}),
    ('era5land_surface_pressure', 98000.0, {'units': 'Pa'}),
    ('era5land_surface_net_solar_radiation', 180.0, {}),
    ('era5land_surface_net_thermal_radiation', -60.0, {}),
    ('era5land_u_component_of_wind_10m', 1.5, {}),
    ('era5land_v_component_of_wind_10m', 1.0, {}),
    ('era5land_potential_evaporation_DEPRECATED', -0.004, {'units': 'm'}),
)


# ---------------------------------------------------------------------------
# Shared synthetic test builders & fixtures
# ---------------------------------------------------------------------------


def _make_climate_record(
    *,
    gauge_id: str | None = None,
    hybas_id: int | None = None,
    include_native_pet: bool = True,
    fao_suffixed_only: bool = False,
    **overrides: Any,  # noqa: ANN401 - flexible test overrides
) -> dict[str, Any]:
    """Build a synthetic Level 12 Caravan climate JSONL record."""
    rec: dict[str, Any] = {}
    if gauge_id is not None:
        rec['gauge_id'] = gauge_id
    if hybas_id is not None:
        rec['HYBAS_ID'] = hybas_id
    rec.update(
        {
            'p_mean': 3.0,
            'frac_snow': 0.1,
            'high_prec_freq': 0.05,
            'high_prec_dur': 1.2,
            'low_prec_freq': 0.6,
            'low_prec_dur': 3.5,
        }
    )
    sfx = '_FAO_PM' if fao_suffixed_only else ''
    rec.update(
        {
            f'pet_mean{sfx}': 1.5,
            f'aridity{sfx}': 0.5,
            f'moisture_index{sfx}': 0.4,
            f'seasonality{sfx}': 0.2,
        }
    )
    if include_native_pet:
        rec.update(
            {
                'pet_mean_ERA5_LAND': 4.0,
                'aridity_ERA5_LAND': 1.0,
                'moisture_index_ERA5_LAND': 0.0,
                'seasonality_ERA5_LAND': 0.0,
            }
        )
    rec.update(overrides)
    return rec


def _write_gridded_era5_zarr(  # noqa: PLR0913 - flexible synthetic fixture
    zarr_dir: Path,
    *,
    lats: np.ndarray,
    lons: np.ndarray,
    n_times: int = 60,
    time_units: str = 'days since 2000-01-01',
    time_step: int = 1,
    variables: dict[str, tuple[np.ndarray, dict[str, Any]]] | None = None,
    zarr_format: int = 2,
    consolidate: bool = False,
) -> Path:
    """Create a synthetic gridded ERA5 Zarr store for tests."""
    root = zarr.open_group(str(zarr_dir), mode='w', zarr_format=zarr_format)
    root.create_array('latitude', data=lats)
    root.create_array('longitude', data=lons)
    t_arr = root.create_array(
        'time', data=np.arange(n_times, dtype=np.int64) * time_step
    )
    t_arr.attrs['units'] = time_units
    for name, (data, attrs) in (variables or {}).items():
        arr = root.create_array(name, data=data)
        for k, v in attrs.items():
            arr.attrs[k] = v
    if consolidate and zarr_format == 2:
        zarr.consolidate_metadata(str(zarr_dir))
    return zarr_dir


def _write_timeseries_era5_zarr(  # noqa: PLR0913 - flexible synthetic fixture
    zarr_dir: Path,
    *,
    basins: list[str] | np.ndarray,
    n_days: int = 60,
    start_date: str = '2000-01-01',
    basin_dim: str = 'basin',
    precip_val: float = 6.0,
    temp_val: float = 14.0,
    pet_fao_val: float = 3.0,
    pet_era5_val: float | None = -5.0,
    zarr_format: int = 2,
    consolidated: bool = True,
) -> Path:
    """Create a synthetic basin-level ERA5 timeseries Zarr store."""
    dates = pd.date_range(start_date, periods=n_days, freq='D')
    n_b = len(basins)
    data_vars: dict[str, tuple[tuple[str, str], np.ndarray]] = {
        'era5land_total_precipitation': (
            (basin_dim, 'date'),
            np.full((n_b, n_days), precip_val, dtype=np.float32),
        ),
        'era5land_temperature_2m': (
            (basin_dim, 'date'),
            np.full((n_b, n_days), temp_val, dtype=np.float32),
        ),
        'era5land_potential_evaporation_FAO_PENMAN_MONTEITH': (
            (basin_dim, 'date'),
            np.full((n_b, n_days), pet_fao_val, dtype=np.float32),
        ),
    }
    if pet_era5_val is not None:
        data_vars['era5land_potential_evaporation_DEPRECATED'] = (
            (basin_dim, 'date'),
            np.full((n_b, n_days), pet_era5_val, dtype=np.float32),
        )
    ds = xr.Dataset(
        data_vars=data_vars,
        coords={basin_dim: basins, 'date': dates.to_numpy()},
    )
    ds.to_zarr(
        str(zarr_dir),
        mode='w',
        zarr_format=zarr_format,
        consolidated=consolidated,
    )
    return zarr_dir


def _write_query_vector(
    path: Path,
    gauge_ids: list[str],
    geoms: list[Any],
    *,
    crs: str = 'EPSG:4326',
    id_col: str = 'gauge_id',
) -> Path:
    """Write a vector polygon file (GeoJSON or Shapefile)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame({id_col: gauge_ids}, geometry=geoms, crs=crs)
    if path.suffix.lower() == '.geojson':
        gdf.to_file(path, driver='GeoJSON')
    else:
        gdf.to_file(path)
    return path


class _FakeGCS:
    """In-memory mock of ``gcsfs.GCSFileSystem`` supporting file/dir APIs."""

    def __init__(
        self, objects: dict[str, bytes], *, timeout: int | None = None
    ) -> None:
        self._objects = objects
        self.timeout = timeout

    @staticmethod
    def _clean(path: str) -> str:
        return path.removeprefix('gs://').removeprefix('gcs://').rstrip('/')

    def exists(self, path: str) -> bool:
        clean = self._clean(path)
        return clean in self._objects or any(
            k.startswith(clean + '/') for k in self._objects
        )

    def ls(self, path: str) -> list[str]:
        prefix = self._clean(path) + '/'
        return sorted(k for k in self._objects if k.startswith(prefix))

    def find(self, path: str) -> list[str]:
        return self.ls(path)

    def cat_file(self, path: str) -> bytes:
        clean = self._clean(path)
        if clean not in self._objects:
            raise FileNotFoundError(clean)
        return self._objects[clean]

    def get(self, rpath: str, lpath: str, **_kwargs: object) -> None:
        Path(lpath).write_bytes(self.cat_file(rpath))

    def get_file(self, rpath: str, lpath: str, **_kwargs: object) -> None:
        Path(lpath).write_bytes(self.cat_file(rpath))

    def open(
        self, path: str, mode: str = 'rb', **kwargs: object
    ) -> io.BytesIO | io.StringIO:
        data = self.cat_file(path)
        if 'r' in mode and 'b' not in mode:
            return io.StringIO(
                data.decode(str(kwargs.get('encoding', 'utf-8')))
            )
        return io.BytesIO(data)


def _build_synthetic_hydroatlas_env(
    tmp_path: Path, *, include_native_pet: bool = True
) -> tuple[Path, Path, Path]:
    """Create a synthetic BasinATLAS shapefile, ERA5 table, and Zarr store."""
    poly1 = shapely.geometry.box(-87.0, 40.0, -86.0, 41.0)
    poly2 = shapely.geometry.box(-86.0, 40.0, -85.0, 41.0)
    gdf = gpd.GeoDataFrame(
        {
            'HYBAS_ID': [712000001, 712000002],
            'NEXT_DOWN': [712000002, 0],
            'SUB_AREA': [5000.0, 5000.0],
            'UP_AREA': [5000.0, 10000.0],
            'PFAF_ID': [742100, 742200],
            'ele_mt_uav': [210.0, 390.0],
            'ele_mt_sav': [200.0, 400.0],
            'slp_dg_sav': [10.0, 30.0],
            'pre_mm_syr': [800.0, 1200.0],
            'tmp_dc_syr': [100.0, 200.0],
            'ari_ix_sav': [50.0, 150.0],
            'cly_pc_sav': [20.0, 40.0],
            'snd_pc_sav': [50.0, 30.0],
            'slt_pc_sav': [30.0, 30.0],
            'for_pc_sse': [60.0, 20.0],
            'crp_pc_sse': [10.0, 50.0],
            'urb_pc_sse': [5.0, 15.0],
            'gwt_cm_sav': [100.0, 300.0],
            'swc_pc_syr': [40.0, 60.0],
            'inu_pc_smx': [2.0, 8.0],
            'glc_cl_smj': [4, 12],
            'clz_cl_smj': [7, 9],
            'lit_cl_smj': [1, 3],
            'dis_m3_pyr': [15.0, 45.0],
            'run_mm_syr': [300.0, 500.0],
        },
        geometry=[poly1, poly2],
        crs='EPSG:4326',
    )
    shp_path = tmp_path / 'synthetic_hydroatlas.shp'
    gdf.to_file(shp_path)

    era5_cache = tmp_path / 'era5_cache'
    era5_cache.mkdir(parents=True, exist_ok=True)
    rec1 = _make_climate_record(
        gauge_id='hybas_712000001', include_native_pet=include_native_pet
    )
    rec2 = _make_climate_record(
        gauge_id='hybas_712000002',
        include_native_pet=include_native_pet,
        p_mean=5.0,
        pet_mean=2.5,
        frac_snow=0.3,
        moisture_index=0.6,
        seasonality=0.4,
        high_prec_freq=0.09,
        high_prec_dur=1.6,
        low_prec_freq=0.4,
        low_prec_dur=2.5,
    )
    (era5_cache / 'na_climate_indices.txt').write_text(
        json.dumps(rec1) + '\n' + json.dumps(rec2) + '\n', encoding='utf-8'
    )

    lats = np.linspace(39.8, 41.2, 15, dtype=np.float32)
    lons = np.linspace(-87.2, -84.8, 25, dtype=np.float32)
    shape = (60, len(lats), len(lons))
    vars_dict: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
        'era5land_total_precipitation': (
            np.full(shape, 4.0, dtype=np.float32),
            {},
        ),
        'era5land_temperature_2m': (
            np.full(shape, 15.0, dtype=np.float32),
            {},
        ),
        'era5land_potential_evaporation_FAO_PENMAN_MONTEITH': (
            np.full(shape, 2.0, dtype=np.float32),
            {},
        ),
    }
    if include_native_pet:
        vars_dict['potential_evaporation'] = (
            np.full(shape, 4.0, dtype=np.float32),
            {},
        )
    zarr_dir = _write_gridded_era5_zarr(
        tmp_path / 'synthetic_era5.zarr',
        lats=lats,
        lons=lons,
        n_times=60,
        variables=vars_dict,
    )
    return shp_path, era5_cache, zarr_dir


@pytest.fixture
def synthetic_env(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Provide default synthetic BasinATLAS shapefile, ERA5 cache, and Zarr."""
    return _build_synthetic_hydroatlas_env(tmp_path, include_native_pet=True)


# ---------------------------------------------------------------------------
# Schema, config immutability, and HydroATLAS v1.0 unit verification
# ---------------------------------------------------------------------------


def test_schema_hydroatlas_units_and_immutability() -> None:
    """Verify HydroATLAS v1.0 units and frozen configuration containers."""
    assert len(MAJORITY_PROPERTIES) == 10
    assert isinstance(MAJORITY_PROPERTIES, tuple)
    assert isinstance(POUR_POINT_PROPERTIES, tuple)
    assert isinstance(CARAVAN_CLIMATE_COLUMNS, tuple)
    with pytest.raises(TypeError):
        CONTINENT_MAP[1] = 'xx'  # type: ignore[index]
    with pytest.raises(TypeError):
        NAN_CLIMATE_METRICS['p_mean'] = 1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        ATTRIBUTE_DEFINITIONS['tmp_dc_s01'] = {}  # type: ignore[index]

    ero = ATTRIBUTE_REGISTRY['ero_kh_sav']
    assert ero.name == 'Soil Erosion'
    assert ero.native_unit == 'kg/ha/yr'
    assert ero.physical_unit == 'kg/ha/yr'
    assert ero.scale == 1.0
    assert 'GloSEM' in ero.description

    nli = ATTRIBUTE_REGISTRY['nli_ix_sav']
    assert (nli.native_unit, nli.physical_unit, nli.scale) == (
        'index * 100',
        'index',
        0.01,
    )
    pop = ATTRIBUTE_REGISTRY['pop_ct_usu']
    assert (pop.native_unit, pop.physical_unit, pop.scale) == (
        'thousands',
        'people',
        1000.0,
    )
    assert 'thousands' in pop.description

    for hft_key in ('hft_ix_s09', 'hft_ix_s93'):
        hft = ATTRIBUTE_REGISTRY[hft_key]
        assert (hft.native_unit, hft.physical_unit, hft.scale) == (
            'index * 10',
            'index (0-50)',
            0.1,
        )

    assert 'rdl_km_sav' not in ATTRIBUTE_REGISTRY
    assert 'rdd_mk_sav' in ATTRIBUTE_REGISTRY
    for soil_key in ('cly_pc_sav', 'slt_pc_sav', 'snd_pc_sav'):
        desc = ATTRIBUTE_REGISTRY[soil_key].description.lower()
        assert 'mass' in desc or 'weight' in desc
        assert 'volumetric' not in desc


def test_schema_registry_and_physical_unit_conversion() -> None:
    """Verify legacy view, typed registry, and to_physical_units scaling."""
    assert ATTRIBUTE_DEFINITIONS['tmp_dc_s01']['category'] == 'Climate'
    assert ATTRIBUTE_DEFINITIONS['tmp_dc_s01']['scale'] == 0.1
    assert ATTRIBUTE_DEFINITIONS['tmp_dc_s01']['unit'] == '°C'
    assert ATTRIBUTE_DEFINITIONS['glc_pc_s22']['category'] == 'Land Cover'
    assert ATTRIBUTE_DEFINITIONS['ele_mt_sav']['category'] == 'Topography'
    assert ATTRIBUTE_DEFINITIONS['p_mean']['category'] == 'Climate'

    tmp = get_attribute_definition('tmp_dc_syr')
    assert isinstance(tmp, AttributeDefinition)
    assert tmp.scale == 0.1
    assert tmp.physical_unit == '°C'
    assert tmp.category in ATTRIBUTE_CATEGORIES
    assert get_attribute_definition('not_an_attribute') is None

    for key in MAJORITY_PROPERTIES:
        assert ATTRIBUTE_REGISTRY[key].aggregation == 'majority'
        assert ATTRIBUTE_REGISTRY[key].scale == 1.0
    for key in POUR_POINT_PROPERTIES:
        assert ATTRIBUTE_REGISTRY[key].aggregation == 'pour_point_sum'
    for key in CARAVAN_CLIMATE_COLUMNS:
        assert ATTRIBUTE_REGISTRY[key].source == 'era5_climate'

    phys = to_physical_units(
        {
            'tmp_dc_syr': 100,
            'frac_snow': 0.1,
            'glc_cl_smj': 4,
            'slp_dg_sav': 123.4567,
            'ero_kh_sav': 50.0,
            'nli_ix_sav': 250.0,
            'pop_ct_usu': 12.5,
        }
    )
    assert np.isclose(phys['tmp_dc_syr'], 10.0)
    assert np.isclose(phys['frac_snow'], 10.0)
    assert phys['glc_cl_smj'] == 4
    assert isinstance(phys['glc_cl_smj'], int)
    assert np.isclose(phys['slp_dg_sav'], 12.34567)
    assert np.isclose(phys['ero_kh_sav'], 50.0)
    assert np.isclose(phys['nli_ix_sav'], 2.5)
    assert np.isclose(phys['pop_ct_usu'], 12500.0)
    assert np.isnan(to_physical_units({'tmp_dc_syr': np.nan})['tmp_dc_syr'])
    assert np.isnan(to_physical_units({'tmp_dc_syr': None})['tmp_dc_syr'])

    assert unknown_attribute_keys(
        {'tmp_dc_syr': 1, 'mystery': 2, 'other': 3}
    ) == ('mystery', 'other')
    with pytest.warns(UnknownAttributeWarning):
        passthrough = to_physical_units({'tmp_dc_syr': 100, 'mystery': 7})
    assert passthrough['mystery'] == 7
    with pytest.raises(KeyError):
        to_physical_units({'mystery': 7}, strict=True)


def test_catchment_attributes_container_round_trip() -> None:
    """Verify CatchmentAttributes immutability, pickling, and serialization."""
    res = CatchmentAttributes(
        catchment_id=12345,  # type: ignore[arg-type]
        attributes={
            'basin_area': 10.0,
            'area': 10.0,
            'tmp_dc_syr': 150.0,
            'glc_cl_smj': 4,
            'p_mean': np.nan,
        },
        area_km2=10.0,
        area_fraction_used_for_aggregation=0.9,
        subbasin_ids=(712000001, 712000002),
        subbasin_weights_km2=(6.0, 3.0),
        min_overlap_threshold_km2=0.5,
        era5_source='hybas',
    )
    assert res.catchment_id == '12345'
    assert res.n_subbasins == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.area_km2 = 1.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        res.attributes['tmp_dc_syr'] = 0.0  # type: ignore[index]

    updated = res.with_attributes({'p_mean': 3.0})
    assert np.isnan(res.attributes['p_mean'])
    assert updated.attributes['p_mean'] == 3.0

    d = res.to_dict()
    payload = json.loads(
        json.dumps(
            {
                **d,
                'attributes': {
                    k: (None if isinstance(v, float) and np.isnan(v) else v)
                    for k, v in d['attributes'].items()  # type: ignore[union-attr]
                },
            }
        )
    )
    rebuilt = CatchmentAttributes.from_dict(payload)
    assert payload['attributes']['p_mean'] is None
    assert rebuilt.catchment_id == res.catchment_id
    assert np.isnan(rebuilt.attributes['p_mean'])
    assert np.isclose(res.physical_units()['tmp_dc_syr'], 15.0)
    assert res.to_series().name == '12345'

    with pytest.raises(ValueError, match='same length'):
        CatchmentAttributes(
            catchment_id='x',
            attributes={},
            area_km2=1.0,
            area_fraction_used_for_aggregation=1.0,
            subbasin_ids=(1,),
            subbasin_weights_km2=(),
        )
    with pytest.raises(ValueError, match='Missing required fields'):
        CatchmentAttributes.from_dict({'catchment_id': 'x'})


# ---------------------------------------------------------------------------
# Climate equations & loaders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('rad_units', 'scale'),
    [
        ('W/m^2', 1.0),
        ('J/m^2/day', 86400.0),
        ('J/m^2/hr', 3600.0),
        ('MJ/m^2/day', 0.0864),
    ],
)
def test_fao_pm_pet_calculation(rad_units: str, scale: float) -> None:
    """Verify FAO-56 Penman-Monteith PET across supported radiation units."""
    dates = pd.date_range('2020-01-01', periods=5, freq='D')
    base_kwargs: dict[str, Any] = {
        'surface_pressure_kpa': pd.Series([101.3] * 5, index=dates),
        'temperature_2m_c': pd.Series(
            [20.0, 25.0, 15.0, 30.0, 10.0], index=dates
        ),
        'dewpoint_temperature_2m_c': pd.Series(
            [15.0, 18.0, 10.0, 20.0, 5.0], index=dates
        ),
        'u_component_of_wind_10m': pd.Series([2.0] * 5, index=dates),
        'v_component_of_wind_10m': pd.Series([1.5] * 5, index=dates),
        'surface_net_solar_radiation_mean': pd.Series(
            [200.0 * scale] * 5, index=dates
        ),
        'surface_net_thermal_radiation_mean': pd.Series(
            [-50.0 * scale] * 5, index=dates
        ),
    }
    pet = calculate_fao_pm_pet(**base_kwargs, radiation_units=rad_units)
    expected = np.array(
        [3.96304676, 4.74326908, 3.49355904, 5.65530986, 3.0010607]
    )
    np.testing.assert_allclose(pet.to_numpy(), expected, rtol=1e-6)

    with pytest.raises(ValueError, match=r'Unsupported.*radiation_units'):
        calculate_fao_pm_pet(**base_kwargs, radiation_units='ergs/cm^2')


def test_knoben_and_extremes_and_nan_t_col() -> None:
    """Verify Knoben indices, spell extremes, NaN PET, and all-NaN temp."""
    dates = pd.date_range('2020-01-01', periods=365, freq='D')
    doy = dates.dayofyear
    p = pd.Series(3.0 + 2.0 * np.cos(2 * np.pi * doy / 365.0), index=dates)
    pet = pd.Series(3.0 - 2.0 * np.cos(2 * np.pi * doy / 365.0), index=dates)
    mi, seas = calculate_knoben_moisture_and_seasonality(p, pet)
    assert -1.0 <= mi <= 1.0
    assert seas >= 0.0

    mi_nan, seas_nan = calculate_knoben_moisture_and_seasonality(
        p, pd.Series(np.nan, index=dates)
    )
    assert np.isnan(mi_nan)
    assert np.isnan(seas_nan)

    dates100 = pd.date_range('2020-01-01', periods=100, freq='D')
    p_vals = np.ones(100) * 2.0
    p_vals[10:13] = 12.0
    p_vals[20:25] = 0.5
    metrics = compute_caravan_climate_metrics(
        pd.Series(p_vals, index=dates100),
        pd.Series(np.full(100, 15.0), index=dates100),
        pd.Series(np.full(100, 3.0), index=dates100),
    )
    assert metrics['high_prec_dur'] == 3.0
    assert metrics['low_prec_dur'] == 5.0
    assert metrics['frac_snow'] == 0.0

    df_nan_t = pd.DataFrame(
        {
            'total_precipitation': np.full(100, 4.0),
            'temperature_2m': np.full(100, np.nan),
            'pet_fao': np.full(100, 2.0),
            'pet_era5': np.full(100, 3.0),
        },
        index=dates100,
    )
    m_nan_t = compute_climate_metrics_from_dataframe(
        df_nan_t, baseline_years=None
    )
    assert np.isclose(m_nan_t['p_mean'], 4.0)
    assert np.isclose(m_nan_t['pet_mean_FAO_PM'], 2.0)
    assert np.isclose(m_nan_t['pet_mean_ERA5_LAND'], 3.0)
    assert np.isnan(m_nan_t['frac_snow'])

    p_half = np.full(365, np.nan)
    p_half[:180] = 0.2
    m_half = compute_caravan_climate_metrics(
        pd.Series(p_half, index=dates),
        pd.Series(np.full(365, 10.0), index=dates),
        pet_era5=pet,
        pet_fao=pet,
    )
    assert np.isclose(m_half['low_prec_freq'], 1.0)
    assert np.isclose(m_half['high_prec_freq'], 0.0)


# ---------------------------------------------------------------------------
# Pour-point, majority vote, CRS reprojection, and zero-area touches
# ---------------------------------------------------------------------------


def test_pour_point_traversal_cycles_and_nodata() -> None:
    """Verify NEXT_DOWN outlet tracking, >=0.5 alignment, cycles, and nodata."""
    basin_data = {
        'HYBAS_ID': [712000001, 712000002, 712000003],
        'NEXT_DOWN': [712000002, 712000003, 0],
        'SUB_AREA': [100.0, 100.0, 100.0],
        'weights': [80.0, 90.0, 95.0],
        'dis_m3_pyr': [10.0, 20.0, 50.0],
    }
    assert (
        compute_pour_point_properties(
            basin_data, pour_point_properties=['dis_m3_pyr']
        )['dis_m3_pyr']
        == 50.0
    )

    hop_data = {
        'HYBAS_ID': [1, 2, 3],
        'NEXT_DOWN': [2, 3, 999],
        'SUB_AREA': [100.0, 100.0, 100.0],
        'weights': [95.0, 70.0, 50.0],
        'dis_m3_pyr': [5.0, 15.0, 40.0],
    }
    assert (
        compute_pour_point_properties(
            hop_data,
            min_overlap_threshold=60.0,
            pour_point_properties=['dis_m3_pyr'],
        )['dis_m3_pyr']
        == 40.0
    )

    cycle_data = {
        'HYBAS_ID': [101, 102],
        'NEXT_DOWN': [102, 101],
        'SUB_AREA': [100.0, 100.0],
        'weights': [90.0, 80.0],
        'dis_m3_pyr': [10.0, 20.0],
        'lkv_mc_usu': [-999.0, 15.0],
    }
    res_cyc = compute_pour_point_properties(
        cycle_data, pour_point_properties=['dis_m3_pyr', 'lkv_mc_usu']
    )
    assert np.isclose(res_cyc['dis_m3_pyr'], 20.0)
    assert np.isclose(res_cyc['lkv_mc_usu'], 15.0)

    assert np.isnan(
        compute_pour_point_properties(
            {'weights': [], 'SUB_AREA': []},
            pour_point_properties=['dis_m3_pyr'],
        )['dis_m3_pyr']
    )
    assert np.isnan(
        compute_pour_point_properties(
            {
                'HYBAS_ID': [201],
                'NEXT_DOWN': [0],
                'SUB_AREA': [100.0],
                'weights': [90.0],
                'dis_m3_pyr': [-9999.0],
            },
            pour_point_properties=['dis_m3_pyr'],
        )['dis_m3_pyr']
    )


def test_projected_crs_zero_area_touch_and_large_majority_codes(
    tmp_path: Path, synthetic_env: tuple[Path, Path, Path]
) -> None:
    """Verify EPSG:3857 reprojection, zero-area touches, and large class IDs."""
    _, era5_cache, _ = synthetic_env
    poly_west = shapely.geometry.box(-87.0, 40.0, -86.0, 41.0)
    poly_east = shapely.geometry.box(-86.0, 40.0, -85.0, 41.0)
    gdf = gpd.GeoDataFrame(
        {
            'HYBAS_ID': [712000001, 112000002],
            'NEXT_DOWN': [0, 0],
            'SUB_AREA': [5000.0, 5000.0],
            'UP_AREA': [5000.0, 5000.0],
            'ele_mt_sav': [200.0, 400.0],
            'glc_cl_smj': [10_000_000, -1],
            'clz_cl_smj': [-999, -1],
        },
        geometry=[poly_west, poly_east],
        crs='EPSG:4326',
    )
    shp_path = tmp_path / 'touch_and_class.shp'
    gdf.to_file(shp_path)

    extractor = StaticAttributesExtractor(
        gdb_path=shp_path, era5_cache_dir=era5_cache, era5_source='hybas'
    )
    touch_poly = shapely.geometry.box(-86.8, 40.2, -86.0, 40.8)
    projected_gdf = gpd.GeoDataFrame(
        {'gauge_id': ['proj_touch']}, geometry=[touch_poly], crs='EPSG:4326'
    ).to_crs(epsg=3857)
    res = extractor.extract_attributes_for_polygon(
        projected_gdf, era5_source='hybas'
    )
    assert res.catchment_id == 'proj_touch'
    assert res.n_subbasins == 1
    assert res.subbasin_ids == (712000001,)
    assert np.isclose(res.attributes['ele_mt_sav'], 200.0)
    assert res.attributes['glc_cl_smj'] == 10_000_000
    assert np.isnan(res.attributes['clz_cl_smj'])


# ---------------------------------------------------------------------------
# End-to-end extraction, batch, file IO, workers, and priority routing
# ---------------------------------------------------------------------------


def test_extract_attributes_for_polygon_end_to_end(
    synthetic_env: tuple[Path, Path, Path],
) -> None:
    """Verify polygon extraction across continuous, categorical, and ERA5."""
    shp_path, era5_cache, zarr_dir = synthetic_env
    extractor = StaticAttributesExtractor(
        gdb_path=shp_path,
        era5_cache_dir=era5_cache,
        gridded_era5_uri=str(zarr_dir),
    )

    query_poly = shapely.geometry.box(-86.25, 40.1, -85.25, 40.9)
    feature = {
        'type': 'Feature',
        'properties': {'gauge_id': 'test_basin_01'},
        'geometry': shapely.geometry.mapping(query_poly),
    }

    res = extractor.extract_attributes_for_polygon(feature, era5_source='hybas')
    assert isinstance(res, CatchmentAttributes)
    assert res.catchment_id == 'test_basin_01'
    assert res.n_subbasins == 2
    assert set(res.subbasin_ids) == {712000001, 712000002}
    assert res.era5_source == 'hybas'
    assert np.isclose(res.area_km2, res.attributes['basin_area'])

    attrs = res.attributes
    assert np.isclose(attrs['ele_mt_sav'], 350.0, rtol=1e-3)
    assert np.isclose(attrs['slp_dg_sav'], 25.0, rtol=1e-3)
    assert np.isclose(attrs['tmp_dc_syr'], 175.0, rtol=1e-3)
    assert attrs['glc_cl_smj'] == 12
    assert np.isclose(attrs['dis_m3_pyr'], 45.0)
    assert np.isclose(attrs['p_mean'], 4.5, rtol=1e-3)
    assert np.isclose(attrs['pet_mean_FAO_PM'], 2.25, rtol=1e-3)
    assert np.isclose(attrs['pet_mean_ERA5_LAND'], 4.0, rtol=1e-3)

    phys = res.physical_units()
    assert np.isclose(phys['tmp_dc_syr'], 17.5, rtol=1e-3)
    assert np.isclose(phys['slp_dg_sav'], 2.5, rtol=1e-3)
    assert CatchmentAttributes.from_dict(res.to_dict()) == res

    res_grid = extractor.extract_attributes_for_polygon(
        query_poly, catchment_id='b_grid', era5_source='gridded'
    )
    assert res_grid.era5_source == 'gridded'
    assert np.isclose(res_grid.attributes['p_mean'], 4.0)
    assert np.isclose(res_grid.attributes['pet_mean_FAO_PM'], 2.0)
    assert np.isclose(res_grid.attributes['pet_mean_ERA5_LAND'], 4.0)

    res_offshore = extractor.extract_attributes_for_polygon(
        shapely.geometry.box(-89.0, 40.1, -88.5, 40.5),
        catchment_id='offshore',
        era5_source='hybas',
    )
    assert res_offshore.n_subbasins == 0
    assert np.isnan(res_offshore.attributes['ele_mt_sav'])

    res_over_half = extractor.extract_attributes_for_polygon(
        query_poly,
        catchment_id='over_half',
        min_overlap_threshold=1e6,
        era5_source='hybas',
    )
    assert np.isclose(res_over_half.attributes['ele_mt_sav'], 400.0)

    res_sliver = extractor.extract_attributes_for_polygon(
        shapely.geometry.box(-86.1, 40.1, -85.9, 40.3),
        catchment_id='sliver',
        min_overlap_threshold=1e6,
        era5_source='hybas',
    )
    assert np.isnan(res_sliver.attributes['ele_mt_sav'])

    assert (
        extractor.extract_attributes_for_polygon(
            query_poly, catchment_id='b_auto'
        ).era5_source
        == 'hybas'
    )
    assert (
        extractor.extract_attributes_for_polygon(
            query_poly, catchment_id='b_pref', prefer_gridded_over_hybas=True
        ).era5_source
        == 'gridded'
    )

    ext_no_era5 = StaticAttributesExtractor(gdb_path=shp_path)
    with pytest.raises(
        ValueError, match='At least one ERA5 climate source must be configured'
    ):
        ext_no_era5.extract_attributes_for_polygon(
            query_poly, catchment_id='b_err'
        )
    with pytest.raises(ValueError, match='catchment_id must be provided'):
        extractor.extract_attributes_for_polygon(
            query_poly, era5_source='hybas'
        )


def test_extract_attributes_batch_file_io_and_workers(tmp_path: Path) -> None:
    """Verify batch/file extraction, multiprocessing workers, and CSV export."""
    shp_path, era5_cache, zarr_dir = _build_synthetic_hydroatlas_env(
        tmp_path, include_native_pet=False
    )
    ts_zarr = _write_timeseries_era5_zarr(
        tmp_path / 'era5_ts.zarr', basins=['g1']
    )
    extractor = StaticAttributesExtractor(
        gdb_path=shp_path,
        era5_cache_dir=era5_cache,
        gridded_era5_uri=str(zarr_dir),
        era5_timeseries_zarr=str(ts_zarr),
    )

    b1 = shapely.geometry.box(-86.8, 40.2, -86.2, 40.8)
    b2 = shapely.geometry.box(-85.8, 40.2, -85.2, 40.8)
    batch_res = extractor.extract_attributes_batch(
        [
            {
                'type': 'Feature',
                'properties': {'gauge_id': 'g1'},
                'geometry': shapely.geometry.mapping(b1),
            },
            {
                'type': 'Feature',
                'properties': {'gauge_id': 'g2'},
                'geometry': shapely.geometry.mapping(b2),
            },
        ]
    )
    assert [r.catchment_id for r in batch_res] == ['g1', 'g2']
    assert batch_res[0].era5_source == 'timeseries'
    assert batch_res[1].era5_source == 'hybas'
    assert np.isclose(batch_res[0].attributes['p_mean'], 6.0)
    assert np.isclose(batch_res[1].attributes['p_mean'], 5.0)
    assert np.isnan(batch_res[1].attributes['pet_mean_ERA5_LAND'])

    with pytest.raises(TypeError, match='GeoJSON Feature'):
        extractor.extract_attributes_batch(['not_a_dict'])  # type: ignore[list-item]

    csv_df = extractor.export_caravan_csv(batch_res)
    assert next(iter(csv_df.columns)) == 'basin_area'
    assert list(csv_df.columns)[1:] == sorted(csv_df.columns[1:])

    geojson_path = _write_query_vector(
        tmp_path / 'basins.geojson', ['g1', 'g2'], [b1, b2]
    )
    out_csv = tmp_path / 'extracted.csv'
    df_mp = extractor.extract_attributes_from_file(
        geojson_path, output_csv_path=out_csv, workers=2, show_progress=False
    )
    assert out_csv.exists()
    assert np.isclose(df_mp.loc['g1', 'p_mean'], 6.0)
    assert np.isclose(df_mp.loc['g2', 'p_mean'], 5.0)

    unpickled = pickle.loads(pickle.dumps(batch_res[0]))  # noqa: S301
    assert unpickled.catchment_id == 'g1'
    w_res = _worker_extract_polygon(
        _WorkerExtractTask(
            geom=b1,
            gid='w1',
            min_overlap_threshold=0.0,
            era5_source='hybas',
            spec=ExtractorSpec(
                gdb_path=str(shp_path),
                era5_cache_dir=str(era5_cache),
                gridded_era5_uri=str(zarr_dir),
            ),
            skip_climate=False,
        )
    )
    assert isinstance(w_res, CatchmentAttributes)
    assert w_res.catchment_id == 'w1'

    with pytest.raises(FileNotFoundError):
        StaticAttributesExtractor(gdb_path=tmp_path / 'missing.shp')
    with pytest.raises(ValueError, match="ID column 'bad_col' not found"):
        extractor.extract_attributes_from_file(
            geojson_path, id_column='bad_col', show_progress=False
        )
    with pytest.raises(KeyError, match='not found in era5_timeseries_zarr'):
        extractor.extract_attributes_for_polygon(
            b2, catchment_id='g2', era5_source='timeseries'
        )

    cli_csv = tmp_path / 'cli_pref_grid.csv'
    cli_main(
        [
            '--input',
            str(geojson_path),
            '--output',
            str(cli_csv),
            '--gdb-path',
            str(shp_path),
            '--era5-timeseries-zarr',
            str(ts_zarr),
            '--era5-cache-dir',
            str(era5_cache),
            '--gridded-era5-uri',
            str(zarr_dir),
            '--prefer-gridded-over-hybas',
        ]
    )
    df_cli = pd.read_csv(cli_csv, index_col=0)
    assert np.isclose(df_cli.loc['g1', 'p_mean'], 6.0)
    assert np.isclose(df_cli.loc['g2', 'p_mean'], 4.0)


# ---------------------------------------------------------------------------
# Zarr v2 (Blosc + |S bytes) and Zarr v3 in-place append regression tests
# ---------------------------------------------------------------------------


def test_append_attributes_to_zarr_v2_blosc_and_v3_in_place(
    tmp_path: Path,
) -> None:
    """Verify in-place Zarr v2/v3 static updates never clobber timeseries."""
    shp_path, era5_cache, _ = _build_synthetic_hydroatlas_env(
        tmp_path, include_native_pet=False
    )
    extractor = StaticAttributesExtractor(
        gdb_path=shp_path, era5_cache_dir=era5_cache, era5_source='hybas'
    )
    with pytest.raises(FileNotFoundError):
        extractor.append_attributes_to_zarr(
            tmp_path / 'missing.zarr', 'b1', {'ele_mt_sav': 1.0}
        )

    zarr_v2 = tmp_path / 'master_v2.zarr'
    precip_data = np.arange(6, dtype=np.float32).reshape(2, 3)
    ds_v2 = xr.Dataset(
        data_vars={'precip': (('basin', 'date'), precip_data)},
        coords={
            'basin': np.array([b'b1', b'b2'], dtype='|S4'),
            'date': pd.date_range('2000-01-01', periods=3, freq='D'),
        },
    )
    ds_v2.to_zarr(
        str(zarr_v2),
        mode='w',
        zarr_format=2,
        consolidated=True,
        encoding={'precip': {'compressor': Blosc(cname='zstd', clevel=3)}},
    )
    precip_zarray_before = (zarr_v2 / 'precip' / '.zarray').read_text(
        encoding='utf-8'
    )

    with pytest.raises(KeyError, match="not found in 'basin' coordinate"):
        extractor.append_attributes_to_zarr(
            zarr_v2, 'unknown', {'ele_mt_sav': 250.0}
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        extractor.append_attributes_to_zarr(
            zarr_v2,
            'b1',
            attributes={
                'ele_mt_sav': 250.0,
                'flag_bool': True,
                'label': 'skip',
                'cplx_val': np.complex128(1 + 2j),
            },
        )
    assert not [w for w in caught if issubclass(w.category, ComplexWarning)]

    typed = CatchmentAttributes(
        catchment_id='b2',
        attributes={'ele_mt_sav': 410.0, 'glc_cl_smj': 12},
        area_km2=42.0,
        area_fraction_used_for_aggregation=1.0,
    )
    extractor.append_attributes_to_zarr(zarr_v2, 'b2', attributes=typed)

    assert (zarr_v2 / 'precip' / '.zarray').read_text(
        encoding='utf-8'
    ) == precip_zarray_before
    assert (zarr_v2 / '.zmetadata').exists()
    with xr.open_zarr(str(zarr_v2), consolidated=True) as re_v2:
        np.testing.assert_array_equal(re_v2['precip'].to_numpy(), precip_data)
        assert re_v2['caravan_ele_mt_sav'].dtype == np.float64
        np.testing.assert_allclose(
            re_v2['caravan_ele_mt_sav'].to_numpy(), [250.0, 410.0]
        )
        assert np.isnan(re_v2['caravan_glc_cl_smj'].to_numpy()[0])
        assert np.isclose(re_v2['caravan_glc_cl_smj'].to_numpy()[1], 12.0)
        assert 'caravan_flag_bool' not in re_v2
        assert 'caravan_label' not in re_v2
        assert 'caravan_cplx_val' not in re_v2

    # Zarr v3 store (default inline consolidated metadata)
    zarr_v3 = tmp_path / 'master_v3.zarr'
    ds_v3 = xr.Dataset(
        data_vars={'precip': (('basin', 'date'), precip_data)},
        coords={'basin': ['b1', 'b2'], 'date': np.arange(3)},
    )
    ds_v3.to_zarr(str(zarr_v3), mode='w', zarr_format=3)
    extractor.append_attributes_to_zarr(
        zarr_v3, 'b1', attributes={'ele_mt_sav': 300.0, 'is_gauged': False}
    )
    with xr.open_zarr(str(zarr_v3)) as re_v3:
        np.testing.assert_array_equal(re_v3['precip'].to_numpy(), precip_data)
        assert np.isclose(re_v3['caravan_ele_mt_sav'].to_numpy()[0], 300.0)
        assert np.isnan(re_v3['caravan_ele_mt_sav'].to_numpy()[1])
        assert 'caravan_is_gauged' not in re_v3

    with pytest.raises(ValueError, match='No attributes'):
        extractor.append_attributes_to_zarr(zarr_v3, 'b1', attributes={})


def test_append_attributes_to_zarr_shape_validation_and_mid_loop_metadata(
    tmp_path: Path, synthetic_env: tuple[Path, Path, Path]
) -> None:
    """Verify shape pre-validation and mid-loop metadata consolidation."""
    shp_path, era5_cache, _ = synthetic_env
    extractor = StaticAttributesExtractor(
        gdb_path=shp_path, era5_cache_dir=era5_cache, era5_source='hybas'
    )
    zarr_v2 = tmp_path / 'master_guard.zarr'
    xr.Dataset(
        data_vars={'precip': (('basin', 'date'), np.zeros((2, 2)))},
        coords={'basin': ['b1', 'b2'], 'date': np.arange(2)},
    ).to_zarr(str(zarr_v2), mode='w', zarr_format=2, consolidated=True)

    root_v2 = zarr.open_group(str(zarr_v2), mode='r+')
    bad_arr = root_v2.create_array(
        'caravan_bad_shape', shape=(2, 2), dtype=np.float64
    )
    bad_arr.attrs['_ARRAY_DIMENSIONS'] = ['basin', 'date']
    zarr.consolidate_metadata(str(zarr_v2))
    with pytest.raises(ValueError, match=r'expected \(2,\)'):
        extractor.append_attributes_to_zarr(
            zarr_v2,
            'b1',
            attributes={'never_created': 1.0, 'bad_shape': 2.0},
        )
    assert 'caravan_never_created' not in zarr.open_group(
        str(zarr_v2), mode='r'
    )

    orig_upsert = StaticAttributesExtractor._upsert_zarr_attr_array  # noqa: SLF001
    calls = 0

    def _fail_second(
        root: zarr.Group,
        var_name: str,
        shape_and_idx: tuple[int, int],
        value: float,
        *,
        zarr_format: int,
    ) -> bool:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('simulated mid-loop write error')
        return orig_upsert(
            root, var_name, shape_and_idx, value, zarr_format=zarr_format
        )

    with (
        mock.patch.object(
            StaticAttributesExtractor,
            '_upsert_zarr_attr_array',
            staticmethod(_fail_second),
        ),
        pytest.raises(RuntimeError, match='simulated mid-loop'),
    ):
        extractor.append_attributes_to_zarr(
            zarr_v2, 'b1', attributes={'partial_ok': 9.0, 'partial_boom': 10.0}
        )
    with xr.open_zarr(str(zarr_v2), consolidated=True) as re_v2_mid:
        assert 'caravan_partial_ok' in re_v2_mid
        assert np.isclose(re_v2_mid['caravan_partial_ok'].to_numpy()[0], 9.0)


# ---------------------------------------------------------------------------
# CLI flag validation (including comma-separated --era5-source)
# ---------------------------------------------------------------------------

_BASE_CLI_ARGV = ['--input', 'b.geojson', '--output', 'a.csv']


@pytest.mark.parametrize(
    'extra_argv',
    [
        [],
        ['--gdb-path', '/data/gdb', '--era5-source', 'hybas'],
        ['--gdb-path', '/data/gdb', '--era5-source', 'gridded'],
        [
            '--gdb-path',
            '/data/gdb',
            '--era5-source',
            'timeseries,gridded',
            '--era5-timeseries-zarr',
            '/data/ts.zarr',
        ],
    ],
)
def test_cli_validation_errors(extra_argv: list[str]) -> None:
    """Verify CLI parser rejects missing HydroATLAS or ERA5 token sources."""
    with pytest.raises(SystemExit):
        parse_args([*_BASE_CLI_ARGV, *extra_argv])


def test_cli_and_extractor_init_comma_source_validation(
    tmp_path: Path, synthetic_env: tuple[Path, Path, Path]
) -> None:
    """Verify valid CLI flags (--id-col alias) and __init__ token checks."""
    args = parse_args(
        [
            *_BASE_CLI_ARGV,
            '--gdb-path',
            '/data/BasinATLAS_v10.gdb',
            '--era5-source',
            'hybas',
            '--era5-cache-dir',
            '/data/era5_climate',
            '--id-col',
            'basin_id',
            '-w',
            '4',
        ]
    )
    assert args.id_column == 'basin_id'
    assert args.workers == 4

    with pytest.raises(SystemExit):
        batch_runner.parse_args(
            [
                '-o',
                str(tmp_path / 'out'),
                '--gdb-path',
                '/data/gdb',
                '--era5-source',
                'timeseries,gridded',
                '--era5-timeseries-zarr',
                '/data/ts.zarr',
            ]
        )

    shp_path, era5_cache, _ = synthetic_env
    ts_zarr = _write_timeseries_era5_zarr(tmp_path / 'ts.zarr', basins=['b1'])
    with pytest.raises(ValueError, match='gridded_era5_uri'):
        StaticAttributesExtractor(
            gdb_path=shp_path,
            era5_source='timeseries,gridded',
            era5_timeseries_zarr=ts_zarr,
            era5_cache_dir=era5_cache,
        )


# ---------------------------------------------------------------------------
# Gridded ERA5, partial-coverage FAO-PM fallback, and timeseries Zarr loader
# ---------------------------------------------------------------------------


def test_era5_gridded_units_cosine_weighting_and_partial_fao_fallback(
    tmp_path: Path,
) -> None:
    """Verify gridded units, cos-lat weighting, and <80% FAO-PM aux fallback."""
    lats = np.linspace(40.05, 40.95, 10, dtype=np.float64)
    lons = np.linspace(-86.95, -86.05, 10, dtype=np.float64)
    shape = (30, len(lats), len(lons))

    pet_fao_partial = np.full(shape, 2.0, dtype=np.float32)
    pet_fao_partial[:, :, :5] = np.nan
    variables = {
        name: (np.full(shape, val, dtype=np.float32), attrs)
        for name, val, attrs in _SYNTHETIC_ERA5_BANDS
    }
    variables['era5land_potential_evaporation_FAO_PENMAN_MONTEITH'] = (
        pet_fao_partial,
        {'units': 'mm'},
    )
    zarr_fallback = _write_gridded_era5_zarr(
        tmp_path / 'partial_fao.zarr',
        lats=lats,
        lons=lons,
        n_times=30,
        time_units='hours since 2000-01-01 00:00:00',
        time_step=24,
        variables=variables,
    )
    ext = ERA5GriddedExtractor(zarr_fallback)
    poly_full = shapely.geometry.box(-87.0, 40.0, -86.0, 41.0)
    m_fb = ext.extract_climate_metrics_for_polygon(
        poly_full, baseline_years=(2000, 2000)
    )
    assert np.isclose(m_fb['p_mean'], 4.0)
    assert np.isclose(m_fb['pet_mean_ERA5_LAND'], 4.0)
    assert np.isfinite(m_fb['pet_mean_FAO_PM'])
    assert m_fb['pet_mean_FAO_PM'] > 1.5

    assert np.isnan(
        ext.extract_climate_metrics_for_polygon(
            shapely.geometry.box(-120.0, 10.0, -119.5, 10.5),
            baseline_years=(2000, 2000),
        )['p_mean']
    )
    assert np.isnan(
        ext.extract_climate_metrics_for_polygon(
            poly_full, baseline_years=(1981, 1990)
        )['p_mean']
    )

    hi_lats = np.round(np.arange(55.0, 65.01, 0.1), 1).astype(np.float64)
    hi_lons = np.round(np.arange(10.0, 12.01, 0.1), 1).astype(np.float64)
    hi_shape = (30, len(hi_lats), len(hi_lons))
    p_grad = np.broadcast_to(hi_lats[None, :, None], hi_shape).astype(
        np.float32
    )
    zarr_cos = _write_gridded_era5_zarr(
        tmp_path / 'cos_grid.zarr',
        lats=hi_lats,
        lons=hi_lons,
        n_times=30,
        variables={
            'era5land_total_precipitation': (p_grad, {}),
            'era5land_temperature_2m': (
                np.full(hi_shape, 10.0, dtype=np.float32),
                {},
            ),
            'era5land_potential_evaporation_FAO_PENMAN_MONTEITH': (
                np.full(hi_shape, 2.0, dtype=np.float32),
                {},
            ),
        },
        consolidate=True,
    )
    m_cos = ERA5GriddedExtractor(zarr_cos).extract_climate_metrics_for_polygon(
        shapely.geometry.box(10.25, 56.05, 11.75, 63.95),
        baseline_years=(2000, 2000),
    )
    interior = hi_lats[(hi_lats > 56.05) & (hi_lats < 63.95)]
    cos_w = np.cos(np.deg2rad(interior))
    assert m_cos['p_mean'] < 60.0
    assert np.isclose(
        m_cos['p_mean'], np.sum(interior * cos_w) / np.sum(cos_w), atol=1e-2
    )


def test_timeseries_zarr_loader_bytes_close_commas_and_duplicates(
    tmp_path: Path,
) -> None:
    """Verify byte-string basin IDs, context close(), commas, and duplicates."""
    byte_store = _write_timeseries_era5_zarr(
        tmp_path / 'store,v1.zarr',
        basins=np.array([b'01013500', b'b_two'], dtype='|S8'),
        n_days=20,
    )
    with ERA5TimeseriesZarrLoader(byte_store) as loader:
        assert loader.zarr_uris == [str(byte_store)]
        assert loader.has_basin('01013500')
        assert not loader.has_basin("b'01013500'")
        m = loader.get_metrics_for_basin(
            '01013500', baseline_years=(2000, 2000)
        )
        assert np.isclose(m['p_mean'], 6.0)
    assert loader._stores == []  # noqa: SLF001 - verify handle cleanup

    dup_store = _write_timeseries_era5_zarr(
        tmp_path / 'dup.zarr', basins=['01013500'], n_days=10
    )
    with pytest.raises(ValueError, match='Duplicate basin ID'):
        ERA5TimeseriesZarrLoader([byte_store, dup_store])


def test_timeseries_df_on_the_fly_fao_pm_and_pet_sign(
    synthetic_env: tuple[Path, Path, Path],
) -> None:
    """Verify era5land_* unit conversion, on-the-fly FAO-PM, and PET sign."""
    shp_path, era5_cache, _ = synthetic_env
    extractor = StaticAttributesExtractor(
        gdb_path=shp_path, era5_cache_dir=era5_cache
    )
    query_poly = shapely.geometry.box(-86.25, 40.1, -85.25, 40.9)
    dates = pd.date_range('2000-01-01', periods=365, freq='D')
    df_met = pd.DataFrame(
        {
            **{
                name: np.full(365, val)
                for name, val, _ in _SYNTHETIC_ERA5_BANDS
            },
            'era5land_total_precipitation': np.full(365, 3.0),
            'era5land_potential_evaporation_DEPRECATED': np.full(365, -8.5),
            'era5land_potential_evaporation_FAO_PENMAN_MONTEITH': np.nan,
        },
        index=dates,
    )
    attrs = extractor.extract_attributes_for_polygon(
        query_poly, catchment_id='ts_fly', timeseries_df=df_met
    ).attributes
    assert np.isclose(attrs['p_mean'], 3.0, atol=1e-4)
    assert np.isclose(attrs['pet_mean_ERA5_LAND'], 8.5, atol=1e-4)
    assert attrs['pet_mean_FAO_PM'] > 1.5

    pet_cond = np.full(365, 2.0)
    pet_cond[:30] = -0.2
    df_cond = df_met.copy()
    df_cond['era5land_potential_evaporation_DEPRECATED'] = pet_cond
    attrs_cond = extractor.extract_attributes_for_polygon(
        query_poly, catchment_id='ts_cond', timeseries_df=df_cond
    ).attributes
    assert np.isclose(
        attrs_cond['pet_mean_ERA5_LAND'], float(np.mean(pet_cond)), atol=1e-5
    )


# ---------------------------------------------------------------------------
# ERA5ClimateLoader coverage, *_FAO_PM-only fallback, security, and refresh
# ---------------------------------------------------------------------------


def test_era5_climate_loader_fao_pm_alias_coverage_and_security(
    tmp_path: Path,
) -> None:
    """Verify *_FAO_PM-only records, 80% coverage rule, and continent checks."""
    era5_cache = tmp_path / 'cov_cache'
    era5_cache.mkdir()
    rec_valid = _make_climate_record(
        hybas_id=712000001,
        fao_suffixed_only=True,
        p_mean=4.0,
        pet_mean_FAO_PM=2.0,
        pet_mean_ERA5_LAND=3.0,
        aridity_FAO_PM=0.5,
        aridity_ERA5_LAND=0.75,
        moisture_index_FAO_PM=0.5,
        moisture_index_ERA5_LAND=0.25,
        seasonality_FAO_PM=0.2,
        seasonality_ERA5_LAND=0.3,
        low_prec_freq=0.5,
    )
    rec_nan = {'HYBAS_ID': 712000002, 'p_mean': None}
    (era5_cache / 'na_climate_indices.txt').write_text(
        json.dumps(rec_valid) + '\n' + json.dumps(rec_nan) + '\n',
        encoding='utf-8',
    )
    loader = ERA5ClimateLoader(era5_cache)

    with pytest.raises(ValueError, match='Invalid HydroBASINS continent code'):
        loader.ensure_continent('../../evil')

    res_50 = loader.get_indices_for_subbasins(
        [712000001, 712000002], [50.0, 50.0]
    )
    assert np.isnan(res_50['p_mean'])
    res_85 = loader.get_indices_for_subbasins(
        [712000001, 712000002], [85.0, 15.0]
    )
    assert np.isclose(res_85['p_mean'], 4.0)
    assert np.isclose(res_85['pet_mean'], 2.0)
    assert np.isclose(res_85['pet_mean_FAO_PM'], 2.0)
    assert np.isclose(res_85['aridity'], 0.5)
    assert np.isclose(res_85['aridity_FAO_PM'], 0.5)
    assert np.isclose(res_85['pet_mean_ERA5_LAND'], 3.0)

    exp_canon = expand_caravan_climate_aliases({'pet_mean': 2.0})
    assert exp_canon['pet_mean_FAO_PM'] == 2.0
    exp_fao = expand_caravan_climate_aliases({'pet_mean_FAO_PM': 2.5})
    assert exp_fao['pet_mean'] == 2.5
    assert exp_fao['pet_mean_FAO_PM'] == 2.5
    assert CARAVAN_CLIMATE_ALIASES['pet_mean_FAO_PM'] == 'pet_mean'


def test_incomplete_and_corrupt_climate_table_refreshes_from_gcs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify stale or corrupt JSONL climate tables return False and refresh."""
    stale_rec = _make_climate_record(
        gauge_id='hybas_712000001', include_native_pet=False, p_mean=4.0
    )
    complete_rec = {
        **stale_rec,
        'pet_mean_ERA5_LAND': 3.1,
        'aridity_ERA5_LAND': 0.775,
        'moisture_index_ERA5_LAND': 0.225,
        'seasonality_ERA5_LAND': 0.18,
    }
    remote_key = 'test-bucket/era5_climate/na_climate_indices.txt'
    fake_objs = {remote_key: (json.dumps(complete_rec) + '\n').encode('utf-8')}
    monkeypatch.setattr(
        gcsfs, 'GCSFileSystem', lambda **_kw: _FakeGCS(fake_objs)
    )

    cache_dir = tmp_path / 'era5_cache'
    cache_dir.mkdir()
    corrupt_path = cache_dir / 'corrupt_climate_indices.txt'
    corrupt_path.write_text('{"gauge_id": "hybas_712', encoding='utf-8')
    assert is_complete_climate_indices_file(corrupt_path) is False

    local_na = cache_dir / 'na_climate_indices.txt'
    local_na.write_text(json.dumps(stale_rec) + '\n', encoding='utf-8')
    assert is_complete_climate_indices_file(local_na) is False

    loader = ERA5ClimateLoader(
        cache_dir=cache_dir,
        gcs_source_uri='gs://test-bucket/era5_climate',
        no_download=False,
    )
    metrics = loader.get_indices_for_subbasins([712000001], [100.0])
    assert is_complete_climate_indices_file(local_na) is True
    assert np.isclose(metrics['pet_mean_ERA5_LAND'], 3.1)


# ---------------------------------------------------------------------------
# Sub-basin queries, partitioned HydroATLAS, and cloud streaming
# ---------------------------------------------------------------------------


def test_read_subbasins_validation_and_climate_table(tmp_path: Path) -> None:
    """Verify read_subbasins validation and read_subbasin_climate_indices."""
    shp_path, era5_cache, _ = _build_synthetic_hydroatlas_env(
        tmp_path, include_native_pet=False
    )
    extractor = StaticAttributesExtractor(
        gdb_path=shp_path, era5_cache_dir=era5_cache, era5_source='hybas'
    )
    assert extractor.available_levels == (12,)
    bbox = (-87.1, 39.9, -84.9, 41.1)
    gdf = extractor.read_subbasins(bbox, columns=['tmp_dc_syr', 'tmp_dc_syr'])
    assert list(gdf.columns) == ['HYBAS_ID', 'tmp_dc_syr', 'geometry']
    assert sorted(gdf['tmp_dc_syr'].tolist()) == [100.0, 200.0]

    assert issubclass(UnsupportedHydroATLASLevelError, ValueError)
    with pytest.raises(UnsupportedHydroATLASLevelError):
        extractor.read_subbasins(bbox, level=8)
    with pytest.raises(UnsupportedHydroATLASLevelError):
        extractor.read_subbasins(bbox, level='twelve')  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='Unknown HydroATLAS'):
        extractor.read_subbasins(bbox, columns=['not_a_col'])
    with pytest.raises(TypeError, match='bbox values must be numbers'):
        extractor.read_subbasins(('a', 0, 1, 1))  # type: ignore[arg-type]
    for bad_bbox in (
        (-87.1, 39.9, -84.9),
        (-84.9, 39.9, -87.1, 41.1),
        (-181.0, 39.9, -84.9, 41.1),
        (-87.1, float('nan'), -84.9, 41.1),
    ):
        with pytest.raises(ValueError, match='bbox'):
            extractor.read_subbasins(bad_bbox)  # type: ignore[arg-type]

    table = extractor.read_subbasin_climate_indices([712000002, 712000099])
    assert table.index.tolist() == [712000002, 712000099]
    assert np.isclose(table.loc[712000002, 'pet_mean_FAO_PM'], 2.5)
    assert table.loc[712000099].isna().all()
    with pytest.raises(ValueError, match='Unrecognized continent prefix'):
        extractor.read_subbasin_climate_indices([0])
    with pytest.raises(ValueError, match='era5_cache_dir'):
        StaticAttributesExtractor(
            gdb_path=shp_path
        ).read_subbasin_climate_indices([712000001])


def test_cloud_streaming_partitioned_read_subbasins_and_gcs_gdb_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cloud streaming, deduped extra partitioned cols, and gs://."""
    shp_path, era5_cache, _ = _build_synthetic_hydroatlas_env(
        tmp_path, include_native_pet=False
    )
    gdf_full = gpd.read_file(shp_path)

    sub_buf = io.BytesIO()
    gdf_full[
        ['HYBAS_ID', 'NEXT_DOWN', 'SUB_AREA', 'UP_AREA', 'geometry']
    ].to_parquet(sub_buf)
    attr_df = pd.DataFrame(gdf_full.drop(columns='geometry'))
    attr_df['HYBAS_ID'] = [f'hybas_{int(h)}' for h in attr_df['HYBAS_ID']]
    attr_buf = io.BytesIO()
    attr_df.to_parquet(attr_buf, index=False)

    fake_objs = {
        'test-bucket/hydroatlas/hydro_atlas_lev12.parquet': attr_buf.getvalue(),
        'test-bucket/hydroatlas/subpolygons/hybas_na_lev12_v1c.geoparquet': (
            sub_buf.getvalue()
        ),
        'test-bucket/hydroatlas/era5_climate/na_climate_indices.txt': (
            era5_cache / 'na_climate_indices.txt'
        ).read_bytes(),
    }
    monkeypatch.setattr(
        gcsfs, 'GCSFileSystem', lambda **_kw: _FakeGCS(fake_objs)
    )

    ext_gcs_arg = StaticAttributesExtractor(
        gdb_path='gs://test-bucket/hydroatlas',
        era5_cache_dir='gs://test-bucket/hydroatlas/era5_climate',
        era5_source='hybas',
    )
    assert ext_gcs_arg.no_download is True
    assert ext_gcs_arg.gcs_gdb_uri == 'gs://test-bucket/hydroatlas'
    assert ext_gcs_arg.gcs_era5_climate_uri == (
        'gs://test-bucket/hydroatlas/era5_climate'
    )

    # Repeated columns on partitioned HydroATLAS are deduplicated cleanly
    sub_extra = ext_gcs_arg.read_subbasins(
        (-87.1, 39.9, -84.9, 41.1),
        columns=['ele_mt_uav', 'ele_mt_uav', 'PFAF_ID'],
    )
    assert list(sub_extra.columns) == [
        'HYBAS_ID',
        'ele_mt_uav',
        'PFAF_ID',
        'geometry',
    ]
    assert sorted(sub_extra['ele_mt_uav'].tolist()) == [210.0, 390.0]
    assert sorted(sub_extra['PFAF_ID'].tolist()) == [742100, 742200]

    local_part = tmp_path / 'local_part'
    (local_part / 'subpolygons').mkdir(parents=True)
    (local_part / 'hydro_atlas_lev12.parquet').write_bytes(attr_buf.getvalue())
    (local_part / 'subpolygons' / 'hybas_na_lev12_v1c.geoparquet').write_bytes(
        sub_buf.getvalue()
    )
    ext_local_part = StaticAttributesExtractor(
        gdb_path=local_part, era5_cache_dir=era5_cache, era5_source='hybas'
    )
    sub_loc = ext_local_part.read_subbasins(
        (-87.1, 39.9, -84.9, 41.1), columns=['ele_mt_uav', 'ele_mt_uav']
    )
    assert list(sub_loc.columns) == ['HYBAS_ID', 'ele_mt_uav', 'geometry']
    assert sorted(sub_loc['ele_mt_uav'].tolist()) == [210.0, 390.0]


def test_gs_uri_preservation_with_local_gdb(tmp_path: Path) -> None:
    """Verify local gdb_path + gs:// era5_cache_dir keeps no_download=False."""
    dummy_gdb = tmp_path / 'hydroatlas.gdb'
    dummy_gdb.mkdir()
    (dummy_gdb / 'dummy.txt').touch()

    def _fake_init(self: StaticAttributesExtractor, _src: str) -> None:
        self.all_gdb_fields = []

    with mock.patch.object(
        StaticAttributesExtractor,
        '_init_hydroatlas_source',
        autospec=True,
        side_effect=_fake_init,
    ):
        ext = StaticAttributesExtractor(
            gdb_path=str(dummy_gdb),
            era5_cache_dir='gs://my-bucket/era5',
            era5_source='hybas',
            no_download=False,
        )
        assert ext.no_download is False
        assert ext.gcs_era5_climate_uri == 'gs://my-bucket/era5'
        assert ext.era5_loader is not None
        assert ext.era5_loader.gcs_source_uri == 'gs://my-bucket/era5'


# ---------------------------------------------------------------------------
# Batch runner: discovery, leading-zero resume, Parquet combine, GCS, security
# ---------------------------------------------------------------------------


def test_batch_runner_discovery_logging_and_security(tmp_path: Path) -> None:
    """Verify dataset discovery, logger names, and path traversal checks."""
    parent = tmp_path / 'caravan_root'
    for sub, fname in (
        ('camels', 'camels_basin_shapes.shp'),
        ('hysets', 'hysets.geojson'),
    ):
        (parent / sub).mkdir(parents=True)
        (parent / sub / fname).touch()
    datasets = batch_runner.discover_datasets(parent_dirs=[str(parent)])
    assert set(datasets) == {'camels', 'hysets'}

    with pytest.raises(FileNotFoundError):
        batch_runner.discover_datasets(input_files=[str(tmp_path / 'none.shp')])

    batch_runner.setup_logging(verbose=False)
    assert (
        logging.getLogger('openhydronet.multimet.static_extractor').level
        == logging.WARNING
    )
    batch_runner.setup_logging(verbose=True)
    assert logging.getLogger().level == logging.DEBUG

    bad_file = tmp_path / '.._basin_shapes.shp'
    bad_file.write_text('x', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid dataset name'):
        batch_runner.discover_datasets(input_files=[str(bad_file)])
    with pytest.raises(ValueError, match='Invalid dataset name'):
        batch_runner.discover_datasets(
            input_dirs=['gs://your-bucket/prefix/..'],
            staging_cache_dir=tmp_path / 'stage',
        )
    for bad_ds in ('..', '../escape', 'con', '.hidden'):
        with pytest.raises(ValueError, match='Invalid dataset name'):
            batch_runner.export_subdataset_partitioned_files(
                df=pd.DataFrame({'basin_area': [1.0]}, index=['g1']),
                ds_name=bad_ds,
                output_sub_dir=tmp_path / 'out',
            )


def test_batch_runner_leading_zeros_parquet_combine_and_gcs_scheme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify leading-zero IDs survive resume, Parquet combine, and gcs://."""
    shp_path, era5_cache, _ = _build_synthetic_hydroatlas_env(
        tmp_path, include_native_pet=False
    )
    poly = shapely.geometry.box(-86.25, 40.1, -85.25, 40.9)
    ds_num = _write_query_vector(
        tmp_path / 'ds_num' / 'ds_num.geojson', ['01013500'], [poly]
    )
    ds_str = _write_query_vector(
        tmp_path / 'ds_str' / 'ds_str.geojson', ['camels_01'], [poly]
    )
    common: dict[str, Any] = {
        'gdb_path': shp_path,
        'era5_source': 'hybas',
        'era5_cache_dir': era5_cache,
        'show_progress': False,
    }

    out_dir = tmp_path / 'batch_out'
    res1 = batch_runner.run_batch_extraction(
        dataset_map={'ds_num': ds_num, 'ds_str': ds_str},
        output_dir=out_dir,
        combine=True,
        resume=True,
        partition_outputs=True,
        **common,
    )
    assert list(res1['ds_num'].index) == ['01013500']
    assert list(res1['ds_str'].index) == ['camels_01']
    comb_pq = pd.read_parquet(out_dir / 'attributes_combined.parquet')
    assert set(comb_pq.index) == {'01013500', 'camels_01'}

    csv_out = tmp_path / 'csv_out'
    batch_runner.run_batch_extraction(
        dataset_map={'ds_num': ds_num},
        output_dir=csv_out,
        resume=False,
        **common,
    )
    resumed = batch_runner.run_batch_extraction(
        dataset_map={'ds_num': ds_num, 'ds_str': ds_str},
        output_dir=csv_out,
        combine=True,
        resume=True,
        **common,
    )
    assert list(resumed['ds_num'].index) == ['01013500']

    uploaded: list[tuple[str, str]] = []
    monkeypatch.setattr(
        batch_runner,
        'upload_to_gcs',
        lambda lp, gd: uploaded.append((Path(lp).name, gd)),
    )
    monkeypatch.setattr(batch_runner, 'gcs_path_exists', lambda _u: False)
    batch_runner.run_batch_extraction(
        dataset_map={'ds_str': ds_str},
        output_dir='gcs://my-bucket/attributes/',
        staging_cache_dir=tmp_path / 'staged',
        partition_outputs=True,
        resume=True,
        **common,
    )
    assert {name for name, _ in uploaded} == {
        'attributes_hydroatlas_ds_str.csv',
        'attributes_caravan_ds_str.csv',
        'attributes_ds_str.parquet',
    }
    assert all(
        dest == 'gcs://my-bucket/attributes/ds_str/' for _, dest in uploaded
    )

    zero_dir = tmp_path / 'zero_resume'
    zero_dir.mkdir()
    (zero_dir / 'attributes_caravan_ds_num.csv').write_text(
        '', encoding='utf-8'
    )
    res_zero = batch_runner.run_batch_extraction(
        dataset_map={'ds_num': ds_num},
        output_dir=zero_dir,
        resume=True,
        **common,
    )
    assert list(res_zero['ds_num'].index) == ['01013500']

    partial_dir = tmp_path / 'partial_part'
    (partial_dir / 'ds_num').mkdir(parents=True)
    (partial_dir / 'ds_num' / 'attributes_hydroatlas_ds_num.csv').write_text(
        'gauge_id,basin_area\n01013500,1.0\n', encoding='utf-8'
    )
    res_partial = batch_runner.run_batch_extraction(
        dataset_map={'ds_num': ds_num},
        output_dir=partial_dir,
        partition_outputs=True,
        resume=True,
        **common,
    )
    assert list(res_partial['ds_num'].index) == ['01013500']
    assert (partial_dir / 'ds_num' / 'attributes_ds_num.parquet').exists()


# ---------------------------------------------------------------------------
# Climate table regeneration and rounding helpers
# ---------------------------------------------------------------------------


def test_regenerate_era5_climate_tables_vectorized_parity() -> None:
    """Verify 2D vectorized climate metrics match scalar Caravan metrics."""
    dates = pd.date_range('1995-01-01', '1996-12-31', freq='D')
    rng = np.random.default_rng(42)
    prcp = rng.gamma(shape=1.5, scale=3.0, size=(len(dates), 2))
    t2m = rng.normal(loc=12.0, scale=8.0, size=(len(dates), 2))
    pev = rng.uniform(0.5, 4.0, size=(len(dates), 2))
    fao = rng.uniform(0.6, 4.5, size=(len(dates), 2))

    metrics_2d, valid_mask = regen.compute_climate_metrics_2d(
        dates,
        prcp,
        t2m,
        pev,
        fao,
        baseline_years=(1995, 1996),
        round_decimals=4,
    )
    assert valid_mask.tolist() == [True, True]
    for b_idx in range(2):
        ref = compute_caravan_climate_metrics(
            pd.Series(prcp[:, b_idx], index=dates),
            pd.Series(t2m[:, b_idx], index=dates),
            pd.Series(pev[:, b_idx], index=dates),
            pd.Series(fao[:, b_idx], index=dates),
        )
        for key, ref_val in ref.items():
            assert np.isclose(metrics_2d[key][b_idx], ref_val, atol=1e-4)


def test_regenerate_era5_climate_tables_nan_pet_and_sanitization(
    tmp_path: Path,
) -> None:
    """Verify 2D parity, NaN PET masks, 14-key rounding, and alias fill."""
    assert regen.CARAVAN_PUBLIC_COLLECTIONS == (
        'caravan-extensions',
        'caravan-original',
    )
    with pytest.raises(ValueError, match='era5_climate_uri'):
        regen.normalize_gcs_tables_rounding(
            era5_climate_uri='', caravan_root_uri=str(tmp_path)
        )
    with pytest.raises(ValueError, match='caravan_root_uri'):
        regen.normalize_gcs_tables_rounding(
            era5_climate_uri=str(tmp_path), caravan_root_uri=''
        )

    dates = pd.date_range('2000-01-01', '2000-12-31', freq='D')
    n_t = len(dates)
    p = np.full((n_t, 3), 3.0, dtype=np.float64)
    t = np.full((n_t, 3), 10.0, dtype=np.float64)
    fao = np.full((n_t, 3), 2.0, dtype=np.float64)
    fao[:, 1] = np.nan
    fao[dates.month == 7, 2] = np.nan
    native = np.full((n_t, 3), 2.5, dtype=np.float64)
    native[:, 0] = np.nan

    res, valid_basins = regen.compute_climate_metrics_2d(
        dates, p, t, native, fao, baseline_years=(2000, 2000)
    )
    assert np.all(valid_basins)
    assert np.isfinite(res['moisture_index'][0])
    assert np.isnan(res['moisture_index_ERA5_LAND'][0])
    assert np.isnan(res['moisture_index'][1])
    assert np.isfinite(res['moisture_index_ERA5_LAND'][1])
    assert np.isnan(res['moisture_index'][2])

    rec_14 = {
        'HYBAS_ID': 101,
        'p_mean': 3.1234567,
        'pet_mean': 1.54321,
        'aridity': None,
    }
    parsed_14 = json.loads(
        regen.round_jsonl_climate_records([json.dumps(rec_14)])[0]
    )
    assert parsed_14['p_mean'] == 3.1235
    assert parsed_14['pet_mean'] == 1.5432
    assert parsed_14['aridity'] is None
    assert 'pet_mean_FAO_PM' not in parsed_14

    rec_18 = {'HYBAS_ID': 102, 'pet_mean': 1.54321, 'pet_mean_FAO_PM': None}
    parsed_18 = json.loads(
        regen.round_jsonl_climate_records([json.dumps(rec_18)])[0]
    )
    assert parsed_18['pet_mean'] == 1.5432
    assert parsed_18['pet_mean_FAO_PM'] == 1.5432

    # 14-key dict populates both pet_mean and pet_mean_FAO_PM; None -> NaN
    df_csv = pd.DataFrame({'gauge_id': ['01013500'], 'p_mean': [0.0]})
    df_pq = pd.DataFrame(
        {'p_mean': [0.0]}, index=pd.Index(['01013500'], name='gauge_id')
    )
    u_csv, u_pq = regen.update_subdataset_climate_tables(
        df_csv,
        df_pq,
        {
            '01013500': {
                'p_mean': 3.123456,
                'pet_mean': 1.54321,
                'aridity': None,
            }
        },
        round_decimals=4,
    )
    assert u_csv.loc[0, 'p_mean'] == 3.1235
    assert u_csv.loc[0, 'pet_mean'] == 1.5432
    assert u_csv.loc[0, 'pet_mean_FAO_PM'] == 1.5432
    assert np.isnan(u_csv.loc[0, 'aridity'])
    assert u_pq.loc['01013500', 'pet_mean_FAO_PM'] == 1.5432
    assert np.isnan(u_pq.loc['01013500', 'aridity'])

    local_tables = tmp_path / 'era5_tables'
    local_tables.mkdir()
    sample = local_tables / 'na_climate_indices.txt'
    sample.write_text(
        json.dumps({'gauge_id': 'hybas_1', 'p_mean': 3.12345678}) + '\n',
        encoding='utf-8',
    )
    regen.normalize_gcs_tables_rounding(
        era5_climate_uri=str(local_tables),
        caravan_root_uri=str(tmp_path / 'empty_caravan'),
        round_decimals=4,
    )
    assert json.loads(sample.read_text(encoding='utf-8'))['p_mean'] == 3.1235


def test_static_extractor_gcs_validation_and_atomic_local_table_writes(
    tmp_path: Path,
) -> None:
    """Verify GCS URI validation and atomic local writes in static helpers."""
    local_tables = tmp_path / 'era5_tables'
    local_tables.mkdir()
    caravan_sub = (
        tmp_path / 'caravan_root' / 'caravan-original' / 'attributes' / 'camels'
    )
    caravan_sub.mkdir(parents=True)
    csv_path = caravan_sub / 'attributes_caravan_camels.csv'
    pq_path = caravan_sub / 'attributes_camels.parquet'
    pd.DataFrame({'gauge_id': ['camels_01'], 'p_mean': [2.345678]}).to_csv(
        csv_path, index=False
    )
    pd.DataFrame({'gauge_id': ['camels_01'], 'p_mean': [2.345678]}).to_parquet(
        pq_path
    )
    regen.normalize_gcs_tables_rounding(
        era5_climate_uri=str(local_tables),
        caravan_root_uri=str(tmp_path / 'caravan_root'),
        round_decimals=4,
        skip_continents=True,
    )
    assert pd.read_csv(csv_path).loc[0, 'p_mean'] == pytest.approx(2.3457)
    assert pd.read_parquet(pq_path).loc[0, 'p_mean'] == pytest.approx(2.3457)

    with pytest.raises(ValueError, match='Path traversal'):
        regen.normalize_gcs_tables_rounding(
            era5_climate_uri='gs://valid-bucket/../escape',
            caravan_root_uri=str(tmp_path / 'empty_caravan'),
        )
    with pytest.raises(ValueError, match='Path traversal'):
        regen.normalize_gcs_tables_rounding(
            era5_climate_uri=str(local_tables),
            caravan_root_uri='gs://valid-bucket/../escape',
            skip_continents=True,
        )
    with pytest.raises(ValueError, match='Path traversal'):
        HydroATLASStore('gs://valid-bucket/../escape/BasinATLAS_v10.geoparquet')


# ---------------------------------------------------------------------------
# Cleanup safety & GCS helper verification
# ---------------------------------------------------------------------------


def test_cleanup_created_paths_and_clean_cache_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cleanup_created_paths and --clean-cache protect user data."""
    assert is_dangerous_root(Path('/')) is True

    shared_dir = tmp_path / 'shared'
    shared_dir.mkdir()
    with cleanup_created_paths([shared_dir], protected_paths=[shared_dir]):
        out_csv = shared_dir / 'attributes_caravan_camels.csv'
        out_csv.write_text('a,b\n1,2\n', encoding='utf-8')
    assert out_csv.exists()

    fresh_dir = tmp_path / 'fresh_cache'

    def _fail_inside_cleanup() -> None:
        with cleanup_created_paths([fresh_dir]):
            fresh_dir.mkdir()
            (fresh_dir / 'partial.dat').write_text('x', encoding='utf-8')
            raise RuntimeError('boom')

    with pytest.raises(RuntimeError, match='boom'):
        _fail_inside_cleanup()
    assert not fresh_dir.exists()

    if sys.platform != 'win32':
        ext_dir = tmp_path / 'external_real'
        ext_dir.mkdir()
        link_cache = tmp_path / 'link_cache'
        link_cache.symlink_to(ext_dir)
        with cleanup_created_paths([link_cache]):
            (ext_dir / 'keep.txt').write_text('x', encoding='utf-8')
        assert (ext_dir / 'keep.txt').exists()

    shp_path, era5_cache, _ = _build_synthetic_hydroatlas_env(
        tmp_path, include_native_pet=False
    )
    sentinel = era5_cache / 'USER_NOTES.txt'
    sentinel.write_text('keep', encoding='utf-8')
    in_geojson = _write_query_vector(
        tmp_path / 'q.geojson',
        ['g1'],
        [shapely.geometry.box(-86.8, 40.2, -86.2, 40.8)],
    )
    orig_extract = StaticAttributesExtractor.extract_attributes_from_file

    def _extract_sim_download(
        self: StaticAttributesExtractor, *args: object, **kwargs: object
    ) -> pd.DataFrame:
        if self.era5_cache_dir is not None:
            (self.era5_cache_dir / 'eu_climate_indices.txt').write_text(
                'dl\n', encoding='utf-8'
            )
        return orig_extract(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        StaticAttributesExtractor,
        'extract_attributes_from_file',
        _extract_sim_download,
    )
    out_cli = tmp_path / 'clean_out.csv'
    cli_main(
        [
            '--input',
            str(in_geojson),
            '--output',
            str(out_cli),
            '--gdb-path',
            str(shp_path),
            '--era5-source',
            'hybas',
            '--era5-cache-dir',
            str(era5_cache),
            '--clean-cache',
        ]
    )
    assert out_cli.exists()
    assert sentinel.exists()
    assert (era5_cache / 'na_climate_indices.txt').exists()
    assert not (era5_cache / 'eu_climate_indices.txt').exists()


def test_multimet_gcs_validation_atomic_staging_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GCS URI validation, atomic find/get_file staging, and timeouts."""
    for bad_uri in (
        '/local/file',
        'file:///etc/passwd',
        'gs://your-bucket/../x',
    ):
        with pytest.raises(ValueError, match=r'gs://|traversal'):
            mm_gcs.download_file_from_gcs(bad_uri, tmp_path / 'x.txt')

    recorded: list[tuple[Any, ...]] = []

    class _RecordingFS:
        def __init__(
            self,
            *,
            timeout: int | None = None,
            fail_get: Exception | None = None,
            fail_get_file: Exception | None = None,
        ) -> None:
            self.timeout = timeout
            self._fail_get = fail_get
            self._fail_get_file = fail_get_file

        def exists(self, path: str) -> bool:
            recorded.append(('exists', path, self.timeout))
            return True

        def find(self, path: str) -> list[str]:
            recorded.append(('find', path, self.timeout))
            return [f'{path.rstrip("/")}/file.bin']

        def get(
            self, remote: str, local: str, *, recursive: bool = False
        ) -> None:
            if self._fail_get is not None:
                raise self._fail_get
            recorded.append(('get', remote, local, recursive, self.timeout))
            Path(local).write_bytes(b'payload')

        def get_file(self, remote: str, local: str) -> None:
            if self._fail_get_file is not None:
                raise self._fail_get_file
            recorded.append(('get_file', remote, local, self.timeout))
            Path(local).write_bytes(b'gdb')

        def put(
            self, local: str, remote: str, *, recursive: bool = False
        ) -> None:
            recorded.append(('put', local, remote, recursive, self.timeout))

    monkeypatch.setattr(
        mm_gcs,
        '_make_gcs_filesystem',
        lambda *, timeout=None: _RecordingFS(timeout=timeout),
    )

    assert mm_gcs.gcs_path_exists('gcs://your-bucket/obj') is True
    downloaded = mm_gcs.download_file_from_gcs(
        'gcs://your-bucket/a.txt', tmp_path / 'a.txt'
    )
    assert downloaded.read_bytes() == b'payload'
    assert not list(tmp_path.glob('.*.tmp'))

    gdb_dest = mm_gcs.download_directory_from_gcs(
        'gs://your-bucket/hydroatlas/v10', tmp_path / 'BasinATLAS_v10.gdb'
    )
    assert (gdb_dest / 'file.bin').read_bytes() == b'gdb'

    mm_gcs.sync_gcs_directory('gs://your-bucket/dir', tmp_path / 'synced')
    assert (tmp_path / 'synced' / 'file.bin').read_bytes() == b'gdb'

    local_file = tmp_path / 'upload.txt'
    local_file.write_text('hi', encoding='utf-8')
    mm_gcs.upload_to_gcs(local_file, 'gs://your-bucket/dest')
    local_dir = tmp_path / 'upload_dir'
    local_dir.mkdir()
    (local_dir / 'a.csv').write_text('1\n', encoding='utf-8')
    mm_gcs.upload_to_gcs(local_dir, 'gs://your-bucket/dest_dir')
    mm_gcs.upload_file_to_gcs(local_file, 'gs://your-bucket/dest/upload.txt')

    assert any(op[0] == 'get' and op[-1] == 120 for op in recorded)
    assert any(op[0] == 'get_file' and op[-1] == 600 for op in recorded)
    assert any(
        op[0] == 'put' and op[3] is True and op[-1] == 600 for op in recorded
    )

    monkeypatch.setattr(
        mm_gcs,
        '_make_gcs_filesystem',
        lambda *, timeout=None: _RecordingFS(
            timeout=timeout, fail_get=FileNotFoundError('boom')
        ),
    )
    with pytest.raises(FileNotFoundError, match='boom'):
        mm_gcs.download_file_from_gcs(
            'gs://your-bucket/missing.txt', tmp_path / 'm.txt'
        )
    assert not (tmp_path / 'm.txt').exists()

    monkeypatch.setattr(
        mm_gcs,
        '_make_gcs_filesystem',
        lambda *, timeout=None: _RecordingFS(
            timeout=timeout, fail_get_file=TimeoutError('timed out')
        ),
    )
    with pytest.raises(TimeoutError):
        mm_gcs.download_directory_from_gcs(
            'gs://your-bucket/gdb', tmp_path / 'timed_out.gdb'
        )
    assert not (tmp_path / 'timed_out.gdb').exists()
    assert not list(tmp_path.glob('.timed_out.gdb.*.tmp'))


def test_extract_attributes_repairs_self_intersecting_polygon(
    tmp_path: Path,
) -> None:
    """Verify extract_attributes_for_polygon repairs bowtie polygons."""
    shp_path, era5_cache, _ = _build_synthetic_hydroatlas_env(
        tmp_path, include_native_pet=False
    )
    extractor = StaticAttributesExtractor(
        gdb_path=shp_path, era5_cache_dir=era5_cache, era5_source='hybas'
    )
    bowtie = shapely.geometry.Polygon(
        [
            (-86.9, 40.1),
            (-86.1, 40.9),
            (-86.1, 40.1),
            (-86.9, 40.9),
            (-86.9, 40.1),
        ]
    )
    assert not bowtie.is_valid
    res = extractor.extract_attributes_for_polygon(
        bowtie, catchment_id='bowtie_basin'
    )
    assert res.catchment_id == 'bowtie_basin'
    assert res.attributes['ele_mt_sav'] > 0


def test_hydroatlas_store_init_partitioned_windows_separators(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify _init_partitioned handles Windows backslash-separated paths."""
    attr_pq = tmp_path / 'hydro_atlas_lev12.parquet'
    pd.DataFrame({'HYBAS_ID': [7120000001], 'ele_mt_sav': [250.0]}).to_parquet(
        attr_pq, index=False
    )
    store = HydroATLASStore.__new__(HydroATLASStore)
    store._subpolygon_files = {}  # noqa: SLF001
    monkeypatch.setattr(_hydroatlas_store, 'Path', PureWindowsPath)
    win_subpoly = (
        r'C:\data\hydroatlas\subpolygons\hybas_na_lev12_v1c.geoparquet'
    )
    store._init_partitioned(  # noqa: SLF001
        is_gcs=False,
        attr_pq=str(attr_pq),
        subpoly_paths=[win_subpoly],
        source_label=r'C:\data\hydroatlas\subpolygons',
    )
    assert store.mode == 'local_partitioned'
    assert store._subpolygon_files == {'na': win_subpoly}  # noqa: SLF001
    assert 'ele_mt_sav' in store.all_gdb_fields


def test_batch_runner_clean_staging_preserved_on_upload_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify --clean-staging preserves local staged outputs on upload error."""
    staging_dir = tmp_path / 'staging'
    staging_dir.mkdir()
    shp_path, era5_cache, _ = _build_synthetic_hydroatlas_env(
        tmp_path, include_native_pet=False
    )
    in_geojson = _write_query_vector(
        tmp_path / 'basins.geojson',
        ['g1'],
        [shapely.geometry.box(-86.9, 40.1, -86.6, 40.4)],
    )

    def _failing_run(**kwargs: object) -> dict[str, pd.DataFrame]:
        staged_out = Path(str(kwargs['staging_cache_dir'])) / 'output_csvs'
        staged_out.mkdir(parents=True, exist_ok=True)
        (staged_out / 'attributes_caravan_basins.csv').write_text(
            'gauge_id,ele_mt_sav\ng1,250\n', encoding='utf-8'
        )
        raise RuntimeError('simulated GCS upload failure')

    monkeypatch.setattr(batch_runner, 'run_batch_extraction', _failing_run)

    with pytest.raises(RuntimeError, match='simulated GCS upload failure'):
        batch_runner.main(
            [
                '--input-files',
                str(in_geojson),
                '--output-dir',
                'gs://example-bucket/out',
                '--staging-dir',
                str(staging_dir),
                '--gdb-path',
                str(shp_path),
                '--era5-cache-dir',
                str(era5_cache),
                '--era5-source',
                'hybas',
                '--clean-staging',
                '--no-progress',
            ]
        )

    preserved = staging_dir / 'output_csvs' / 'attributes_caravan_basins.csv'
    assert preserved.exists()


def test_clean_created_cache_refuses_symlinked_downloaded_gdb(
    tmp_path: Path,
) -> None:
    """Verify clean_created_cache never deletes through a symlinked GDB."""
    shp_path, era5_cache, _ = _build_synthetic_hydroatlas_env(
        tmp_path, include_native_pet=False
    )
    extractor = StaticAttributesExtractor(
        gdb_path=shp_path, era5_cache_dir=era5_cache, era5_source='hybas'
    )

    victim_dir = tmp_path / 'external_target_dir'
    victim_dir.mkdir()
    sentinel = victim_dir / 'important.txt'
    sentinel.write_text('must-survive', encoding='utf-8')
    gdb_symlink = tmp_path / 'BasinATLAS_v10.gdb'
    gdb_symlink.symlink_to(victim_dir, target_is_directory=True)

    extractor._downloaded_gdb_path = gdb_symlink  # noqa: SLF001
    extractor.clean_created_cache()

    assert extractor._downloaded_gdb_path is None  # noqa: SLF001
    assert gdb_symlink.is_symlink()
    assert victim_dir.is_dir()
    assert sentinel.read_text(encoding='utf-8') == 'must-survive'

    # A real non-symlink downloaded directory is cleaned up normally.
    real_gdb = tmp_path / 'real_downloaded.gdb'
    real_gdb.mkdir()
    (real_gdb / 'a.gdbtable').write_bytes(b'123')
    extractor._downloaded_gdb_path = real_gdb  # noqa: SLF001
    extractor.clean_created_cache()
    assert not real_gdb.exists()


def test_regenerate_era5_pet_sign_and_knoben_clamping() -> None:
    """Verify negative PET sign normalization and Knoben JSONL clamping."""
    dates = pd.date_range('2000-01-01', '2000-12-31', freq='D')
    n_t = len(dates)
    p = np.full((n_t, 1), 3.0, dtype=np.float64)
    t = np.full((n_t, 1), 10.0, dtype=np.float64)
    fao = np.full((n_t, 1), 2.0, dtype=np.float64)
    native = np.full((n_t, 1), 2.5, dtype=np.float64)

    res_pos, _ = regen.compute_climate_metrics_2d(
        dates, p, t, native, fao, baseline_years=(2000, 2000)
    )
    res_neg, _ = regen.compute_climate_metrics_2d(
        dates, p, t, -native, fao, baseline_years=(2000, 2000)
    )
    assert np.allclose(
        res_neg['pet_mean_ERA5_LAND'], res_pos['pet_mean_ERA5_LAND']
    )

    rec_oob = {
        'HYBAS_ID': 103,
        'moisture_index': 1.25,
        'moisture_index_FAO_PM': -1.75,
        'moisture_index_ERA5_LAND': 1.0004,
        'seasonality': 2.5,
        'seasonality_FAO_PM': -0.25,
        'seasonality_ERA5_LAND': -0.0001,
    }
    parsed = json.loads(
        regen.round_jsonl_climate_records([json.dumps(rec_oob)])[0]
    )
    assert parsed['moisture_index'] == 1.0
    assert parsed['moisture_index_FAO_PM'] == -1.0
    assert parsed['moisture_index_ERA5_LAND'] == 1.0
    assert parsed['seasonality'] == 2.0
    assert parsed['seasonality_FAO_PM'] == 0.0
    assert parsed['seasonality_ERA5_LAND'] == 0.0
