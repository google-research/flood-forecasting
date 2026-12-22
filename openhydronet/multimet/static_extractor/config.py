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

"""Property classifications and constants for the static attributes extractor.

Lists HydroATLAS field classifications (majority-vote categorical fields,
pour-point outlet sums, ignored and upstream fields), HydroBASINS continent
prefixes and bounding boxes, Caravan ERA5 climate column names and aliases,
and ERA5 source specification validation.

Per-attribute metadata (names, units, scale factors, categories) lives in
:mod:`openhydronet.multimet.static_extractor.schema`. Local file-system and
cloud paths are never assumed here: callers pass them explicitly.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Mapping

# Discrete categorical properties (area-weighted majority vote).
MAJORITY_PROPERTIES: Final[tuple[str, ...]] = (
    'clz_cl_smj',  # Climate zones (18 classes)
    'cls_cl_smj',  # Climate strata (125 classes)
    'glc_cl_smj',  # Land cover (22 classes)
    'pnv_cl_smj',  # Potential natural vegetation (15 classes)
    'wet_cl_smj',  # Wetland (13 classes, 13 = no wetland)
    'tbi_cl_smj',  # Terrestrial biomes (14 classes)
    'tec_cl_smj',  # Terrestrial Ecoregions (846 classes)
    'fmh_cl_smj',  # Freshwater Major Habitat Types (13 classes)
    'fec_cl_smj',  # Freshwater Ecoregions (426 classes)
    'lit_cl_smj',  # Lithological classes (16 classes)
)

# Pour-point / upstream terminal properties.
POUR_POINT_PROPERTIES: Final[tuple[str, ...]] = (
    'dis_m3_pmn',
    'dis_m3_pmx',
    'dis_m3_pyr',
    'lkv_mc_usu',
    'rev_mc_usu',
    'ria_ha_usu',
    'riv_tc_usu',
    'pop_ct_usu',
    'dor_pc_pva',
)

# HydroSHEDS system / topological properties ignored or processed separately.
IGNORE_PROPERTIES: Final[tuple[str, ...]] = (
    'system:index',
    'COAST',
    'DIST_MAIN',
    'DIST_SINK',
    'ENDO',
    'MAIN_BAS',
    'NEXT_SINK',
    'ORDER_',
    'PFAF_ID',
    'SORT',
    'Shape_Length',
    'Shape_Area',
    'Shape_Leng',
)

# Topological navigation attributes used for sub-basin accounting.
ADDITIONAL_PROPERTIES: Final[tuple[str, ...]] = (
    'HYBAS_ID',
    'NEXT_DOWN',
    'SUB_AREA',
    'UP_AREA',
)

# Upstream attributes ignored in favor of per-subbasin '_s' areal properties.
UPSTREAM_PROPERTIES: Final[tuple[str, ...]] = (
    'aet_mm_uyr',
    'ari_ix_uav',
    'cly_pc_uav',
    'cmi_ix_uyr',
    'crp_pc_use',
    'ele_mt_uav',
    'ero_kh_uav',
    'for_pc_use',
    'gdp_ud_usu',
    'gla_pc_use',
    *(f'glc_pc_u{i:02d}' for i in range(1, 23)),
    'hft_ix_u09',
    'hft_ix_u93',
    'inu_pc_ult',
    'inu_pc_umn',
    'inu_pc_umx',
    'ire_pc_use',
    'kar_pc_use',
    'lka_pc_use',
    'nli_ix_uav',
    'pac_pc_use',
    'pet_mm_uyr',
    *(f'pnv_pc_u{i:02d}' for i in range(1, 16)),
    'pop_ct_ssu',
    'ppd_pk_uav',
    'pre_mm_uyr',
    'prm_pc_use',
    'pst_pc_use',
    'ria_ha_ssu',
    'riv_tc_ssu',
    'rdd_mk_uav',
    'slp_dg_uav',
    'slt_pc_uav',
    'snd_pc_uav',
    'snw_pc_uyr',
    'soc_th_uav',
    'swc_pc_uyr',
    'tmp_dc_uyr',
    'urb_pc_use',
    *(f'wet_pc_u{i:02d}' for i in range(1, 10)),
    'wet_pc_ug1',
    'wet_pc_ug2',
    'gad_id_smj',
)

# HydroBASINS continent ID prefix mapping (leading digit of HYBAS_ID).
CONTINENT_MAP: Final[Mapping[int, str]] = MappingProxyType(
    {
        1: 'af',  # Africa
        2: 'eu',  # Europe
        3: 'si',  # Siberia
        4: 'as',  # Central / South / East Asia
        5: 'au',  # Australia / Oceania
        6: 'sa',  # South America
        7: 'na',  # North America
        8: 'ar',  # Arctic
        9: 'gr',  # Greenland
    }
)

# Bounding boxes (minx, miny, maxx, maxy) of continental Level 12 GeoParquets.
CONTINENT_BBOXES: Final[Mapping[str, tuple[float, float, float, float]]] = (
    MappingProxyType(
        {
            'af': (-18.2, -34.9, 54.6, 37.6),
            'ar': (-180.0, 51.2, -61.0, 83.3),
            'as': (57.6, 1.1, 151.0, 56.0),
            'au': (94.9, -55.2, 180.1, 24.4),
            'eu': (-24.6, 12.5, 69.6, 81.9),
            'gr': (-73.1, 59.7, -11.3, 83.7),
            'na': (-138.0, 5.4, -52.6, 62.8),
            'sa': (-92.1, -56.0, -32.3, 14.9),
            'si': (58.9, 45.5, 180.0, 81.3),
        }
    )
)

CARAVAN_CLIMATE_COLUMNS: Final[tuple[str, ...]] = (
    'p_mean',
    'pet_mean',
    'pet_mean_FAO_PM',
    'pet_mean_ERA5_LAND',
    'aridity',
    'aridity_FAO_PM',
    'aridity_ERA5_LAND',
    'frac_snow',
    'moisture_index',
    'moisture_index_FAO_PM',
    'moisture_index_ERA5_LAND',
    'seasonality',
    'seasonality_FAO_PM',
    'seasonality_ERA5_LAND',
    'high_prec_freq',
    'high_prec_dur',
    'low_prec_freq',
    'low_prec_dur',
)

CARAVAN_CLIMATE_INDICES: Final[frozenset[str]] = frozenset(
    CARAVAN_CLIMATE_COLUMNS
)

# Caravan (>= v1.5) convention: unsuffixed PET-derived indices use FAO-56
# Penman-Monteith PET, so ``*_FAO_PM`` columns are exact aliases of the
# unsuffixed columns. ``*_ERA5_LAND`` columns are distinct and never aliased.
CARAVAN_CLIMATE_ALIASES: Final[Mapping[str, str]] = MappingProxyType(
    {
        'pet_mean_FAO_PM': 'pet_mean',
        'aridity_FAO_PM': 'aridity',
        'moisture_index_FAO_PM': 'moisture_index',
        'seasonality_FAO_PM': 'seasonality',
    }
)

VALID_SINGLE_ERA5_SOURCES: Final[frozenset[str]] = frozenset(
    {'timeseries', 'hybas', 'gridded'}
)


def validate_era5_source_spec(era5_source: str | None) -> str | None:
    """Validate an ERA5 source mode or comma-separated priority list.

    Args:
      era5_source: ``None``, ``'auto'``, a single source name (``'timeseries'``,
        ``'hybas'``, ``'gridded'``), or a comma-separated priority list.

    Returns:
      Normalized lowercase source spec string, or ``None`` when input is
      ``None``.

    Raises:
      ValueError: If any token is not a valid ERA5 climate source.
    """
    if era5_source is None:
        return None
    cleaned = era5_source.strip().lower()
    if not cleaned or cleaned == 'auto':
        return 'auto'
    tokens = [t.strip() for t in cleaned.split(',') if t.strip()]
    if not tokens or any(t not in VALID_SINGLE_ERA5_SOURCES for t in tokens):
        raise ValueError(
            f'Invalid era5_source {era5_source!r}; must be "auto", '
            '"timeseries", "hybas", "gridded", or a comma-separated '
            'priority list of those sources.'
        )
    return ','.join(tokens)


__all__ = [
    'ADDITIONAL_PROPERTIES',
    'CARAVAN_CLIMATE_ALIASES',
    'CARAVAN_CLIMATE_COLUMNS',
    'CARAVAN_CLIMATE_INDICES',
    'CONTINENT_BBOXES',
    'CONTINENT_MAP',
    'IGNORE_PROPERTIES',
    'MAJORITY_PROPERTIES',
    'POUR_POINT_PROPERTIES',
    'UPSTREAM_PROPERTIES',
    'VALID_SINGLE_ERA5_SOURCES',
    'validate_era5_source_spec',
]
