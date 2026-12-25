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

"""Frontend adapter for `openhydronet.multimet.static_extractor`."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely.geometry

from frontend.config import (
    BASIN_ATLAS_GDB_NAME,
    DEFAULT_GCS_ERA5_CLIMATE_URI,
    DEFAULT_GCS_GRIDDED_ERA5_URI,
    DEFAULT_GCS_HYDROATLAS_URI,
    HYDRO_ATLAS_LEV12_PARQUET_NAME,
    HYDRO_BASINS_DIR,
    OPENHYDRONET_DATA_CACHE_DIR,
    OPENHYDRONET_ERA5_CLIMATE_CACHE_DIR,
    OPENHYDRONET_HYDROATLAS_CACHE_DIR,
    SHARED_HYDROATLAS_DIR,
    format_gcs_uri_config_hint,
)
from openhydronet.multimet.static_extractor import (
    ATTRIBUTE_CATEGORIES,
    ATTRIBUTE_REGISTRY,
    CARAVAN_CLIMATE_ALIASES,
    CatchmentAttributes,
    StaticAttributesExtractor,
    UnsupportedHydroATLASLevelError,
    get_attribute_definition,
    to_physical_units,
)
from openhydronet.multimet.static_extractor.climate import (
    is_complete_climate_indices_file,
)
from openhydronet.multimet.static_extractor.schema import (
    SOURCE_DERIVED,
    SOURCE_ERA5_CLIMATE,
    SOURCE_HYDROATLAS,
)
from openhydronet.multimet.utils.gcs import is_gcs_path

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openhydronet.multimet.static_extractor.schema import (
        AttributeDefinition,
    )

MAX_MAP_FEATURES: int = 2500
_FINEST_HYDROATLAS_LEVEL: int = 12
_NODATA_SENTINEL: float = -900.0
_WETLAND_NO_CLASS: int = 13
_MAX_JSON_DEPTH: int = 32
_BBOX_LEN: int = 4
_MAX_LON: float = 180.0
_MAX_LAT: float = 90.0
_DEFAULT_MAX_BBOX_SPAN_DEG: float = 12.0

ZOOM_TO_LEVEL: dict[int, int] = {
    **dict.fromkeys(range(4), 4),
    4: 5,
    5: 6,
    6: 7,
    7: 8,
    8: 10,
    **dict.fromkeys(range(9, 21), _FINEST_HYDROATLAS_LEVEL),
}
_MIN_ZOOM: int = min(ZOOM_TO_LEVEL)
_MAX_ZOOM: int = max(ZOOM_TO_LEVEL)

LEVEL_SIMPLIFY_TOL: dict[int, float] = {
    **dict.fromkeys(range(1, 6), 0.015),
    6: 0.006,
    7: 0.006,
    8: 0.002,
    9: 0.002,
    **dict.fromkeys(range(10, 13), 0.0005),
}

LEVEL_MAX_BBOX_SPAN_DEG: dict[int, float] = {
    **dict.fromkeys(range(1, 6), 360.0),
    6: 120.0,
    7: 80.0,
    8: 45.0,
    9: 30.0,
    10: 20.0,
    11: 15.0,
    12: 12.0,
}

_SUMMARY_ATTRIBUTE_KEYS: tuple[tuple[str, str], ...] = (
    ('elevation_mean_m', 'ele_mt_sav'),
    ('slope_mean_deg', 'slp_dg_sav'),
    ('annual_precip_mm', 'pre_mm_syr'),
    ('annual_temp_c', 'tmp_dc_syr'),
    ('aridity_index', 'ari_ix_sav'),
    ('era5_p_mean_mm_day', 'p_mean'),
    ('era5_pet_mean_mm_day', 'pet_mean_ERA5_LAND'),
    ('era5_fao_pet_mean_mm_day', 'pet_mean_FAO_PM'),
    ('era5_aridity', 'aridity_ERA5_LAND'),
    ('era5_fao_aridity', 'aridity_FAO_PM'),
    ('era5_frac_snow_pc', 'frac_snow'),
    ('forest_fraction_pc', 'for_pc_sse'),
    ('cropland_fraction_pc', 'crp_pc_sse'),
    ('urban_fraction_pc', 'urb_pc_sse'),
    ('dominant_land_cover_class', 'glc_cl_smj'),
    ('soil_clay_pc', 'cly_pc_sav'),
    ('soil_sand_pc', 'snd_pc_sav'),
    ('soil_silt_pc', 'slt_pc_sav'),
    ('groundwater_table_depth_cm', 'gwt_cm_sav'),
    ('soil_water_content_pc', 'swc_pc_syr'),
    ('inundation_max_pc', 'inu_pc_smx'),
)


def _resolve_gcs_uri(*env_vars: str) -> str | None:
    """Return the first non-empty stripped GCS URI from `env_vars`."""
    for env_var in env_vars:
        raw = os.environ.get(env_var, '').strip()
        if raw:
            return raw
    return None


def _split_local_and_gcs(
    path: Path | str | None,
    gcs_uri: str | None,
) -> tuple[Path | None, str | None]:
    """Forward GCS URIs out of local path slots into the paired GCS URI slot."""
    if path is not None and is_gcs_path(path):
        return None, str(path)
    return (Path(path) if path is not None else None), gcs_uri


def _find_local_hydroatlas_path() -> Path | None:
    """Probe standard local directories for a usable BasinATLAS dataset."""
    candidates = (
        OPENHYDRONET_HYDROATLAS_CACHE_DIR / BASIN_ATLAS_GDB_NAME,
        OPENHYDRONET_HYDROATLAS_CACHE_DIR,
        OPENHYDRONET_DATA_CACHE_DIR / 'basin_atlas' / BASIN_ATLAS_GDB_NAME,
        OPENHYDRONET_DATA_CACHE_DIR / 'basin_atlas',
        SHARED_HYDROATLAS_DIR / BASIN_ATLAS_GDB_NAME,
        SHARED_HYDROATLAS_DIR,
        HYDRO_BASINS_DIR / 'basin_atlas' / BASIN_ATLAS_GDB_NAME,
    )
    for cand in candidates:
        if not cand.exists():
            continue
        if cand.name.endswith('.gdb') and any(cand.glob('*.gdbtable')):
            return cand
        subpoly_dir = cand / 'subpolygons'
        if (
            (cand / HYDRO_ATLAS_LEV12_PARQUET_NAME).is_file()
            and subpoly_dir.is_dir()
            and any(subpoly_dir.glob('hybas_*_lev12_v1c.geoparquet'))
        ):
            return cand
    return None


def _find_local_era5_cache_dir() -> Path | None:
    """Probe standard local directories for complete ERA5 climate tables."""
    for cand in (
        OPENHYDRONET_ERA5_CLIMATE_CACHE_DIR,
        SHARED_HYDROATLAS_DIR / 'era5_climate',
    ):
        if cand.is_dir() and any(
            is_complete_climate_indices_file(p)
            for p in cand.glob('*_climate_indices.txt')
        ):
            return cand
    return None


def resolve_app_static_extractor_paths() -> dict[str, Any]:
    """Resolve local and explicit GCS paths for `StaticAttributesExtractor`.

    Checks `HYDROATLAS_GDB_PATH`, `ERA5_CLIMATE_CACHE_DIR`,
    `ERA5_GRIDDED_ZARR_URI`, `OPENHYDRONET_ERA5_ARCHIVE_URI`,
    `OPENHYDRONET_HYDROATLAS_GCS_URI`, and
    `OPENHYDRONET_ERA5_CLIMATE_GCS_URI` first, then probes standard local
    cache directories. GCS URIs in `HYDROATLAS_GDB_PATH` or
    `ERA5_CLIMATE_CACHE_DIR` are forwarded symmetrically to `gcs_gdb_uri` and
    `gcs_era5_climate_uri`. Never falls back silently to public bucket URIs.

    Returns:
        Dictionary of resolved local paths and explicit GCS URIs for
        `StaticAttributesExtractor`.
    """
    env_gdb = os.environ.get('HYDROATLAS_GDB_PATH', '').strip() or None
    gcs_gdb_uri = _resolve_gcs_uri('OPENHYDRONET_HYDROATLAS_GCS_URI')
    resolved_gdb, gcs_gdb_uri = _split_local_and_gcs(
        env_gdb if env_gdb is not None else _find_local_hydroatlas_path(),
        gcs_gdb_uri,
    )

    env_era5 = os.environ.get('ERA5_CLIMATE_CACHE_DIR', '').strip() or None
    gcs_era5_uri = _resolve_gcs_uri('OPENHYDRONET_ERA5_CLIMATE_GCS_URI')
    resolved_era5, gcs_era5_uri = _split_local_and_gcs(
        env_era5 if env_era5 is not None else _find_local_era5_cache_dir(),
        gcs_era5_uri,
    )

    return {
        'gdb_path': resolved_gdb,
        'era5_cache_dir': resolved_era5,
        'gridded_era5_uri': _resolve_gcs_uri(
            'ERA5_GRIDDED_ZARR_URI', 'OPENHYDRONET_ERA5_ARCHIVE_URI'
        ),
        'gcs_gdb_uri': gcs_gdb_uri,
        'gcs_era5_climate_uri': gcs_era5_uri,
    }


_EXTRACTOR_LOCK = threading.Lock()
_extractor_instance: StaticAttributesExtractor | None = None


def reset_attributes_extractor() -> None:
    """Clear the cached `StaticAttributesExtractor` singleton."""
    global _extractor_instance  # noqa: PLW0603
    with _EXTRACTOR_LOCK:
        _extractor_instance = None


def get_attributes_extractor() -> StaticAttributesExtractor:
    """Return a lazily initialized `StaticAttributesExtractor` singleton."""
    global _extractor_instance  # noqa: PLW0603
    with _EXTRACTOR_LOCK:
        if _extractor_instance is None:
            paths = resolve_app_static_extractor_paths()
            local_gdb = paths['gdb_path']
            gcs_gdb_uri = (
                None if local_gdb is not None else paths['gcs_gdb_uri']
            )
            local_era5 = paths['era5_cache_dir']
            gcs_era5_uri = (
                None
                if local_era5 is not None
                else paths['gcs_era5_climate_uri']
            )
            if local_gdb is None and gcs_gdb_uri is None:
                raise ValueError(
                    'No local HydroATLAS dataset found and no explicit GCS '
                    'URI is configured. Set HYDROATLAS_GDB_PATH to a local '
                    'BasinATLAS GDB/Parquet directory, or opt in to GCS '
                    f'streaming: {format_gcs_uri_config_hint("HYDROATLAS")} '
                    '(and optionally OPENHYDRONET_ERA5_CLIMATE_GCS_URI for '
                    'ERA5 climate indices; see '
                    'openhydronet.multimet.utils.public_uri_hints for public '
                    'bucket URI examples).'
                )
            # Set no_download=True when either local dataset is absent so GCS
            # reads stream in memory instead of downloading multi-GB archives
            # into the frontend cache directory.
            _extractor_instance = StaticAttributesExtractor(
                gdb_path=local_gdb,
                era5_cache_dir=local_era5,
                gridded_era5_uri=paths['gridded_era5_uri'],
                gcs_gdb_uri=gcs_gdb_uri,
                gcs_era5_climate_uri=gcs_era5_uri,
                no_download=(local_gdb is None or local_era5 is None),
            )
        return _extractor_instance


def zoom_to_hydroatlas_level(zoom: float, available: Sequence[int]) -> int:
    """Map a slippy-map zoom level to the best available BasinATLAS level.

    Negative and non-finite zooms clamp to the coarsest zoom (`0`); zooms above
    `20` clamp to the finest zoom (`20`).

    Args:
        zoom: Slippy-map zoom value (`0..20`).
        available: Sequence of available Pfafstetter levels (`1..12`).

    Returns:
        Selected Pfafstetter level integer.
    """
    if isinstance(zoom, (bool, np.bool_)):
        raise TypeError('zoom must be a number, not bool.')
    zoom_f = float(zoom)
    clamped = (
        _MIN_ZOOM
        if not math.isfinite(zoom_f)
        else max(_MIN_ZOOM, min(_MAX_ZOOM, math.floor(zoom_f)))
    )
    target = ZOOM_TO_LEVEL[clamped]
    valid = [lvl for lvl in available if lvl <= target]
    if valid:
        return max(valid)
    return min(available) if available else _FINEST_HYDROATLAS_LEVEL


def _sanitize_value(obj: object, depth: int, max_depth: int) -> object:
    """Recursively sanitize a value with an explicit nesting-depth guard."""
    if depth > max_depth:
        raise ValueError(
            f'sanitize_for_json exceeded maximum recursion depth ({max_depth}).'
        )
    out: object = obj
    if isinstance(obj, (bool, np.bool_)):
        out = bool(obj)
    elif isinstance(obj, (int, np.integer)):
        out = int(obj)
    elif isinstance(obj, (float, np.floating)):
        fv = float(obj)
        out = fv if math.isfinite(fv) else None
    elif isinstance(obj, np.ndarray):
        out = (
            _sanitize_value(obj.item(), depth + 1, max_depth)
            if obj.ndim == 0
            else [
                _sanitize_value(item, depth + 1, max_depth)
                for item in obj.tolist()
            ]
        )
    elif isinstance(obj, Mapping):
        out = {
            str(k): _sanitize_value(v, depth + 1, max_depth)
            for k, v in obj.items()
        }
    elif isinstance(obj, (list, tuple)):
        out = [_sanitize_value(item, depth + 1, max_depth) for item in obj]
    return out


def sanitize_for_json(
    obj: object,
    *,
    max_depth: int = _MAX_JSON_DEPTH,
) -> object:
    """Recursively convert `NaN`/`Inf` floats and NumPy objects for JSON.

    Args:
        obj: Arbitrary nested Python/NumPy value.
        max_depth: Maximum nesting depth before raising `ValueError`.

    Returns:
        JSON-serializable value with `NaN` and `Inf` converted to `None`.
    """
    if max_depth < 0:
        raise ValueError(f'max_depth must be non-negative, got {max_depth}.')
    return _sanitize_value(obj, 0, max_depth)


def _first_present[T](*values: T | None) -> T | None:
    """Return the first value that is not `None`."""
    return next((val for val in values if val is not None), None)


def _coerce_finite_float(raw_val: object) -> float | None:
    """Return a finite Python `float` for `raw_val`, or `None` if invalid."""
    if raw_val is None or isinstance(raw_val, (bool, np.bool_)):
        return None
    try:
        fv = float(raw_val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def card_payload_from_cache_entry(
    catchment_id: str,
    entry: Mapping[str, Any],
) -> dict[str, Any]:
    """Construct the UI attribute card payload from a persisted cache entry.

    Validates that `area_km2`, `subbasin_weights_km2`, and
    `area_fraction_used_for_aggregation` are explicitly present rather than
    fabricating `0.0` weights or `1.0` coverage fractions.

    Args:
        catchment_id: Unique catchment identifier.
        entry: Persisted dictionary from `extracted_attributes.json`.

    Returns:
        Formatted UI attribute card payload dictionary.

    Raises:
        ValueError: If `attributes`, `area_km2`, `subbasin_weights_km2`, or
            `area_fraction_used_for_aggregation` is missing or invalid.
    """
    attrs = (
        entry['attributes']
        if 'attributes' in entry
        else entry.get('raw_attributes', entry)
    )
    if attrs is None or not isinstance(attrs, Mapping):
        raise ValueError(
            f'Cache entry for {catchment_id!r} has invalid attributes '
            f'(expected mapping, got {type(attrs).__name__}).'
        )
    raw_summary = entry.get('summary')
    summary = raw_summary if isinstance(raw_summary, Mapping) else {}

    raw_area = _first_present(
        entry.get('area_km2'),
        summary.get('total_area_km2'),
        attrs.get('basin_area'),
    )
    if raw_area is None:
        raise ValueError(
            f'Cache entry for {catchment_id!r} is missing area_km2.'
        )
    area_km2 = _coerce_finite_float(raw_area)
    if area_km2 is None or area_km2 <= 0.0:
        raise ValueError(
            f'Cache entry for {catchment_id!r} has invalid '
            f'area_km2={raw_area!r}.'
        )

    subbasin_ids = tuple(
        int(x)
        for x in _first_present(
            entry.get('subbasin_ids'), summary.get('subbasin_ids'), ()
        )
    )
    raw_weights = _first_present(
        entry.get('subbasin_weights_km2'), summary.get('subbasin_weights_km2')
    )
    if subbasin_ids:
        if raw_weights is None or len(raw_weights) != len(subbasin_ids):
            raise ValueError(
                f'Cache entry for {catchment_id!r} is missing '
                'subbasin_weights_km2 matching subbasin_ids.'
            )
        subbasin_weights_km2 = tuple(float(w) for w in raw_weights)
    else:
        subbasin_weights_km2 = ()

    raw_fraction = _first_present(
        entry.get('area_fraction_used_for_aggregation'),
        summary.get('area_fraction_used_for_aggregation'),
        attrs.get('area_fraction_used_for_aggregation'),
    )
    area_fraction = _coerce_finite_float(raw_fraction)
    if area_fraction is None:
        raise ValueError(
            f'Cache entry for {catchment_id!r} is missing '
            'area_fraction_used_for_aggregation.'
        )

    return build_attribute_card_payload(
        CatchmentAttributes(
            catchment_id=catchment_id,
            attributes=attrs,
            subbasin_ids=subbasin_ids,
            subbasin_weights_km2=subbasin_weights_km2,
            area_km2=area_km2,
            area_fraction_used_for_aggregation=area_fraction,
        )
    )


def _format_card_value(
    val: object,
    defn: AttributeDefinition,
) -> float | int:
    """Format a physical-unit attribute value for card display."""
    fv = _coerce_finite_float(val)
    if fv is None:
        return math.nan
    unit = defn.physical_unit
    if defn.is_categorical or unit.startswith('class') or unit == 'people':
        return round(fv)
    if unit in ('m', 'mm/yr', 'M m³'):
        return round(fv, 1)
    return round(fv, 3)


def build_attribute_card_payload(res: CatchmentAttributes) -> dict[str, Any]:
    """Format a `CatchmentAttributes` result into the UI card payload.

    Args:
        res: Extracted `CatchmentAttributes` object.

    Returns:
        JSON-safe dictionary containing categorized physical-unit attributes,
        summary metrics, and aggregation provenance.
    """
    processed: dict[str, float | int] = {}
    categories: dict[str, list[dict[str, Any]]] = {
        cat: [] for cat in ATTRIBUTE_CATEGORIES
    }
    for key, val in res.physical_units(strict=False).items():
        defn = get_attribute_definition(key)
        if defn is None:
            continue
        scaled_val = _format_card_value(val, defn)
        processed[key] = scaled_val
        categories.setdefault(defn.category, []).append(
            {
                'key': key,
                'name': defn.name,
                'value': scaled_val,
                'unit': defn.physical_unit,
                'description': defn.description,
                'category': defn.category,
            }
        )

    area_rounded = round(res.area_km2, 2)
    agg_fraction = float(res.area_fraction_used_for_aggregation)
    sub_ids = list(res.subbasin_ids)
    sub_weights = list(res.subbasin_weights_km2)
    summary = {
        'catchment_id': res.catchment_id,
        **{
            s_key: processed.get(a_key, np.nan)
            for s_key, a_key in _SUMMARY_ATTRIBUTE_KEYS
        },
        'total_area_km2': area_rounded,
        'area_fraction_used_for_aggregation': agg_fraction,
        'intersected_subbasins': len(sub_ids),
        'subbasin_ids': sub_ids,
        'subbasin_weights_km2': sub_weights,
    }
    raw_attrs = dict(res.attributes)
    # Keep backward-compatible alias keys (attributes/raw_attributes,
    # flat_attributes/processed_attributes, area_km2/total_area_km2).
    return sanitize_for_json(
        {
            'status': 'success',
            'catchment_id': res.catchment_id,
            'attributes': raw_attrs,
            'raw_attributes': raw_attrs,
            'flat_attributes': processed,
            'summary': summary,
            'categories': categories,
            'processed_attributes': processed,
            'intersected_subbasins_count': len(sub_ids),
            'subbasin_ids': sub_ids,
            'subbasin_weights_km2': sub_weights,
            'area_km2': area_rounded,
            'total_area_km2': area_rounded,
            'area_fraction_used_for_aggregation': agg_fraction,
        }
    )


def _validate_map_bbox(
    bbox: tuple[float, float, float, float],
    target_level: int,
) -> tuple[float, float, float, float]:
    """Validate geographic `bbox` bounds and span guard for `target_level`."""
    if len(bbox) != _BBOX_LEN:
        raise ValueError('bbox must be a tuple of 4 floats')
    if any(
        isinstance(v, (bool, np.bool_))
        or not isinstance(v, (int, float, np.number))
        for v in bbox
    ):
        raise TypeError('bbox values must be numbers')
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (min_lon, min_lat, max_lon, max_lat)):
        raise ValueError('bbox values must be finite')
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError(
            'bbox must satisfy min_lon < max_lon, min_lat < max_lat'
        )
    if not (
        -_MAX_LON <= min_lon < max_lon <= _MAX_LON
        and -_MAX_LAT <= min_lat < max_lat <= _MAX_LAT
    ):
        raise ValueError('bbox values out of geographic range')

    lon_span, lat_span = max_lon - min_lon, max_lat - min_lat
    max_span = LEVEL_MAX_BBOX_SPAN_DEG.get(
        target_level, _DEFAULT_MAX_BBOX_SPAN_DEG
    )
    if lon_span > max_span or lat_span > max_span:
        raise ValueError(
            f'Requested bbox span ({lon_span:.2f}° x {lat_span:.2f}°) '
            f'exceeds maximum allowed span ({max_span:.1f}°) for HydroATLAS '
            f'level {target_level}. Zoom in or request a coarser level.'
        )
    return (min_lon, min_lat, max_lon, max_lat)


def _mask_hydroatlas_sentinel(
    attribute: str,
    defn: AttributeDefinition,
    fval: float,
) -> float | None:
    """Apply HydroATLAS nodata sentinel masking prior to unit conversion."""
    if defn.source != SOURCE_HYDROATLAS:
        return fval
    if attribute == 'wet_cl_smj':
        return float(_WETLAND_NO_CLASS) if fval < 0 else fval
    if defn.is_categorical:
        return None if fval < 0 else fval
    return None if fval <= _NODATA_SENTINEL else fval


def _clean_map_attribute_value(
    attribute: str,
    defn: AttributeDefinition,
    raw_val: object,
) -> float | int | None:
    """Mask HydroATLAS nodata sentinels before scaling to physical units."""
    fval = _coerce_finite_float(raw_val)
    if fval is None:
        return None
    masked = _mask_hydroatlas_sentinel(attribute, defn, fval)
    if masked is None:
        return None
    scaled = masked * float(defn.scale) if defn.scale is not None else masked
    if not math.isfinite(scaled):
        return None
    return round(scaled) if defn.is_categorical else round(scaled, 4)


def _resolve_map_attribute_and_level(
    extractor: StaticAttributesExtractor,
    attribute: str,
    zoom: float,
    level: int | None,
) -> tuple[AttributeDefinition, int]:
    """Validate `attribute`, ERA5 availability, and target HydroATLAS level."""
    defn = get_attribute_definition(attribute)
    if defn is None:
        raise ValueError(
            f'Unknown static attribute {attribute!r}; expected a registered '
            'key from ATTRIBUTE_REGISTRY.'
        )
    if defn.source == SOURCE_DERIVED:
        raise ValueError(
            f'Attribute {attribute!r} is a catchment-derived metric and '
            'cannot be rendered as a per-subbasin map layer.'
        )

    avail = extractor.available_levels
    if defn.source == SOURCE_ERA5_CLIMATE:
        if level is not None and (
            isinstance(level, bool) or level != _FINEST_HYDROATLAS_LEVEL
        ):
            raise UnsupportedHydroATLASLevelError(
                f"Attribute '{attribute}' (era5_climate) is only available "
                f'at HydroATLAS level {_FINEST_HYDROATLAS_LEVEL}'
            )
        if extractor.era5_loader is None:
            raise ValueError(
                f"Attribute '{attribute}' requires ERA5 climate indices, but "
                'the extractor has no ERA5 climate source configured. Set '
                'ERA5_CLIMATE_CACHE_DIR or OPENHYDRONET_ERA5_CLIMATE_GCS_URI '
                '(see openhydronet.multimet.utils.public_uri_hints).'
            )
        target_level = _FINEST_HYDROATLAS_LEVEL
    else:
        target_level = (
            level
            if level is not None
            else zoom_to_hydroatlas_level(zoom, avail)
        )

    if (
        isinstance(target_level, bool)
        or not isinstance(target_level, int)
        or target_level not in avail
    ):
        raise UnsupportedHydroATLASLevelError(
            f'HydroATLAS level {target_level!r} is not available '
            f'(available: {tuple(avail)}).'
        )
    return defn, target_level


def build_map_layer_geojson(
    extractor: StaticAttributesExtractor,
    bbox: tuple[float, float, float, float],
    *,
    zoom: float,
    attribute: str,
    level: int | None = None,
) -> dict[str, Any]:
    """Build a GeoJSON `FeatureCollection` of BasinATLAS sub-basins in `bbox`.

    Args:
        extractor: Initialized `StaticAttributesExtractor`.
        bbox: Bounding box `(min_lon, min_lat, max_lon, max_lat)`.
        zoom: Slippy-map zoom level used when `level` is `None`.
        attribute: Attribute key from `ATTRIBUTE_REGISTRY`.
        level: Optional explicit Pfafstetter level override (`1..12`).

    Returns:
        JSON-safe GeoJSON `FeatureCollection` with physical-unit values and
        summary statistics (`min_value`, `mean_value`, `max_value`).
    """
    defn, target_level = _resolve_map_attribute_and_level(
        extractor, attribute, zoom, level
    )
    validated_bbox = _validate_map_bbox(bbox, target_level)

    cols = ['HYBAS_ID', 'SUB_AREA', 'UP_AREA']
    if defn.source == SOURCE_HYDROATLAS and attribute not in cols:
        cols.append(attribute)

    gdf = extractor.read_subbasins(
        validated_bbox, level=target_level, columns=cols
    )
    if not gdf.empty and 'HYBAS_ID' in gdf.columns:
        gdf = gdf.drop_duplicates(subset=['HYBAS_ID'], keep='first')

    truncated = len(gdf) > MAX_MAP_FEATURES
    if truncated:
        gdf = gdf.head(MAX_MAP_FEATURES).copy()

    if defn.source == SOURCE_ERA5_CLIMATE and len(gdf) > 0:
        hybas_ids = list(
            dict.fromkeys(int(h) for h in gdf['HYBAS_ID'].tolist())
        )
        clim_df = extractor.read_subbasin_climate_indices(hybas_ids)
        clim_df = (
            clim_df.drop_duplicates(subset=['HYBAS_ID'], keep='first')
            if 'HYBAS_ID' in clim_df.columns
            else clim_df[~clim_df.index.duplicated(keep='first')]
        )
        gdf = gdf.merge(clim_df, on='HYBAS_ID', how='left')

    features: list[dict[str, Any]] = []
    valid_vals: list[float] = []
    simplify_tol = LEVEL_SIMPLIFY_TOL.get(target_level, 0.0)

    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        geom_out = (
            geom.simplify(simplify_tol, preserve_topology=True)
            if simplify_tol > 0
            else geom
        )
        sub_area = round(_coerce_finite_float(row.get('SUB_AREA')) or 0.0, 2)
        up_area = round(_coerce_finite_float(row.get('UP_AREA')) or 0.0, 2)
        scaled_val = (
            _clean_map_attribute_value(attribute, defn, row.get(attribute))
            if attribute in row
            else None
        )
        if scaled_val is not None:
            valid_vals.append(float(scaled_val))

        features.append(
            {
                'type': 'Feature',
                'geometry': shapely.geometry.mapping(geom_out),
                'properties': {
                    'HYBAS_ID': int(row.get('HYBAS_ID', 0)),
                    'SUB_AREA': sub_area,
                    'UP_AREA': up_area,
                    'sub_area_km2': sub_area,
                    'up_area_km2': up_area,
                    'attribute': attribute,
                    attribute: scaled_val,
                    'value': scaled_val,
                    'unit': defn.physical_unit,
                    'level': target_level,
                },
            }
        )

    return sanitize_for_json(
        {
            'status': 'success',
            'type': 'FeatureCollection',
            'features': features,
            'properties': {
                'attribute': attribute,
                'attribute_key': attribute,
                'label': defn.name,
                'unit': defn.physical_unit,
                'category': defn.category,
                'description': defn.description,
                'level': target_level,
                'layer': f'BasinATLAS_v10_lev{target_level:02d}',
                'count': len(features),
                'min_value': (
                    round(float(min(valid_vals)), 4) if valid_vals else None
                ),
                'mean_value': (
                    round(float(np.mean(valid_vals)), 4) if valid_vals else None
                ),
                'max_value': (
                    round(float(max(valid_vals)), 4) if valid_vals else None
                ),
                'truncated': truncated,
            },
        }
    )


def build_schema_payload() -> dict[str, Any]:
    """Build the UI schema payload listing registered HydroATLAS attributes.

    Returns:
        Dictionary containing `attributes` map, `attribute_list`, and
        `extractor_source`.
    """
    attr_list = [
        {
            'key': v.key,
            'name': v.name,
            'label': v.name,
            'category': v.category,
            'unit': v.physical_unit,
            'source': v.source,
            'desc': v.description,
            'description': v.description,
        }
        for v in ATTRIBUTE_REGISTRY.values()
    ]
    return {
        'attributes': {a['key']: a for a in attr_list},
        'attribute_list': attr_list,
        'extractor_source': 'openhydronet.multimet.static_extractor',
    }


__all__ = [
    'ATTRIBUTE_REGISTRY',
    'CARAVAN_CLIMATE_ALIASES',
    'DEFAULT_GCS_ERA5_CLIMATE_URI',
    'DEFAULT_GCS_GRIDDED_ERA5_URI',
    'DEFAULT_GCS_HYDROATLAS_URI',
    'LEVEL_MAX_BBOX_SPAN_DEG',
    'LEVEL_SIMPLIFY_TOL',
    'MAX_MAP_FEATURES',
    'ZOOM_TO_LEVEL',
    'CatchmentAttributes',
    'StaticAttributesExtractor',
    'UnsupportedHydroATLASLevelError',
    'build_attribute_card_payload',
    'build_map_layer_geojson',
    'build_schema_payload',
    'card_payload_from_cache_entry',
    'get_attribute_definition',
    'get_attributes_extractor',
    'reset_attributes_extractor',
    'resolve_app_static_extractor_paths',
    'sanitize_for_json',
    'to_physical_units',
    'zoom_to_hydroatlas_level',
]
