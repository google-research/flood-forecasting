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

"""Attribute registry for Caravan / HydroATLAS static catchment attributes.

The registry is the single source of truth for attribute metadata (display
name, HydroATLAS category, units, unit scale factor, provenance, and
aggregation rule). Unknown keys are never guessed:
:func:`get_attribute_definition` returns ``None`` and
:func:`to_physical_units` passes values through unchanged.
"""

from __future__ import annotations

import csv
import dataclasses
import math
import warnings
from collections.abc import Iterable, Mapping
from importlib import resources
from types import MappingProxyType
from typing import Final, TypeGuard

import numpy as np
import pandas as pd

from openhydronet.multimet.static_extractor.config import (
    CARAVAN_CLIMATE_ALIASES,
    CARAVAN_CLIMATE_COLUMNS,
    MAJORITY_PROPERTIES,
    POUR_POINT_PROPERTIES,
)

SOURCE_HYDROATLAS: Final[str] = 'hydroatlas'
SOURCE_ERA5_CLIMATE: Final[str] = 'era5_climate'
SOURCE_DERIVED: Final[str] = 'derived'

AGGREGATION_AREA_WEIGHTED_MEAN: Final[str] = 'area_weighted_mean'
AGGREGATION_MAJORITY: Final[str] = 'majority'
AGGREGATION_POUR_POINT_SUM: Final[str] = 'pour_point_sum'
AGGREGATION_IDENTITY: Final[str] = 'identity'

ATTRIBUTE_CATEGORIES: Final[tuple[str, ...]] = (
    'Topography', 'Climate', 'Soils', 'Land Cover', 'Hydrology', 'Anthropogenic'
)  # fmt: skip

_MONTH_NAMES: Final[tuple[str, ...]] = (
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
)  # fmt: skip

_MONTHLY_FAMILIES: Final[
    tuple[tuple[str, str, str, tuple[str, str, float], str], ...]
] = (
    ('tmp_dc_', 'Air Temperature', 'Climate', ('°C * 10', '°C', 0.1),
     'Spatial mean monthly air temperature (HydroATLAS)'),
    ('pre_mm_', 'Precipitation', 'Climate', ('mm', 'mm', 1.0),
     'Spatial mean monthly precipitation (HydroATLAS)'),
    ('pet_mm_', 'Potential Evapotranspiration', 'Climate', ('mm', 'mm', 1.0),
     'Spatial mean monthly potential evapotranspiration (HydroATLAS)'),
    ('aet_mm_', 'Actual Evapotranspiration', 'Climate', ('mm', 'mm', 1.0),
     'Spatial mean monthly actual evapotranspiration (HydroATLAS)'),
    ('cmi_ix_', 'Climate Moisture Index', 'Climate',
     ('index * 100', 'index', 0.01),
     'Monthly climate moisture index (HydroATLAS)'),
    ('snw_pc_', 'Snow Cover Extent', 'Climate', ('%', '%', 1.0),
     'Monthly snow cover extent percentage (HydroATLAS)'),
    ('swc_pc_', 'Soil Water Content', 'Soils', ('%', '%', 1.0),
     'Monthly volumetric soil water content (HydroATLAS)'),
)  # fmt: skip

_CLASS_EXTENT_FAMILIES: Final[tuple[tuple[str, str, str, int, str], ...]] = (
    ('glc_pc_', 'Land Cover', 'Land Cover', 22,
     'Global Land Cover 2000 (GLC2000)'),
    ('pnv_pc_', 'Potential Natural Vegetation', 'Land Cover', 15,
     'Potential Natural Vegetation (PNV)'),
    ('wet_pc_', 'Wetland', 'Hydrology', 9,
     'Global Lakes and Wetlands Database (GLWD)'),
)  # fmt: skip


class UnknownAttributeWarning(UserWarning):
    """Emitted when unit conversion encounters keys absent from the registry."""


@dataclasses.dataclass(frozen=True)
class AttributeDefinition:
    """Metadata describing one Caravan / HydroATLAS static attribute."""

    key: str
    name: str
    category: str
    native_unit: str
    physical_unit: str
    scale: float | None
    description: str
    source: str
    aggregation: str

    def __post_init__(self) -> None:
        """Validate attribute category and scale factor."""
        if self.category not in ATTRIBUTE_CATEGORIES:
            raise ValueError(
                f'Unknown attribute category {self.category!r} for '
                f'{self.key!r}; expected one of {ATTRIBUTE_CATEGORIES}.'
            )
        if self.scale is not None and (
            not math.isfinite(float(self.scale)) or float(self.scale) <= 0.0
        ):
            raise ValueError(
                f'scale for {self.key!r} must be a positive finite number '
                'or None.'
            )

    @property
    def is_categorical(self) -> bool:
        """Return True for class attributes aggregated by majority vote."""
        return self.aggregation == AGGREGATION_MAJORITY

    def to_dict(self) -> dict[str, object]:
        """Return the definition as a plain dictionary."""
        return dataclasses.asdict(self)


def _aggregation_for(key: str, source: str) -> str:
    if source == SOURCE_DERIVED:
        return AGGREGATION_IDENTITY
    if key in MAJORITY_PROPERTIES:
        return AGGREGATION_MAJORITY
    if key in POUR_POINT_PROPERTIES:
        return AGGREGATION_POUR_POINT_SUM
    return AGGREGATION_AREA_WEIGHTED_MEAN


def _monthly(
    prefix: str,
    name: str,
    category: str,
    units_and_scale: tuple[str, str, float],
    description: str,
) -> list[AttributeDefinition]:
    """Expand the twelve HydroATLAS monthly columns ``<prefix>s01..s12``."""
    native_unit, physical_unit, scale = units_and_scale
    return [
        AttributeDefinition(
            key=f'{prefix}s{m:02d}',
            name=f'{_MONTH_NAMES[m - 1]} {name}',
            category=category,
            native_unit=native_unit,
            physical_unit=physical_unit,
            scale=scale,
            description=f'{description} ({_MONTH_NAMES[m - 1]})',
            source=SOURCE_HYDROATLAS,
            aggregation=AGGREGATION_AREA_WEIGHTED_MEAN,
        )
        for m in range(1, 13)
    ]


def _class_extents(
    prefix: str, name: str, category: str, n_classes: int, description: str
) -> list[AttributeDefinition]:
    """Expand HydroATLAS per-class extent columns ``<prefix>s01..sNN``."""
    return [
        AttributeDefinition(
            key=f'{prefix}s{c:02d}',
            name=f'{name} Class {c} Extent',
            category=category,
            native_unit='%',
            physical_unit='%',
            scale=1.0,
            description=f'{description} class {c} spatial extent',
            source=SOURCE_HYDROATLAS,
            aggregation=AGGREGATION_AREA_WEIGHTED_MEAN,
        )
        for c in range(1, n_classes + 1)
    ]


def _load_static_definitions() -> list[AttributeDefinition]:
    """Load base definitions from bundled CSV and expand aliases/families."""
    csv_resource = resources.files(
        'openhydronet.multimet.static_extractor'
    ).joinpath('attribute_schema.csv')
    definitions: list[AttributeDefinition] = []
    by_key: dict[str, AttributeDefinition] = {}
    with csv_resource.open('r', encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            raw_scale = row['scale'].strip()
            key, source = row['key'], row['source']
            defn = AttributeDefinition(
                key=key,
                name=row['name'],
                category=row['category'],
                native_unit=row['native_unit'],
                physical_unit=row['physical_unit'] or row['native_unit'],
                scale=float(raw_scale) if raw_scale else None,
                description=row['description'],
                source=source,
                aggregation=_aggregation_for(key, source),
            )
            definitions.append(defn)
            by_key[key] = defn

    for alias_key, canonical_key in CARAVAN_CLIMATE_ALIASES.items():
        definitions.append(
            dataclasses.replace(by_key[canonical_key], key=alias_key)
        )
    for spec in _MONTHLY_FAMILIES:
        definitions.extend(_monthly(*spec))
    for spec in _CLASS_EXTENT_FAMILIES:
        definitions.extend(_class_extents(*spec))
    return definitions


def _build_registry(
    definitions: Iterable[AttributeDefinition],
) -> Mapping[str, AttributeDefinition]:
    registry: dict[str, AttributeDefinition] = {}
    for defn in definitions:
        if defn.key in registry:
            raise ValueError(
                f'Duplicate attribute definition for {defn.key!r}.'
            )
        registry[defn.key] = defn
    return MappingProxyType(registry)


ATTRIBUTE_REGISTRY: Final[Mapping[str, AttributeDefinition]] = _build_registry(
    _load_static_definitions()
)

for _climate_key in CARAVAN_CLIMATE_COLUMNS:
    if _climate_key not in ATTRIBUTE_REGISTRY:
        raise RuntimeError(
            f'Caravan climate column {_climate_key!r} is missing '
            'from ATTRIBUTE_REGISTRY.'
        )

# Read-only dictionary view kept for callers expecting mapping metadata.
ATTRIBUTE_DEFINITIONS: Final[Mapping[str, Mapping[str, object]]] = (
    MappingProxyType(
        {
            key: MappingProxyType(
                {
                    **defn.to_dict(),
                    'unit': defn.physical_unit,
                    'desc': defn.description,
                }
            )
            for key, defn in ATTRIBUTE_REGISTRY.items()
        }
    )
)


def get_attribute_definition(key: str) -> AttributeDefinition | None:
    """Return the registry entry for ``key`` or ``None`` when unknown."""
    return ATTRIBUTE_REGISTRY.get(str(key))


def unknown_attribute_keys(attrs: Mapping[str, object]) -> tuple[str, ...]:
    """Return keys of ``attrs`` with no registry entry or no known scale."""
    return tuple(
        k
        for k in attrs
        if k not in ATTRIBUTE_REGISTRY or ATTRIBUTE_REGISTRY[k].scale is None
    )


def _is_numeric_scalar(value: object) -> TypeGuard[int | float | np.number]:
    return isinstance(value, (int, float, np.number)) and not isinstance(
        value, bool
    )


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    return (
        bool(math.isnan(float(value))) if _is_numeric_scalar(value) else False
    )


def to_physical_units(
    attrs: Mapping[str, object], *, strict: bool = False
) -> dict[str, object]:
    """Convert Caravan-native attribute values to physical units."""
    unknown = unknown_attribute_keys(attrs)
    if unknown:
        if strict:
            raise KeyError(
                f'Attributes without a registered unit scale: {list(unknown)}. '
                'Add them to ATTRIBUTE_REGISTRY or call with strict=False.'
            )
        warnings.warn(
            f'{len(unknown)} attribute(s) have no registered unit scale and '
            f'were passed through unscaled: {list(unknown)}',
            UnknownAttributeWarning,
            stacklevel=2,
        )

    out: dict[str, object] = {}
    for key, value in attrs.items():
        defn = ATTRIBUTE_REGISTRY.get(key)
        if defn is None or defn.scale is None:
            out[key] = value
        elif _is_missing(value):
            out[key] = math.nan
        elif float(defn.scale) != 1.0 and _is_numeric_scalar(value):
            out[key] = float(value) * float(defn.scale)
        else:
            out[key] = value
    return out


@dataclasses.dataclass(frozen=True)
class CatchmentAttributes:
    """Core data structure representing extracted catchment attributes."""

    catchment_id: str
    attributes: Mapping[str, object]
    area_km2: float
    area_fraction_used_for_aggregation: float
    subbasin_ids: tuple[int, ...] = ()
    subbasin_weights_km2: tuple[float, ...] = ()
    min_overlap_threshold_km2: float = 0.0
    era5_source: str = ''
    baseline_years: tuple[int, int] = (1981, 2020)

    def __post_init__(self) -> None:
        """Freeze fields and validate subbasin arrays."""
        object.__setattr__(self, 'catchment_id', str(self.catchment_id))
        object.__setattr__(self, 'subbasin_ids', tuple(self.subbasin_ids))
        object.__setattr__(
            self, 'subbasin_weights_km2', tuple(self.subbasin_weights_km2)
        )
        object.__setattr__(
            self, 'attributes', MappingProxyType(dict(self.attributes))
        )
        object.__setattr__(self, 'baseline_years', tuple(self.baseline_years))
        if len(self.subbasin_ids) != len(self.subbasin_weights_km2):
            raise ValueError(
                'subbasin_ids and subbasin_weights_km2 must have the same '
                'length'
            )

    def __reduce__(
        self,
    ) -> tuple[type[CatchmentAttributes], tuple[object, ...]]:
        """Support pickle serialization across multiprocessing workers."""
        args = tuple(
            dict(self.attributes)
            if f.name == 'attributes'
            else getattr(self, f.name)
            for f in dataclasses.fields(self)
        )
        return (self.__class__, args)

    def with_attributes(
        self, updates: Mapping[str, object]
    ) -> CatchmentAttributes:
        """Return a new CatchmentAttributes with updated attribute entries."""
        return dataclasses.replace(
            self, attributes={**self.attributes, **updates}
        )

    @property
    def n_subbasins(self) -> int:
        """Return the number of intersecting HydroATLAS sub-basins."""
        return len(self.subbasin_ids)

    def physical_units(self, *, strict: bool = False) -> dict[str, object]:
        """Convert attribute values to physical units via the registry."""
        return to_physical_units(self.attributes, strict=strict)

    def to_dict(self) -> dict[str, object]:
        """Serialize catchment attributes and metadata to a plain dict."""
        return {
            'catchment_id': self.catchment_id,
            'attributes': dict(self.attributes),
            'area_km2': self.area_km2,
            'area_fraction_used_for_aggregation': (
                self.area_fraction_used_for_aggregation
            ),
            'subbasin_ids': list(self.subbasin_ids),
            'subbasin_weights_km2': list(self.subbasin_weights_km2),
            'min_overlap_threshold_km2': self.min_overlap_threshold_km2,
            'era5_source': self.era5_source,
            'baseline_years': list(self.baseline_years),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> CatchmentAttributes:
        """Construct CatchmentAttributes from dict without mutating input."""
        copied: dict[str, object] = dict(d)
        raw_attrs = copied.get('attributes')
        if isinstance(raw_attrs, Mapping):
            copied['attributes'] = {
                k: (float('nan') if v is None else v)
                for k, v in raw_attrs.items()
            }
        missing = [
            f.name
            for f in dataclasses.fields(cls)
            if f.name not in copied
            and f.default == dataclasses.MISSING
            and f.default_factory == dataclasses.MISSING
        ]
        if missing:
            raise ValueError(f'Missing required fields: {missing}')
        return cls(**copied)  # type: ignore[arg-type]

    def to_series(self) -> pd.Series:
        """Convert attributes to a pandas Series named after catchment_id."""
        series = pd.Series(self.attributes)
        series.name = self.catchment_id
        return series


__all__ = [
    'AGGREGATION_AREA_WEIGHTED_MEAN', 'AGGREGATION_IDENTITY',
    'AGGREGATION_MAJORITY', 'AGGREGATION_POUR_POINT_SUM',
    'ATTRIBUTE_CATEGORIES', 'ATTRIBUTE_DEFINITIONS', 'ATTRIBUTE_REGISTRY',
    'SOURCE_DERIVED', 'SOURCE_ERA5_CLIMATE', 'SOURCE_HYDROATLAS',
    'AttributeDefinition', 'CatchmentAttributes', 'UnknownAttributeWarning',
    'get_attribute_definition', 'to_physical_units', 'unknown_attribute_keys',
]  # fmt: skip
