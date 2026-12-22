# Copyright 2025 Google LLC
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

import itertools

import more_itertools


# Canonical aliases for MultiMet products and compound local product prefixes
# whose directory names contain underscores (single-token local product keys
# such as 'daymet' -> 'DAYMET' are upper-cased by canonical_product_name).
PRODUCT_ALIASES: dict[str, str] = {
    'aifs': 'AIFS',
    'chirps': 'CHIRPS',
    'chirpsgefs': 'CHIRPS_GEFS',
    'cpc': 'CPC',
    'ecmwfaifs': 'AIFS',
    'era5land': 'ERA5_LAND',
    'era5landfc': 'ERA5_LAND_FC',
    'gefsreforecast': 'GEFS_REFORECAST',
    'graphcast': 'GRAPHCAST',
    'hres': 'HRES',
    'imerg': 'IMERG',
    'localgauges': 'LOCAL_GAUGES',
}


def normalize_product_key(product: str) -> str:
    """Normalizes a product key by lowercasing and stripping separators."""
    return product.lower().replace('_', '').replace('-', '')


def canonical_product_name(product: str) -> str:
    """Returns the canonical uppercase product name for a given product key."""
    return PRODUCT_ALIASES.get(normalize_product_key(product), product.upper())


def product_name_from_feature(feature: str) -> str:
    """Extracts the canonical product name from a '<product>_<band>' string.

    Matches candidate prefix tokens from longest to shortest against
    PRODUCT_ALIASES so compound names like 'chirps_gefs_precip' or
    'era5_land_temp' resolve to 'CHIRPS_GEFS' and 'ERA5_LAND' without
    causing false substring collisions across token boundaries.
    """
    tokens = feature.split('_')
    for k in range(len(tokens) - 1, 0, -1):
        candidate = normalize_product_key('_'.join(tokens[:k]))
        if candidate in PRODUCT_ALIASES:
            return PRODUCT_ALIASES[candidate]
    return tokens[0].upper()


def flatten_feature_list(
    data: list[str] | list[list[str]] | dict[str, list[str]],
) -> list[str]:
    if not data:
        return []
    if isinstance(data, dict):
        return list(itertools.chain.from_iterable(data.values()))
    if isinstance(data, list) and isinstance(data[0], list):
        return list(itertools.chain.from_iterable(data))
    return list(data)


def group_features_list(
    features: list[str] | list[list[str]] | dict[str, list[str]],
) -> dict[str, list[str]]:
    """
    Groups list of features according to the prefix of each feature.
    For lists, assumes the prefix is written with an underscore for the first feature name.
    """
    # TODO (future) :: Simplify types to only dict.
    # TODO (future) :: Simplify impl and make it more resilient (check all values etc)
    if not features:
        return {}
    if isinstance(features, dict):
        return {key: _unique(value) for key, value in features.items()}
    if isinstance(features, list) and isinstance(features[0], list):
        return {_prefix(sublist[0]): _unique(sublist) for sublist in features}
    if isinstance(features, list) and all(isinstance(e, str) for e in features):
        result = {}
        for feature in features:
            result.setdefault(_prefix(feature), []).append(feature)
        for feature, items in result.items():
            result[feature] = _unique(items)
        return result
    raise ValueError(f'Unsupported type {features}')


def feature_group_prefix(feature: str) -> str:
    """Return the normalized product group prefix for a feature name."""
    if '_' not in feature:
        return feature
    tokens = feature.split('_')
    for k in range(len(tokens) - 1, 0, -1):
        candidate = normalize_product_key('_'.join(tokens[:k]))
        if candidate in PRODUCT_ALIASES:
            return PRODUCT_ALIASES[candidate].lower()
    return feature.partition('_')[0]


_prefix = feature_group_prefix


def _unique(features: list[str]) -> list[str]:
    return list(more_itertools.unique_everseen(features))
