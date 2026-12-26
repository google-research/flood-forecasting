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

"""Rounding normalizer CLI and regeneration helpers for ERA5 climate tables.

Provides:

1. Vectorized 2D (date x basin) computation of all 18 Caravan climate
   signatures delegating directly to
   :func:`openhydronet.multimet.utils.climate.compute_caravan_climate_metrics_2d`.
2. Library helpers to update Caravan subdataset CSV/Parquet tables and
   normalize JSONL continental HydroATLAS Level 12 tables.
3. A CLI entrypoint that normalizes floating-point rounding across existing
   continental JSONL tables and Caravan subdataset CSV/Parquet tables.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Final

import fsspec
import numpy as np
import pandas as pd

from openhydronet.multimet.static_extractor.climate import (
    CARAVAN_CLIMATE_STORED_KEYS,
    _get_climate_value,
    _is_finite_scalar,
)
from openhydronet.multimet.static_extractor.config import (
    CARAVAN_CLIMATE_ALIASES,
    CONTINENT_MAP,
)
from openhydronet.multimet.static_extractor.config import (
    CARAVAN_CLIMATE_COLUMNS as CARAVAN_CLIMATE_KEYS,
)
from openhydronet.multimet.utils.climate import (
    compute_caravan_climate_metrics_2d,
    normalize_era5_pet_sign,
)
from openhydronet.multimet.utils.gcs import is_gcs_path, validate_gcs_uri
from openhydronet.utils.file_paths import atomic_write_path

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)

HYDROATLAS_CONTINENTS: Final[tuple[str, ...]] = tuple(
    sorted(CONTINENT_MAP.values())
)

CARAVAN_PUBLIC_COLLECTIONS: Final[tuple[str, ...]] = (
    'caravan-extensions',
    'caravan-original',
)


_MOISTURE_INDEX_KEYS: Final[frozenset[str]] = frozenset(
    {'moisture_index', 'moisture_index_FAO_PM', 'moisture_index_ERA5_LAND'}
)
_SEASONALITY_KEYS: Final[frozenset[str]] = frozenset(
    {'seasonality', 'seasonality_FAO_PM', 'seasonality_ERA5_LAND'}
)


def _clamp_knoben_metric(key: str, value: float) -> float:
    """Clamp Knoben moisture_index* to [-1, 1] and seasonality* to [0, 2]."""
    if key in _MOISTURE_INDEX_KEYS:
        return min(max(value, -1.0), 1.0)
    if key in _SEASONALITY_KEYS:
        return min(max(value, 0.0), 2.0)
    return value


def compute_climate_metrics_2d(  # noqa: PLR0913 - vectorized table API
    dates: pd.DatetimeIndex,
    prcp: np.ndarray,
    t2m_c: np.ndarray,
    pev_native: np.ndarray,
    pet_fao: np.ndarray,
    *,
    baseline_years: tuple[int, int] = (1981, 2020),
    round_decimals: int = 4,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute all 18 Caravan climate metrics vectorized across N basins.

    Delegates the meteorological calculations to
    :func:`openhydronet.multimet.utils.climate.compute_caravan_climate_metrics_2d`
    and returns ``(metrics_2d_dict, valid_basin_mask)``.
    """
    metrics = compute_caravan_climate_metrics_2d(
        dates,
        prcp,
        t2m_c,
        pet_era5=normalize_era5_pet_sign(pev_native),
        pet_fao=pet_fao,
        baseline_years=baseline_years,
        round_decimals=round_decimals,
    )
    mask_yr = (dates.year >= baseline_years[0]) & (
        dates.year <= baseline_years[1]
    )
    if not np.any(mask_yr):
        valid_basin = np.zeros(prcp.shape[1], dtype=bool)
    else:
        valid_basin = (
            np.any(np.isfinite(prcp[mask_yr]), axis=0)
            & np.any(np.isfinite(t2m_c[mask_yr]), axis=0)
            & (
                np.any(np.isfinite(pev_native[mask_yr]), axis=0)
                | np.any(np.isfinite(pet_fao[mask_yr]), axis=0)
            )
        )
    return metrics, valid_basin


def round_jsonl_climate_records(
    lines: Sequence[str],
    round_decimals: int = 4,
) -> list[str]:
    """Normalize JSONL climate table records to uniform decimal precision.

    Preserves 14-key canonical continental records without synthesizing
    contradictory ``*_FAO_PM: null`` fields, while resolving aliases via
    ``CARAVAN_CLIMATE_ALIASES`` whenever alias keys are present.
    """
    out_lines: list[str] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        rec = json.loads(stripped)
        norm_rec: dict[str, Any] = {}
        if 'gauge_id' in rec:
            norm_rec['gauge_id'] = str(rec['gauge_id'])
        if 'HYBAS_ID' in rec:
            norm_rec['HYBAS_ID'] = int(rec['HYBAS_ID'])
        if not norm_rec:
            raise KeyError(
                "JSONL record must contain 'gauge_id' or 'HYBAS_ID'."
            )

        output_keys = (
            CARAVAN_CLIMATE_KEYS
            if any(alias in rec for alias in CARAVAN_CLIMATE_ALIASES)
            else CARAVAN_CLIMATE_STORED_KEYS
        )
        for key in output_keys:
            resolved = _get_climate_value(rec, key)
            norm_rec[key] = (
                None
                if not np.isfinite(resolved)
                else round(
                    _clamp_knoben_metric(key, float(resolved)), round_decimals
                )
            )
        out_lines.append(json.dumps(norm_rec))
    return out_lines


def _safe_round_metric(val: object, round_decimals: int) -> float:
    """Round finite numeric values to ``round_decimals``, else return NaN."""
    if not _is_finite_scalar(val):
        return float('nan')
    return round(float(val), round_decimals)


def update_subdataset_climate_tables(
    caravan_csv_df: pd.DataFrame,
    parquet_df: pd.DataFrame,
    climate_by_basin: Mapping[str, Mapping[str, float | None]],
    round_decimals: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Update Caravan CSV and Parquet attribute DataFrames in place."""
    updated_csv = caravan_csv_df.copy()
    updated_pq = parquet_df.copy()

    for df in (updated_csv, updated_pq):
        ids = (
            [str(g) for g in df['gauge_id'].to_numpy()]
            if 'gauge_id' in df.columns
            else [str(g) for g in df.index.to_numpy()]
        )
        for key in CARAVAN_CLIMATE_KEYS:
            df[key] = [
                (
                    _safe_round_metric(
                        _get_climate_value(climate_by_basin[gid], key),
                        round_decimals,
                    )
                    if gid in climate_by_basin
                    else float('nan')
                )
                for gid in ids
            ]
    return updated_csv, updated_pq


def _normalize_continent_tables(
    era5_climate_uri: str, round_decimals: int
) -> None:
    """Round floating-point climate values in continental JSONL tables."""
    era5_is_gcs = is_gcs_path(era5_climate_uri)
    if era5_is_gcs:
        era5_climate_uri = validate_gcs_uri(era5_climate_uri)
    era5_fs, era5_root = fsspec.core.url_to_fs(era5_climate_uri)
    base_fs = era5_root.rstrip('/')
    base_uri = era5_climate_uri.rstrip('/')
    for cont in HYDROATLAS_CONTINENTS:
        fs_path = f'{base_fs}/{cont}_climate_indices.txt'
        if not era5_fs.exists(fs_path):
            continue
        with era5_fs.open(fs_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        norm_lines = round_jsonl_climate_records(
            lines, round_decimals=round_decimals
        )
        payload = '\n'.join(norm_lines) + '\n'
        if era5_is_gcs:
            with era5_fs.open(fs_path, 'w', encoding='utf-8') as f:
                f.write(payload)
        else:
            with atomic_write_path(fs_path) as tmp_path:
                tmp_path.write_text(payload, encoding='utf-8')
        logger.info(
            'Normalized %d records in %s/%s_climate_indices.txt to %d '
            'decimals.',
            len(norm_lines),
            base_uri,
            cont,
            round_decimals,
        )


def _normalize_caravan_tables(
    caravan_root_uri: str,
    collections: Sequence[str],
    round_decimals: int,
) -> None:
    """Round climate columns in Caravan subdataset CSV and Parquet tables."""
    caravan_is_gcs = is_gcs_path(caravan_root_uri)
    if caravan_is_gcs:
        caravan_root_uri = validate_gcs_uri(caravan_root_uri)
    caravan_fs, caravan_root = fsspec.core.url_to_fs(caravan_root_uri)
    base_fs = caravan_root.rstrip('/')
    for coll in collections:
        attr_root_path = f'{base_fs}/{coll}/attributes'
        if not caravan_fs.exists(attr_root_path):
            continue
        for sub_dir in sorted(caravan_fs.ls(attr_root_path, detail=False)):
            sub = (
                PurePosixPath(sub_dir.rstrip('/')).name
                if caravan_is_gcs
                else Path(sub_dir).name
            )
            csv_fs_path = f'{sub_dir.rstrip("/")}/attributes_caravan_{sub}.csv'
            pq_fs_path = f'{sub_dir.rstrip("/")}/attributes_{sub}.parquet'
            if not caravan_fs.exists(csv_fs_path) or not caravan_fs.exists(
                pq_fs_path
            ):
                continue
            csv_uri = f'gs://{csv_fs_path}' if caravan_is_gcs else csv_fs_path
            pq_uri = f'gs://{pq_fs_path}' if caravan_is_gcs else pq_fs_path
            df_csv = pd.read_csv(csv_uri, dtype={'gauge_id': str})
            df_pq = pd.read_parquet(pq_uri)
            for key in CARAVAN_CLIMATE_KEYS:
                if key in df_csv.columns:
                    df_csv[key] = df_csv[key].round(round_decimals)
                if key in df_pq.columns:
                    df_pq[key] = df_pq[key].round(round_decimals)
            if caravan_is_gcs:
                df_csv.to_csv(csv_uri, index=False)
                df_pq.to_parquet(pq_uri)
            else:
                with atomic_write_path(csv_uri, suffix='.csv') as tmp_csv:
                    df_csv.to_csv(tmp_csv, index=False)
                with atomic_write_path(pq_uri, suffix='.parquet') as tmp_pq:
                    df_pq.to_parquet(tmp_pq)
            logger.info(
                'Normalized %s/%s climate columns to %d decimals.',
                coll,
                sub,
                round_decimals,
            )


def normalize_gcs_tables_rounding(
    *,
    era5_climate_uri: str,
    caravan_root_uri: str,
    round_decimals: int = 4,
    skip_continents: bool = False,
    collections: Sequence[str] = CARAVAN_PUBLIC_COLLECTIONS,
) -> None:
    """Normalize decimal rounding across continental JSONL and Caravan tables.

    Supports both local filesystem paths and ``gs://`` URIs; both URIs must be
    supplied explicitly by the caller.
    """
    if not era5_climate_uri or not str(era5_climate_uri).strip():
        raise ValueError('era5_climate_uri must be explicitly provided.')
    if not caravan_root_uri or not str(caravan_root_uri).strip():
        raise ValueError('caravan_root_uri must be explicitly provided.')

    if not skip_continents:
        _normalize_continent_tables(era5_climate_uri, round_decimals)
    _normalize_caravan_tables(caravan_root_uri, collections, round_decimals)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ERA5 static climate table rounding normalizer CLI."""
    parser = argparse.ArgumentParser(
        description=(
            'Normalize floating-point rounding across existing HydroATLAS '
            'Level 12 continental JSONL climate tables and Caravan subdataset '
            'CSV/Parquet attribute tables.'
        )
    )
    parser.add_argument(
        '--era5-climate-uri',
        required=True,
        help=(
            'Explicit local directory or gs:// URI for continental HydroATLAS '
            'climate tables.'
        ),
    )
    parser.add_argument(
        '--caravan-root-uri',
        required=True,
        help=(
            'Explicit local directory or gs:// root URI for Caravan '
            'collections.'
        ),
    )
    parser.add_argument(
        '--round-decimals',
        type=int,
        default=4,
        help='Number of decimal places for float climate metrics.',
    )
    parser.add_argument(
        '--skip-continents',
        action='store_true',
        help='Skip normalizing the 9 continental JSONL tables.',
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s'
    )
    normalize_gcs_tables_rounding(
        era5_climate_uri=args.era5_climate_uri,
        caravan_root_uri=args.caravan_root_uri,
        round_decimals=args.round_decimals,
        skip_continents=args.skip_continents,
    )


if __name__ == '__main__':
    main()
