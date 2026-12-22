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

"""Shared utilities for MultiMet time-series extractors and CLI runners."""

from __future__ import annotations

import argparse
import logging
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd

from openhydronet.multimet.timeseries_extractors.config import (
    DYNAMICAL_PRODUCTS,
    Product,
)
from openhydronet.multimet.utils.spatial import slice_coordinates_by_bounds
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if TYPE_CHECKING:
    import datetime
    from collections.abc import Sequence

    import geopandas as gpd

logger = logging.getLogger(__name__)

DEFAULT_PUBLIC_PRODUCTS: tuple[str, ...] = ('CPC', 'IMERG', 'HRES')
DEFAULT_BBOX_BUFFER_DEGREES: Final[float] = 0.5

_COORD_MATCH_ATOL = 1e-4
_FULL_CIRCLE_DEG = 360.0
_PRIVATE_DIR_MODE = 0o700
_GROUP_OTHER_MASK = 0o077


def positive_int(value: str) -> int:
    """Parse a strictly positive integer CLI argument."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'invalid positive integer value: {value!r}'
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            f'expected a positive integer (> 0), got {parsed}.'
        )
    return parsed


def normalize_utc_date(
    value: str | datetime.date | pd.Timestamp,
) -> pd.Timestamp:
    """Normalize a date-like value to a timezone-naive UTC midnight Timestamp.

    Timezone-aware inputs are converted to UTC before stripping timezone info;
    timezone-naive inputs are assumed to be UTC and floored to midnight.
    """
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts.floor('D')


def ensure_private_cache_dir(path: str | Path) -> Path:
    """Create or validate a private owner-only cache directory (mode ``0o700``).

    Refuses symlinks, non-directories, directories owned by another user, or
    directories whose permissions cannot be restricted to ``0o700`` on POSIX.
    """
    cache_path = Path(path)
    cache_path.mkdir(mode=_PRIVATE_DIR_MODE, parents=True, exist_ok=True)

    st = cache_path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(
            f'Refusing to use non-directory or symlink cache path: {cache_path}'
        )

    if hasattr(os, 'getuid'):
        uid = os.getuid()
        if st.st_uid != uid:
            raise PermissionError(
                f'Cache directory {cache_path} is owned by uid {st.st_uid}, '
                f'expected current uid {uid}.'
            )
        if stat.S_IMODE(st.st_mode) & _GROUP_OTHER_MASK:
            cache_path.chmod(_PRIVATE_DIR_MODE)
            st = cache_path.lstat()
            if stat.S_IMODE(st.st_mode) & _GROUP_OTHER_MASK:
                raise PermissionError(
                    f'Failed to tighten permissions on cache directory '
                    f'{cache_path} (mode={oct(stat.S_IMODE(st.st_mode))}).'
                )

    return cache_path


def _coords_match(
    lats_a: np.ndarray,
    lons_a: np.ndarray,
    lats_b: np.ndarray,
    lons_b: np.ndarray,
) -> bool:
    """Return True if two 1D lat/lon grid definitions match within tolerance."""
    if len(lats_a) != len(lats_b) or len(lons_a) != len(lons_b):
        return False
    if not np.allclose(lats_a, lats_b, atol=_COORD_MATCH_ATOL):
        return False
    lon_diff = np.abs((lons_a % _FULL_CIRCLE_DEG) - (lons_b % _FULL_CIRCLE_DEG))
    circ_diff = np.minimum(lon_diff, _FULL_CIRCLE_DEG - lon_diff)
    return bool(np.all(circ_diff <= _COORD_MATCH_ATOL))


def _has_missing_geometries(basins_gdf: gpd.GeoDataFrame) -> bool:
    """Return True if ``basins_gdf`` lacks valid geometries for rebuilding."""
    if 'geometry' not in basins_gdf.columns or len(basins_gdf) == 0:
        return True
    geoms = basins_gdf.geometry
    return bool(geoms.isna().any() or any(g is None for g in geoms))


def align_or_build_weights(  # noqa: PLR0913 - explicit alignment & build options
    basins_gdf: gpd.GeoDataFrame,
    sub_lats: np.ndarray,
    sub_lons: np.ndarray,
    weights_matrix: ZonalWeightMatrix | None = None,
    *,
    strict_weights: bool = False,
    default_res: float | None = None,
    num_workers: int = 1,
) -> ZonalWeightMatrix:
    """Align a precomputed ``ZonalWeightMatrix`` to ``(sub_lats, sub_lons)``.

    If ``weights_matrix`` is provided and already matches ``(sub_lats,
    sub_lons)``, it is returned directly; otherwise it is cropped via
    ``crop_to_coords``. If cropping fails and either ``strict_weights=True`` or
    ``basins_gdf`` contains placeholder/missing geometries, a ``ValueError`` is
    raised instead of silently rebuilding invalid weights.
    """
    sub_lats_arr = np.asarray(sub_lats, dtype=np.float64)
    sub_lons_arr = np.asarray(sub_lons, dtype=np.float64)

    if weights_matrix is not None:
        expected_ids = [str(b) for b in basins_gdf.index]
        actual_ids = [str(b) for b in weights_matrix.basin_ids]
        if actual_ids != expected_ids:
            msg = (
                'Precomputed ZonalWeightMatrix basin_ids do not match '
                f'basins_gdf.index (expected {len(expected_ids)} basins, '
                f'got {len(actual_ids)}).'
            )
            if strict_weights or _has_missing_geometries(basins_gdf):
                raise ValueError(msg)
            logger.warning(
                '%s Rebuilding weights from catchment geometries.', msg
            )
        else:
            if weights_matrix.grid_shape == (
                len(sub_lats_arr),
                len(sub_lons_arr),
            ) and _coords_match(
                weights_matrix.lats,
                weights_matrix.lons,
                sub_lats_arr,
                sub_lons_arr,
            ):
                return weights_matrix
            try:
                return weights_matrix.crop_to_coords(sub_lats_arr, sub_lons_arr)
            except ValueError as exc:
                if strict_weights or _has_missing_geometries(basins_gdf):
                    raise ValueError(
                        'Precomputed ZonalWeightMatrix cannot be aligned to '
                        f'target grid shape '
                        f'{(len(sub_lats_arr), len(sub_lons_arr))}: {exc}'
                    ) from exc
                logger.warning(
                    'Precomputed ZonalWeightMatrix does not match grid (%s); '
                    'rebuilding weights from catchment geometries.',
                    exc,
                )

    return ZonalWeightMatrix.from_geodataframe(
        basins_gdf,
        sub_lats_arr,
        sub_lons_arr,
        cell_res_lat=default_res,
        cell_res_lon=default_res,
        num_workers=num_workers,
    )


def weights_match_extractor(  # noqa: PLR0913 - explicit grid/buffer options
    weights_matrix: ZonalWeightMatrix,
    basins_gdf: gpd.GeoDataFrame,
    full_lats: np.ndarray,
    full_lons: np.ndarray,
    *,
    use_bounding_box: bool = True,
    buffer_degrees: float = DEFAULT_BBOX_BUFFER_DEGREES,
) -> bool:
    """Return True if ``weights_matrix`` matches basins and extractor grid.

    Verifies exact ordered ``basin_ids`` equality and that
    ``weights_matrix.grid_shape`` (and coordinates) matches either the full
    grid or, when ``use_bounding_box=True``, the bounding-box cropped grid
    (checking both ``buffer_degrees`` and ``0.0``).
    """
    expected_ids = [str(b) for b in basins_gdf.index]
    if [str(b) for b in weights_matrix.basin_ids] != expected_ids:
        return False

    full_lats_arr = np.asarray(full_lats, dtype=np.float64)
    full_lons_arr = np.asarray(full_lons, dtype=np.float64)
    if weights_matrix.grid_shape == (
        len(full_lats_arr),
        len(full_lons_arr),
    ) and _coords_match(
        weights_matrix.lats,
        weights_matrix.lons,
        full_lats_arr,
        full_lons_arr,
    ):
        return True

    if use_bounding_box and not _has_missing_geometries(basins_gdf):
        buffers = (
            (buffer_degrees, 0.0)
            if buffer_degrees != 0.0
            else (buffer_degrees,)
        )
        for buf in buffers:
            sub_lats, sub_lons, _, _ = slice_coordinates_by_bounds(
                full_lats_arr,
                full_lons_arr,
                basins_gdf,
                buffer_degrees=buf,
            )
            if weights_matrix.grid_shape == (
                len(sub_lats),
                len(sub_lons),
            ) and _coords_match(
                weights_matrix.lats,
                weights_matrix.lons,
                np.asarray(sub_lats, dtype=np.float64),
                np.asarray(sub_lons, dtype=np.float64),
            ):
                return True

    return False


def _looks_like_zarr_archive(path: str | None) -> bool:
    """Return True if ``path`` looks like a GCS URI or ``.zarr`` store."""
    if not path or not str(path).strip():
        return False
    cleaned = str(path).strip()
    return cleaned.startswith(('gs://', 'gcs://')) or cleaned.rstrip(
        '/\\'
    ).endswith('.zarr')


_SOURCE_MODE_TABLES: dict[Product, dict[str, str]] = {
    Product.ERA5_LAND: {
        'archive': 'archive',
        'gridded_archive': 'archive',
        'zarr': 'archive',
        'zarr_archive': 'archive',
        'auto': 'archive',
        'default': 'archive',
    },
    Product.CPC: {
        'archive': 'archive',
        'gridded_archive': 'archive',
        'zarr': 'archive',
        'zarr_archive': 'archive',
        'psl': 'psl',
        'public': 'psl',
        'netcdf': 'psl',
        'upstream': 'psl',
        'binary': 'binary',
        'local': 'binary',
    },
    Product.IMERG: {
        'archive': 'archive',
        'gridded_archive': 'archive',
        'zarr': 'archive',
        'zarr_archive': 'archive',
        'gesdisc': 'gesdisc',
        'public': 'gesdisc',
        'nasa': 'gesdisc',
        'upstream': 'gesdisc',
        'h5': 'h5',
        'local': 'h5',
    },
    Product.HRES: {
        'archive': 'archive',
        'gridded_archive': 'archive',
        'zarr_archive': 'archive',
        'wb2': 'wb2',
        'public': 'public',
        'gcs': 'wb2',
        'upstream': 'public',
        'open_data': 'open_data',
        'ecmwf_open_data': 'open_data',
        'realtime': 'open_data',
        'ecmwf': 'open_data',
        'local': 'zarr',
        'zarr': 'zarr',
    },
}

_DYNAMICAL_SOURCE_MAP: dict[str, str] = {
    'dynamical': 'dynamical',
    'public': 'dynamical',
    'upstream': 'dynamical',
    'realtime': 'dynamical',
    'auto': 'dynamical',
    'default': 'dynamical',
    'archive': 'archive',
    'gridded_archive': 'archive',
    'zarr': 'archive',
    'zarr_archive': 'archive',
    'local': 'archive',
}


def normalize_source_mode(
    product: Product,
    source: str,
    *,
    archive_store: str | None = None,
    data_dir: str | None = None,
) -> str:
    """Resolve and validate a source mode string for ``product``.

    Always raises ``ValueError`` for unknown or unsupported source strings.
    """
    source_norm = source.lower().strip()
    if not source_norm:
        raise ValueError(
            f'Empty source mode is not valid for product {product.value}.'
        )

    effective_uri = archive_store or data_dir

    if product.value in DYNAMICAL_PRODUCTS:
        if source_norm in _DYNAMICAL_SOURCE_MAP:
            return _DYNAMICAL_SOURCE_MAP[source_norm]
        valid = sorted(_DYNAMICAL_SOURCE_MAP)
        raise ValueError(
            f'Invalid source {source!r} for {product.value}; '
            f'expected one of {valid}.'
        )

    if source_norm in {'auto', 'default'}:
        if product == Product.CPC:
            return (
                'archive' if _looks_like_zarr_archive(effective_uri) else 'psl'
            )
        if product == Product.IMERG:
            return (
                'archive'
                if _looks_like_zarr_archive(effective_uri)
                else 'gesdisc'
            )
        if product == Product.HRES:
            return (
                'archive'
                if _looks_like_zarr_archive(effective_uri)
                else 'open_data'
            )

    table = _SOURCE_MODE_TABLES.get(product, {})
    if source_norm in table:
        return table[source_norm]

    valid = sorted({*table, 'auto', 'default'})
    raise ValueError(
        f'Invalid source {source!r} for {product.value}; '
        f'expected one of {valid}.'
    )


def parse_product_uri_pairs(
    pairs: Sequence[str] | None,
    *,
    flag_name: str = '--archive-store',
) -> dict[str, str]:
    """Parse repeatable ``PRODUCT=URI`` CLI arguments into an uppercase dict."""
    out: dict[str, str] = {}
    if not pairs:
        return out
    for item in pairs:
        if '=' not in item:
            raise ValueError(
                f'Invalid {flag_name} entry {item!r}; expected format '
                'PRODUCT=URI (e.g. CPC=gs://.../daily_surface.zarr).'
            )
        key, uri = item.split('=', 1)
        key = key.strip().upper()
        uri = uri.strip()
        if not key or not uri:
            raise ValueError(
                f'Invalid {flag_name} entry {item!r}; both PRODUCT and URI '
                'must be non-empty.'
            )
        out[key] = uri
    return out


def add_common_extraction_args(
    parser: argparse.ArgumentParser,
    *,
    include_dask: bool = False,
) -> None:
    """Register standardized CLI arguments for MultiMet extraction runners."""
    parser.add_argument(
        '--basins-path',
        '--basins_path',
        dest='basins_path',
        nargs='+',
        required=True,
        help=(
            'Path(s) to GeoJSON or Shapefile catchment boundaries. Accepts '
            'one or more files, glob patterns, directories, or comma-separated '
            'strings.'
        ),
    )
    parser.add_argument(
        '--output-dir',
        '--output_dir',
        dest='output_dir',
        type=str,
        required=True,
        help='Directory or GCS URI to save extracted consolidated Zarr stores.',
    )
    parser.add_argument(
        '--start-date',
        '--start_date',
        dest='start_date',
        type=str,
        required=True,
        help='Inclusive start date (YYYY-MM-DD).',
    )
    parser.add_argument(
        '--end-date',
        '--end_date',
        dest='end_date',
        type=str,
        required=True,
        help='Inclusive end date (YYYY-MM-DD).',
    )
    parser.add_argument(
        '--products',
        type=str,
        default=','.join(DEFAULT_PUBLIC_PRODUCTS),
        help='Comma-separated list of products to extract.',
    )
    parser.add_argument(
        '--source',
        type=str,
        default='public',
        help=(
            "Source mode: 'public'/'upstream', 'archive' (gridded Zarr via "
            "--archive-store), 'open_data', 'wb2', or 'local'."
        ),
    )
    parser.add_argument(
        '--archive-store',
        '--archive_store',
        dest='archive_stores',
        action='append',
        default=None,
        metavar='PRODUCT=URI',
        help=(
            'Explicit gridded archive Zarr store URI for a product '
            '(repeatable), e.g. --archive-store CPC=gs://.../daily.zarr.'
        ),
    )
    parser.add_argument(
        '--data-dir',
        '--data_dir',
        dest='data_dir',
        type=str,
        default=None,
        help=(
            'Optional local data directory, single-product archive URI, or '
            'comma-separated PRODUCT=PATH pairs for multiple products '
            '(e.g. CPC=/data/cpc,IMERG=/data/imerg).'
        ),
    )
    parser.add_argument(
        '--id-column',
        '--id_column',
        dest='id_column',
        type=str,
        default=None,
        help='Column name for basin ID in the catchment geometry file.',
    )
    parser.add_argument(
        '--weights-cache',
        '--weights_cache',
        dest='weights_cache',
        type=str,
        default=None,
        help='Path to precomputed/cached .npz weights archive or directory.',
    )
    parser.add_argument(
        '--gcp-project',
        '--gcp_project',
        '--project',
        dest='gcp_project',
        type=str,
        default=None,
        help='Optional Google Cloud project ID for GCS quota/billing.',
    )
    parser.add_argument(
        '--earthdata-username',
        '--earthdata_username',
        dest='earthdata_username',
        type=str,
        default=None,
        help=(
            'NASA Earthdata Login username. Supply secrets via EARTHDATA_TOKEN '
            'or EARTHDATA_PASSWORD environment variables or ~/.netrc.'
        ),
    )
    parser.add_argument(
        '--netrc-path',
        '--netrc_path',
        dest='netrc_path',
        type=str,
        default=None,
        help='Custom path to .netrc file for NASA Earthdata credentials.',
    )
    parser.add_argument(
        '--include-ensemble-members',
        '--include_ensemble_members',
        dest='include_ensemble_members',
        action='store_true',
        default=False,
        help=(
            'Include 4D per-member variables alongside 3D ensemble summary '
            'statistics for ensemble forecast products.'
        ),
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        default=False,
        help='Overwrite existing Zarr store or existing basins.',
    )
    parser.add_argument(
        '--append',
        action='store_true',
        default=False,
        help='Append to an existing Zarr store (new dates or new basins).',
    )

    if include_dask:
        parser.add_argument(
            '--resume',
            action=argparse.BooleanOptionalAction,
            default=True,
            help='Skip dates already populated in the output Zarr store.',
        )
        parser.add_argument(
            '--bounding-box',
            dest='use_bounding_box',
            action=argparse.BooleanOptionalAction,
            default=True,
            help='Slice raster grids to catchment bounding box.',
        )
        parser.add_argument(
            '--n-workers',
            '--n_workers',
            '--num-workers',
            '--num_workers',
            dest='num_workers',
            type=positive_int,
            default=None,
            help='Number of local Dask workers (defaults to CPU count - 1).',
        )
        parser.add_argument(
            '--threads-per-worker',
            '--threads_per_worker',
            dest='threads_per_worker',
            type=positive_int,
            default=None,
            help='Number of threads per local Dask worker.',
        )
        parser.add_argument(
            '--memory-limit',
            '--memory_limit',
            dest='memory_limit',
            type=str,
            default='auto',
            help="Per-worker memory limit (e.g. '8GB', '0', or 'auto').",
        )
        parser.add_argument(
            '--dask-scheduler',
            '--dask_scheduler',
            dest='dask_scheduler',
            type=str,
            default=None,
            help='Optional remote Dask scheduler address (tcp://host:port).',
        )
        parser.add_argument(
            '--batch-days',
            '--batch_days',
            dest='batch_days',
            type=positive_int,
            default=None,
            help='Number of consecutive days processed per worker task.',
        )
