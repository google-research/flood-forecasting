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
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, overload

import numpy as np
import pandas as pd

from openhydronet.multimet.timeseries_extractors.config import (
    DYNAMICAL_PRODUCTS,
    Product,
)
from openhydronet.multimet.utils.spatial import slice_coordinates_by_bounds
from openhydronet.multimet.utils.storage import (
    normalize_utc_date,
    positive_int,
)
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix
from openhydronet.utils.file_paths import (
    ensure_private_cache_dir as _shared_ensure_private_cache_dir,
)

if TYPE_CHECKING:
    import datetime
    from collections.abc import Callable, Sequence

    import geopandas as gpd
    import xarray as xr

type BasinInput = (
    str | os.PathLike[str] | gpd.GeoDataFrame | dict[str, Any] | Sequence[Any]
)

logger = logging.getLogger(__name__)

DEFAULT_PUBLIC_PRODUCTS: tuple[str, ...] = ('CPC', 'IMERG', 'HRES')
DEFAULT_BBOX_BUFFER_DEGREES: Final[float] = 0.5

_COORD_MATCH_ATOL = 1e-4
_SUBSET_MATCH_ATOL = 1e-3
_STEP_EPS = 1e-9
_WEIGHT_EPS = 1e-12
_COVERAGE_TOL = 1e-6
_MIN_SPACING_COORDS = 2
_FULL_CIRCLE_GAP_FACTOR = 2.5
_HALF_CIRCLE_DEG = 180.0
_FULL_CIRCLE_DEG = 360.0


def infer_coord_step(
    coords: np.ndarray | None, *, circular: bool = False
) -> float | None:
    """Return positive 1D grid spacing in degrees, or ``None`` if < 2 points."""
    if coords is None:
        return None
    arr = np.asarray(coords, dtype=np.float64)
    if arr.size < _MIN_SPACING_COORDS:
        return None
    if circular:
        wrapped = np.sort(arr % _FULL_CIRCLE_DEG)
        diffs = np.diff(wrapped)
        wrap_gap = _FULL_CIRCLE_DEG - (wrapped[-1] - wrapped[0])
        candidates = (
            np.append(diffs, wrap_gap) if wrap_gap > _STEP_EPS else diffs
        )
    else:
        candidates = np.abs(np.diff(np.sort(arr)))
    positive = candidates[candidates > _STEP_EPS]
    return float(np.min(positive)) if positive.size > 0 else None


def _describe_grid_spacing_mismatch(
    cur_lats: np.ndarray,
    cur_lons: np.ndarray,
    weights_matrix: ZonalWeightMatrix,
) -> str | None:
    """Return a description if grid spacings differ beyond tolerance."""
    for axis, cur, wm, circular in (
        ('latitude', cur_lats, weights_matrix.lats, False),
        ('longitude', cur_lons, weights_matrix.lons, True),
    ):
        cur_step = infer_coord_step(cur, circular=circular)
        wm_step = infer_coord_step(wm, circular=circular)
        if (
            cur_step is not None
            and wm_step is not None
            and not np.isclose(cur_step, wm_step, atol=_COORD_MATCH_ATOL)
        ):
            return (
                f'{axis} spacing mismatch: weights={wm_step:g} deg '
                f'vs target={cur_step:g} deg'
            )
    return None


def normalize_utc_index(values: Any) -> pd.DatetimeIndex:  # noqa: ANN401 - datetime-like
    """Convert datetime-like values to a tz-naive UTC ``DatetimeIndex``."""
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_localize(None)


@overload
def validate_date_bounds(
    start_date: str | datetime.date | pd.Timestamp | None,
    end_date: str | datetime.date | pd.Timestamp | None,
    *,
    caller_name: str | None = None,
    return_index: Literal[False] = False,
) -> tuple[pd.Timestamp, pd.Timestamp]: ...


@overload
def validate_date_bounds(
    start_date: str | datetime.date | pd.Timestamp | None,
    end_date: str | datetime.date | pd.Timestamp | None,
    *,
    caller_name: str | None = None,
    return_index: Literal[True],
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DatetimeIndex]: ...


def validate_date_bounds(
    start_date: str | datetime.date | pd.Timestamp | None,
    end_date: str | datetime.date | pd.Timestamp | None,
    *,
    caller_name: str | None = None,
    return_index: bool = False,
) -> (
    tuple[pd.Timestamp, pd.Timestamp]
    | tuple[pd.Timestamp, pd.Timestamp, pd.DatetimeIndex]
):
    """Validate and normalize required ``start_date`` and ``end_date``."""
    if start_date is None or end_date is None:
        if caller_name:
            raise ValueError(
                f'{caller_name} requires both start_date and end_date to be '
                'explicitly provided; default placeholder dates are not '
                'permitted.'
            )
        raise ValueError(
            'Both start_date and end_date must be explicitly provided; '
            'default placeholder dates are not permitted.'
        )
    start_dt = normalize_utc_date(start_date)
    end_dt = normalize_utc_date(end_date)
    if end_dt < start_dt:
        raise ValueError(
            f'end_date ({end_dt.strftime("%Y-%m-%d")}) cannot be before '
            f'start_date ({start_dt.strftime("%Y-%m-%d")}).'
        )
    if return_index:
        return start_dt, end_dt, pd.date_range(start_dt, end_dt, freq='D')
    return start_dt, end_dt


def ensure_private_cache_dir(path: str | Path) -> Path:
    """Create or validate a private owner-only cache directory (``0o700``)."""
    try:
        return _shared_ensure_private_cache_dir(path, auto_chmod=True)
    except ValueError as exc:
        if 'symlink' in str(exc).lower():
            raise PermissionError(str(exc)) from exc
        raise


def match_coord_mask(
    coords: np.ndarray,
    target_coords: np.ndarray,
    *,
    circular: bool = False,
    atol: float = _SUBSET_MATCH_ATOL,
) -> np.ndarray:
    """Return boolean mask of ``coords`` present in ``target_coords``."""
    coords_arr = np.asarray(coords, dtype=np.float64)
    target_arr = np.asarray(target_coords, dtype=np.float64)
    if target_arr.size == 0:
        return np.zeros(coords_arr.shape, dtype=bool)
    diff = coords_arr[:, None] - target_arr[None, :]
    if circular:
        diff = (diff + _HALF_CIRCLE_DEG) % _FULL_CIRCLE_DEG - _HALF_CIRCLE_DEG
    return np.any(np.abs(diff) <= atol, axis=1)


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


def has_missing_geometries(basins_gdf: gpd.GeoDataFrame) -> bool:
    """Return True if ``basins_gdf`` lacks valid geometries for rebuilding."""
    if 'geometry' not in basins_gdf.columns or len(basins_gdf) == 0:
        return True
    geoms = basins_gdf.geometry
    return bool(geoms.isna().any() or any(g is None for g in geoms))


_has_missing_geometries = has_missing_geometries


def resolve_grid_subset_for_weights(  # noqa: PLR0913 - explicit grid options
    full_lats: np.ndarray,
    full_lons: np.ndarray,
    basins_gdf: gpd.GeoDataFrame,
    *,
    weights_matrix: ZonalWeightMatrix | None = None,
    use_bounding_box: bool = True,
    buffer_degrees: float = DEFAULT_BBOX_BUFFER_DEGREES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Resolve 1D coordinate subset and index arrays for zonal reduction."""
    lat_idx: np.ndarray | None = None
    lon_idx: np.ndarray | None = None
    if use_bounding_box and not has_missing_geometries(basins_gdf):
        sub_lats, sub_lons, lat_idx, lon_idx = slice_coordinates_by_bounds(
            full_lats,
            full_lons,
            bounds=basins_gdf,
            buffer_degrees=buffer_degrees,
        )
    else:
        sub_lats, sub_lons = full_lats, full_lons

    if (
        weights_matrix is not None
        and _describe_grid_spacing_mismatch(sub_lats, sub_lons, weights_matrix)
        is None
    ):
        lat_mask = match_coord_mask(
            sub_lats, weights_matrix.lats, circular=False
        )
        lon_mask = match_coord_mask(
            sub_lons, weights_matrix.lons, circular=True
        )
        if (
            np.any(lat_mask)
            and np.any(lon_mask)
            and (not np.all(lat_mask) or not np.all(lon_mask))
        ):
            rel_lat = np.where(lat_mask)[0]
            rel_lon = np.where(lon_mask)[0]
            sub_lats = sub_lats[rel_lat]
            sub_lons = sub_lons[rel_lon]
            lat_idx = lat_idx[rel_lat] if lat_idx is not None else rel_lat
            lon_idx = lon_idx[rel_lon] if lon_idx is not None else rel_lon

    return sub_lats, sub_lons, lat_idx, lon_idx


def narrow_dataset_to_weights[T: (xr.Dataset, xr.DataArray)](
    obj: T,
    weights_matrix: ZonalWeightMatrix | None,
    *,
    lat_dim: str = 'latitude',
    lon_dim: str = 'longitude',
    require_overlap: bool = False,
) -> T:
    """Narrow a sliced ``Dataset`` or ``DataArray`` to ``weights_matrix``."""
    if weights_matrix is None:
        return obj
    cur_lats = np.asarray(obj[lat_dim].to_numpy(), dtype=np.float64)
    cur_lons = np.asarray(obj[lon_dim].to_numpy(), dtype=np.float64)
    spacing_err = _describe_grid_spacing_mismatch(
        cur_lats, cur_lons, weights_matrix
    )
    if spacing_err is not None:
        if require_overlap:
            raise ValueError(
                'Precomputed ZonalWeightMatrix cannot be aligned: '
                f'{spacing_err}.'
            )
        return obj
    lat_mask = match_coord_mask(cur_lats, weights_matrix.lats, circular=False)
    lon_mask = match_coord_mask(cur_lons, weights_matrix.lons, circular=True)
    if not np.any(lat_mask) or not np.any(lon_mask):
        if require_overlap:
            raise ValueError(
                'Precomputed ZonalWeightMatrix cannot be aligned: no spatial '
                'overlap with archive grid coordinates.'
            )
        return obj
    if not np.all(lat_mask) or not np.all(lon_mask):
        return obj.isel(
            {lat_dim: np.where(lat_mask)[0], lon_dim: np.where(lon_mask)[0]}
        )
    return obj


def _lon_interior_mask(
    lons: np.ndarray,
    sub_lons: np.ndarray,
    *,
    step: float | None,
    atol: float,
) -> np.ndarray:
    """Return True for ``lons`` inside the circular span of ``sub_lons``."""
    if sub_lons.size == 0:
        return np.zeros(lons.shape, dtype=bool)
    wrapped_sub = np.sort(sub_lons % _FULL_CIRCLE_DEG)
    gaps = np.empty(wrapped_sub.size, dtype=np.float64)
    if wrapped_sub.size > 1:
        gaps[:-1] = np.diff(wrapped_sub)
    gaps[-1] = _FULL_CIRCLE_DEG - (wrapped_sub[-1] - wrapped_sub[0])
    max_idx = int(np.argmax(gaps))
    max_gap = float(gaps[max_idx])
    if (
        step is not None
        and max_gap <= max(_FULL_CIRCLE_GAP_FACTOR * step, atol)
    ) or int(np.sum(np.isclose(gaps, max_gap, atol=atol))) > 1:
        return np.ones(lons.shape, dtype=bool)
    # The single largest circular gap is the exterior of a regional domain.
    gap_start = float(wrapped_sub[max_idx])
    offset = (lons % _FULL_CIRCLE_DEG - gap_start) % _FULL_CIRCLE_DEG
    return ~((offset > atol) & (offset < max_gap - atol))


def _assert_no_interior_dropped_weights(
    weights_matrix: ZonalWeightMatrix,
    cropped: ZonalWeightMatrix,
    sub_lats: np.ndarray,
    sub_lons: np.ndarray,
    *,
    atol: float = _COORD_MATCH_ATOL,
) -> None:
    """Raise ``ValueError`` if cropping dropped an interior nonzero cell."""
    if np.allclose(
        cropped.row_weight_sums,
        weights_matrix.row_weight_sums,
        rtol=_COVERAGE_TOL,
        atol=_WEIGHT_EPS,
    ):
        return
    if sub_lats.size == 0 or sub_lons.size == 0:
        return
    n_lons = len(weights_matrix.lons)
    if n_lons == 0:
        return
    lat_kept = match_coord_mask(
        weights_matrix.lats, sub_lats, circular=False, atol=atol
    )
    lon_kept = match_coord_mask(
        weights_matrix.lons, sub_lons, circular=True, atol=atol
    )
    lat_interior = (weights_matrix.lats >= float(sub_lats.min()) - atol) & (
        weights_matrix.lats <= float(sub_lats.max()) + atol
    )
    lon_step = infer_coord_step(sub_lons, circular=True)
    if lon_step is None:
        lon_step = infer_coord_step(weights_matrix.lons, circular=True)
    lon_interior = _lon_interior_mask(
        weights_matrix.lons, sub_lons, step=lon_step, atol=atol
    )
    coo = weights_matrix.matrix.tocoo()
    nz = coo.data > _WEIGHT_EPS
    if not np.any(nz):
        return
    rows = coo.row[nz]
    cols = coo.col[nz]
    lat_i = cols // n_lons
    lon_i = cols % n_lons
    dropped_interior = (
        (~lat_kept[lat_i] | ~lon_kept[lon_i])
        & lat_interior[lat_i]
        & lon_interior[lon_i]
    )
    if np.any(dropped_interior):
        n_lost = int(np.unique(rows[dropped_interior]).size)
        raise ValueError(
            'Cropping ZonalWeightMatrix dropped interior nonzero weights for '
            f'{n_lost}/{weights_matrix.num_basins} basin(s); check for '
            'missing interior grid cells or a grid mismatch.'
        )


def _crop_and_validate_weights(
    weights_matrix: ZonalWeightMatrix,
    sub_lats: np.ndarray,
    sub_lons: np.ndarray,
    *,
    strict_weights: bool,
) -> ZonalWeightMatrix:
    """Crop ``weights_matrix`` and, when strict, reject dropped interiors."""
    cropped = weights_matrix.crop_to_coords(
        sub_lats, sub_lons, allow_dropped_weights=True
    )
    if strict_weights:
        _assert_no_interior_dropped_weights(
            weights_matrix, cropped, sub_lats, sub_lons
        )
    return cropped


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
        elif (
            spacing_err := _describe_grid_spacing_mismatch(
                sub_lats_arr, sub_lons_arr, weights_matrix
            )
        ) is not None:
            msg = (
                'Precomputed ZonalWeightMatrix cannot be aligned: '
                f'{spacing_err}.'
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
                return _crop_and_validate_weights(
                    weights_matrix,
                    sub_lats_arr,
                    sub_lons_arr,
                    strict_weights=strict_weights,
                )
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


def resolve_weights_cache_path(
    weights_cache: str | None, prod_name: str
) -> Path | None:
    """Resolve the ``.npz`` cache file path for ``prod_name``, or ``None``."""
    if weights_cache is None:
        return None
    cache_path = Path(weights_cache)
    is_dir_target = cache_path.is_dir() or (
        not cache_path.exists() and cache_path.suffix.lower() != '.npz'
    )
    return (
        cache_path / f'weights_{prod_name.lower()}.npz'
        if is_dir_target
        else cache_path
    )


def validate_cached_weights(  # noqa: PLR0913 - explicit archive coords
    weights_matrix: ZonalWeightMatrix | None,
    basins_gdf: gpd.GeoDataFrame,
    extractor: object,
    prod_name: str,
    *,
    use_bounding_box: bool = True,
    archive_coords: tuple[np.ndarray, np.ndarray] | None = None,
) -> ZonalWeightMatrix | None:
    """Return ``weights_matrix`` if valid for ``basins_gdf`` and extractor."""
    if weights_matrix is None:
        return None
    if archive_coords is not None:
        ext_lats, ext_lons = archive_coords
    else:
        ext_lats = getattr(extractor, 'lats', None)
        ext_lons = getattr(extractor, 'lons', None)
    if ext_lats is None or ext_lons is None:
        if [str(b) for b in weights_matrix.basin_ids] == [
            str(b) for b in basins_gdf.index
        ]:
            return weights_matrix
    elif weights_match_extractor(
        weights_matrix,
        basins_gdf,
        ext_lats,
        ext_lons,
        use_bounding_box=use_bounding_box,
    ):
        return weights_matrix
    logger.warning(
        'Cached weight matrix does not match basins or %s grid '
        '(cached shape=%s, basins=%d); recomputing fresh weights.',
        prod_name,
        weights_matrix.grid_shape,
        len(weights_matrix.basin_ids),
    )
    return None


def load_or_build_cached_weights(  # noqa: PLR0913 - explicit weight options
    weights_cache: str | None,
    prod_name: str,
    basins_gdf: gpd.GeoDataFrame,
    extractor: object,
    *,
    use_bounding_box: bool = True,
    num_workers: int | None = 1,
    build_if_missing: bool = True,
    archive_coords: tuple[np.ndarray, np.ndarray] | None = None,
) -> ZonalWeightMatrix | None:
    """Load, validate, or optionally build and persist zonal weights."""
    prod_weights_path = resolve_weights_cache_path(weights_cache, prod_name)
    if prod_weights_path is not None and prod_weights_path.exists():
        candidate = ZonalWeightMatrix.load(str(prod_weights_path))
        validated = validate_cached_weights(
            candidate,
            basins_gdf,
            extractor,
            prod_name,
            use_bounding_box=use_bounding_box,
            archive_coords=archive_coords,
        )
        if validated is not None:
            logger.info(
                'Loaded precomputed weight matrix from %s', prod_weights_path
            )
            return validated

    if not build_if_missing:
        return None

    if archive_coords is not None:
        ext_lats, ext_lons = archive_coords
    else:
        ext_lats = getattr(extractor, 'lats', None)
        ext_lons = getattr(extractor, 'lons', None)
    if ext_lats is None or ext_lons is None:
        return None

    w_workers = (
        max(1, int(num_workers))
        if num_workers is not None
        else min(16, os.cpu_count() or 4)
    )
    if use_bounding_box:
        target_lats, target_lons, _, _ = slice_coordinates_by_bounds(
            ext_lats,
            ext_lons,
            bounds=basins_gdf,
            buffer_degrees=DEFAULT_BBOX_BUFFER_DEGREES,
        )
    else:
        target_lats, target_lons = ext_lats, ext_lons

    cell_res_lat = infer_coord_step(ext_lats, circular=False)
    cell_res_lon = infer_coord_step(ext_lons, circular=True)
    if archive_coords is not None:
        cell_res_lat = cell_res_lat or infer_coord_step(
            getattr(extractor, 'lats', None), circular=False
        )
        cell_res_lon = cell_res_lon or infer_coord_step(
            getattr(extractor, 'lons', None), circular=True
        )

    weights = ZonalWeightMatrix.from_geodataframe(
        basins_gdf,
        target_lats,
        target_lons,
        cell_res_lat=cell_res_lat,
        cell_res_lon=cell_res_lon,
        num_workers=w_workers,
    )
    if prod_weights_path is not None and not prod_weights_path.exists():
        weights.save(str(prod_weights_path))
        logger.info('Saved computed weight matrix to %s', prod_weights_path)
    return weights


def extract_archive_day(  # noqa: PLR0913 - explicit single-day archive call
    product: Product,
    uri: str,
    dt: str | pd.Timestamp,
    basins_gdf: gpd.GeoDataFrame,
    *,
    matrix: ZonalWeightMatrix | None = None,
    use_bounding_box: bool = True,
) -> dict[str, np.ndarray]:
    """Extract 1 nowcast day from a gridded archive as ``float32`` arrays."""
    from openhydronet.multimet.timeseries_extractors import (  # noqa: PLC0415
        gridded_archive,
    )

    dt_ts = normalize_utc_date(dt)
    ds_day = gridded_archive.extract_nowcast_from_archive(
        product,
        uri,
        basins_gdf,
        start_date=dt_ts,
        end_date=dt_ts,
        weights_matrix=matrix,
        use_bounding_box=use_bounding_box,
    )
    return {
        str(var): ds_day[var].to_numpy()[:, 0].astype(np.float32)
        for var in ds_day.data_vars
    }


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


def parse_cli_data_dirs(
    raw_data_dir: str | None,
    products: Sequence[str],
) -> dict[str, str]:
    """Parse ``--data-dir`` supporting ``PRODUCT=PATH`` pairs or single path."""
    if not raw_data_dir or not raw_data_dir.strip():
        return {}
    cleaned = raw_data_dir.strip()
    if '=' in cleaned:
        parts = [p.strip() for p in cleaned.split(',') if p.strip()]
        return parse_product_uri_pairs(parts, flag_name='--data-dir')
    if len(products) == 1:
        return {products[0].strip().upper(): cleaned}
    raise ValueError(
        'When extracting multiple products, pass --data-dir as PRODUCT=PATH '
        '(comma-separated for multiple products), e.g. '
        '--data-dir CPC=/path/to/cpc.'
    )


def add_shared_cli_args(  # noqa: PLR0913 - shared CLI help/default overrides
    parser: argparse.ArgumentParser,
    *,
    products_default: str = ','.join(DEFAULT_PUBLIC_PRODUCTS),
    products_help: str = 'Comma-separated list of products to extract.',
    output_dir_help: str = (
        'Directory or GCS URI to save extracted consolidated Zarr stores.'
    ),
    ensemble_help: str = (
        'Include 4D per-member variables alongside 3D ensemble summary '
        'statistics for ensemble forecast products.'
    ),
    overwrite_help: str = 'Overwrite existing Zarr store or existing basins.',
) -> None:
    """Register the 10 CLI flags shared across extraction & realtime CLIs."""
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
        help=output_dir_help,
    )
    parser.add_argument(
        '--products',
        type=str,
        default=products_default,
        help=products_help,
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
        help=ensemble_help,
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        default=False,
        help=overwrite_help,
    )


def add_common_extraction_args(
    parser: argparse.ArgumentParser,
    *,
    include_dask: bool = False,
) -> None:
    """Register standardized CLI arguments for MultiMet extraction runners."""
    add_shared_cli_args(parser)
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


def run_extraction_cli(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None,
    run_fn: Callable[
        [argparse.Namespace, list[str], dict[str, str], dict[str, str]],
        dict[str, str],
    ],
    *,
    start_label: str,
) -> int:
    """Shared CLI entry-point wrapper for serial and Dask extraction runners."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )
    args = parser.parse_args(argv)
    try:
        prods = [p.strip() for p in args.products.split(',') if p.strip()]
        archive_stores = parse_product_uri_pairs(
            args.archive_stores, flag_name='--archive-store'
        )
        data_dirs = parse_cli_data_dirs(args.data_dir, prods)
        t0 = time.time()
        logger.info('Starting MultiMet %s for: %s', start_label, prods)
        stores = run_fn(args, prods, archive_stores, data_dirs)
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)  # noqa: T201 - CLI error output
        return 1

    logger.info(
        'Completed extraction of %d product(s) in %.2fs:',
        len(stores),
        time.time() - t0,
    )
    for prod, store_path in stores.items():
        logger.info('  - %-12s -> %s', prod, store_path)
    return 0
