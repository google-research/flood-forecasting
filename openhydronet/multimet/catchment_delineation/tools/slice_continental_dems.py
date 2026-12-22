# Copyright 2025 Google LLC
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

"""Slice continental HydroSHEDS D8 GeoTIFFs into 5x5 degree .npy tiles."""

from __future__ import annotations

import argparse
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from openhydronet.multimet.catchment_delineation.config import (
    RES_DEG,
    TILE_CELLS,
    TILE_DEG,
    valid_d8_mask,
)
from openhydronet.multimet.catchment_delineation.tiles import (
    tile_key_to_filename,
)
from openhydronet.utils.file_paths import atomic_write_path

_TILE_STEP: int = round(TILE_DEG)
_BOUNDS_EPS: float = 1e-6
_RES_REL_TOL: float = 1e-6


def _validate_input_raster(tif_path: Path, src: rasterio.DatasetReader) -> None:
    """Verify input GeoTIFF uses geographic WGS84 CRS and ~3-arcsec pixels."""
    if src.crs is None or not src.crs.is_geographic:
        raise ValueError(
            f'Input GeoTIFF {tif_path} must use a geographic WGS84 CRS '
            f'(EPSG:4326); got {src.crs!r}.'
        )
    res_x, res_y = abs(float(src.res[0])), abs(float(src.res[1]))
    if not (
        math.isclose(res_x, RES_DEG, rel_tol=_RES_REL_TOL)
        and math.isclose(res_y, RES_DEG, rel_tol=_RES_REL_TOL)
    ):
        raise ValueError(
            f'Input GeoTIFF {tif_path} has resolution ({res_x:.8f}, '
            f'{res_y:.8f}) deg; expected ~{RES_DEG:.8f} deg (3 arc-second).'
        )


def _slice_tile_group(
    task: tuple[list[Path], Path, int, int, bool],
) -> tuple[str, bool, int]:
    """Composite all intersecting GeoTIFFs for one 5x5 tile atomically."""
    src_paths, out_path, lat_top, lon_left, overwrite = task
    if not overwrite and out_path.is_file() and out_path.stat().st_size > 0:
        return out_path.name, False, 0

    composite = np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.uint8)
    expected_shape = (TILE_CELLS, TILE_CELLS)

    for tif_path in src_paths:
        with rasterio.open(tif_path) as src:
            col_off = round((lon_left - src.bounds.left) / RES_DEG)
            row_off = round((src.bounds.top - lat_top) / RES_DEG)
            win = Window(col_off, row_off, TILE_CELLS, TILE_CELLS)
            data = src.read(1, window=win, boundless=True, fill_value=0)

        if data.shape != expected_shape:
            raise ValueError(
                f'Unexpected sliced tile shape {data.shape} for '
                f'{out_path.name} from {tif_path}; expected {expected_shape}.'
            )
        fill_mask = valid_d8_mask(data) & (composite == 0)
        if np.any(fill_mask):
            composite[fill_mask] = data[fill_mask].astype(np.uint8)

    valid_count = int(np.count_nonzero(composite))
    with atomic_write_path(out_path, suffix='.npy') as tmp_path:
        np.save(tmp_path, composite)
    return out_path.name, True, valid_count


def _collect_tile_sources(
    tif_paths: list[Path],
) -> dict[tuple[int, int], list[Path]]:
    """Group all intersecting input GeoTIFFs by (lat_top, lon_left) tile key."""
    tile_sources: dict[tuple[int, int], list[Path]] = {}
    for tif_p in tif_paths:
        with rasterio.open(tif_p) as src:
            _validate_input_raster(tif_p, src)
            b = src.bounds
        min_lon = math.floor(b.left / TILE_DEG) * _TILE_STEP
        max_lon = math.ceil(b.right / TILE_DEG) * _TILE_STEP
        min_lat = math.floor(b.bottom / TILE_DEG) * _TILE_STEP
        max_lat = math.ceil(b.top / TILE_DEG) * _TILE_STEP

        for lat_top in range(
            min_lat + _TILE_STEP, max_lat + _TILE_STEP, _TILE_STEP
        ):
            for lon_left in range(min_lon, max_lon, _TILE_STEP):
                intersects = (
                    lon_left < b.right - _BOUNDS_EPS
                    and lon_left + TILE_DEG > b.left + _BOUNDS_EPS
                    and lat_top - TILE_DEG < b.top - _BOUNDS_EPS
                    and lat_top > b.bottom + _BOUNDS_EPS
                )
                if intersects:
                    tile_sources.setdefault((lat_top, lon_left), []).append(
                        tif_p
                    )
    return tile_sources


def main(argv: list[str] | None = None) -> int:
    """Slice user-supplied continental D8 GeoTIFF files into 5x5 .npy tiles."""
    parser = argparse.ArgumentParser(
        description='Slice continental D8 GeoTIFFs into 5x5 degree .npy tiles.'
    )
    parser.add_argument(
        '--input-tifs',
        nargs='+',
        required=True,
        help='Explicit paths to input continental D8 flow-direction GeoTIFFs.',
    )
    parser.add_argument(
        '--out-dir',
        '--output-dir',
        dest='out_dir',
        type=str,
        required=True,
        help='Explicit output directory for 5x5 degree .npy tiles.',
    )
    parser.add_argument(
        '-w',
        '--workers',
        type=int,
        default=16,
        help='Number of worker processes.',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing .npy tiles in the output directory.',
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error(f'--workers must be >= 1; got {args.workers}.')

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tif_paths = [Path(p).expanduser().resolve() for p in args.input_tifs]
    for tif_p in tif_paths:
        if not tif_p.is_file():
            raise FileNotFoundError(f'Input GeoTIFF not found: {tif_p}')

    tile_sources = _collect_tile_sources(tif_paths)
    tasks = [
        (
            src_paths,
            out_dir / tile_key_to_filename(lat_top, lon_left),
            lat_top,
            lon_left,
            args.overwrite,
        )
        for (lat_top, lon_left), src_paths in sorted(tile_sources.items())
    ]

    written = 0
    if args.workers == 1:
        for task in tasks:
            _, did_write, _ = _slice_tile_group(task)
            if did_write:
                written += 1
    else:
        mp_ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp_ctx
        ) as pool:
            futures = [pool.submit(_slice_tile_group, t) for t in tasks]
            for fut in as_completed(futures):
                _, did_write, _ = fut.result()
                if did_write:
                    written += 1

    sys.stdout.write(f'Sliced {written} 5x5 tiles to {out_dir}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
