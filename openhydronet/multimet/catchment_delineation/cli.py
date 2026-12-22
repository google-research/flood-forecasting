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

"""Command-Line Interface for DEM Catchment Delineation.

Delineates upstream drainage catchment boundaries from a DEM by supplying
a single coordinate pair, a list of coordinates, or a CSV/Parquet file, with
all input and output paths explicitly supplied by the user.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import multiprocessing
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import shapely.errors

from openhydronet.multimet.catchment_delineation._io import (
    _dumps_geojson,
    _extract_caravan_subdataset,
    _features_to_geodataframe,
    _load_coords_table,
    _sanitize_feature_for_export,
    _validate_output_vector_path,
    _write_partition_outputs,
    _write_vector_file,
    load_coords_from_csv,
    load_coords_from_file,
    parse_coord_str,
)
from openhydronet.multimet.catchment_delineation.datasets import (
    DemDataset,
    resolve_dem_dataset,
)
from openhydronet.multimet.catchment_delineation.delineator import (
    CatchmentCoverageError,
    DemDelineator,
    build_missing_feature,
)
from openhydronet.multimet.catchment_delineation.gcs import (
    precache_tiles_for_coords,
)
from openhydronet.multimet.catchment_delineation.hybrid import delineate_hybrid
from openhydronet.multimet.catchment_delineation.hydrography import (
    HydroBasinsLayer,
    MeritBasinsLayer,
    RiverNetwork,
)
from openhydronet.multimet.catchment_delineation.tiles import (
    list_available_tiles,
)
from openhydronet.multimet.catchment_delineation.vector_delineator import (
    UnitCatchmentDelineator,
)
from openhydronet.multimet.utils.gcs import is_gcs_path, validate_gcs_uri

__all__ = [
    'load_coords_from_csv',
    'load_coords_from_file',
    'main',
    'parse_coord_str',
]

logger = logging.getLogger(__name__)

_MAX_PRECACHE_THREADS: int = 32
_PROGRESS_INTERVAL_DIVISOR: int = 20
_DEFAULT_SNAP_WINDOW: int = 12
_DEFAULT_AREA_TOLERANCE: float = 0.50
_NEG_COORD_RE = re.compile(
    r'^-\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?|\s+-?\d+(?:\.\d+)?)$'
)
_WORKER_STATE: dict[str, Any] = {}


@dataclass(frozen=True)
class _CliBatchInputs:
    """Normalized batch coordinate inputs collected from CLI arguments."""

    coords: list[tuple[float, float]]
    ids: list[str | None]
    areas: list[float | None]


@dataclass(frozen=True)
class _CliEngines:
    """Instantiated delineation engines for the active CLI mode."""

    delineator: DemDelineator | None
    network: RiverNetwork | None
    vec_delin: UnitCatchmentDelineator | None


def _close_worker_delineator() -> None:
    """Close worker-local tile handles on process exit."""
    delin = _WORKER_STATE.pop('delineator', None)
    if delin is not None:
        delin.close_tile_cache()


def _init_delineate_worker(
    tiles_dir: str | None,
    gcs_uri: str | None,
    cache_dir: str | None,
    dataset_id: str,
) -> None:
    """Initialize a reusable DemDelineator once per worker process."""
    dataset = resolve_dem_dataset(dataset_id)
    _WORKER_STATE['dataset'] = dataset
    _WORKER_STATE['delineator'] = DemDelineator(
        tiles_dir=Path(tiles_dir) if tiles_dir else None,
        gcs_uri=gcs_uri,
        cache_dir=Path(cache_dir) if cache_dir else None,
        cache_tiles=True,
        dataset=dataset,
    )
    atexit.register(_close_worker_delineator)


def _delineate_worker(
    task: tuple[
        float,
        float,
        str | None,
        int,
        int | None,
        float | None,
        float,
    ],
) -> tuple[dict[str, Any], list[str]]:
    """Run single-basin delineation using the worker's pooled DemDelineator."""
    lat, lon, cid, snap_window, max_cells, expected_area, area_tolerance = task
    delineator: DemDelineator = _WORKER_STATE['delineator']
    before_files = set(delineator.created_cache_files)
    feature = delineator.delineate_or_missing(
        lat=lat,
        lon=lon,
        catchment_id=cid,
        snap_window_cells=snap_window,
        max_cells=max_cells,
        expected_area_km2=expected_area,
        area_tolerance=area_tolerance,
    )
    newly_created = delineator.created_cache_files - before_files
    return feature, [str(p) for p in newly_created]


def _normalize_negative_coords_argv(raw_argv: list[str]) -> list[str]:
    """Rewrite negative coord pairs after ``--coords`` for argparse."""
    out: list[str] = []
    i = 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok == '--coords':
            i += 1
            coords_seen = 0
            while i < len(raw_argv):
                nxt = raw_argv[i]
                if _NEG_COORD_RE.match(nxt.strip()):
                    out.append(f'--coords={nxt}')
                    coords_seen += 1
                    i += 1
                elif nxt.startswith('-'):
                    break
                else:
                    out.append(f'--coords={nxt}')
                    coords_seen += 1
                    i += 1
            if coords_seen == 0:
                out.append('--coords')
        else:
            out.append(tok)
            i += 1
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'DEM Watershed Catchment Delineation Tool.\n'
            'All input/output and tile source paths must be explicitly '
            'provided by the caller.'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    coord_group = parser.add_argument_group('Coordinate Input Options')
    coord_group.add_argument(
        '--lat', type=float, help='Latitude of outlet pour point.'
    )
    coord_group.add_argument(
        '--lon', type=float, help='Longitude of outlet pour point.'
    )
    coord_group.add_argument(
        '--coords',
        action='extend',
        nargs='+',
        help="One or more coordinate pairs as 'lat,lon' strings.",
    )
    coord_group.add_argument(
        '--csv',
        type=str,
        help='Explicit path (local or gs://) to CSV/Parquet coordinate file.',
    )
    coord_group.add_argument(
        '--id',
        type=str,
        default=None,
        help='Custom catchment ID (for single-coordinate delineation).',
    )
    coord_group.add_argument(
        '--workers',
        '-w',
        type=int,
        default=1,
        help='Number of parallel worker processes for batch delineation.',
    )
    coord_group.add_argument(
        '--lat-col',
        type=str,
        default=None,
        help='Explicit latitude column name in CSV/Parquet file.',
    )
    coord_group.add_argument(
        '--lon-col',
        type=str,
        default=None,
        help='Explicit longitude column name in CSV/Parquet file.',
    )
    coord_group.add_argument(
        '--id-col',
        type=str,
        default=None,
        help='Explicit catchment/gauge ID column name in CSV/Parquet file.',
    )

    config_group = parser.add_argument_group('Algorithm & Tile Settings')
    config_group.add_argument(
        '--dem',
        type=str,
        default='hydrosheds_90m',
        help=(
            'DEM dataset identifier or alias (e.g. hydrosheds_90m, '
            'merit_hydro_90m; default: hydrosheds_90m).'
        ),
    )
    config_group.add_argument(
        '--mode',
        choices=[
            'dem',
            'hybrid',
            'ridgeline',
            'exact_pour_point',
            'unit_catchment',
        ],
        default='dem',
        help=(
            'Delineation mode: dem (pure 90m D8 flow-direction), hybrid '
            '(vector reach snap + 90m D8), ridgeline (dissolved upstream '
            'unit catchments), exact_pour_point (upstream unit catchments + '
            'clipped outlet unit), or unit_catchment (local unit polygon).'
        ),
    )
    config_group.add_argument(
        '--tiles-dir',
        type=str,
        default=None,
        help=(
            'Directory containing 5x5 degree DEM flow-direction .npy tiles '
            '(local directory path or gs:// URI).'
        ),
    )
    config_group.add_argument(
        '--gcs-uri',
        type=str,
        default=None,
        help='Explicit GCS URI containing 5x5 degree DEM .npy tiles.',
    )
    config_group.add_argument(
        '--cache-dir',
        type=str,
        default=None,
        help='Explicit local cache directory when downloading from --gcs-uri.',
    )
    config_group.add_argument(
        '--hydrorivers-shp',
        type=str,
        default=None,
        help='Explicit path to HydroRIVERS_v10.shp (for hybrid/vector modes).',
    )
    config_group.add_argument(
        '--hydrobasins-dir',
        type=str,
        default=None,
        help=(
            'Explicit directory containing HydroBASINS Level 12 shapefiles '
            '(for ridgeline/exact_pour_point/unit_catchment modes).'
        ),
    )
    config_group.add_argument(
        '--merit-rivers-dir',
        type=str,
        default=None,
        help='Explicit directory containing MERIT-Basins riv_pfaf_*.shp files.',
    )
    config_group.add_argument(
        '--merit-catchments-dir',
        type=str,
        default=None,
        help='Explicit directory containing MERIT-Basins cat_pfaf_*.shp files.',
    )
    config_group.add_argument(
        '--snap-window',
        type=int,
        default=_DEFAULT_SNAP_WINDOW,
        help='Snap search window half-width in cells (default: 12).',
    )
    config_group.add_argument(
        '--max-cells',
        type=int,
        default=None,
        help='Optional upstream cell limit (default: None, no truncation).',
    )
    config_group.add_argument(
        '--expected-area',
        type=float,
        default=None,
        help='Optional expected drainage area in km2 for single pour point.',
    )
    config_group.add_argument(
        '--area-col',
        type=str,
        default=None,
        help='Optional column name in CSV/Parquet with expected area in km2.',
    )
    config_group.add_argument(
        '--area-tolerance',
        type=float,
        default=_DEFAULT_AREA_TOLERANCE,
        help='Relative tolerance around expected area (default: 0.50).',
    )

    output_group = parser.add_argument_group('Output Options')
    output_group.add_argument(
        '-o',
        '--output',
        type=str,
        default=None,
        help='Output file path (.geojson, .geoparquet, .parquet, .shp).',
    )
    output_group.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output root directory for partitioned Caravan outputs.',
    )
    output_group.add_argument(
        '--preserve-caravan-dirs',
        action='store_true',
        help=(
            'Write partitioned outputs into standard Caravan '
            'shapefiles/<subdataset>/<subdataset>_basin_shapes.* layout.'
        ),
    )
    output_group.add_argument(
        '--format',
        choices=['all', 'geoparquet', 'parquet', 'geojson', 'shp'],
        default='all',
        help='Output format(s) for --output-dir (default: all).',
    )
    output_group.add_argument(
        '--clean-cache',
        action='store_true',
        help='Delete only the tile files downloaded during this run.',
    )
    output_group.add_argument(
        '--pretty',
        action='store_true',
        help='Format output JSON with indentation.',
    )
    output_group.add_argument(
        '--list-tiles',
        action='store_true',
        help='List available DEM tiles in --tiles-dir and exit.',
    )
    return parser


def _build_hydrography_for_cli(
    args: argparse.Namespace, *, is_merit: bool
) -> tuple[RiverNetwork | None, UnitCatchmentDelineator | None]:
    """Instantiate RiverNetwork and/or UnitCatchmentDelineator from args."""
    need_river = args.mode in ('hybrid', 'exact_pour_point')
    need_vector = args.mode in (
        'ridgeline',
        'exact_pour_point',
        'unit_catchment',
    )
    network: RiverNetwork | None = None
    vec_delin: UnitCatchmentDelineator | None = None

    if is_merit:
        if need_river or (need_vector and args.merit_rivers_dir):
            if not args.merit_rivers_dir:
                raise ValueError(
                    f'--merit-rivers-dir is required for --mode {args.mode} '
                    'with MERIT-Hydro.'
                )
            network = RiverNetwork.from_merit_basins(args.merit_rivers_dir)
        if need_vector:
            cat_dir = args.merit_catchments_dir or args.merit_rivers_dir
            riv_dir = args.merit_rivers_dir or args.merit_catchments_dir
            if not cat_dir:
                raise ValueError(
                    '--merit-catchments-dir (or --merit-rivers-dir) is '
                    f'required for --mode {args.mode} with MERIT-Hydro.'
                )
            layer = MeritBasinsLayer(cat_dir, rivers_dir=riv_dir)
            vec_delin = UnitCatchmentDelineator(layer)
    else:
        if need_river or (need_vector and args.hydrorivers_shp):
            if not args.hydrorivers_shp:
                raise ValueError(
                    f'--hydrorivers-shp is required for --mode {args.mode} '
                    'with HydroSHEDS.'
                )
            network = RiverNetwork.from_hydrorivers(args.hydrorivers_shp)
        if need_vector:
            if not args.hydrobasins_dir:
                raise ValueError(
                    f'--hydrobasins-dir is required for --mode {args.mode} '
                    'with HydroSHEDS.'
                )
            layer = HydroBasinsLayer(args.hydrobasins_dir)
            vec_delin = UnitCatchmentDelineator(layer)

    return network, vec_delin


def _resolve_vector_snap_and_unit(
    network: RiverNetwork | None,
    vec_delin: UnitCatchmentDelineator,
    lat: float,
    lon: float,
) -> tuple[Any, int]:
    """Snap to optional river network and resolve the containing unit ID."""
    snap = network.try_snap_to_reach(lat, lon) if network is not None else None
    unit_id: int | None = None
    if snap is not None:
        if snap.reach.dataset == 'merit-hydro':
            unit_id = snap.reach.reach_id
        else:
            unit_id = int(snap.reach.extra.get('hydrobasins_unit', 0)) or None
    if unit_id is None:
        lookup_lat = snap.lat if snap is not None else lat
        lookup_lon = snap.lon if snap is not None else lon
        unit_id = vec_delin.layer.try_locate_unit(lookup_lat, lookup_lon)
        if unit_id is None:
            raise CatchmentCoverageError(
                f'No unit catchment found at ({lat:.4f}, {lon:.4f}).'
            )
    return snap, unit_id


def _delineate_non_dem_single(
    args: argparse.Namespace,
    engines: _CliEngines,
    lat: float,
    lon: float,
    cid: str | None,
) -> dict[str, Any]:
    """Run hybrid or vector delineation for a single coordinate."""
    if args.mode == 'hybrid':
        if engines.delineator is None or engines.network is None:
            raise RuntimeError(
                'Hybrid mode requires both delineator and river network.'
            )
        return delineate_hybrid(
            dem=engines.delineator,
            network=engines.network,
            lat=lat,
            lon=lon,
            max_cells=args.max_cells,
            catchment_id=cid,
        )

    if engines.vec_delin is None:
        raise RuntimeError('Vector mode requires a UnitCatchmentDelineator.')
    snap, unit_id = _resolve_vector_snap_and_unit(
        engines.network, engines.vec_delin, lat, lon
    )
    snapped_lat = snap.lat if snap is not None else lat
    snapped_lon = snap.lon if snap is not None else lon

    if args.mode == 'ridgeline':
        vc = engines.vec_delin.delineate_ridgeline(unit_id)
    elif args.mode == 'unit_catchment':
        vc = engines.vec_delin.delineate_unit_catchment(unit_id)
    else:
        if snap is None or snap.reach.geometry is None:
            raise ValueError(
                'Exact pour-point mode requires a snapped river reach '
                f'at ({lat:.4f}, {lon:.4f}).'
            )
        vc = engines.vec_delin.delineate_exact_pour_point(
            unit_id, snapped_lat, snapped_lon, snap.reach.geometry
        )

    outlet = {
        'input_latitude': lat,
        'input_longitude': lon,
        'latitude': snapped_lat,
        'longitude': snapped_lon,
        'reach_id': (
            f'{snap.reach.dataset.upper()}_{snap.reach.reach_id}'
            if snap is not None
            else f'UNIT_{unit_id}'
        ),
        'snap_distance_m': (
            round(snap.distance_m, 1) if snap is not None else 0.0
        ),
    }
    return vc.to_feature(catchment_id=cid, outlet=outlet)


def _warn_unsupported_non_dem_flags(args: argparse.Namespace) -> None:
    """Warn if DEM-only CLI options are passed in hybrid or vector modes."""
    ignored: list[str] = []
    if args.workers > 1:
        ignored.append('--workers')
    if args.expected_area is not None:
        ignored.append('--expected-area')
    if args.area_col is not None:
        ignored.append('--area-col')
    if args.area_tolerance != _DEFAULT_AREA_TOLERANCE:
        ignored.append('--area-tolerance')
    if args.snap_window != _DEFAULT_SNAP_WINDOW:
        ignored.append('--snap-window')
    if ignored:
        logger.warning(
            'Ignoring DEM-only option(s) %s in --mode %s.',
            ', '.join(ignored),
            args.mode,
        )


def _collect_cli_inputs(args: argparse.Namespace) -> _CliBatchInputs:
    """Gather all coordinates, optional IDs, and expected areas from args."""
    coords: list[tuple[float, float]] = []
    ids: list[str | None] = []
    areas: list[float | None] = []

    if args.lat is not None and args.lon is not None:
        coords.append((args.lat, args.lon))
        ids.append(args.id)
        areas.append(args.expected_area)

    if args.coords:
        for c_str in args.coords:
            coords.append(parse_coord_str(c_str))
            ids.append(None)
            areas.append(args.expected_area)

    if args.csv:
        csv_coords, csv_ids, csv_areas = _load_coords_table(
            args.csv,
            lat_col_arg=args.lat_col,
            lon_col_arg=args.lon_col,
            id_col_arg=args.id_col,
            area_col_arg=args.area_col,
        )
        coords.extend(csv_coords)
        ids.extend(csv_ids)
        if args.area_col:
            areas.extend(csv_areas)
        else:
            areas.extend([args.expected_area] * len(csv_coords))

    return _CliBatchInputs(coords=coords, ids=ids, areas=areas)


def _run_parallel_dem_batch(
    args: argparse.Namespace,
    delineator: DemDelineator,
    dataset: DemDataset,
    batch: _CliBatchInputs,
    created_cache_files: set[Path],
) -> dict[str, Any]:
    """Execute DEM batch delineation across a process pool."""
    if delineator.gcs_uri is not None:
        if delineator.dataset_cache_dir is None:
            raise RuntimeError('cache_dir must be set for GCS mode.')
        created_cache_files.update(
            precache_tiles_for_coords(
                batch.coords,
                delineator.dataset_cache_dir,
                delineator.gcs_uri,
                dataset=dataset,
                max_workers=_MAX_PRECACHE_THREADS,
            )
        )

    tasks = [
        (
            lat,
            lon,
            cid,
            args.snap_window,
            args.max_cells,
            exp_area,
            args.area_tolerance,
        )
        for (lat, lon), cid, exp_area in zip(
            batch.coords, batch.ids, batch.areas, strict=True
        )
    ]
    indexed_features: list[tuple[int, dict[str, Any]]] = []
    total = len(tasks)
    mp_ctx = multiprocessing.get_context('spawn')
    init_args = (
        str(delineator.tiles_dir) if delineator.tiles_dir else None,
        delineator.gcs_uri,
        str(delineator.cache_dir) if delineator.cache_dir else None,
        dataset.id,
    )
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp_ctx,
        initializer=_init_delineate_worker,
        initargs=init_args,
    ) as pool:
        futures = {
            pool.submit(_delineate_worker, t): idx
            for idx, t in enumerate(tasks)
        }
        step = max(1, total // _PROGRESS_INTERVAL_DIVISOR)
        for completed, fut in enumerate(as_completed(futures), start=1):
            idx = futures[fut]
            if completed % step == 0 or completed == total:
                pct = (completed / total) * 100.0
                sys.stderr.write(
                    f'Progress: [{completed}/{total}] catchments '
                    f'evaluated ({pct:.1f}%)\n'
                )
            feat_item, worker_created = fut.result()
            created_cache_files.update(Path(p) for p in worker_created)
            indexed_features.append((idx, feat_item))

    indexed_features.sort(key=lambda pair: pair[0])
    return {
        'type': 'FeatureCollection',
        'features': [feat for _, feat in indexed_features],
    }


def _run_non_dem_cli(
    args: argparse.Namespace,
    dataset: DemDataset,
    batch: _CliBatchInputs,
    delineator: DemDelineator | None,
) -> tuple[dict[str, Any] | None, int]:
    """Run hybrid or vector modes for single-point or batch CLI inputs."""
    _warn_unsupported_non_dem_flags(args)
    network, vec_delin = _build_hydrography_for_cli(
        args, is_merit=(dataset.id == 'merit_hydro_90m')
    )
    engines = _CliEngines(
        delineator=delineator, network=network, vec_delin=vec_delin
    )
    non_dem_errors = (
        CatchmentCoverageError,
        FileNotFoundError,
        LookupError,
        ValueError,
        shapely.errors.GEOSException,
    )
    is_single = len(batch.coords) == 1 and not args.coords and not args.csv
    if is_single:
        lat, lon = batch.coords[0]
        try:
            feat = _delineate_non_dem_single(
                args, engines, lat, lon, batch.ids[0]
            )
        except non_dem_errors as exc:
            sys.stderr.write(f'\nCatchment Delineation Aborted: {exc}\n')
            return None, 1
        return feat, 0

    features: list[dict[str, Any]] = []
    for (lat, lon), cid in zip(batch.coords, batch.ids, strict=True):
        try:
            feat = _delineate_non_dem_single(args, engines, lat, lon, cid)
        except non_dem_errors as exc:
            logger.warning(
                'Non-DEM delineation failed for %s (%s, %s): %s',
                cid or f'{lat},{lon}',
                lat,
                lon,
                exc,
            )
            feat = build_missing_feature(
                lat,
                lon,
                cid,
                str(exc),
                dataset=dataset,
                delineation_mode=args.mode,
            )
        features.append(feat)
    return {'type': 'FeatureCollection', 'features': features}, 0


def _run_dem_cli(
    args: argparse.Namespace,
    delineator: DemDelineator,
    dataset: DemDataset,
    batch: _CliBatchInputs,
    created_cache_files: set[Path],
) -> tuple[dict[str, Any] | None, int]:
    """Run pure DEM mode for single-point, parallel, or sequential batches."""
    if len(batch.coords) == 1 and not args.coords and not args.csv:
        lat, lon = batch.coords[0]
        try:
            feat, err_msg = delineator.delineate_safe(
                lat=lat,
                lon=lon,
                snap_window_cells=args.snap_window,
                max_cells=args.max_cells,
                catchment_id=batch.ids[0],
                expected_area_km2=batch.areas[0],
                area_tolerance=args.area_tolerance,
            )
        except (CatchmentCoverageError, FileNotFoundError) as exc:
            feat, err_msg = None, str(exc)
        created_cache_files.update(delineator.created_cache_files)
        if feat is None:
            sys.stderr.write(f'\nCatchment Delineation Aborted: {err_msg}\n')
            return None, 1
        return feat, 0

    if args.workers > 1 and len(batch.coords) > 1:
        return (
            _run_parallel_dem_batch(
                args, delineator, dataset, batch, created_cache_files
            ),
            0,
        )

    result = delineator.delineate_batch(
        coords=batch.coords,
        ids=batch.ids,
        snap_window_cells=args.snap_window,
        max_cells=args.max_cells,
        expected_areas_km2=batch.areas,
        area_tolerance=args.area_tolerance,
    )
    created_cache_files.update(delineator.created_cache_files)
    return result, 0


def _handle_list_tiles(args: argparse.Namespace) -> int:
    """List available DEM tiles in --tiles-dir."""
    if not args.tiles_dir:
        sys.stderr.write(
            'Error: --tiles-dir must be provided with --list-tiles.\n'
        )
        return 1
    tiles = list_available_tiles(args.tiles_dir)
    sys.stdout.write(
        f'DEM Tiles Directory: {args.tiles_dir} (Total: {len(tiles)} tiles)\n'
    )
    for tile_name in tiles:
        sys.stdout.write(f'  {tile_name}\n')
    return 0


def _validate_cli_args(args: argparse.Namespace) -> str | None:
    """Return an error message if CLI flags are mutually inconsistent."""
    if (args.lat is None) != (args.lon is None):
        return 'Error: --lat and --lon must be provided together.\n'
    if args.preserve_caravan_dirs and not (args.output_dir or args.output):
        return 'Error: --preserve-caravan-dirs requires --output-dir or -o.\n'
    if (
        args.output
        and args.output != '-'
        and not args.preserve_caravan_dirs
        and not args.output_dir
    ):
        _validate_output_vector_path(args.output)
    if args.mode in ('dem', 'hybrid'):
        if not args.tiles_dir and not args.gcs_uri:
            return (
                'Error: An explicit DEM tile source is required for '
                f'--mode {args.mode}: pass --tiles-dir, --gcs-uri (with '
                '--cache-dir), or download MERIT tiles first via '
                'download-merit-d8-tiles --ee-project <PROJECT> and pass '
                '--dem merit_hydro_90m --tiles-dir <DIR>.\n'
            )
        uses_gcs = bool(args.gcs_uri) or (
            bool(args.tiles_dir) and is_gcs_path(args.tiles_dir)
        )
        if uses_gcs and not args.cache_dir:
            return (
                'Error: --cache-dir is required when using --gcs-uri or a '
                'gs:// --tiles-dir.\n'
            )
    return None


def _validate_caravan_ids_upfront(ids: list[str | None]) -> None:
    """Validate all gauge IDs upfront before delineating in Caravan mode."""
    for gid in ids:
        if gid is None or not str(gid).strip():
            raise ValueError(
                'All inputs must have an explicit Caravan gauge ID '
                "('<subdataset>_<id>') when using --preserve-caravan-dirs."
            )
        _extract_caravan_subdataset(str(gid))


def _execute_cli_mode(
    args: argparse.Namespace,
    dataset: DemDataset,
    batch: _CliBatchInputs,
) -> int:
    """Initialize delineator if needed, run selected mode, and write output."""
    delineator: DemDelineator | None = None
    if args.mode in ('dem', 'hybrid'):
        delineator = DemDelineator(
            tiles_dir=args.tiles_dir,
            gcs_uri=args.gcs_uri,
            cache_dir=args.cache_dir,
            dataset=dataset,
        )

    created_cache_files: set[Path] = set()
    try:
        if args.mode != 'dem':
            result, rc = _run_non_dem_cli(args, dataset, batch, delineator)
            if delineator is not None:
                created_cache_files.update(delineator.created_cache_files)
        else:
            if delineator is None:
                raise RuntimeError('DemDelineator was not initialized.')
            result, rc = _run_dem_cli(
                args, delineator, dataset, batch, created_cache_files
            )
        if rc != 0 or result is None:
            return rc
        _write_cli_outputs(args, result)
        return 0
    finally:
        if delineator is not None:
            if args.clean_cache:
                delineator.created_cache_files.update(created_cache_files)
                delineator.clean_created_cache()
            else:
                delineator.close_tile_cache()


def main(argv: list[str] | None = None) -> int:
    """Run the DEM catchment delineation CLI."""
    parser = _build_parser()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(_normalize_negative_coords_argv(raw_argv))

    try:
        dataset = resolve_dem_dataset(args.dem)

        if args.list_tiles:
            return _handle_list_tiles(args)

        arg_err = _validate_cli_args(args)
        if arg_err is not None:
            sys.stderr.write(arg_err)
            return 1

        batch = _collect_cli_inputs(args)

        if not batch.coords:
            parser.print_help(sys.stderr)
            sys.stderr.write(
                '\nError: No coordinates provided. Specify --lat and --lon, '
                '--coords, or --csv.\n'
            )
            return 1

        if args.preserve_caravan_dirs:
            _validate_caravan_ids_upfront(batch.ids)

        return _execute_cli_mode(args, dataset, batch)
    except (ValueError, FileNotFoundError, OSError) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return 1


def _write_cli_outputs(
    args: argparse.Namespace, result: dict[str, Any]
) -> None:
    """Write single-file, Caravan-partitioned, or stdout CLI output."""
    if args.preserve_caravan_dirs or args.output_dir:
        raw_target = args.output_dir or args.output
        if not raw_target:
            raise ValueError('An explicit --output-dir or -o path is required.')
        is_gcs_out = is_gcs_path(raw_target)
        base_out = (
            validate_gcs_uri(raw_target).rstrip('/')
            if is_gcs_out
            else str(Path(raw_target).expanduser())
        )
        resolved_base = None if is_gcs_out else Path(base_out).resolve()
        feats = (
            result['features']
            if result.get('type') == 'FeatureCollection'
            else [result]
        )

        grouped: dict[str, list[dict[str, Any]]] = {}
        for feat in feats:
            sanitized = _sanitize_feature_for_export(feat)
            gid = sanitized['properties']['gauge_id']
            subdataset = (
                _extract_caravan_subdataset(gid)
                if args.preserve_caravan_dirs
                else 'catchments'
            )
            grouped.setdefault(subdataset, []).append(sanitized)

        formats = (
            ['geoparquet', 'geojson', 'shp']
            if args.format == 'all'
            else [args.format]
        )
        for subdataset, group_feats in sorted(grouped.items()):
            if args.preserve_caravan_dirs:
                if is_gcs_out:
                    is_shp_dir = (
                        base_out.endswith('/shapefiles')
                        or base_out == 'shapefiles'
                    )
                    target_folder = (
                        f'{base_out}/{subdataset}'
                        if is_shp_dir
                        else f'{base_out}/shapefiles/{subdataset}'
                    )
                else:
                    base_path = Path(base_out)
                    target_folder = str(
                        base_path / subdataset
                        if base_path.name == 'shapefiles'
                        else base_path / 'shapefiles' / subdataset
                    )
            else:
                target_folder = base_out

            _write_partition_outputs(
                target_folder,
                subdataset,
                group_feats,
                formats,
                base_dir=resolved_base,
            )
        return

    if args.output and args.output != '-':
        out_str = (
            validate_gcs_uri(args.output)
            if is_gcs_path(args.output)
            else str(Path(args.output).expanduser())
        )
        feats = (
            result['features']
            if result.get('type') == 'FeatureCollection'
            else [result]
        )
        sanitized_features = [_sanitize_feature_for_export(f) for f in feats]
        gdf = _features_to_geodataframe(sanitized_features)
        indent = 2 if args.pretty else None
        _write_vector_file(out_str, gdf, sanitized_features, indent=indent)

        n_valid = sum(
            1 for f in sanitized_features if f.get('geometry') is not None
        )
        n_missing = len(sanitized_features) - n_valid
        sys.stderr.write(
            f'Delineated {n_valid}/{len(sanitized_features)} catchment(s) '
            f'({n_missing} missing/out-of-coverage) to {out_str}\n'
        )
        return

    indent = 2 if args.pretty else None
    sys.stdout.write(_dumps_geojson(result, indent=indent) + '\n')


if __name__ == '__main__':
    sys.exit(main())
