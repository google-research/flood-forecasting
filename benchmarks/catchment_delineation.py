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

"""Global Catchment Delineation Benchmark Suite.

Evaluates DEM flow-direction catchment delineation against user-supplied
reference watershed polygons across continents, hemisphere quadrants, and
drainage area tiers.
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import shapely
import shapely.wkt
from shapely.geometry import shape

from benchmarks._common import (
    AREA_COLUMN_CANDIDATES,
    configure_worker_env,
    filter_and_sample_benchmark_df,
    format_percentile_tail,
    get_quadrant,
    load_benchmark_parquet,
    non_negative_int,
    percentile_ladder,
    positive_float,
    positive_int,
    render_ascii_table,
    round_finite,
    run_spawn_pool,
)
from openhydronet.multimet.catchment_delineation.datasets import (
    HYDROSHEDS_90M,
    DemDataset,
    resolve_dem_dataset,
)
from openhydronet.multimet.catchment_delineation.delineator import (
    CatchmentAreaMismatchError,
    CatchmentCoverageError,
    DemDelineator,
)
from openhydronet.multimet.catchment_delineation.gcs import (
    precache_tiles_for_coords,
)
from openhydronet.multimet.catchment_delineation.hybrid import delineate_hybrid
from openhydronet.multimet.catchment_delineation.hydrography import (
    RiverNetwork,
    RiverSnapError,
)
from openhydronet.multimet.catchment_delineation.tiles import (
    is_coord_in_coverage,
    is_tile_available,
    latlon_to_tile_key,
    tile_key_to_filename,
)
from openhydronet.multimet.utils.gcs import is_gcs_path
from openhydronet.multimet.utils.geometry import (
    extract_polygonal,
    geodesic_area_km2,
)
from openhydronet.utils.file_paths import is_link_or_junction

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

_PROGRESS_INTERVAL: int = 50
_IOU_THRESHOLD_80: float = 0.80
_IOU_THRESHOLD_90: float = 0.90
_PCT_MAX: float = 100.0
_IOU_TAIL_QS: tuple[float, ...] = (0.0, 1.0, 5.0, 10.0, 25.0, 50.0)
_AREA_TAIL_QS: tuple[float, ...] = (50.0, 75.0, 90.0, 95.0, 99.0, 100.0)
_VALID_MODES: frozenset[str] = frozenset({'dem', 'hybrid'})
_NAN_METRIC_KEYS: tuple[str, ...] = (
    'del_area_km2', 'iou', 'dice', 'iou_unconditional', 'dice_unconditional',
    'area_bias_pct', 'abs_area_err_pct', 'snap_dist_m', 'tiles_spanned',
)  # fmt: skip
_METRIC_ROWS: tuple[tuple[str, str, str, str], ...] = (
    ('median_iou', 'Median IoU', '.3f', ''),
    ('mean_iou', 'Mean IoU', '.3f', ''),
    ('tail', 'IoU Lower Tail', '', ''),
    ('median_dice', 'Median Dice', '.3f', ''),
    ('mean_dice', 'Mean Dice', '.3f', ''),
    ('pct_iou_80', 'IoU >= 0.80', '.1f', '%'),
    ('pct_iou_90', 'IoU >= 0.90', '.1f', '%'),
)


@dataclass
class _WorkerState:
    """Process-local reusable state for worker pool executions."""

    river_network: RiverNetwork | None = None
    key: tuple[str | None, str | None, str | None, str] | None = None
    delineator: DemDelineator | None = None


_WORKER_STATE = _WorkerState()


@dataclass(frozen=True)
class _BasinContext:
    """Normalized metadata for a single reference basin."""

    gauge_id: str
    continent: str
    hemisphere: str
    size_tier: str
    lat: float
    lon: float
    ref_area_km2: float
    ref_wkt: str


@dataclass(frozen=True)
class _DelineationParams:
    """Execution parameters forwarded to DEM or hybrid delineation."""

    snap_window_cells: int
    use_area_hint: bool
    area_tolerance: float
    mode: str
    river_network_path: str | None
    river_network: RiverNetwork | None


def _reset_worker_delineator() -> None:
    """Close and clear the process-local cached DemDelineator."""
    if _WORKER_STATE.delineator is not None:
        _WORKER_STATE.delineator.close_tile_cache()
    _WORKER_STATE.delineator = None
    _WORKER_STATE.key = None


def _init_worker_state(river_network: RiverNetwork | None) -> None:
    """Initialize process-local environment and cached river network."""
    configure_worker_env()
    _WORKER_STATE.river_network = river_network


def _get_worker_delineator(
    tiles_dir: str | None,
    gcs_uri: str | None,
    cache_dir: str | None,
    resolved_ds: DemDataset,
) -> DemDelineator:
    """Return a per-process cached DemDelineator to reuse mmap tiles."""
    key = (tiles_dir, gcs_uri, cache_dir, resolved_ds.id)
    if _WORKER_STATE.delineator is None or key != _WORKER_STATE.key:
        _reset_worker_delineator()
        _WORKER_STATE.delineator = DemDelineator(
            tiles_dir=tiles_dir,
            gcs_uri=gcs_uri,
            cache_dir=cache_dir,
            cache_tiles=True,
            dataset=resolved_ds,
        )
        _WORKER_STATE.key = key
    return _WORKER_STATE.delineator


_HYDRORIVERS_SUFFIXES: frozenset[str] = frozenset(
    {'.gdb', '.geoparquet', '.gpkg', '.parquet', '.shp'}
)
_HYDRORIVERS_FILE_SUFFIXES: frozenset[str] = _HYDRORIVERS_SUFFIXES - {'.gdb'}
_HYDRORIVERS_PREFIXES: tuple[str, ...] = ('riveratlas', 'hydrorivers')
_MAX_RIVER_PROBE_DEPTH = 3


def _is_hydrorivers_entry_name(name: str, *, is_dir: bool) -> bool:
    """Return True if ``name`` looks like a RiverATLAS/HydroRIVERS source."""
    low = name.lower()
    if not low.startswith(_HYDRORIVERS_PREFIXES):
        return False
    if is_dir:
        return low.endswith('.gdb')
    return Path(low).suffix in _HYDRORIVERS_FILE_SUFFIXES


def _contains_hydrorivers_source(
    root_dir: Path, *, max_depth: int = _MAX_RIVER_PROBE_DEPTH
) -> bool:
    """Probe ``root_dir`` up to ``max_depth`` without following symlinks."""
    base_parts = len(root_dir.parts)
    for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
        cur = Path(dirpath)
        depth = len(cur.parts) - base_parts
        if any(
            _is_hydrorivers_entry_name(fname, is_dir=False)
            and not is_link_or_junction(cur / fname)
            for fname in filenames
        ):
            return True
        next_dirs: list[str] = []
        for dname in dirnames:
            child = cur / dname
            if is_link_or_junction(child):
                continue
            if _is_hydrorivers_entry_name(dname, is_dir=True):
                return True
            if depth < max_depth and not dname.lower().endswith('.gdb'):
                next_dirs.append(dname)
        dirnames[:] = next_dirs
    return False


@functools.lru_cache(maxsize=4)
def _get_cached_river_network(
    river_network_path: str, dataset_id: str
) -> RiverNetwork:
    """Load and cache a vector RiverNetwork per process."""
    net_p = Path(river_network_path)
    if net_p.suffix.lower() in _HYDRORIVERS_SUFFIXES:
        return RiverNetwork.from_hydrorivers(net_p)
    if net_p.is_dir():
        if _contains_hydrorivers_source(net_p):
            return RiverNetwork.from_hydrorivers(net_p)
        if any(net_p.glob('riv_pfaf_*.shp')) or any(
            net_p.glob('pfaf_level_02/riv_pfaf_*.shp')
        ):
            return RiverNetwork.from_merit_basins(net_p)
    if dataset_id == 'merit_hydro_90m':
        return RiverNetwork.from_merit_basins(net_p)
    return RiverNetwork.from_hydrorivers(net_p)


def _clean_str(val: object, default: str) -> str:
    return default if val is None or pd.isna(val) else str(val)


def _is_out_of_coverage_error(err_str: str) -> bool:
    """Return True when an error string describes DEM coverage bounds."""
    low = err_str.lower()
    return (
        'dem coverage boundary' in low
        or 'longitude domain boundary' in low
        or 'coverage domain' in low
        or ('outside the ' in low and 'coverage' in low)
    )


def compute_iou_and_metrics(
    del_geom: BaseGeometry | None,
    ref_geom: BaseGeometry | None,
    ref_area_km2: float,
    del_area_km2: float,
) -> tuple[float, float, float, float]:
    """Compute geodesic spatial overlap and area error metrics."""
    nan = float('nan')
    if (
        del_geom is None
        or ref_geom is None
        or del_geom.is_empty
        or ref_geom.is_empty
        or not (math.isfinite(ref_area_km2) and math.isfinite(del_area_km2))
        or ref_area_km2 <= 0.0
    ):
        return nan, nan, nan, nan

    if not del_geom.is_valid:
        del_geom = extract_polygonal(shapely.make_valid(del_geom))
    if not ref_geom.is_valid:
        ref_geom = extract_polygonal(shapely.make_valid(ref_geom))

    del_a, ref_a = geodesic_area_km2(del_geom), geodesic_area_km2(ref_geom)
    if del_a <= 0.0 or ref_a <= 0.0:
        return nan, nan, nan, nan

    inter_a = geodesic_area_km2(
        extract_polygonal(del_geom.intersection(ref_geom))
    )
    denom = del_a + ref_a
    union_a = denom - inter_a
    if union_a <= 0.0 or denom <= 0.0:
        return nan, nan, nan, nan

    iou = float(min(1.0, max(0.0, inter_a / union_a)))
    dice = float(min(1.0, max(0.0, (2.0 * inter_a) / denom)))
    rel_diff = float((del_area_km2 - ref_area_km2) / ref_area_km2 * _PCT_MAX)
    return iou, dice, rel_diff, abs(rel_diff)


def _run_hybrid_delineation(
    delineator: DemDelineator,
    resolved_ds: DemDataset,
    basin: _BasinContext,
    params: _DelineationParams,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Execute hybrid vector+DEM delineation and classify errors."""
    net = params.river_network or _WORKER_STATE.river_network
    if net is None and params.river_network_path is not None:
        net = _get_cached_river_network(
            params.river_network_path, resolved_ds.id
        )
    if net is None:
        raise ValueError('Hybrid mode requires a valid river_network_path.')
    try:
        res = delineate_hybrid(
            delineator,
            net,
            basin.lat,
            basin.lon,
            catchment_id=basin.gauge_id,
            fine_snap_window_cells=params.snap_window_cells,
            area_tolerance=params.area_tolerance,
        )
    except CatchmentAreaMismatchError as exc:
        return None, str(exc), False
    except CatchmentCoverageError as exc:
        msg = str(exc)
        low = msg.lower()
        is_ooc = _is_out_of_coverage_error(msg) or (
            'max_cells' not in low and 'non-finite' not in low
        )
        return None, msg, is_ooc
    except (RiverSnapError, FileNotFoundError, ValueError) as exc:
        return None, str(exc), False
    return res, None, False


def _run_dem_delineation(
    delineator: DemDelineator,
    basin: _BasinContext,
    params: _DelineationParams,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Execute pure DEM delineation with coverage fallback on area mismatch."""
    base_kw: dict[str, Any] = {
        'lat': basin.lat,
        'lon': basin.lon,
        'catchment_id': basin.gauge_id,
        'snap_window_cells': params.snap_window_cells,
    }
    exp_area = basin.ref_area_km2 if params.use_area_hint else None
    start_tile = tile_key_to_filename(
        *latlon_to_tile_key(basin.lat, basin.lon, dataset=delineator.dataset)
    )
    try:
        res, err = delineator.delineate_safe(
            **base_kw,
            expected_area_km2=exp_area,
            area_tolerance=params.area_tolerance,
        )
    except FileNotFoundError as exc:
        msg = str(exc)
        return None, msg, start_tile in msg

    if res is None and params.use_area_hint and 'AREA HINT FAILURE' in str(err):
        try:
            res_nh, err_nh = delineator.delineate_safe(
                **base_kw, expected_area_km2=None
            )
        except FileNotFoundError:
            res_nh, err_nh = None, None
        if res_nh is None and _is_out_of_coverage_error(str(err_nh or '')):
            return None, err_nh, True
    return res, err, _is_out_of_coverage_error(str(err or ''))


def _run_delineation_for_basin(
    delineator: DemDelineator,
    resolved_ds: DemDataset,
    basin: _BasinContext,
    params: _DelineationParams,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Run DEM or hybrid delineation; return (feature, err, is_ooc)."""
    if params.mode not in _VALID_MODES:
        raise ValueError(f'Unsupported mode {params.mode!r}.')
    if not is_coord_in_coverage(basin.lat, basin.lon, dataset=resolved_ds):
        msg = (
            f'Pour point ({basin.lat:.4f}, {basin.lon:.4f}) is outside '
            f'the {resolved_ds.name} DEM coverage domain.'
        )
        return None, msg, True
    start_key = latlon_to_tile_key(basin.lat, basin.lon, dataset=resolved_ds)
    if delineator.tiles_dir is not None and not is_tile_available(
        start_key[0], start_key[1], delineator.tiles_dir
    ):
        msg = (
            f'Starting tile {tile_key_to_filename(*start_key)} for '
            f'({basin.lat:.4f}, {basin.lon:.4f}) is outside the '
            f'{resolved_ds.name} land tile coverage.'
        )
        return None, msg, True
    if params.mode == 'hybrid':
        return _run_hybrid_delineation(delineator, resolved_ds, basin, params)
    return _run_dem_delineation(delineator, basin, params)


def _build_basin_record(
    basin: _BasinContext,
    outcome: tuple[dict[str, Any] | None, str | None, bool],
    *,
    elapsed: float,
    save_geometries: bool,
) -> dict[str, Any]:
    """Assemble the benchmark result dictionary for a single basin."""
    res, err_msg, is_ooc = outcome
    record: dict[str, Any] = {
        'gauge_id': basin.gauge_id,
        'continent': basin.continent,
        'hemisphere': basin.hemisphere,
        'size_tier': basin.size_tier,
        'latitude': basin.lat,
        'longitude': basin.lon,
        'ref_area_km2': basin.ref_area_km2,
        **dict.fromkeys(_NAN_METRIC_KEYS, float('nan')),
        'elapsed_sec': round(elapsed, 3),
        'status': '',
    }
    if save_geometries:
        record['del_geometry_wkt'] = None

    if res is not None:
        props = res['properties']
        del_area = float(props['area_km2'])
        del_geom = shape(res['geometry'])
        ref_geom = shapely.wkt.loads(basin.ref_wkt) if basin.ref_wkt else None
        iou, dice, bias, abs_err = compute_iou_and_metrics(
            del_geom, ref_geom, basin.ref_area_km2, del_area
        )
        iou_r, dice_r = round_finite(iou, 4), round_finite(dice, 4)
        snap_m = float(props['outlet']['snap_distance_m'])
        record.update(
            del_area_km2=del_area,
            iou=iou_r,
            dice=dice_r,
            iou_unconditional=iou_r,
            dice_unconditional=dice_r,
            area_bias_pct=round_finite(bias, 2),
            abs_area_err_pct=round_finite(abs_err, 2),
            snap_dist_m=round(snap_m, 1),
            tiles_spanned=float(props['tiles_spanned_count']),
            status='SUCCESS',
        )
        if save_geometries:
            record['del_geometry_wkt'] = del_geom.wkt
        return record

    err_str = str(err_msg or '')
    if is_ooc or _is_out_of_coverage_error(err_str):
        record['status'] = f'OUT_OF_COVERAGE: {err_str}'
    else:
        is_hint = (
            'AREA HINT FAILURE' in err_str or 'Area hint mismatch' in err_str
        )
        prefix = 'AREA_HINT_FAILURE' if is_hint else 'DELINEATION_FAILURE'
        record['status'] = f'{prefix}: {err_str}'
        record['iou_unconditional'] = record['dice_unconditional'] = 0.0
    return record


def _evaluate_single_basin(  # noqa: PLR0913
    row_dict: dict[str, Any],
    *,
    tiles_dir: str | None = None,
    gcs_uri: str | None = None,
    cache_dir: str | None = None,
    snap_window_cells: int = 12,
    use_area_hint: bool = True,
    area_tolerance: float = 0.50,
    save_geometries: bool = False,
    dataset_id: str = 'hydrosheds_90m',
    mode: str = 'dem',
    river_network_path: str | None = None,
    river_network: RiverNetwork | None = None,
    delineator: DemDelineator | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Evaluate a single reference basin in a worker process."""
    gauge_id = str(row_dict['gauge_id'])
    lat, lon = float(row_dict['latitude']), float(row_dict['longitude'])
    ref_area = next(
        (
            row_dict[c]
            for c in AREA_COLUMN_CANDIDATES
            if row_dict.get(c) is not None
        ),
        None,
    )
    if ref_area is None:
        raise KeyError(
            f'Row for {gauge_id} missing one of {AREA_COLUMN_CANDIDATES}.'
        )
    basin = _BasinContext(
        gauge_id=gauge_id,
        continent=_clean_str(
            row_dict.get('continent', row_dict.get('dataset')), 'Unknown'
        ),
        hemisphere=_clean_str(
            row_dict.get('hemisphere'), get_quadrant(lat, lon)
        ),
        size_tier=_clean_str(row_dict.get('size_tier'), 'Unknown'),
        lat=lat,
        lon=lon,
        ref_area_km2=float(ref_area),
        ref_wkt=_clean_str(row_dict.get('geometry_wkt'), '').strip(),
    )
    resolved_ds = resolve_dem_dataset(dataset_id)
    active_delineator = (
        delineator
        if delineator is not None
        else _get_worker_delineator(tiles_dir, gcs_uri, cache_dir, resolved_ds)
    )
    params = _DelineationParams(
        snap_window_cells=snap_window_cells,
        use_area_hint=use_area_hint,
        area_tolerance=area_tolerance,
        mode=mode,
        river_network_path=river_network_path,
        river_network=river_network,
    )
    before = set(active_delineator.created_cache_files)
    t0 = time.time()
    outcome = _run_delineation_for_basin(
        active_delineator, resolved_ds, basin, params
    )
    record = _build_basin_record(
        basin,
        outcome,
        elapsed=time.time() - t0,
        save_geometries=save_geometries,
    )
    return record, [
        str(p) for p in active_delineator.created_cache_files - before
    ]


def _med_and_pct80(series: pd.Series) -> tuple[float, float]:
    clean = series.dropna()
    if clean.empty:
        return float('nan'), float('nan')
    return (
        float(clean.median()),
        float((clean >= _IOU_THRESHOLD_80).mean() * _PCT_MAX),
    )


def print_summary_table(
    df: pd.DataFrame, group_title: str, group_col: str
) -> None:
    """Print formatted unconditional and conditional metrics by group."""
    if group_col not in df.columns or df.empty:
        return
    rows: list[list[str]] = []
    for group_val, grp in df.groupby(group_col):
        is_succ = grp['status'] == 'SUCCESS'
        is_ooc = grp['status'].str.startswith('OUT_OF_COVERAGE')
        in_cov = grp[~is_ooc]
        u_med, u_80 = _med_and_pct80(
            in_cov['iou'].where(in_cov['status'] == 'SUCCESS', 0.0)
        )
        c_med, c_80 = _med_and_pct80(grp.loc[is_succ, 'iou'])
        rows.append(
            [
                str(group_val),
                (
                    f'n={len(grp):4d} (in_cov={len(in_cov):4d}, '
                    f'succ={int(is_succ.sum()):4d}, '
                    f'fail={int((~is_succ & ~is_ooc).sum()):3d})'
                ),
                f'uncond med IoU={u_med:.3f} (>=0.80: {u_80:5.1f}%)',
                f'cond med IoU={c_med:.3f} (>=0.80: {c_80:5.1f}%)',
            ]
        )
    lines = render_ascii_table(
        ('Group', 'Counts', 'Unconditional', 'Conditional'),
        rows,
        title=group_title,
        right_align=set(),
    )
    sys.stdout.write('\n' + '\n'.join(lines) + '\n')


def _iou_dice_summary(
    iou_s: pd.Series, dice_s: pd.Series, prefix: str
) -> dict[str, float]:
    """Compute central tendencies, thresholds, and lower tail for IoU/Dice."""
    c_iou, c_dice = iou_s.dropna(), dice_s.dropna()
    has_i, has_d, nan = not c_iou.empty, not c_dice.empty, float('nan')
    p80 = (
        float((c_iou >= _IOU_THRESHOLD_80).mean() * _PCT_MAX) if has_i else nan
    )
    p90 = (
        float((c_iou >= _IOU_THRESHOLD_90).mean() * _PCT_MAX) if has_i else nan
    )
    return {
        f'{prefix}_median_iou': float(c_iou.median()) if has_i else nan,
        f'{prefix}_mean_iou': float(c_iou.mean()) if has_i else nan,
        f'{prefix}_median_dice': float(c_dice.median()) if has_d else nan,
        f'{prefix}_mean_dice': float(c_dice.mean()) if has_d else nan,
        f'{prefix}_pct_iou_80': p80,
        f'{prefix}_pct_iou_90': p90,
        **{
            f'{prefix}_iou_{k}': v
            for k, v in percentile_ladder(c_iou, _IOU_TAIL_QS).items()
        },
    }


def _write_summary_stdout(
    res_df: pd.DataFrame,
    summary: dict[str, Any],
    tails: dict[str, str],
    total_time: float,
) -> None:
    """Write formatted benchmark summary lines to stdout."""
    s = summary
    in_cov_n, succ_n, total_n, fail_n, ooc_n = (
        s['in_coverage_basins'],
        s['successful_basins'],
        s['total_basins'],
        s['area_hint_failure_basins'],
        s['out_of_coverage_basins'],
    )
    lines = [
        '\n' + '=' * 108,
        'GLOBAL CATCHMENT DELINEATION BENCHMARK RESULTS',
        '=' * 108,
        f'Total Basins Evaluated       : {total_n}',
        f'Total Wall-Clock Time        : {total_time:.1f}s',
        f'In-Coverage Basins           : {in_cov_n} / {total_n}',
        f'  Successful Delineations    : {succ_n} / {in_cov_n}',
        f'  In-Coverage Failures (0.0) : {fail_n} / {in_cov_n}',
        f'Out-of-Coverage Basins       : {ooc_n} / {total_n}',
    ]
    uncond_hdr = (
        'UNCONDITIONAL IN-COVERAGE METRICS '
        '(In-Coverage Failures Assigned IoU=0.0, Dice=0.0)'
    )
    cond_hdr = 'CONDITIONAL SUCCESS METRICS (status == SUCCESS only)'
    for prefix, label, count, heading in (
        ('unconditional', 'Unconditional', in_cov_n, uncond_hdr),
        ('conditional', 'Conditional', succ_n, cond_hdr),
    ):
        if count <= 0:
            continue
        lines.append(f'\n--- {heading} ---')
        for key, title, fmt, suffix in _METRIC_ROWS:
            val = (
                tails[prefix]
                if key == 'tail'
                else f'{s[f"{prefix}_{key}"]:{fmt}}{suffix}'
            )
            lines.append(f'{f"{label} {title}":29s}: {val}')
        if prefix == 'conditional':
            lines.append(
                f'{"Conditional Abs Area Err (%)":29s}: {tails["area"]}'
            )

    sys.stdout.write('\n'.join(lines) + '\n')
    for col, title in (
        ('continent', 'PERFORMANCE BY CONTINENT / DATASET'),
        ('hemisphere', 'PERFORMANCE BY HEMISPHERE QUADRANT'),
        ('size_tier', 'PERFORMANCE BY BASIN SIZE TIER'),
    ):
        print_summary_table(res_df, title, col)
    sys.stdout.write('=' * 108 + '\n')


def summarize_results(
    res_df: pd.DataFrame, total_time: float = 0.0
) -> dict[str, Any]:
    """Compute and print unconditional and conditional success metrics."""
    is_success = res_df['status'] == 'SUCCESS'
    is_ooc = res_df['status'].str.startswith('OUT_OF_COVERAGE')
    in_cov_df, valid_df = res_df[~is_ooc], res_df[is_success]

    in_cov_succ = in_cov_df['status'] == 'SUCCESS'
    uncond_iou = in_cov_df['iou'].where(in_cov_succ, 0.0)
    uncond_dice = in_cov_df['dice'].where(in_cov_succ, 0.0)
    cond_iou = valid_df['iou'].dropna()
    cond_area = valid_df['abs_area_err_pct'].dropna()
    area_tail = percentile_ladder(cond_area, _AREA_TAIL_QS)

    summary: dict[str, Any] = {
        'total_basins': len(res_df),
        'in_coverage_basins': len(in_cov_df),
        'successful_basins': int(is_success.sum()),
        'area_hint_failure_basins': int((~is_success & ~is_ooc).sum()),
        'out_of_coverage_basins': int(is_ooc.sum()),
        **_iou_dice_summary(uncond_iou, uncond_dice, 'unconditional'),
        **_iou_dice_summary(cond_iou, valid_df['dice'].dropna(), 'conditional'),
        'conditional_median_abs_area_err_pct': area_tail['p50'],
        **{
            f'conditional_abs_area_err_pct_{k}': v for k, v in area_tail.items()
        },
    }
    fmt = format_percentile_tail
    tails = {
        'unconditional': fmt(uncond_iou, _IOU_TAIL_QS, precision=3),
        'conditional': fmt(cond_iou, _IOU_TAIL_QS, precision=3),
        'area': fmt(cond_area, _AREA_TAIL_QS, precision=1, suffix='%'),
    }
    _write_summary_stdout(res_df, summary, tails, total_time=total_time)
    return summary


def _export_benchmark_outputs(
    df: pd.DataFrame,
    res_df: pd.DataFrame,
    output_path: str | Path | None,
    export_redelineated_path: str | Path | None,
) -> None:
    """Persist benchmark results and optional redelineated cascade dataset."""
    if output_path:
        out_p = Path(output_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix == '.parquet':
            res_df.to_parquet(out_p, index=False)
        else:
            res_df.to_csv(out_p, index=False)
    if export_redelineated_path:
        redel_p = Path(export_redelineated_path).expanduser().resolve()
        redel_p.parent.mkdir(parents=True, exist_ok=True)
        cascade_df = df.reset_index(drop=True).copy()
        cascade_df['geometry_wkt'] = res_df['del_geometry_wkt'].to_numpy()
        cascade_df['delineation_status'] = res_df['status'].to_numpy()
        cascade_df.to_parquet(redel_p, index=False)


def _evaluate_basins(  # noqa: PLR0913
    rows: list[dict[str, Any]],
    workers: int,
    eval_kwargs: dict[str, Any],
    preloaded_net: RiverNetwork | None,
    *,
    created_files: set[Path],
    delineator: DemDelineator | None = None,
) -> list[dict[str, Any]]:
    """Run basin evaluations in-process (workers<=1) or via spawn pool."""
    total = len(rows)

    def _on_result(done: int, pair: tuple[dict[str, Any], list[str]]) -> None:
        created_files.update(Path(p) for p in pair[1])
        if done % _PROGRESS_INTERVAL == 0 or done == total:
            sys.stdout.write(
                f'Progress: [{done}/{total}] basins evaluated '
                f'({done / total * _PCT_MAX:.1f}%)\n'
            )

    pairs = run_spawn_pool(
        rows,
        _evaluate_single_basin,
        workers=workers,
        worker_kwargs=eval_kwargs,
        serial_fn=lambda row: _evaluate_single_basin(
            row,
            river_network=preloaded_net,
            delineator=delineator,
            **eval_kwargs,
        ),
        initializer=_init_worker_state,
        initargs=(preloaded_net,),
        on_result=_on_result,
    )
    return [item for item, _ in pairs]


def run_benchmark(  # noqa: PLR0913
    dataset_path: str | Path,
    tiles_dir: str | Path | None = None,
    *,
    gcs_uri: str | None = None,
    cache_dir: str | Path | None = None,
    samples: int | None = None,
    continents: list[str] | None = None,
    size_tiers: list[str] | None = None,
    workers: int = 8,
    output_path: str | Path | None = None,
    snap_window_cells: int = 12,
    clean_cache: bool = False,
    use_area_hint: bool = True,
    area_tolerance: float = 0.50,
    save_geometries: bool = False,
    export_redelineated_dataset_path: str | Path | None = None,
    dataset: str | DemDataset = HYDROSHEDS_90M,
    mode: str = 'dem',
    river_network_path: str | Path | None = None,
) -> pd.DataFrame:
    """Execute catchment delineation benchmark on an explicit dataset."""
    if mode not in _VALID_MODES:
        raise ValueError(f'Unsupported mode {mode!r}; expected dem or hybrid.')
    if mode == 'hybrid' and not river_network_path:
        raise ValueError('river_network_path is required when mode="hybrid".')
    save_geometries = save_geometries or (
        export_redelineated_dataset_path is not None
    )
    resolved_ds = resolve_dem_dataset(dataset)
    delineator = DemDelineator(
        tiles_dir=tiles_dir,
        gcs_uri=gcs_uri,
        cache_dir=cache_dir,
        dataset=resolved_ds,
    )
    created_files: set[Path] = set()
    try:
        df, _ = load_benchmark_parquet(dataset_path)
        region_col = 'continent' if 'continent' in df.columns else 'dataset'
        df = filter_and_sample_benchmark_df(
            df,
            regions=continents,
            size_tiers=size_tiers,
            samples=samples,
            region_col=region_col,
        )
        if delineator.gcs_uri is not None:
            if delineator.dataset_cache_dir is None:
                raise ValueError('cache_dir required for GCS DEM tiles.')
            coords = zip(
                df['latitude'].astype(float),
                df['longitude'].astype(float),
                strict=True,
            )
            created_files.update(
                precache_tiles_for_coords(
                    coords,
                    cache_dir=delineator.dataset_cache_dir,
                    gcs_uri=delineator.gcs_uri,
                    dataset=resolved_ds,
                )
            )
        net_str = str(river_network_path) if river_network_path else None
        preloaded_net = (
            _get_cached_river_network(net_str, resolved_ds.id)
            if mode == 'hybrid' and net_str is not None
            else None
        )
        t_dir = str(delineator.tiles_dir) if delineator.tiles_dir else None
        c_dir = str(delineator.cache_dir) if delineator.cache_dir else None
        eval_kwargs: dict[str, Any] = {
            'tiles_dir': t_dir,
            'gcs_uri': delineator.gcs_uri,
            'cache_dir': c_dir,
            'snap_window_cells': snap_window_cells,
            'use_area_hint': use_area_hint,
            'area_tolerance': area_tolerance,
            'save_geometries': save_geometries,
            'dataset_id': resolved_ds.id,
            'mode': mode,
            'river_network_path': net_str,
        }
        t0 = time.time()
        results = _evaluate_basins(
            df.to_dict(orient='records'),
            workers,
            eval_kwargs,
            preloaded_net,
            created_files=created_files,
            delineator=delineator if workers <= 1 else None,
        )
        res_df = pd.DataFrame(results)
        summarize_results(res_df, total_time=time.time() - t0)
        _export_benchmark_outputs(
            df, res_df, output_path, export_redelineated_dataset_path
        )
        return res_df
    finally:
        delineator.close_tile_cache()
        _reset_worker_delineator()
        if clean_cache:
            created_files.update(delineator.created_cache_files)
            delineator.created_cache_files.update(created_files)
            delineator.clean_created_cache()


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the catchment delineation benchmark."""
    parser = argparse.ArgumentParser(
        prog='python -m benchmarks.catchment_delineation',
        description='Run global catchment delineation benchmark.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add('--dataset', required=True, help='Reference Parquet or gs:// URI.')
    add('--dem', default='hydrosheds_90m', help='DEM dataset id or alias.')
    add('--mode', choices=('dem', 'hybrid'), default='dem', help='Mode.')
    add('--river-network-path', default=None, help='River network (hybrid).')
    add('--tiles-dir', default=None, help='Local DEM .npy dir or gs:// URI.')
    add('--gcs-uri', default=None, help='GCS URI containing DEM .npy tiles.')
    add('--cache-dir', default=None, help='Local cache dir for GCS DEM tiles.')
    add('--samples', type=positive_int, default=None, help='Subsample size.')
    add('--continents', nargs='+', default=None, help='Filter continents.')
    add('--size-tiers', nargs='+', default=None, help='Filter size tiers.')
    add('--workers', type=positive_int, default=8, help='Worker processes.')
    add('--output', default=None, help='Output path (.csv or .parquet).')
    add('--snap-window', type=non_negative_int, default=12, help='Snap cells.')
    add('--clean-cache', action='store_true', help='Delete downloaded tiles.')
    add('--no-area-hint', action='store_true', help='Disable area hint snap.')
    add('--area-tolerance', type=positive_float, default=0.5, help='Area tol.')
    add('--save-geometries', action='store_true', help='Save del_geometry_wkt.')
    add('--export-redelineated-dataset', default=None, help='Cascade Parquet.')
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the catchment delineation benchmark CLI."""
    configure_worker_env()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.mode == 'hybrid' and not args.river_network_path:
        parser.error(
            '--river-network-path is required when --mode hybrid is used.'
        )
    has_tiles, has_gcs = bool(args.tiles_dir), bool(args.gcs_uri)
    if not has_tiles and not has_gcs:
        parser.error('Either --tiles-dir or --gcs-uri must be provided.')
    if has_tiles and has_gcs:
        parser.error('Provide either --tiles-dir or --gcs-uri, not both.')
    if (has_gcs or is_gcs_path(args.tiles_dir)) and not args.cache_dir:
        parser.error('--cache-dir is required when using a GCS DEM tile URI.')

    run_benchmark(
        dataset_path=args.dataset,
        tiles_dir=args.tiles_dir,
        gcs_uri=args.gcs_uri,
        cache_dir=args.cache_dir,
        samples=args.samples,
        continents=args.continents,
        size_tiers=args.size_tiers,
        workers=args.workers,
        output_path=args.output,
        snap_window_cells=args.snap_window,
        clean_cache=args.clean_cache,
        use_area_hint=not args.no_area_hint,
        area_tolerance=args.area_tolerance,
        save_geometries=args.save_geometries,
        export_redelineated_dataset_path=args.export_redelineated_dataset,
        dataset=args.dem,
        mode=args.mode,
        river_network_path=args.river_network_path,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
