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

"""CLI utility to build river network pyramids for the web UI and MaaS."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import fnmatch
import json
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from frontend._common import atomic_write_text
from frontend.maas_pyramids import (
    build_all_pyramids,
    resolve_riveratlas_vector_files,
    validate_shapefile_sidecars,
)
from frontend.river_indexer import reach_to_ui_feature
from openhydronet.maas.config import PROVIDERS, normalize_requested_models
from openhydronet.multimet.catchment_delineation.hydrography import RiverNetwork
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
    validate_regular_file,
    validate_safe_directory,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from shapely.geometry.base import BaseGeometry

    from openhydronet.multimet.catchment_delineation.hydrography import Reach

logger = logging.getLogger(__name__)

_GEOJSON_PYRAMIDS_SUBDIR: str = 'global_pyramids'
_HYDROATLAS_Z2_MIN_ORDER: int = 8
_HYDROATLAS_Z4_MIN_ORDER: int = 7
_MERIT_Z2_MIN_ORDER: int = 7
_MERIT_Z4_MIN_ORDER: int = 6
_Z2_SIMPLIFY_TOL_DEG: float = 0.02
_Z4_SIMPLIFY_TOL_DEG: float = 0.008
_EXIT_IO_ERROR: int = 1
_EXIT_USAGE_ERROR: int = 2


def _with_geometry(reach: Reach, geometry: BaseGeometry) -> Reach:
    """Return a copy of `reach` with `geometry` replaced before GeoJSON dump."""
    if dataclasses.is_dataclass(reach) and not isinstance(reach, type):
        return dataclasses.replace(reach, geometry=geometry)
    cloned = copy.copy(reach)
    cloned.geometry = geometry
    return cloned


def build_pyramid_geojson(
    network: RiverNetwork,
    *,
    min_stream_order: int,
    simplify_tolerance_deg: float,
) -> dict[str, Any]:
    """Extract reaches with `stream_order >= min_stream_order` and simplify.

    Simplifies each reach geometry before serialization so `shapely.mapping`
    runs only once per reach.

    Args:
        network: Loaded `RiverNetwork` source.
        min_stream_order: Minimum Strahler stream order to retain.
        simplify_tolerance_deg: Douglas-Peucker tolerance in degrees.

    Returns:
        GeoJSON `FeatureCollection` dictionary.
    """
    reaches = network.query_reaches(
        bbox=(-180.0, -85.0, 180.0, 85.0),
        min_stream_order=min_stream_order,
    )
    features = []
    for reach in reaches:
        target = reach
        if simplify_tolerance_deg > 0 and reach.geometry is not None:
            simp = reach.geometry.simplify(
                simplify_tolerance_deg, preserve_topology=True
            )
            if not simp.is_empty:
                target = _with_geometry(reach, simp)
        features.append(reach_to_ui_feature(target))
    return {'type': 'FeatureCollection', 'features': features}


def _write_geojson_pyramids(
    network: RiverNetwork,
    output_dir: Path,
    *,
    prefix: str,
    z2_min_order: int,
    z4_min_order: int,
) -> dict[str, int]:
    """Build and atomically write `z2` and `z4` GeoJSON overview pyramids."""
    resolved_dir = assert_no_symlink_components(
        output_dir, label='geojson output directory'
    )
    resolved_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for suffix, min_order, tol in (
        ('z2', z2_min_order, _Z2_SIMPLIFY_TOL_DEG),
        ('z4', z4_min_order, _Z4_SIMPLIFY_TOL_DEG),
    ):
        payload = build_pyramid_geojson(
            network,
            min_stream_order=min_order,
            simplify_tolerance_deg=tol,
        )
        filename = f'{prefix}_{suffix}.geojson'
        dest = atomic_write_text(
            resolved_dir / filename,
            json.dumps(payload, allow_nan=False),
            suffix='.geojson',
        )
        n_feats = len(payload['features'])
        counts[filename] = n_feats
        logger.info('Wrote %s (%d features)', dest, n_feats)
    return counts


def _validate_existing_dir(path: Path, *, label: str) -> Path:
    """Validate `path` has no symlink components and exists as a directory."""
    resolved = assert_no_symlink_components(path, label=label)
    if not resolved.is_dir():
        raise FileNotFoundError(
            f'{label} does not exist or is not a directory: {resolved}'
        )
    return resolved


def _validate_merit_rivers_dir(path: Path) -> Path:
    """Validate `merit_rivers_dir`, rejecting symlinked subdirs & shapefiles."""
    resolved = _validate_existing_dir(path, label='merit_rivers_dir')
    for root, dirs, files in os.walk(resolved, followlinks=False):
        root_path = Path(root)
        for dirname in sorted(dirs):
            subdir = root_path / dirname
            if is_link_or_junction(subdir):
                raise ValueError(
                    'merit_rivers_dir must not contain symlinked subdirectory: '
                    f'{subdir}'
                )
        for fname in sorted(files):
            if fnmatch.fnmatch(fname.lower(), 'riv_pfaf_*.shp'):
                validate_shapefile_sidecars(
                    root_path / fname, label='MERIT-Basins shapefile'
                )
    return resolved


def _validate_river_source(path: Path, *, label: str) -> Path:
    """Validate a RiverATLAS / HydroRIVERS file, `.gdb`, or shapefile dir."""
    resolved = assert_no_symlink_components(path, label=label)
    resolve_riveratlas_vector_files(resolved)
    return resolved


def run_build(
    *,
    output_dir: Path,
    river_networks_dir: Path | None = None,
    models: Sequence[str] = ('glofas', 'geoglows'),
    hydrorivers_shp: Path | None = None,
    merit_rivers_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate inputs and build MaaS `.npz` and/or UI GeoJSON pyramids.

    MaaS `.npz` pyramids are written in the canonical subdirectory layout
    (`glofas_v4/`, `geoglows_v2/`, `floodhub/`) discovered by
    `frontend.maas_networks`. UI GeoJSON pyramids are written under
    `output_dir / 'global_pyramids'` matching `frontend.river_indexer`.

    Args:
        output_dir: Explicit safe destination directory.
        river_networks_dir: Optional directory containing MaaS source networks.
        models: Sequence of MaaS models to build when `river_networks_dir` is
            provided (`'glofas'`, `'geoglows'`, `'floodhub'`).
        hydrorivers_shp: Optional path to CC-BY-4.0 RiverATLAS v1.0
            (`.gpkg`/`.geoparquet`/`.parquet`/`.gdb`/`.shp` or directory) or
            `HydroRIVERS_v10.shp` (`--riveratlas-path` / `--hydrorivers-shp`).
        merit_rivers_dir: Optional directory of MERIT-Basins river shapefiles.

    Returns:
        Summary dictionary with `'maas'` (model -> per-level polyline counts)
        and `'geojson'` (filename -> feature count).

    Raises:
        ValueError: If no source is supplied, paths fail safety checks, or
            `models` contains unknown model identifiers.
        FileNotFoundError: If a required source file or directory is missing.
    """
    if (
        river_networks_dir is None
        and hydrorivers_shp is None
        and merit_rivers_dir is None
    ):
        raise ValueError(
            'At least one source flag is required: --river-networks-dir, '
            '--riveratlas-path (or --hydrorivers-shp), or --merit-rivers-dir.'
        )

    resolved_out = validate_safe_directory(output_dir, label='output_dir')
    resolved_rn = (
        _validate_existing_dir(river_networks_dir, label='river_networks_dir')
        if river_networks_dir is not None
        else None
    )
    resolved_hr = (
        _validate_river_source(
            hydrorivers_shp, label='--riveratlas-path / --hydrorivers-shp'
        )
        if hydrorivers_shp is not None
        else None
    )
    resolved_merit = (
        _validate_merit_rivers_dir(merit_rivers_dir)
        if merit_rivers_dir is not None
        else None
    )
    normalized_models = (
        normalize_requested_models(models) if resolved_rn is not None else []
    )
    geojson_out = (
        assert_no_symlink_components(
            resolved_out / _GEOJSON_PYRAMIDS_SUBDIR,
            label='geojson output directory',
        )
        if resolved_hr is not None or resolved_merit is not None
        else None
    )
    resolved_out.mkdir(parents=True, exist_ok=True)

    maas_counts: dict[str, list[int]] = {}
    if resolved_rn is not None:
        maas_counts = build_all_pyramids(
            river_networks_dir=resolved_rn,
            output_dir=resolved_out,
            models=normalized_models,
        )
        for model_name, lvl_counts in maas_counts.items():
            logger.info(
                'Built MaaS pyramid %s: %s polylines/level',
                model_name,
                lvl_counts,
            )

    geojson_counts: dict[str, int] = {}
    if geojson_out is not None:
        for src, loader, prefix, z2_ord, z4_ord in (
            (
                resolved_hr,
                RiverNetwork.from_hydrorivers,
                'global_rivers_fast',
                _HYDROATLAS_Z2_MIN_ORDER,
                _HYDROATLAS_Z4_MIN_ORDER,
            ),
            (
                resolved_merit,
                RiverNetwork.from_merit_basins,
                'merit_rivers_fast',
                _MERIT_Z2_MIN_ORDER,
                _MERIT_Z4_MIN_ORDER,
            ),
        ):
            if src is not None:
                geojson_counts.update(
                    _write_geojson_pyramids(
                        loader(src),
                        geojson_out,
                        prefix=prefix,
                        z2_min_order=z2_ord,
                        z4_min_order=z4_ord,
                    )
                )

    return {'maas': maas_counts, 'geojson': geojson_counts}


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    valid_models = ','.join(
        m for m in ('glofas', 'geoglows', 'floodhub') if m in PROVIDERS
    )
    parser = argparse.ArgumentParser(
        description=(
            'Build z2/z4 GeoJSON and MaaS .npz river pyramids for OpenHydroNet.'
        ),
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Explicit safe output directory for pyramid files.',
    )
    parser.add_argument(
        '--river-networks-dir',
        type=Path,
        default=None,
        help='Optional directory containing glofas_v4/, geoglows_v2/, etc.',
    )
    parser.add_argument(
        '--models',
        type=str,
        default='glofas,geoglows',
        help=(
            f'Comma-separated MaaS models (valid: {valid_models}) when '
            '--river-networks-dir is set.'
        ),
    )
    parser.add_argument(
        '--hydrorivers-shp',
        '--riveratlas-path',
        dest='hydrorivers_shp',
        type=Path,
        default=None,
        help=(
            'Optional path to CC-BY-4.0 RiverATLAS v1.0 (.gpkg/.gdb/.shp or '
            'directory) or HydroRIVERS_v10.shp.'
        ),
    )
    parser.add_argument(
        '--merit-rivers-dir',
        type=Path,
        default=None,
        help='Optional path to MERIT-Basins river shapefiles directory.',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Build UI GeoJSON and MaaS `.npz` river pyramids from CLI arguments."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s %(name)s: %(message)s',
    )
    args = _build_parser().parse_args(argv)
    models = [m.strip() for m in args.models.split(',') if m.strip()]
    try:
        summary = run_build(
            output_dir=args.output_dir,
            river_networks_dir=args.river_networks_dir,
            models=models,
            hydrorivers_shp=args.hydrorivers_shp,
            merit_rivers_dir=args.merit_rivers_dir,
        )
    except (ValueError, TypeError) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_USAGE_ERROR
    except OSError as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_IO_ERROR

    logger.info(
        'Completed pyramid build: maas=%s geojson=%s',
        summary['maas'],
        summary['geojson'],
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
