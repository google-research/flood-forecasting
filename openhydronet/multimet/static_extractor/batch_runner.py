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

"""Multi-dataset batch runner for Caravan static attribute extraction."""

from __future__ import annotations

import argparse
import contextlib
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pandas as pd
from tqdm.auto import tqdm

from openhydronet.multimet.static_extractor._cli_common import (
    CliHelpFormatter,
    add_extractor_args,
    extractor_kwargs_from_args,
    setup_logging,
    validate_extractor_args,
)
from openhydronet.multimet.static_extractor.climate import normalize_zarr_uris
from openhydronet.multimet.static_extractor.config import (
    CARAVAN_CLIMATE_INDICES,
    validate_era5_source_spec,
)
from openhydronet.multimet.static_extractor.extractor import (
    StaticAttributesExtractor,
)
from openhydronet.multimet.utils.gcs import (
    gcs_path_exists,
    is_gcs_path,
    normalize_gcs_path,
    sync_gcs_directory,
    upload_to_gcs,
)
from openhydronet.multimet.utils.geometry import find_all_dataset_dirs
from openhydronet.multimet.utils.storage import cleanup_created_paths
from openhydronet.utils.file_paths import (
    atomic_write_path,
    validate_safe_path_segment,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

CARAVAN_TABLE_COLUMNS: Final[frozenset[str]] = CARAVAN_CLIMATE_INDICES | {
    'gauge_lat',
    'gauge_lon',
}
_GENERIC_GCS_PARENT_SUFFIXES: Final[frozenset[str]] = frozenset(
    {'shapefiles', 'shapefiles-rederived', 'data'}
)
_MIN_QUALIFIED_PARTS: Final[int] = 2


def _validate_dataset_name(name: str) -> str:
    """Validate that a dataset or staging folder name is a safe segment."""
    return validate_safe_path_segment(name, label='dataset name')


def _safe_child_dir(base_dir: Path, child_name: str) -> Path:
    """Resolve ``base_dir / child_name`` after verifying containment."""
    safe_name = _validate_dataset_name(child_name)
    resolved_base = base_dir.expanduser().resolve()
    target = (resolved_base / safe_name).resolve()
    if not target.is_relative_to(resolved_base):
        raise ValueError(
            f'Refusing to access {safe_name!r} outside {resolved_base}: '
            f'{target}'
        )
    return target


def _normalize_gauge_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a shallow copy of ``df`` with a string ``gauge_id`` index."""
    out = df.copy()
    out.index = out.index.astype(str)
    out.index.name = 'gauge_id'
    return out


def _read_attr_csv(path: Path) -> pd.DataFrame:
    """Read an attributes CSV preserving string gauge IDs and leading zeros."""
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, index_col=0, dtype={0: str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    return _normalize_gauge_index(df)


def _write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to ``path`` atomically as CSV."""
    with atomic_write_path(path) as tmp_path:
        df.to_csv(tmp_path)


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to ``path`` atomically as Parquet with string index."""
    df_out = _normalize_gauge_index(df)
    with atomic_write_path(path) as tmp_path:
        df_out.to_parquet(tmp_path)


def export_subdataset_partitioned_files(
    df: pd.DataFrame,
    ds_name: str,
    output_sub_dir: Path,
) -> dict[str, Path]:
    """Export extracted attributes into HydroATLAS, Caravan, and Parquet."""
    _validate_dataset_name(ds_name)
    output_sub_dir.mkdir(parents=True, exist_ok=True)
    df_work = _normalize_gauge_index(df)

    caravan_cols = [c for c in df_work.columns if c in CARAVAN_TABLE_COLUMNS]
    hydro_cols = [c for c in df_work.columns if c not in caravan_cols]
    sorted_hydro = sorted(hydro_cols, key=lambda c: (c != 'basin_area', c))

    df_hydro = df_work[sorted_hydro].sort_index()
    df_caravan = df_work[sorted(caravan_cols)].sort_index()

    hydro_path = output_sub_dir / f'attributes_hydroatlas_{ds_name}.csv'
    caravan_path = output_sub_dir / f'attributes_caravan_{ds_name}.csv'
    parquet_path = output_sub_dir / f'attributes_{ds_name}.parquet'

    _write_csv_atomic(df_hydro, hydro_path)
    _write_csv_atomic(df_caravan, caravan_path)
    _write_parquet_atomic(df_hydro.join(df_caravan, how='outer'), parquet_path)

    return {
        'hydroatlas': hydro_path,
        'caravan': caravan_path,
        'parquet': parquet_path,
    }


def _stage_and_discover_dir(
    dir_spec: str,
    *,
    is_parent: bool,
    staging_cache_dir: Path | None,
) -> dict[str, Path]:
    """Stage an optional GCS directory and discover dataset vector files."""
    if is_gcs_path(dir_spec):
        if staging_cache_dir is None:
            kind = 'parent' if is_parent else 'input'
            raise ValueError(
                'staging_cache_dir (--staging-dir) must be provided when '
                f'{kind} directories use gs:// URIs.'
            )
        normalized = normalize_gcs_path(dir_spec).rstrip('/')
        if is_parent:
            parts = [
                p
                for p in normalized.split('/')
                if p and p not in {'gs:', 'gcs:'}
            ]
            if (
                len(parts) >= _MIN_QUALIFIED_PARTS
                and parts[-1] in _GENERIC_GCS_PARENT_SUFFIXES
            ):
                child_name = f'{parts[-2]}_{parts[-1]}'
            else:
                child_name = parts[-1] if parts else 'parent'
        else:
            child_name = normalized.split('/')[-1]
        staged_target = _safe_child_dir(Path(staging_cache_dir), child_name)
        local_dir = sync_gcs_directory(normalized, staged_target)
    else:
        local_dir = Path(dir_spec)

    if not local_dir.is_dir():
        label = 'Parent directory' if is_parent else 'Input directory'
        raise FileNotFoundError(
            f'{label} does not exist or is not a directory: {local_dir}'
        )

    found = find_all_dataset_dirs(local_dir)
    if not found:
        raise FileNotFoundError(f'No vector polygon file found in {local_dir}')
    for ds_key in found:
        _validate_dataset_name(ds_key)
    return found


def _register_dataset(
    dataset_map: dict[str, Path], ds_key: str, path: Path
) -> None:
    """Insert ``ds_key -> path``, warning on dataset name collisions."""
    if ds_key in dataset_map and dataset_map[ds_key] != path:
        logger.warning(
            'Dataset name collision for %r: overriding %s with %s.',
            ds_key,
            dataset_map[ds_key],
            path,
        )
    dataset_map[ds_key] = path


def discover_datasets(
    parent_dirs: list[str] | None = None,
    input_dirs: list[str] | None = None,
    input_files: list[str] | None = None,
    staging_cache_dir: Path | None = None,
) -> dict[str, Path]:
    """Discover dataset names and their corresponding vector files."""
    dataset_map: dict[str, Path] = {}

    for f_str in input_files or ():
        path = Path(f_str)
        if not path.exists():
            raise FileNotFoundError(f'Input file does not exist: {path}')
        ds_name = _validate_dataset_name(
            path.stem.replace('_basin_shapes', '').replace('_basins', '')
        )
        _register_dataset(dataset_map, ds_name, path)

    for is_parent, dirs in ((False, input_dirs), (True, parent_dirs)):
        for d_str in dirs or ():
            for ds_key, path in _stage_and_discover_dir(
                d_str, is_parent=is_parent, staging_cache_dir=staging_cache_dir
            ).items():
                _register_dataset(dataset_map, ds_key, path)

    return dataset_map


def _load_existing_partitioned(sub_dir: Path, ds_name: str) -> pd.DataFrame:
    """Load complete partitioned outputs if all expected artifacts exist."""
    parquet_file = sub_dir / f'attributes_{ds_name}.parquet'
    hydro_file = sub_dir / f'attributes_hydroatlas_{ds_name}.csv'
    caravan_file = sub_dir / f'attributes_caravan_{ds_name}.csv'
    if not all(
        p.is_file() and p.stat().st_size > 0
        for p in (parquet_file, hydro_file, caravan_file)
    ):
        return pd.DataFrame()
    return _normalize_gauge_index(pd.read_parquet(parquet_file))


def _write_combined_outputs(
    extracted_dfs: dict[str, pd.DataFrame],
    out_dir: Path,
    target_gcs_uri: str | None,
    *,
    partition_outputs: bool,
) -> None:
    """Write combined CSV (and Parquet when partitioned) across datasets."""
    combined_path = out_dir / 'attributes_caravan_combined.csv'
    logger.debug(
        'Combining all %d datasets into %s...',
        len(extracted_dfs),
        combined_path,
    )
    combined_df = pd.concat(
        [_normalize_gauge_index(df) for df in extracted_dfs.values()], axis=0
    )
    _write_csv_atomic(combined_df, combined_path)
    if target_gcs_uri:
        upload_to_gcs(combined_path, target_gcs_uri)
    if partition_outputs:
        combined_parquet = out_dir / 'attributes_combined.parquet'
        _write_parquet_atomic(combined_df, combined_parquet)
        if target_gcs_uri:
            upload_to_gcs(combined_parquet, target_gcs_uri)
        logger.info(
            'Combined CSV & Parquet written (%d rows): %s, %s',
            len(combined_df),
            combined_path.name,
            combined_parquet.name,
        )
    else:
        logger.info(
            'Combined CSV written (%d rows): %s',
            len(combined_df),
            combined_path.name,
        )


def _process_single_dataset(  # noqa: PLR0913 - internal batch worker
    extractor: StaticAttributesExtractor,
    ds_name: str,
    vector_path: Path,
    out_dir: Path,
    target_gcs_uri: str | None,
    *,
    id_column: str,
    min_overlap_threshold: float,
    era5_source: str,
    prefer_gridded_over_hybas: bool,
    workers: int,
    show_progress: bool,
    partition_outputs: bool,
    resume: bool,
    dataset_pbar: tqdm,
) -> pd.DataFrame:
    """Extract or resume static attributes for one dataset."""
    _validate_dataset_name(ds_name)
    sub_dir = (
        _safe_child_dir(out_dir, ds_name) if partition_outputs else out_dir
    )
    sub_dir.mkdir(parents=True, exist_ok=True)
    target_ds_gcs = (
        f'{target_gcs_uri.rstrip("/")}/{ds_name}/'
        if target_gcs_uri and partition_outputs
        else (f'{target_gcs_uri.rstrip("/")}/' if target_gcs_uri else None)
    )

    out_file = (
        None
        if partition_outputs
        else out_dir / f'attributes_caravan_{ds_name}.csv'
    )
    if resume:
        existing_df = (
            _load_existing_partitioned(sub_dir, ds_name)
            if partition_outputs
            else (
                _read_attr_csv(out_file)
                if out_file is not None
                else pd.DataFrame()
            )
        )
        if not existing_df.empty:
            dataset_pbar.set_postfix_str(f'Skipped {ds_name} (already done)')
            return existing_df

    dataset_pbar.set_postfix_str(f'Extracting {ds_name}...')
    t0 = time.time()
    df = extractor.extract_attributes_from_file(
        input_path=vector_path,
        output_csv_path=out_file,
        id_column=id_column,
        min_overlap_threshold=min_overlap_threshold,
        era5_source=era5_source,
        prefer_gridded_over_hybas=prefer_gridded_over_hybas,
        workers=workers,
        show_progress=show_progress,
        dataset_name=ds_name,
    )
    elapsed = time.time() - t0

    if partition_outputs:
        exported = export_subdataset_partitioned_files(
            df=df, ds_name=ds_name, output_sub_dir=sub_dir
        )
        if target_ds_gcs:
            for f_path in exported.values():
                upload_to_gcs(f_path, target_ds_gcs)
        result_df = pd.read_parquet(exported['parquet'])
        result_df.index = result_df.index.astype(str)
    else:
        if target_gcs_uri and out_file is not None:
            upload_to_gcs(out_file, target_gcs_uri)
        result_df = df

    logger.info("Completed '%s': %d basins in %.1fs", ds_name, len(df), elapsed)
    dataset_pbar.set_postfix_str(
        f'Done {ds_name} ({len(df):,} basins, {elapsed:.1f}s)'
    )
    return result_df


def run_batch_extraction(  # noqa: PLR0913 - public batch API
    dataset_map: dict[str, Path],
    output_dir: str | Path,
    gdb_path: str | Path | None = None,
    era5_source: str = 'auto',
    era5_cache_dir: str | Path | None = None,
    *,
    gridded_era5_uri: str | None = None,
    era5_timeseries_zarr: str | Path | Sequence[str | Path] | None = None,
    prefer_gridded_over_hybas: bool = False,
    gcs_gdb_uri: str | None = None,
    gcs_era5_climate_uri: str | None = None,
    no_download: bool = False,
    staging_cache_dir: str | Path | None = None,
    gcs_output_uri: str | None = None,
    id_column: str = 'gauge_id',
    min_overlap_threshold: float = 0.0,
    workers: int = 1,
    combine: bool = False,
    resume: bool = True,
    show_progress: bool = True,
    partition_outputs: bool = False,
    clean_cache: bool = False,
) -> dict[str, pd.DataFrame]:
    """Run static attribute extraction across all discovered datasets."""
    era5_source = validate_era5_source_spec(era5_source) or 'auto'
    is_gcs_output = is_gcs_path(output_dir)
    target_gcs_uri = (
        normalize_gcs_path(output_dir)
        if is_gcs_output
        else (normalize_gcs_path(gcs_output_uri) if gcs_output_uri else None)
    )

    if is_gcs_output:
        if staging_cache_dir is None:
            raise ValueError(
                'staging_cache_dir (--staging-dir) must be provided when '
                'output_dir is a gs:// URI.'
            )
        out_dir = Path(staging_cache_dir) / 'output_csvs'
    else:
        out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if resume and target_gcs_uri and gcs_path_exists(target_gcs_uri):
        logger.debug(
            'Pre-syncing existing extracted files from %s for resume...',
            target_gcs_uri,
        )
        sync_gcs_directory(target_gcs_uri, out_dir)

    cleanup_targets = (
        (gdb_path, era5_cache_dir) if clean_cache and not no_download else ()
    )
    protected_paths = (
        out_dir,
        gridded_era5_uri,
        *dataset_map.values(),
        *(normalize_zarr_uris(era5_timeseries_zarr) or ()),
    )

    with contextlib.ExitStack() as stack:
        if cleanup_targets:
            stack.enter_context(
                cleanup_created_paths(
                    cleanup_targets, protected_paths=protected_paths
                )
            )
        extractor = StaticAttributesExtractor(
            gdb_path=gdb_path,
            era5_source=era5_source,
            era5_cache_dir=era5_cache_dir,
            gridded_era5_uri=gridded_era5_uri,
            era5_timeseries_zarr=era5_timeseries_zarr,
            prefer_gridded_over_hybas=prefer_gridded_over_hybas,
            gcs_gdb_uri=gcs_gdb_uri,
            gcs_era5_climate_uri=gcs_era5_climate_uri,
            no_download=no_download,
        )
        extracted_dfs: dict[str, pd.DataFrame] = {}
        start_all = time.time()
        with tqdm(
            total=len(dataset_map),
            desc='Datasets',
            unit='dataset',
            dynamic_ncols=True,
            disable=not show_progress,
        ) as dataset_pbar:
            for ds_name, vector_path in dataset_map.items():
                extracted_dfs[ds_name] = _process_single_dataset(
                    extractor,
                    ds_name,
                    vector_path,
                    out_dir,
                    target_gcs_uri,
                    id_column=id_column,
                    min_overlap_threshold=min_overlap_threshold,
                    era5_source=era5_source,
                    prefer_gridded_over_hybas=prefer_gridded_over_hybas,
                    workers=workers,
                    show_progress=show_progress,
                    partition_outputs=partition_outputs,
                    resume=resume,
                    dataset_pbar=dataset_pbar,
                )
                dataset_pbar.update(1)

        total_elapsed = time.time() - start_all
        total_basins = sum(len(df) for df in extracted_dfs.values())
        logger.info(
            'Extracted %d basins across %d datasets in %.1fs (output: %s).',
            total_basins,
            len(extracted_dfs),
            total_elapsed,
            target_gcs_uri or out_dir,
        )
        if combine and extracted_dfs:
            _write_combined_outputs(
                extracted_dfs,
                out_dir,
                target_gcs_uri,
                partition_outputs=partition_outputs,
            )
        return extracted_dfs


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments for multi-dataset batch extraction."""
    parser = argparse.ArgumentParser(
        description=(
            'Batch runner for Caravan static attribute extraction across '
            'multiple datasets.'
        ),
        formatter_class=CliHelpFormatter,
    )
    parser.add_argument(
        '--parent-dir',
        '-p',
        action='append',
        nargs='+',
        dest='parent_dirs',
        help=(
            'Parent directory containing dataset subdirectories (local path '
            'or gs://...). Repeatable.'
        ),
    )
    parser.add_argument(
        '--input-dirs',
        '-d',
        nargs='+',
        default=None,
        help='List of dataset directories.',
    )
    parser.add_argument(
        '--input-files',
        '-f',
        nargs='+',
        default=None,
        help='List of specific vector polygon files.',
    )
    add_extractor_args(
        parser,
        include_output_dir=True,
        clean_cache_help=(
            'Delete files and directories newly downloaded or staged in '
            '--gdb-path, --era5-cache-dir, and --staging-dir during this run '
            '(pre-existing local files are preserved).'
        ),
    )
    parser.add_argument(
        '--staging-dir',
        default=None,
        type=str,
        help=(
            'Local directory for staging input shapefiles or output CSVs when '
            'reading from or writing to gs:// URIs.'
        ),
    )
    parser.add_argument(
        '--partition-outputs',
        '-P',
        action='store_true',
        default=False,
        help=(
            'Partition output attributes per subdataset into '
            'attributes_hydroatlas_<ds>.csv, attributes_caravan_<ds>.csv, and '
            'attributes_<ds>.parquet.'
        ),
    )
    parser.add_argument(
        '--gcs-output-uri',
        default=None,
        type=str,
        help=(
            'Optional GCS URI to upload extracted files when --output-dir is '
            'a local path.'
        ),
    )
    parser.add_argument(
        '--clean-staging',
        action='store_true',
        help=(
            'Delete files and directories newly created in --staging-dir '
            'during this run (pre-existing local files are preserved).'
        ),
    )
    parser.add_argument(
        '--combine',
        action='store_true',
        help=(
            'Also save a combined attributes_caravan_combined.csv containing '
            'all processed datasets.'
        ),
    )
    parser.add_argument(
        '--no-resume',
        action='store_false',
        dest='resume',
        default=True,
        help='Do not skip datasets that have already been extracted.',
    )
    parser.add_argument(
        '--no-progress',
        action='store_false',
        dest='show_progress',
        default=True,
        help='Disable interactive progress bars.',
    )
    return validate_extractor_args(parser, parser.parse_args(args))


def _build_cleanup_spec(
    parsed: argparse.Namespace, staging_cache: Path | None
) -> tuple[
    list[str | Path | None],
    list[str | Path | None],
    list[str | Path | None],
]:
    """Compute cache/staging cleanup targets and protected paths."""
    cache_targets: list[str | Path | None] = []
    if parsed.clean_cache and not parsed.no_download:
        cache_targets.extend((parsed.gdb_path, parsed.era5_cache_dir))
    staging_targets: list[str | Path | None] = []
    if parsed.clean_cache or parsed.clean_staging:
        staging_targets.append(staging_cache)

    protected_paths: list[str | Path | None] = [
        parsed.output_dir,
        parsed.gridded_era5_uri,
        *(normalize_zarr_uris(parsed.era5_timeseries_zarr) or ()),
        *(parsed.parent_dirs or ()),
        *(parsed.input_dirs or ()),
        *(parsed.input_files or ()),
    ]
    if parsed.clean_staging and not parsed.clean_cache:
        protected_paths.extend((parsed.gdb_path, parsed.era5_cache_dir))
    return cache_targets, staging_targets, protected_paths


def main(args: Sequence[str] | None = None) -> None:
    """Run multi-dataset Caravan static attribute extraction from the CLI."""
    parsed = parse_args(args)
    setup_logging(verbose=parsed.verbose)

    staging_cache = (
        Path(parsed.staging_dir).expanduser() if parsed.staging_dir else None
    )
    if parsed.parent_dirs:
        parsed.parent_dirs = [
            sub
            for item in parsed.parent_dirs
            for sub in (item if isinstance(item, list) else [item])
        ]
    if (
        not parsed.parent_dirs
        and not parsed.input_dirs
        and not parsed.input_files
    ):
        logger.error(
            'Must provide at least one of --parent-dir, --input-dirs, or '
            '--input-files.'
        )
        sys.exit(1)

    cache_targets, staging_targets, protected_paths = _build_cleanup_spec(
        parsed, staging_cache
    )
    upload_succeeded = False
    try:
        with (
            cleanup_created_paths(
                cache_targets, protected_paths=protected_paths
            ),
            cleanup_created_paths(
                staging_targets,
                protected_paths=protected_paths,
                cleanup_on_error=False,
            ),
        ):
            if parsed.show_progress:
                sys.stdout.write('Discovering dataset polygons...\n')
            dataset_map = discover_datasets(
                parent_dirs=parsed.parent_dirs,
                input_dirs=parsed.input_dirs,
                input_files=parsed.input_files,
                staging_cache_dir=staging_cache,
            )
            if not dataset_map:
                logger.error(
                    'No valid dataset vector files found matching provided '
                    'paths.'
                )
                sys.exit(1)

            if parsed.show_progress:
                names = ', '.join(sorted(dataset_map))
                sys.stdout.write(
                    f'Found {len(dataset_map)} datasets to process: {names}\n\n'
                )

            t0 = time.time()
            extracted_dfs = run_batch_extraction(
                dataset_map=dataset_map,
                output_dir=parsed.output_dir,
                **extractor_kwargs_from_args(parsed),
                staging_cache_dir=staging_cache,
                gcs_output_uri=parsed.gcs_output_uri,
                id_column=parsed.id_column,
                min_overlap_threshold=parsed.min_overlap_threshold,
                workers=parsed.workers,
                combine=parsed.combine,
                resume=parsed.resume,
                show_progress=parsed.show_progress,
                partition_outputs=parsed.partition_outputs,
                clean_cache=False,
            )
            upload_succeeded = True
            if parsed.show_progress:
                elapsed = time.time() - t0
                total_basins = sum(len(df) for df in extracted_dfs.values())
                dest = parsed.gcs_output_uri or parsed.output_dir
                sys.stdout.write(
                    f'\nExtracted {total_basins:,} basins across '
                    f'{len(extracted_dfs)} datasets in {elapsed:.1f}s -> '
                    f'{dest}\n'
                )
    finally:
        if not upload_succeeded and staging_targets:
            logger.warning(
                'Skipping staging cleanup because extraction or upload did '
                'not complete; local staged files preserved.'
            )


if __name__ == '__main__':
    main()
