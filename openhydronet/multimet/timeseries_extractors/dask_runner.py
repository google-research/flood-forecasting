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

"""Massively parallel Dask runner for MultiMet meteorological extraction.

Enables distributed extraction across time (days or temporal batches) for
MultiMet products on Dask clusters (Google Cloud, Kubernetes, or local
multi-core machines).

Uses lock-free direct chunk writing to pre-allocated Zarr stores, eliminating
race conditions and scheduler memory bottlenecks.
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dask
import distributed
import geopandas as gpd
import numpy as np
import pandas as pd
import psutil
import shapely.geometry
import tqdm
import xarray as xr
import zarr

from openhydronet.multimet.timeseries_extractors._common import (
    DEFAULT_BBOX_BUFFER_DEGREES,
    add_common_extraction_args,
    parse_product_uri_pairs,
    weights_match_extractor,
)
from openhydronet.multimet.timeseries_extractors.config import (
    DYNAMICAL_PRODUCTS,
    ENSEMBLE_MEMBER_BANDS,
    ENSEMBLE_MEMBER_COUNTS,
    GITHUB_MULTIMET_PACKAGE_URL,
    GITHUB_REPO_URL,
    Product,
)
from openhydronet.multimet.timeseries_extractors.dynamical import (
    DynamicalIMERGExtractor,
)
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    get_archive_spec,
    open_gridded_archive,
    resolve_band_sources,
)
from openhydronet.multimet.timeseries_extractors.runner import (
    PRODUCT_MAP,
    BasinInput,
    configure_gcs_if_needed,
    normalize_product_list,
    parse_cli_data_dirs,
    resolve_product_source_and_uri,
    validate_date_bounds,
)
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
    check_zarr_store_exists,
    join_store_path,
    remove_store_path,
    unique_temp_suffix,
)
from openhydronet.multimet.utils.gcs import configure_gcp_project
from openhydronet.multimet.utils.geometry import load_basin_geometries
from openhydronet.multimet.utils.spatial import slice_coordinates_by_bounds
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from openhydronet.multimet.timeseries_extractors.base import BaseExtractor

logger = logging.getLogger(__name__)

_HRES_WB2_UNAVAILABLE_BANDS: tuple[str, ...] = (
    'hres_surface_net_solar_radiation',
    'hres_surface_net_thermal_radiation',
)
_HRES_OPEN_DATA_RADIATION_START_DATE = pd.Timestamp('2024-03-06')

# Map LocalCluster instances to their managed scratch TemporaryDirectory so
# ``dask-scratch-space/`` is never leaked in the caller's working directory.
_CLUSTER_SCRATCH_DIRS: dict[int, tempfile.TemporaryDirectory[str]] = {}


def _get_active_global_client() -> distributed.Client | None:
    """Return the active global Dask client, or None if none is registered."""
    try:
        return distributed.get_client()
    except ValueError:
        return None


def _close_dask_client(dask_client: distributed.Client) -> None:
    """Close a Dask client, its owned LocalCluster, and its scratch dir."""
    cluster_obj = getattr(dask_client, 'cluster', None)
    try:
        dask_client.close(timeout=5)
    finally:
        if cluster_obj is not None:
            try:
                cluster_obj.close(timeout=5)
            finally:
                scratch_dir = _CLUSTER_SCRATCH_DIRS.pop(id(cluster_obj), None)
                if scratch_dir is not None:
                    scratch_dir.cleanup()


def _resolve_memory_limit(
    memory_limit: str | float | None,
    n_workers: int,
) -> tuple[str | float, str]:
    """Normalize per-worker memory limit and return ``(value, display_str)``."""
    if str(memory_limit).strip().lower() in (
        '0',
        'none',
        'false',
        'unlimited',
    ):
        return 0, 'unlimited (no nanny limit)'
    if memory_limit == 'auto':
        total_ram = psutil.virtual_memory().total
        mem_bytes = int((total_ram * 0.9) / n_workers)
        return mem_bytes, f'{mem_bytes / (1024**3):.2f} GiB'
    return memory_limit, str(memory_limit)


def init_dask_client(
    scheduler_address: str | None = None,
    num_workers: int | None = None,
    threads_per_worker: int | None = 1,
    memory_limit: str | float | None = 'auto',
    dashboard_address: str | None = None,
) -> distributed.Client:
    """Initialize or connect to a Dask distributed Client."""
    if scheduler_address:
        logger.info(
            'Connecting to remote Dask scheduler at %s', scheduler_address
        )
        return distributed.Client(scheduler_address)

    existing_client = _get_active_global_client()
    if existing_client is not None:
        logger.info('Reusing existing active Dask client: %s', existing_client)
        return existing_client

    n_workers = num_workers or max(1, (os.cpu_count() or 2) - 1)
    n_threads = threads_per_worker or 1
    mem_limit, mem_str = _resolve_memory_limit(memory_limit, n_workers)

    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    existing_py_path = os.environ.get('PYTHONPATH', '')
    worker_py_path = (
        f'{repo_root}{os.pathsep}{existing_py_path}'
        if existing_py_path
        else repo_root
    )

    scratch_dir = tempfile.TemporaryDirectory(
        prefix=f'multimet_dask_{unique_temp_suffix()}_'
    )
    logger.info(
        'Spawning local Dask cluster with %d workers '
        '(threads_per_worker=%d, memory_limit=%s)...',
        n_workers,
        n_threads,
        mem_str,
    )
    try:
        cluster = distributed.LocalCluster(
            n_workers=n_workers,
            threads_per_worker=n_threads,
            memory_limit=mem_limit,
            dashboard_address=dashboard_address,
            local_directory=scratch_dir.name,
            processes=True,
            env={
                'PYTHONPATH': worker_py_path,
                'PYTHONWARNINGS': ('ignore::FutureWarning,ignore::UserWarning'),
                'MULTIMET_DASK_WORKER': '1',
            },
        )
    except Exception:
        scratch_dir.cleanup()
        raise

    _CLUSTER_SCRATCH_DIRS[id(cluster)] = scratch_dir
    client = distributed.Client(cluster)

    def _setup_worker(root_path: str) -> None:
        import sys as _sys  # noqa: PLC0415 - remote worker setup
        import warnings as _warnings  # noqa: PLC0415 - remote worker setup

        if root_path not in _sys.path:
            _sys.path.insert(0, root_path)
        _warnings.filterwarnings('ignore', category=FutureWarning)
        _warnings.filterwarnings(
            'ignore', category=UserWarning, module=r'zarr.*'
        )

    client.run(_setup_worker, repo_root)
    return client


def _extract_and_write_chunk_task(  # noqa: PLR0913, PLR0917 - Dask task payload
    store_path: str,
    product_name: str,
    extractor_cls: type[BaseExtractor],
    extractor_kwargs: dict[str, Any],
    basins_gdf: gpd.GeoDataFrame,
    weights_matrix: ZonalWeightMatrix | None,
    start_date_str: str,
    end_date_str: str,
    start_idx: int,
    end_idx: int,
    *,
    use_bounding_box: bool = True,
    gcp_project: str | None = None,
) -> dict[str, Any]:
    """Worker task: extract a date batch and write directly to Zarr chunks."""
    if gcp_project or store_path.startswith(('gs://', 'gcs://')):
        configure_gcp_project(gcp_project)

    extractor = extractor_cls(**extractor_kwargs)

    with dask.config.set(scheduler='threads'):
        ds = extractor.extract_for_basins(
            basins_gdf,
            start_date=start_date_str,
            end_date=end_date_str,
            weights_matrix=weights_matrix,
            use_bounding_box=use_bounding_box,
        )

    num_days = end_idx - start_idx
    if ds.sizes.get('date') != num_days:
        raise ValueError(
            f'Extracted dataset for {product_name} [{start_date_str}..'
            f'{end_date_str}] has {ds.sizes.get("date")} date(s), expected '
            f'{num_days}.'
        )

    z_root = zarr.open_group(store_path, mode='r+')
    n_store_basins = int(z_root['basin'].shape[0])
    date_sel: int | slice = (
        start_idx if num_days == 1 else slice(start_idx, end_idx)
    )
    src_sel: int | slice = 0 if num_days == 1 else slice(None)

    for band in ds.data_vars:
        if band not in z_root:
            continue
        vals = ds[band].to_numpy().astype(np.float32)
        if vals.shape[0] != n_store_basins:
            raise ValueError(
                f'Basin count mismatch writing {band!r} to {store_path}: '
                f'extracted {vals.shape[0]} basins, store has '
                f'{n_store_basins}.'
            )
        z_root[band][:, date_sel, ...] = vals[:, src_sel, ...]

    del ds
    gc.collect()

    return {
        'status': 'ok',
        'product': product_name,
        'start_date': start_date_str,
        'end_date': end_date_str,
        'start_idx': start_idx,
        'end_idx': end_idx,
        'num_days': num_days,
    }


def _validate_dask_credentials(
    *,
    earthdata_password: str | None,
    earthdata_token: str | None,
) -> None:
    """Reject passing Earthdata secrets to Dask runners."""
    if earthdata_password or earthdata_token:
        raise ValueError(
            'Refusing to serialize earthdata_password or earthdata_token to '
            'Dask workers. Configure EARTHDATA_TOKEN / EARTHDATA_PASSWORD '
            'environment variables or ~/.netrc on the Dask workers instead.'
        )


def _build_dask_extractor_kwargs(  # noqa: PLR0913 - explicit config builder
    prod_name: str,
    prod_enum: Product,
    source: str,
    *,
    earthdata_username: str | None,
    netrc_path: str | None,
    include_ensemble_members: bool,
    extractor_extra_kwargs: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Build worker-safe ``extractor_kwargs`` (never containing secrets)."""
    extractor_kwargs = dict(extractor_extra_kwargs)
    archive_uri = extractor_kwargs.pop('archive_store', None)
    data_dir = extractor_kwargs.get('data_dir')
    archive_map = {prod_name: str(archive_uri)} if archive_uri else {}
    data_dir_map = {prod_name: str(data_dir)} if data_dir else {}

    resolved_source, resolved_uri = resolve_product_source_and_uri(
        prod_name,
        source,
        archive_stores=archive_map,
        data_dirs=data_dir_map,
    )
    extractor_kwargs['source'] = resolved_source
    if resolved_uri:
        extractor_kwargs['data_dir'] = resolved_uri

    # Never serialize Earthdata secrets (password/token) in Dask task graphs;
    # workers resolve secrets from environment variables or ~/.netrc.
    extractor_kwargs.pop('password', None)
    extractor_kwargs.pop('token', None)
    if prod_name == 'IMERG':
        extractor_kwargs['username'] = earthdata_username
        extractor_kwargs['netrc_path'] = netrc_path
    elif (
        prod_name in DYNAMICAL_PRODUCTS and prod_enum in ENSEMBLE_MEMBER_COUNTS
    ):
        extractor_kwargs.setdefault(
            'include_ensemble_members', include_ensemble_members
        )
    return extractor_kwargs, resolved_source


def _build_provenance_attrs(
    all_dates: pd.DatetimeIndex,
    resolved_source: str,
    data_uri: str | None,
    basins: BasinInput,
) -> dict[str, Any]:
    """Build Zarr global provenance attributes for a newly initialized store."""
    provenance_attrs: dict[str, Any] = {
        'Code_Repository': GITHUB_REPO_URL,
        'Code_Package': GITHUB_MULTIMET_PACKAGE_URL,
        'Generated_By': (
            'openhydronet.multimet.timeseries_extractors.dask_runner'
        ),
        'Extracted_Date_Range': (
            f'{all_dates[0].strftime("%Y-%m-%d")} to '
            f'{all_dates[-1].strftime("%Y-%m-%d")}'
        ),
    }
    if resolved_source == 'archive' and data_uri:
        provenance_attrs['Extracted_From_Gridded_Archive'] = str(data_uri)
    if isinstance(basins, (str, os.PathLike)):
        provenance_attrs['Extracted_From_Catchment_Shapefiles'] = os.fspath(
            basins
        )
    elif isinstance(basins, (list, tuple, set)):
        provenance_attrs['Extracted_From_Catchment_Shapefiles'] = [
            str(b) for b in basins
        ]
    return provenance_attrs


def _load_or_build_dask_weights(  # noqa: PLR0913 - explicit weight builder
    weights_cache: str | None,
    prod_name: str,
    basins_gdf: gpd.GeoDataFrame,
    sample_extractor: BaseExtractor,
    *,
    use_bounding_box: bool,
    num_workers: int | None,
) -> ZonalWeightMatrix | None:
    """Precompute or load validated zonal weights once on the driver."""
    ext_lats = getattr(sample_extractor, 'lats', None)
    ext_lons = getattr(sample_extractor, 'lons', None)

    prod_weights_path: Path | None = None
    if weights_cache is not None:
        cache_path = Path(weights_cache)
        prod_weights_path = (
            cache_path / f'weights_{prod_name.lower()}.npz'
            if cache_path.is_dir()
            else cache_path
        )

    weights_matrix: ZonalWeightMatrix | None = None
    if prod_weights_path is not None and prod_weights_path.exists():
        candidate = ZonalWeightMatrix.load(str(prod_weights_path))
        matched = (
            [str(b) for b in candidate.basin_ids]
            == [str(b) for b in basins_gdf.index]
            if ext_lats is None or ext_lons is None
            else weights_match_extractor(
                candidate,
                basins_gdf,
                ext_lats,
                ext_lons,
                use_bounding_box=use_bounding_box,
            )
        )
        if matched:
            logger.info(
                'Loaded precomputed weights matrix from %s', prod_weights_path
            )
            return candidate
        logger.warning(
            'Cached weights matrix at %s does not match basins or %s grid '
            '(cached shape=%s, basins=%d); recomputing fresh weights.',
            prod_weights_path,
            prod_name,
            candidate.grid_shape,
            len(candidate.basin_ids),
        )

    if ext_lats is None or ext_lons is None:
        return None

    w_workers = (
        max(1, int(num_workers))
        if num_workers is not None
        else min(16, os.cpu_count() or 4)
    )
    res_lat = float(abs(ext_lats[1] - ext_lats[0]))
    res_lon = float(abs(ext_lons[1] - ext_lons[0]))
    if use_bounding_box:
        target_lats, target_lons, _, _ = slice_coordinates_by_bounds(
            ext_lats,
            ext_lons,
            bounds=basins_gdf,
            buffer_degrees=DEFAULT_BBOX_BUFFER_DEGREES,
        )
    else:
        target_lats, target_lons = ext_lats, ext_lons

    weights_matrix = ZonalWeightMatrix.from_geodataframe(
        basins_gdf,
        target_lats,
        target_lons,
        cell_res_lat=res_lat,
        cell_res_lon=res_lon,
        num_workers=w_workers,
    )
    if prod_weights_path is not None and not prod_weights_path.exists():
        weights_matrix.save(str(prod_weights_path))
        logger.info('Saved computed weights matrix to %s', prod_weights_path)
    return weights_matrix


def _partition_date_batches(
    missing_indices: Sequence[int],
    all_dates: pd.DatetimeIndex,
    *,
    prod_name: str,
    effective_batch_days: int,
    sample_extractor: BaseExtractor,
) -> list[tuple[int, int]]:
    """Partition missing date indices into contiguous worker task batches."""
    if isinstance(sample_extractor, DynamicalIMERGExtractor):
        imerg_anchor = sample_extractor.chunk_anchor()
    else:
        imerg_anchor = DynamicalIMERGExtractor.ICECHUNK_EPOCH

    batches: list[tuple[int, int]] = []
    idx = 0
    while idx < len(missing_indices):
        start_pos = idx
        while (
            idx + 1 < len(missing_indices)
            and missing_indices[idx + 1] == missing_indices[idx] + 1
            and (idx + 1 - start_pos) < effective_batch_days
        ):
            if prod_name == 'DYNAMICAL_IMERG':
                c_curr = (
                    all_dates[missing_indices[idx]] - imerg_anchor
                ).days // DynamicalIMERGExtractor.DEFAULT_BATCH_DAYS
                c_next = (
                    all_dates[missing_indices[idx + 1]] - imerg_anchor
                ).days // DynamicalIMERGExtractor.DEFAULT_BATCH_DAYS
                if c_next != c_curr:
                    break
            idx += 1
        batches.append((missing_indices[start_pos], missing_indices[idx] + 1))
        idx += 1
    return batches


def _run_dask_batches(  # noqa: PLR0913 - Dask dispatch orchestration
    dask_client: distributed.Client,
    *,
    owns_client: bool,
    batches: Sequence[tuple[int, int]],
    all_dates: pd.DatetimeIndex,
    store_path: str,
    prod_enum: Product,
    extractor_cls: type[BaseExtractor],
    extractor_kwargs: dict[str, Any],
    basins_gdf: gpd.GeoDataFrame,
    weights_matrix: ZonalWeightMatrix | None,
    use_bounding_box: bool,
    gcp_project: str | None,
    show_progress: bool,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    missing_count: int,
) -> None:
    """Scatter weights, dispatch Dask batch tasks, and track completion."""
    pbar: tqdm.tqdm | None = None
    task_futures: list[distributed.Future] = []
    try:
        if weights_matrix is not None and len(basins_gdf) > 0:
            tb = basins_gdf.total_bounds
            bbox_geom = shapely.geometry.box(tb[0], tb[1], tb[2], tb[3])
            worker_gdf = gpd.GeoDataFrame(
                index=basins_gdf.index,
                geometry=[bbox_geom] + [None] * (len(basins_gdf) - 1),
                crs=basins_gdf.crs,
            )
        else:
            worker_gdf = basins_gdf

        gdf_future = dask_client.scatter(worker_gdf, broadcast=True)
        matrix_future = (
            dask_client.scatter(weights_matrix, broadcast=True)
            if weights_matrix is not None
            else None
        )

        logger.info(
            'Dispatching %d Dask tasks (%d days) for %s across cluster...',
            len(batches),
            missing_count,
            prod_enum.value,
        )

        for b_start, b_end in batches:
            future = dask_client.submit(
                _extract_and_write_chunk_task,
                store_path=store_path,
                product_name=prod_enum.name,
                extractor_cls=extractor_cls,
                extractor_kwargs=extractor_kwargs,
                basins_gdf=gdf_future,
                weights_matrix=matrix_future,
                start_date_str=all_dates[b_start].strftime('%Y-%m-%d'),
                end_date_str=all_dates[b_end - 1].strftime('%Y-%m-%d'),
                start_idx=b_start,
                end_idx=b_end,
                use_bounding_box=use_bounding_box,
                gcp_project=gcp_project,
                retries=3,
            )
            task_futures.append(future)

        t0 = time.time()
        pbar = tqdm.tqdm(
            total=missing_count,
            desc=(
                f'Dask {prod_enum.value} '
                f'[{start_dt.strftime("%Y-%m-%d")}..'
                f'{end_dt.strftime("%Y-%m-%d")}]'
            ),
            unit='day',
            disable=not show_progress,
        )

        completed_days = 0
        for future in distributed.as_completed(task_futures):
            res = future.result()
            n_done = int(res.get('num_days', 1))
            completed_days += n_done
            pbar.update(n_done)

        elapsed = time.time() - t0
        basin_days = len(basins_gdf) * completed_days
        throughput = basin_days / elapsed if elapsed > 0 else 0.0
        logger.info(
            'Completed %s extraction of %d days in %.2fs (%.1f basin-days/s)',
            prod_enum.value,
            completed_days,
            elapsed,
            throughput,
        )
    except BaseException:
        if not owns_client and task_futures:
            dask_client.cancel(task_futures)
        raise
    finally:
        if pbar is not None:
            pbar.close()
        if owns_client:
            _close_dask_client(dask_client)


def _validate_existing_ensemble_setting(
    prod_enum: Product,
    prod_name: str,
    store_path: str,
    *,
    include_ensemble_members: bool,
) -> None:
    """Raise ValueError if ``include_ensemble_members`` mismatches the store."""
    if prod_enum not in ENSEMBLE_MEMBER_COUNTS:
        return
    existing_z = zarr.open_group(store_path, mode='r')
    has_ens_members = 'ensemble_member' in existing_z or any(
        b in existing_z for b in ENSEMBLE_MEMBER_BANDS.get(prod_enum, ())
    )
    if has_ens_members != include_ensemble_members:
        raise ValueError(
            f'Ensemble member setting mismatch for existing {prod_name} '
            f'store at {store_path}: existing store has '
            f'include_ensemble_members={has_ens_members}, but requested '
            f'include_ensemble_members={include_ensemble_members}.'
        )


def _plan_existing_store_dates(  # noqa: PLR0913 - store update planner
    *,
    writer: MultiMetZarrWriter,
    prod_enum: Product,
    prod_name: str,
    store_path: str,
    store_info: Mapping[str, Any],
    basins_gdf: gpd.GeoDataFrame,
    basin_ids: Sequence[str],
    all_dates: pd.DatetimeIndex,
    resume: bool,
    include_ensemble_members: bool = False,
) -> tuple[gpd.GeoDataFrame, pd.DatetimeIndex, list[int]]:
    """Validate basin & schema alignment and compute missing date indices."""
    store_basins_list = list(store_info['basins'])
    store_basins = set(store_basins_list)
    requested_set = set(basin_ids)
    if requested_set < store_basins:
        missing_from_request = sorted(store_basins - requested_set)
        raise ValueError(
            f'Cannot update dates on a strict subset of basins in '
            f'existing store {store_path}: requested '
            f'{len(requested_set)} of {len(store_basins)} store '
            f'basins (missing e.g. {missing_from_request[:5]}). Pass '
            'all store basins or use overwrite=True.'
        )

    _validate_existing_ensemble_setting(
        prod_enum,
        prod_name,
        store_path,
        include_ensemble_members=include_ensemble_members,
    )

    # Reindex to exact store basin order so reordered input polygons
    # never scramble per-basin forcings during lock-free writes.
    aligned_gdf = basins_gdf.loc[store_basins_list]
    all_store_dates, requested_indices = writer.expand_date_range(
        prod_enum, all_dates
    )
    existing_z = zarr.open_group(store_path, mode='r')
    if resume:
        missing_indices = [
            i
            for i in requested_indices
            if not writer.is_date_chunk_written(
                prod_enum, i, root_group=existing_z
            )
        ]
        logger.info(
            'Resume mode: %d of %d requested days already populated in %s',
            len(requested_indices) - len(missing_indices),
            len(requested_indices),
            prod_name,
        )
    else:
        missing_indices = list(requested_indices)
        logger.info(
            'Rewrite mode: extracting all %d requested days for %s',
            len(missing_indices),
            prod_name,
        )
    return aligned_gdf, all_store_dates, missing_indices


def extract_product_dask(  # noqa: C901, PLR0913, PLR0915, PLR0917 - public Dask API
    product: str | Product,
    basins: BasinInput,
    output_dir: str | os.PathLike[str],
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    client: distributed.Client | None = None,
    num_workers: int | None = None,
    threads_per_worker: int | None = None,
    dask_scheduler: str | None = None,
    batch_days: int | None = None,
    memory_limit: str | float | None = 'auto',
    source: str = 'public',
    id_column: str | None = None,
    *,
    overwrite: bool = False,
    resume: bool = True,
    append: bool = False,
    weights_cache: str | None = None,
    use_bounding_box: bool = True,
    earthdata_username: str | None = None,
    earthdata_password: str | None = None,
    earthdata_token: str | None = None,
    netrc_path: str | None = None,
    gcp_project: str | None = None,
    show_progress: bool = True,
    include_ensemble_members: bool = False,
    **extractor_extra_kwargs: Any,  # noqa: ANN401 - forwarded to extractor
) -> str:
    """Extract a single meteorological product in parallel across days."""
    if overwrite and append:
        raise ValueError('Cannot specify both overwrite=True and append=True.')

    _validate_dask_credentials(
        earthdata_password=earthdata_password,
        earthdata_token=earthdata_token,
    )

    prod_name = normalize_product_list([product])[0]
    prod_enum, extractor_cls = PRODUCT_MAP[prod_name]
    start_dt, end_dt = validate_date_bounds(
        start_date, end_date, caller_name='extract_product_dask'
    )

    effective_batch_days = (
        int(batch_days)
        if batch_days is not None
        else (
            DynamicalIMERGExtractor.DEFAULT_BATCH_DAYS
            if prod_name == 'DYNAMICAL_IMERG'
            else 1
        )
    )
    extractor_kwargs, resolved_source = _build_dask_extractor_kwargs(
        prod_name,
        prod_enum,
        source,
        earthdata_username=earthdata_username,
        netrc_path=netrc_path,
        include_ensemble_members=include_ensemble_members,
        extractor_extra_kwargs=extractor_extra_kwargs,
    )

    basins_gdf = load_basin_geometries(basins, id_column=id_column)
    basin_ids = [str(b) for b in basins_gdf.index]
    all_dates = pd.date_range(start_dt, end_dt, freq='D')

    writer = MultiMetZarrWriter(output_dir)
    store_path = writer.get_store_path(prod_enum)
    if gcp_project or store_path.startswith(('gs://', 'gcs://')):
        gcp_project = configure_gcp_project(gcp_project)

    inc_ens = bool(extractor_kwargs.get('include_ensemble_members', False))
    sample_extractor: BaseExtractor | None = None

    def _get_sample_extractor() -> BaseExtractor:
        nonlocal sample_extractor
        if sample_extractor is None:
            sample_extractor = extractor_cls(**extractor_kwargs)
        return sample_extractor

    def _resolve_ensemble_members() -> Sequence[int] | None:
        if not inc_ens or prod_enum not in ENSEMBLE_MEMBER_COUNTS:
            return None
        ext = _get_sample_extractor()
        loader = getattr(ext, 'loader', None)
        if loader is not None and 'ensemble_member' in loader.ds.coords:
            return [int(x) for x in loader.ds['ensemble_member'].to_numpy()]
        return None

    unavailable_bands: tuple[str, ...] = (
        _HRES_WB2_UNAVAILABLE_BANDS
        if prod_enum == Product.HRES
        and (
            resolved_source == 'wb2'
            or (
                resolved_source == 'public'
                and end_dt < _HRES_OPEN_DATA_RADIATION_START_DATE
            )
        )
        else ()
    )

    store_already_exists = check_zarr_store_exists(store_path)
    if append and not store_already_exists:
        raise FileNotFoundError(
            f'Cannot append to {prod_name} store: store does not exist at '
            f'{store_path}'
        )
    if overwrite and store_already_exists:
        logger.info(
            'Overwrite requested: removing existing store %s', store_path
        )
        remove_store_path(store_path)
        if check_zarr_store_exists(store_path):
            raise RuntimeError(
                f'Failed to overwrite/remove existing store at {store_path}. '
                'Please verify storage permissions and quota project.'
            )
        store_already_exists = False

    provenance_attrs = _build_provenance_attrs(
        all_dates,
        resolved_source,
        extractor_kwargs.get('data_dir'),
        basins,
    )

    store_info = (
        writer.get_store_info(prod_enum) if store_already_exists else None
    )
    if store_info is None:
        logger.info(
            'Initializing skeleton Zarr store for %s at %s...',
            prod_name,
            store_path,
        )
        writer.initialize_zarr_store(
            prod_enum,
            basin_ids,
            list(all_dates),
            extra_attrs=provenance_attrs,
            include_ensemble_members=inc_ens,
            ensemble_members=_resolve_ensemble_members(),
            unavailable_bands=unavailable_bands,
        )
        missing_indices = list(range(len(all_dates)))
    else:
        store_basins_list = list(store_info['basins'])
        store_basins = set(store_basins_list)
        store_dates = pd.DatetimeIndex(store_info['dates'])
        new_basins = [b for b in basin_ids if b not in store_basins]
        new_dates = [d for d in all_dates if d not in set(store_dates)]

        if new_basins and new_dates:
            raise ValueError(
                f'Cannot append both new basins ({len(new_basins)}) and '
                f'new dates ({len(new_dates)}) simultaneously to existing '
                f'Zarr store at {store_path}. Zarr arrays require a dense '
                'rectangular coordinate grid; please run two sequential '
                'steps: first update dates for existing basins, then '
                'append new basins for the full date range (or vice versa).'
            )

        _validate_existing_ensemble_setting(
            prod_enum,
            prod_name,
            store_path,
            include_ensemble_members=inc_ens,
        )

        if new_basins:
            _append_new_basins_dask(
                prod_enum=prod_enum,
                prod_name=prod_name,
                writer=writer,
                store_path=store_path,
                store_dates=store_dates,
                basins_gdf=basins_gdf,
                new_basins=new_basins,
                output_dir=output_dir,
                client=client,
                num_workers=num_workers,
                threads_per_worker=threads_per_worker,
                dask_scheduler=dask_scheduler,
                batch_days=batch_days,
                memory_limit=memory_limit,
                source=source,
                id_column=id_column,
                use_bounding_box=use_bounding_box,
                earthdata_username=earthdata_username,
                earthdata_password=earthdata_password,
                earthdata_token=earthdata_token,
                netrc_path=netrc_path,
                gcp_project=gcp_project,
                show_progress=show_progress,
                include_ensemble_members=inc_ens,
                extractor_extra_kwargs=extractor_extra_kwargs,
            )
            store_info = writer.get_store_info(prod_enum)
            if store_info is None or not (
                set(basin_ids) >= set(store_info['basins'])
            ):
                return store_path

        basins_gdf, all_dates, missing_indices = _plan_existing_store_dates(
            writer=writer,
            prod_enum=prod_enum,
            prod_name=prod_name,
            store_path=store_path,
            store_info=store_info,
            basins_gdf=basins_gdf,
            basin_ids=basin_ids,
            all_dates=all_dates,
            resume=resume,
            include_ensemble_members=inc_ens,
        )

    if not missing_indices:
        logger.info(
            'Product %s is already 100%% complete. Consolidating metadata...',
            prod_name,
        )
        writer.consolidate_metadata(prod_enum)
        return store_path

    sample_extractor = _get_sample_extractor()
    batches = _partition_date_batches(
        missing_indices,
        all_dates,
        prod_name=prod_name,
        effective_batch_days=effective_batch_days,
        sample_extractor=sample_extractor,
    )
    writer.validate_date_chunk_alignment(
        prod_enum,
        batch_size=effective_batch_days,
        batches=batches,
    )
    weights_matrix = _load_or_build_dask_weights(
        weights_cache,
        prod_name,
        basins_gdf,
        sample_extractor,
        use_bounding_box=use_bounding_box,
        num_workers=num_workers,
    )

    # Pre-check archive in the parent process so any missing-variable warning
    # is emitted strictly once before Dask workers start.
    if extractor_kwargs.get('source') == 'archive' and extractor_kwargs.get(
        'data_dir'
    ):
        arch_uri = str(extractor_kwargs['data_dir'])
        ds_pre = open_gridded_archive(arch_uri)
        resolve_band_sources(ds_pre, get_archive_spec(prod_enum), arch_uri)

    had_active_client = _get_active_global_client() is not None
    owns_client = client is None and (
        bool(dask_scheduler) or not had_active_client
    )
    dask_client = client or init_dask_client(
        scheduler_address=dask_scheduler,
        num_workers=num_workers,
        threads_per_worker=threads_per_worker,
        memory_limit=memory_limit,
    )

    _run_dask_batches(
        dask_client,
        owns_client=owns_client,
        batches=batches,
        all_dates=all_dates,
        store_path=store_path,
        prod_enum=prod_enum,
        extractor_cls=extractor_cls,
        extractor_kwargs=extractor_kwargs,
        basins_gdf=basins_gdf,
        weights_matrix=weights_matrix,
        use_bounding_box=use_bounding_box,
        gcp_project=gcp_project,
        show_progress=show_progress,
        start_dt=start_dt,
        end_dt=end_dt,
        missing_count=len(missing_indices),
    )

    writer.consolidate_metadata(prod_enum)
    logger.info(
        'Successfully consolidated metadata for %s at %s', prod_name, store_path
    )
    return store_path


def _append_new_basins_dask(  # noqa: PLR0913 - recursive basin append helper
    *,
    prod_enum: Product,
    prod_name: str,
    writer: MultiMetZarrWriter,
    store_path: str,
    store_dates: pd.DatetimeIndex,
    basins_gdf: gpd.GeoDataFrame,
    new_basins: Sequence[str],
    output_dir: str | os.PathLike[str],
    client: distributed.Client | None,
    num_workers: int | None,
    threads_per_worker: int | None,
    dask_scheduler: str | None,
    batch_days: int | None,
    memory_limit: str | float | None,
    source: str,
    id_column: str | None,
    use_bounding_box: bool,
    earthdata_username: str | None,
    earthdata_password: str | None,
    earthdata_token: str | None,
    netrc_path: str | None,
    gcp_project: str | None,
    show_progress: bool,
    include_ensemble_members: bool,
    extractor_extra_kwargs: Mapping[str, Any],
) -> str:
    """Extract newly added basins into a staging store and append them."""
    logger.info(
        'Appending %d new basins to %s across %d existing dates [%s..%s]...',
        len(new_basins),
        prod_name,
        len(store_dates),
        store_dates[0].strftime('%Y-%m-%d'),
        store_dates[-1].strftime('%Y-%m-%d'),
    )
    tmp_suffix = f'.tmp_append_{prod_enum.value}_{unique_temp_suffix()}'
    tmp_output_dir = join_store_path(os.fspath(output_dir), tmp_suffix)
    try:
        extract_product_dask(
            product=prod_enum,
            basins=basins_gdf.loc[list(new_basins)],
            output_dir=tmp_output_dir,
            start_date=store_dates[0],
            end_date=store_dates[-1],
            client=client,
            num_workers=num_workers,
            threads_per_worker=threads_per_worker,
            dask_scheduler=dask_scheduler,
            batch_days=batch_days,
            memory_limit=memory_limit,
            source=source,
            id_column=id_column,
            overwrite=True,
            resume=False,
            weights_cache=None,
            use_bounding_box=use_bounding_box,
            earthdata_username=earthdata_username,
            earthdata_password=earthdata_password,
            earthdata_token=earthdata_token,
            netrc_path=netrc_path,
            gcp_project=gcp_project,
            show_progress=show_progress,
            include_ensemble_members=include_ensemble_members,
            **extractor_extra_kwargs,
        )
        tmp_writer = MultiMetZarrWriter(tmp_output_dir)
        tmp_store = tmp_writer.get_store_path(prod_enum)
        with xr.open_zarr(tmp_store) as tmp_ds:
            writer.append_basins(prod_enum, tmp_ds)
        logger.info(
            'Successfully appended %d new basins to %s store at %s',
            len(new_basins),
            prod_name,
            store_path,
        )
    finally:
        remove_store_path(tmp_output_dir)
    return store_path


def _all_products_already_complete(
    writer: MultiMetZarrWriter,
    target_prods: Sequence[str],
    basin_ids: Sequence[str],
    all_dates: pd.DatetimeIndex,
) -> bool:
    """Return True if every requested product store already covers all dates."""
    requested_basins = set(basin_ids)
    for prod_name in target_prods:
        prod_enum, _ = PRODUCT_MAP[prod_name]
        store_info = writer.get_store_info(prod_enum)
        if store_info is None:
            return False
        if set(store_info['basins']) != requested_basins:
            return False
        store_dates = pd.DatetimeIndex(store_info['dates'])
        if not all_dates.isin(store_dates).all():
            return False
        z_root = zarr.open_group(writer.get_store_path(prod_enum), mode='r')
        for dt in all_dates:
            day_idx = int(store_dates.get_loc(dt))
            if not writer.is_date_chunk_written(
                prod_enum, day_idx, root_group=z_root
            ):
                return False
    return True


def extract_multimet_dask(  # noqa: PLR0913, PLR0917 - public Dask API
    basins: BasinInput,
    output_dir: str | os.PathLike[str],
    products: Sequence[str | Product] | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    dask_scheduler: str | None = None,
    num_workers: int | None = None,
    threads_per_worker: int | None = None,
    batch_days: int | None = None,
    memory_limit: str | float | None = 'auto',
    source: str = 'public',
    archive_stores: Mapping[str, str] | None = None,
    data_dirs: Mapping[str, str] | None = None,
    id_column: str | None = None,
    *,
    overwrite: bool = False,
    resume: bool = True,
    append: bool = False,
    weights_cache: str | None = None,
    use_bounding_box: bool = True,
    earthdata_username: str | None = None,
    earthdata_password: str | None = None,
    earthdata_token: str | None = None,
    netrc_path: str | None = None,
    gcp_project: str | None = None,
    include_ensemble_members: bool = False,
) -> dict[str, str]:
    """Run massively parallel Dask extraction across requested products.

    Validates all products, source modes, dates, credentials, and basin
    geometries upfront before spawning a Dask cluster.
    """
    start_dt, end_dt = validate_date_bounds(
        start_date, end_date, caller_name='extract_multimet_dask'
    )
    if overwrite and append:
        raise ValueError('Cannot specify both overwrite=True and append=True.')
    _validate_dask_credentials(
        earthdata_password=earthdata_password,
        earthdata_token=earthdata_token,
    )

    target_prods = normalize_product_list(products)
    norm_archive_stores: dict[str, str] = {
        (k.value if isinstance(k, Product) else str(k).strip().upper()): str(v)
        for k, v in (archive_stores or {}).items()
    }
    norm_data_dirs: dict[str, str] = {
        (k.value if isinstance(k, Product) else str(k).strip().upper()): str(v)
        for k, v in (data_dirs or {}).items()
    }

    gcp_project = configure_gcs_if_needed(
        output_dir,
        basins,
        weights_cache=weights_cache,
        archive_stores=norm_archive_stores,
        data_dirs=norm_data_dirs,
        gcp_project=gcp_project,
    )

    # Validate basin geometries, sources, archive URIs, and append targets
    # BEFORE spawning a LocalCluster.
    basins_gdf = load_basin_geometries(basins, id_column=id_column)
    basin_ids = [str(b) for b in basins_gdf.index]
    all_dates = pd.date_range(start_dt, end_dt, freq='D')
    writer = MultiMetZarrWriter(output_dir)
    for prod_name in target_prods:
        prod_enum, _ = PRODUCT_MAP[prod_name]
        resolve_product_source_and_uri(
            prod_name,
            source,
            archive_stores=norm_archive_stores,
            data_dirs=norm_data_dirs,
        )
        if append and not writer.store_exists(prod_enum):
            raise FileNotFoundError(
                f'Cannot append to {prod_name} store: store does not exist at '
                f'{writer.get_store_path(prod_enum)}'
            )

    skip_cluster = (
        resume
        and not overwrite
        and not dask_scheduler
        and _get_active_global_client() is None
        and _all_products_already_complete(
            writer, target_prods, basin_ids, all_dates
        )
    )
    if skip_cluster:
        client: distributed.Client | None = None
        owns_client = False
    else:
        had_active_client = _get_active_global_client() is not None
        owns_client = bool(dask_scheduler) or not had_active_client
        client = init_dask_client(
            scheduler_address=dask_scheduler,
            num_workers=num_workers,
            threads_per_worker=threads_per_worker,
            memory_limit=memory_limit,
        )

    output_stores: dict[str, str] = {}
    try:
        for prod_name in target_prods:
            prod_data_dir = norm_archive_stores.get(
                prod_name, norm_data_dirs.get(prod_name)
            )
            prod_source = (
                'archive' if prod_name in norm_archive_stores else source
            )
            extra_kw = {'data_dir': prod_data_dir} if prod_data_dir else {}

            store_path = extract_product_dask(
                product=prod_name,
                basins=basins,
                output_dir=output_dir,
                start_date=start_dt,
                end_date=end_dt,
                client=client,
                num_workers=num_workers,
                threads_per_worker=threads_per_worker,
                batch_days=batch_days,
                memory_limit=memory_limit,
                source=prod_source,
                id_column=id_column,
                overwrite=overwrite,
                resume=resume,
                append=append,
                weights_cache=weights_cache,
                use_bounding_box=use_bounding_box,
                earthdata_username=earthdata_username,
                earthdata_password=earthdata_password,
                earthdata_token=earthdata_token,
                netrc_path=netrc_path,
                gcp_project=gcp_project,
                include_ensemble_members=include_ensemble_members,
                **extra_kw,
            )
            output_stores[prod_name] = store_path
    finally:
        if owns_client and client is not None:
            _close_dask_client(client)

    return output_stores


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``extract-multimet-dask``."""
    parser = argparse.ArgumentParser(
        prog='extract-multimet-dask',
        description='MultiMet Massively Parallel Dask Meteorological Extractor',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_extraction_args(parser, include_dask=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``extract-multimet-dask``."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        prods = [p.strip() for p in args.products.split(',') if p.strip()]
        archive_stores = parse_product_uri_pairs(
            args.archive_stores, flag_name='--archive-store'
        )
        data_dirs = parse_cli_data_dirs(args.data_dir, prods)
        t0 = time.time()
        logger.info('Starting MultiMet Dask parallel extraction for: %s', prods)
        stores = extract_multimet_dask(
            basins=args.basins_path,
            output_dir=args.output_dir,
            products=prods,
            start_date=args.start_date,
            end_date=args.end_date,
            dask_scheduler=args.dask_scheduler,
            num_workers=args.num_workers,
            threads_per_worker=args.threads_per_worker,
            batch_days=args.batch_days,
            memory_limit=args.memory_limit,
            source=args.source,
            archive_stores=archive_stores,
            data_dirs=data_dirs,
            id_column=args.id_column,
            overwrite=args.overwrite,
            resume=args.resume,
            append=args.append,
            weights_cache=args.weights_cache,
            use_bounding_box=args.use_bounding_box,
            earthdata_username=args.earthdata_username,
            netrc_path=args.netrc_path,
            gcp_project=args.gcp_project,
            include_ensemble_members=args.include_ensemble_members,
        )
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


if __name__ == '__main__':
    raise SystemExit(main())
