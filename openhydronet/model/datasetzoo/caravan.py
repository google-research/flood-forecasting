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

import functools
import itertools
import logging
import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import dask
import dask.dataframe as dd
import dask.delayed
import numpy as np
import pandas as pd
import xarray

from openhydronet.model.datautils.netcdf import (
    _cast_numeric_to_float32,
    _close_all,
    _make_closer,
    _reject_netcdf_file_path,
    has_netcdf_files,
    load_netcdf_attributes,
    load_netcdf_timeseries,
    resolve_zarr_store,
)
from openhydronet.model.utils.tqdm import AutoRefreshTqdm as tqdm
from openhydronet.utils.file_paths import (
    ATTRIBUTES_ZARR_NAME,
    STREAMFLOW_ZARR_NAME,
    validate_safe_path_segment,
)

LOGGER = logging.getLogger(__name__)
_MAX_MISSING_BASINS_SHOWN = 10
_resolve_zarr_store = resolve_zarr_store


def _select_basins(
    ds: xarray.Dataset,
    basins: list[str] | None,
    source: Path | str | None = None,
) -> xarray.Dataset:
    """Validate and subset ``ds`` to ``basins`` when the coord exists."""
    if not basins or 'basin' not in ds.coords:
        return ds
    missing = sorted(set(basins).difference(ds.coords['basin'].data))
    if missing:
        loc = f' in {source}' if source is not None else ''
        shown = ', '.join(missing[:_MAX_MISSING_BASINS_SHOWN])
        extra = (
            f' ... and {len(missing) - _MAX_MISSING_BASINS_SHOWN} more'
            if len(missing) > _MAX_MISSING_BASINS_SHOWN
            else ''
        )
        raise ValueError(
            f'{len(missing)} basins are missing static attributes{loc}: '
            f'{shown}{extra}'
        )
    return ds.sel(basin=basins)


def _select_features(
    ds: xarray.Dataset,
    features: list[str] | None,
    source: Path | str | list[Path],
    *,
    kind: str,
    include_coords: bool = False,
) -> xarray.Dataset:
    """Validate and subset requested variables (promoting selected coords)."""
    if not features:
        return ds
    available = set(ds.data_vars)
    if include_coords:
        available |= set(ds.coords) - set(ds.dims)
    missing = sorted(set(features) - available)
    if missing:
        src = (
            [str(s) for s in source]
            if isinstance(source, list)
            else str(source)
        )
        raise ValueError(f'Requested {kind} {missing} not found in {src}.')
    if include_coords:
        return _promote_selected_coords(ds, features)
    return ds[features]


def _promote_selected_coords(
    ds: xarray.Dataset, keep: list[str]
) -> xarray.Dataset:
    """Promote selected non-index coords to data_vars and drop unrequested coords."""
    coord_vars = [
        v
        for v in keep
        if v not in ds.data_vars and v in ds.coords and v not in ds.dims
    ]
    if coord_vars:
        ds = ds.reset_coords(coord_vars)
    ds = ds[keep]
    extra_coords = [c for c in ds.coords if c not in ds.dims]
    if extra_coords:
        ds = ds.drop_vars(extra_coords)
    return ds


def _safe_subdataset_dir(root: Path, name: str) -> Path:
    """Validate ``name`` and verify ``root / name`` does not escape ``root``."""
    validate_safe_path_segment(name, label='subdataset name')
    sub_dir = root / name
    if not sub_dir.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Subdataset path {sub_dir} escapes {root}.')
    return sub_dir


def _load_multi_store_attributes(
    data_dirs: list[Path | str],
    basins: list[str] | None = None,
    features: list[str] | None = None,
) -> xarray.Dataset:
    """Load and merge static attributes across multiple Zarr or NetCDF stores."""
    store_dss: list[xarray.Dataset] = []
    opened_raw: list[xarray.Dataset] = []
    seen_vars: dict[str, str] = {}
    dir_labels = [str(d) for d in data_dirs]

    try:
        for d in data_dirs:
            zarr_store = _resolve_zarr_store(d, ATTRIBUTES_ZARR_NAME)
            if zarr_store is not None:
                raw_ds = xarray.open_zarr(zarr_store, chunks={})
                ds = raw_ds
                source_label = str(zarr_store)
            else:
                _reject_netcdf_file_path(d)
                if not has_netcdf_files(d):
                    raise FileNotFoundError(
                        "No attributes Zarr store ('attributes.zarr') or "
                        f'NetCDF files (.nc/.nc4) found in {d}.'
                    )
                raw_ds = load_netcdf_attributes(
                    data_dir=d, basins=None, features=None
                )
                ds = raw_ds
                source_label = str(d)

            opened_raw.append(raw_ds)
            available = (set(ds.data_vars) | set(ds.coords)) - {'basin'}
            selected = (
                [f for f in features if f in available]
                if features
                else sorted(available)
            )
            keep: list[str] = []
            for var in selected:
                if var in seen_vars:
                    LOGGER.warning(
                        "Static attribute '%s' found in multiple stores "
                        '(%s and %s); using %s',
                        var,
                        seen_vars[var],
                        source_label,
                        seen_vars[var],
                    )
                else:
                    seen_vars[var] = source_label
                    keep.append(var)
            if not keep:
                raw_ds.close()
                opened_raw.pop()
                continue
            sub_ds = _promote_selected_coords(ds, keep)
            if zarr_store is not None:
                sub_ds = _cast_numeric_to_float32(sub_ds)
            sub_ds = _select_basins(sub_ds, basins, source=source_label)
            store_dss.append(sub_ds)

        missing = sorted(set(features) - seen_vars.keys()) if features else []
        if missing:
            raise ValueError(
                f'Requested static attributes {missing} not found in '
                f'any configured statics_data_dir {dir_labels}.'
            )
        if not store_dss:
            raise ValueError(
                f'No static attributes loaded from statics_data_dir '
                f'{dir_labels}.'
            )
        merged = xarray.merge(store_dss, compat='no_conflicts')
        merged.set_close(_make_closer(opened_raw))
        return merged
    except BaseException:
        _close_all(opened_raw)
        raise


def load_caravan_attributes(
    data_dir: Path | str | list[Path | str],
    basins: list[str] | None = None,
    subdataset: str | None = None,
    features: list[str] | None = None,
) -> xarray.Dataset:
    """Load the attributes of the Caravan dataset.

    Supports single or multiple Zarr stores (preferred), local NetCDF
    directories, and legacy Caravan CSV directories.

    Parameters
    ----------
    data_dir : Path | str | list[Path | str]
        Path (or list of paths) to attributes Zarr store(s) or root directory
        of Caravan attributes.
    basins : list[str], optional
        If passed, returns only attributes for the basins specified in this list. Otherwise, the attributes of all
        basins are returned.
    subdataset : str, optional
        If passed (legacy CSV mode), returns only the attributes of one sub-dataset.
    features: list[str], optional
        If passed, will only return the specified features (columns) in the statics datasets.

    Returns
    -------
    xarray.Dataset
        A basin indexed Dataset with all attributes as coordinates.
    """
    LOGGER.debug('load caravan attributes')
    if isinstance(data_dir, list):
        return _load_multi_store_attributes(
            data_dirs=data_dir,
            basins=basins,
            features=features,
        )
    zarr_store = _resolve_zarr_store(data_dir, ATTRIBUTES_ZARR_NAME)
    if zarr_store is not None:
        LOGGER.debug('Loading attributes from Zarr store: %s', zarr_store)
        # `chunks={}` keeps the on-disk Zarr chunks for lazy loading.
        raw_ds = xarray.open_zarr(zarr_store, chunks={})
        try:
            ds = _select_features(
                raw_ds,
                features,
                zarr_store,
                kind='static attributes',
                include_coords=True,
            )
            ds = _cast_numeric_to_float32(ds)
            ds = _select_basins(ds, basins)
            if ds is not raw_ds:
                ds.set_close(_make_closer([raw_ds]))
            return ds
        except BaseException:
            _close_all([raw_ds])
            raise

    data_path = _reject_netcdf_file_path(data_dir)

    if (
        not subdataset
        and not (data_path / 'attributes').is_dir()
        and has_netcdf_files(data_dir)
    ):
        return load_netcdf_attributes(
            data_dir=data_dir,
            basins=basins,
            features=features,
        )

    # Legacy CSV loader fallback
    data_dir = Path(data_dir)
    attr_dir = (
        data_dir / 'attributes'
        if (data_dir / 'attributes').is_dir()
        else data_dir
    )
    if subdataset:
        subdataset_dir = _safe_subdataset_dir(
            data_dir / 'attributes', subdataset
        )
        if not subdataset_dir.is_dir():
            raise FileNotFoundError(
                f'No subdataset {subdataset} found at {subdataset_dir}.'
            )
        subdataset_dirs = [subdataset_dir]
    else:
        subdataset_dirs = [d for d in attr_dir.glob('*') if d.is_dir()]

    if basins:
        subdataset_names = list({x.split('_')[0] for x in basins})
        for name in subdataset_names:
            validate_safe_path_segment(name, label='subdataset name')
        if subdataset:
            if len(subdataset_names) > 1 or subdataset_names[0] != subdataset:
                raise ValueError(
                    'At least one of the passed basins is not part of the passed subdataset.'
                )
        else:
            missing_subdatasets = [
                s
                for s in subdataset_names
                if not _safe_subdataset_dir(attr_dir, s).is_dir()
            ]
            if missing_subdatasets:
                raise FileNotFoundError(
                    f'Could not find subdataset directories for {missing_subdatasets}.'
                )
        subdataset_dirs = [
            s for s in subdataset_dirs if s.name in subdataset_names
        ]

    LOGGER.debug('load legacy attribute files')
    ds = _load_attribute_files_of_subdatasets(subdataset_dirs, features or [])

    return _select_basins(ds, basins)


def load_caravan_timeseries(
    data_dir: Path | str,
    basins: list[str],
    target_features: list[str],
    *,
    csv: bool = False,
    batch_size: int = 500,
) -> xarray.Dataset:
    """Load the timeseries data of basins from the Caravan dataset.

    Supports Zarr stores (preferred), local NetCDF directories, and legacy
    multi-file NetCDF/CSV datasets.

    Parameters
    ----------
    data_dir : Path | str
        Path to timeseries Zarr store or root directory of Caravan timeseries.
    basins : list[str]
        List of basin ID strings.
    target_features : list[str]
        The target variables to select.
    csv: bool, optional
        Whether to load CSV files instead of NC files (legacy mode).
    batch_size : int, optional
        Batch size for legacy multi-file loader.

    Returns
    -------
    xarray.Dataset
        A combined Dataset with 'basin' and 'date' coordinates.
    """
    LOGGER.debug('load caravan timeseries')
    zarr_store = _resolve_zarr_store(data_dir, STREAMFLOW_ZARR_NAME)
    if zarr_store is not None:
        LOGGER.debug('Loading timeseries from Zarr store: %s', zarr_store)
        # `chunks={}` keeps the on-disk Zarr chunks for lazy loading.
        raw_ds = xarray.open_zarr(zarr_store, chunks={})
        try:
            ds = _select_features(
                raw_ds, target_features, zarr_store, kind='target features'
            )
            ds = _cast_numeric_to_float32(ds)
            if basins:
                ds = ds.sel(basin=basins)
            if ds is not raw_ds:
                ds.set_close(_make_closer([raw_ds]))
            return ds
        except BaseException:
            _close_all([raw_ds])
            raise

    data_path = _reject_netcdf_file_path(data_dir)

    if (
        not csv
        and not (data_path / 'timeseries').is_dir()
        and has_netcdf_files(data_dir)
    ):
        return load_netcdf_timeseries(
            data_dir=data_dir,
            basins=basins,
            features=target_features,
            batch_size=batch_size,
        )

    return load_caravan_timeseries_together(
        data_dir=Path(data_dir),
        basins=basins,
        target_features=target_features,
        csv=csv,
        batch_size=batch_size,
    )


def load_csvs_as_ds(basin_to_path: dict[str, Path]) -> xarray.Dataset:
    """Load timeseries data from CSV files into a single xarray Dataset."""
    datas = (
        dd.read_csv(path, parse_dates=['date'], dtype=np.float32)
        for path in basin_to_path.values()
    )
    datas = [df.assign(basin=basin) for basin, df in zip(basin_to_path, datas)]
    return dd.concat(datas).compute().set_index(['basin', 'date']).to_xarray()


def load_caravan_timeseries_together(
    data_dir: Path,
    basins: list[str],
    target_features: list[str],
    *,
    csv: bool = False,
    batch_size: int = 500,
) -> xarray.Dataset:
    """Legacy multi-file Caravan timeseries loader."""
    bar_off = logging.getLogger().level > logging.DEBUG

    kind = 'csv' if csv else 'netcdf'
    ext = 'csv' if csv else 'nc'
    kind_root = data_dir / 'timeseries' / kind
    resolved_root = kind_root.resolve()

    def basin_to_path(basin: str) -> Path:
        validate_safe_path_segment(basin, label='basin ID')
        subdataset = basin.partition('_')[0]
        sub_dir = _safe_subdataset_dir(kind_root, subdataset)
        path = sub_dir / f'{basin}.{ext}'
        if not path.resolve().is_relative_to(resolved_root):
            raise ValueError(f'Basin path {path} escapes {kind_root}.')
        if path.is_file():
            return path
        raise FileNotFoundError(f'No basin file found at {path}.')

    def select(ds: xarray.Dataset) -> xarray.Dataset:
        return _select_features(
            ds, target_features, data_dir, kind='target features'
        )

    paths = tuple(map(basin_to_path, basins))

    if csv:
        return select(load_csvs_as_ds(dict(zip(basins, paths))))

    combine = functools.partial(
        xarray.combine_nested,
        concat_dim='basin',
        coords='minimal',
        compat='override',
        combine_attrs='override',
    )

    open_dataset_args = {'chunks': {'date': 'auto'}, 'engine': 'netcdf4'}
    opened_raw: list[xarray.Dataset] = []

    def open_dataset(ds_path: Path) -> tuple[xarray.Dataset, float, float]:
        raw_ds = xarray.open_dataset(ds_path, **open_dataset_args)
        opened_raw.append(raw_ds)
        ds = select(raw_ds)
        first_date, last_date = ds['date'].isel(date=[0, -1]).data
        return ds, first_date, last_date

    def open_datasets(
        batch_paths: tuple[Path],
    ) -> Iterator[tuple[xarray.Dataset, float, float]]:
        dss, n = map(open_dataset, batch_paths), len(batch_paths)
        yield from tqdm(
            dss, desc='Read', unit='file', leave=False, disable=bar_off, total=n
        )

    def process_batch(batch_paths: Iterable[Path]) -> xarray.Dataset:
        datasets, starts, ends = zip(*open_datasets(batch_paths))
        start, end = min(starts), max(ends)
        date = pd.date_range(start=start, end=end, freq='D', name='date')
        datasets = [ds.reindex(date=date) for ds in datasets]
        return combine(datasets, join='override')

    def batchify() -> Iterator[xarray.Dataset]:
        batches = map(process_batch, itertools.batched(paths, batch_size))
        total = math.ceil(len(paths) / batch_size)
        yield from tqdm(
            batches, desc='Gather', unit='batch', total=total, disable=bar_off
        )

    try:
        result = combine(tuple(batchify()), join='outer').assign_coords(
            basin=basins
        )
        handles = [h for h in opened_raw if h is not result]
        if handles:
            result.set_close(_make_closer(handles))
        return result
    except BaseException:
        _close_all(opened_raw)
        raise


def _load_attribute_files_of_subdatasets(
    datasets: list[Path], features: list[str]
) -> xarray.Dataset:
    """Loads all attribute CSV files, indexing gauge_id to basin."""
    @dask.delayed
    def process(csv_file: Path) -> xarray.Dataset:
        df64 = pd.read_csv(csv_file, index_col='gauge_id')
        df = df64.astype(
            {
                col: np.float32
                for col in df64.select_dtypes(include=[np.number]).columns
            }
        )
        df.rename_axis('basin', inplace=True)
        if features:
            df.drop(
                columns=(e for e in df.columns if e not in features), inplace=True
            )
        return df.to_xarray().chunk(
            {'basin': -1}
        )  # Uses underlying numpy arrays in df

    csv_files = list(
        itertools.chain.from_iterable(e.glob('*.csv') for e in datasets)
    )
    if not csv_files:
        raise FileNotFoundError(
            f'No attribute CSV files found in {datasets}.'
        )
    dss = dask.compute(*(process(f) for f in csv_files))
    ds = xarray.merge(dss, join='outer', compat='no_conflicts')
    return _select_features(
        ds, features, datasets, kind='static attributes', include_coords=True
    )
