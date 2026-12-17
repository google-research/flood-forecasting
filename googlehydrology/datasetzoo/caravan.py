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

from googlehydrology.datautils.netcdf import (
    NETCDF_SUFFIXES,
    has_netcdf_files,
    load_netcdf_attributes,
    load_netcdf_timeseries,
)
from googlehydrology.utils.tqdm import AutoRefreshTqdm as tqdm

LOGGER = logging.getLogger(__name__)


def _find_zarr_store(
    path: Path | str, preferred_names: list[str]
) -> Path | None:
    """Finds a Zarr store given a directory or file path."""
    path_str = str(path)
    if path_str.startswith('gs://') or path_str.startswith('gs:/'):
        if path_str.endswith('.zarr'):
            return Path(path_str)
        if preferred_names:
            return Path(f"{path_str.rstrip('/')}/{preferred_names[0]}")
        return Path(path_str)

    p = Path(path)
    if (
        p.suffix == '.zarr'
        or (p / '.zgroup').exists()
        or (p / 'zarr.json').exists()
        or (p / '.zmetadata').exists()
    ):
        return p
    for name in preferred_names:
        candidate = p / name
        if candidate.exists() and (
            candidate.suffix == '.zarr'
            or (candidate / '.zgroup').exists()
            or (candidate / 'zarr.json').exists()
            or (candidate / '.zmetadata').exists()
        ):
            return candidate
    return None


def load_caravan_attributes(
    data_dir: Path | str,
    basins: list[str] | None = None,
    subdataset: str | None = None,
    features: list[str] | None = None,
) -> xarray.Dataset:
    """Load the attributes of the Caravan dataset.

    Supports Zarr stores (preferred), local NetCDF directories, and legacy
    Caravan CSV directories.

    Parameters
    ----------
    data_dir : Path | str
        Path to attributes Zarr store or root directory of Caravan attributes.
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
    zarr_store = _find_zarr_store(
        data_dir, ['attributes.zarr', 'attributes', 'statics.zarr', 'statics']
    )
    if zarr_store is not None:
        LOGGER.debug('Loading attributes from Zarr store: %s', zarr_store)
        store_path = zarr_store.as_posix().replace('gs:/', 'gs://')
        ds = xarray.open_zarr(store_path, chunks='auto')
        if features:
            missing_features = sorted(
                set(features) - (set(ds.data_vars) | set(ds.coords))
            )
            if missing_features:
                raise ValueError(
                    f'Requested static attributes {missing_features} not found '
                    f'in {zarr_store}.'
                )
            ds = ds[features]
        if basins:
            if 'basin' in ds.coords:
                missing = set(basins).difference(ds.coords['basin'].data)
                if missing:
                    raise ValueError(
                        f'{len(missing)} basins are missing static attributes: '
                        f'{", ".join(missing)}'
                    )
                ds = ds.sel(basin=basins)
        return ds

    data_path = Path(data_dir)
    if data_path.is_file() and data_path.suffix.lower() in NETCDF_SUFFIXES:
        raise ValueError(
            f'Expected a directory containing NetCDF files, got file: '
            f'{data_path}. Pass its parent directory instead.'
        )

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
    if subdataset:
        subdataset_dir = data_dir / 'attributes' / subdataset
        if not subdataset_dir.is_dir():
            raise FileNotFoundError(
                f'No subdataset {subdataset} found at {subdataset_dir}.'
            )
        subdataset_dirs = [subdataset_dir]
    else:
        attr_dir = data_dir / 'attributes' if (data_dir / 'attributes').is_dir() else data_dir
        subdataset_dirs = [
            d for d in attr_dir.glob('*') if d.is_dir()
        ]

    if basins:
        subdataset_names = list(set(x.split('_')[0] for x in basins))
        if subdataset:
            if len(subdataset_names) > 1 or subdataset_names[0] != subdataset:
                raise ValueError(
                    'At least one of the passed basins is not part of the passed subdataset.'
                )
        else:
            attr_dir = data_dir / 'attributes' if (data_dir / 'attributes').is_dir() else data_dir
            missing_subdatasets = [
                s
                for s in subdataset_names
                if not (attr_dir / s).is_dir()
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

    if basins:
        missing = set(basins).difference(ds.coords['basin'].data)
        if missing:
            raise ValueError(
                f'{len(missing)} basins are missing static attributes: {", ".join(missing)}'
            )
        ds = ds.sel(basin=basins)

    return ds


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
    zarr_store = _find_zarr_store(
        data_dir,
        ['streamflow.zarr', 'targets.zarr', 'timeseries.zarr', 'timeseries'],
    )
    if zarr_store is not None:
        LOGGER.debug('Loading timeseries from Zarr store: %s', zarr_store)
        store_path = zarr_store.as_posix().replace('gs:/', 'gs://')
        ds = xarray.open_zarr(store_path, chunks='auto')
        if target_features:
            missing_targets = sorted(set(target_features) - set(ds.data_vars))
            if missing_targets:
                raise ValueError(
                    f'Requested target features {missing_targets} not found in '
                    f'{zarr_store}.'
                )
            ds = ds[target_features]
        if basins:
            ds = ds.sel(basin=basins)
        return ds

    data_path = Path(data_dir)
    if data_path.is_file() and data_path.suffix.lower() in NETCDF_SUFFIXES:
        raise ValueError(
            f'Expected a directory containing NetCDF files, got file: '
            f'{data_path}. Pass its parent directory instead.'
        )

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

    def basin_to_path(basin: str) -> Path:
        subdataset = basin.partition('_')[0]
        kind = 'csv' if csv else 'netcdf'
        ext = 'csv' if csv else 'nc'
        path = data_dir / 'timeseries' / kind / subdataset / f'{basin}.{ext}'
        if path.is_file():
            return path
        raise FileNotFoundError(f'No basin file found at {path}.')

    def select(ds: xarray.Dataset) -> xarray.Dataset:
        return ds[target_features]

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

    def open_dataset(ds_path: Path) -> tuple[xarray.Dataset, float, float]:
        ds = select(xarray.open_dataset(ds_path, **open_dataset_args))
        first_date, last_date = ds['date'].isel(date=[0, -1]).data
        return ds, first_date, last_date

    def open_datasets(
        batch_paths: tuple[Path],
    ) -> Iterator[tuple[xarray.Dataset, float, float]]:
        dss, n = map(open_dataset, batch_paths), len(batch_paths)
        yield from tqdm(
            dss, desc='Read', unit='file', leave=False, disable=bar_off, total=n
        )

    def date_step(basin: str, ds: xarray.Dataset) -> pd.Timedelta | None:
        """Return the most common timestep of a basin, capped at one day.

        Raises ValueError if the dates are not a strictly increasing datetime
        index. Raises if timestamps are off the most common step or missing.
        """
        min_dates = 2  # a step needs two dates
        index = ds.indexes['date']
        if not isinstance(index, pd.DatetimeIndex):
            raise ValueError(  # noqa: TRY004 (bad data, not a bad argument)
                f'Basin {basin}: the date coordinate must be datetimes, got '
                f'{index.dtype}. Check that the time axis is decoded.'
            )
        if not index.is_unique:
            raise ValueError(f'Basin {basin}: the dates contain duplicates.')
        if not index.is_monotonic_increasing:
            raise ValueError(f'Basin {basin}: the dates are not sorted.')
        if len(index) < min_dates:
            return None
        diffs = pd.Series(np.diff(index.to_numpy()))
        counts = diffs.value_counts()
        step = min(counts[counts == counts.max()].index)  # smallest on a tie
        # Monthly or coarser data stays on a daily grid.
        common = pd.Timedelta(step)
        step = min(common, pd.Timedelta(days=1))
        irregular = int((diffs % step != pd.Timedelta(0)).sum())
        if irregular:
            raise ValueError(
                f'Basin {basin}: the dates are not on a constant step. The '
                f'most common step is {step_name(step)}, and {irregular} '
                'steps are not a whole number of it. Use one timestep '
                'throughout the record.'
            )
        gaps = diffs[(diffs > common) & (diffs % common == pd.Timedelta(0))]
        if len(gaps):
            raise ValueError(
                f'Basin {basin}: the record has {len(gaps)} gaps '
                f'({int((gaps // common - 1).sum())} missing steps of '
                f'{step_name(common)}, largest {step_name(gaps.max())}). '
                'Provide a continuous time index and mark missing values '
                'as NaN.'
            )
        return step

    def step_name(step: pd.Timedelta) -> str:
        days, remainder = divmod(step, pd.Timedelta(days=1))
        if not remainder:
            return f'{days}D'
        name = pd.tseries.frequencies.to_offset(step).freqstr
        return name if name[0].isdigit() else f'1{name}'

    def process_batch(batch_paths: Iterable[Path]) -> xarray.Dataset:
        names = [p.stem for p in batch_paths]
        datasets, starts, ends = zip(*open_datasets(batch_paths))
        start, end = min(starts), max(ends)
        steps = {
            n: date_step(n, ds) for n, ds in zip(names, datasets, strict=True)
        }
        known = {n: s for n, s in steps.items() if s is not None}
        if len(set(known.values())) > 1:
            listing = ', '.join(
                f'{n}: {step_name(s)}' for n, s in known.items()
            )
            raise ValueError(
                f'Basins in one batch have different timesteps ({listing}). '
                'Use one timestep for all basins.'
            )
        # A batch of single-timestep files has no step and defaults to daily.
        freq = next(iter(known.values()), pd.Timedelta(days=1))
        date = pd.date_range(start=start, end=end, freq=freq, name='date')
        for name, ds in zip(names, datasets, strict=True):
            off_grid = ds.isel(date=~ds.indexes['date'].isin(date))
            dropped = sum(
                int(off_grid[v].notnull().sum())  # noqa: PD004 (xarray)
                for v in off_grid
            )
            if dropped:
                raise ValueError(
                    f'Basin {name}: {dropped} values have timestamps that '
                    f'are not on the {step_name(freq)} grid of the batch. '
                    'Align the timestamps of all basins.'
                )
        datasets = [ds.reindex(date=date) for ds in datasets]
        return combine(datasets, join='override')

    def batchify() -> Iterator[xarray.Dataset]:
        batches = map(process_batch, itertools.batched(paths, batch_size))
        total = math.ceil(len(paths) / batch_size)
        yield from tqdm(
            batches, desc='Gather', unit='batch', total=total, disable=bar_off
        )

    return combine(tuple(batchify()), join='outer').assign_coords(basin=basins)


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

    dss = map(
        process,
        itertools.chain.from_iterable(e.glob('*.csv') for e in datasets),
    )
    dss = dask.compute(*dss)

    return xarray.merge(dss, join='outer', compat='no_conflicts')
