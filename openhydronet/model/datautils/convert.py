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

"""Utilities to convert legacy Caravan NetCDF/CSV into unified Zarr format."""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from openhydronet.model.datautils.netcdf import NETCDF_SUFFIXES
from openhydronet.utils.file_paths import (
    ATTRIBUTES_ZARR_NAME,
    STREAMFLOW_ZARR_NAME,
    validate_safe_path_segment,
)

LOGGER = logging.getLogger(__name__)


def _check_unique_basins(index: pd.Index, where: str) -> None:
    """Raise ValueError if ``index`` contains duplicate basin IDs."""
    dups = index[index.duplicated()]
    if len(dups) > 0:
        raise ValueError(f'Duplicate basin IDs {sorted(set(dups))} {where}')


def _require_variables(
    available: Sequence[str] | pd.Index | set[str],
    variables: Sequence[str],
    source: Path,
) -> list[str]:
    """Validate that every requested variable exists in ``available``."""
    missing = sorted(set(variables) - set(available))
    if missing:
        raise ValueError(
            f'Requested variables {missing} not found in {source}.'
        )
    return list(variables)


def convert_caravan_attributes(
    attributes_dir: Path | str,
    output_zarr_path: Path | str,
    subdatasets: Sequence[str] | None = None,
) -> xr.Dataset:
    """Converts Caravan attribute CSV files into a consolidated Zarr store.

    Parameters
    ----------
    attributes_dir : Path | str
        Directory containing Caravan attribute subdirectories or CSV files.
    output_zarr_path : Path | str
        Destination path for the attributes Zarr store.
    subdatasets : Sequence[str], optional
        Optional list of subdataset directory names to convert.

    Returns
    -------
    xr.Dataset
        The combined static attributes Dataset with dimension ('basin').
    """
    attributes_dir = Path(attributes_dir)
    output_zarr_path = Path(output_zarr_path)

    if not attributes_dir.exists():
        raise FileNotFoundError(
            f'Attributes directory not found: {attributes_dir}'
        )

    # Group attribute CSV files by subdataset directory
    if subdatasets:
        resolved_root = attributes_dir.resolve()
        csv_groups: list[list[Path]] = []
        for sub in subdatasets:
            validate_safe_path_segment(sub, label='subdataset name')
            sub_dir = attributes_dir / sub
            if not sub_dir.resolve().is_relative_to(resolved_root):
                raise ValueError(
                    f'Subdataset path {sub_dir} escapes attributes directory '
                    f'{attributes_dir}.'
                )
            if not sub_dir.is_dir():
                raise FileNotFoundError(
                    f'Subdataset directory not found: {sub_dir}'
                )
            sub_csvs = sorted(sub_dir.glob('*.csv'))
            if not sub_csvs:
                raise FileNotFoundError(
                    f'No attribute CSV files found in {sub_dir}'
                )
            csv_groups.append(sub_csvs)
    else:
        all_csvs = sorted(attributes_dir.glob('**/*.csv'))
        by_parent: dict[Path, list[Path]] = {}
        for csv_file in all_csvs:
            by_parent.setdefault(csv_file.parent, []).append(csv_file)
        csv_groups = list(by_parent.values())

    if not csv_groups:
        raise FileNotFoundError(
            f'No attribute CSV files found in {attributes_dir}'
        )

    subdataset_dfs: list[pd.DataFrame] = []
    for group_files in csv_groups:
        table_dfs: list[pd.DataFrame] = []
        seen_columns: set[str] = set()
        for csv_file in group_files:
            df = pd.read_csv(csv_file)
            if 'gauge_id' in df.columns:
                df = df.set_index('gauge_id')
            elif 'basin' in df.columns:
                df = df.set_index('basin')
            else:
                raise ValueError(
                    f"Expected 'gauge_id' or 'basin' column in {csv_file}"
                )
            df.index.name = 'basin'

            _check_unique_basins(df.index, f'in {csv_file}')
            overlap = sorted(seen_columns.intersection(df.columns))
            if overlap:
                raise ValueError(
                    f'Duplicate attribute columns {overlap} across CSV files '
                    f'in {csv_file.parent}'
                )
            seen_columns.update(df.columns)
            table_dfs.append(df)

        sub_df = pd.concat(table_dfs, axis=1)
        subdataset_dfs.append(sub_df)

    combined_df = pd.concat(subdataset_dfs, axis=0)
    combined_df.index.name = 'basin'
    _check_unique_basins(
        combined_df.index, f'across subdatasets in {attributes_dir}'
    )
    num_cols = combined_df.select_dtypes(include=[np.number]).columns
    combined_df[num_cols] = combined_df[num_cols].astype(np.float32)

    ds = combined_df.to_xarray()

    # Save as Zarr
    output_zarr_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(output_zarr_path, mode='w', consolidated=True)
    LOGGER.info('Successfully wrote attributes Zarr to %s', output_zarr_path)
    return ds


def convert_caravan_timeseries(
    timeseries_dir: Path | str,
    output_zarr_path: Path | str,
    variables: Sequence[str] | None = None,
) -> xr.Dataset:
    """Converts Caravan timeseries NetCDF/CSV files into a single Zarr store.

    Parameters
    ----------
    timeseries_dir : Path | str
        Directory containing timeseries files (e.g. timeseries/netcdf/...).
    output_zarr_path : Path | str
        Destination path for the unified timeseries Zarr store.
    variables : Sequence[str], optional
        Variables to extract (e.g. ['streamflow']). If None, extracts all.

    Returns
    -------
    xr.Dataset
        The unified timeseries Dataset with dimensions ('basin', 'date').
    """
    timeseries_dir = Path(timeseries_dir)
    output_zarr_path = Path(output_zarr_path)

    if not timeseries_dir.exists():
        raise FileNotFoundError(
            f'Timeseries directory not found: {timeseries_dir}'
        )

    # Find all visible NC (.nc / .nc4) files first, then fall back to CSV files.
    nc_files = sorted(
        p
        for p in timeseries_dir.rglob('*')
        if p.is_file()
        and not p.name.startswith('.')
        and p.suffix.lower() in NETCDF_SUFFIXES
    )
    csv_files = (
        sorted(
            p
            for p in timeseries_dir.rglob('*.csv')
            if p.is_file() and not p.name.startswith('.')
        )
        if not nc_files
        else []
    )
    files = nc_files or csv_files

    if not files:
        raise FileNotFoundError(
            f'No timeseries files (.nc/.nc4 or .csv) found in {timeseries_dir}'
        )

    datasets: list[xr.Dataset] = []
    basins: list[str] = []
    seen_basins: dict[str, Path] = {}

    for file_path in files:
        basin_id = file_path.stem
        if basin_id in seen_basins:
            raise ValueError(
                f'Duplicate basin ID {basin_id!r} in {timeseries_dir}: '
                f'{seen_basins[basin_id]} and {file_path}'
            )
        seen_basins[basin_id] = file_path

        if nc_files:
            with xr.open_dataset(file_path) as raw_ds:
                selected = (
                    raw_ds[
                        _require_variables(
                            raw_ds.data_vars, variables, file_path
                        )
                    ]
                    if variables
                    else raw_ds
                )
                ds = selected.load()
        else:
            df = pd.read_csv(file_path, parse_dates=['date'], index_col='date')
            if variables:
                df = df[_require_variables(df.columns, variables, file_path)]
            ds = df.astype(np.float32).to_xarray()

        # Cast floats to float32
        for v in ds.data_vars:
            if np.issubdtype(ds[v].dtype, np.floating):
                ds[v] = ds[v].astype(np.float32)

        datasets.append(ds)
        basins.append(basin_id)

    # Align dates across all basins
    combined_ds = xr.concat(
        datasets, dim=pd.Index(basins, name='basin'), join='outer'
    )

    # Save to Zarr
    output_zarr_path.parent.mkdir(parents=True, exist_ok=True)
    combined_ds = combined_ds.chunk('auto')
    combined_ds.to_zarr(output_zarr_path, mode='w', consolidated=True)
    LOGGER.info('Successfully wrote timeseries Zarr to %s', output_zarr_path)
    return combined_ds


def convert_caravan_to_zarr(
    caravan_dir: Path | str,
    output_dir: Path | str,
    variables: Sequence[str] | None = ('streamflow',),
) -> tuple[xr.Dataset, xr.Dataset]:
    """Converts a full Caravan directory (attributes and timeseries) to Zarr stores.

    Parameters
    ----------
    caravan_dir : Path | str
        Root directory of the Caravan dataset.
    output_dir : Path | str
        Destination directory for the converted Zarr stores.
    variables : Sequence[str], optional
        Variables to extract for timeseries. Default is ('streamflow',).

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset]
        (attributes_ds, timeseries_ds)
    """
    caravan_dir = Path(caravan_dir)
    output_dir = Path(output_dir)

    if not caravan_dir.exists():
        raise FileNotFoundError(f'Caravan directory not found: {caravan_dir}')

    attr_dir = caravan_dir / 'attributes'
    if not attr_dir.is_dir():
        raise FileNotFoundError(
            f'Caravan attributes directory not found: {attr_dir}'
        )

    ts_dir = caravan_dir / 'timeseries' / 'netcdf'
    if not ts_dir.is_dir():
        raise FileNotFoundError(
            f'Caravan timeseries directory not found: {ts_dir}'
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    attr_ds = convert_caravan_attributes(
        attr_dir, output_dir / ATTRIBUTES_ZARR_NAME
    )
    ts_ds = convert_caravan_timeseries(
        ts_dir, output_dir / STREAMFLOW_ZARR_NAME, variables=variables
    )

    return attr_ds, ts_ds
