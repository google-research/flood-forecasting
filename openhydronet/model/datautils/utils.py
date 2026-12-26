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

from pathlib import Path

from xarray.core.dataarray import DataArray
from xarray.core.dataset import Dataset


def load_basin_file(basin_file: Path) -> list[str]:
    """Load list of basins from text file.

    Note: Basins names are not allowed to end with '_period*'

    Parameters
    ----------
    basin_file : Path
        Path to a basin txt file. File has to contain one basin id per row, while empty rows are ignored.

    Returns
    -------
    list[str]
        List of basin ids as strings.

    Raises
    ------
    ValueError
        In case of invalid basin names that would cause problems internally.
    """
    with basin_file.open('r') as fp:
        basins = sorted(basin.strip() for basin in fp if basin.strip())

    # sanity check basin names
    problematic_basins = [
        basin for basin in basins if basin.split('_')[-1].startswith('period')
    ]
    if problematic_basins:
        msg = [
            f'The following basin names are invalid {problematic_basins}. Check documentation of the ',
            "'load_basin_file()' functions for details.",
        ]
        raise ValueError(' '.join(msg))

    return basins


def infer_datetime_coord(xr: DataArray | Dataset) -> str:
    """Checks for coordinate with 'date' in its name and returns the name.

    Parameters
    ----------
    xr : DataArray | Dataset
        Array to infer coordinate name of.

    Returns
    -------
    str
        Name of datetime coordinate name.

    Raises
    ------
    RuntimeError
        If none or multiple coordinates with 'date' in its name are found.
    """
    candidates = [c for c in list(xr.coords) if 'date' in c]
    if len(candidates) > 1:
        raise RuntimeError(
            "Found multiple coordinates with 'date' in its name."
        )
    if not candidates:
        raise RuntimeError(
            "Did not find any coordinate with 'date' in its name"
        )

    return candidates[0]
