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

"""Stdlib-only read-only public bucket URI constants for error hints.

All URIs defined here are surfaced **solely** inside missing-argument error
hints and documentation examples; runtime code must never treat them as
implicit defaults or silent fallbacks.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

PUBLIC_BUCKET_ROOT: Final[str] = 'gs://open-multimet-public'

PUBLIC_HYDROATLAS_URI: Final[str] = (
    f'{PUBLIC_BUCKET_ROOT}/ancillary-data/hydroatlas'
)
PUBLIC_HYDROATLAS_GDB_URI: Final[str] = (
    f'{PUBLIC_HYDROATLAS_URI}/BasinATLAS_v10.gdb'
)
PUBLIC_ERA5_CLIMATE_URI: Final[str] = f'{PUBLIC_HYDROATLAS_URI}/era5_climate'

PUBLIC_ARCHIVE_URI_HINTS: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        'CPC': (
            f'{PUBLIC_BUCKET_ROOT}/gridded-data-archives/CPC/daily_surface.zarr'
        ),
        'ERA5_LAND': (
            f'{PUBLIC_BUCKET_ROOT}/gridded-data-archives/ERA5_LAND/'
            'daily_surface.zarr'
        ),
        # Staged 0.1° archive pending ECMWF redistribution clearance; see
        # format_archive_uri_hint() for the 0.25° CC-BY-4.0 alternatives.
        'HRES': (
            f'{PUBLIC_BUCKET_ROOT}/gridded-data-archives/HRES/'
            'daily_surface.zarr'
        ),
        'IMERG': (
            f'{PUBLIC_BUCKET_ROOT}/gridded-data-archives/IMERG/'
            'daily_surface.zarr'
        ),
    }
)
PUBLIC_ERA5_LAND_ZARR_URI: Final[str] = PUBLIC_ARCHIVE_URI_HINTS['ERA5_LAND']
PUBLIC_HRES_ZARR_URI: Final[str] = PUBLIC_ARCHIVE_URI_HINTS['HRES']


def format_archive_uri_hint(product_name: object) -> str:
    """Return a leading-space parenthetical URI hint for hosted archives.

    Returns ``' (e.g. gs://open-multimet-public/...)'`` for hosted gridded
    products (``CPC``, ``ERA5_LAND``, ``HRES``, ``IMERG``), and ``''`` for
    unlisted products or non-string / empty inputs so callers can safely
    interpolate the result inside exception messages.
    """
    if isinstance(product_name, str):
        key = product_name.strip().upper()
    else:
        enum_name = getattr(product_name, 'name', None)
        if not isinstance(enum_name, str):
            return ''
        key = enum_name.strip().upper()
    uri = PUBLIC_ARCHIVE_URI_HINTS.get(key)
    if not uri:
        return ''
    if key == 'HRES':
        return (
            f' (e.g. {uri}; 0.1° archive is staged pending ECMWF '
            'redistribution clearance; for the 0.25° CC-BY-4.0 alternative, '
            'use --source open_data or --source wb2)'
        )
    return f' (e.g. {uri})'
