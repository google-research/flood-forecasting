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
"""Lightweight geographic bbox, zoom, and XYZ tile validation helpers.

Avoids heavy top-level imports (no ``xarray``, ``pyogrio``, or ``numpy``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

type BBox = tuple[float, float, float, float]

_MAX_LAT_DEG: float = 90.0
_MAX_LON_DEG: float = 180.0
_FULL_LON_SPAN_DEG: float = 360.0
_HIGH_ZOOM_SPAN_GUARD_MIN_ZOOM: int = 8
_SPAN_BASE_ZOOM: int = 4
_MIN_HIGH_ZOOM_SPAN_DEG: float = 2.0


def _is_bool(val: object) -> bool:
    if isinstance(val, bool):
        return True
    item = getattr(val, 'item', None)
    return (
        getattr(val, 'ndim', None) == 0
        and callable(item)
        and isinstance(item(), bool)
    )


def is_strict_int(val: object) -> bool:
    """Return True iff ``val`` is a Python ``int`` and not a bool."""
    return isinstance(val, int) and not _is_bool(val)


def validate_zoom(
    zoom: object,
    *,
    min_zoom: int = 0,
    max_zoom: int = 22,
    label: str = 'zoom',
) -> int:
    """Validate that ``zoom`` is a strict int in ``[min_zoom, max_zoom]``."""
    if not is_strict_int(zoom) or not (min_zoom <= zoom <= max_zoom):  # type: ignore[operator]
        raise ValueError(
            f'{label} must be an int in [{min_zoom}, {max_zoom}]; got {zoom!r}.'
        )
    return int(zoom)  # type: ignore[arg-type]


def validate_tile_coords(
    z: object,
    x: object,
    y: object,
    *,
    min_zoom: int = 0,
    max_zoom: int = 22,
) -> int:
    """Validate Web Mercator tile coordinates and return ``2**z``."""
    for name, val in (('z', z), ('x', x), ('y', y)):
        if not is_strict_int(val):
            raise ValueError(f'Tile coordinate {name} must be int; got {val!r}')
    zi = validate_zoom(
        z, min_zoom=min_zoom, max_zoom=max_zoom, label='Tile zoom z'
    )
    xi, yi = int(x), int(y)  # type: ignore[arg-type]
    n_tiles = 1 << zi
    if not (0 <= xi < n_tiles) or not (0 <= yi < n_tiles):
        raise ValueError(
            f'Tile ({zi}, {xi}, {yi}) out of range for z={zi} '
            f'(0..{n_tiles - 1})'
        )
    return n_tiles


def normalize_bboxes(
    min_lon: float, min_lat: float, max_lon: float, max_lat: float
) -> tuple[BBox, ...]:
    """Validate bbox and split across ±180° for antimeridian/unwrapped spans."""
    coords = (min_lon, min_lat, max_lon, max_lat)
    if any(_is_bool(v) for v in coords):
        raise ValueError('Bounding box coordinates must be numeric, not bool.')
    try:
        lon0, lat0, lon1, lat1 = (float(v) for v in coords)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid bounding box: {coords!r}.') from exc
    if not all(math.isfinite(v) for v in (lon0, lat0, lon1, lat1)):
        raise ValueError(f'Bounding box must be finite; got {coords!r}.')
    if lat0 < -_MAX_LAT_DEG or lat1 > _MAX_LAT_DEG or lat0 > lat1:
        raise ValueError(
            f'Invalid latitude bounds [{lat0}, {lat1}]; expected [-90, 90].'
        )
    if lon0 > lon1:
        if -_MAX_LON_DEG <= lon0 <= _MAX_LON_DEG and (
            -_MAX_LON_DEG <= lon1 <= _MAX_LON_DEG
        ):
            return (
                (lon0, lat0, _MAX_LON_DEG, lat1),
                (-_MAX_LON_DEG, lat0, lon1, lat1),
            )
        raise ValueError(f'Invalid longitude bounds [{lon0}, {lon1}].')
    if (lon1 - lon0) >= _FULL_LON_SPAN_DEG:
        return ((-_MAX_LON_DEG, lat0, _MAX_LON_DEG, lat1),)

    w_min = ((lon0 + _MAX_LON_DEG) % _FULL_LON_SPAN_DEG) - _MAX_LON_DEG
    w_max = ((lon1 + _MAX_LON_DEG) % _FULL_LON_SPAN_DEG) - _MAX_LON_DEG
    if w_max == -_MAX_LON_DEG and lon1 > lon0:
        w_max = _MAX_LON_DEG
    if w_min > w_max:
        return (
            (w_min, lat0, _MAX_LON_DEG, lat1),
            (-_MAX_LON_DEG, lat0, w_max, lat1),
        )
    return ((w_min, lat0, w_max, lat1),)


def bbox_overlap_mask(
    boxes: np.ndarray, sub_bboxes: Sequence[BBox]
) -> np.ndarray:
    """Return boolean mask of ``(N, 4)`` boxes overlapping ``sub_bboxes``."""
    import numpy as np  # noqa: PLC0415

    in_view = np.zeros(len(boxes), dtype=bool)
    for x0, y0, x1, y1 in sub_bboxes:
        in_view |= (
            (boxes[:, 2] >= x0)
            & (boxes[:, 0] <= x1)
            & (boxes[:, 3] >= y0)
            & (boxes[:, 1] <= y1)
        )
    return in_view


def check_bbox_span(
    sub_bboxes: Sequence[BBox],
    zoom: int,
    *,
    extra_max_span: float | None = None,
    context: str = '',
) -> None:
    """Reject overly wide bboxes for high zoom levels or ``extra_max_span``."""
    caps: list[float] = []
    if extra_max_span is not None:
        caps.append(extra_max_span)
    if zoom >= _HIGH_ZOOM_SPAN_GUARD_MIN_ZOOM:
        caps.append(
            max(
                _MIN_HIGH_ZOOM_SPAN_DEG,
                _FULL_LON_SPAN_DEG / float(1 << (zoom - _SPAN_BASE_ZOOM)),
            )
        )
    if not caps:
        return
    max_span = min(caps)
    lon_span = sum(b[2] - b[0] for b in sub_bboxes)
    lat_span = sub_bboxes[0][3] - sub_bboxes[0][1]
    if lon_span > max_span or lat_span > max_span:
        suffix = f' ({context})' if context else ''
        raise ValueError(
            f'Bounding box span ({lon_span:.2f}° x {lat_span:.2f}°) exceeds '
            f'maximum {max_span:.2f}° allowed at zoom {zoom}{suffix}.'
        )


__all__ = [
    'BBox',
    'bbox_overlap_mask',
    'check_bbox_span',
    'is_strict_int',
    'normalize_bboxes',
    'validate_tile_coords',
    'validate_zoom',
]
