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
"""Viewport wind-particle JSON formatter calling frontend.weather_fetcher."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from frontend.weather_fetcher.fetcher import (
    compute_wind_speed_and_direction,
    fetch_wind_grid,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np


def extract_wind_vectors(  # noqa: PLR0913, PLR0917
    arrays: Mapping[str, np.ndarray],
    stream_info: Mapping[str, Mapping[str, Any]],
    model_key: str,
    step_idx: int = 0,
    subsample: int = 2,
    bbox: tuple[float, float, float, float] | None = None,
    *,
    bilinear: bool = False,
) -> dict[str, Any]:
    """Format subsampled 10 m U/V wind vectors for client-side streamlines.

    Returns the `fetch_wind_grid` payload unchanged: `u`/`v` hold `nx * ny`
    values in row-major order with `None` for masked cells, and
    `header["missing_count"]` counts them. `FileNotFoundError` (wind streams
    not synced) and `ValueError` (unknown model, lead not stored, bad
    `step_idx`/`subsample`/`bbox`) propagate from `frontend.weather_fetcher`.
    """
    return fetch_wind_grid(
        arrays,
        stream_info,
        model_key=model_key,
        step_idx=step_idx,
        subsample=subsample,
        bbox=bbox,
        bilinear=bilinear,
    )


format_wind_vectors = extract_wind_vectors

__all__ = [
    'compute_wind_speed_and_direction',
    'extract_wind_vectors',
    'format_wind_vectors',
]
