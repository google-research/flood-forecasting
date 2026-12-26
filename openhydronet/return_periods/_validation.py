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

"""Private input validation helpers for ``openhydronet.return_periods``."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


def require_int(
    value: object,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
    type_error: type[Exception] = ValueError,
) -> int:
    """Validate that ``value`` is a non-boolean integer within bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise type_error(f'{name} must be an integer; got {value!r}.')
    ival = int(value)
    if min_val is not None and max_val is not None:
        if not (min_val <= ival <= max_val):
            raise ValueError(
                f'{name} must be in {min_val}..{max_val}; got {ival}.'
            )
    elif min_val is not None and ival < min_val:
        raise ValueError(f'{name} must be >= {min_val}; got {ival}.')
    elif max_val is not None and ival > max_val:
        raise ValueError(f'{name} must be <= {max_val}; got {ival}.')
    return ival


def validate_unit_interval_probs(
    values: ArrayLike,
    name: str,
    *,
    check_complement_precision: bool = True,
) -> NDArray[np.float64]:
    """Validate finite probabilities strictly in ``(0, 1)``."""
    probs = np.asarray(values, dtype=float)
    if not np.all((probs > 0.0) & (probs < 1.0)):
        raise ValueError(f'All {name} must be strictly in (0, 1).')
    if check_complement_precision and np.any((1.0 - probs) >= 1.0):
        raise ValueError(
            f'{name} too close to 0.0 for float64 precision '
            '(1 - p rounds to 1.0).'
        )
    return probs


def validate_return_periods(
    return_periods: ArrayLike,
    name: str = 'return_periods',
) -> NDArray[np.float64]:
    """Validate return periods ``T > 1`` within float64 precision."""
    rps = np.asarray(return_periods, dtype=float)
    if not np.all(np.isfinite(rps) & (rps > 1.0)):
        raise ValueError(
            f'All {name} must be finite and strictly greater than 1.0.'
        )
    if np.any((1.0 - 1.0 / rps) >= 1.0):
        raise ValueError(
            f'{name} exceeds float64 precision (1 - 1/T rounds to 1.0).'
        )
    return rps


def validate_real_numeric_series(series: object, name: str) -> pd.Series:
    """Validate that ``series`` is a real numeric ``pd.Series``."""
    if not isinstance(series, pd.Series):
        raise TypeError(
            f'{name} must be a pandas.Series; got {type(series).__name__}.'
        )
    dtype = series.dtype
    if (
        pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
    ):
        raise TypeError(
            f'{name} values must be real numeric flows; got dtype {dtype}.'
        )
    return series
