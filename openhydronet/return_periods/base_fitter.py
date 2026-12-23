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

"""Abstract base class for flood return period distribution fitters.

Implements data validation, base-10 logarithmic transformations, Jennings and
Benson (1969) zero-flow probability adjustment helpers, and the interface for
forward and inverse exceedance probability calculations following USGS
Bulletin 17C (England et al., 2019):
https://pubs.usgs.gov/tm/04/b05/tm4b5.pdf
"""

import abc
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from openhydronet.return_periods import exceptions

# Minimum number of positive observations required to fit a 3-parameter
# distribution reliably.
_MINIMUM_FIT_DATA_POINTS = 5

# Small value used to keep exceedance probabilities strictly within (0, 1).
PROBABILITY_EPSILON: float = 1e-6

# Largest finite log10 value whose base-10 exponential fits in float64.
_MAX_LOG10_VALUE = float(np.log10(np.finfo(float).max))


class BaseFitter(abc.ABC):
    """Abstract base class for flood frequency distribution fitters.

    Attributes:
        raw_sample: Copy of the validated 1D peak-flow record including zeros.
        num_zero_flows: Count of zero-flow years in ``raw_sample``.
        sample: Strictly positive peak-flow observations used for fitting.
        transformed_sample: ``sample`` in fitting space (``log10`` when
            ``log_transform=True``, linear discharge otherwise).
    """

    def __init__(
        self,
        data: ArrayLike,
        *,
        log_transform: bool = True,
    ):
        """Initialize the distribution fitter and validate peak flow data.

        Args:
            data: Sequence, array, or ``pd.Series`` of annual peak streamflow
                values (zeros are permitted; negatives and NaN/inf are not).
            log_transform: Whether to apply a base-10 logarithmic transform to
                the flow data prior to fitting.

        Raises:
            InvalidFlowValueError: If any flow value is negative, NaN, or
                infinite.
            NotEnoughDataError: If fewer than 5 positive flow values are
                provided.
        """
        raw = self._validate_flow_array(data, allow_zero=True).ravel()

        self.raw_sample: NDArray[np.float64] = raw
        self.num_zero_flows: int = int(np.sum(raw == 0.0))

        positive_data = raw[raw > 0.0]
        if len(positive_data) < _MINIMUM_FIT_DATA_POINTS:
            raise exceptions.NotEnoughDataError(
                'Need at least '
                f'{_MINIMUM_FIT_DATA_POINTS} positive data points to fit a '
                f'distribution; got {len(positive_data)}.'
            )

        self._log_transform = log_transform
        self.sample: NDArray[np.float64] = positive_data
        self.transformed_sample: NDArray[np.float64] = self._transform_data(
            positive_data
        )

        # Subclasses that perform low-outlier screening (e.g., GEMAFitter) set
        # _pilf_threshold in transformed space.
        self._pilf_threshold: float | None = None

    @property
    def log_transform(self) -> bool:
        """Return whether flow data are base-10 log-transformed for fitting."""
        return self._log_transform

    @property
    def record_length(self) -> int:
        """Return the count of strictly positive peak-flow observations.

        Unlike :py:attr:`total_record_length`, this excludes zero-flow years
        (``Q == 0``) from the count.
        """
        return len(self.sample)

    @property
    def total_record_length(self) -> int:
        """Return the total number of annual peaks including zero-flow years."""
        return len(self.raw_sample)

    @property
    def pilf_threshold(self) -> float:
        """Return the PILF threshold in untransformed discharge units."""
        if self._pilf_threshold is not None and np.isfinite(
            self._pilf_threshold
        ):
            return float(self._untransform_data([self._pilf_threshold])[0])
        return 0.0

    def _transform_data(self, data: ArrayLike) -> NDArray[np.float64]:
        """Transform flow values into fitting space."""
        arr = self._validate_flow_array(
            data, allow_zero=not self._log_transform
        )
        return np.asarray(
            np.log10(arr) if self._log_transform else arr, dtype=float
        )

    def _untransform_data(self, data: ArrayLike) -> NDArray[np.float64]:
        """Inverse-transform values from fitting space back to flow space."""
        arr = np.array(data, dtype=float, copy=True)
        if np.any(np.isnan(arr)):
            raise exceptions.DistributionParameterError(
                'Transformed flow quantiles cannot contain NaN.'
            )
        if self._log_transform:
            if np.any(arr > _MAX_LOG10_VALUE):
                raise exceptions.DistributionParameterError(
                    'Transformed flow quantile exceeds float64 range for '
                    f'10**x (max={float(np.max(arr)):.2f}, '
                    f'limit={_MAX_LOG10_VALUE:.2f}).'
                )
            return np.asarray(np.power(10.0, arr), dtype=float)
        if np.any(~np.isfinite(arr)):
            raise exceptions.DistributionParameterError(
                'Flow quantiles must be finite.'
            )
        return np.asarray(np.maximum(0.0, arr), dtype=float)

    def _validate_flow_array(
        self,
        flows: ArrayLike,
        *,
        allow_zero: bool = True,
    ) -> NDArray[np.float64]:
        """Validate that flow values are finite and non-negative/positive."""
        arr = np.array(flows, dtype=float, copy=True)
        non_finite = ~np.isfinite(arr)
        invalid_low = (arr < 0.0) if allow_zero else (arr <= 0.0)
        if np.any(non_finite) or np.any(invalid_low):
            bound = 'non-negative' if allow_zero else 'strictly positive'
            n_non_finite = int(np.sum(non_finite))
            n_low = int(np.sum(invalid_low & ~non_finite))
            details: list[str] = []
            if n_non_finite:
                details.append(f'{n_non_finite} NaN/infinite')
            if n_low:
                min_val = float(np.min(arr[invalid_low & ~non_finite]))
                details.append(f'{n_low} below bound (min={min_val:g})')
            raise exceptions.InvalidFlowValueError(
                f'Flow values must be finite and {bound}; found '
                f'{", ".join(details)}.'
            )
        return arr

    def _check_exceedance_probabilities(
        self,
        exceedance_probabilities: ArrayLike,
    ) -> NDArray[np.float64]:
        """Validate that exceedance probabilities lie strictly in ``(0, 1)``."""
        probs = np.asarray(exceedance_probabilities, dtype=float)
        if (
            np.any(~np.isfinite(probs))
            or np.any(probs <= 0)
            or np.any(probs >= 1)
        ):
            raise ValueError(
                'All exceedance probabilities must be strictly in (0, 1).'
            )
        if np.any((1.0 - probs) >= 1.0):
            raise ValueError(
                'Exceedance probability is too close to 0.0 for float64 '
                'precision (1 - p rounds to 1.0).'
            )
        return probs

    def _clip_probabilities(
        self,
        probabilities: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Clamp probabilities strictly inside ``(0, 1)``."""
        return np.asarray(
            np.clip(
                probabilities,
                PROBABILITY_EPSILON,
                1.0 - PROBABILITY_EPSILON,
            ),
            dtype=float,
        )

    def _exceedance_with_zero_adjustment(
        self,
        flows: ArrayLike,
        cond_exceedance_fn: Callable[
            [NDArray[np.float64]], NDArray[np.float64]
        ],
    ) -> NDArray[np.float64]:
        """Apply Jennings-Benson (1969) zero-flow adjustment to exceedance.

        When zero-flow years are present (``num_zero_flows > 0``), scales the
        conditional positive-flow exceedance probability by
        ``p_pos = N_pos / N_total``. In log-transformed space, ``Q == 0`` maps
        to ``p_pos``; in linear space, ``Q == 0`` is evaluated continuously on
        the conditional distribution and scaled by ``p_pos``.
        """
        arr = self._validate_flow_array(flows, allow_zero=True)
        p_pos = float(self.record_length) / float(self.total_record_length)
        pos_mask = (
            arr > 0.0 if self._log_transform else np.ones(arr.shape, dtype=bool)
        )
        probs = np.full(arr.shape, p_pos, dtype=float)
        if np.any(pos_mask):
            probs[pos_mask] = p_pos * cond_exceedance_fn(
                self._transform_data(arr[pos_mask])
            )
        return self._clip_probabilities(probs)

    def _quantiles_with_zero_adjustment(
        self,
        exceedance_probabilities: ArrayLike,
        cond_quantile_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    ) -> NDArray[np.float64]:
        """Apply Jennings-Benson (1969) zero-flow adjustment to quantiles.

        Maps exceedance probabilities ``p >= N_pos / N_total`` to ``0.0`` and
        evaluates ``cond_quantile_fn(p / p_pos)`` in fitting space otherwise.
        """
        probs = self._check_exceedance_probabilities(exceedance_probabilities)
        p_pos = float(self.record_length) / float(self.total_record_length)
        cond_probs = probs / p_pos
        result = np.zeros_like(probs, dtype=float)
        valid_mask = cond_probs < 1.0
        if np.any(valid_mask):
            transformed = cond_quantile_fn(cond_probs[valid_mask])
            result[valid_mask] = self._untransform_data(transformed)
        return result

    @abc.abstractmethod
    def exceedance_probabilities_from_flow_values(
        self,
        flows: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate annual exceedance probabilities for given flow values.

        Args:
            flows: Sequence, array, or ``pd.Series`` of discharge values.

        Returns:
            NumPy array of annual exceedance probabilities.

        Raises:
            InvalidFlowValueError: If any flow value is negative or non-finite.
        """

    @abc.abstractmethod
    def flow_values_from_exceedance_probabilities(
        self,
        exceedance_probabilities: ArrayLike,
    ) -> NDArray[np.float64]:
        """Calculate flow quantiles for given exceedance probabilities.

        Args:
            exceedance_probabilities: Annual exceedance probabilities in
                ``(0, 1)``.

        Returns:
            NumPy array of fitted discharge quantiles.

        Raises:
            ValueError: If any exceedance probability is outside ``(0, 1)`` or
                too close to ``0.0`` for float64 precision.
            DistributionParameterError: If the untransformed flow quantile is
                NaN or overflows float64 range.
        """
