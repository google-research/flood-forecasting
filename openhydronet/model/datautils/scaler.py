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

"""Scaler utilities."""

from collections.abc import Hashable, Iterator
from pathlib import Path
from typing import Protocol

import dask
import dask.array
import numpy as np
import pandas as pd
import xarray as xr

from openhydronet.utils.file_paths import SCALER_ZARR_NAME

SCALER_FILE_NAME = SCALER_ZARR_NAME
LEGACY_SCALER_FILE_NAME = 'scaler.nc'


_VALID_NORMALIZATION_METHODS = (
    'max',
    'mean',
    'median',
    'min',
    'minmax',
    'none',
    'std',
)


class _ScalerConfig(Protocol):
    @property
    def run_dir(self) -> Path | None: ...

    @property
    def is_finetuning(self) -> bool: ...

    @property
    def base_run_dir(self) -> Path: ...


def resolve_scaler_dir(
    cfg: _ScalerConfig, *, is_train: bool = False
) -> Path | None:
    """Resolve the directory used to load ``scaler.zarr`` or ``scaler.nc``.

    During fine-tuning, training starts from ``cfg.base_run_dir`` (and later
    saves the extended scaler to ``cfg.run_dir``), whereas validation/test
    loads the extended scaler from ``cfg.run_dir`` if it exists and falls back
    to ``cfg.base_run_dir`` for legacy fine-tuned runs.
    """
    run_dir: Path | None = getattr(cfg, 'run_dir', None)
    if not getattr(cfg, 'is_finetuning', False):
        return run_dir
    if (
        not is_train
        and run_dir is not None
        and any(
            (run_dir / name).exists()
            for name in (SCALER_FILE_NAME, LEGACY_SCALER_FILE_NAME)
        )
    ):
        return run_dir
    return cfg.base_run_dir


def _dedup_scaler_feature_names(names: list[str]) -> list[str]:
    """Drop synthetic ``_obs`` / ``_sim`` copies when the base name is listed."""
    name_set = set(names)
    return [
        name
        for name in names
        if not (
            (name.endswith('_obs') and name[:-4] in name_set)
            or (name.endswith('_sim') and name[:-4] in name_set)
        )
    ]


def _calc_stats(dataset: xr.Dataset, needed: set[str]):
    # Promote integer/boolean variables to float64 before squaring so naive
    # variance (E[X**2] - E[X]**2) cannot overflow narrow integer dtypes, while
    # leaving float32/float64 variables untouched for numerical bit-identity.
    non_float_vars = {
        name: da.astype(np.float64)
        for name, da in dataset.data_vars.items()
        if not np.issubdtype(da.dtype, np.floating)
    }
    work_ds = dataset.assign(non_float_vars) if non_float_vars else dataset

    stats = {
        'mean': work_ds.mean(skipna=True),
        'median': (
            work_ds.quantile(q=0.5, skipna=True).drop_vars(
                'quantile', errors='ignore'
            )
            if 'median' in needed
            else None
        ),
        'min': (
            work_ds.min(skipna=True) if {'min', 'minmax'} & needed else None
        ),
        'max': (
            work_ds.max(skipna=True) if {'max', 'minmax'} & needed else None
        ),
    }

    stats['minmax'] = (
        stats['max'] - stats['min'] if 'minmax' in needed else None
    )

    # https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance (Naive):
    # Var(X) = E[X**2] - E**2[X] instead of xr.std that subtracts mean from all
    # elements, to force dask work element wise. Non negative var failsafes if
    # there is propagating cancellation. For benchmark ds abs error was < 0.0001
    var = (work_ds**2).mean(skipna=True) - stats['mean'] ** 2
    stats['std'] = var.clip(min=0) ** 0.5

    return stats


def _calc_types(
    dataset: xr.Dataset,
    types: dict[Hashable, str],
    none_value: float,
    stats: dict[str, xr.DataArray],
) -> Iterator[xr.DataArray]:
    """Yield pre-calculated statistics for each feature."""
    for feature in dataset.data_vars:
        a_type = types[feature].lower()
        if a_type == 'none':
            yield xr.DataArray(none_value, name=feature)
        elif a_type not in stats:
            raise ValueError(
                f'Unknown method {a_type!r} for feature {feature!r}. '
                f'Valid methods: {list(_VALID_NORMALIZATION_METHODS)}.'
            )
        else:
            yield stats[a_type][feature]


class Scaler:
    """Scaler for a dataset that contains multiple features.

    Parameters
    ----------
    scaler_dir : pathlib.Path
        Directory for loading a pre-calculated scaler or saving this scaler if it is calculated.
    calculate_scaler : bool
        Flag to indicate if the scaler should be computed (the alternative is to load an existing scaler file).
    custom_normalization : dict[str, dict[str, str]] | None
        Feature-specific scaling instructions mapping feature name to
        ``centering`` and/or ``scaling`` type (``mean``, ``median``, ``min``,
        ``max``, ``minmax``, ``std``, or ``none``).
    dataset : xr.Dataset | None
        Dataset to use for calculating a new scaler. Cannot be supplied if `calculate_scaler` is False.

    Raises
    -------
    ValueError for incompatible loading/calculating instructions.
    """

    def __init__(
        self,
        scaler_dir: Path | None,
        calculate_scaler: bool,
        custom_normalization: dict[str, dict[str, str]] | None = None,
        dataset: xr.Dataset | None = None,
    ) -> None:
        """Initialize the scaler."""
        # Consistency check.
        if not calculate_scaler and dataset is not None:
            raise ValueError(
                'Do not pass a dataset if you are loading a pre-calculated scaler.'
            )

        # Load or calculate scaling parameters.
        self.scaler = None
        self.scaler_dir = scaler_dir
        self._custom_normalization = custom_normalization or {}
        if not calculate_scaler:
            self.load()
            self.check_zero_scale()
        elif dataset is not None:
            self.calculate(dataset)

    def load(self) -> None:
        """Load a pre-computed scaler dataset from zarr or pickle-free netCDF."""
        if self.scaler_dir is None:
            raise ValueError(
                'Cannot load scaler: scaler_dir is None (set cfg.run_dir or '
                'cfg.base_run_dir).'
            )
        scaler_zarr = self.scaler_dir / SCALER_FILE_NAME
        scaler_nc = self.scaler_dir / LEGACY_SCALER_FILE_NAME
        if scaler_zarr.exists():
            self.scaler = xr.open_zarr(scaler_zarr).load()
        elif scaler_nc.exists():
            with scaler_nc.open('rb') as f:
                self.scaler = xr.load_dataset(f)
        else:
            raise FileNotFoundError(f'Scaler file not found at {scaler_zarr}')

    def calculate(
        self,
        dataset: xr.Dataset,
    ):
        # Option for custom scaling for each feature.
        centering_types = {feature: 'mean' for feature in dataset.data_vars}
        scaling_types = {feature: 'std' for feature in dataset.data_vars}
        for feature, norm in self._custom_normalization.items():
            if feature not in dataset.data_vars:
                continue
            if not isinstance(norm, dict):
                raise ValueError(
                    f'custom_normalization for feature {feature!r} must be a '
                    f'dict with optional "centering"/"scaling" keys, got '
                    f'{norm!r}.'
                )
            for key, target in (
                ('centering', centering_types),
                ('scaling', scaling_types),
            ):
                if key in norm:
                    method = norm[key]
                    if not isinstance(method, str) or not method.strip():
                        raise ValueError(
                            f'custom_normalization[{feature!r}][{key!r}] must '
                            f'be a method name in '
                            f'{list(_VALID_NORMALIZATION_METHODS)}, got '
                            f'{method!r}.'
                        )
                    target[feature] = method.strip().lower()

        needed = set(centering_types.values()) | set(scaling_types.values())
        stats = _calc_stats(dataset, needed)

        # Select the appropriate center and scale statistic for each feature.
        center = xr.merge(_calc_types(dataset, centering_types, 0.0, stats))
        scale = xr.merge(_calc_types(dataset, scaling_types, 1.0, stats))

        # Combine parameters into a single xarray.Dataset with a 'parameter' coordinate.
        param_names = ['center', 'scale', 'mean', 'std']
        param_index = pd.Index(param_names, name='parameter', dtype=object)
        scaler = xr.concat(
            [center, scale, stats['mean'], stats['std']], 
            dim=param_index
        )

        # Expand the scaler dataset to include 'obs' and 'sim' versions of all variables.
        obs_scaler = scaler.rename(
            {var: f'{var}_obs' for var in scaler.data_vars}
        )
        sim_scaler = scaler.rename(
            {var: f'{var}_sim' for var in scaler.data_vars}
        )
        scaler = xr.merge([scaler, obs_scaler, sim_scaler])

        # Handle cases where part of the scaler is already calculated. Simply add new features.
        if self.scaler is not None:
            self.scaler = xr.merge([self.scaler, scaler])
        else:
            self.scaler = scaler

        if not is_any_lazy(
            self.scaler
        ):  # ensure allowing side-effects on compute
            self.scaler = self.scaler.chunk('auto')

    def save(self):
        if self.scaler is None:
            raise ValueError(
                'You are trying to save a scaler that has not been computed.'
            )
        if self.scaler_dir is None:
            raise ValueError(
                'Cannot save scaler: scaler_dir is None (set cfg.run_dir).'
            )
        _assert_computed(self.scaler)

        self.scaler_dir.mkdir(parents=True, exist_ok=True)
        scaler_file = self.scaler_dir / SCALER_FILE_NAME
        self.scaler.to_zarr(scaler_file, mode='w')

    def check_zero_scale(self) -> None:
        """Check scaler parameters are finite and applied scales are non-zero.

        Raises
        ------
        ValueError
            If any feature has a zero ``scale`` parameter, or if any feature
            has a ``NaN`` or ``Inf`` value in any of its ``center``, ``scale``,
            ``mean``, or ``std`` parameters.
        """
        _assert_computed(self.scaler)

        # Only the applied scale is a divisor in scale()/unscale(). For
        # default-scaled features scale is std, so zero-variance features
        # are still rejected.
        arr = self.scaler.to_dataarray()
        zero_mask = arr.sel(parameter='scale') == 0
        if zero_mask.any():
            zero_features = _dedup_scaler_feature_names(
                zero_mask['variable'][zero_mask].to_numpy().tolist()
            )
            example_var = zero_features[0]
            raise ValueError(
                f'Zero scale values found for features: {zero_features}. '
                'This usually means the feature is constant over the training '
                'window (or only 1 basin is present). Drop the feature or '
                f'disable scaling via custom_normalization: '
                f'{{{example_var}: {{scaling: none}}}}.'
            )

        # `NaN == 0` is False, so NaN and Inf parameters need a separate check.
        invalid_mask = (~np.isfinite(arr)).any('parameter')
        if invalid_mask.any():
            invalid_features = _dedup_scaler_feature_names(
                invalid_mask['variable'][invalid_mask].to_numpy().tolist()
            )
            raise ValueError(
                'NaN or Inf values found in scaler parameters for features: '
                f'{invalid_features}. Check that these features contain '
                'finite, non-NaN values within the training date window.'
            )

    def scale(
        self,
        dataset: xr.Dataset,
    ) -> xr.Dataset:
        """Scale a dataset with a precalculated scaler.

        $$ scaled_dataset = (dataset - center) / scale $$

        Applies a linear transformation to the features (data_vars) in an xr.Dataset.
        This transformation is the inverse of the one applied by self.unscale().
        Agnostic to the dimensions and coordinates of the dataset.

        Parameters
        ----------
        dataset : xr.Dataset
            Dataset to be scaled.

        Returns
        -------
        xr.Dataset
            The new dataset where all scalable features are scaled.

        Raises
        ------
        ValueError if the dataset contains features that are not in the scaler parameters.
        """
        missing_features = [
            feature
            for feature in dataset
            if feature not in self.scaler.data_vars
        ]
        if any(missing_features):
            raise ValueError(
                f'Requesting to scale variables that are not part of the scaler: {missing_features}'
            )
        # Match each feature's float dtype (coercing int/bool inputs to
        # float32). Parameters can be float64 (a 'none' constant, a median, or
        # a saved float64 scaler), which would otherwise promote to float64.
        non_float_inputs = {
            name: data.astype(np.float32)
            for name, data in dataset.data_vars.items()
            if not np.issubdtype(data.dtype, np.floating)
        }
        if non_float_inputs:
            dataset = dataset.assign(non_float_inputs)
        params = self.scaler.assign(
            {
                name: self.scaler[name].astype(data.dtype)
                for name, data in dataset.data_vars.items()
                if np.issubdtype(data.dtype, np.floating)
            }
        )
        return (dataset - params.sel(parameter='center')) / params.sel(
            parameter='scale'
        )

    def unscale(self, dataset: xr.Dataset) -> xr.Dataset:
        """Un-scale a dataset with a precalculated scaler.

        $$ unscaled_dataset = dataset * scale + center $$

        Applies a linear transformation to the features (data_vars) in an xr.Dataset.
        This transformation is the inverse of the one applied by self.scale().
        Agnostic to the dimensions and coordinates of the dataset.

        Parameters
        ----------
        dataset : xr.Dataset
            Dataset to be un-scaled.

        Returns
        -------
        xr.Dataset
            The new dataset where all scalable features are un-scaled.

        Raises
        ------
        ValueError if the dataset contains features that are not in the scaler parameters.
        """
        missing_features = [
            feature
            for feature in dataset
            if feature not in self.scaler.data_vars
        ]
        if any(missing_features):
            raise ValueError(
                f'Requesting to unscale variables that are not part of the scaler: {missing_features}'
            )
        return dataset * self.scaler.sel(parameter='scale') + self.scaler.sel(
            parameter='center'
        )


def is_any_lazy(dataset: xr.Dataset) -> bool:
    return any(
        isinstance(var.data, dask.array.Array)
        for var in dataset.data_vars.values()
    )

def _assert_computed(da: xr.DataArray | xr.Dataset | None):
    assert da is not None
    chunks = da.chunks
    assert not chunks, f'`scaler` needs to be computed yet has {chunks=}'
