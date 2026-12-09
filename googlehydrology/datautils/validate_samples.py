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

import logging

import pandas as pd
import xarray as xr

LOGGER = logging.getLogger(__name__)

GROUP_NAN_HANDLING_METHODS = frozenset({'masked_mean', 'attention', 'unioning'})
VALID_NAN_HANDLING_METHODS = frozenset(
    {'none', 'input_replacing', *GROUP_NAN_HANDLING_METHODS}
)
_SPLIT_GROUP_PAIR_LEN = 2


def normalize_nan_handling_method(
    nan_handling_method: str | None,
) -> str | None:
    """Validate and lowercase the NaN-handling method name."""
    if nan_handling_method is None:
        return None
    if not isinstance(nan_handling_method, str):
        raise TypeError(
            f'Unrecognized NaN-handling method: {nan_handling_method}.'
        )
    method = nan_handling_method.lower()
    if method not in VALID_NAN_HANDLING_METHODS:
        raise ValueError(
            f'Unrecognized NaN-handling method: {nan_handling_method}.'
        )
    return method


def _validate_non_empty_group(group: object, label: str) -> list[str]:
    """Validate that a feature group is a non-empty list of feature names."""
    if (
        not isinstance(group, list)
        or not group
        or not all(isinstance(feature, str) for feature in group)
    ):
        raise ValueError(
            f'{label} feature groups must be non-empty lists of feature names.'
        )
    return group


def _skip_all_zero_samples(dataset: xr.Dataset) -> xr.DataArray:
    mask = (dataset != 0).to_array(dim='variable').any(dim='variable')
    if 'lead_time' in dataset.dims:
        mask = mask.any(dim='lead_time')
    return mask


def _is_split_group_pair(
    feature_groups: list[list[str]] | list[list[list[str]]] | None,
) -> bool:
    """Return True if feature_groups is [hindcast_groups, forecast_groups]."""
    return (
        isinstance(feature_groups, list)
        and len(feature_groups) == _SPLIT_GROUP_PAIR_LEN
        and all(isinstance(sub, list) for sub in feature_groups)
        and any(sub for sub in feature_groups)
        and all(
            all(isinstance(group, list) for group in sub)
            for sub in feature_groups
        )
    )


def _validate_group_subsets(
    groups: list[list[str]],
    allowed_features: set[str],
    label: str,
) -> None:
    """Raise ValueError if groups are invalid or do not match allowed."""
    covered: set[str] = set()
    for raw_group in groups:
        group = _validate_non_empty_group(raw_group, label)
        group_set = set(group)
        if not group_set <= allowed_features:
            allowed = sorted(allowed_features)
            raise ValueError(
                f'{label} feature group {group} is not a subset of '
                f'configured {label.lower()} features {allowed}.'
            )
        covered |= group_set
    missing = sorted(allowed_features - covered)
    if missing:
        raise ValueError(
            f'{label} feature groups do not cover configured '
            f'{label.lower()} features {missing}.'
        )


def _resolve_single_side_groups(
    explicit_groups: list[list[str]] | None,
    features: list[str] | None,
    label: str,
) -> list[list[str]]:
    """Validate explicit feature groups for hindcast or forecast inputs."""
    if explicit_groups is not None and not isinstance(explicit_groups, list):
        raise ValueError(
            f'{label} feature groups must be a list of feature groups.'
        )
    groups = list(explicit_groups or [])
    if groups:
        _validate_group_subsets(groups, set(features or []), label)
    return groups


def _has_ambiguous_shared_overlap(
    ambiguous_groups: list[list[str]],
    side_groups: list[list[str]],
) -> bool:
    """Return True if a shared-subset group overlaps another group on a side."""
    feature_counts: dict[str, int] = {}
    for group in side_groups:
        for feature in set(group):
            feature_counts[feature] = feature_counts.get(feature, 0) + 1
    return any(
        feature_counts.get(feature, 0) > 1
        for group in ambiguous_groups
        for feature in group
    )


def _validate_partitioned_groups(
    h_groups: list[list[str]],
    f_groups: list[list[str]],
    ambiguous_groups: list[list[str]],
    hind_set: set[str],
    fore_set: set[str],
) -> None:
    """Reject ambiguous flat overlaps and incomplete side coverage."""
    if ambiguous_groups and (
        _has_ambiguous_shared_overlap(ambiguous_groups, h_groups)
        or _has_ambiguous_shared_overlap(ambiguous_groups, f_groups)
    ):
        raise ValueError(
            'Ambiguous flat feature_groups when hindcast_features and '
            'forecast_features overlap with different groupings. Pass '
            'hindcast_groups and forecast_groups explicitly.'
        )
    if h_groups:
        _validate_group_subsets(h_groups, hind_set, 'Hindcast')
    if f_groups:
        _validate_group_subsets(f_groups, fore_set, 'Forecast')


def _partition_flat_feature_groups(
    feature_groups: list[list[str]],
    hindcast_features: list[str] | None,
    forecast_features: list[str] | None,
) -> tuple[list[list[str]], list[list[str]]]:
    """Partition flat feature groups into hindcast and forecast groups."""
    if not feature_groups:
        return [], []
    hind_set = set(hindcast_features or [])
    fore_set = set(forecast_features or [])
    if not (hind_set or fore_set):
        raise ValueError(
            'feature_groups cannot be non-empty when neither '
            'hindcast_features nor forecast_features are provided.'
        )
    h_groups: list[list[str]] = []
    f_groups: list[list[str]] = []
    ambiguous_groups: list[list[str]] = []
    for raw_group in feature_groups:
        group = _validate_non_empty_group(raw_group, 'Feature')
        group_set = set(group)
        in_hind = bool(hind_set) and group_set <= hind_set
        in_fore = bool(fore_set) and group_set <= fore_set
        if not (in_hind or in_fore):
            raise ValueError(
                f'Feature group {group} is not a subset of '
                f'hindcast_features ({hindcast_features}) or '
                f'forecast_features ({forecast_features}).'
            )
        if in_hind and in_fore:
            ambiguous_groups.append(group)
        if in_hind:
            h_groups.append(group)
        if in_fore:
            f_groups.append(group)
    _validate_partitioned_groups(
        h_groups, f_groups, ambiguous_groups, hind_set, fore_set
    )
    return h_groups, f_groups


def _shared_forecast_groups(
    hindcast_groups: list[list[str]],
    forecast_groups: list[list[str]],
) -> list[list[str]]:
    """Return forecast groups that also appear in hindcast_groups."""
    hindcast_sets = {frozenset(group) for group in hindcast_groups}
    return [
        group for group in forecast_groups if frozenset(group) in hindcast_sets
    ]


def _resolve_feature_groups(
    feature_groups: list[list[str]] | list[list[list[str]]] | None,
    hindcast_features: list[str] | None,
    forecast_features: list[str] | None,
    *,
    hindcast_groups: list[list[str]] | None = None,
    forecast_groups: list[list[str]] | None = None,
) -> tuple[list[list[str]], list[list[str]]]:
    """Resolve and validate per-product hindcast and forecast feature groups."""
    has_explicit_sides = (
        hindcast_groups is not None or forecast_groups is not None
    )
    if has_explicit_sides and feature_groups is not None:
        raise ValueError(
            'Pass either feature_groups or hindcast_groups/forecast_groups, '
            'not both.'
        )
    if has_explicit_sides:
        return (
            _resolve_single_side_groups(
                hindcast_groups,
                hindcast_features,
                'Hindcast',
            ),
            _resolve_single_side_groups(
                forecast_groups,
                forecast_features,
                'Forecast',
            ),
        )

    if feature_groups is not None and not isinstance(feature_groups, list):
        raise ValueError('feature_groups must be a list of feature groups.')

    if _is_split_group_pair(feature_groups):
        raw_h, raw_f = feature_groups  # type: ignore[misc]
        return (
            _resolve_single_side_groups(raw_h, hindcast_features, 'Hindcast'),
            _resolve_single_side_groups(raw_f, forecast_features, 'Forecast'),
        )

    return _partition_flat_feature_groups(
        list(feature_groups or []),  # type: ignore[arg-type]
        hindcast_features,
        forecast_features,
    )


def validate_samples(
    is_train: bool,
    dataset: xr.Dataset,
    sample_dates: pd.DatetimeIndex,
    nan_handling_method: str | None,
    feature_groups: list[list[str]] | list[list[list[str]]] | None = None,
    lead_time: int = 0,
    seq_length: int | None = None,
    predict_last_n: int | None = None,
    forecast_overlap: int | None = None,
    min_lead_time: int | None = None,
    forecast_features: list[str] | None = None,
    hindcast_features: list[str] | None = None,
    target_features: list[str] | None = None,
    static_features: list[str] | None = None,
    allzero_samples_are_invalid: bool = False,
    *,
    hindcast_groups: list[list[str]] | None = None,
    forecast_groups: list[list[str]] | None = None,
) -> tuple[xr.DataArray, list[xr.DataArray]]:
    """Validate samples based on the NaN-handling method.

    Parameters
    ----------
    is_train : bool
        Training datasets require a check on target data -- inference datasets do not.
    dataset : xarray.Dataset
        Dataset with any combination of dims (basin, date, lead_time)
    sample_dates : pd.DatetimeIndex
        Sample dates.
    nan_handling_method : str | None
        Name of the NaN-handling method. This can be None, but we require that to be passed explicitly.
    feature_groups : list[list[str]] | list[list[list[str]]] | None, optional
        A list of feature groups where each group is a list of features, or a
        two-element ``[hindcast_groups, forecast_groups]`` list of group lists.
        Mutually exclusive with ``hindcast_groups`` / ``forecast_groups``. Flat
        lists cannot disambiguate overlapping hindcast and forecast features
        with different groupings. Used in group-aware NaN-handling methods such
        as ``masked_mean``.
    lead_time : int
        Sequence length for validating a look-ahead sequence of target variables. Defaults to nowcasts.
    seq_length : int | None
        Sequence length for validating a look-back sequence of hindcast variables. Required if `hindcast_features`
        is not None.
    predict_last_n : int | None
        Sequence length used for calculating loss function. At least one target data must be non-NaN in the last
        `predict_last_n` values of the target sequence. Required if `target_features` is not None.
    forecast_overlap : int | None
        Defines the look-back for forecast data.
    min_lead_time : int | None
        Integer representing the minimum lead time in the forecast data as a number of timesteps.
        Required if forecast_overlap > 0.
    forecast_features : list[str] | None
        List of forecast features to validate. Defaults to None. At least one feature list is required.
    hindcast_features : list[str] | None
        List of hindcast features to validate. Defaults to None. At least one feature list is required.
    target_features : list[str] | None
        List of target features to validate. Defaults to None. At least one feature list is required.
    static_features : list[str] | None
        List of static features to validate. Defaults to None. At least one feature list is required.
    allzero_samples_are_invalid : bool
        Whether to skip all-zero samples (via a mask).
    hindcast_groups : list[list[str]] | None, optional
        Explicit per-product feature groups for hindcast validation.
    forecast_groups : list[list[str]] | None, optional
        Explicit per-product feature groups for forecast validation.

    Returns
    -------
    tuple[xarray.DataArray, list[xarray.DataArray]]
        Boolean valid sample mask over ``(basin, date)`` and the list of
        individual component masks.

    Raises
    -------
    ValueError if no feature lists are provided.
    ValueError if a sequence length (`seq_length`) is not provided for hindcasts.
    ValueError if a forecast overlap sequence length (`forecast_overlap`) is provided
        without a minimum lead time (`min_lead_time`).
    ValueError if a target sequence length (`predict_last_n`) is not provided for targets.
    ValueError if a feature group is empty or outside configured features.
    """
    if (
        forecast_features is None
        and hindcast_features is None
        and target_features is None
        and static_features is None
    ):
        raise ValueError(
            'At least one feature list is required to validate samples.'
        )

    masks = []

    # Statics must pass an ALL-valid check.
    if static_features:
        LOGGER.debug('static_features')
        masks.append(
            validate_samples_all(dataset=dataset[static_features]).rename(
                'statics'
            )
        )

    method = normalize_nan_handling_method(nan_handling_method)
    raw_hindcast_groups, raw_forecast_groups = _resolve_feature_groups(
        feature_groups=feature_groups,
        hindcast_features=hindcast_features,
        forecast_features=forecast_features,
        hindcast_groups=hindcast_groups,
        forecast_groups=forecast_groups,
    )
    allow_default_group = method not in GROUP_NAN_HANDLING_METHODS
    resolved_hindcast_groups = raw_hindcast_groups or (
        [hindcast_features] if allow_default_group and hindcast_features else []
    )
    resolved_forecast_groups = raw_forecast_groups or (
        [forecast_features] if allow_default_group and forecast_features else []
    )

    # Hindcasts must pass a check that depends on the NaN-handling.
    if hindcast_features:
        LOGGER.debug('hindcast features')
        if seq_length is None:
            raise ValueError(
                'Sequence length is required when validating hindcast data.'
            )

        mask = validate_samples_for_nan_handling(
            dataset=dataset[hindcast_features],
            nan_handling_method=nan_handling_method,
            feature_groups=resolved_hindcast_groups,
        )

        masks.append(
            validate_sequence_all(
                mask=mask,
                seq_length=seq_length,
                shift_right=-(min_lead_time or 0),
            ).rename('hindcasts')
        )

    # Forecasts must pass a check that depends on the NaN-handling.
    if forecast_features:
        LOGGER.debug('forecast features')
        forecast_horizon_groups = resolved_forecast_groups
        if method in ('masked_mean', 'attention') and resolved_hindcast_groups:
            shared_groups = _shared_forecast_groups(
                resolved_hindcast_groups, resolved_forecast_groups
            )
            if 0 < len(shared_groups) < len(resolved_forecast_groups):
                forecast_horizon_groups = shared_groups

        masks.append(
            validate_samples_for_nan_handling(
                dataset=dataset[forecast_features],
                nan_handling_method=nan_handling_method,
                feature_groups=forecast_horizon_groups,
            ).rename('forecasts')
        )

        if forecast_overlap is not None and forecast_overlap > 0:
            LOGGER.debug('forecast features:overlap')
            if min_lead_time is None:
                raise ValueError(
                    '`min_lead_time`is required when validating a forecast overlap sequence.'
                )

            mask = validate_samples_for_nan_handling(
                dataset=dataset[forecast_features]
                .isel(lead_time=0)
                .squeeze()
                .drop_vars('lead_time'),
                nan_handling_method=nan_handling_method,
                feature_groups=resolved_forecast_groups,
            )

            masks.append(
                validate_sequence_all(
                    mask=mask,
                    seq_length=forecast_overlap,
                    shift_right=-min_lead_time,
                ).rename('forecast_overlap')
            )

    # Targets must pass and ANY-valid check.
    if target_features and is_train:
        LOGGER.debug('target features')
        if predict_last_n is None:
            raise ValueError(
                'Target sequence length is required when validating target data.'
            )
        dataset_targets = dataset[target_features]

        if allzero_samples_are_invalid:
            masks.append(
                _skip_all_zero_samples(dataset_targets).rename(
                    'non_zero_targets'
                )
            )

        mask = validate_samples_any(dataset=dataset_targets)
        masks.append(
            validate_sequence_any(
                mask=mask,
                seq_length=predict_last_n,
                shift_right=lead_time - (min_lead_time or 0),
            ).rename('targets')
        )

    # Mask any dates that are not valid sample dates.
    LOGGER.debug('invalid sample dates')
    # 1d `True` mask for basin dim with same dims, coords, chunking, as dataset.basin.
    all_basins = xr.ones_like(dataset.basin, dtype=bool)
    # 1d bool mask for date. It's a single dim and coord 'date'.
    is_date_valid = dataset.date.isin(sample_dates)
    # Combine both masks into 2d. The & broadcasts the (date,) with (basin, date,).
    # It's equiv to taking all basins, copying and stacking them, then ANDing them.
    masks.append((all_basins & is_date_valid).rename('dates'))

    LOGGER.debug('valid_sample_mask')
    # masks is a mix of 1d (static) and 2d features' bool masks.
    # we merge them by lazily apply (&) each mask so objects stay small.
    # All masks must be valid according to their own checks for the sample to be valid.
    # 1d `True` mask for date dim with same dims, coords, chunking, as dataset.date.
    all_dates = xr.ones_like(dataset.date, dtype=bool)
    # Create the init valid sample temple. xarray broadcasts 1d with 2d arrays into 2d
    # like basin and date.
    valid_sample_mask = all_basins & all_dates
    for mask in masks:
        # when mask is 2d: element-wise &
        # when mask is 1d (the dim "basin" statics feature): it's exapnded across date
        #                                                    then element-wise &.
        valid_sample_mask = valid_sample_mask & mask

    return valid_sample_mask, masks


def validate_samples_for_nan_handling(
    dataset: xr.Dataset,
    nan_handling_method: str | None,
    feature_groups: list[list[str]],
) -> xr.DataArray:
    """Validates samples based on the NaN-handling method.

    Parameters
    ----------
    dataset : xarray.Dataset
        Dataset with any combination of dims (basin, date, lead_time)
    nan_handling_method : str | None
        Name of the NaN-handling method. This can be None, but we require that to be passed explicitly.
    feature_groups : list[list[str]]
        A list of feature groups where each group is a list of features. Used in certain types of NaN-handling.

    Returns
    -------
    xarray.DataArray
        Boolean valid sample mask.

    Raises
    ------
    ValueError if NaN-handling method requires groups but none are provided.
    ValueError for un-recognized NaN-handling method.
    """
    method = normalize_nan_handling_method(nan_handling_method)
    if not feature_groups and method in GROUP_NAN_HANDLING_METHODS:
        raise ValueError(
            'Feature groups is empty for NaN-handling method: '
            f'{nan_handling_method}.'
        )

    if method is None or method == 'none':
        return validate_samples_all(dataset)
    if method == 'input_replacing':
        return validate_samples_any(dataset)
    if method in ('masked_mean', 'attention'):
        return validate_samples_any_all_group(dataset, feature_groups)
    return validate_samples_all_any_group(dataset, feature_groups)


def validate_samples_any_all_group(
    dataset: xr.Dataset, feature_groups: list[list[str]]
) -> xr.DataArray:
    """Validate samples using an ANY-valid / ALL-valid criteria over groups.

    A sample is valid if ANY group passes an ALL NaN check.
    This is used for mean_embedding type NaN-handling methods, including attention-based.

    Parameters
    ----------
    dataset : xarray.Dataset
        Dataset with any combination of dims (basin, date, lead_time)
    feature_groups : list[list[str]]
        A list of feature groups where each group is a list of features. Used in certain types of NaN-handling.

    Returns
    -------
    xarray.DataArray
        Boolean valid sample mask.

    Raises
    ------
    ValueError if groups list is empty or contains an empty group.
    """
    if not feature_groups:
        raise ValueError('No feature groups provided.')
    group_masks = []
    for idx, raw_group in enumerate(feature_groups):
        group = _validate_non_empty_group(raw_group, 'Feature')
        group_masks.append(
            validate_samples_all(dataset[group]).rename(str(idx))
        )
    return xr.merge(group_masks).to_array(dim='variable').any(dim='variable')


def validate_samples_all_any_group(
    dataset: xr.Dataset, feature_groups: list[list[str]]
) -> xr.DataArray:
    """Validates samples using an ALL-valid / ANY-valid criteria over groups.

    A sample is valid if ALL groups pass an ANY NaN check.

    Parameters
    ----------
    dataset : xarray.Dataset
        Dataset with any combination of dims (basin, date, lead_time)
    feature_groups : list[list[str]]
        A list of feature groups where each group is a list of features. Used in certain types of NaN-handling.

    Returns
    -------
    xarray.DataArray
        Boolean valid sample mask.
    """
    if not feature_groups:
        raise ValueError('No feature groups provided.')
    group_masks = []
    for idx, raw_group in enumerate(feature_groups):
        group = _validate_non_empty_group(raw_group, 'Feature')
        group_masks.append(
            validate_samples_any(dataset[group]).rename(str(idx))
        )
    return xr.merge(group_masks).to_array(dim='variable').all(dim='variable')


def validate_samples_any(
    dataset: xr.Dataset,
) -> xr.DataArray:
    """Validates samples using an ANY-valid criteria.

    This is used for input_replacing NaN-handling.

    Parameters
    ----------
    dataset : xarray.Dataset
        Dataset with any combination of dims (basin, date, lead_time)

    Returns
    -------
    xarray.DataArray
        Boolean valid sample mask.
    """
    if 'lead_time' in dataset.dims:
        mask = dataset.isnull().all(dim='lead_time')
    else:
        mask = dataset.isnull()
    return ~mask.to_array(dim='variable').all(dim='variable')


def validate_samples_all(
    dataset: xr.Dataset,
) -> xr.DataArray:
    """Validates samples using an ALL-valid criteria.

    This is used when no NaN-handling is specified.

    Parameters
    ----------
    dataset : xarray.Dataset
        Dataset with any combination of dims (basin, date, lead_time)

    Returns
    -------
    xarray.DataArray
        Boolean valid sample mask.
    """
    if 'lead_time' in dataset.dims:
        mask = dataset.isnull().any(dim='lead_time')
    else:
        mask = dataset.isnull()
    return ~mask.to_array(dim='variable').any(dim='variable')


def validate_sequence_all(
    mask: xr.DataArray, seq_length: int, shift_right: int
) -> xr.DataArray:
    """Validates samples with an ALL-valid criteria for a `date` sequence.

    Parameters
    ----------
    mask : xarray.DataArray
        Boolean mask with a `date` dimension.
    seq_length : int
        Number of timesteps in the time window.
    shift_right : int
        Number of timesteps to shift the rightmost inclusive bound of the sequence time window.

    Returns
    -------
    xarray.DataArray
        Boolean valid sample mask.
    """
    mask = mask.fillna(False)

    if seq_length <= 0:
        return xr.full_like(mask, True, dtype=bool)

    # The sliding window is valid if ALL timestemps are True which is what
    # min represents in the window being True (1).
    valid_windows = mask.rolling(date=seq_length, min_periods=seq_length).min()

    # Move the valid windows data along the date dim, to align the validity
    # info of windows with the timestamp of the value to predict.
    # This may create nan values at the end, e.g. [False, True, True]
    # shifted by -1 becomes [True, True, nan].
    # Noting nans are of type float so this casts the type to float.
    shifted_windows = valid_windows.shift(date=-shift_right)

    # Fill the missing values from the shift with `False` so it's equiv
    # to the nan value, so it's considered as an invalid (shifted) window.
    filled_windows = shifted_windows.fillna(False)

    # Ensure the data type is all bool, and this saves memory.
    final_mask = filled_windows.astype(bool)

    return final_mask


def validate_sequence_any(
    mask: xr.DataArray, seq_length: int, shift_right: int
) -> xr.DataArray:
    """Validates samples with an ANY-valid criteria for a `date` sequence.

    Parameters
    ----------
    mask : xarray.DataArray
        Boolean mask with a `date` dimension.
    seq_length : int
        Number of timesteps in the time window.
    shift_right : int
        Number of timesteps to shift the rightmost inclusive bound of the sequence time window.

    Returns
    -------
    xarray.DataArray
        Boolean valid sample mask.
    """
    mask = mask.fillna(False)

    if seq_length <= 0:
        return xr.full_like(mask, True, dtype=bool)

    # The sliding window is valid if ANY timestemp is True which is what
    # max represents in the window being True (1).
    valid_windows = mask.rolling(date=seq_length, min_periods=seq_length).max()

    # Move the valid windows data along the date dim, to align the validity
    # info of windows with the timestamp of the value to predict.
    # This may create nan values at the end, e.g. [False, True, True]
    # shifted by -1 becomes [True, True, nan].
    # Noting nans are of type float so this casts the type to float.
    shifted_windows = valid_windows.shift(date=-shift_right)

    # Fill the missing values from the shift with `False` so it's equiv
    # to the nan value, so it's considered as an invalid (shifted) window.
    filled_windows = shifted_windows.fillna(False)

    # Ensure the data type is all bool, and this saves memory.
    final_mask = filled_windows.astype(bool)

    return final_mask
