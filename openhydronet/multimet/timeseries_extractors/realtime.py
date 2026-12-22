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

"""Real-time meteorological forcing fetcher for Cold-Start and Hot-Start runs.

Fetches the newest operational forecasts and recent spin-up forcing series
directly from live public upstream feeds and writes/appends them into MultiMet
Caravan-schema Zarr stores (``<output_dir>/<PRODUCT>/timeseries.zarr``) ready
for execution by ``openhydronet``'s ``Multimet`` dataset class.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr

from openhydronet.multimet.timeseries_extractors._common import (
    ensure_private_cache_dir,
    normalize_utc_date,
    positive_int,
    weights_match_extractor,
)
from openhydronet.multimet.timeseries_extractors.config import (
    MISSING_FRACTION_VAR,
    PRODUCT_BANDS,
    PRODUCT_TYPES,
    Product,
    ProductType,
)
from openhydronet.multimet.timeseries_extractors.cpc import CPCExtractor
from openhydronet.multimet.timeseries_extractors.dynamical import (
    AIFSEnsExtractor,
    AIFSExtractor,
    DynamicalDataLoader,
    DynamicalForecastExtractor,
    DynamicalIMERGExtractor,
    GEFSExtractor,
    GFSExtractor,
    IFSEnsExtractor,
    find_latest_dynamical_forecast_date,
)
from openhydronet.multimet.timeseries_extractors.hres import (
    ECMWF_OPEN_DATA_BUCKET,
    HRESExtractor,
    find_latest_hres_open_data_date,
)
from openhydronet.multimet.timeseries_extractors.imerg import IMERGExtractor
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
)
from openhydronet.multimet.utils.gcs import configure_gcp_project
from openhydronet.multimet.utils.geometry import load_basin_geometries
from openhydronet.multimet.utils.storage import is_remote_target
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix
from openhydronet.utils.file_paths import get_cache_root

if TYPE_CHECKING:
    import fsspec
    import geopandas as gpd

    from openhydronet.multimet.timeseries_extractors.base import BaseExtractor

logger = logging.getLogger(__name__)

DEFAULT_REALTIME_PRODUCTS: tuple[str, ...] = ('HRES', 'IMERG', 'CPC')
SUPPORTED_REALTIME_PRODUCTS: tuple[str, ...] = (
    'HRES',
    'IMERG',
    'CPC',
    'AIFS',
    'AIFS_ENS',
    'GFS',
    'GEFS',
    'IFS_ENS',
    'DYNAMICAL_IMERG',
)
DYNAMICAL_FORECAST_EXTRACTOR_CLASSES: Mapping[
    str, type[DynamicalForecastExtractor]
] = {
    'AIFS': AIFSExtractor,
    'AIFS_ENS': AIFSEnsExtractor,
    'GFS': GFSExtractor,
    'GEFS': GEFSExtractor,
    'IFS_ENS': IFSEnsExtractor,
}
DEFAULT_COLDSTART_LOOKBACK_DAYS: int = 365
DEFAULT_HOTSTART_LOOKBACK_DAYS: int = 7
DEFAULT_FULL_FORECAST_DAYS: int = 2
_STORE_INSPECTION_TAIL_DAYS: int = 14
_DYNAMICAL_IMERG_STEPS_PER_DAY: int = 48
SUPPORTED_IMERG_SOURCES: tuple[str, ...] = ('gesdisc',)
REQUIRED_STORE_BANDS: Mapping[Product, tuple[str, ...]] = {
    Product.CPC: ('cpc_precipitation',),
}


@dataclasses.dataclass
class RealtimeFetchResult(Mapping[str, str]):
    """Result of a real-time forcing fetch operation.

    Behaves as a ``Mapping[str, str]`` from product name (e.g. ``'HRES'``) to
    its output Zarr store path while exposing operational metadata about the
    resolved reference date and per-product extraction windows.
    """

    stores: dict[str, str]
    mode: str
    reference_date: pd.Timestamp
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    product_windows: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    basins: list[str]
    elapsed_seconds: float = 0.0

    def __getitem__(self, key: str) -> str:
        """Return output Zarr store path for ``key``."""
        return self.stores[key.upper()]

    def __iter__(self) -> Iterator[str]:
        """Iterate over extracted product names."""
        return iter(self.stores)

    def __len__(self) -> int:
        """Return number of extracted products."""
        return len(self.stores)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the fetch run."""
        return {
            'mode': self.mode,
            'reference_date': self.reference_date.strftime('%Y-%m-%d'),
            'start_date': self.start_date.strftime('%Y-%m-%d'),
            'end_date': self.end_date.strftime('%Y-%m-%d'),
            'basins': list(self.basins),
            'stores': dict(self.stores),
            'product_windows': {
                prod: (
                    w[0].strftime('%Y-%m-%d'),
                    w[1].strftime('%Y-%m-%d'),
                )
                for prod, w in self.product_windows.items()
            },
            'elapsed_seconds': round(float(self.elapsed_seconds), 3),
        }


def read_hot_start_state_date(
    hot_start_state_path: str | os.PathLike[str],
) -> pd.Timestamp:
    """Extract the saved state timestamp from a hot-start ``.npz`` path."""
    path = Path(hot_start_state_path)
    if not path.exists():
        raise FileNotFoundError(
            f'Hot-start state path does not exist: {str(path)!r}'
        )

    if path.is_dir():
        npz_files = sorted(path.glob('*.npz'))
        if not npz_files:
            raise FileNotFoundError(
                'No .npz hot-start state files found in directory: '
                f'{str(path)!r}'
            )
    elif path.suffix == '.npz':
        npz_files = [path]
    else:
        raise ValueError(
            'Expected a .npz hot-start state file or directory containing .npz '
            f'files, got: {str(path)!r}'
        )

    dates: list[pd.Timestamp] = []
    date_keys = (
        'date',
        'last_date',
        'timestamp',
        'time',
        'end_date',
        'forecast_date',
        'spinup_end_date',
    )
    for fpath in npz_files:
        with np.load(fpath, allow_pickle=False) as data:
            matched_key: str | None = None
            for key in date_keys:
                if key in data.files:
                    matched_key = key
                    val = data[key]
                    scalar = (
                        val.item() if getattr(val, 'ndim', 0) == 0 else val[0]
                    )
                    if isinstance(scalar, bytes):
                        scalar = scalar.decode('utf-8')
                    dates.append(normalize_utc_date(scalar))
                    break
            if matched_key is None:
                raise ValueError(
                    f'Hot-start state file {str(fpath)!r} does not contain any '
                    f'recognized date key {date_keys}; found keys: '
                    f'{list(data.files)}'
                )

    return min(dates)


def _basin_has_any_valid(
    arrays: Sequence[np.ndarray],
    miss_arr: np.ndarray | None,
    *,
    n_basins: int,
    is_forecast: bool,
) -> np.ndarray:
    """Return boolean mask of basins with at least one valid timestep."""
    has_valid = np.ones(n_basins, dtype=bool)
    for arr in arrays:
        sl = arr[:, :, 0] if is_forecast else arr
        has_valid &= np.any(~np.isnan(sl), axis=1)
    if miss_arr is not None:
        m_sl = miss_arr[:, :, 0] if is_forecast else miss_arr
        has_valid &= np.any(m_sl < 1.0, axis=1)
    return has_valid


def _basin_was_evaluated(
    miss_arr: np.ndarray | None,
    *,
    n_basins: int,
    is_forecast: bool,
) -> np.ndarray:
    """Return True for basins with any finite ``missing_fraction`` entry.

    Distinguishes genuinely masked out-of-domain basins (where an extractor
    wrote ``missing_fraction == 1.0``) from newly appended or unpopulated
    skeleton basins left all-NaN by an interrupted run.
    """
    if miss_arr is None:
        return np.ones(n_basins, dtype=bool)
    m_sl = miss_arr[:, :, 0] if is_forecast else miss_arr
    return np.any(np.isfinite(m_sl), axis=1)


def _date_is_valid(  # noqa: PLR0913 - compact per-date validity check
    d_idx: int,
    dt: pd.Timestamp,
    band_arrays: Sequence[np.ndarray],
    miss_vals: np.ndarray | None,
    active_basin_mask: np.ndarray,
    *,
    is_forecast: bool,
    require_all_leads_on_last_date: bool,
    require_all_leads_from: pd.Timestamp | None,
) -> bool:
    """Return True if all active basins and checked bands are valid on dt."""
    if is_forecast:
        need_all_leads = require_all_leads_on_last_date or (
            require_all_leads_from is not None and dt >= require_all_leads_from
        )
        lead_sel: int | slice = slice(None) if need_all_leads else 0
        valid = all(
            bool(np.all(~np.isnan(arr[active_basin_mask, d_idx, lead_sel])))
            for arr in band_arrays
        )
        if valid and miss_vals is not None:
            valid = bool(
                np.all(miss_vals[active_basin_mask, d_idx, lead_sel] < 1.0)
            )
        return valid

    valid = all(
        bool(np.all(~np.isnan(arr[active_basin_mask, d_idx])))
        for arr in band_arrays
    )
    if valid and miss_vals is not None:
        valid = bool(np.all(miss_vals[active_basin_mask, d_idx] < 1.0))
    return valid


def _detect_permanently_masked_basins(  # noqa: PLR0913 - explicit mask check
    ds_sub: xr.Dataset,
    active_in_win: np.ndarray,
    miss_vals: np.ndarray | None,
    required_bands: Sequence[str],
    missing_var: str | None,
    *,
    is_single_slice: bool,
    is_forecast: bool,
    product: Product,
) -> np.ndarray:
    """Identify basins permanently masked across the entire store."""
    n_basins = len(active_in_win)
    if np.all(active_in_win):
        return np.zeros(n_basins, dtype=bool)

    if is_single_slice:
        evaluated = _basin_was_evaluated(
            miss_vals, n_basins=n_basins, is_forecast=is_forecast
        )
        permanently_masked = (~active_in_win) & evaluated
    else:
        silent_indices = np.where(~active_in_win)[0]
        ds_silent = ds_sub.isel(basin=silent_indices)
        silent_req = [
            np.asarray(ds_silent[b].values, dtype=np.float32)
            for b in required_bands
        ]
        silent_miss = (
            np.asarray(ds_silent[missing_var].values, dtype=np.float32)
            if missing_var and missing_var in ds_silent.data_vars
            else None
        )
        silent_has_valid = _basin_has_any_valid(
            silent_req,
            silent_miss,
            n_basins=len(silent_indices),
            is_forecast=is_forecast,
        )
        silent_evaluated = _basin_was_evaluated(
            silent_miss,
            n_basins=len(silent_indices),
            is_forecast=is_forecast,
        )
        permanently_masked = np.zeros(n_basins, dtype=bool)
        permanently_masked[
            silent_indices[(~silent_has_valid) & silent_evaluated]
        ] = True

    if np.any(permanently_masked):
        masked_names = [
            str(ds_sub['basin'].to_numpy()[i]).rstrip('\x00')
            for i in np.where(permanently_masked)[0]
        ]
        logger.warning(
            'Ignoring %d permanently masked/out-of-domain basin(s) in %s '
            'store during last-valid-date inspection: %s',
            len(masked_names),
            product.value,
            masked_names[:10],
        )
    return permanently_masked


def _find_valid_date_in_window(  # noqa: PLR0913 - window scanner
    ds_win: xr.Dataset,
    *,
    slice_idx: int,
    has_earlier_slice: bool,
    band_arrays: Sequence[np.ndarray],
    miss_vals: np.ndarray | None,
    active_basin_mask: np.ndarray,
    is_forecast: bool,
    require_all_leads_on_last_date: bool,
    require_all_leads_from: pd.Timestamp | None,
) -> pd.Timestamp | None:
    """Return latest contiguous valid date in ``ds_win``, or None."""
    dates = pd.DatetimeIndex(
        pd.to_datetime(ds_win['date'].to_numpy()).floor('D')
    )
    valid_flags = [
        _date_is_valid(
            d_idx,
            dt,
            band_arrays,
            miss_vals,
            active_basin_mask,
            is_forecast=is_forecast,
            require_all_leads_on_last_date=require_all_leads_on_last_date,
            require_all_leads_from=require_all_leads_from,
        )
        for d_idx, dt in enumerate(dates)
    ]

    last_valid_idx = next(
        (i for i in range(len(dates) - 1, -1, -1) if valid_flags[i]),
        None,
    )
    if last_valid_idx is None:
        return None

    # In the trailing lookback window, check for interior NaN gaps
    # before ``last_valid_idx`` and back up so hotstart heals them.
    if slice_idx == 0:
        first_gap_idx = next(
            (i for i in range(last_valid_idx) if not valid_flags[i]),
            None,
        )
        if first_gap_idx is not None:
            if first_gap_idx > 0:
                return dates[first_gap_idx - 1]
            if has_earlier_slice:
                return None
            return dates[0]

    return dates[last_valid_idx]


def inspect_store_last_valid_date(  # noqa: C901, PLR0911, PLR0912 - multi-slice store audit
    writer: MultiMetZarrWriter,
    product: Product,
    basin_ids: Sequence[str] | None = None,
    *,
    require_all_leads_on_last_date: bool = False,
    require_all_leads_from: pd.Timestamp | None = None,
) -> pd.Timestamp | None:
    """Find the latest contiguous valid date in ``product``'s Zarr store.

    Inspects the trailing window first (and earlier history only if needed) so
    multi-year stores avoid full-history scans. Detects both trailing ``NaN``
    dates from upstream latency and interior ``NaN`` gaps within the inspected
    window so ``hotstart`` runs heal them automatically.
    """
    if not writer.store_exists(product):
        return None

    store_path = writer.get_store_path(product)
    with xr.open_zarr(store_path) as ds:
        if 'date' not in ds.coords or len(ds['date']) == 0:
            return None
        store_basins = [str(b).rstrip('\x00') for b in ds['basin'].to_numpy()]
        if basin_ids is not None:
            if any(str(b) not in set(store_basins) for b in basin_ids):
                return None
            ds_sub = ds.sel(basin=[str(b) for b in basin_ids])
        else:
            ds_sub = ds

        required_bands = REQUIRED_STORE_BANDS.get(
            product, PRODUCT_BANDS[product]
        )
        if any(b not in ds_sub.data_vars for b in required_bands):
            return None

        missing_var = MISSING_FRACTION_VAR.get(product)
        is_forecast = PRODUCT_TYPES[product] == ProductType.FORECAST
        optional_candidates = [
            b
            for b in PRODUCT_BANDS[product]
            if b not in required_bands and b in ds_sub.data_vars
        ]
        total_dates = len(ds_sub['date'])
        candidate_slices = (
            [
                ds_sub.isel(date=slice(-_STORE_INSPECTION_TAIL_DAYS, None)),
                ds_sub.isel(date=slice(None, -_STORE_INSPECTION_TAIL_DAYS)),
            ]
            if total_dates > _STORE_INSPECTION_TAIL_DAYS
            else [ds_sub]
        )

        n_basins = int(ds_sub.sizes['basin'])
        permanently_masked_cache: np.ndarray | None = None

        for slice_idx, ds_win in enumerate(candidate_slices):
            req_arrays = [
                np.asarray(ds_win[b].values, dtype=np.float32)
                for b in required_bands
            ]
            miss_vals = (
                np.asarray(ds_win[missing_var].values, dtype=np.float32)
                if missing_var and missing_var in ds_win.data_vars
                else None
            )
            active_in_win = _basin_has_any_valid(
                req_arrays,
                miss_vals,
                n_basins=n_basins,
                is_forecast=is_forecast,
            )
            if not np.any(active_in_win):
                continue

            if permanently_masked_cache is None:
                permanently_masked_cache = _detect_permanently_masked_basins(
                    ds_sub,
                    active_in_win,
                    miss_vals,
                    required_bands,
                    missing_var,
                    is_single_slice=len(candidate_slices) == 1,
                    is_forecast=is_forecast,
                    product=product,
                )

            active_basin_mask = ~permanently_masked_cache
            if not np.any(active_basin_mask):
                return None

            band_arrays = list(req_arrays)
            for opt_band in optional_candidates:
                opt_arr = np.asarray(ds_win[opt_band].values, dtype=np.float32)
                if bool(np.any(~np.isnan(opt_arr[active_basin_mask]))):
                    band_arrays.append(opt_arr)

            found = _find_valid_date_in_window(
                ds_win,
                slice_idx=slice_idx,
                has_earlier_slice=len(candidate_slices) > 1,
                band_arrays=band_arrays,
                miss_vals=miss_vals,
                active_basin_mask=active_basin_mask,
                is_forecast=is_forecast,
                require_all_leads_on_last_date=require_all_leads_on_last_date,
                require_all_leads_from=require_all_leads_from,
            )
            if found is not None:
                return found
    return None


class RealtimeForcingFetcher:
    """Orchestrate Cold-Start and Hot-Start real-time forcing extraction."""

    def __init__(  # noqa: PLR0913 - public fetcher configuration
        self,
        output_dir: str | os.PathLike[str],
        *,
        hres_bucket: str = ECMWF_OPEN_DATA_BUCKET,
        imerg_source: str = 'gesdisc',
        cpc_cache_dir: str | None = None,
        earthdata_username: str | None = None,
        earthdata_password: str | None = None,
        earthdata_token: str | None = None,
        netrc_path: str | None = None,
        gcp_project: str | None = None,
        hres_fs: fsspec.AbstractFileSystem | None = None,
        dynamical_loaders: Mapping[str, DynamicalDataLoader] | None = None,
        include_ensemble_members: bool = False,
    ) -> None:
        """Initialize fetcher configuration and destination Zarr writer."""
        self.output_dir = os.fspath(output_dir)
        self.hres_bucket = hres_bucket
        self.imerg_source = imerg_source.lower().strip()
        if self.imerg_source not in SUPPORTED_IMERG_SOURCES:
            raise ValueError(
                f'Invalid imerg_source {imerg_source!r}; expected one of '
                f'{SUPPORTED_IMERG_SOURCES}.'
            )
        if cpc_cache_dir is None:
            default_cpc_dir = ensure_private_cache_dir(get_cache_root() / 'cpc')
            self.cpc_cache_dir = str(default_cpc_dir)
        else:
            self.cpc_cache_dir = str(cpc_cache_dir)
        self.earthdata_username = earthdata_username
        self.earthdata_password = earthdata_password
        self.earthdata_token = earthdata_token
        self.netrc_path = netrc_path
        self.gcp_project = gcp_project
        self.hres_fs = hres_fs
        self.dynamical_loaders: dict[str, DynamicalDataLoader] = (
            {str(k).strip().upper(): v for k, v in dynamical_loaders.items()}
            if dynamical_loaders is not None
            else {}
        )
        self.include_ensemble_members = bool(include_ensemble_members)

        if self.output_dir.startswith(('gs://', 'gcs://')) or gcp_project:
            self.gcp_project = configure_gcp_project(gcp_project)
        elif not is_remote_target(self.output_dir):
            Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        self.writer = MultiMetZarrWriter(self.output_dir)

    def resolve_reference_date(  # noqa: C901 - multi-provider discovery
        self,
        reference_date: str | pd.Timestamp | None = None,
        *,
        require_full_10d: bool = True,
        products: Sequence[str | Product] | None = None,
    ) -> pd.Timestamp:
        """Resolve the UTC-naive forecast issue date ``t0``."""
        if (
            reference_date is None
            or str(reference_date).strip().lower() == 'latest'
        ):
            norm_prods = (
                [
                    p.value
                    if isinstance(p, Product)
                    else str(p).strip().upper()
                    for p in products
                ]
                if products is not None
                else list(DEFAULT_REALTIME_PRODUCTS)
            )
            dyn_forecast_prods = [
                p
                for p in norm_prods
                if p in DYNAMICAL_FORECAST_EXTRACTOR_CLASSES
            ]
            discovered_dates: list[pd.Timestamp] = []

            if 'HRES' in norm_prods:
                t_hres = find_latest_hres_open_data_date(
                    bucket=self.hres_bucket,
                    require_full_10d=require_full_10d,
                    fs=self.hres_fs,
                )
                logger.info(
                    'Auto-discovered latest published ECMWF HRES '
                    'initialization date: %s',
                    t_hres.strftime('%Y-%m-%d'),
                )
                discovered_dates.append(normalize_utc_date(t_hres))

            for prod_name in dyn_forecast_prods:
                ext_cls = DYNAMICAL_FORECAST_EXTRACTOR_CLASSES[prod_name]
                loader = self.dynamical_loaders.get(prod_name)
                if loader is None:
                    loader = DynamicalDataLoader(ext_cls.DEFAULT_DATASET_ID)
                    self.dynamical_loaders[prod_name] = loader
                t_prod = find_latest_dynamical_forecast_date(
                    ext_cls.DEFAULT_DATASET_ID,
                    require_full_10d=require_full_10d,
                    loader=loader,
                )
                discovered_dates.append(normalize_utc_date(t_prod))

            if discovered_dates:
                t0 = min(discovered_dates)
                if dyn_forecast_prods:
                    logger.info(
                        'Auto-discovered latest published forecast '
                        'initialization date across %s: %s',
                        norm_prods,
                        t0.strftime('%Y-%m-%d'),
                    )
                return t0

            if 'DYNAMICAL_IMERG' in norm_prods:
                loader = self.dynamical_loaders.get('DYNAMICAL_IMERG')
                if loader is None:
                    loader = DynamicalDataLoader(
                        DynamicalIMERGExtractor.DEFAULT_DATASET_ID
                    )
                    self.dynamical_loaders['DYNAMICAL_IMERG'] = loader
                raw_times = pd.DatetimeIndex(
                    pd.to_datetime(loader.ds[loader.time_dim].values)
                )
                if raw_times.tz is not None:
                    raw_times = raw_times.tz_convert('UTC').tz_localize(None)
                last_day = raw_times[-1].floor('D')
                if (
                    int(np.sum(raw_times.floor('D') == last_day))
                    >= _DYNAMICAL_IMERG_STEPS_PER_DAY
                ):
                    return pd.Timestamp(last_day)
                return pd.Timestamp(last_day - pd.Timedelta(days=1))

            return normalize_utc_date(pd.Timestamp.now('UTC')) - pd.Timedelta(
                days=1
            )
        return normalize_utc_date(reference_date)

    def plan_product_window(  # noqa: C901, PLR0912, PLR0913, PLR0917 - public planner
        self,
        product: Product,
        basin_ids: Sequence[str],
        reference_date: pd.Timestamp,
        mode: str,
        lookback_days: int | None = None,
        hot_start_state_date: pd.Timestamp | None = None,
        *,
        overwrite: bool = False,
        spinup_only_lead_1d: bool = True,
        full_forecast_days: int = DEFAULT_FULL_FORECAST_DAYS,
    ) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Determine the ``(start_date, end_date)`` extraction window."""
        mode_norm = mode.lower().strip()
        if mode_norm not in (
            'coldstart',
            'cold_start',
            'hotstart',
            'hot_start',
        ):
            raise ValueError(
                f"Invalid mode {mode!r}; expected 'coldstart' or 'hotstart'."
            )
        if lookback_days is not None and int(lookback_days) < 1:
            raise ValueError(
                f'lookback_days must be a positive integer, got '
                f'{lookback_days!r}.'
            )
        if int(full_forecast_days) < 1:
            raise ValueError(
                f'full_forecast_days must be a positive integer, got '
                f'{full_forecast_days!r}.'
            )
        ref_dt = normalize_utc_date(reference_date)
        is_coldstart = mode_norm in ('coldstart', 'cold_start')
        require_all_leads_from = (
            ref_dt - pd.Timedelta(days=max(0, int(full_forecast_days) - 1))
            if spinup_only_lead_1d
            else pd.Timestamp.min
        )

        if is_coldstart:
            lb = (
                int(lookback_days)
                if lookback_days is not None
                else DEFAULT_COLDSTART_LOOKBACK_DAYS
            )
            target_start = ref_dt - pd.Timedelta(days=lb)
            if not overwrite and self.writer.store_exists(product):
                info = self.writer.get_store_info(product)
                if info is not None and len(info['dates']) > 0:
                    store_basins = set(info['basins'])
                    if all(str(b) in store_basins for b in basin_ids):
                        min_store_dt = normalize_utc_date(info['dates'].min())
                        last_valid = inspect_store_last_valid_date(
                            self.writer,
                            product,
                            basin_ids,
                            require_all_leads_from=require_all_leads_from,
                        )
                        if (
                            last_valid is not None
                            and min_store_dt <= target_start
                            and last_valid >= target_start
                        ):
                            return (min(last_valid, ref_dt), ref_dt)
            return (target_start, ref_dt)

        if overwrite:
            lb = (
                int(lookback_days)
                if lookback_days is not None
                else DEFAULT_HOTSTART_LOOKBACK_DAYS
            )
            return (ref_dt - pd.Timedelta(days=lb), ref_dt)

        last_valid = inspect_store_last_valid_date(
            self.writer,
            product,
            basin_ids,
            require_all_leads_from=require_all_leads_from,
        )
        candidates: list[pd.Timestamp] = []
        if last_valid is not None:
            candidates.append(last_valid)
        if hot_start_state_date is not None:
            candidates.append(normalize_utc_date(hot_start_state_date))

        if candidates:
            start_dt = min(candidates)
            if lookback_days is not None:
                explicit_start = ref_dt - pd.Timedelta(days=int(lookback_days))
                start_dt = min(start_dt, explicit_start)
            return (min(start_dt, ref_dt), ref_dt)

        lb = (
            int(lookback_days)
            if lookback_days is not None
            else DEFAULT_HOTSTART_LOOKBACK_DAYS
        )
        return (ref_dt - pd.Timedelta(days=lb), ref_dt)

    @staticmethod
    def _validate_weights_for_extractor(
        weights_matrix: ZonalWeightMatrix | None,
        basins_gdf: gpd.GeoDataFrame,
        extractor: BaseExtractor,
        prod_name: str,
    ) -> ZonalWeightMatrix | None:
        """Validate cached weights against exact basin IDs and grid shape."""
        if weights_matrix is None:
            return None
        ext_lats = getattr(extractor, 'lats', None)
        ext_lons = getattr(extractor, 'lons', None)
        if ext_lats is None or ext_lons is None:
            if [str(b) for b in weights_matrix.basin_ids] == [
                str(b) for b in basins_gdf.index
            ]:
                return weights_matrix
            logger.warning(
                'Cached weight matrix basin IDs do not match requested basins '
                'for %s; recomputing fresh weights.',
                prod_name,
            )
            return None
        if weights_match_extractor(
            weights_matrix,
            basins_gdf,
            ext_lats,
            ext_lons,
            use_bounding_box=True,
        ):
            return weights_matrix
        logger.warning(
            'Cached weight matrix does not match basins or %s grid '
            '(cached shape=%s, basins=%d); recomputing fresh weights.',
            prod_name,
            weights_matrix.grid_shape,
            len(weights_matrix.basin_ids),
        )
        return None

    def _build_realtime_extractor(self, prod_name: str) -> BaseExtractor:
        """Instantiate the live upstream extractor for ``prod_name``."""
        if prod_name == 'HRES':
            return HRESExtractor(
                data_dir=self.hres_bucket,
                source='open_data',
                fs=self.hres_fs,
            )
        if prod_name in DYNAMICAL_FORECAST_EXTRACTOR_CLASSES:
            extractor_cls = DYNAMICAL_FORECAST_EXTRACTOR_CLASSES[prod_name]
            loader = self.dynamical_loaders.get(prod_name)
            ext = (
                extractor_cls(
                    loader=loader,
                    include_ensemble_members=self.include_ensemble_members,
                )
                if extractor_cls.DEFAULT_IS_ENSEMBLE
                else extractor_cls(loader=loader)
            )
            self.dynamical_loaders[prod_name] = ext.loader
            return ext
        if prod_name == 'DYNAMICAL_IMERG':
            ext = DynamicalIMERGExtractor(
                loader=self.dynamical_loaders.get('DYNAMICAL_IMERG')
            )
            self.dynamical_loaders['DYNAMICAL_IMERG'] = ext.loader
            return ext
        if prod_name == 'IMERG':
            return IMERGExtractor(
                source='gesdisc',
                username=self.earthdata_username,
                password=self.earthdata_password,
                token=self.earthdata_token,
                netrc_path=self.netrc_path,
            )
        if prod_name == 'CPC':
            return CPCExtractor(source='psl', cache_dir=self.cpc_cache_dir)
        raise ValueError(
            f'Unsupported real-time product {prod_name!r}. '
            f'Supported real-time products: {list(SUPPORTED_REALTIME_PRODUCTS)}'
        )

    def _extract_product_dataset(  # noqa: PLR0913 - explicit extraction call
        self,
        prod_name: str,
        basins_gdf: gpd.GeoDataFrame,
        start_dt: pd.Timestamp,
        end_dt: pd.Timestamp,
        reference_dt: pd.Timestamp,
        *,
        spinup_only_lead_1d: bool = True,
        full_forecast_days: int = DEFAULT_FULL_FORECAST_DAYS,
        weights_matrix: ZonalWeightMatrix | None = None,
    ) -> xr.Dataset:
        """Run the live upstream extractor for one product over a window."""
        spinup_cutoff: pd.Timestamp | None = (
            reference_dt
            - pd.Timedelta(days=max(0, int(full_forecast_days) - 1))
            if spinup_only_lead_1d
            else None
        )
        extractor = self._build_realtime_extractor(prod_name)
        valid_weights = self._validate_weights_for_extractor(
            weights_matrix, basins_gdf, extractor, prod_name
        )

        if prod_name == 'HRES' and isinstance(extractor, HRESExtractor):
            return extractor.extract_for_basins_open_data(
                basins_gdf,
                start_date=start_dt,
                end_date=end_dt,
                weights_matrix=valid_weights,
                use_bounding_box=True,
                spinup_only_before=spinup_cutoff,
            )
        if prod_name in DYNAMICAL_FORECAST_EXTRACTOR_CLASSES:
            return extractor.extract_for_basins(
                basins_gdf,
                start_date=start_dt,
                end_date=end_dt,
                weights_matrix=valid_weights,
                use_bounding_box=True,
                spinup_only_before=spinup_cutoff,
            )
        return extractor.extract_for_basins(
            basins_gdf,
            start_date=start_dt,
            end_date=end_dt,
            weights_matrix=valid_weights,
            use_bounding_box=True,
        )

    @staticmethod
    def _load_product_weights(
        weights_cache: str | None,
        prod_name: str,
    ) -> ZonalWeightMatrix | None:
        """Load cached weights for ``prod_name`` from a file or directory."""
        if weights_cache is None:
            return None
        cache_path = Path(weights_cache)
        if cache_path.is_dir():
            prod_file = cache_path / f'weights_{prod_name.lower()}.npz'
            if not prod_file.exists():
                return None
            return ZonalWeightMatrix.load(str(prod_file))
        return ZonalWeightMatrix.load(str(cache_path))

    def _backfill_new_basins(  # noqa: PLR0913 - explicit backfill planner
        self,
        *,
        prod_name: str,
        prod_enum: Product,
        basins_gdf: gpd.GeoDataFrame,
        basin_ids: Sequence[str],
        start_dt: pd.Timestamp,
        ref_dt: pd.Timestamp,
        mode: str,
        lookback_days: int | None,
        state_dt: pd.Timestamp | None,
        spinup_only_lead_1d: bool,
        full_forecast_days: int,
    ) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Backfill newly added basins, returning ``(active, window)`` starts.

        In ``hotstart`` mode, newly added basins always receive a full 365-day
        cold-start spin-up window (even when ``weights_cache`` is supplied or
        when all requested basins are disjoint from existing store basins).
        """
        if not self.writer.store_exists(prod_enum):
            return start_dt, start_dt
        store_info = self.writer.get_store_info(prod_enum)
        if (
            store_info is None
            or not store_info['bands']
            or len(store_info['dates']) == 0
        ):
            return start_dt, start_dt

        store_basins = set(store_info['basins'])
        present_basins = [b for b in basin_ids if b in store_basins]
        missing_basins = [b for b in basin_ids if b not in store_basins]
        if not missing_basins:
            return start_dt, start_dt

        mode_norm = mode.lower().strip()
        backfill_start = (
            min(
                start_dt,
                ref_dt - pd.Timedelta(days=DEFAULT_COLDSTART_LOOKBACK_DAYS),
            )
            if mode_norm in ('hotstart', 'hot_start')
            else start_dt
        )
        effective_window_start = min(backfill_start, start_dt)

        # Disjoint new basins: no existing basins to skip, so extract directly
        # across the full coldstart backfill window.
        if not present_basins:
            return backfill_start, effective_window_start

        present_start, _ = self.plan_product_window(
            prod_enum,
            basin_ids=present_basins,
            reference_date=ref_dt,
            mode=mode,
            lookback_days=lookback_days,
            hot_start_state_date=state_dt,
            overwrite=False,
            spinup_only_lead_1d=spinup_only_lead_1d,
            full_forecast_days=full_forecast_days,
        )
        if present_start <= backfill_start:
            return present_start, min(present_start, effective_window_start)

        hist_end_dt = present_start - pd.Timedelta(days=1)
        logger.info(
            '[%s] Backfilling %d newly added basin(s) for %s over '
            '[%s .. %s]...',
            mode.upper(),
            len(missing_basins),
            prod_name,
            backfill_start.strftime('%Y-%m-%d'),
            hist_end_dt.strftime('%Y-%m-%d'),
        )
        ds_missing = self._extract_product_dataset(
            prod_name,
            basins_gdf=basins_gdf.loc[missing_basins],
            start_dt=backfill_start,
            end_dt=hist_end_dt,
            reference_dt=ref_dt,
            spinup_only_lead_1d=spinup_only_lead_1d,
            full_forecast_days=full_forecast_days,
            weights_matrix=None,
        )
        self.writer.write_or_append(
            ds_missing,
            prod_enum,
            overwrite_existing_basins=False,
            preserve_existing_valid=True,
            allow_2d_expansion=True,
        )
        return present_start, effective_window_start

    def fetch(  # noqa: C901, PLR0913 - public real-time fetch API
        self,
        basins: str
        | os.PathLike[str]
        | gpd.GeoDataFrame
        | dict[str, Any]
        | Sequence[Any],
        *,
        mode: str = 'hotstart',
        reference_date: str | pd.Timestamp | None = None,
        lookback_days: int | None = None,
        products: Sequence[str | Product] | None = None,
        hot_start_state_path: str | os.PathLike[str] | None = None,
        spinup_only_lead_1d: bool = True,
        full_forecast_days: int = DEFAULT_FULL_FORECAST_DAYS,
        id_column: str | None = None,
        overwrite: bool = False,
        weights_cache: str | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> RealtimeFetchResult:
        """Fetch real-time meteorological forcings and update Zarr stores."""
        t_start = time.time()
        basins_gdf = load_basin_geometries(basins, id_column=id_column)
        basin_ids = [str(b) for b in basins_gdf.index]

        target_prods = (
            list(DEFAULT_REALTIME_PRODUCTS)
            if products is None
            else [
                p.value if isinstance(p, Product) else str(p).strip().upper()
                for p in products
            ]
        )
        for prod_name in target_prods:
            if prod_name not in SUPPORTED_REALTIME_PRODUCTS:
                raise ValueError(
                    f'Unsupported product {prod_name!r}. Supported products: '
                    f'{list(SUPPORTED_REALTIME_PRODUCTS)}'
                )

        if weights_cache is not None and not Path(weights_cache).exists():
            raise FileNotFoundError(
                f'Weights cache path does not exist: {weights_cache!r}'
            )

        ref_dt = self.resolve_reference_date(
            reference_date, products=target_prods
        )
        state_dt: pd.Timestamp | None = None
        if hot_start_state_path is not None:
            state_dt = read_hot_start_state_date(hot_start_state_path)
            logger.info(
                'Detected hot-start state timestamp: %s',
                state_dt.strftime('%Y-%m-%d'),
            )

        stores: dict[str, str] = {}
        product_windows: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
        overall_start = ref_dt
        overall_end = ref_dt

        if progress_callback is not None:
            progress_callback(
                {
                    'event': 'init',
                    'products': list(target_prods),
                    'reference_date': ref_dt.strftime('%Y-%m-%d'),
                    'mode': mode.lower().strip(),
                    'basins': list(basin_ids),
                }
            )

        for prod_idx, prod_name in enumerate(target_prods):
            prod_enum = Product[prod_name]
            start_dt, end_dt = self.plan_product_window(
                prod_enum,
                basin_ids=basin_ids,
                reference_date=ref_dt,
                mode=mode,
                lookback_days=lookback_days,
                hot_start_state_date=state_dt,
                overwrite=overwrite,
                spinup_only_lead_1d=spinup_only_lead_1d,
                full_forecast_days=full_forecast_days,
            )

            active_start_dt = start_dt
            reported_start_dt = start_dt
            if not overwrite:
                active_start_dt, reported_start_dt = self._backfill_new_basins(
                    prod_name=prod_name,
                    prod_enum=prod_enum,
                    basins_gdf=basins_gdf,
                    basin_ids=basin_ids,
                    start_dt=start_dt,
                    ref_dt=ref_dt,
                    mode=mode,
                    lookback_days=lookback_days,
                    state_dt=state_dt,
                    spinup_only_lead_1d=spinup_only_lead_1d,
                    full_forecast_days=full_forecast_days,
                )

            product_windows[prod_name] = (reported_start_dt, end_dt)
            overall_start = min(overall_start, reported_start_dt)
            overall_end = max(overall_end, end_dt)
            window_days = max(1, int((end_dt - reported_start_dt).days) + 1)

            if progress_callback is not None:
                progress_callback(
                    {
                        'event': 'product_start',
                        'product': prod_name,
                        'product_index': prod_idx,
                        'total_products': len(target_prods),
                        'start_date': reported_start_dt.strftime('%Y-%m-%d'),
                        'end_date': end_dt.strftime('%Y-%m-%d'),
                        'window_days': window_days,
                    }
                )

            logger.info(
                '[%s] Fetching %s from %s to %s (reference_date=%s)...',
                mode.upper(),
                prod_name,
                active_start_dt.strftime('%Y-%m-%d'),
                end_dt.strftime('%Y-%m-%d'),
                ref_dt.strftime('%Y-%m-%d'),
            )

            prod_weights = self._load_product_weights(weights_cache, prod_name)
            ds = self._extract_product_dataset(
                prod_name,
                basins_gdf=basins_gdf,
                start_dt=active_start_dt,
                end_dt=end_dt,
                reference_dt=ref_dt,
                spinup_only_lead_1d=spinup_only_lead_1d,
                full_forecast_days=full_forecast_days,
                weights_matrix=prod_weights,
            )

            if progress_callback is not None:
                progress_callback(
                    {
                        'event': 'product_writing',
                        'product': prod_name,
                        'product_index': prod_idx,
                        'total_products': len(target_prods),
                    }
                )

            store_path = self.writer.write_or_append(
                ds,
                prod_enum,
                overwrite=overwrite,
                overwrite_existing_basins=overwrite,
                preserve_existing_valid=not overwrite,
                allow_2d_expansion=True,
            )
            self.writer.consolidate_metadata(prod_enum)
            stores[prod_name] = store_path
            logger.info('Updated %s Zarr store at %s', prod_name, store_path)

            if progress_callback is not None:
                progress_callback(
                    {
                        'event': 'product_complete',
                        'product': prod_name,
                        'product_index': prod_idx,
                        'total_products': len(target_prods),
                        'store_path': str(store_path),
                        'start_date': reported_start_dt.strftime('%Y-%m-%d'),
                        'end_date': end_dt.strftime('%Y-%m-%d'),
                    }
                )

        if progress_callback is not None:
            progress_callback(
                {
                    'event': 'complete',
                    'products': list(target_prods),
                    'stores': dict(stores),
                    'elapsed_seconds': time.time() - t_start,
                }
            )

        return RealtimeFetchResult(
            stores=stores,
            mode=mode.lower().strip(),
            reference_date=ref_dt,
            start_date=overall_start,
            end_date=overall_end,
            product_windows=product_windows,
            basins=basin_ids,
            elapsed_seconds=time.time() - t_start,
        )


def fetch_realtime_multimet(  # noqa: PLR0913 - public convenience entry point
    basins: str
    | os.PathLike[str]
    | gpd.GeoDataFrame
    | dict[str, Any]
    | Sequence[Any],
    output_dir: str | os.PathLike[str],
    *,
    mode: str = 'hotstart',
    reference_date: str | pd.Timestamp | None = None,
    lookback_days: int | None = None,
    products: Sequence[str | Product] | None = None,
    hot_start_state_path: str | os.PathLike[str] | None = None,
    imerg_source: str = 'gesdisc',
    hres_bucket: str = ECMWF_OPEN_DATA_BUCKET,
    cpc_cache_dir: str | None = None,
    spinup_only_lead_1d: bool = True,
    full_forecast_days: int = DEFAULT_FULL_FORECAST_DAYS,
    id_column: str | None = None,
    overwrite: bool = False,
    weights_cache: str | None = None,
    earthdata_username: str | None = None,
    earthdata_password: str | None = None,
    earthdata_token: str | None = None,
    netrc_path: str | None = None,
    gcp_project: str | None = None,
    hres_fs: fsspec.AbstractFileSystem | None = None,
    dynamical_loaders: Mapping[str, DynamicalDataLoader] | None = None,
    include_ensemble_members: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> RealtimeFetchResult:
    """Fetch Cold-Start or Hot-Start real-time forcings into Zarr stores."""
    fetcher = RealtimeForcingFetcher(
        output_dir=output_dir,
        hres_bucket=hres_bucket,
        imerg_source=imerg_source,
        cpc_cache_dir=cpc_cache_dir,
        earthdata_username=earthdata_username,
        earthdata_password=earthdata_password,
        earthdata_token=earthdata_token,
        netrc_path=netrc_path,
        gcp_project=gcp_project,
        hres_fs=hres_fs,
        dynamical_loaders=dynamical_loaders,
        include_ensemble_members=include_ensemble_members,
    )
    return fetcher.fetch(
        basins=basins,
        mode=mode,
        reference_date=reference_date,
        lookback_days=lookback_days,
        products=products,
        hot_start_state_path=hot_start_state_path,
        spinup_only_lead_1d=spinup_only_lead_1d,
        full_forecast_days=full_forecast_days,
        id_column=id_column,
        overwrite=overwrite,
        weights_cache=weights_cache,
        progress_callback=progress_callback,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``multimet-realtime``."""
    parser = argparse.ArgumentParser(
        prog='multimet-realtime',
        description=(
            'Fetch operational real-time meteorological forcings (Cold-Start '
            'or Hot-Start) into MultiMet Zarr stores.'
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--basins-path',
        '--basins_path',
        dest='basins_path',
        nargs='+',
        required=True,
        help='Path(s) to GeoJSON or Shapefile catchment boundaries.',
    )
    parser.add_argument(
        '--output-dir',
        '--output_dir',
        dest='output_dir',
        type=str,
        required=True,
        help='Destination directory for <PRODUCT>/timeseries.zarr stores.',
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=('coldstart', 'hotstart'),
        default='hotstart',
        help=(
            "Execution mode: 'coldstart' fetches 365-day spin-up + 10-day "
            "forecast; 'hotstart' incrementally updates existing stores up to "
            'reference-date.'
        ),
    )
    parser.add_argument(
        '--reference-date',
        '--reference_date',
        dest='reference_date',
        type=str,
        default='latest',
        help=(
            "Forecast initialization date (YYYY-MM-DD) or 'latest' to "
            'auto-discover the newest published 00z forecast run.'
        ),
    )
    parser.add_argument(
        '--lookback-days',
        '--lookback_days',
        dest='lookback_days',
        type=positive_int,
        default=None,
        help=(
            'Optional override for spin-up / catch-up lookback days before '
            'reference-date (defaults to 365 for coldstart, 7 for hotstart).'
        ),
    )
    parser.add_argument(
        '--products',
        type=str,
        default=','.join(DEFAULT_REALTIME_PRODUCTS),
        help=(
            'Comma-separated list of real-time products to fetch '
            f'({",".join(SUPPORTED_REALTIME_PRODUCTS)}).'
        ),
    )
    parser.add_argument(
        '--include-ensemble-members',
        '--include_ensemble_members',
        dest='include_ensemble_members',
        action='store_true',
        default=False,
        help=(
            'Also emit raw 4D (basin, date, ensemble_member, lead_time) '
            'variables for ensemble products (IFS_ENS, GEFS, AIFS_ENS).'
        ),
    )
    parser.add_argument(
        '--hot-start-state',
        '--hot_start_state',
        dest='hot_start_state',
        type=str,
        default=None,
        help=(
            'Optional path to openhydronet hot-start .npz state file or '
            'directory.'
        ),
    )
    parser.add_argument(
        '--imerg-source',
        '--imerg_source',
        dest='imerg_source',
        type=str,
        choices=SUPPORTED_IMERG_SOURCES,
        default='gesdisc',
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--hres-bucket',
        '--hres_bucket',
        dest='hres_bucket',
        type=str,
        default=ECMWF_OPEN_DATA_BUCKET,
        help='GCS bucket name or URI for ECMWF Open Data HRES GRIB2 files.',
    )
    parser.add_argument(
        '--cpc-cache-dir',
        '--cpc_cache_dir',
        dest='cpc_cache_dir',
        type=str,
        default=None,
        help='Local cache directory for NOAA PSL CPC yearly NetCDF files.',
    )
    parser.add_argument(
        '--full-hindcast-leads',
        '--full_hindcast_leads',
        dest='full_hindcast_leads',
        action='store_true',
        default=False,
        help=(
            'Fetch all 10 lead days (24h..240h) for every historical spin-up '
            'date instead of only lead_time=1D (24h) on dates prior to '
            'reference-date.'
        ),
    )
    parser.add_argument(
        '--full-forecast-days',
        '--full_forecast_days',
        dest='full_forecast_days',
        type=positive_int,
        default=DEFAULT_FULL_FORECAST_DAYS,
        help=(
            'Number of trailing initialization dates up to reference-date for '
            'which all 10 forecast lead days are fetched.'
        ),
    )
    parser.add_argument(
        '--id-column',
        '--id_column',
        dest='id_column',
        type=str,
        default=None,
        help='Optional column name for basin ID in the input geometry file.',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        default=False,
        help='Overwrite existing destination Zarr stores from scratch.',
    )
    parser.add_argument(
        '--weights-cache',
        '--weights_cache',
        dest='weights_cache',
        type=str,
        default=None,
        help='Optional path to precomputed .npz zonal weight matrix or dir.',
    )
    parser.add_argument(
        '--earthdata-username',
        '--earthdata_username',
        dest='earthdata_username',
        type=str,
        default=None,
        help=(
            'Optional NASA Earthdata Login username. Supply secrets via '
            'EARTHDATA_TOKEN or EARTHDATA_PASSWORD env vars or ~/.netrc.'
        ),
    )
    parser.add_argument(
        '--netrc-path',
        '--netrc_path',
        dest='netrc_path',
        type=str,
        default=None,
        help='Optional path to .netrc file for NASA Earthdata credentials.',
    )
    parser.add_argument(
        '--gcp-project',
        '--gcp_project',
        '--project',
        dest='gcp_project',
        type=str,
        default=None,
        help='Optional GCP project ID for GCS operations.',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``multimet-realtime``."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    prods = [p.strip().upper() for p in args.products.split(',') if p.strip()]

    logger.info(
        'Starting MultiMet real-time fetch (mode=%s, reference_date=%s, '
        'products=%s)',
        args.mode,
        args.reference_date,
        prods,
    )
    try:
        result = fetch_realtime_multimet(
            basins=args.basins_path,
            output_dir=args.output_dir,
            mode=args.mode,
            reference_date=args.reference_date,
            lookback_days=args.lookback_days,
            products=prods,
            hot_start_state_path=args.hot_start_state,
            imerg_source=args.imerg_source,
            hres_bucket=args.hres_bucket,
            cpc_cache_dir=args.cpc_cache_dir,
            spinup_only_lead_1d=not args.full_hindcast_leads,
            full_forecast_days=args.full_forecast_days,
            id_column=args.id_column,
            overwrite=args.overwrite,
            weights_cache=args.weights_cache,
            earthdata_username=args.earthdata_username,
            netrc_path=args.netrc_path,
            gcp_project=args.gcp_project,
            include_ensemble_members=args.include_ensemble_members,
        )
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)  # noqa: T201 - CLI error output
        return 1

    logger.info(
        'Completed real-time %s fetch for reference_date=%s in %.2fs:',
        result.mode,
        result.reference_date.strftime('%Y-%m-%d'),
        result.elapsed_seconds,
    )
    for prod, store_path in result.stores.items():
        w_start, w_end = result.product_windows[prod]
        logger.info(
            '  - %-10s [%s .. %s] -> %s',
            prod,
            w_start.strftime('%Y-%m-%d'),
            w_end.strftime('%Y-%m-%d'),
            store_path,
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
