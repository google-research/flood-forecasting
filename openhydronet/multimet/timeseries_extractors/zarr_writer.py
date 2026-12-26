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

"""Zarr store initialization, schema validation, and append/merge writer."""

from __future__ import annotations

import inspect
import json
import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fsspec
import numpy as np
import pandas as pd
import xarray as xr
import zarr

from openhydronet.multimet.timeseries_extractors.config import (
    DEFAULT_CHUNKS_FORECAST,
    DEFAULT_CHUNKS_NOWCAST,
    ENSEMBLE_MEMBER_BANDS,
    ENSEMBLE_MEMBER_COUNTS,
    ENSEMBLE_MISSING_FRACTION_VAR,
    FORECAST_LEAD_DAYS,
    MISSING_FRACTION_VAR,
    PRODUCT_BANDS,
    PRODUCT_METADATA_ATTRS,
    PRODUCT_TYPES,
    Product,
    ProductType,
)
from openhydronet.multimet.utils.gcs import configure_gcp_project
from openhydronet.multimet.utils.storage import (
    is_remote_target,
    remove_local_store_dir,
    resolve_zarr_target,
)
from openhydronet.utils.file_paths import atomic_write_path, is_dangerous_root

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

logger = logging.getLogger(__name__)

_MIN_BASIN_UNICODE_LEN = 22
_NDIM_1D = 1
_NDIM_2D = 2
_NDIM_3D = 3
_NDIM_4D = 4
_MISSING_IMPROVEMENT_EPS = 1e-5

_OPTIONAL_SECONDARY_BANDS: Mapping[Product, tuple[str, ...]] = {
    Product.CPC: ('cpc_num_stations',),
    Product.ERA5_LAND: tuple(
        b
        for b in PRODUCT_BANDS[Product.ERA5_LAND]
        if b.endswith(('_min', '_max'))
    ),
}
_HRES_RADIATION_BANDS: frozenset[str] = frozenset(
    {
        'hres_surface_net_solar_radiation',
        'hres_surface_net_thermal_radiation',
    }
)
_HRES_RADIATION_START_DATE = pd.Timestamp('2024-03-06')


def check_zarr_store_exists(store_path: str | os.PathLike[str]) -> bool:
    """Return True if a Zarr v2 or v3 store exists at ``store_path``."""
    path_str = os.fspath(store_path)
    if not is_remote_target(path_str):
        root = Path(path_str)
        return (
            (root / 'zarr.json').exists()
            or (root / '.zgroup').exists()
            or (root / '.zmetadata').exists()
        )

    fs, fs_path = fsspec.core.url_to_fs(path_str)
    trimmed = fs_path.rstrip('/')
    return bool(
        fs.exists(f'{trimmed}/zarr.json')
        or fs.exists(f'{trimmed}/.zgroup')
        or fs.exists(f'{trimmed}/.zmetadata')
    )


def join_store_path(base: str, *parts: str) -> str:
    """Join path segments using ``/`` for remote URIs and OS paths locally."""
    if is_remote_target(base):
        cleaned = [base.rstrip('/'), *(p.strip('/') for p in parts if p)]
        return '/'.join(cleaned)
    return str(Path(base, *parts))


def unique_temp_suffix() -> str:
    """Return a collision-resistant ``<pid>_<uuid8>`` temp directory suffix."""
    return f'{os.getpid()}_{uuid.uuid4().hex[:8]}'


def remove_store_path(store_path: str | os.PathLike[str]) -> None:
    """Safely remove a local or remote Zarr store directory if it exists.

    Refuses dangerous local roots (via ``is_dangerous_root``) and remote bucket
    roots (where ``fs_path.strip('/')`` contains no ``'/'``).
    """
    path_str = os.fspath(store_path)
    resolved_path, is_remote = resolve_zarr_target(path_str)
    if is_remote:
        fs, fs_path = fsspec.core.url_to_fs(resolved_path)
        trimmed = fs_path.strip('/')
        if '/' not in trimmed:
            raise ValueError(
                'Refusing to recursively delete remote bucket root: '
                f'{path_str!r}'
            )
        if fs.exists(fs_path):
            fs.rm(fs_path, recursive=True)
        return

    local_path = Path(resolved_path)
    remove_local_store_dir(local_path, label='Zarr store')


def _swap_remote_store_directory(
    tmp_store_path: str,
    target_store_path: str,
    *,
    tmp_parent_dir: str,
) -> None:
    """Replace a remote Zarr store, preserving staging data on failure."""
    fs, target_fs_path = fsspec.core.url_to_fs(target_store_path)
    _, tmp_fs_path = fsspec.core.url_to_fs(tmp_store_path)
    if '/' not in target_fs_path.strip('/'):
        raise ValueError(
            f'Refusing to overwrite remote bucket root: {target_store_path!r}'
        )
    try:
        if fs.exists(target_fs_path):
            fs.rm(target_fs_path, recursive=True)
        if hasattr(fs, 'mv'):
            fs.mv(tmp_fs_path, target_fs_path, recursive=True)
        else:
            fs.copy(tmp_fs_path, target_fs_path, recursive=True)
            fs.rm(tmp_fs_path, recursive=True)
    except Exception:
        logger.exception(
            'Remote swap into %s failed; preserving staged store at %s '
            'for recovery.',
            target_store_path,
            tmp_store_path,
        )
        raise
    remove_store_path(tmp_parent_dir)


def _swap_store_directory(
    tmp_store_path: str,
    target_store_path: str,
    *,
    tmp_parent_dir: str,
) -> None:
    """Atomically replace ``target_store_path`` with ``tmp_store_path``.

    Locally, the existing store is renamed to a sibling ``.bak_<pid>_<uuid8>``
    backup first, the new store is moved into place, and the backup is deleted
    only after the move succeeds (rolling back automatically on any failure).
    Remotely, ``tmp_parent_dir`` is preserved and logged on failure so data is
    never silently lost.
    """
    if is_remote_target(target_store_path):
        _swap_remote_store_directory(
            tmp_store_path, target_store_path, tmp_parent_dir=tmp_parent_dir
        )
        return

    target_path = Path(target_store_path)
    if is_dangerous_root(target_path):
        raise ValueError(
            f'Refusing to overwrite dangerous root path: {target_path}'
        )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = target_path.with_name(
        f'{target_path.name}.bak_{unique_temp_suffix()}'
    )
    moved_to_backup = False
    try:
        if target_path.exists():
            shutil.move(str(target_path), str(backup_path))
            moved_to_backup = True
        shutil.move(tmp_store_path, str(target_path))
    except BaseException:
        if (
            moved_to_backup
            and backup_path.exists()
            and not target_path.exists()
        ):
            try:
                shutil.move(str(backup_path), str(target_path))
            except OSError:
                logger.warning(
                    'Failed to restore backup store %s to %s during rollback.',
                    backup_path,
                    target_path,
                    exc_info=True,
                )
        try:
            remove_store_path(tmp_parent_dir)
        except Exception:
            logger.warning(
                'Failed to clean up temporary staging directory %s during '
                'rollback.',
                tmp_parent_dir,
                exc_info=True,
            )
        raise

    if moved_to_backup and backup_path.exists():
        remove_store_path(backup_path)
    remove_store_path(tmp_parent_dir)


def _repair_single_var_basin_dim(sub_dir: Path, expected_n: int) -> bool:
    """Repair one Zarr v2 variable's ``basin`` axis length if mismatched."""
    za_path = sub_dir / '.zarray'
    zattr_path = sub_dir / '.zattrs'
    if not (za_path.is_file() and zattr_path.is_file()):
        return False
    try:
        za_doc = json.loads(za_path.read_text(encoding='utf-8'))
        zattr_doc = json.loads(zattr_path.read_text(encoding='utf-8'))
        dims = zattr_doc.get('_ARRAY_DIMENSIONS', [])
        if 'basin' in dims:
            b_axis = dims.index('basin')
            if int(za_doc['shape'][b_axis]) != expected_n:
                za_doc['shape'][b_axis] = expected_n
                with atomic_write_path(za_path) as tmp_path:
                    tmp_path.write_text(
                        json.dumps(za_doc, indent=2), encoding='utf-8'
                    )
                return True
    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
    ) as exc:
        logger.warning(
            'Skipping basin dimension repair for %s due to metadata error: %s',
            sub_dir,
            exc,
        )
    return False


def repair_zarr_basin_dimension_mismatch(
    store_path: str | os.PathLike[str],
) -> bool:
    """Repair partial-append Zarr v2 arrays whose ``basin`` length diverged."""
    path_str = os.fspath(store_path)
    if is_remote_target(path_str):
        return False
    root = Path(path_str)
    basin_zarray_path = root / 'basin' / '.zarray'
    if not (root.is_dir() and basin_zarray_path.is_file()):
        return False
    try:
        basin_zarray = json.loads(basin_zarray_path.read_text(encoding='utf-8'))
        expected_n = int(basin_zarray['shape'][0])
    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
    ) as exc:
        logger.warning(
            'Unable to inspect basin coordinate metadata at %s: %s',
            basin_zarray_path,
            exc,
        )
        return False

    repaired = False
    for sub_dir in root.iterdir():
        if (
            sub_dir.name == 'basin'
            or sub_dir.name.startswith('.')
            or not sub_dir.is_dir()
        ):
            continue
        if _repair_single_var_basin_dim(sub_dir, expected_n):
            repaired = True

    if repaired:
        try:
            zarr.consolidate_metadata(path_str)
        except (OSError, KeyError, ValueError) as exc:
            logger.warning(
                'Failed to re-consolidate metadata after basin dimension '
                'repair at %s: %s',
                path_str,
                exc,
            )
    return repaired


def _strip_chunk_encoding(ds: xr.Dataset) -> xr.Dataset:
    """Return a shallow copy of ``ds`` without stale Zarr chunk encodings."""
    cleaned = ds.copy(deep=False)
    for var in cleaned.variables.values():
        var.encoding.pop('chunks', None)
        var.encoding.pop('preferred_chunks', None)
    return cleaned


def _safe_to_zarr(
    ds: xr.Dataset,
    store_path: str | os.PathLike[str],
    **kwargs: Any,  # noqa: ANN401 - forwarded to xarray.Dataset.to_zarr
) -> None:
    """Write ``ds`` to Zarr format 2 for broad compatibility."""
    sig = inspect.signature(xr.Dataset.to_zarr)
    if 'zarr_format' in sig.parameters:
        kwargs.setdefault('zarr_format', 2)
    if kwargs.get('append_dim') is not None or kwargs.get('region') is not None:
        repair_zarr_basin_dimension_mismatch(store_path)
        if 'align_chunks' in sig.parameters:
            kwargs.setdefault('align_chunks', True)
        ds = _strip_chunk_encoding(ds)
    ds.to_zarr(store_path, **kwargs)


def _validate_variable_consistency(
    existing_vars: Collection[str],
    incoming_vars: Collection[str],
    store_path: str,
) -> None:
    """Raise ``ValueError`` if existing and incoming store variables differ."""
    existing_set = set(existing_vars)
    incoming_set = set(incoming_vars)
    if existing_set != incoming_set:
        only_existing = sorted(existing_set - incoming_set)
        only_incoming = sorted(incoming_set - existing_set)
        raise ValueError(
            f'Variable set mismatch when appending to {store_path}. '
            f'Only in existing store: {only_existing}; '
            f'only in incoming dataset: {only_incoming}. '
            'Check whether include_ensemble_members or product variables '
            'changed between runs.'
        )


def _default_chunk_spec(
    product: Product,
    *,
    num_basins: int | None = None,
    ensemble_member: int | None = None,
) -> dict[str, int]:
    """Build default Zarr chunking dict (date chunk = 1)."""
    is_forecast = PRODUCT_TYPES[product] == ProductType.FORECAST
    if num_basins is not None:
        spec: dict[str, int] = {'basin': num_basins, 'date': 1}
        if is_forecast:
            spec['lead_time'] = FORECAST_LEAD_DAYS[product]
    else:
        spec = dict(
            DEFAULT_CHUNKS_FORECAST if is_forecast else DEFAULT_CHUNKS_NOWCAST
        )
    if ensemble_member is not None:
        spec['ensemble_member'] = ensemble_member
    return spec


def _forecast_lead_coord(product: Product) -> tuple[int, xr.DataArray]:
    """Return ``(lead_steps, lead_time_coord)`` for a forecast product."""
    lead_steps = FORECAST_LEAD_DAYS[product]
    return lead_steps, xr.DataArray(
        np.arange(1, lead_steps + 1, dtype=np.int64),
        dims=['lead_time'],
        attrs={'units': 'days', 'dtype': 'timedelta64[ns]'},
    )


def _date_slice_keys(
    ndim: int, local_idx: int, store_idx: int
) -> tuple[tuple[int | slice, ...], tuple[int | slice, ...]]:
    """Build ``(local_key, store_key)`` tuple slices along axis 1."""
    trailing = (slice(None),) * (ndim - 2)
    return (
        (slice(None), local_idx, *trailing),
        (slice(None), store_idx, *trailing),
    )


def _broadcast_basin_mask(
    in_incoming_mask: np.ndarray, ndim: int
) -> np.ndarray:
    """Reshape a 1D ``(basin,)`` boolean mask to broadcast across ``ndim``."""
    return in_incoming_mask.reshape(
        (len(in_incoming_mask), *((1,) * (ndim - 1)))
    )


def _load_missing_slice_caches(
    z_var: zarr.Array,
    incoming_vals: np.ndarray,
    indices: Sequence[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Load existing and incoming missing-fraction date slices into dicts."""
    old_cache: dict[int, np.ndarray] = {}
    new_cache: dict[int, np.ndarray] = {}
    for local_idx, store_idx in enumerate(indices):
        local_key, store_key = _date_slice_keys(
            incoming_vals.ndim, local_idx, store_idx
        )
        old_cache[store_idx] = np.asarray(z_var[store_key], dtype=np.float32)
        new_cache[local_idx] = incoming_vals[local_key]
    return old_cache, new_cache


class MultiMetZarrWriter:
    """Write, append, and maintain MultiMet forcing datasets in Zarr stores."""

    def __init__(self, output_dir: str | os.PathLike[str]):
        """Initialize writer rooted at ``output_dir`` (local path or URI)."""
        self.output_dir = str(output_dir)
        if self.output_dir.startswith(('gs://', 'gcs://')):
            configure_gcp_project()
        self._open_groups: dict[Product, zarr.Group] = {}

    def get_store_path(self, product: Product) -> str:
        """Return path or URI to ``product``'s ``timeseries.zarr`` store."""
        return join_store_path(
            self.output_dir, product.value, 'timeseries.zarr'
        )

    def store_exists(self, product: Product) -> bool:
        """Return True if ``product``'s Zarr store exists."""
        return check_zarr_store_exists(self.get_store_path(product))

    def _open_group(
        self,
        product: Product,
        *,
        mode: str = 'r+',
        root_group: zarr.Group | None = None,
    ) -> zarr.Group:
        """Return an open ``zarr.Group`` handle for ``product``."""
        if root_group is not None:
            return root_group
        if product in self._open_groups:
            return self._open_groups[product]
        store_path = self.get_store_path(product)
        group = zarr.open_group(store_path, mode=mode)
        if mode != 'r':
            self._open_groups[product] = group
        return group

    def get_store_info(self, product: Product) -> dict[str, Any] | None:
        """Inspect an existing Zarr store and return its metadata summary."""
        if not self.store_exists(product):
            return None

        store_path = self.get_store_path(product)
        repair_zarr_basin_dimension_mismatch(store_path)
        with xr.open_zarr(store_path) as ds:
            if 'basin' not in ds.coords or 'date' not in ds.coords:
                return None

            basins = [str(b).rstrip('\x00') for b in ds['basin'].to_numpy()]
            basin_dtype = ds['basin'].dtype
            dates = pd.DatetimeIndex(ds['date'].to_numpy())

            is_forecast = PRODUCT_TYPES[product] == ProductType.FORECAST
            lead_time = (
                list(ds['lead_time'].to_numpy())
                if is_forecast and 'lead_time' in ds.coords
                else None
            )

            bands = [b for b in PRODUCT_BANDS[product] if b in ds.data_vars]
            shape = ds[bands[0]].shape if bands else None

            return {
                'store_path': store_path,
                'basins': basins,
                'basin_dtype': basin_dtype,
                'dates': dates,
                'bands': bands,
                'is_forecast': is_forecast,
                'lead_time': lead_time,
                'shape': shape,
            }

    @staticmethod
    def _validate_batches_for_chunk_size(
        batches: Sequence[tuple[int, int]],
        date_chunk: int,
        *,
        store_path: str,
        var_name: str,
    ) -> None:
        """Verify every batch starts on ``date_chunk`` and none share chunks."""
        seen_chunks: set[int] = set()
        for b_start, b_end in batches:
            if b_start % date_chunk != 0:
                raise ValueError(
                    f'Store {store_path} variable {var_name!r} has date chunk '
                    f'size {date_chunk}, but batch ({b_start}, {b_end}) does '
                    'not start on a date_chunk boundary.'
                )
            batch_chunks = {idx // date_chunk for idx in range(b_start, b_end)}
            overlap = seen_chunks & batch_chunks
            if overlap:
                raise ValueError(
                    f'Store {store_path} variable {var_name!r} has date chunk '
                    f'size {date_chunk}, and multiple batches share date '
                    f'chunk(s) {sorted(overlap)}.'
                )
            seen_chunks.update(batch_chunks)

    def validate_date_chunk_alignment(
        self,
        product: Product,
        batch_size: int = 1,
        batches: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        """Verify store date chunking is safe for lock-free ``batch_size``.

        Raises ``ValueError`` if any data variable has ``chunks[1] != 1`` and
        ``batch_size % chunks[1] != 0``, or if ``batches`` is provided and any
        batch does not start on a ``date_chunk`` boundary or two batches share
        the same Zarr date chunk.
        """
        if batch_size < 1:
            raise ValueError(f'batch_size must be >= 1, got {batch_size}.')
        store_path = self.get_store_path(product)
        if not self.store_exists(product):
            raise FileNotFoundError(
                f'Cannot validate chunk alignment: store missing at '
                f'{store_path}'
            )
        z_root = zarr.open_group(store_path, mode='r')
        candidate_vars = list(
            dict.fromkeys(
                v
                for v in (
                    *PRODUCT_BANDS[product],
                    MISSING_FRACTION_VAR.get(product),
                    ENSEMBLE_MISSING_FRACTION_VAR.get(product),
                    *ENSEMBLE_MEMBER_BANDS.get(product, ()),
                )
                if v
            )
        )

        for var_name in candidate_vars:
            if var_name not in z_root:
                continue
            arr = z_root[var_name]
            if not isinstance(arr, zarr.Array) or arr.ndim < _NDIM_2D:
                continue
            date_chunk = int(arr.chunks[1])
            if date_chunk == 1:
                continue
            if batch_size % date_chunk != 0:
                raise ValueError(
                    f'Store {store_path} variable {var_name!r} has date chunk '
                    f'size {date_chunk}, which is incompatible with lock-free '
                    f'batch_size={batch_size} (require chunks[1] == 1 or '
                    'batch_size % chunks[1] == 0).'
                )
            if batches is not None:
                self._validate_batches_for_chunk_size(
                    batches,
                    date_chunk,
                    store_path=store_path,
                    var_name=var_name,
                )

    def _ensure_companion_variables(
        self, ds: xr.Dataset, product: Product
    ) -> xr.Dataset:
        """Ensure optional secondary and missing-fraction variables exist."""
        prod_type = PRODUCT_TYPES[product]
        expected_dims = (
            ['basin', 'date']
            if prod_type == ProductType.NOWCAST
            else ['basin', 'date', 'lead_time']
        )
        shape = tuple(len(ds[d]) for d in expected_dims)

        optional_bands = set(_OPTIONAL_SECONDARY_BANDS.get(product, ()))
        required_bands = [
            b for b in PRODUCT_BANDS[product] if b not in optional_bands
        ]
        primary_band = next(
            (b for b in required_bands if b in ds.data_vars), None
        )
        if primary_band is None:
            return ds

        out = ds.copy()
        for opt_band in optional_bands:
            if opt_band not in out.data_vars:
                out[opt_band] = (
                    expected_dims,
                    np.full(shape, np.nan, dtype=np.float32),
                )

        missing_var = MISSING_FRACTION_VAR.get(product)
        if missing_var and missing_var not in out.data_vars:
            out[missing_var] = (
                expected_dims,
                np.isnan(out[primary_band].values).astype(np.float32),
            )

        ens_missing_var = ENSEMBLE_MISSING_FRACTION_VAR.get(product)
        if (
            ens_missing_var
            and 'ensemble_member' in out.dims
            and ens_missing_var not in out.data_vars
        ):
            ens_dims = ['basin', 'date', 'ensemble_member', 'lead_time']
            ens_bands = ENSEMBLE_MEMBER_BANDS.get(product, ())
            primary_ens = next(
                (b for b in ens_bands if b in out.data_vars), None
            )
            if primary_ens is not None:
                out[ens_missing_var] = (
                    ens_dims,
                    np.isnan(out[primary_ens].values).astype(np.float32),
                )
            else:
                ens_shape = tuple(len(out[d]) for d in ens_dims)
                out[ens_missing_var] = (
                    ens_dims,
                    np.ones(ens_shape, dtype=np.float32),
                )
        return out

    def _prepare_dataset_for_write(
        self, ds: xr.Dataset, product: Product
    ) -> xr.Dataset:
        """Sort by date, cast float32, validate schema, add companion vars."""
        ds_out = ds.sortby('date').copy()
        for var in ds_out.data_vars:
            if ds_out[var].dtype != np.float32:
                ds_out[var] = ds_out[var].astype(np.float32)
        self.validate_dataset_schema(ds_out, product)
        return self._ensure_companion_variables(ds_out, product)

    @staticmethod
    def _validate_forecast_coords(ds: xr.Dataset, product: Product) -> None:
        """Validate ``lead_time`` coordinate for forecast products."""
        if 'lead_time' not in ds.coords:
            raise ValueError("Forecast dataset missing 'lead_time' coordinate.")
        if not (
            np.issubdtype(ds['lead_time'].dtype, np.timedelta64)
            or np.issubdtype(ds['lead_time'].dtype, np.integer)
        ):
            raise ValueError(
                "'lead_time' coordinate must have integer or timedelta64 "
                f'dtype, got {ds["lead_time"].dtype}'
            )
        expected_leads = FORECAST_LEAD_DAYS[product]
        if len(ds['lead_time']) != expected_leads:
            raise ValueError(
                f'Product {product.value} expects {expected_leads} lead '
                f'time steps, found {len(ds["lead_time"])}'
            )

    @staticmethod
    def _validate_product_bands(ds: xr.Dataset, product: Product) -> None:
        """Validate required product band presence and float32 dtype."""
        optional_bands = set(_OPTIONAL_SECONDARY_BANDS.get(product, ()))
        for band in PRODUCT_BANDS[product]:
            if band not in ds.data_vars:
                if band in optional_bands:
                    continue
                raise ValueError(
                    f'Product {product.value} missing required band variable '
                    f'{band!r}'
                )
            if ds[band].dtype != np.float32:
                raise ValueError(
                    f'Band {band!r} must have dtype float32, got '
                    f'{ds[band].dtype}'
                )

    def validate_dataset_schema(self, ds: xr.Dataset, product: Product) -> None:
        """Validate that ``ds`` strictly complies with the MultiMet schema."""
        prod_type = PRODUCT_TYPES[product]
        expected_dims = (
            ('basin', 'date')
            if prod_type == ProductType.NOWCAST
            else ('basin', 'date', 'lead_time')
        )
        for dim in expected_dims:
            if dim not in ds.dims:
                raise ValueError(
                    f'Product {product.value} missing required dimension '
                    f'{dim!r}. Found dims: {list(ds.dims)}'
                )

        if 'basin' not in ds.coords or 'date' not in ds.coords:
            raise ValueError(
                "Dataset must include 'basin' and 'date' coordinates."
            )
        if not np.issubdtype(ds['date'].dtype, np.datetime64):
            raise ValueError(
                "'date' coordinate must have datetime64 dtype, got "
                f'{ds["date"].dtype}'
            )

        if prod_type == ProductType.FORECAST:
            self._validate_forecast_coords(ds, product)
        self._validate_product_bands(ds, product)

    @staticmethod
    def _write_skeleton_dir(
        local_dir: str,
        coords: dict[str, Any],
        global_attrs: dict[str, Any],
        var_specs: Sequence[
            tuple[
                str, list[str], tuple[int, ...], tuple[int, ...], dict[str, Any]
            ]
        ],
    ) -> None:
        """Write a Zarr v2 skeleton directory with NaN-filled array metadata."""
        coord_ds = xr.Dataset(coords=coords, attrs=global_attrs)
        coord_ds['_f32_template'] = (
            ['_f32_dim'],
            np.zeros(1, dtype=np.float32),
        )
        _safe_to_zarr(coord_ds, local_dir, mode='w', consolidated=False)
        local_root = Path(local_dir)
        template_dir = local_root / '_f32_template'
        f32_zarray = json.loads(
            (template_dir / '.zarray').read_text(encoding='utf-8')
        )
        compressor_cfg = f32_zarray.get('compressor')
        shutil.rmtree(template_dir)

        for v_name, v_dims, v_shape, v_chunks, v_attrs in var_specs:
            v_dir = local_root / v_name
            v_dir.mkdir(parents=True, exist_ok=True)
            zarray_doc = {
                'chunks': list(v_chunks),
                'compressor': compressor_cfg,
                'dimension_separator': '.',
                'dtype': '<f4',
                'fill_value': 'NaN',
                'filters': None,
                'order': 'C',
                'shape': list(v_shape),
                'zarr_format': 2,
            }
            (v_dir / '.zarray').write_text(
                json.dumps(zarray_doc, indent=2), encoding='utf-8'
            )
            zattrs_doc = {**v_attrs, '_ARRAY_DIMENSIONS': v_dims}
            (v_dir / '.zattrs').write_text(
                json.dumps(zattrs_doc, indent=2), encoding='utf-8'
            )
        zarr.consolidate_metadata(local_dir)

    @staticmethod
    def _build_skeleton_specs(  # noqa: PLR0913 - explicit spec builder
        product: Product,
        basin_ids: list[str],
        dates: list[pd.Timestamp],
        *,
        include_ensemble_members: bool,
        ensemble_members: Sequence[Any] | None,
        unavailable_bands: Collection[str],
    ) -> tuple[
        dict[str, Any],
        list[
            tuple[
                str, list[str], tuple[int, ...], tuple[int, ...], dict[str, Any]
            ]
        ],
    ]:
        """Build coordinate mapping and per-variable Zarr skeleton specs."""
        is_forecast = PRODUCT_TYPES[product] == ProductType.FORECAST
        unavailable_set = set(unavailable_bands)
        basin_strs = [str(b) for b in basin_ids]
        max_basin_len = max(
            [_MIN_BASIN_UNICODE_LEN, *(len(b) for b in basin_strs)]
        )
        coords: dict[str, Any] = {
            'basin': np.array(basin_strs, dtype=f'<U{max_basin_len}'),
            'date': pd.to_datetime(dates).to_numpy(),
        }
        dims = ['basin', 'date']
        shape: tuple[int, ...] = (len(basin_ids), len(dates))
        chunk_spec = _default_chunk_spec(product, num_basins=len(basin_ids))

        if is_forecast:
            lead_steps, coords['lead_time'] = _forecast_lead_coord(product)
            dims.append('lead_time')
            shape = (len(basin_ids), len(dates), lead_steps)

        all_store_vars = list(PRODUCT_BANDS[product])
        missing_var = MISSING_FRACTION_VAR.get(product)
        if missing_var and missing_var not in all_store_vars:
            all_store_vars.append(missing_var)

        base_chunks = tuple(int(chunk_spec[d]) for d in dims)
        base_shape = tuple(int(s) for s in shape)
        var_specs: list[
            tuple[
                str, list[str], tuple[int, ...], tuple[int, ...], dict[str, Any]
            ]
        ] = []
        for band in all_store_vars:
            var_attrs: dict[str, Any] = {}
            if band in unavailable_set:
                var_attrs = {
                    'status': 'unavailable',
                    'comment': (
                        f"Variable '{band}' is unavailable from the "
                        'configured upstream source.'
                    ),
                }
            var_specs.append(
                (band, list(dims), base_shape, base_chunks, var_attrs)
            )

        if (
            is_forecast
            and include_ensemble_members
            and product in ENSEMBLE_MEMBER_BANDS
        ):
            lead_steps = FORECAST_LEAD_DAYS[product]
            ens_coord_vals = (
                np.asarray(ensemble_members)
                if ensemble_members is not None
                else np.arange(ENSEMBLE_MEMBER_COUNTS[product], dtype=np.int64)
            )
            coords['ensemble_member'] = ens_coord_vals
            ens_dims = ['basin', 'date', 'ensemble_member', 'lead_time']
            ens_shape = (
                len(basin_ids),
                len(dates),
                len(ens_coord_vals),
                lead_steps,
            )
            ens_chunks = (len(basin_ids), 1, len(ens_coord_vals), lead_steps)
            var_specs.extend(
                (ens_band, ens_dims, ens_shape, ens_chunks, {})
                for ens_band in ENSEMBLE_MEMBER_BANDS[product]
            )
            ens_missing_var = ENSEMBLE_MISSING_FRACTION_VAR.get(product)
            if ens_missing_var:
                var_specs.append(
                    (ens_missing_var, ens_dims, ens_shape, ens_chunks, {})
                )

        return coords, var_specs

    def initialize_zarr_store(  # noqa: PLR0913 - explicit skeleton parameters
        self,
        product: Product,
        basin_ids: list[str],
        dates: list[pd.Timestamp],
        extra_attrs: Mapping[str, Any] | None = None,
        *,
        include_ensemble_members: bool = False,
        ensemble_members: Sequence[Any] | None = None,
        unavailable_bands: Collection[str] = (),
    ) -> str:
        """Initialize a NaN-filled Zarr v2 store skeleton for ``product``."""
        store_path = self.get_store_path(product)
        coords, var_specs = self._build_skeleton_specs(
            product,
            basin_ids,
            dates,
            include_ensemble_members=include_ensemble_members,
            ensemble_members=ensemble_members,
            unavailable_bands=unavailable_bands,
        )
        global_attrs = dict(PRODUCT_METADATA_ATTRS.get(product, {}))
        if extra_attrs:
            global_attrs.update(extra_attrs)

        if not is_remote_target(store_path):
            self._write_skeleton_dir(
                store_path, coords, global_attrs, var_specs
            )
        else:
            remove_store_path(store_path)
            fs, fs_path = fsspec.core.url_to_fs(store_path)
            with tempfile.TemporaryDirectory() as tmp_dir:
                self._write_skeleton_dir(
                    tmp_dir, coords, global_attrs, var_specs
                )
                tmp_root = Path(tmp_dir)
                payloads = {
                    f'{fs_path.rstrip("/")}/'
                    f'{p.relative_to(tmp_root).as_posix()}': p.read_bytes()
                    for p in tmp_root.rglob('*')
                    if p.is_file()
                }
                fs.pipe(payloads)

        self._open_groups.pop(product, None)
        return store_path

    def consolidate_metadata(self, product: Product) -> str:
        """Consolidate Zarr metadata (``.zmetadata``) after chunk writes."""
        store_path = self.get_store_path(product)
        zarr.consolidate_metadata(store_path)
        return store_path

    def write_direct_chunk(
        self,
        product: Product,
        var_name: str,
        day_idx: int,
        values: np.ndarray,
        root_group: zarr.Group | None = None,
    ) -> str:
        """Write a single-day slice directly to ``var_name`` at ``day_idx``."""
        store_path = self.get_store_path(product)
        is_forecast = PRODUCT_TYPES[product] == ProductType.FORECAST
        z_root = self._open_group(product, mode='r+', root_group=root_group)

        if var_name not in z_root:
            raise KeyError(
                f'Variable {var_name!r} not found in store {store_path}'
            )

        arr = z_root[var_name]
        f32_vals = values.astype(np.float32)
        if is_forecast:
            if f32_vals.ndim == _NDIM_2D:
                arr[:, day_idx, :] = f32_vals
            elif f32_vals.ndim == _NDIM_3D:
                if arr.ndim == _NDIM_4D:
                    arr[:, day_idx, :, :] = f32_vals
                else:
                    arr[:, day_idx : day_idx + 1, :] = f32_vals
            elif f32_vals.ndim == _NDIM_4D:
                arr[:, day_idx : day_idx + 1, :, :] = f32_vals
        elif f32_vals.ndim == _NDIM_1D:
            arr[:, day_idx] = f32_vals
        elif f32_vals.ndim == _NDIM_2D:
            arr[:, day_idx : day_idx + 1] = f32_vals

        return store_path

    @staticmethod
    def _marked_missing_basin_mask_for_var(
        z_root: zarr.Group,
        missing_var: str | None,
        day_idx: int,
    ) -> tuple[bool, np.ndarray | None]:
        """Return ``(in_bounds, mask)`` for one missing-fraction variable."""
        if not (missing_var and missing_var in z_root):
            return True, None
        m_arr = z_root[missing_var]
        if not isinstance(m_arr, zarr.Array):
            return True, None
        if day_idx < 0 or day_idx >= m_arr.shape[1]:
            return False, None
        if m_arr.ndim == _NDIM_4D:
            m_slice = np.asarray(m_arr[:, day_idx, :, :], dtype=np.float32)
            marked = np.isfinite(m_slice) & (m_slice >= 1.0)
            return True, np.all(marked, axis=(1, 2))
        if m_arr.ndim == _NDIM_3D:
            m_slice = np.asarray(m_arr[:, day_idx, :], dtype=np.float32)
            marked = np.isfinite(m_slice) & (m_slice >= 1.0)
            return True, np.all(marked, axis=1)
        m_slice = np.asarray(m_arr[:, day_idx], dtype=np.float32)
        return True, (np.isfinite(m_slice) & (m_slice >= 1.0))

    @staticmethod
    def _decode_store_date_at(
        z_root: zarr.Group, day_idx: int
    ) -> pd.Timestamp | None:
        """Decode ``z_root['date'][day_idx]`` into a UTC-naive Timestamp."""
        if 'date' not in z_root:
            return None
        date_arr = z_root['date']
        if (
            not isinstance(date_arr, zarr.Array)
            or day_idx < 0
            or day_idx >= date_arr.shape[0]
        ):
            return None
        raw_val = date_arr[day_idx]
        if np.issubdtype(date_arr.dtype, np.datetime64):
            return pd.Timestamp(raw_val)
        units = dict(date_arr.attrs).get('units')
        if isinstance(units, str) and ' since ' in units:
            unit_part, origin_part = units.split(' since ', 1)
            origin = pd.Timestamp(origin_part.strip())
            if origin.tzinfo is not None:
                origin = origin.tz_convert('UTC').tz_localize(None)
            unit_key = unit_part.strip().lower().rstrip('s')
            unit_map = {
                'day': 'D',
                'hour': 'h',
                'minute': 'm',
                'second': 's',
                'millisecond': 'ms',
                'microsecond': 'us',
                'nanosecond': 'ns',
            }
            if unit_key in unit_map:
                return origin + pd.to_timedelta(
                    float(raw_val), unit=unit_map[unit_key]
                )
        try:
            return pd.Timestamp(raw_val)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _required_bands_for_day(
        cls,
        z_root: zarr.Group,
        product: Product,
        day_idx: int,
        var_name: str | None,
    ) -> list[str]:
        """Return required band names for completeness check on ``day_idx``."""
        if var_name is not None:
            return [var_name]
        optional_bands = set(_OPTIONAL_SECONDARY_BANDS.get(product, ()))
        if product == Product.HRES:
            day_dt = cls._decode_store_date_at(z_root, day_idx)
            if day_dt is not None and day_dt < _HRES_RADIATION_START_DATE:
                optional_bands.update(_HRES_RADIATION_BANDS)
        required = [
            b for b in PRODUCT_BANDS[product] if b not in optional_bands
        ]
        required.extend(
            ens_band
            for ens_band in ENSEMBLE_MEMBER_BANDS.get(product, ())
            if ens_band in z_root and ens_band not in optional_bands
        )
        return required

    def is_date_chunk_written(  # noqa: C901
        self,
        product: Product,
        day_idx: int,
        var_name: str | None = None,
        root_group: zarr.Group | None = None,
    ) -> bool:
        """Return True if ``day_idx`` is populated for every basin.

        A basin is considered populated on ``day_idx`` if it has finite data in
        all required non-unavailable bands OR a finite ``missing_fraction``
        entry ``>= 1.0`` (explicitly marked completely missing/out-of-domain).
        Unwritten skeleton ``NaN`` slots on any basin return ``False``.
        """
        if root_group is None and product not in self._open_groups:
            if not self.store_exists(product):
                return False
            z_root = zarr.open_group(self.get_store_path(product), mode='r')
        else:
            z_root = self._open_group(product, mode='r', root_group=root_group)

        target_vars = self._required_bands_for_day(
            z_root, product, day_idx, var_name
        )

        in_bounds, basin_marked_missing = (
            self._marked_missing_basin_mask_for_var(
                z_root, MISSING_FRACTION_VAR.get(product), day_idx
            )
        )
        ens_in_bounds, ens_marked_missing = (
            self._marked_missing_basin_mask_for_var(
                z_root, ENSEMBLE_MISSING_FRACTION_VAR.get(product), day_idx
            )
        )
        if not in_bounds or not ens_in_bounds:
            return False

        checked_any = False
        for target_var in target_vars:
            if target_var not in z_root:
                return False
            arr = z_root[target_var]
            if (
                var_name is None
                and dict(arr.attrs).get('status') == 'unavailable'
            ):
                continue
            checked_any = True
            if arr.shape[0] == 0 or day_idx < 0 or day_idx >= arr.shape[1]:
                return False
            if arr.ndim == _NDIM_4D:
                slice_data = np.asarray(arr[:, day_idx, :, :], dtype=np.float32)
                has_finite = np.any(np.isfinite(slice_data), axis=(1, 2))
                marked_missing = (
                    ens_marked_missing
                    if ens_marked_missing is not None
                    else basin_marked_missing
                )
            elif arr.ndim == _NDIM_3D:
                slice_data = np.asarray(arr[:, day_idx, :], dtype=np.float32)
                has_finite = np.any(np.isfinite(slice_data), axis=1)
                marked_missing = basin_marked_missing
            else:
                slice_data = np.asarray(arr[:, day_idx], dtype=np.float32)
                has_finite = np.isfinite(slice_data)
                marked_missing = basin_marked_missing
            basin_ok = (
                has_finite | marked_missing
                if marked_missing is not None
                else has_finite
            )
            if not bool(np.all(basin_ok)):
                return False

        return checked_any

    def _build_nan_skeleton_ds(
        self,
        store_path: str,
        product: Product,
        basin_coord: np.ndarray,
        date_coord: Sequence[Any],
        chunk_spec: dict[str, Any],
    ) -> xr.Dataset:
        """Build a NaN-initialized Dataset matching an existing store."""
        is_forecast = PRODUCT_TYPES[product] == ProductType.FORECAST
        num_basins = len(basin_coord)
        num_dates = len(date_coord)

        coords: dict[str, Any] = {'basin': basin_coord, 'date': date_coord}
        dims = ['basin', 'date']
        shape: tuple[int, ...] = (num_basins, num_dates)

        if is_forecast:
            lead_steps, coords['lead_time'] = _forecast_lead_coord(product)
            dims.append('lead_time')
            shape = (num_basins, num_dates, lead_steps)

        nan_vars: dict[str, Any] = {}
        all_store_vars = list(PRODUCT_BANDS[product])
        missing_var = MISSING_FRACTION_VAR.get(product)
        if missing_var and missing_var not in all_store_vars:
            all_store_vars.append(missing_var)

        local_chunk_spec = dict(chunk_spec)
        repair_zarr_basin_dimension_mismatch(store_path)
        with xr.open_zarr(store_path) as existing_ds:
            existing_var_names = list(existing_ds.data_vars)
            target_var_names = existing_var_names or all_store_vars
            for band in target_var_names:
                if (
                    band in existing_ds.data_vars
                    and existing_ds[band].ndim == _NDIM_4D
                ):
                    continue
                nan_vars[band] = (
                    dims,
                    np.full(shape, np.nan, dtype=np.float32),
                )
            if is_forecast and 'ensemble_member' in existing_ds.dims:
                ens_coord_vals = np.asarray(
                    existing_ds['ensemble_member'].values
                )
                coords['ensemble_member'] = ens_coord_vals
                local_chunk_spec['ensemble_member'] = len(ens_coord_vals)
                ens_dims = ['basin', 'date', 'ensemble_member', 'lead_time']
                ens_shape = (
                    num_basins,
                    num_dates,
                    len(ens_coord_vals),
                    FORECAST_LEAD_DAYS[product],
                )
                for v_name in existing_ds.data_vars:
                    if existing_ds[v_name].ndim == _NDIM_4D:
                        nan_vars[v_name] = (
                            ens_dims,
                            np.full(ens_shape, np.nan, dtype=np.float32),
                        )

        return xr.Dataset(data_vars=nan_vars, coords=coords).chunk(
            local_chunk_spec
        )

    def append_dates(
        self,
        product: Product,
        new_dates: Sequence[pd.Timestamp | str | np.datetime64],
    ) -> tuple[int, int]:
        """Append new dates to an existing Zarr store with NaN-filled slots."""
        store_path = self.get_store_path(product)
        info = self.get_store_info(product)
        if info is None:
            raise FileNotFoundError(
                f'Cannot append dates: store does not exist at {store_path}'
            )

        existing_dates = info['dates']
        existing_dates_set = set(existing_dates)
        parsed_dates = [pd.to_datetime(d) for d in new_dates]
        dates_to_add = [d for d in parsed_dates if d not in existing_dates_set]

        if not dates_to_add:
            logger.info(
                'All requested dates already exist in store %s', store_path
            )
            return (len(existing_dates), len(existing_dates))

        if (
            len(existing_dates) > 0
            and min(dates_to_add) <= existing_dates.max()
        ):
            _, indices = self.expand_date_range(product, dates_to_add)
            return (min(indices), max(indices) + 1)

        dates_to_add = sorted(dates_to_add)
        old_len = len(existing_dates)
        new_len = old_len + len(dates_to_add)

        chunk_spec: dict[str, Any] = _default_chunk_spec(
            product, num_basins=len(info['basins'])
        )
        nan_ds = self._build_nan_skeleton_ds(
            store_path=store_path,
            product=product,
            basin_coord=np.array(info['basins'], dtype=info['basin_dtype']),
            date_coord=[d.to_datetime64() for d in dates_to_add],
            chunk_spec=chunk_spec,
        )
        _safe_to_zarr(nan_ds, store_path, append_dim='date', consolidated=True)
        self._open_groups.pop(product, None)

        logger.info(
            'Expanded %s store dates from %d to %d days (+%d days)',
            product.value,
            old_len,
            new_len,
            len(dates_to_add),
        )
        return (old_len, new_len)

    def expand_date_range(
        self,
        product: Product,
        requested_dates: Sequence[pd.Timestamp | str | np.datetime64],
    ) -> tuple[pd.DatetimeIndex, list[int]]:
        """Expand the store's date axis to cover ``requested_dates``."""
        store_path = self.get_store_path(product)
        info = self.get_store_info(product)
        if info is None:
            raise FileNotFoundError(
                f'Cannot expand date range: store does not exist at '
                f'{store_path}'
            )

        existing_dates = pd.DatetimeIndex(info['dates'])
        req_dates = pd.DatetimeIndex(
            pd.to_datetime(requested_dates)
        ).sort_values()
        self._open_groups.pop(product, None)

        if req_dates.isin(existing_dates).all():
            return (
                existing_dates,
                [int(existing_dates.get_loc(d)) for d in req_dates],
            )

        union_dates = existing_dates.union(req_dates).sort_values()
        new_dates_to_add = [
            d for d in union_dates if d not in set(existing_dates)
        ]

        if len(existing_dates) == 0 or all(
            d > existing_dates.max() for d in new_dates_to_add
        ):
            self.append_dates(product, new_dates_to_add)
            self._open_groups.pop(product, None)
            updated_info = self.get_store_info(product)
            updated_dates = pd.DatetimeIndex(updated_info['dates'])
            return (
                updated_dates,
                [int(updated_dates.get_loc(d)) for d in req_dates],
            )

        max_existing = existing_dates.max()

        logger.info(
            'Reindexing %s store dates from [%s..%s] to [%s..%s]...',
            product.value,
            existing_dates.min().strftime('%Y-%m-%d'),
            max_existing.strftime('%Y-%m-%d'),
            union_dates.min().strftime('%Y-%m-%d'),
            union_dates.max().strftime('%Y-%m-%d'),
        )
        with xr.open_zarr(store_path) as existing_ds:
            ens_size = (
                int(existing_ds.sizes['ensemble_member'])
                if 'ensemble_member' in existing_ds.dims
                else None
            )
            chunk_spec = _default_chunk_spec(
                product,
                num_basins=len(info['basins']),
                ensemble_member=ens_size,
            )
            expanded_ds = existing_ds.reindex(
                date=union_dates.values, fill_value=np.nan
            ).chunk(chunk_spec)
            self._atomic_full_rewrite(expanded_ds, product, store_path)
        return (union_dates, [int(union_dates.get_loc(d)) for d in req_dates])

    def _rewrite_remote_basin_coord(
        self,
        store_path: str,
        coord_ds: xr.Dataset,
        suffix: str,
    ) -> None:
        """Replace remote ``basin`` coordinate with backup/rollback safety."""
        fs, fs_path = fsspec.core.url_to_fs(store_path)
        trimmed = fs_path.rstrip('/')
        parent, sep, store_name = trimmed.rpartition('/')
        basin_path = f'{trimmed}/basin'
        backup_path = (
            f'{parent}/.basin_bak_{store_name}_{suffix}'
            if sep
            else f'.basin_bak_{store_name}_{suffix}'
        )
        backed_up = False
        try:
            if fs.exists(basin_path):
                fs.copy(basin_path, backup_path, recursive=True)
                backed_up = True
                fs.rm(basin_path, recursive=True)
            _safe_to_zarr(coord_ds, store_path, mode='a', consolidated=True)
        except BaseException:
            if backed_up:
                try:
                    if fs.exists(backup_path):
                        if fs.exists(basin_path):
                            fs.rm(basin_path, recursive=True)
                        fs.copy(backup_path, basin_path, recursive=True)
                        fs.rm(backup_path, recursive=True)
                except Exception:
                    logger.warning(
                        'Failed to restore remote backup basin coordinate %s '
                        'during rollback.',
                        backup_path,
                        exc_info=True,
                    )
            raise
        if backed_up and fs.exists(backup_path):
            fs.rm(backup_path, recursive=True)

    def _rewrite_local_basin_coord(
        self,
        product: Product,
        store_path: str,
        coord_ds: xr.Dataset,
        suffix: str,
    ) -> None:
        """Replace local ``basin`` coordinate with backup/rollback safety."""
        tmp_coord_store = (
            Path(self.output_dir) / f'.tmp_coord_{product.value}_{suffix}'
        )
        _safe_to_zarr(coord_ds, tmp_coord_store, mode='w', consolidated=False)
        target_basin_dir = Path(store_path) / 'basin'
        backup_basin_dir = tmp_coord_store / 'basin_old'
        moved_old = False
        try:
            if target_basin_dir.exists():
                target_basin_dir.replace(backup_basin_dir)
                moved_old = True
            (tmp_coord_store / 'basin').replace(target_basin_dir)
        except BaseException:
            restore_failed = False
            if (
                moved_old
                and backup_basin_dir.exists()
                and not target_basin_dir.exists()
            ):
                try:
                    backup_basin_dir.replace(target_basin_dir)
                except OSError:
                    restore_failed = True
                    logger.warning(
                        'Failed to restore backup basin coordinate %s to %s '
                        'during rollback.',
                        backup_basin_dir,
                        target_basin_dir,
                        exc_info=True,
                    )
            if restore_failed or (
                backup_basin_dir.exists() and not target_basin_dir.exists()
            ):
                logger.warning(
                    'Preserving backup basin coordinate %s after failed '
                    'rollback.',
                    backup_basin_dir,
                )
            else:
                try:
                    remove_store_path(tmp_coord_store)
                except Exception:
                    logger.warning(
                        'Failed to clean up temporary basin coordinate store '
                        '%s during rollback.',
                        tmp_coord_store,
                        exc_info=True,
                    )
            raise
        remove_store_path(tmp_coord_store)
        self.consolidate_metadata(product)

    def _ensure_basin_coord_dtype(
        self,
        product: Product,
        extra_basins: Sequence[str],
    ) -> np.dtype[Any]:
        """Widen the store's Unicode ``basin`` dtype if needed."""
        store_path = self.get_store_path(product)
        info = self.get_store_info(product)
        if info is None:
            max_len = max([*(len(str(b)) for b in extra_basins), 1])
            return np.dtype(f'<U{max_len}')

        existing_basins = [str(b) for b in info['basins']]
        existing_dtype = np.dtype(info['basin_dtype'])
        existing_max_len = (
            existing_dtype.itemsize // 4 if existing_dtype.kind == 'U' else 0
        )
        max_len = max(
            [
                existing_max_len,
                *(len(b) for b in existing_basins),
                *(len(str(b)) for b in extra_basins),
                1,
            ]
        )
        target_dtype = np.dtype(f'<U{max_len}')
        if existing_dtype == target_dtype:
            return target_dtype

        coord_ds = xr.Dataset(
            coords={'basin': np.array(existing_basins, dtype=target_dtype)}
        )
        suffix = unique_temp_suffix()
        if is_remote_target(store_path):
            self._rewrite_remote_basin_coord(store_path, coord_ds, suffix)
        else:
            self._rewrite_local_basin_coord(
                product, store_path, coord_ds, suffix
            )
        self._open_groups.pop(product, None)
        return target_dtype

    def _append_empty_basins(
        self,
        product: Product,
        new_basins: Sequence[str],
    ) -> None:
        """Append ``new_basins`` filled with NaN across existing store dates."""
        if not new_basins:
            return
        store_path = self.get_store_path(product)
        info = self.get_store_info(product)
        if info is None:
            raise FileNotFoundError(
                f'Cannot append empty basins: store does not exist at '
                f'{store_path}'
            )
        existing_basins_set = set(info['basins'])
        basins_to_add = [
            str(b) for b in new_basins if str(b) not in existing_basins_set
        ]
        if not basins_to_add:
            return

        target_dtype = self._ensure_basin_coord_dtype(product, basins_to_add)
        existing_dates = pd.DatetimeIndex(info['dates'])
        chunk_spec = _default_chunk_spec(product)
        nan_ds = self._build_nan_skeleton_ds(
            store_path=store_path,
            product=product,
            basin_coord=np.array(basins_to_add, dtype=target_dtype),
            date_coord=existing_dates.values,
            chunk_spec=chunk_spec,
        )
        _safe_to_zarr(nan_ds, store_path, append_dim='basin', consolidated=True)
        self._open_groups.pop(product, None)
        self.consolidate_metadata(product)

    def append_basins(
        self,
        product: Product,
        new_ds: xr.Dataset,
    ) -> str:
        """Append new basins to an existing Zarr store across existing dates."""
        store_path = self.get_store_path(product)
        info = self.get_store_info(product)
        if info is None:
            raise FileNotFoundError(
                f'Cannot append basins: store does not exist at {store_path}'
            )

        ds_to_write = self._prepare_dataset_for_write(new_ds, product)
        with xr.open_zarr(store_path) as existing_ds:
            _validate_variable_consistency(
                existing_ds.data_vars, ds_to_write.data_vars, store_path
            )

        existing_dates = info['dates']
        incoming_dates = pd.to_datetime(ds_to_write['date'].to_numpy())
        if len(existing_dates) != len(incoming_dates) or not np.array_equal(
            existing_dates.to_numpy(), incoming_dates.to_numpy()
        ):
            raise ValueError(
                f'Cannot append basins to {store_path}: dates mismatch. '
                f'Store has {len(existing_dates)} dates '
                f'[{existing_dates[0].strftime("%Y-%m-%d")}..'
                f'{existing_dates[-1].strftime("%Y-%m-%d")}], '
                f'but incoming dataset has {len(incoming_dates)} dates '
                f'[{incoming_dates[0].strftime("%Y-%m-%d")}..'
                f'{incoming_dates[-1].strftime("%Y-%m-%d")}]. '
                'New basins must be extracted across the exact existing store '
                'date range.'
            )

        existing_basins_set = set(info['basins'])
        incoming_basins = [str(b) for b in ds_to_write['basin'].to_numpy()]
        new_basins = [
            b for b in incoming_basins if b not in existing_basins_set
        ]
        if not new_basins:
            logger.info(
                'All incoming basins already exist in store %s', store_path
            )
            return store_path

        target_dtype = self._ensure_basin_coord_dtype(product, new_basins)
        new_slice = ds_to_write.sel(basin=new_basins).assign_coords(
            basin=np.array(new_basins, dtype=target_dtype)
        )
        chunk_spec = _default_chunk_spec(
            product,
            ensemble_member=(
                -1 if 'ensemble_member' in new_slice.dims else None
            ),
        )
        new_slice = new_slice.chunk(chunk_spec)

        _safe_to_zarr(
            new_slice, store_path, append_dim='basin', consolidated=True
        )
        self._open_groups.pop(product, None)
        self.consolidate_metadata(product)
        logger.info(
            'Appended %d new basins to %s store (total: %d basins)',
            len(new_basins),
            product.value,
            len(existing_basins_set) + len(new_basins),
        )
        return store_path

    @staticmethod
    def _merge_variable_date_slice(  # noqa: PLR0913 - slice merge parameters
        z_var: zarr.Array,
        vals: np.ndarray,
        local_idx: int,
        store_idx: int,
        *,
        effective_preserve: bool,
        all_basins_in_incoming: bool,
        in_incoming_mask: np.ndarray,
        old_missing: np.ndarray | None = None,
        new_missing: np.ndarray | None = None,
        updated_masks: dict[int, np.ndarray] | None = None,
        reduce_mask_member_axis: bool = False,
    ) -> None:
        """Merge a single 2D/3D/4D date slice into ``z_var`` along axis 1."""
        local_key, store_key = _date_slice_keys(vals.ndim, local_idx, store_idx)
        new_slice_arr = vals[local_key]
        if effective_preserve:
            old_slice_arr = np.asarray(z_var[store_key], dtype=np.float32)
            if old_missing is not None and new_missing is not None:
                use_new = ~np.isnan(new_slice_arr) & (
                    np.isnan(old_slice_arr)
                    | np.isnan(old_missing)
                    | (new_missing < old_missing - _MISSING_IMPROVEMENT_EPS)
                )
            else:
                use_new = ~np.isnan(new_slice_arr) & np.isnan(old_slice_arr)
            new_slice_arr = np.where(use_new, new_slice_arr, old_slice_arr)
            if updated_masks is not None:
                mask_update = (
                    use_new.any(axis=1)
                    if reduce_mask_member_axis and use_new.ndim == _NDIM_3D
                    else use_new
                )
                updated_masks[local_idx] = (
                    updated_masks[local_idx] | mask_update
                    if local_idx in updated_masks
                    else mask_update
                )
        elif not all_basins_in_incoming:
            old_slice_arr = np.asarray(z_var[store_key], dtype=np.float32)
            mask_nd = _broadcast_basin_mask(
                in_incoming_mask, new_slice_arr.ndim
            )
            new_slice_arr = np.where(mask_nd, new_slice_arr, old_slice_arr)

        z_var[store_key] = new_slice_arr

    @staticmethod
    def _merge_missing_date_slice(  # noqa: PLR0913 - slice merge parameters
        z_var: zarr.Array,
        vals: np.ndarray,
        local_idx: int,
        store_idx: int,
        *,
        effective_preserve: bool,
        all_basins_in_incoming: bool,
        in_incoming_mask: np.ndarray,
        old_missing_cache: dict[int, np.ndarray],
        updated_masks: dict[int, np.ndarray],
    ) -> None:
        """Merge a single missing-fraction date slice into ``z_var``."""
        local_key, store_key = _date_slice_keys(vals.ndim, local_idx, store_idx)
        new_m = vals[local_key]
        mask_nd = _broadcast_basin_mask(in_incoming_mask, new_m.ndim)
        if effective_preserve:
            old_m = old_missing_cache[store_idx]
            use_new = updated_masks.get(local_idx, np.isnan(old_m))
            new_m = np.where(
                (use_new | np.isnan(old_m)) & mask_nd, new_m, old_m
            )
        elif not all_basins_in_incoming:
            old_m = np.asarray(z_var[store_key], dtype=np.float32)
            new_m = np.where(mask_nd, new_m, old_m)

        z_var[store_key] = new_m

    def _atomic_full_rewrite(
        self,
        ds_chunked: xr.Dataset,
        product: Product,
        store_path: str,
    ) -> str:
        """Stage a full rewrite in a temp directory and swap atomically."""
        tmp_swap_dir = join_store_path(
            self.output_dir,
            f'.tmp_swap_{product.value}_{unique_temp_suffix()}',
        )
        tmp_swap_path = MultiMetZarrWriter(tmp_swap_dir).get_store_path(product)
        try:
            _safe_to_zarr(
                _strip_chunk_encoding(ds_chunked),
                tmp_swap_path,
                mode='w',
                consolidated=True,
            )
        except Exception:
            try:
                remove_store_path(tmp_swap_dir)
            except Exception:
                logger.warning(
                    'Failed to clean up temporary swap directory %s during '
                    'rollback.',
                    tmp_swap_dir,
                    exc_info=True,
                )
            raise
        _swap_store_directory(
            tmp_swap_path, store_path, tmp_parent_dir=tmp_swap_dir
        )
        self._open_groups.pop(product, None)
        self.consolidate_metadata(product)
        return store_path

    @staticmethod
    def _resolve_missing_pair(
        *,
        is_4d: bool,
        local_idx: int,
        store_idx: int,
        missing_vars: tuple[str | None, str | None],
        missing_caches: Mapping[
            str, tuple[dict[int, np.ndarray], dict[int, np.ndarray]]
        ],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Resolve ``(old_missing, new_missing)`` arrays for one date slice."""
        missing_var, ens_missing_var = missing_vars
        if is_4d and ens_missing_var in missing_caches:
            old_c, new_c = missing_caches[ens_missing_var]
            return old_c[store_idx], new_c[local_idx]
        if is_4d and missing_var in missing_caches:
            old_c, new_c = missing_caches[missing_var]
            return (
                old_c[store_idx][:, np.newaxis, :],
                new_c[local_idx][:, np.newaxis, :],
            )
        if missing_var in missing_caches:
            old_c, new_c = missing_caches[missing_var]
            return old_c[store_idx], new_c[local_idx]
        return None, None

    def _merge_aligned_dataset(  # noqa: PLR0913 - explicit merge context
        self,
        ds_aligned: xr.Dataset,
        product: Product,
        store_path: str,
        indices: Sequence[int],
        *,
        effective_preserve: bool,
        all_basins_in_incoming: bool,
        in_incoming_mask: np.ndarray,
    ) -> None:
        """Merge an aligned dataset into a Zarr store across ``indices``."""
        z_root = zarr.open_group(store_path, mode='r+')
        missing_var = MISSING_FRACTION_VAR.get(product)
        ens_missing_var = ENSEMBLE_MISSING_FRACTION_VAR.get(product)

        missing_caches: dict[
            str, tuple[dict[int, np.ndarray], dict[int, np.ndarray]]
        ] = {}
        updated_masks_by_var: dict[str, dict[int, np.ndarray]] = {}
        for m_var in (missing_var, ens_missing_var):
            if m_var and m_var in ds_aligned.data_vars and m_var in z_root:
                updated_masks_by_var[m_var] = {}
                if effective_preserve:
                    missing_caches[m_var] = _load_missing_slice_caches(
                        z_root[m_var],
                        ds_aligned[m_var].to_numpy().astype(np.float32),
                        indices,
                    )

        for var in ds_aligned.data_vars:
            if var in (missing_var, ens_missing_var) or var not in z_root:
                continue
            vals = ds_aligned[var].to_numpy().astype(np.float32)
            z_var = z_root[var]
            is_4d = vals.ndim == _NDIM_4D
            target_m_var = (
                ens_missing_var
                if is_4d and ens_missing_var in updated_masks_by_var
                else missing_var
            )
            masks_dict = (
                updated_masks_by_var.get(target_m_var)
                if target_m_var is not None
                else None
            )
            reduce_member_axis = (
                is_4d
                and target_m_var is not None
                and target_m_var == missing_var
            )
            for local_idx, store_idx in enumerate(indices):
                old_m, new_m = (
                    self._resolve_missing_pair(
                        is_4d=is_4d,
                        local_idx=local_idx,
                        store_idx=store_idx,
                        missing_vars=(missing_var, ens_missing_var),
                        missing_caches=missing_caches,
                    )
                    if effective_preserve
                    else (None, None)
                )
                self._merge_variable_date_slice(
                    z_var,
                    vals,
                    local_idx,
                    store_idx,
                    effective_preserve=effective_preserve,
                    all_basins_in_incoming=all_basins_in_incoming,
                    in_incoming_mask=in_incoming_mask,
                    old_missing=old_m,
                    new_missing=new_m,
                    updated_masks=masks_dict,
                    reduce_mask_member_axis=reduce_member_axis,
                )

        for m_var, masks_dict in updated_masks_by_var.items():
            vals_m = ds_aligned[m_var].to_numpy().astype(np.float32)
            z_m = z_root[m_var]
            old_m_cache = (
                missing_caches[m_var][0] if m_var in missing_caches else {}
            )
            for local_idx, store_idx in enumerate(indices):
                self._merge_missing_date_slice(
                    z_m,
                    vals_m,
                    local_idx,
                    store_idx,
                    effective_preserve=effective_preserve,
                    all_basins_in_incoming=all_basins_in_incoming,
                    in_incoming_mask=in_incoming_mask,
                    old_missing_cache=old_m_cache,
                    updated_masks=masks_dict,
                )

    def _try_fast_append_or_overwrite(  # noqa: PLR0913 - fast-path dispatch
        self,
        ds_to_write: xr.Dataset,
        product: Product,
        store_path: str,
        chunk_spec: dict[str, int],
        *,
        existing_basins_list: list[str],
        existing_basin_dtype: np.dtype[Any],
        existing_dates_idx: pd.DatetimeIndex,
        incoming_basins_set: set[str],
        incoming_dates: list[pd.Timestamp],
        overwrite_existing_basins: bool,
    ) -> str | None:
        """Execute a fast-path date/basin append if applicable, else None."""
        existing_basins_set = set(existing_basins_list)
        existing_dates_set = set(existing_dates_idx)
        new_dates = [d for d in incoming_dates if d not in existing_dates_set]
        has_new_basins = bool(incoming_basins_set - existing_basins_set)

        if not new_dates and not incoming_dates and not has_new_basins:
            return store_path

        # Fast-path 1: Same basins, pure postpending along date dimension.
        if (
            incoming_basins_set == existing_basins_set
            and not overwrite_existing_basins
            and new_dates
            and existing_dates_set
            and min(new_dates) > max(existing_dates_set)
            and len(new_dates) == len(incoming_dates)
        ):
            new_slice = ds_to_write.sel(
                basin=existing_basins_list,
                date=[d.to_datetime64() for d in new_dates],
            ).assign_coords(
                basin=np.array(existing_basins_list, dtype=existing_basin_dtype)
            )
            _safe_to_zarr(
                new_slice.chunk(chunk_spec),
                store_path,
                append_dim='date',
                consolidated=True,
            )
            self._open_groups.pop(product, None)
            self.consolidate_metadata(product)
            return store_path

        # Fast-path 2: Pure new basins across identical existing dates.
        if (
            has_new_basins
            and incoming_basins_set.isdisjoint(existing_basins_set)
            and not overwrite_existing_basins
            and len(existing_dates_idx) == len(incoming_dates)
            and np.array_equal(
                existing_dates_idx.to_numpy(),
                pd.DatetimeIndex(incoming_dates).to_numpy(),
            )
        ):
            return self.append_basins(product, ds_to_write)

        return None

    def write_or_append(  # noqa: PLR0913 - public Zarr write/append API
        self,
        ds: xr.Dataset,
        product: Product,
        overwrite_existing_basins: bool = False,  # noqa: FBT001, FBT002
        preserve_existing_valid: bool = False,  # noqa: FBT001, FBT002
        allow_2d_expansion: bool = False,  # noqa: FBT001, FBT002
        *,
        overwrite: bool = False,
    ) -> str:
        """Write or append ``ds`` into ``product``'s Zarr store."""
        ds_to_write = self._prepare_dataset_for_write(ds, product)
        store_path = self.get_store_path(product)
        chunk_spec = _default_chunk_spec(
            product,
            ensemble_member=(
                -1 if 'ensemble_member' in ds_to_write.dims else None
            ),
        )

        if not check_zarr_store_exists(store_path):
            remove_store_path(store_path)
            if not is_remote_target(store_path):
                Path(store_path).parent.mkdir(parents=True, exist_ok=True)
            _safe_to_zarr(
                ds_to_write.chunk(chunk_spec),
                store_path,
                mode='w',
                consolidated=True,
            )
            return store_path

        if overwrite:
            return self._atomic_full_rewrite(
                ds_to_write.chunk(chunk_spec), product, store_path
            )

        repair_zarr_basin_dimension_mismatch(store_path)
        with xr.open_zarr(store_path) as existing_ds:
            existing_vars = list(existing_ds.data_vars)
            existing_basins_list = [
                str(b) for b in existing_ds['basin'].to_numpy()
            ]
            existing_basin_dtype = existing_ds['basin'].dtype
            existing_dates_idx = pd.DatetimeIndex(
                pd.to_datetime(existing_ds['date'].to_numpy())
            )

        incoming_basins = [str(b) for b in ds_to_write['basin'].to_numpy()]
        incoming_basins_set = set(incoming_basins)
        existing_basins_set = set(existing_basins_list)
        existing_dates_set = set(existing_dates_idx)
        incoming_dates = [
            pd.to_datetime(d) for d in ds_to_write['date'].to_numpy()
        ]
        incoming_dates_set = set(incoming_dates)

        # Full rewrite when empty or when overwrite covers all basins & dates.
        if not existing_basins_list or (
            overwrite_existing_basins
            and incoming_basins_set >= existing_basins_set
            and incoming_dates_set >= existing_dates_set
        ):
            return self._atomic_full_rewrite(
                ds_to_write.chunk(chunk_spec), product, store_path
            )

        _validate_variable_consistency(
            existing_vars, ds_to_write.data_vars, store_path
        )

        has_new_basins = bool(incoming_basins_set - existing_basins_set)
        has_new_dates = bool(incoming_dates_set - existing_dates_set)
        if has_new_basins and has_new_dates and not allow_2d_expansion:
            raise ValueError(
                'Cannot add both new basins and new dates to an existing Zarr '
                'store simultaneously. Please either append dates for existing '
                'basins, or append new basins across existing dates.'
            )

        fast_result = self._try_fast_append_or_overwrite(
            ds_to_write,
            product,
            store_path,
            chunk_spec,
            existing_basins_list=existing_basins_list,
            existing_basin_dtype=existing_basin_dtype,
            existing_dates_idx=existing_dates_idx,
            incoming_basins_set=incoming_basins_set,
            incoming_dates=incoming_dates,
            overwrite_existing_basins=overwrite_existing_basins,
        )
        if fast_result is not None:
            return fast_result

        # General merge path: new basins, prepended/overlapping dates, subsets.
        new_basins_to_add = [
            b for b in incoming_basins if b not in existing_basins_set
        ]
        if new_basins_to_add:
            self._append_empty_basins(product, new_basins_to_add)

        _, indices = self.expand_date_range(product, incoming_dates)
        self._open_groups.pop(product, None)
        updated_info = self.get_store_info(product)
        store_basins_list = (
            list(updated_info['basins'])
            if updated_info is not None
            else existing_basins_list + new_basins_to_add
        )
        all_basins_in_incoming = set(store_basins_list) == incoming_basins_set
        ds_aligned = (
            ds_to_write.sel(basin=store_basins_list)
            if all_basins_in_incoming
            else ds_to_write.reindex(basin=store_basins_list, fill_value=np.nan)
        )
        self._merge_aligned_dataset(
            ds_aligned,
            product,
            store_path,
            indices,
            effective_preserve=bool(
                preserve_existing_valid and not overwrite_existing_basins
            ),
            all_basins_in_incoming=all_basins_in_incoming,
            in_incoming_mask=np.array(
                [b in incoming_basins_set for b in store_basins_list],
                dtype=bool,
            ),
        )
        self.consolidate_metadata(product)
        return store_path
