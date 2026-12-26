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

"""Local serial execution runner for MultiMet meteorological forcing extraction.

Enables extraction of MultiMet meteorological products (CPC, IMERG, HRES,
ERA5-Land, and dynamical.org feeds) over arbitrary catchment geometries and
time intervals in a local serial workflow without distributed dependencies.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openhydronet.multimet.timeseries_extractors._common import (
    DEFAULT_PUBLIC_PRODUCTS,
    BasinInput,
    add_common_extraction_args,
    load_or_build_cached_weights,
    normalize_source_mode,
    run_extraction_cli,
    validate_date_bounds,
)
from openhydronet.multimet.timeseries_extractors.config import (
    DYNAMICAL_PRODUCTS,
    ENSEMBLE_MEMBER_COUNTS,
    Product,
)
from openhydronet.multimet.timeseries_extractors.cpc import CPCExtractor
from openhydronet.multimet.timeseries_extractors.dynamical import (
    AIFSEnsExtractor,
    AIFSExtractor,
    DynamicalIMERGExtractor,
    GEFSExtractor,
    GFSExtractor,
    IFSEnsExtractor,
)
from openhydronet.multimet.timeseries_extractors.era5_land import (
    ERA5LandExtractor,
)
from openhydronet.multimet.timeseries_extractors.gridded_archive import (
    precheck_archive_source,
)
from openhydronet.multimet.timeseries_extractors.hres import HRESExtractor
from openhydronet.multimet.timeseries_extractors.imerg import IMERGExtractor
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
)
from openhydronet.multimet.utils.gcs import configure_gcp_project
from openhydronet.multimet.utils.geometry import load_basin_geometries
from openhydronet.multimet.utils.storage import is_remote_target

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import geopandas as gpd
    import pandas as pd

    from openhydronet.multimet.timeseries_extractors.base import BaseExtractor

logger = logging.getLogger(__name__)

PRODUCT_MAP: dict[str, tuple[Product, type[BaseExtractor]]] = {
    'CPC': (Product.CPC, CPCExtractor),
    'ERA5_LAND': (Product.ERA5_LAND, ERA5LandExtractor),
    'IMERG': (Product.IMERG, IMERGExtractor),
    'HRES': (Product.HRES, HRESExtractor),
    'AIFS': (Product.AIFS, AIFSExtractor),
    'AIFS_ENS': (Product.AIFS_ENS, AIFSEnsExtractor),
    'GFS': (Product.GFS, GFSExtractor),
    'GEFS': (Product.GEFS, GEFSExtractor),
    'IFS_ENS': (Product.IFS_ENS, IFSEnsExtractor),
    'DYNAMICAL_IMERG': (Product.DYNAMICAL_IMERG, DynamicalIMERGExtractor),
}


def normalize_product_list(
    products: Sequence[str | Product] | None,
) -> list[str]:
    """Normalize and validate requested product names upfront."""
    if products is None:
        return list(DEFAULT_PUBLIC_PRODUCTS)
    target_prods = [
        p.value if isinstance(p, Product) else str(p).strip().upper()
        for p in products
    ]
    if not target_prods:
        raise ValueError('At least one product must be specified.')
    invalid = [p for p in target_prods if p not in PRODUCT_MAP]
    if invalid:
        raise ValueError(
            f'Unsupported product(s): {invalid}. Supported products: '
            f'{list(PRODUCT_MAP.keys())}'
        )
    return target_prods


def resolve_product_source_and_uri(
    prod_name: str,
    source: str,
    *,
    archive_stores: Mapping[str, str],
    data_dirs: Mapping[str, str],
) -> tuple[str, str | None]:
    """Validate and resolve ``(resolved_source, data_uri)`` for a product."""
    prod_enum, _ = PRODUCT_MAP[prod_name]
    archive_uri = archive_stores.get(prod_name)
    data_uri = archive_uri or data_dirs.get(prod_name)
    effective_source = 'archive' if prod_name in archive_stores else source
    resolved = normalize_source_mode(
        prod_enum,
        effective_source,
        archive_store=archive_uri,
        data_dir=data_dirs.get(prod_name),
    )
    if prod_name in DYNAMICAL_PRODUCTS and resolved == 'archive':
        raise ValueError(
            f'Product {prod_name} reads from the dynamical.org Icechunk '
            "catalog and does not support source='archive'."
        )
    if resolved == 'archive' and not data_uri:
        raise ValueError(
            f'Product {prod_name} in archive mode requires an explicit store '
            f'URI via archive_stores[{prod_name!r}] or --archive-store '
            f'{prod_name}=<URI>.'
        )
    return resolved, data_uri


def configure_gcs_if_needed(  # noqa: PLR0913 - explicit path collection
    output_dir: str | os.PathLike[str],
    basins: BasinInput,
    *,
    weights_cache: str | None,
    archive_stores: Mapping[str, str],
    data_dirs: Mapping[str, str],
    gcp_project: str | None,
) -> str | None:
    """Configure GCP project whenever any input/output URI targets GCS."""
    all_paths = [os.fspath(output_dir)]
    if isinstance(basins, (str, os.PathLike)):
        all_paths.append(os.fspath(basins))
    elif isinstance(basins, (list, tuple, set)):
        all_paths.extend(str(x) for x in basins)
    if weights_cache:
        all_paths.append(str(weights_cache))
    all_paths.extend(archive_stores.values())
    all_paths.extend(data_dirs.values())

    if any(p.startswith(('gs://', 'gcs://')) for p in all_paths) or gcp_project:
        resolved_project = configure_gcp_project(gcp_project)
        if resolved_project:
            logger.info(
                'Configured Google Cloud project for GCS operations: %s',
                resolved_project,
            )
        return resolved_project
    return gcp_project


def _build_serial_extractor(  # noqa: PLR0913 - explicit extractor options
    prod_name: str,
    resolved_source: str,
    data_uri: str | None,
    *,
    earthdata_username: str | None,
    earthdata_password: str | None,
    earthdata_token: str | None,
    netrc_path: str | None,
    include_ensemble_members: bool,
) -> BaseExtractor:
    """Instantiate the configured extractor for ``prod_name``."""
    prod_enum, extractor_cls = PRODUCT_MAP[prod_name]
    if prod_name == 'IMERG':
        return IMERGExtractor(
            data_dir=data_uri,
            source=resolved_source,
            username=earthdata_username,
            password=earthdata_password,
            token=earthdata_token,
            netrc_path=netrc_path,
        )
    if prod_name in DYNAMICAL_PRODUCTS:
        dyn_kwargs: dict[str, Any] = {
            'data_dir': data_uri,
            'source': resolved_source,
        }
        if prod_enum in ENSEMBLE_MEMBER_COUNTS:
            dyn_kwargs['include_ensemble_members'] = include_ensemble_members
        return extractor_cls(**dyn_kwargs)
    return extractor_cls(data_dir=data_uri, source=resolved_source)


@dataclasses.dataclass(frozen=True)
class PreparedMultimetRun:
    """Validated inputs and per-product plan shared by serial & Dask runners."""

    start_dt: pd.Timestamp
    end_dt: pd.Timestamp
    target_prods: list[str]
    norm_archive_stores: dict[str, str]
    norm_data_dirs: dict[str, str]
    gcp_project: str | None
    basins_gdf: gpd.GeoDataFrame
    writer: MultiMetZarrWriter
    resolved_plan: list[tuple[str, Product, str, str | None]]


def prepare_multimet_run(  # noqa: PLR0913 - shared upfront run validator
    basins: BasinInput,
    output_dir: str | os.PathLike[str],
    products: Sequence[str | Product] | None,
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    *,
    caller_name: str,
    source: str,
    archive_stores: Mapping[str, str] | None,
    data_dirs: Mapping[str, str] | None,
    id_column: str | None,
    overwrite: bool,
    append: bool,
    weights_cache: str | None,
    gcp_project: str | None,
) -> PreparedMultimetRun:
    """Validate dates, products, sources, basins, and append preconditions."""
    start_dt, end_dt = validate_date_bounds(
        start_date, end_date, caller_name=caller_name
    )
    if overwrite and append:
        raise ValueError('Cannot specify both overwrite=True and append=True.')

    target_prods = normalize_product_list(products)
    norm_archive_stores = {
        (k.value if isinstance(k, Product) else str(k).strip().upper()): str(v)
        for k, v in (archive_stores or {}).items()
    }
    norm_data_dirs = {
        (k.value if isinstance(k, Product) else str(k).strip().upper()): str(v)
        for k, v in (data_dirs or {}).items()
    }
    resolved_project = configure_gcs_if_needed(
        output_dir,
        basins,
        weights_cache=weights_cache,
        archive_stores=norm_archive_stores,
        data_dirs=norm_data_dirs,
        gcp_project=gcp_project,
    )
    basins_gdf = load_basin_geometries(basins, id_column=id_column)
    writer = MultiMetZarrWriter(output_dir)

    resolved_plan: list[tuple[str, Product, str, str | None]] = []
    for prod_name in target_prods:
        prod_enum, _ = PRODUCT_MAP[prod_name]
        resolved_source, data_uri = resolve_product_source_and_uri(
            prod_name,
            source,
            archive_stores=norm_archive_stores,
            data_dirs=norm_data_dirs,
        )
        if append and not writer.store_exists(prod_enum):
            raise FileNotFoundError(
                f'Cannot append to {prod_name} store: store does not exist at '
                f'{writer.get_store_path(prod_enum)}'
            )
        resolved_plan.append((prod_name, prod_enum, resolved_source, data_uri))

    return PreparedMultimetRun(
        start_dt=start_dt,
        end_dt=end_dt,
        target_prods=target_prods,
        norm_archive_stores=norm_archive_stores,
        norm_data_dirs=norm_data_dirs,
        gcp_project=resolved_project,
        basins_gdf=basins_gdf,
        writer=writer,
        resolved_plan=resolved_plan,
    )


def extract_multimet_serial(  # noqa: PLR0913, PLR0917 - public extraction API
    basins: BasinInput,
    output_dir: str | os.PathLike[str],
    products: Sequence[str | Product] | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    source: str = 'public',
    archive_stores: Mapping[str, str] | None = None,
    data_dirs: Mapping[str, str] | None = None,
    id_column: str | None = None,
    *,
    overwrite: bool = False,
    append: bool = False,
    weights_cache: str | None = None,
    earthdata_username: str | None = None,
    earthdata_password: str | None = None,
    earthdata_token: str | None = None,
    netrc_path: str | None = None,
    gcp_project: str | None = None,
    include_ensemble_members: bool = False,
) -> dict[str, str]:
    """Run local serial extraction for requested meteorological products.

    Validates all products, source modes, dates, and store preconditions
    upfront before downloading any upstream data.
    """
    plan = prepare_multimet_run(
        basins,
        output_dir,
        products,
        start_date,
        end_date,
        caller_name='extract_multimet_serial',
        source=source,
        archive_stores=archive_stores,
        data_dirs=data_dirs,
        id_column=id_column,
        overwrite=overwrite,
        append=append,
        weights_cache=weights_cache,
        gcp_project=gcp_project,
    )

    if not is_remote_target(os.fspath(output_dir)):
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    output_stores: dict[str, str] = {}
    start_str = plan.start_dt.strftime('%Y-%m-%d')
    end_str = plan.end_dt.strftime('%Y-%m-%d')

    for prod_name, prod_enum, resolved_source, data_uri in plan.resolved_plan:
        logger.info(
            'Starting extraction for %s [%s to %s] (source=%s)...',
            prod_name,
            start_str,
            end_str,
            resolved_source,
        )
        with _build_serial_extractor(
            prod_name,
            resolved_source,
            data_uri,
            earthdata_username=earthdata_username,
            earthdata_password=earthdata_password,
            earthdata_token=earthdata_token,
            netrc_path=netrc_path,
            include_ensemble_members=include_ensemble_members,
        ) as extractor:
            if (
                weights_cache is not None
                and resolved_source == 'archive'
                and data_uri
                and (
                    getattr(extractor, 'lats', None) is None
                    or getattr(extractor, 'lons', None) is None
                )
            ):
                archive_coords = precheck_archive_source(
                    prod_enum, str(data_uri)
                )
                if archive_coords is not None:
                    extractor.lats, extractor.lons = archive_coords  # type: ignore[attr-defined]
            weights_matrix = load_or_build_cached_weights(
                weights_cache,
                prod_name,
                plan.basins_gdf,
                extractor,
                use_bounding_box=True,
                num_workers=1,
                build_if_missing=weights_cache is not None,
            )
            ds = extractor.extract_for_basins(
                plan.basins_gdf,
                start_date=plan.start_dt,
                end_date=plan.end_dt,
                weights_matrix=weights_matrix,
            )

        store_path = plan.writer.write_or_append(
            ds,
            prod_enum,
            overwrite=overwrite,
            overwrite_existing_basins=overwrite,
            preserve_existing_valid=not overwrite,
        )
        plan.writer.consolidate_metadata(prod_enum)
        output_stores[prod_name] = store_path
        logger.info('Successfully extracted %s to %s', prod_name, store_path)

    return output_stores


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``extract-multimet``."""
    parser = argparse.ArgumentParser(
        prog='extract-multimet',
        description='MultiMet Serial Meteorological Forcing Extractor',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_extraction_args(parser, include_dask=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``extract-multimet``."""
    return run_extraction_cli(
        _build_parser(),
        argv,
        lambda args, prods, archive_stores, data_dirs: extract_multimet_serial(
            basins=args.basins_path,
            output_dir=args.output_dir,
            products=prods,
            start_date=args.start_date,
            end_date=args.end_date,
            source=args.source,
            archive_stores=archive_stores,
            data_dirs=data_dirs,
            id_column=args.id_column,
            overwrite=args.overwrite,
            append=args.append,
            weights_cache=args.weights_cache,
            earthdata_username=args.earthdata_username,
            netrc_path=args.netrc_path,
            gcp_project=args.gcp_project,
            include_ensemble_members=args.include_ensemble_members,
        ),
        start_label='serial extraction',
    )


if __name__ == '__main__':
    raise SystemExit(main())
