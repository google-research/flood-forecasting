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
import logging
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openhydronet.multimet.timeseries_extractors._common import (
    DEFAULT_BBOX_BUFFER_DEGREES,
    DEFAULT_PUBLIC_PRODUCTS,
    add_common_extraction_args,
    normalize_source_mode,
    normalize_utc_date,
    parse_product_uri_pairs,
    weights_match_extractor,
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
from openhydronet.multimet.timeseries_extractors.hres import HRESExtractor
from openhydronet.multimet.timeseries_extractors.imerg import IMERGExtractor
from openhydronet.multimet.timeseries_extractors.zarr_writer import (
    MultiMetZarrWriter,
)
from openhydronet.multimet.utils.gcs import configure_gcp_project
from openhydronet.multimet.utils.geometry import load_basin_geometries
from openhydronet.multimet.utils.spatial import slice_coordinates_by_bounds
from openhydronet.multimet.utils.storage import is_remote_target
from openhydronet.multimet.utils.zonal import ZonalWeightMatrix

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import geopandas as gpd
    import pandas as pd

    from openhydronet.multimet.timeseries_extractors.base import BaseExtractor

type BasinInput = (
    str | os.PathLike[str] | gpd.GeoDataFrame | dict[str, Any] | Sequence[Any]
)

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


def validate_date_bounds(
    start_date: str | pd.Timestamp | None,
    end_date: str | pd.Timestamp | None,
    *,
    caller_name: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Validate and normalize required ``start_date`` and ``end_date``."""
    if start_date is None or end_date is None:
        raise ValueError(
            f'{caller_name} requires both start_date and end_date to be '
            'explicitly provided; default placeholder dates are not permitted.'
        )
    start_dt = normalize_utc_date(start_date)
    end_dt = normalize_utc_date(end_date)
    if end_dt < start_dt:
        raise ValueError(
            f'end_date ({end_dt.strftime("%Y-%m-%d")}) cannot be before '
            f'start_date ({start_dt.strftime("%Y-%m-%d")}).'
        )
    return start_dt, end_dt


def parse_cli_data_dirs(
    raw_data_dir: str | None,
    products: Sequence[str],
) -> dict[str, str]:
    """Parse ``--data-dir`` supporting ``PRODUCT=PATH`` pairs or single path."""
    if not raw_data_dir or not raw_data_dir.strip():
        return {}
    cleaned = raw_data_dir.strip()
    if '=' in cleaned:
        parts = [p.strip() for p in cleaned.split(',') if p.strip()]
        return parse_product_uri_pairs(parts, flag_name='--data-dir')
    if len(products) == 1:
        return {products[0].strip().upper(): cleaned}
    raise ValueError(
        'When extracting multiple products, pass --data-dir as PRODUCT=PATH '
        '(comma-separated for multiple products), e.g. '
        '--data-dir CPC=/path/to/cpc.'
    )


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


def _load_or_build_serial_weights(
    weights_cache: str | None,
    prod_name: str,
    basins_gdf: gpd.GeoDataFrame,
    extractor: BaseExtractor,
) -> ZonalWeightMatrix | None:
    """Load, validate, or build and persist cached zonal weights."""
    if weights_cache is None:
        return None
    cache_path = Path(weights_cache)
    prod_weights_path = (
        cache_path / f'weights_{prod_name.lower()}.npz'
        if cache_path.is_dir()
        else cache_path
    )
    ext_lats = getattr(extractor, 'lats', None)
    ext_lons = getattr(extractor, 'lons', None)

    if prod_weights_path.exists():
        candidate = ZonalWeightMatrix.load(str(prod_weights_path))
        if ext_lats is None or ext_lons is None:
            if [str(b) for b in candidate.basin_ids] == [
                str(b) for b in basins_gdf.index
            ]:
                logger.info(
                    'Loaded precomputed weight matrix from %s',
                    prod_weights_path,
                )
                return candidate
        elif weights_match_extractor(
            candidate,
            basins_gdf,
            ext_lats,
            ext_lons,
            use_bounding_box=True,
        ):
            logger.info(
                'Loaded precomputed weight matrix from %s', prod_weights_path
            )
            return candidate
        logger.warning(
            'Cached weight matrix at %s does not match basins or %s grid; '
            'recomputing fresh weights.',
            prod_weights_path,
            prod_name,
        )

    if ext_lats is None or ext_lons is None:
        return None

    sub_lats, sub_lons, _, _ = slice_coordinates_by_bounds(
        ext_lats,
        ext_lons,
        bounds=basins_gdf,
        buffer_degrees=DEFAULT_BBOX_BUFFER_DEGREES,
    )
    res_lat = float(abs(ext_lats[1] - ext_lats[0]))
    res_lon = float(abs(ext_lons[1] - ext_lons[0]))
    weights = ZonalWeightMatrix.from_geodataframe(
        basins_gdf,
        sub_lats,
        sub_lons,
        cell_res_lat=res_lat,
        cell_res_lon=res_lon,
    )
    if not prod_weights_path.exists():
        weights.save(str(prod_weights_path))
        logger.info('Saved computed weight matrix to %s', prod_weights_path)
    return weights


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
    start_dt, end_dt = validate_date_bounds(
        start_date, end_date, caller_name='extract_multimet_serial'
    )
    if overwrite and append:
        raise ValueError('Cannot specify both overwrite=True and append=True.')

    target_prods = normalize_product_list(products)
    norm_archive_stores: dict[str, str] = {
        (k.value if isinstance(k, Product) else str(k).strip().upper()): str(v)
        for k, v in (archive_stores or {}).items()
    }
    norm_data_dirs: dict[str, str] = {
        (k.value if isinstance(k, Product) else str(k).strip().upper()): str(v)
        for k, v in (data_dirs or {}).items()
    }

    configure_gcs_if_needed(
        output_dir,
        basins,
        weights_cache=weights_cache,
        archive_stores=norm_archive_stores,
        data_dirs=norm_data_dirs,
        gcp_project=gcp_project,
    )

    basins_gdf = load_basin_geometries(basins, id_column=id_column)
    writer = MultiMetZarrWriter(output_dir)

    # Upfront validation across all requested products before any downloads.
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

    if not is_remote_target(os.fspath(output_dir)):
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    output_stores: dict[str, str] = {}
    start_str = start_dt.strftime('%Y-%m-%d')
    end_str = end_dt.strftime('%Y-%m-%d')

    for prod_name, prod_enum, resolved_source, data_uri in resolved_plan:
        logger.info(
            'Starting extraction for %s [%s to %s] (source=%s)...',
            prod_name,
            start_str,
            end_str,
            resolved_source,
        )
        extractor = _build_serial_extractor(
            prod_name,
            resolved_source,
            data_uri,
            earthdata_username=earthdata_username,
            earthdata_password=earthdata_password,
            earthdata_token=earthdata_token,
            netrc_path=netrc_path,
            include_ensemble_members=include_ensemble_members,
        )
        weights_matrix = _load_or_build_serial_weights(
            weights_cache, prod_name, basins_gdf, extractor
        )
        ds = extractor.extract_for_basins(
            basins_gdf,
            start_date=start_dt,
            end_date=end_dt,
            weights_matrix=weights_matrix,
        )

        store_path = writer.write_or_append(
            ds,
            prod_enum,
            overwrite=overwrite,
            overwrite_existing_basins=overwrite,
            preserve_existing_valid=not overwrite,
        )
        writer.consolidate_metadata(prod_enum)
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
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        prods = [p.strip() for p in args.products.split(',') if p.strip()]
        archive_stores = parse_product_uri_pairs(
            args.archive_stores, flag_name='--archive-store'
        )
        data_dirs = parse_cli_data_dirs(args.data_dir, prods)
        t0 = time.time()
        logger.info('Starting MultiMet serial extraction for: %s', prods)
        stores = extract_multimet_serial(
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
        )
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)  # noqa: T201 - CLI error output
        return 1

    logger.info(
        'Completed extraction of %d product(s) in %.2fs:',
        len(stores),
        time.time() - t0,
    )
    for prod, store_path in stores.items():
        logger.info('  - %-12s -> %s', prod, store_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
