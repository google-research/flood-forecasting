# Static Catchment Attributes Extractor (`openhydronet.multimet.static_extractor`)

Extract Caravan-compatible static watershed attributes from user-supplied watershed polygons (`.geojson`, `.shp`, `.gpkg`, `.parquet`, or `.geoparquet`) using community [HydroATLAS](https://www.hydrosheds.org/hydroatlas) (BasinATLAS v10 Level 12) and [ERA5-Land](https://cds.climate.copernicus.eu/) (1981–2020) datasets, with a typed attribute registry (`ATTRIBUTE_REGISTRY`) and physical-unit conversion (`to_physical_units`).

Supports three ERA5 climate sources (`timeseries`, `hybas`, `gridded`) with automatic priority routing (`--era5-source auto`, default), local or `gs://` storage (for example, explicit opt-in URIs under `gs://open-multimet-public/ancillary-data/hydroatlas` and `gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr` — no implicit defaults), in-memory Parquet streaming (`--no-download`), and single-file (`extract-caravan-static`) or multi-dataset batch (`extract-caravan-static-batch`) CLI workflows.

## Quickstart (CLI)

```bash
# Single vector file using local HydroATLAS and daily gridded ERA5-Land Zarr
extract-caravan-static \
    --input /path/to/watershed_polygons.geojson \
    --output /path/to/extracted_caravan_attributes.csv \
    --gdb-path /path/to/BasinATLAS_v10.gdb \
    --era5-source gridded \
    --gridded-era5-uri /path/to/ERA5_LAND/daily_surface.zarr \
    --workers 8

# Multi-dataset batch run with combined CSV + Parquet outputs
extract-caravan-static-batch \
    --parent-dir /path/to/watershed_folders/ \
    --output-dir /path/to/output_attributes/ \
    --gdb-path /path/to/BasinATLAS_v10.gdb \
    --era5-timeseries-zarr /path/to/ERA5_LAND/timeseries.zarr \
    --gridded-era5-uri /path/to/ERA5_LAND/daily_surface.zarr \
    --partition-outputs --combine --workers 16
```

## Quickstart (Python)

```python
import shapely.geometry
from openhydronet.multimet.static_extractor import (
    StaticAttributesExtractor,
    to_physical_units,
)

extractor = StaticAttributesExtractor(
    gdb_path='/path/to/BasinATLAS_v10.gdb',
    era5_source='auto',
    gridded_era5_uri='/path/to/ERA5_LAND/daily_surface.zarr',
)

polygon = shapely.geometry.box(-86.9, 40.4, -86.8, 40.5)
result = extractor.extract_attributes_for_polygon(
    polygon, catchment_id='my_basin_01'
)
physical = to_physical_units(result.attributes)
print(result.area_km2, physical['tmp_dc_syr'], result.attributes['p_mean'])
```

## Full Documentation

For reference dataset requirements, `--no-download` Parquet layouts, `hybas` JSONL schema, ERA5 source priority rules, Zarr in-place updates (`append_attributes_to_zarr`), and complete CLI flag tables, see:

- **[Sphinx Usage Guide](../../../docs/source/usage/static_extractor.rst)**

## Third-Party Data Licenses

The OpenHydroNet repository and Python package do not bundle or redistribute third-party HydroATLAS, HydroSHEDS, SoilGrids, or Copernicus ERA5-Land datasets (aside from a tiny 5-basin unit-test fixture under `openhydronet/multimet/tests/test_data/`). Obtain datasets from their upstream providers or pass explicit opt-in URIs to the hosted read-only mirror (`gs://open-multimet-public/`, governed by `gs://open-multimet-public/LICENSE` and `NOTICE`) and comply with all applicable license terms (see [`openhydronet/multimet/README.md`](../README.md) for full attribution details):

- **HydroATLAS** (Linke et al., 2019): **CC BY 4.0** (scientific, educational, and commercial use permitted with attribution).
- **HydroSHEDS / HydroBASINS / HydroRIVERS** (Lehner et al., 2008; Lehner & Grill, 2013): Freely available for scientific, educational, and commercial use under the HydroSHEDS License Agreement (and CC BY 4.0 for newer v2 products), with redistribution of raw datasets subject to the dataset terms at [hydrosheds.org](https://www.hydrosheds.org/).
- **Copernicus ERA5-Land** (Muñoz Sabater et al., 2021): **CC BY 4.0** (migrated by ECMWF / Copernicus Climate Data Store in July 2025; attribution required; neither the European Commission nor ECMWF is responsible for any use made of the data).
- **Caravan & SoilGrids1km** (Kratzert et al., 2023, **CC BY 4.0**; SoilGrids1km by Hengl et al., 2014, incorporated via HydroATLAS): Attribution required under CC BY 4.0 for Caravan; refer to [soilgrids.org](https://soilgrids.org/) and the HydroATLAS documentation for SoilGrids1km source-layer terms.
