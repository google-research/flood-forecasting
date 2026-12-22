# MultiMet Spatial & Data Workflows (`openhydronet.multimet`)

The `openhydronet.multimet` package provides spatial, hydrography, and data preparation workflows for preparing watershed polygons and Caravan-compatible static attributes for OpenHydroNet.

## Subpackages

| Subpackage | Purpose | Primary CLI Entry Points | Documentation |
| :--- | :--- | :--- | :--- |
| **`openhydronet.multimet.catchment_delineation`** | Delineate upstream watershed boundary polygons and drainage areas ($\text{km}^2$) from 90 m D8 flow-direction tiles (HydroSHEDS 90m and MERIT-Hydro 90m) and optional HydroBASINS / HydroRIVERS / MERIT-Basins hydrography, plus 3-arc-second elevation sampling. | `delineate-catchment`, `download-merit-d8-tiles`, `slice-continental-dems` | [`catchment_delineation/README.md`](catchment_delineation/README.md) · [`docs/source/usage/catchment_delineation.rst`](../../docs/source/usage/catchment_delineation.rst) |
| **`openhydronet.multimet.static_extractor`** | Extract Caravan-compatible HydroATLAS Level 12 physiographic/hydro-environmental attributes and 1981–2020 ERA5-Land climate indices from user-supplied watershed polygons (single-file and batch workflows), with a typed attribute registry and unit conversion. | `extract-caravan-static`, `extract-caravan-static-batch` | [`static_extractor/README.md`](static_extractor/README.md) · [`docs/source/usage/static_extractor.rst`](../../docs/source/usage/static_extractor.rst) |
| **`openhydronet.multimet.utils`** | Shared spatial bounding-box subsetting, catchment geometry loading and WGS84 geodesic area helpers, exact spherical zonal-weight matrix operators, FAO-56 Penman–Monteith PET and Knoben climate utilities, Zarr storage/resume helpers, and GCS transfers. | *(Python library)* | See module docstrings in [`utils/`](utils/) |

## Quick Links

- **Create watershed polygons for new gauges:** [`openhydronet/multimet/catchment_delineation/README.md`](catchment_delineation/README.md)
- **Extract Caravan static attributes for custom watersheds:** [`openhydronet/multimet/static_extractor/README.md`](static_extractor/README.md)

## Third-Party Data Licenses & Attribution

OpenHydroNet does not bundle or redistribute third-party hydrography, elevation, meteorological, or reanalysis datasets (aside from a tiny 5-basin unit-test fixture under `tests/test_data/`). Users are responsible for obtaining raw datasets directly from their upstream providers and complying with the applicable license terms:

- **HydroSHEDS / HydroBASINS / HydroRIVERS** (Lehner et al., 2008; Lehner & Grill, 2013): Freely available for scientific, educational, and commercial use under the HydroSHEDS License Agreement (and CC BY 4.0 for newer v2 products), with redistribution of raw datasets subject to the dataset terms at [hydrosheds.org](https://www.hydrosheds.org/).
- **HydroATLAS** (Linke et al., 2019): Licensed under **CC BY 4.0** (scientific, educational, and commercial use permitted with attribution). Obtain raw data directly from [hydrosheds.org/hydroatlas](https://www.hydrosheds.org/hydroatlas).
- **MERIT Hydro** (Yamazaki et al., 2019): Subject to **CC BY-NC 4.0 / ODbL 1.0** license terms. Programmatic downloads via Google Earth Engine (`download-merit-d8-tiles`) are additionally subject to the Google Earth Engine Terms of Service.
- **MERIT-Basins** (Lin et al., 2019): Licensed under **CC BY-NC-SA 4.0**. Obtain raw data directly from [reachhydro.org](https://www.reachhydro.org/home/params/merit-basins).
- **Copernicus ERA5-Land** (Muñoz Sabater et al., 2021): Licensed under **CC BY 4.0** (migrated by ECMWF / Copernicus Climate Data Store in July 2025; attribution required). Neither the European Commission nor ECMWF is responsible for any use made of the data.
- **Caravan & SoilGrids1km** (Kratzert et al., 2023, *Scientific Data*, **CC BY 4.0**; SoilGrids1km by Hengl et al., 2014, incorporated via HydroATLAS): Attribution required under CC BY 4.0 for Caravan; refer to [soilgrids.org](https://soilgrids.org/) and the HydroATLAS documentation for SoilGrids1km source-layer terms.
