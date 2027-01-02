# Catchment Timeseries Extractors (`openhydronet.multimet.timeseries_extractors`)

Reduces gridded meteorology to basin-averaged daily forcing time series in the **Caravan MultiMet** Zarr schema ([Kratzert et al., 2023](https://www.nature.com/articles/s41597-023-01975-w); [Shalev & Kratzert, 2024](https://arxiv.org/abs/2411.09459)).

> **Optional dependencies:** Install `pip install "openhydronet[dynamical]"` for the 6 `dynamical.org` Icechunk extractors and `eccodes` GRIB2 decoding.

## Supported Products

- **Core products:** `CPC` (NOAA PSL 0.5°), `IMERG` (NASA GPM V07 0.1°), `HRES` (ECMWF IFS 10-day forecast; archive 0.1°, Open Data / WeatherBench 2 0.25°), and `ERA5_LAND` (0.1°, user-supplied gridded archive only).
- **dynamical.org Icechunk products:** `GFS`, `GEFS`, `IFS_ENS`, `AIFS`, `AIFS_ENS`, and `DYNAMICAL_IMERG`.
- Every product writes standardized units plus a companion `<prefix>_missing_fraction` coverage variable using exact spherical ($\cos \phi$) polygon-grid intersection weights.

## Quickstart

```bash
# Serial extraction from public upstream feeds (defaults to CPC,IMERG,HRES)
extract-multimet \
  --basins-path openhydronet/multimet/tests/test_data/shapefiles/us/us_basin_shapes.geojson \
  --output-dir /tmp/multimet_upstream \
  --products CPC,IMERG \
  --start-date 2022-01-01 \
  --end-date 2022-01-02 \
  --source public

# Parallel Dask extraction from user-supplied gridded Zarr archives
# (For HRES, pass --archive-store HRES=/path/to/hres_daily_surface.zarr or use
# --source open_data for CC-BY-4.0 0.25° ECMWF Open Data; the hosted 0.1° HRES
# snapshot in gs://open-multimet-public/ is staged pending ECMWF clearance.)
extract-multimet-dask \
  --basins-path openhydronet/multimet/tests/test_data/shapefiles/us/us_basin_shapes.geojson \
  --output-dir /tmp/multimet_extracted \
  --products CPC,ERA5_LAND,IMERG \
  --start-date 2022-01-01 \
  --end-date 2022-01-05 \
  --num-workers 8 \
  --source archive \
  --archive-store CPC=gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
  --archive-store ERA5_LAND=gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr \
  --archive-store IMERG=gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface.zarr

# Operational real-time Cold-Start / Hot-Start fetcher
multimet-realtime \
  --basins-path openhydronet/multimet/tests/test_data/shapefiles/us/us_basin_shapes.geojson \
  --output-dir /tmp/realtime_forcing \
  --mode hotstart \
  --reference-date latest
```

## Full Documentation

See [`docs/source/usage/multimet_extractor.rst`](../../../docs/source/usage/multimet_extractor.rst) for the complete product catalog, Python API examples, full CLI flag tables, operational real-time modes, and third-party license terms.

## Third-Party Data Licenses & Attribution

- **NOAA CPC / NOAA GFS / GEFS:** U.S. Government public domain data.
- **NASA GPM IMERG V07:** NASA GES DISC under NASA's Earth Science Open Data Policy (Huffman et al., 2023; NASA Earthdata Login required).
- **Copernicus ERA5-Land:** CC BY 4.0 (attribution required).
- **ECMWF Open Data & WeatherBench 2:** CC BY 4.0 (attribution required).
- **dynamical.org Icechunk Catalog:** CC BY 4.0 attribution alongside each upstream provider's terms.
