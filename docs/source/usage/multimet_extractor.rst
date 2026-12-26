==========================
MultiMet Forcing Extractor
==========================

The **MultiMet Forcing Extractor** (``openhydronet.multimet.timeseries_extractors``) calculates daily area-weighted weather time series over watershed boundary polygons (``EPSG:4326``). It reads either **gridded Zarr weather archives** (local or on Google Cloud Storage ``gs://``) or **live upstream agency feeds** and writes standardized ``<PRODUCT>/timeseries.zarr`` stores ready for OpenHydroNet model training and inference (`Kratzert et al., 2023 <https://www.nature.com/articles/s41597-023-01975-w>`__).

.. note::

   To use the 6 ``dynamical.org`` Icechunk extractors (``GFS``, ``GEFS``,
   ``IFS_ENS``, ``AIFS``, ``AIFS_ENS``, ``DYNAMICAL_IMERG``) or ``eccodes``
   GRIB2 decoding, install the optional extra::

      pip install "openhydronet[dynamical]"

.. contents:: On this page
   :local:
   :depth: 2

Supported Weather Products
--------------------------

The extractor supports **4 core historical/operational products** plus **6 dynamical.org Icechunk products**. For every product, the extractor also writes a companion ``<prefix>_missing_fraction`` variable that records the area-weighted fraction (from ``0.0`` to ``1.0``) of the watershed that had missing (``NaN``) grid cells on each day:

1. **ERA5-Land (ECMWF)** (``ERA5_LAND``):
   Daily global reanalysis at ``0.1°`` resolution (``1801 × 3600`` grid cells, 3D Zarr schema ``("time", "latitude", "longitude")``; Copernicus CDS ``reanalysis-era5-land``, ``DOI: 10.24381/cds.e2161bac``). Extracted exclusively from a user-supplied ``0.1°`` ERA5-Land gridded Zarr archive (``--source archive``, e.g. ``gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr``); ``ERA5LandExtractor`` intentionally rejects ``0.25°`` ERA5 fallback to avoid silent model/resolution substitution. Produces **39 daily variables** (see :doc:`gridded_archives` for the complete list of all 39 variable names and units) plus ``era5land_missing_fraction``.
2. **CPC Global Unified Precipitation (NOAA PSL)** (``CPC``):
   Daily rain-gauge precipitation analysis at ``0.5°`` resolution (``360 × 720`` grid cells). Produces ``cpc_precipitation`` (``mm/day``), ``cpc_num_stations`` (number of reporting rain gauges per grid cell; populated from local CPC binary files and ``NaN`` when using the default NOAA PSL NetCDF source), and ``cpc_missing_fraction``. Reads from a user-supplied gridded Zarr archive (``--source archive``, e.g. ``gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr``) or directly from NOAA PSL NetCDF / local binary files (``--source public`` or ``--source local --data-dir CPC=/path/to/cpc``).
3. **IMERG Early V07 (NASA GPM)** (``IMERG``):
   Global satellite precipitation on a ``0.1°`` full-globe grid (``1800 × 3600`` grid cells spanning ``-89.95°`` to ``+89.95°`` latitude and ``-179.95°`` to ``+179.95°`` longitude). Produces ``imerg_precipitation`` (``mm/day``) and ``imerg_missing_fraction``. Reads from a user-supplied gridded Zarr archive (``--source archive``, e.g. ``gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface.zarr``), NASA GES DISC (``--source public``, credentials via ``~/.netrc`` or ``EARTHDATA_TOKEN`` / ``EARTHDATA_USERNAME`` + ``EARTHDATA_PASSWORD``), or local HDF5 granules (``--source local --data-dir IMERG=/path/to/imerg``).
4. **ECMWF IFS HRES** (``HRES``):
   High-resolution 10-day numerical weather forecasts at ``0.1°`` resolution (``1801 × 3600`` grid cells) for user-supplied gridded Zarr archives (note: redistribution clearance is pending for the hosted ``0.1°`` staging snapshot on ``gs://open-multimet-public/``), or ``0.25°`` resolution (``721 × 1440`` grid cells) for CC-BY-4.0 ECMWF Open Data (``gs://ecmwf-open-data``, ``ifs/0p25`` available from ``2024-02-29`` to present, with ``ssr``/``str`` radiation available from ``2024-03-06`` onward) and WeatherBench 2 (``2016-01-01`` through ``2023-01-10``, where surface solar/thermal radiation are marked unavailable). Note that public ``0.25°`` ``HRES`` feeds have a coverage gap from ``2023-01-11`` through ``2024-02-28`` (use a user-supplied ``0.1°`` gridded archive via ``--source archive`` if continuous coverage across that gap is required). Produces daily forecast precipitation (``mm/day``), 2 m temperature, surface pressure, and solar/thermal radiation fluxes across lead days ``1..10``, plus ``hres_missing_fraction``. Reads from a user-supplied gridded Zarr archive (``--source archive``), ECMWF Open Data on GCS (``--source open_data``), or WeatherBench 2 (``--source public`` / ``--source wb2``).
5. **dynamical.org Deterministic & Ensemble Forecasts** (``GFS``, ``GEFS``, ``IFS_ENS``, ``AIFS``, ``AIFS_ENS``):
   10-day global operational forecasts at ``0.25°`` resolution (``721 × 1440`` grid cells) streamed directly from ``dynamical.org`` Icechunk stores. Deterministic products extract 8 ECMWF surface variables (``AIFS``) or 9 NOAA surface variables including daily min/max 2 m temperature (``GFS``). Ensemble products (``IFS_ENS``, ``AIFS_ENS``, ``GEFS``) compute area-weighted watershed averages for each ensemble member and save 7 summary statistics per variable (``_mean``, ``_std`` with ``ddof=1``, ``_min``, ``_max``, ``_p10``, ``_p50``, ``_p90``), plus optional 4D per-member arrays when ``--include-ensemble-members`` is enabled.
6. **dynamical.org NASA IMERG Early** (``DYNAMICAL_IMERG``):
   Half-hourly ``0.1°`` satellite precipitation from ``nasa-imerg-analysis-early`` aggregated into daily ``dynamical_imerg_precipitation`` (``mm/day``) and ``dynamical_imerg_missing_fraction``.

How Area-Weighted Extraction Works
----------------------------------

1. **Exact Spherical Intersection Weights:** For each watershed polygon, the extractor intersects the polygon with the weather product's latitude/longitude grid and weights each overlapping grid cell by its spherical surface area (:math:`\cos(\text{lat})`). Small watersheds that sit inside a single grid cell receive full weight (``1.0``) on that cell.
2. **Missing Data Transparency:** Missing grid cells or missing dates are never filled with zeros or interpolated. Instead, missing values remain ``NaN`` and the fraction of missing watershed area is recorded in ``<prefix>_missing_fraction`` (from ``0.0`` when 100% of the watershed has valid data to ``1.0`` when the entire watershed is missing).

Quick Start: Historical & Archive Extraction
--------------------------------------------

1. Command-Line: Serial Extraction (``extract-multimet``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``extract-multimet`` to extract one or more products over a date range (``YYYY-MM-DD``):

.. code-block:: bash

   extract-multimet \
     --basins-path /path/to/basins.geojson \
     --output-dir /tmp/multimet_extracted \
     --products CPC,ERA5_LAND,IMERG,HRES \
     --start-date 2022-01-01 \
     --end-date 2022-01-05 \
     --source archive \
     --archive-store CPC=gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
     --archive-store ERA5_LAND=gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr \
     --archive-store IMERG=gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface.zarr \
     --archive-store HRES=gs://open-multimet-public/gridded-data-archives/HRES/daily_surface.zarr

2. Command-Line: Parallel Dask Extraction (``extract-multimet-dask``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For multi-year historical backfills across many watersheds, use ``extract-multimet-dask`` to distribute daily extraction tasks across local CPU workers or a remote Dask cluster, with automatic chunk-level resume:

.. code-block:: bash

   extract-multimet-dask \
     --basins-path /path/to/basins.geojson \
     --output-dir /tmp/multimet_extracted \
     --products CPC,ERA5_LAND,IMERG,HRES \
     --start-date 2016-01-01 \
     --end-date 2023-12-31 \
     --num-workers 16 \
     --source archive \
     --archive-store CPC=gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
     --archive-store ERA5_LAND=gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr \
     --archive-store IMERG=gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface.zarr \
     --archive-store HRES=gs://open-multimet-public/gridded-data-archives/HRES/daily_surface.zarr

.. note::

   ``gs://open-multimet-public/`` hosts static read-only snapshots of ``CPC``,
   ``IMERG``, and ``ERA5_LAND`` (redistribution clearance is pending for the
   hosted ``0.1°`` ``HRES`` staging snapshot; use ``--source open_data`` /
   ``--source wb2`` for CC-BY-4.0 ``0.25°`` HRES); pass URIs explicitly via
   ``--archive-store`` or use ``--source public`` / ``--source open_data`` for
   the newest live days. See ``gs://open-multimet-public/LICENSE`` and
   ``NOTICE`` for per-dataset attribution and license terms.

3. Python API (``extract_multimet_serial`` & ``extract_multimet_dask``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from openhydronet.multimet.timeseries_extractors import (
       extract_multimet_dask,
       extract_multimet_serial,
   )

   stores = extract_multimet_serial(
       basins='/path/to/basins.geojson',
       output_dir='/tmp/multimet_extracted',
       products=['CPC', 'ERA5_LAND', 'IMERG', 'HRES'],
       start_date='2022-01-01',
       end_date='2022-01-05',
       source='archive',
       archive_stores={
           'CPC': 'gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr',
           'ERA5_LAND': 'gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr',
           'IMERG': 'gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface.zarr',
           'HRES': 'gs://open-multimet-public/gridded-data-archives/HRES/daily_surface.zarr',
       },
   )

Real-Time Operational Forcing Fetcher (``multimet-realtime``)
-------------------------------------------------------------

``multimet-realtime`` (and the Python function :py:func:`openhydronet.multimet.timeseries_extractors.fetch_realtime_multimet`) downloads and updates operational weather time series directly from live upstream feeds (``HRES`` from ``gs://ecmwf-open-data``, ``IMERG`` from NASA GES DISC, ``CPC`` from NOAA PSL, and ``GFS``, ``GEFS``, ``IFS_ENS``, ``AIFS``, ``AIFS_ENS``, ``DYNAMICAL_IMERG`` from ``dynamical.org``).

It supports two operational modes:

* **Cold-Start (``--mode coldstart``):** Downloads a 365-day historical spin-up window (``[t0 - 365 days, t0]``) plus the 10-day weather forecast issued on ``t0``. By default, historical spin-up dates before the forecast issue window download only the first lead day (``lead_time = 1 day`` / ``24h``), reducing HRES download volume by 10x.
* **Hot-Start (``--mode hotstart``):** Checks your existing ``<PRODUCT>/timeseries.zarr`` stores (or a saved OpenHydroNet ``.npz`` state file) to find the last valid date, automatically re-fetches any trailing or interior ``NaN`` gaps caused by upstream publication delays, and appends new days up to ``t0``.

.. code-block:: bash

   # Cold-Start: 365-day spin-up + 10-day forecast
   multimet-realtime \
     --basins-path /path/to/basins.geojson \
     --output-dir /tmp/realtime_forcing \
     --mode coldstart \
     --reference-date latest

   # Hot-Start: incremental catch-up + NaN gap healing
   multimet-realtime \
     --basins-path /path/to/basins.geojson \
     --output-dir /tmp/realtime_forcing \
     --mode hotstart \
     --reference-date latest

.. code-block:: python

   from openhydronet.multimet.timeseries_extractors import fetch_realtime_multimet

   result = fetch_realtime_multimet(
       basins='/path/to/basins.geojson',
       output_dir='/tmp/realtime_forcing',
       mode='hotstart',
       reference_date='latest',
   )

Command-Line Reference
----------------------

All CLI entry points use ``--kebab-case`` as the primary flag spelling; legacy ``--snake_case`` aliases remain accepted for backward compatibility.

``extract-multimet`` & ``extract-multimet-dask`` Flags
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Flag
     - Default
     - Description
   * - ``--basins-path``
     - *(required)*
     - One or more paths to watershed boundary files (``.geojson``, ``.shp``, ``.gpkg``, ``.parquet``).
   * - ``--output-dir``
     - *(required)*
     - Destination directory or ``gs://`` URI for ``<PRODUCT>/timeseries.zarr`` stores.
   * - ``--products``
     - ``CPC,IMERG,HRES``
     - Comma-separated list of products to extract.
   * - ``--start-date``
     - *(required)*
     - Inclusive start date (``YYYY-MM-DD``).
   * - ``--end-date``
     - *(required)*
     - Inclusive end date (``YYYY-MM-DD``).
   * - ``--source``
     - ``public``
     - Data source mode: ``public``/``upstream``, ``archive`` (via ``--archive-store``), ``open_data`` (ECMWF Open Data HRES), ``wb2``, or ``local``.
   * - ``--archive-store``
     - ``None``
     - Repeatable ``PRODUCT=URI`` mapping for gridded Zarr archives (required when ``--source archive``).
   * - ``--data-dir``
     - ``None``
     - Local data directory or ``PRODUCT=PATH`` mapping (comma-separated for multiple products, e.g. ``CPC=/path/to/cpc``) for ``--source local`` or single-product archive URIs.
   * - ``--id-column``
     - ``None``
     - Column name in ``--basins-path`` containing the watershed ID (auto-detected if omitted).
   * - ``--weights-cache``
     - ``None``
     - Optional path to save or reuse a precomputed ``.npz`` zonal weight matrix or per-product cache directory.
   * - ``--gcp-project`` (``--project``)
     - ``None``
     - Optional Google Cloud project ID for GCS quota/billing.
   * - ``--earthdata-username``
     - ``None``
     - NASA Earthdata Login username (supply secrets via ``EARTHDATA_TOKEN`` / ``EARTHDATA_PASSWORD`` env vars or ``~/.netrc``).
   * - ``--netrc-path``
     - ``None``
     - Custom path to ``.netrc`` file for NASA Earthdata credentials.
   * - ``--include-ensemble-members``
     - ``False``
     - Save 4D per-member arrays alongside 3D summary statistics for ``GEFS``, ``IFS_ENS``, and ``AIFS_ENS``.
   * - ``--overwrite``
     - ``False``
     - Delete and rebuild existing output Zarr stores.
   * - ``--append``
     - ``False``
     - Append new dates or new basins to an existing Zarr store.
   * - ``--resume`` / ``--no-resume`` *(Dask only)*
     - ``--resume``
     - Skip dates already populated in the output Zarr store (pass ``--no-resume`` to re-extract all dates).
   * - ``--bounding-box`` / ``--no-bounding-box`` *(Dask only)*
     - ``--bounding-box``
     - Slice raster grids to the catchment bounding box before zonal averaging.
   * - ``--n-workers`` / ``--num-workers`` *(Dask only)*
     - CPU count - 1
     - Number of parallel local Dask worker processes.
   * - ``--threads-per-worker`` *(Dask only)*
     - ``1``
     - Number of threads per local Dask worker.
   * - ``--memory-limit`` *(Dask only)*
     - ``auto``
     - Per-worker memory limit (e.g. ``8GB``, ``0`` for unlimited, or ``auto``).
   * - ``--dask-scheduler`` *(Dask only)*
     - ``None``
     - Optional remote Dask scheduler address (``tcp://host:port``).
   * - ``--batch-days`` *(Dask only)*
     - ``1`` (``30`` for ``DYNAMICAL_IMERG``)
     - Number of consecutive days processed per Dask worker task.

``multimet-realtime`` Flags
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Flag
     - Default
     - Description
   * - ``--basins-path``
     - *(required)*
     - One or more paths to watershed boundary files (``.geojson``, ``.shp``).
   * - ``--output-dir``
     - *(required)*
     - Destination directory or ``gs://`` URI for ``<PRODUCT>/timeseries.zarr`` stores.
   * - ``--mode``
     - ``hotstart``
     - ``coldstart`` (365-day spin-up + 10-day forecast) or ``hotstart`` (incremental update + ``NaN`` gap healing).
   * - ``--reference-date``
     - ``latest``
     - Forecast issue date (``YYYY-MM-DD``) or ``latest`` to auto-detect the newest published ``00z`` run.
   * - ``--lookback-days``
     - ``365`` / ``7``
     - Override the spin-up or catch-up lookback window in days before ``--reference-date``.
   * - ``--products``
     - ``HRES,IMERG,CPC``
     - Comma-separated list of real-time products (``HRES``, ``IMERG``, ``CPC``, ``AIFS``, ``AIFS_ENS``, ``GFS``, ``GEFS``, ``IFS_ENS``, ``DYNAMICAL_IMERG``).
   * - ``--hot-start-state``
     - ``None``
     - Optional path to an OpenHydroNet ``.npz`` hot-start state file or directory.
   * - ``--hres-bucket``
     - ``ecmwf-open-data``
     - GCS bucket name or URI for ECMWF Open Data HRES GRIB2 files.
   * - ``--cpc-cache-dir``
     - User cache dir
     - Local cache directory for NOAA PSL CPC yearly NetCDF files.
   * - ``--full-hindcast-leads``
     - ``False``
     - Fetch all 10 forecast lead days for every historical spin-up date instead of only ``lead_time=1D``.
   * - ``--full-forecast-days``
     - ``2``
     - Number of trailing issue dates up to ``--reference-date`` for which all 10 forecast lead days are fetched.
   * - ``--include-ensemble-members``
     - ``False``
     - Also write 4D per-member arrays for ensemble products.
   * - ``--id-column``
     - ``None``
     - Column name for basin ID in the input geometry file.
   * - ``--overwrite``
     - ``False``
     - Rebuild existing destination Zarr stores from scratch.
   * - ``--weights-cache``
     - ``None``
     - Path to a precomputed ``.npz`` zonal weight matrix or per-product cache directory.
   * - ``--earthdata-username``
     - ``None``
     - NASA Earthdata Login username (supply secrets via env vars or ``~/.netrc``).
   * - ``--netrc-path``
     - ``None``
     - Custom path to ``.netrc`` file for NASA Earthdata credentials.
   * - ``--gcp-project`` (``--project``)
     - ``None``
     - Optional GCP project ID for GCS operations.

Third-Party Data Licenses & Attribution
---------------------------------------

Data fetched from upstream archives and feeds remain subject to each provider's license and attribution requirements:

* **NOAA CPC Global Unified Daily Precipitation:** NOAA Physical Sciences Laboratory (PSL), U.S. Government public domain data.
* **NASA GPM IMERG Early Run V07 (** ``GPM_3IMERGDE.07`` **):** Distributed by NASA GES DISC under NASA's Earth Science Open Data Policy (Huffman et al., 2023; free NASA Earthdata Login required via ``~/.netrc`` or ``EARTHDATA_TOKEN`` / ``EARTHDATA_USERNAME`` + ``EARTHDATA_PASSWORD``).
* **Copernicus ERA5-Land:** Licensed under **CC BY 4.0** (Muñoz Sabater et al., 2021; attribution required). Neither the European Commission nor ECMWF is responsible for any use made of the data.
* **ECMWF Open Data (** ``gs://ecmwf-open-data`` **):** Published by ECMWF under **CC BY 4.0** (attribution to ECMWF required).
* **WeatherBench 2:** Published under **CC BY 4.0** (Rasp et al., 2024; attribution required alongside upstream ECMWF terms).
* **NOAA GFS / GEFS:** U.S. Government **public domain** operational forecast data produced by NOAA NCEP.
* **dynamical.org Icechunk Catalog:** Catalog datasets and metadata provided by ``dynamical.org`` under **CC BY 4.0** attribution alongside each upstream weather agency's license terms.
