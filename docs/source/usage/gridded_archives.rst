========================
Gridded Weather Archives
========================

This guide explains how to use the command-line tools in the
:mod:`openhydronet.multimet.gridded_archive_builders` package to download public
gridded precipitation data and save it in standardized daily Zarr archives.

.. note::

   **Do you need these tools?**
   If you only want to train or evaluate flood-forecasting models using the
   published MultiMet dataset, **you do not need to run these tools**. Simply
   point ``dynamics_data_dir`` in your configuration file to
   ``gs://caravan-multimet/v1.1`` (see :doc:`quickstart`).

   Use these tools if you want to download raw precipitation grids directly from
   NOAA or NASA and build or update your own local or cloud (e.g.,
   ``gs://<your-bucket>/gridded-data-archives/CPC/daily_surface.zarr``) Zarr
   archives. Static read-only historical snapshots are also hosted at
   ``gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr``,
   ``gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface.zarr``,
   and
   ``gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr``
   (see ``gs://open-multimet-public/LICENSE`` and ``NOTICE`` for dataset
   terms; redistribution clearance is still pending for the hosted ``0.1°``
   ``HRES`` staging snapshot); use ``build-cpc-archive`` /
   ``build-imerg-archive`` when you need a writable archive or continuous
   updates.

--------
Overview
--------

Two command-line tools for gridded archive construction are installed when you
run ``pip install -e .`` from the repository root:

.. list-table::
   :header-rows: 1
   :widths: 25 40 15 20

   * - Command
     - Dataset
     - Spatial Grid
     - Available Dates
   * - ``build-cpc-archive``
     - NOAA CPC Global Unified Daily Precipitation
     - 0.5° (``360 × 720``)
     - 1979 to present
   * - ``build-imerg-archive``
     - NASA GPM IMERG Early V07 Daily Precipitation
     - 0.1° (``1800 × 3600``)
     - 1998-01-01 to present (CLI default ``--start-date 2000-06-01``)

Each tool downloads raw files from the upstream weather agency, validates
coordinates and dimensions, converts them to a consistent daily
``(time, latitude, longitude)`` grid, replaces missing values with ``NaN``, and
saves the result to the ``--target-zarr`` location you provide. Under the
default Zarr v3 configuration, both tools write Zarr v3 archives **without**
consolidated metadata (``consolidated=True`` is applied only when writing or
appending to a Zarr v2 store, in contrast to ``MultiMetZarrWriter`` which
explicitly writes Zarr v2 with ``consolidated=True``).

-------------
Prerequisites
-------------

Activate the ``openhydronet`` Conda environment and install the package:

.. code-block:: bash

   conda activate openhydronet
   pip install -e .

Additional Requirements by Dataset
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **NOAA CPC (** ``build-cpc-archive`` **):** No extra packages or accounts are
  needed.
* **NASA GPM IMERG (** ``build-imerg-archive`` **):** Downloading directly from
  NASA GES DISC requires a free `NASA Earthdata Login
  <https://urs.earthdata.nasa.gov/>`_ account. Provide your credentials via
  either:

  1. A ``~/.netrc`` file on your computer (or custom ``--netrc-path``) with
     entries for ``urs.earthdata.nasa.gov`` and
     ``gpm1.gesdisc.eosdis.nasa.gov``.
  2. Environment variables: ``EARTHDATA_TOKEN`` (or ``EARTHDATA_USERNAME`` and
     ``EARTHDATA_PASSWORD``; ``--earthdata-username`` may optionally provide the
     non-secret username).

  Plaintext secret CLI flags are intentionally omitted so tokens and passwords
  do not leak into shell history or process listings.

-----------------------------------------
1. NOAA CPC Daily Precipitation
-----------------------------------------

``build-cpc-archive`` downloads yearly NetCDF files (``precip.{year}.nc``) from
the NOAA Physical Sciences Laboratory, flips latitude so it runs south-to-north
(``-89.75`` to ``+89.75``), shifts longitude to ``-179.75`` to ``+179.75``, and
writes the daily precipitation variable ``cpc_precipitation`` (``mm/day``).

Example Usage
^^^^^^^^^^^^^

.. code-block:: bash

   # Build a local archive for 2020 to 2022 and delete temporary downloads
   build-cpc-archive \
     --target-zarr ./data/cpc_daily.zarr \
     --start-year 2020 \
     --end-year 2022 \
     --cleanup-cache

   # Extend an existing archive with newly published days (ignores pre-cached files)
   build-cpc-archive \
     --target-zarr ./data/cpc_daily.zarr \
     --extend-archive \
     --cleanup-cache

Command-Line Arguments (``build-cpc-archive``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All multi-word flags use ``--kebab-case`` as the primary spelling (legacy
``--snake_case`` aliases remain accepted for backward compatibility).

-  ``--target-zarr`` *(required)*: Path where the output Zarr archive is saved.
   Use a local folder path (e.g., ``./data/cpc.zarr``) or a Google Cloud
   Storage URI starting with ``gs://`` (e.g., ``gs://<your-bucket>/cpc.zarr``).
-  ``--start-year``: First year to download (integer, default: ``1979``).
-  ``--end-year``: Last year to download, inclusive (integer, default: current
   calendar year).
-  ``--start-date``: Optional start date filter (``YYYY-MM-DD``) if you only
   want dates on or after a specific day inside ``--start-year``.
-  ``--end-date``: Optional end date filter (``YYYY-MM-DD``) if you only want
   dates on or before a specific day inside ``--end-year``. When omitted, the
   active year is extended up to the latest published day on NOAA PSL (allowing
   up to 7 days of upstream publication lag while rejecting any interior date
   gaps).
-  ``--cache-dir``: Local folder used to store downloaded NOAA NetCDF files
   before processing. If omitted, a temporary folder is created and removed
   automatically when the command finishes.
-  ``--cleanup-cache``: Deletes each downloaded NetCDF file as soon as it is
   written to the Zarr archive. Recommended to save disk space.
-  ``--overwrite``: Deletes the existing Zarr archive at ``--target-zarr`` and
   rebuilds it from scratch. If not set, the tool resumes and appends only new
   dates. Mutually exclusive with ``--extend-archive``.
-  ``--extend-archive``: Extends an existing archive in place without reusing
   any pre-cached NetCDF files; raises an error if ``--target-zarr`` does not
   already exist. Mutually exclusive with ``--overwrite``.
-  ``--num-workers``: Number of years to download and process in parallel
   (integer, default: number of CPU cores up to ``8``). Set to ``1`` to run
   one year at a time.
-  ``--gcp-project`` (or ``--project``): Google Cloud project ID used for
   billing and authentication when ``--target-zarr`` is a ``gs://`` bucket
   (default: ``None``).
-  ``--source-url-template``: Custom download URL template containing
   ``{year}`` (default: official NOAA PSL URL).

------------------------------------------
2. NASA GPM IMERG Daily Precipitation
------------------------------------------

``build-imerg-archive`` builds a daily ``0.1°`` global precipitation archive
(``1800`` latitudes ``-89.95 .. 89.95`` by ``3600`` longitudes
``-179.95 .. 179.95``) from NASA GPM IMERG Early Run Version 07 (V07), saving
the variable ``imerg_precipitation`` (``mm/day``).

Example Usage
^^^^^^^^^^^^^

.. code-block:: bash

   # Download daily V07 files from NASA GES DISC into a local Zarr archive
   build-imerg-archive \
     --target-zarr ./data/imerg_daily.zarr \
     --start-date 2024-01-01 \
     --end-date 2024-01-10 \
     --cleanup-cache

   # Extend an existing archive up to the latest published day on NASA GES DISC
   build-imerg-archive \
     --target-zarr ./data/imerg_daily.zarr \
     --extend-archive \
     --cleanup-cache

   # Build from a local directory of pre-downloaded V07 .nc4 files
   build-imerg-archive \
     --target-zarr ./data/imerg_daily.zarr \
     --source local \
     --local-format nc4 \
     --local-dir /path/to/local/imerg_files \
     --start-date 2024-01-01 \
     --end-date 2024-01-10

Command-Line Arguments (``build-imerg-archive``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

-  ``--target-zarr`` *(required)*: Path where the output Zarr archive is saved
   (local path or ``gs://`` URI).
-  ``--start-date``: First date to include in ``YYYY-MM-DD`` format (default:
   ``2000-06-01``; the NASA GPM IMERG V07 Early archive itself begins on
   ``1998-01-01``).
-  ``--end-date``: Last date to include in ``YYYY-MM-DD`` format (default:
   latest published day within 7 days of yesterday UTC; every date up to that
   day must exist with no interior gaps).
-  ``--source``: Where to read IMERG data from (choices: ``gesdisc`` or
   ``local``, default: ``gesdisc``).

   -  ``gesdisc``: Discovers the published daily V07 NetCDF-4 granule via NASA
      CMR and downloads it from NASA GES DISC over HTTPS.
   -  ``local``: Reads pre-downloaded V07 files from ``--local-dir``.

-  ``--local-format``: Local file format when ``--source local`` is used
   (choices: ``nc4`` or ``h5``, default: ``nc4``).
-  ``--local-dir``: Path to a local folder containing pre-downloaded IMERG V07
   daily NetCDF-4 files (``.nc4`` / ``.nc``) or 48 half-hourly HDF5 granules
   (``.RT-H5`` / ``.HDF5``) per day. Required when ``--source local`` is used.
-  ``--earthdata-username``: Optional NASA Earthdata username (supply secrets
   via ``EARTHDATA_TOKEN`` or ``EARTHDATA_PASSWORD`` environment variables or
   ``~/.netrc``).
-  ``--netrc-path``: Path to a custom ``.netrc`` file containing Earthdata
   credentials (default: ``~/.netrc``).
-  ``--cache-dir`` (or ``--local-cache``): Local folder used to stage files
   downloaded from NASA GES DISC. If omitted, a temporary folder is created and
   cleaned up automatically on exit.
-  ``--cleanup-cache``: Deletes each downloaded NetCDF file immediately after
   it is processed and removes ``--cache-dir`` on exit.
-  ``--batch-size``: Number of daily grids accumulated before each Zarr write
   (integer, default: ``30``).
-  ``--num-workers``: Number of dates downloaded or extracted in parallel
   (integer, default: ``4``). Keep between ``4`` and ``8`` when downloading
   from NASA GES DISC to avoid server rate limits.
-  ``--granule-workers``: Number of parallel threads used to read the 48
   half-hourly HDF5 files per day when using ``--source local`` with
   ``--local-format h5`` (integer, default: ``8``).
-  ``--overwrite``: Deletes the existing Zarr archive at ``--target-zarr`` and
   rebuilds it from scratch.
-  ``--in-place``: Overwrites the requested ``--start-date`` to ``--end-date``
   dates in-place inside an existing Zarr archive.
-  ``--extend-archive``: Extends an existing archive in place without reusing
   any pre-cached files; raises an error if ``--target-zarr`` does not already
   exist.

   .. note::
      ``--overwrite``, ``--in-place``, and ``--extend-archive`` are **pairwise
      mutually exclusive**; combining any two raises an error.
-  ``--gcp-project`` (or ``--project``): Google Cloud project ID used when
   writing to a ``gs://`` bucket (default: ``None``).
-  ``--gesdisc-url``: Custom HTTPS base URL for NASA GES DISC IMERG V07 daily
   files.

------------------------------------------
3. ECMWF ERA5-Land Daily Surface Archive
------------------------------------------

OpenHydroNet does **not** ship a standalone builder CLI for ERA5-Land. Instead,
a pre-built ``0.1°`` daily archive is hosted at
``gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr``,
derived from Copernicus Climate Change Service (C3S) Climate Data Store (CDS)
``reanalysis-era5-land`` (``DOI: 10.24381/cds.e2161bac``).

* **3D Zarr schema:** Every data variable has dimensions
  ``("time", "latitude", "longitude")`` on the canonical ``0.1°`` grid
  (``1801 × 3600``: ``latitude`` from ``-90.0`` to ``+90.0`` and ``longitude``
  from ``-180.0`` to ``+179.9``).
* **No 0.25° ERA5 fallback:** :py:class:`~openhydronet.multimet.timeseries_extractors.era5_land.ERA5LandExtractor`
  reads exclusively from a user-supplied ``0.1°`` ERA5-Land Zarr archive and
  **intentionally rejects** falling back to ``0.25°`` atmospheric ERA5 stores
  (such as WeatherBench 2 ERA5) to prevent silent model or resolution
  substitution.

All **39 exact ERA5-Land variables** (as defined in
``openhydronet.multimet.timeseries_extractors.config.PRODUCT_BANDS`` and
``product_metadata.json``):

.. list-table::
   :header-rows: 1
   :widths: 52 14 34

   * - Variable Name(s)
     - Unit
     - Description
   * - ``era5land_dewpoint_temperature_2m``, ``_min``, ``_max``
     - ``°C``
     - Daily mean, min, and max 2 m dew point temperature (3 variables)
   * - ``era5land_potential_evaporation_DEPRECATED``
     - ``mm``
     - Original ``potential_evaporation`` from ERA5-Land (1 variable)
   * - ``era5land_potential_evaporation_FAO_PENMAN_MONTEITH``
     - ``mm``
     - FAO Penman-Monteith potential evaporation computed from ERA5-Land inputs (1 variable)
   * - ``era5land_snow_depth_water_equivalent``, ``_min``, ``_max``
     - ``mm``
     - Daily mean, min, and max snow water equivalent (3 variables)
   * - ``era5land_surface_net_solar_radiation``, ``_min``, ``_max``
     - ``W/m2``
     - Daily mean, min, and max surface net solar radiation (3 variables)
   * - ``era5land_surface_net_thermal_radiation``, ``_min``, ``_max``
     - ``W/m2``
     - Daily mean, min, and max surface net thermal radiation (3 variables)
   * - ``era5land_surface_pressure``, ``_min``, ``_max``
     - ``kPa``
     - Daily mean, min, and max surface pressure (3 variables)
   * - ``era5land_temperature_2m``, ``_min``, ``_max``
     - ``°C``
     - Daily mean, min, and max 2 m air temperature (3 variables)
   * - ``era5land_total_precipitation``
     - ``mm``
     - Daily total precipitation (1 variable)
   * - ``era5land_u_component_of_wind_10m``, ``_min``, ``_max``
     - ``m/s``
     - Daily mean, min, and max 10 m U-wind component (3 variables)
   * - ``era5land_v_component_of_wind_10m``, ``_min``, ``_max``
     - ``m/s``
     - Daily mean, min, and max 10 m V-wind component (3 variables)
   * - ``era5land_volumetric_soil_water_layer_1``, ``_min``, ``_max``
     - ``m3/m3``
     - Daily mean, min, and max volumetric soil water, layer 1 (0–7 cm; 3 variables)
   * - ``era5land_volumetric_soil_water_layer_2``, ``_min``, ``_max``
     - ``m3/m3``
     - Daily mean, min, and max volumetric soil water, layer 2 (7–28 cm; 3 variables)
   * - ``era5land_volumetric_soil_water_layer_3``, ``_min``, ``_max``
     - ``m3/m3``
     - Daily mean, min, and max volumetric soil water, layer 3 (28–100 cm; 3 variables)
   * - ``era5land_volumetric_soil_water_layer_4``, ``_min``, ``_max``
     - ``m3/m3``
     - Daily mean, min, and max volumetric soil water, layer 4 (100–289 cm; 3 variables)

------------------------------------------
4. ECMWF IFS HRES (0.1° Archive vs. 0.25°)
------------------------------------------

OpenHydroNet also does not ship a standalone builder CLI for ECMWF IFS HRES.
For ``HRES`` time-series extraction (see :doc:`multimet_extractor`):

* **0.1° gridded Zarr archive (``--source archive``):** Supports user-supplied
  ``0.1°`` (``1801 × 3600``) daily forecast Zarr archives. Note that
  redistribution clearance is currently **pending** for the hosted ``0.1°``
  ``HRES`` staging snapshot on ``gs://open-multimet-public/``.
* **0.25° public CC-BY-4.0 fallback:** Use WeatherBench 2
  (``gs://weatherbench2/datasets/hres/2016-2022-0012-1440x721.zarr``,
  ``2016-01-01`` to ``2023-01-10``, solar/thermal radiation unavailable) via
  ``--source wb2`` / ``--source public`` and ECMWF Open Data
  (``gs://ecmwf-open-data``, ``2024-02-29`` to present; ``ssr``/``str``
  radiation from ``2024-03-06``) via ``--source open_data``. Public ``0.25°``
  feeds have a coverage gap from ``2023-01-11`` through ``2024-02-28``.

----------------------------------------------
What to Watch Out For (Common Questions)
----------------------------------------------

1. **Local Paths vs. Cloud Paths (** ``gs://`` **)**
   Any ``--target-zarr`` path that does not start with a URI scheme (such as
   ``./data/cpc.zarr`` or ``output/cpc.zarr``) is saved on your local computer.
   To write to Google Cloud Storage, always include ``gs://`` at the start of
   the path (for example, ``gs://<your-bucket>/cpc.zarr``).

2. **Disk Space During Large Downloads**
   Multi-year weather downloads require tens of gigabytes of temporary space.
   Pass ``--cleanup-cache`` when running ``build-cpc-archive`` or
   ``build-imerg-archive`` so temporary NetCDF files are deleted as soon as each
   batch is written to the Zarr store.

3. **Safe Incremental Updates (** ``--extend-archive`` **)**
   Pass ``--extend-archive`` when running ``build-cpc-archive`` or
   ``build-imerg-archive`` against an existing Zarr archive to append newly
   published days. It guarantees that the target store already exists, ignores
   any stale pre-cached files, allows up to 7 days of upstream publication lag
   at the end of the archive when ``--end-date`` is omitted, and enforces strict
   daily continuity with zero interior date gaps.

4. **Strict Data Integrity (No Silent Fallbacks)**

   * **No version mixing in IMERG:** ``build-imerg-archive`` accepts only
     **IMERG Version 07 (V07)** files (variable ``precipitation``). Legacy
     **Version 06 (V06)** files (``precipitationCal``) raise an error immediately
     so different calibration versions are never mixed.
   * **Complete 48-half-hour requirement for local IMERG HDF5 files:** When
     summing 48 half-hourly ``.RT-H5`` files for a day (``--local-format h5``),
     all 48 unique half-hour intervals must be present, and all 48 half-hours
     must be valid at a grid cell for that cell's daily total to be finite. If
     any half-hour is missing at a grid cell, that cell is set to ``NaN`` for
     the day rather than summing an incomplete day.
   * **Network or file errors stop the run:** If a file is missing, corrupted,
     or has unexpected coordinates/dimensions, the builder stops immediately
     with an error rather than writing empty or fallback data.

---------------------------------------
Third-Party Data Licenses & Attribution
---------------------------------------

These tools retrieve data directly from upstream public meteorological agencies.
Users are responsible for honoring each provider's license and attribution terms:

* **NOAA CPC Global Unified Daily Precipitation:** Provided by the NOAA Physical
  Sciences Laboratory (PSL), Boulder, Colorado, USA (U.S. Government public
  domain data).
* **NASA GPM IMERG Early Run V07 (** ``GPM_3IMERGDE.07`` **):** Distributed by
  NASA GES DISC under NASA's Earth Science Open Data Policy (Huffman et al.,
  2023; DOI year 2023; free NASA Earthdata Login required; cite the IMERG V07
  dataset DOI in published work).
* **Copernicus C3S ERA5-Land (** ``reanalysis-era5-land`` **):** Licensed
  under **CC BY 4.0** / Copernicus C3S License v1.2
  (``DOI: 10.24381/cds.e2161bac``; Muñoz Sabater, 2019). Neither the European
  Commission nor ECMWF is responsible for any use made of the data.
* **ECMWF IFS HRES:** ``0.25°`` ECMWF Open Data and WeatherBench 2 are licensed
  under **CC BY 4.0**; redistribution clearance for the hosted ``0.1°`` staging
  snapshot is pending. ECMWF accepts no liability for use of the data.
