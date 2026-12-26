==================================================
Extracting Static Attributes for Custom Watersheds
==================================================

To predict river flow in a watershed, OpenHydroNet needs a table of static watershed characteristics—such as area, elevation, slope, soil type, land cover, and long-term average climate.

If you are working with watersheds from the published `Caravan <https://www.nature.com/articles/s41597-023-01975-w>`_ dataset, those tables are already provided. If you want to run models on **your own watersheds**, the ``openhydronet.multimet.static_extractor`` package takes a map file of your watershed boundaries and creates a Caravan-compatible CSV table for you.

It calculates **216** Caravan-compatible attributes in total—195 HydroATLAS Level 12 attributes, 3 derived attributes (``basin_area``, ``area``, and ``area_fraction_used_for_aggregation``), and 18 ERA5-Land climate indices (14 stored indices plus 4 ``*_FAO_PM`` aliases)—using the same community datasets and methods used by Caravan (210 attributes are benchmarked against published Caravan ``ref_*`` columns: 195 HydroATLAS Level 12 + 1 derived ``area_fraction_used_for_aggregation`` = 196, plus 14 stored ERA5-Land climate indices):

* `HydroATLAS <https://www.hydrosheds.org/hydroatlas>`_ (BasinATLAS v10, Level 12) for geography, elevation, slope, soil, land cover, lakes, and human footprint.
* `ERA5-Land <https://cds.climate.copernicus.eu/>`_ (1981–2020) for long-term climate averages (precipitation, temperature, potential evaporation, aridity, moisture index, seasonality, snow fraction, and wet/dry spell frequency and duration).

-----------------
Before You Start
-----------------

Input File Requirements
^^^^^^^^^^^^^^^^^^^^^^^

* **File format:** A map file containing polygon boundaries for one or more watersheds in **GeoJSON** (``.geojson``), **Shapefile** (``.shp``), **GeoPackage** (``.gpkg``), or **GeoParquet** (``.parquet`` / ``.geoparquet``) format.
* **Coordinates:** A defined coordinate reference system (standard latitude and longitude ``EPSG:4326`` / WGS84, or any projected coordinate system, which is converted to ``EPSG:4326``).
* **Watershed ID column:** Each polygon must have a unique ID in the ``gauge_id`` column (or in the column passed via ``--id-column <column_name>``).

Reference Datasets
^^^^^^^^^^^^^^^^^^

You provide explicit paths or URIs for your local or cloud copies of HydroATLAS and ERA5-Land reference datasets (at least one ERA5 climate source is required):

* **HydroATLAS** (``--gdb-path`` or ``--gcs-gdb-uri``): Local path to ``BasinATLAS_v10.gdb``, ``BasinATLAS_v10_lev12.shp``, or a GeoParquet export downloadable or derived from `HydroSHEDS <https://www.hydrosheds.org/hydroatlas>`_. If you do not already have it on disk, pass ``--gcs-gdb-uri gs://open-multimet-public/ancillary-data/hydroatlas/BasinATLAS_v10.gdb`` and the tool downloads it into ``--gdb-path`` (~4.9 GB).
* **ERA5-Land Climate Data** (provide one or more):

  * **Pre-extracted basin timeseries** (``--era5-timeseries-zarr``): One or more local paths or ``gs://`` URIs pointing to basin-level ERA5-Land ``timeseries.zarr`` stores (checked first in ``auto`` mode when a basin ID exists in the store).
  * **Daily gridded ERA5-Land Zarr archive** (``--gridded-era5-uri``): Local path or ``gs://`` URI to a daily gridded ERA5-Land Zarr store (for example, ``gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr``). Streams daily slices directly without downloading the full archive.
  * **Precomputed Level 12 sub-basin tables** (``--era5-cache-dir`` / ``--gcs-era5-climate-uri``): Local folder or GCS prefix containing continental ``<continent>_climate_indices.txt`` JSONL files (for example, ``gs://open-multimet-public/ancillary-data/hydroatlas/era5_climate``).

* **Streaming Without Downloading** (``--no-download``) **and Required Parquet Layout:**

  * ESRI File Geodatabases (``.gdb``) are local random-access directories and **cannot be streamed directly** from Google Cloud Storage. When ``--no-download`` is set, ``--gcs-gdb-uri`` (or a local path) must point to Parquet/GeoParquet HydroATLAS data in one of two layouts:

    1. **Partitioned directory layout** (e.g., ``--gcs-gdb-uri gs://open-multimet-public/ancillary-data/hydroatlas``): contains ``hydro_atlas_lev12.parquet`` (Level 12 attributes keyed by ``HYBAS_ID``) and ``subpolygons/hybas_<continent>_lev12_v1c.geoparquet`` for each continent (``af``, ``ar``, ``as``, ``au``, ``eu``, ``gr``, ``na``, ``sa``, ``si``).
    2. **Single GeoParquet file** (e.g., ``--gcs-gdb-uri gs://<your-bucket>/ancillary-data/hydroatlas/BasinATLAS_v10_lev12.geoparquet``): converted once from the ``BasinATLAS_v10_lev12`` layer of ``BasinATLAS_v10.gdb``.

  * Alternatively, if you download files into a local cache directory during a run and want only newly downloaded files removed when the run finishes, add ``--clean-cache`` (pre-existing local files are never deleted).

Provenance and Schema of ``hybas`` Climate Tables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When using ``--era5-source hybas`` (or ``auto`` falling back to ``hybas``), the extractor reads continental newline-delimited JSON (JSONL) files named ``{af,ar,as,au,eu,gr,na,sa,si}_climate_indices.txt``. Each line is a JSON object for one HydroBASINS Level 12 sub-basin containing ``gauge_id`` (``hybas_<HYBAS_ID>``) and/or integer ``HYBAS_ID`` plus the 14 stored 1981–2020 Caravan climate indices (``p_mean``, ``pet_mean``, ``aridity``, ``moisture_index``, ``seasonality``, ``pet_mean_ERA5_LAND``, ``aridity_ERA5_LAND``, ``moisture_index_ERA5_LAND``, ``seasonality_ERA5_LAND``, ``frac_snow``, ``high_prec_freq``, ``high_prec_dur``, ``low_prec_freq``, and ``low_prec_dur``). The four ``*_FAO_PM`` columns are expanded automatically as exact aliases of the unsuffixed FAO-56 Penman–Monteith columns to yield all 18 Caravan climate columns.

These continental JSONL tables are precomputed offline from 1981–2020 ERA5-Land data and are **not** bundled inside the Python package. Users can stream them directly from ``gs://open-multimet-public/ancillary-data/hydroatlas/era5_climate`` (with ``--no-download``) or use ``--era5-source gridded`` with ``--gridded-era5-uri`` / ``--era5-source timeseries`` with ``--era5-timeseries-zarr`` for offline runs or very small/custom polygons. The maintenance module ``openhydronet.multimet.static_extractor.tools.regenerate_era5_climate_tables`` provides a floating-point rounding normalizer CLI for existing JSONL/CSV/Parquet climate tables along with library helpers for updating subdataset tables (it is not an end-to-end generator from raw ERA5-Land archives).

Choosing ``--era5-source``
^^^^^^^^^^^^^^^^^^^^^^^^^^

``--era5-source`` is optional and defaults to ``auto``. You may specify ``auto``, a single source (``timeseries``, ``hybas``, or ``gridded``), or a comma-separated priority list (for example, ``timeseries,gridded,hybas``):

.. list-table::
   :widths: 22 42 12 24
   :header-rows: 1

   * - Option
     - How It Works
     - Speed
     - When to Use It
   * - ``--era5-source auto`` *(default)*
     - Resolves per catchment in order: ``timeseries`` (if the basin exists in ``--era5-timeseries-zarr``) -> ``hybas`` -> ``gridded``. Add ``--prefer-gridded-over-hybas`` to switch the order to ``timeseries`` -> ``gridded`` -> ``hybas``.
     - Fast
     - **Recommended default.** Automatically selects the fastest configured source for each watershed.
   * - ``--era5-source timeseries``
     - Computes all 18 1981–2020 Caravan climate indices from pre-extracted basin-level daily time series in ``--era5-timeseries-zarr``.
     - Very fast
     - Best when basin-level Caravan/MultiMet ERA5-Land ``timeseries.zarr`` stores already cover your gauges.
   * - ``--era5-source hybas``
     - Area-weights precomputed 1981–2020 climate summaries (including both FAO-56 PM and ``*_ERA5_LAND`` columns) from overlapping HydroATLAS Level 12 sub-basins.
     - Fast
     - Best when you have precomputed continental ``<continent>_climate_indices.txt`` tables and watersheds roughly 100 km² or larger.
   * - ``--era5-source gridded``
     - Reads 40 years (1981–2020) of daily ERA5-Land weather grids from ``--gridded-era5-uri`` over your exact polygon boundary and computes all 18 indices from scratch.
     - Slower (several seconds per basin)
     - Best for offline runs without ``hybas`` tables, very small catchments, or custom non-sub-basin boundaries.

------------------
Command-Line Usage
------------------

1. Extract Attributes for One File (``extract-caravan-static``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``extract-caravan-static`` when you have a single file of watershed polygons and want a single CSV table of attributes.

.. code-block:: bash

   # Default 'auto' mode with pre-extracted timeseries Zarr + daily gridded fallback
   extract-caravan-static \
       --input /path/to/watershed_polygons.geojson \
       --output /path/to/extracted_caravan_attributes.csv \
       --gdb-path /path/to/BasinATLAS_v10.gdb \
       --era5-timeseries-zarr /path/to/ERA5_LAND/timeseries.zarr \
       --gridded-era5-uri gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr \
       --prefer-gridded-over-hybas

   # Using local HydroATLAS and precomputed Level 12 sub-basin climate tables
   extract-caravan-static \
       --input /path/to/watershed_polygons.geojson \
       --output /path/to/extracted_caravan_attributes.csv \
       --gdb-path /path/to/BasinATLAS_v10.gdb \
       --era5-source hybas \
       --era5-cache-dir /path/to/era5_climate

   # Streaming Parquet HydroATLAS and climate tables in memory from GCS
   extract-caravan-static \
       --input /path/to/watershed_polygons.geojson \
       --output /path/to/extracted_caravan_attributes.csv \
       --gcs-gdb-uri gs://open-multimet-public/ancillary-data/hydroatlas \
       --era5-source hybas \
       --gcs-era5-climate-uri gs://open-multimet-public/ancillary-data/hydroatlas/era5_climate \
       --no-download

   # Explicit priority list, custom ID column, and 8 CPU cores
   extract-caravan-static \
       --input /path/to/basins.shp \
       --output /path/to/attributes.csv \
       --gdb-path /path/to/BasinATLAS_v10.gdb \
       --era5-source timeseries,gridded,hybas \
       --era5-timeseries-zarr /path/to/ERA5_LAND/timeseries.zarr \
       --gridded-era5-uri /path/to/daily_surface.zarr \
       --era5-cache-dir /path/to/era5_climate \
       --id-column station_id \
       --workers 8

2. Extract Attributes for Many Folders at Once (``extract-caravan-static-batch``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``extract-caravan-static-batch`` when you have multiple dataset folders containing watershed boundary files and want to process all of them in a single run.

.. code-block:: bash

   # Process all dataset folders inside a parent folder and save combined outputs
   extract-caravan-static-batch \
       --parent-dir /path/to/watershed_folders/ \
       --output-dir /path/to/output_attributes/ \
       --gdb-path /path/to/BasinATLAS_v10.gdb \
       --era5-source auto \
       --era5-timeseries-zarr /path/to/ERA5_LAND/timeseries.zarr \
       --era5-cache-dir /path/to/era5_climate \
       --workers 16 \
       --combine

   # Process a specific list of folders using daily gridded ERA5-Land
   extract-caravan-static-batch \
       --input-dirs /data/shapes/camels /data/shapes/camelsaus /data/shapes/lamah \
       --output-dir /path/to/output_attributes/ \
       --gdb-path /path/to/BasinATLAS_v10.gdb \
       --era5-source gridded \
       --gridded-era5-uri /path/to/daily_surface.zarr \
       --workers 16

3. Complete CLI Reference
^^^^^^^^^^^^^^^^^^^^^^^^^

Shared HydroATLAS, ERA5, GCS, and Execution Flags
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both ``extract-caravan-static`` and ``extract-caravan-static-batch`` accept the following shared flags:

.. list-table::
   :widths: 26 18 12 44
   :header-rows: 1

   * - Flag
     - Required?
     - Default
     - What It Does
   * - ``--gdb-path``, ``-g``
     - Required unless ``--no-download``
     - ``None``
     - Local path to ``BasinATLAS_v10.gdb``, shapefile, or GeoParquet file.
   * - ``--era5-source``
     - No
     - ``auto``
     - ERA5 climate source or priority order: ``auto``, ``timeseries``, ``hybas``, ``gridded``, or a comma-separated list (e.g., ``timeseries,gridded,hybas``).
   * - ``--prefer-gridded-over-hybas``
     - No
     - Disabled
     - In ``auto`` mode, prioritize ``gridded`` ahead of ``hybas`` (``timeseries -> gridded -> hybas``). Requires ``--gridded-era5-uri``.
   * - ``--era5-timeseries-zarr``
     - Required if ``timeseries``
     - ``None``
     - One or more local paths or ``gs://`` URIs to pre-extracted basin-level ``ERA5_LAND/timeseries.zarr`` stores.
   * - ``--era5-cache-dir``
     - Required if ``hybas`` (unless ``--no-download``)
     - ``None``
     - Local folder where continental ERA5 climate JSONL tables (``<continent>_climate_indices.txt``) are stored.
   * - ``--gridded-era5-uri``
     - Required if ``gridded`` or ``--prefer-gridded-over-hybas``
     - ``None``
     - GCS URI or local path to the daily gridded ERA5-Land Zarr dataset.
   * - ``--gcs-gdb-uri``
     - Required if ``--no-download`` without ``--gdb-path``
     - ``None``
     - GCS URI for HydroATLAS data. Downloaded into ``--gdb-path`` by default, or streamed in memory from Parquet/GeoParquet when ``--no-download`` is set.
   * - ``--gcs-era5-climate-uri``
     - Required if ``hybas`` with ``--no-download``
     - ``None``
     - GCS URI for continental ERA5 climate tables. Downloaded into ``--era5-cache-dir`` by default, or streamed in memory when ``--no-download`` is set.
   * - ``--no-download``
     - No
     - Disabled
     - Stream Parquet/GeoParquet HydroATLAS and ERA5 data directly from GCS in memory without downloading files to local disk.
   * - ``--id-column``, ``--id-col``
     - No
     - ``gauge_id``
     - Name of the column in your input file holding the unique watershed ID.
   * - ``--workers``, ``-w``
     - No
     - ``1``
     - Number of parallel CPU worker processes.
   * - ``--min-overlap-threshold``
     - No
     - ``0.0``
     - Minimum overlap area in km² required for a sub-basin fragment to be included (unless the watershed covers more than 50% of that sub-basin).
   * - ``--clean-cache``
     - No
     - Disabled
     - Delete only files and directories newly downloaded into ``--gdb-path`` and ``--era5-cache-dir`` (plus ``--staging-dir`` in ``extract-caravan-static-batch``) during this run; pre-existing local files are preserved.
   * - ``--verbose``, ``-v``
     - No
     - Disabled
     - Print detailed debug and progress messages.

Single-File Flags (``extract-caravan-static``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 26 18 12 44
   :header-rows: 1

   * - Flag
     - Required?
     - Default
     - What It Does
   * - ``--input``, ``-i``
     - **Yes**
     - —
     - Path to your input watershed boundary file (``.geojson``, ``.shp``, ``.gpkg``, ``.parquet``, or ``.geoparquet``).
   * - ``--output``, ``-o``
     - **Yes**
     - —
     - Path where the output CSV file will be saved.

Batch-Specific Flags (``extract-caravan-static-batch``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You must provide at least one of ``--parent-dir``, ``--input-dirs``, or ``--input-files``, and at least one ERA5 climate source.

.. list-table::
   :widths: 26 18 12 44
   :header-rows: 1

   * - Flag
     - Required?
     - Default
     - What It Does
   * - ``--parent-dir``, ``-p``
     - One input flag required
     - —
     - One or more parent folders (local path or ``gs://...``) containing dataset subfolders of watershed files.
   * - ``--input-dirs``, ``-d``
     - One input flag required
     - —
     - Space-separated list of specific dataset folders to process.
   * - ``--input-files``, ``-f``
     - One input flag required
     - —
     - Space-separated list of specific polygon files (``.shp``, ``.geojson``, ``.gpkg``, ``.parquet``, ``.geoparquet``) to process.
   * - ``--output-dir``, ``-o``
     - **Yes**
     - —
     - Local folder or GCS (``gs://...``) path where output files will be written.
   * - ``--staging-dir``
     - Required for ``gs://`` inputs/outputs
     - ``None``
     - Local folder used to stage downloaded input shapefiles or output CSVs when reading from or writing to ``gs://`` paths.
   * - ``--combine``
     - No
     - Disabled
     - Also save a merged ``attributes_caravan_combined.csv`` across all processed datasets (and ``attributes_combined.parquet`` when paired with ``--partition-outputs``).
   * - ``--partition-outputs``, ``-P``
     - No
     - Disabled
     - Write separate HydroATLAS, Caravan climate, and Parquet tables (``attributes_hydroatlas_<dataset>.csv``, ``attributes_caravan_<dataset>.csv``, ``attributes_<dataset>.parquet``) per dataset subfolder.
   * - ``--gcs-output-uri``
     - No
     - ``None``
     - Optional GCS destination where finished files are uploaded after saving locally in ``--output-dir``.
   * - ``--no-resume``
     - No
     - Disabled
     - Re-run and overwrite datasets even if their output files already exist in ``--output-dir`` (by default, completed datasets are skipped).
   * - ``--clean-staging``
     - No
     - Disabled
     - Delete only files and directories newly created in ``--staging-dir`` during the batch run (pre-existing local files are preserved).
   * - ``--no-progress``
     - No
     - Disabled
     - Turn off interactive progress bars.

------------------
Using It in Python
------------------

Extract Attributes from a File to a DataFrame and CSV
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from openhydronet.multimet.static_extractor import StaticAttributesExtractor

   extractor = StaticAttributesExtractor(
       gdb_path="/path/to/BasinATLAS_v10.gdb",
       era5_source="auto",
       era5_timeseries_zarr="/path/to/ERA5_LAND/timeseries.zarr",
       gridded_era5_uri="/path/to/daily_surface.zarr",
   )
   df = extractor.extract_attributes_from_file(
       input_path="basins.geojson",
       output_csv_path="caravan_attributes.csv",
       id_column="gauge_id",
   )
   print(df.head())

Extract Attributes for a Single Polygon and Inspect the Registry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   import shapely.geometry
   from openhydronet.multimet.static_extractor import (
       ATTRIBUTE_REGISTRY,
       StaticAttributesExtractor,
       get_attribute_definition,
       to_physical_units,
   )

   extractor = StaticAttributesExtractor(
       gdb_path="/path/to/BasinATLAS_v10.gdb",
       era5_source="gridded",
       gridded_era5_uri="/path/to/daily_surface.zarr",
   )

   # Polygon coordinates in (longitude, latitude)
   polygon = shapely.geometry.Polygon([
       [-86.9, 40.4],
       [-86.8, 40.4],
       [-86.8, 40.5],
       [-86.9, 40.5],
       [-86.9, 40.4],
   ])

   result = extractor.extract_attributes_for_polygon(
       polygon,
       catchment_id="my_basin_01",
   )

   attrs = result.attributes
   print("Drainage Area (km²):", result.area_km2)
   print("Mean Elevation (m):", attrs["ele_mt_sav"])

   # Inspect explicit attribute metadata from ATTRIBUTE_REGISTRY
   defn = get_attribute_definition("tmp_dc_syr")
   print(defn.name, defn.native_unit, "->", defn.physical_unit, "x", defn.scale)
   print("Registered attributes:", len(ATTRIBUTE_REGISTRY))

   # Convert HydroATLAS-encoded values (e.g., °C × 10) to physical units
   physical = to_physical_units(attrs)  # or result.physical_units()
   print("Mean Temperature (°C):", physical["tmp_dc_syr"])

Compute Climate Indices from Basin ERA5-Land Timeseries Zarr
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from openhydronet.multimet.static_extractor import ERA5TimeseriesZarrLoader

   loader = ERA5TimeseriesZarrLoader("/path/to/ERA5_LAND/timeseries.zarr")
   if loader.has_basin("camels_01013500"):
       metrics = loader.get_metrics_for_basin(
           "camels_01013500", baseline_years=(1981, 2020)
       )
       print("Mean precip (mm/day):", metrics["p_mean"])
       print("Aridity (FAO-56 PM):", metrics["aridity"])

Update Static Attributes Inside a Local Zarr Store
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   extractor.append_attributes_to_zarr(
       master_zarr_path="/data/multimet/caravan.zarr",
       basin_id="my_basin_01",
       attributes=attrs,
   )

.. note::
   ``append_attributes_to_zarr`` operates on an existing **local** Zarr store path (remote ``gs://`` URIs are not written directly), requires ``basin_id`` to already exist in the store's ``basin`` coordinate, and updates only the 1D ``caravan_<attr>`` static attribute arrays in-place without rewriting dynamic timeseries arrays.

-------------------------------------------------------------------------------------------
Checking Results Against Published Caravan Data (``python -m benchmarks.static_extractor``)
-------------------------------------------------------------------------------------------

To compare extracted attributes against published Caravan values across reference basins, run the repo-only benchmark module ``python -m benchmarks.static_extractor`` from a repository checkout (see :doc:`benchmarks` for all flags and output files):

.. code-block:: bash

   python -m benchmarks.static_extractor \
       --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_500.parquet \
       --gdb-path /path/to/BasinATLAS_v10.gdb \
       --era5-source hybas \
       --era5-cache-dir /path/to/era5_climate \
       --workers 14 \
       -o /path/to/benchmark_results/

---------------------------------------
Third-Party Data Licenses & Attribution
---------------------------------------

OpenHydroNet does not bundle or redistribute third-party hydrography, elevation, meteorological, or reanalysis datasets (aside from a tiny 5-basin unit-test fixture under ``openhydronet/multimet/tests/test_data/``). Users must download raw datasets directly from their upstream providers and comply with their licenses:

* **HydroSHEDS / HydroBASINS / HydroRIVERS** (Lehner et al., 2008; Lehner & Grill, 2013): Freely available for scientific, educational, and commercial use under the HydroSHEDS License Agreement (and CC BY 4.0 for newer v2 products), with redistribution of raw datasets subject to the dataset terms at `hydrosheds.org <https://www.hydrosheds.org/>`_.
* **HydroATLAS** (Linke et al., 2019): Licensed under **CC BY 4.0** (scientific, educational, and commercial use permitted with attribution). Obtain raw data directly from `hydrosheds.org/hydroatlas <https://www.hydrosheds.org/hydroatlas>`_.
* **MERIT Hydro** (Yamazaki et al., 2019): Subject to **CC BY-NC 4.0 / ODbL 1.0** license terms. Programmatic downloads via Google Earth Engine are additionally subject to the Google Earth Engine Terms of Service.
* **MERIT-Basins** (Lin et al., 2019): Licensed under **CC BY-NC-SA 4.0**. Obtain raw data directly from `reachhydro.org <https://www.reachhydro.org/home/params/merit-basins>`_.
* **Copernicus ERA5-Land** (Muñoz Sabater et al., 2021): Licensed under **CC BY 4.0** (migrated by ECMWF / Copernicus Climate Data Store in July 2025; attribution required; neither the European Commission nor ECMWF is responsible for any use made of the data).
* **Caravan & SoilGrids1km** (Kratzert et al., 2023, *Scientific Data*, **CC BY 4.0**; SoilGrids1km by Hengl et al., 2014, incorporated via HydroATLAS): Attribution required under CC BY 4.0 for Caravan; refer to `soilgrids.org <https://soilgrids.org/>`_ and the HydroATLAS documentation for SoilGrids1km source-layer terms.
