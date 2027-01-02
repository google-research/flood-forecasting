=====================
Catchment Delineation
=====================

This guide explains how to create watershed boundary polygons and calculate drainage areas (:math:`\text{km}^2`) for streamflow gauges using the ``delineate-catchment`` tool.

--------
Overview
--------

To extract weather forcing data (MultiMet) or static catchment attributes (Caravan) for a new streamflow gauge, you first need the **polygon boundary** of the land area that drains into that gauge.

Given the latitude and longitude of a river gauge, ``delineate-catchment`` supports 90-meter (3-arc-second) D8 flow-direction maps (HydroSHEDS 90m and MERIT-Hydro 90m) as well as optional vector and hybrid hydrography modes (CC-BY-4.0 RiverATLAS v1.0 / HydroRIVERS / HydroBASINS / MERIT-Basins). In D8 raster mode, it produces a polygon in three steps:

1. **Snaps to the river channel:** Gauge coordinates recorded by water agencies are often a few hundred meters away from the center of the river on a digital map. The tool searches nearby 90-meter grid cells (about ``1.1 km`` by default) to place the point directly on the river channel. If you also know the approximate drainage area of the gauge (``--expected-area`` or ``--area-col``), the tool searches up to ``7.2 km`` around the point to find the specific river channel matching that area.
2. **Traces upstream water flow:** Each 90-meter pixel in a flow-direction map records which of its 8 neighboring pixels water flows into. Starting from the snapped river point, the tool follows water flow backward (upstream) through every pixel that drains into the gauge. If a large river crosses from one 5°×5° map tile into neighboring tiles, the tool loads those tiles automatically so rivers are never cut off at tile borders.
3. **Saves the polygon:** All upstream pixels are combined into a single boundary polygon and saved as a **GeoJSON**, **GeoParquet**, or **ESRI Shapefile** with cell-center snapped coordinates and the calculated drainage area in square kilometers (:math:`\text{km}^2`).

-----------------
Data Requirements
-----------------

Before running ``delineate-catchment`` in ``dem`` or ``hybrid`` mode, you need a folder (local or on Google Cloud Storage ``gs://``) containing 90-meter (3-arc-second) D8 flow-direction map tiles saved as 5°×5° NumPy (``.npy``) files (such as ``n35w090.npy``).

* **If you already have a folder or GCS bucket of 5°×5° .npy tiles:** Pass that folder directly with ``--tiles-dir /path/to/tiles_5deg`` (or ``--gcs-uri gs://... --cache-dir /tmp/tile_cache``).
* **If you need to download upstream hydrography datasets:** Run ``download-hydrography --list`` to inspect supported datasets and license terms (including CC-BY-4.0 RiverATLAS v1.0, HydroSHEDS v1 90 m D8 flow-direction GeoTIFFs, GEOGLOWS v2, and local archive installers for MERIT-Basins / GloFAS v4). A public mirror of CC-BY-4.0 RiverATLAS v1.0 is also hosted at ``gs://open-multimet-public/ancillary-data/hydroatlas/riveratlas/`` (explicit opt-in; see ``NOTICE`` for attribution). For HydroSHEDS v1 90 m D8 tiles, download the continental GeoTIFFs with ``download-hydrography --dataset hydrosheds-dir-3s ...`` and then slice them into 5°×5° ``.npy`` tiles with ``slice-continental-dems``.
* **If you are starting from raw HydroSHEDS or MERIT GeoTIFF files:** Run the registered ``slice-continental-dems`` CLI once to slice continental ``.tif`` files into 5°×5° ``.npy`` tiles:

.. code-block:: bash

   slice-continental-dems \
     --input-tifs /path/to/raw_hydrosheds_tifs/*.tif \
     --output-dir /path/to/tiles_5deg

* **If you want MERIT-Hydro 90m tiles (60°S to 90°N) via Google Earth Engine:** Authenticate Application Default Credentials first with ``gcloud auth application-default login`` (using an Earth Engine–enabled Google Cloud project), then run ``download-merit-d8-tiles`` with one of the three required selection flags (``--tiles``, ``--reference-tiles-dir``, or ``--bbox`` in ``MIN_LON MIN_LAT MAX_LON MAX_LAT`` order), and pass ``--dem merit_hydro_90m`` to ``delineate-catchment`` when using the downloaded tiles:

.. code-block:: bash

   download-merit-d8-tiles \
     --output-dir /path/to/merit_tiles_5deg \
     --ee-project <your-gee-project> \
     --bbox -90 35 -80 45

-----------
Quick Start
-----------

1. Delineate a Single Gauge
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run ``delineate-catchment`` with ``--lat``, ``--lon``, ``--tiles-dir``, and an output file ``-o``:

.. code-block:: bash

   delineate-catchment \
     --lat 39.6828 \
     --lon -88.7729 \
     --id my_gauge_01 \
     --expected-area 480.0 \
     --tiles-dir /path/to/tiles_5deg \
     -o basin.geojson \
     --pretty

.. tip::
   Whenever your water agency provides a published drainage area for a gauge, pass it with ``--expected-area`` (in :math:`\text{km}^2`). This helps snap the point to the main river rather than a small nearby creek.

2. Hybrid Vector-Guided and Pure Vector Modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass ``--mode hybrid`` to snap onto a vector river reach before running 90-meter D8 routing, or pass ``--mode ridgeline``, ``--mode exact_pour_point``, or ``--mode unit_catchment`` for vector unit-catchment delineation:

.. code-block:: bash

   # Hybrid HydroRIVERS reach snap + 90m HydroSHEDS D8 routing
   delineate-catchment \
     --lat 39.6828 \
     --lon -88.7729 \
     --id my_gauge_01 \
     --dem hydrosheds_90m \
     --mode hybrid \
     --tiles-dir /path/to/tiles_5deg \
     --hydrorivers-shp /path/to/HydroRIVERS_v10.shp \
     -o basin_hybrid.geojson \
     --pretty

   # MERIT-Basins exact pour-point vector delineation
   delineate-catchment \
     --lat 64.8378 \
     --lon -147.7164 \
     --id AK_01 \
     --dem merit_hydro_90m \
     --mode exact_pour_point \
     --merit-rivers-dir /path/to/merit_basins/rivers \
     --merit-catchments-dir /path/to/merit_basins/catchments \
     -o basin_merit.geojson \
     --pretty

3. Delineate a Table of Gauges (CSV or Parquet)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you have many gauges, put them in a CSV or Parquet file (for example, ``gauges.csv``):

.. code-block:: text

   gauge_id,latitude,longitude,area_km2
   camels_01013500,47.2374,-68.5826,2252.7
   camels_03335500,40.4172,-86.8858,18821.0

Then run ``delineate-catchment`` with ``--csv`` and ``--workers`` to process multiple gauges at the same time:

.. code-block:: bash

   delineate-catchment \
     --csv gauges.csv \
     --area-col area_km2 \
     --tiles-dir /path/to/tiles_5deg \
     --workers 8 \
     -o basins.geoparquet

4. Save in Standard Caravan Folder Layout
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If your ``gauge_id`` values follow the Caravan naming style ``<subdataset>_<id>`` (such as ``camels_01013500`` or ``grdc_6340110``), add ``--preserve-caravan-dirs`` and ``--output-dir``. This saves the polygons into the folder structure expected by Caravan and MultiMet tools:

.. code-block:: bash

   delineate-catchment \
     --csv gauges.csv \
     --area-col area_km2 \
     --tiles-dir /path/to/tiles_5deg \
     --output-dir /path/to/caravan_dataset \
     --preserve-caravan-dirs \
     --format all \
     --workers 8

This creates:

.. code-block:: text

   /path/to/caravan_dataset/
   └── shapefiles/
       └── camels/
           ├── camels_basin_shapes.geoparquet
           ├── camels_basin_shapes.geojson
           ├── camels_basin_shapes.shp
           ├── camels_basin_shapes.shx
           ├── camels_basin_shapes.dbf
           ├── camels_basin_shapes.prj
           └── camels_basin_shapes.cpg

5. Read Map Tiles from Google Cloud Storage
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If your 5°×5° ``.npy`` tiles are stored in a ``gs://`` bucket, provide both ``--gcs-uri`` and a local ``--cache-dir`` where downloaded tiles can be stored temporarily. Add ``--clean-cache`` if you want those downloaded files deleted automatically when the command finishes:

.. code-block:: bash

   delineate-catchment \
     --csv gauges.csv \
     --area-col area_km2 \
     --gcs-uri gs://your-bucket/tiles_5deg \
     --cache-dir /tmp/dem_tile_cache \
     --clean-cache \
     --workers 8 \
     -o basins.geoparquet

6. Use from Python
^^^^^^^^^^^^^^^^^^

You can also run D8 delineation, hybrid delineation, and 3-arc-second elevation sampling directly from Python:

.. code-block:: python

   import numpy as np
   from openhydronet.multimet.catchment_delineation import (
       DemDelineator,
       ElevationTiles,
       RiverNetwork,
       delineate_hybrid,
   )

   delineator = DemDelineator(tiles_dir="/path/to/tiles_5deg")
   feature = delineator.delineate(
       lat=39.6828,
       lon=-88.7729,
       catchment_id="my_gauge_01",
       expected_area_km2=480.0,  # optional expected area in km²
   )
   print("Gauge ID:", feature["properties"]["catchment_id"])
   print("Area (km²):", feature["properties"]["area_km2"])

   network = RiverNetwork.from_hydrorivers("/path/to/HydroRIVERS_v10.shp")
   hybrid_feature = delineate_hybrid(
       dem=delineator,
       network=network,
       lat=39.6828,
       lon=-88.7729,
       catchment_id="my_gauge_01",
   )

   elev_tiles = ElevationTiles("/path/to/elevation_tiles_5deg")
   elevations_m = elev_tiles.sample(
       np.array([39.6828]), np.array([-88.7729])
   )

``ElevationTiles`` reads user-supplied ``6000×6000`` ``.npy`` elevation grids in metres using the same 5° tile filenames (such as ``n35w090.npy``).

-----------------------
What to Watch Out For
-----------------------

Please keep these six points in mind when running the tool:

1. **You must supply all file paths yourself (no hidden defaults)**
   The tool never guesses file locations and never falls back to hidden paths. You must always provide the path to your map tiles (``--tiles-dir`` or ``--gcs-uri`` + ``--cache-dir``) and your output path (``-o`` or ``--output-dir``).

2. **Gauges on wide rivers benefit from an expected area hint** (``--expected-area`` or ``--area-col``)
   On a 90-meter grid, a wide river (like the Danube, Mississippi, or Amazon) is many pixels wide. A gauge coordinate near the riverbank can sit closer to a tiny creek on the bank than to the center of the main river.

   * Passing ``--expected-area`` (or ``--area-col`` for CSV tables) tells the tool to find the nearby channel whose drainage area is within ``±50%`` (configurable via ``--area-tolerance``) of the expected area.
   * **Loud failure if no river matches:** If you provide an expected area and no river within ``~7.2 km`` matches that area, the tool **will not guess or output a wrong polygon**. It logs a ``[AREA HINT FAILURE]`` error and refuses to produce a polygon for that gauge.

3. **DEM-only flags in hybrid and vector modes**
   The flags ``--workers > 1``, ``--expected-area``, ``--area-col``, ``--area-tolerance``, and ``--snap-window`` apply only to pure D8 raster mode (``--mode dem``). In ``hybrid``, ``ridgeline``, ``exact_pour_point``, and ``unit_catchment`` modes, those flags are ignored with a warning.

4. **Latitude limits** (``56°S`` to ``60°N`` for HydroSHEDS; ``60°S`` to ``90°N`` for MERIT-Hydro)
   The 90-meter HydroSHEDS flow-direction maps (``--dem hydrosheds_90m``) cover latitudes from ``56°S`` to ``60°N`` (``-56`` to ``60`` decimal degrees). For high-latitude basins north of ``60°N`` (such as northern Scandinavia, Alaska, northern Canada, or Siberia), pass ``--dem merit_hydro_90m`` with MERIT-Hydro tiles (``60°S`` to ``90°N``).

   * If a gauge or its upstream headwaters cross outside the selected dataset's coverage bounds, the tool stops rather than truncating the watershed. In batch runs, these basins are recorded with ``status: "MISSING_DATA: ..."`` and ``geometry: null``.

5. **All upstream map tiles must be present**
   Large rivers can start hundreds of kilometers away from the gauge and cross several 5°×5° map tiles. If your ``--tiles-dir`` has the tile for the gauge location but is missing an upstream tile that flows into that river, the tool stops and raises an error instead of returning a chopped-off polygon.

6. **Coordinate order, cell-center coordinates, and area calculation**

   * **Coordinates:** Always use standard decimal degrees (``EPSG:4326`` / WGS84) with **latitude first** (``-56`` to ``60`` for HydroSHEDS; ``-60`` to ``90`` for MERIT-Hydro) and **longitude second** (``-180`` to ``180``). Output pour-point coordinates in ``delineate-catchment`` are cell-center coordinates of the snapped pixel.
   * **Drainage areas:** All area inputs (``--expected-area``, ``--area-col``) and outputs (``area_km2``, ``area``) are in **square kilometers** (:math:`\text{km}^2`). Note that D8 pixel-area integration uses a ``111 km/deg`` spherical latitude scaling, which agrees with WGS84 ellipsoidal geodesic area (``geodesic_area_km2``) to within about 1.2% (slightly low at mid and high latitudes).

------------------------------
Command-Line Arguments (CLI)
------------------------------

All arguments for ``delineate-catchment`` (also runnable as ``python -m openhydronet.multimet.catchment_delineation``) are listed below by group.

Coordinate Input Options
^^^^^^^^^^^^^^^^^^^^^^^^

-  ``--lat`` *(float, default: None)*: Latitude of a single river gauge or outlet point in decimal degrees (e.g., ``39.6828``). Must be used together with ``--lon``.
-  ``--lon`` *(float, default: None)*: Longitude of a single river gauge or outlet point in decimal degrees (e.g., ``-88.7729``). Must be used together with ``--lat``.
-  ``--id`` *(string, default: None)*: Custom name or gauge ID when running a single point with ``--lat`` and ``--lon`` (e.g., ``my_gauge_01``). If omitted, an ID is generated automatically from the coordinates.
-  ``--coords`` *(one or more strings, default: None)*: Space-separated ``"lat,lon"`` coordinate pairs for running a few points without creating a CSV file (e.g., ``--coords "39.68,-88.77" "40.42,-86.89"``).
-  ``--csv`` *(path or gs:// URI, default: None)*: Path to a CSV or Parquet file containing gauge coordinates, or a Caravan directory containing ``attributes/`` tables.
-  ``--lat-col`` *(string, default: auto-detected)*: Name of the latitude column in your ``--csv`` file. You only need this if your column is not named ``latitude``, ``lat``, ``gauge_lat``, ``caravan:gauge_lat``, ``outlet_lat``, or ``pour_point_lat``.
-  ``--lon-col`` *(string, default: auto-detected)*: Name of the longitude column in your ``--csv`` file. You only need this if your column is not named ``longitude``, ``lon``, ``long``, ``lng``, ``gauge_lon``, ``caravan:gauge_lon``, ``outlet_lon``, or ``pour_point_lon``.
-  ``--id-col`` *(string, default: auto-detected)*: Name of the gauge ID column in your ``--csv`` file. You only need this if your column is not named ``gauge_id``, ``catchment_id``, ``station_id``, ``hybas_id``, ``id``, or ``caravan:gauge_id``.
-  ``--workers``, ``-w`` *(int, default: 1)*: Number of CPU processes to run in parallel during ``--mode dem`` batch runs (ignored with a warning in hybrid/vector modes).

Map Tile, Dataset, Vector & River Snapping Options
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

-  ``--dem`` *(string, default: hydrosheds_90m)*: DEM flow-direction dataset identifier or alias: ``hydrosheds_90m`` (``56°S`` to ``60°N``) or ``merit_hydro_90m`` (``60°S`` to ``90°N``).
-  ``--mode`` *(choice: dem, hybrid, ridgeline, exact_pour_point, unit_catchment; default: dem)*: Delineation mode: ``dem`` (pure 90 m D8 flow-direction), ``hybrid`` (vector reach snap + 90 m D8), ``ridgeline`` (dissolved upstream unit catchments), ``exact_pour_point`` (upstream unit catchments + clipped outlet unit), or ``unit_catchment`` (local unit polygon).
-  ``--tiles-dir`` *(path or gs:// URI, default: None)*: Folder containing the 5°×5° ``.npy`` flow-direction tiles. Required for ``dem`` and ``hybrid`` modes unless ``--gcs-uri`` is provided. If you pass a ``gs://`` URI to ``--tiles-dir``, you must also specify ``--cache-dir``.
-  ``--gcs-uri`` *(gs:// URI, default: None)*: Google Cloud Storage folder containing the 5°×5° ``.npy`` flow-direction tiles. Must be paired with ``--cache-dir``.
-  ``--cache-dir`` *(local path, default: None)*: Local folder where tiles downloaded from Google Cloud Storage are saved. Required whenever ``--gcs-uri`` is used or when ``--tiles-dir`` points to a ``gs://`` path.
-  ``--riveratlas-path``, ``--hydrorivers-shp`` *(path, default: None)*: Explicit path to CC-BY-4.0 RiverATLAS v1.0 (``.gpkg``, ``.geoparquet``, ``.parquet``, ``.gdb``, ``.shp``, or directory of regional shapefiles) or ``HydroRIVERS_v10.shp`` (for HydroSHEDS ``hybrid`` and vector modes).
-  ``--hydrobasins-dir`` *(path, default: None)*: Explicit directory containing HydroBASINS Level 12 shapefiles (for HydroSHEDS ``ridgeline``, ``exact_pour_point``, and ``unit_catchment`` modes).
-  ``--merit-rivers-dir`` *(path, default: None)*: Explicit directory containing MERIT-Basins ``riv_pfaf_*.shp`` files (for MERIT-Hydro ``hybrid`` and vector modes).
-  ``--merit-catchments-dir`` *(path, default: None)*: Explicit directory containing MERIT-Basins ``cat_pfaf_*.shp`` files (for MERIT-Hydro ``ridgeline``, ``exact_pour_point``, and ``unit_catchment`` modes).
-  ``--snap-window`` *(int, default: 12)*: Half-width of the search box (in 90-meter grid cells) used to snap the gauge coordinate onto the nearest river channel in ``--mode dem`` (``12`` cells ≈ ``1.1 km``; ignored with a warning in hybrid/vector modes).
-  ``--expected-area`` *(float, default: None)*: Approximate expected drainage area in :math:`\text{km}^2` for ``--mode dem`` (applied to a single gauge, or to all points if ``--area-col`` is not set; ignored with a warning in hybrid/vector modes). Searches up to ``80`` grid cells (``~7.2 km``) for a river channel matching within ``--area-tolerance``.
-  ``--area-col`` *(string, default: None)*: Column name in your ``--csv`` or Parquet file containing the expected drainage area (:math:`\text{km}^2`) for each gauge in ``--mode dem`` (ignored with a warning in hybrid/vector modes).
-  ``--area-tolerance`` *(float, default: 0.50)*: Allowed relative difference between the delineated area and ``--expected-area`` / ``--area-col`` in ``--mode dem`` (default ``0.50`` = ``±50%``; ignored with a warning in hybrid/vector modes).
-  ``--max-cells`` *(int, default: None)*: Optional upper limit on the number of 90-meter grid cells traced upstream. By default this is ``None`` (no limit), so even continental rivers are traced all the way to their source. If you set a number and a river exceeds it, the tool aborts that basin rather than returning a cut-off polygon.

Output & Utility Options
^^^^^^^^^^^^^^^^^^^^^^^^

-  ``-o``, ``--output`` *(path or gs:// URI, default: stdout)*: File path where the delineated polygons are saved. Supported file extensions are ``.geojson`` (or ``.json``), ``.geoparquet`` (or ``.parquet``), and ``.shp`` (ESRI Shapefile). If neither ``-o`` nor ``--output-dir`` is given, GeoJSON is printed to the terminal.
-  ``--output-dir`` *(path or gs:// URI, default: None)*: Root folder for saving multi-file or Caravan-structured outputs.
-  ``--preserve-caravan-dirs`` *(flag, default: False)*: Groups gauges by the dataset prefix in ``gauge_id`` (the text before the first underscore, such as ``camels`` in ``camels_01013500``) and saves outputs into ``<output-dir>/shapefiles/<subdataset>/<subdataset>_basin_shapes.*``.
-  ``--format`` *(choice: all, geoparquet, parquet, geojson, shp; default: all)*: File format(s) to write when using ``--output-dir`` or ``--preserve-caravan-dirs``.
-  ``--pretty`` *(flag, default: False)*: Formats JSON/GeoJSON output with indentation and line breaks so it is easier for humans to read.
-  ``--clean-cache`` *(flag, default: False)*: Deletes only the ``.npy`` tile files that were downloaded into ``--cache-dir`` during this run, leaving any previously existing files untouched.
-  ``--list-tiles`` *(flag, default: False)*: Lists all ``.npy`` tile files found in ``--tiles-dir`` and exits immediately.

--------------------------------------------------------------
Benchmark CLI (``python -m benchmarks.catchment_delineation``)
--------------------------------------------------------------

The repository-only ``benchmarks/`` suite provides ``python -m benchmarks.catchment_delineation`` to measure polygon accuracy (Intersection-over-Union, Dice score, and relative area error) against a reference dataset of published gauge polygons (see :doc:`benchmarks` for full details):

.. code-block:: bash

   python -m benchmarks.catchment_delineation \
     --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_1000.parquet \
     --tiles-dir /path/to/tiles_5deg \
     --workers 16 \
     --output benchmark_results.csv

``benchmark_basins_1000.parquet`` contains ``1,200`` open CC-BY-4.0 basins (``1,003`` GRDC + ``197`` CAMELS-IND).

---------------------------------------
Third-Party Data Licenses & Attribution
---------------------------------------

OpenHydroNet does not bundle or redistribute third-party hydrography or elevation datasets (aside from a tiny 5-basin unit-test fixture under ``openhydronet/multimet/tests/test_data/``). Users must obtain raw datasets directly from their upstream providers and comply with their licenses:

* **HydroSHEDS / HydroBASINS / HydroRIVERS** (Lehner et al., 2008; Lehner & Grill, 2013): Freely available for scientific, educational, and commercial use under the HydroSHEDS License Agreement (and CC BY 4.0 for newer v2 products), with redistribution of raw datasets subject to the dataset terms at `hydrosheds.org <https://www.hydrosheds.org/>`_.
* **HydroATLAS** (Linke et al., 2019, when combining delineated basins with ``openhydronet.multimet.static_extractor``): Licensed under **CC BY 4.0** (scientific, educational, and commercial use permitted with attribution). Obtain raw data directly from `hydrosheds.org/hydroatlas <https://www.hydrosheds.org/hydroatlas>`_.
* **MERIT Hydro** (Yamazaki et al., 2019): Subject to **CC BY-NC 4.0 / ODbL 1.0** license terms. Programmatic tile downloads via ``download-merit-d8-tiles`` use the Google Earth Engine API and are additionally subject to the Google Earth Engine Terms of Service.
* **MERIT-Basins** (Lin et al., 2019): Licensed under **CC BY-NC-SA 4.0**. Obtain raw data directly from `reachhydro.org <https://www.reachhydro.org/home/params/merit-basins>`_.
* **Copernicus ERA5-Land** (Muñoz Sabater et al., 2021, when combining delineated basins with ``openhydronet.multimet.static_extractor``): Licensed under **CC BY 4.0** (migrated by ECMWF / Copernicus Climate Data Store in July 2025; attribution required; neither the European Commission nor ECMWF is responsible for any use made of the data).
