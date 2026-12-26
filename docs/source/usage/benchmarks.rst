=========================
Canonical Benchmark Suite
=========================

The repository-only ``benchmarks/`` directory provides six command-line modules to verify and benchmark every core component of OpenHydroNet against published reference datasets (Caravan, Caravan-MultiMet v1.1 ``gs://caravan-multimet/v1.1``, HydroATLAS v1.0, and USGS Bulletin 17C ``peakfqr`` / ``MGBT``).

.. note::
   **Repo-only tools (not installed into site-packages):**
   Most users training or running flood forecasting models do not need to run this benchmark suite. ``benchmarks/`` is excluded from the built Python wheel and is intended to be invoked directly from a repository checkout via ``python -m benchmarks.<module>`` by contributors and researchers verifying numerical accuracy.

.. contents:: On this page
   :local:
   :depth: 2

Overview of Benchmark Modules
-----------------------------

Run any benchmark module from the repository root using ``python -m benchmarks.<module>``:

.. list-table::
   :header-rows: 1
   :widths: 36 24 40

   * - Invocation
     - Target Package
     - What It Verifies
   * - ``python -m benchmarks.catchment_delineation``
     - ``openhydronet.multimet.catchment_delineation``
     - Evaluates 90 m (3-arc-second) D8 watershed delineation and pour-point snapping against published Caravan and GRDC reference polygons (``IoU``, ``Dice``, and relative area error in :math:`\text{km}^2`).
   * - ``python -m benchmarks.static_extractor``
     - ``openhydronet.multimet.static_extractor``
     - Compares extracted HydroATLAS Level 12 (195 HydroATLAS Level 12 + 1 derived (``area_fraction_used_for_aggregation``) = 196 variables) and ERA5-Land climate (14 stored variables) attributes against the 210 published Caravan reference attributes (out of 216 extracted).
   * - ``python -m benchmarks.gridded_archive_builders``
     - ``openhydronet.multimet.gridded_archive_builders``
     - Rebuilds a date window of NOAA CPC (``0.5°``) or NASA IMERG V07 (``0.1°``) gridded precipitation archives from upstream files and checks cell-by-cell parity against a reference ``daily_surface.zarr`` store.
   * - ``python -m benchmarks.timeseries_extractors``
     - ``openhydronet.multimet.timeseries_extractors``
     - Reconstructs catchment-averaged MultiMet weather time series (``CPC``, ``IMERG``, ``HRES``) from gridded Zarr archives and compares them against canonical ``gs://caravan-multimet/v1.1`` stores.
   * - ``python -m benchmarks.return_periods``
     - ``openhydronet.return_periods``
     - Verifies ``MultipleGrubbsBeckTester`` (``MGBT``) and ``GEMAFitter`` (``EMA`` Log-Pearson Type III) unit-conversion invariance (``live`` mode) and 4-way numerical parity against USGS Fortran ``peakfqr`` v8.0 and CRAN R ``MGBT`` v1.1.6 (``external-usgs`` mode).
   * - ``python -m benchmarks.model``
     - ``openhydronet.model``
     - Compares forecasting model skill (``NSE``, ``KGE``) across canonical vs. reconstructed weather forcings, evaluates model architectures (``mean_embedding_forecast_lstm``, ``handoff_forecast_lstm``, ``handoff_forecast_lstm_cmal``), and verifies cold-start vs. hot-start LSTM state handoff.

Auxiliary dataset-preparation script:

* ``python -m benchmarks.tools.build_benchmark_dataset`` (``benchmarks/tools/build_benchmark_dataset.py``): Builds a stratified multi-continent geometry/area reference cohort Parquet file (``gauge_id``, ``continent``, ``hemisphere``, ``size_tier``, ``latitude``, ``longitude``, ``reference_area_km2``, ``geometry_wkt``) from reference shapefiles and coordinate tables. Note that this helper exports geometry and drainage-area cohorts for delineation/time-series benchmarks rather than the published Caravan ``ref_*`` attribute columns required by ``benchmarks.static_extractor``.

Benchmark Evaluation Principles
-------------------------------

Every benchmark in ``benchmarks/`` reports both **conditional** metrics (evaluated on valid outputs) and **unconditional** metrics (where in-coverage failures or unexpected ``NaN`` outputs are penalized across 100% of in-coverage basins), following five principles so errors are never hidden:

1. **No Fallback to Reference Data:** Benchmarks never substitute reference polygons, ``ref_*`` attributes, or ``union_mapping`` fallback variables when a component fails or outputs ``NaN``.
2. **Explicit Missing-Data (NaN) Accounting:** Every benchmark counts and reports instances where a component outputs ``NaN`` while the reference value is valid (``pred_nan_when_ref_valid`` / ``extracted_only_nan_count``).
3. **Full Cohort Retention:** All input basins in the benchmark cohort are retained in headline summary tables.
4. **No Imputation:** Missing outputs remain ``NaN`` and are never interpolated or filled before computing error metrics.
5. **Tail & Failure-Rate Reporting:** Reports include hard failure rates, lower-tail skill percentiles (``Min, P1, P5, P10, P25, P50``), and upper-tail error percentiles (``P50, P75, P90, P95, P99, Max``).

CLI Reference & Quick-Start Examples
------------------------------------

The tables below list key CLI flags for each benchmark module; run ``python -m benchmarks.<module> --help`` for all options.

1. ``benchmarks.catchment_delineation``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Key CLI flags (run ``python -m benchmarks.catchment_delineation --help`` for all options):

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Flag
     - Required
     - Description
   * - ``--dataset``
     - Yes
     - Path or ``gs://`` URI to benchmark Parquet dataset (containing ``latitude``, ``longitude``, ``reference_area_km2``, and ``geometry_wkt``). Two hosted cohorts are available on ``gs://open-multimet-public/ancillary-data/benchmarks/``: ``benchmark_basins_1000.parquet`` (``1,200`` open CC-BY-4.0 basins: ``1,003`` GRDC + ``197`` CAMELS-IND) and ``benchmark_basins_500.parquet`` (``490`` Caravan basins).
   * - ``--dem``
     - No
     - DEM dataset identifier (``hydrosheds_90m`` or ``merit_hydro_90m``, default ``hydrosheds_90m``).
   * - ``--mode``
     - No
     - Delineation mode: ``dem`` (default) or ``hybrid`` (requires ``--river-network-path``).
   * - ``--river-network-path``
     - Conditional
     - Path to a CC-BY-4.0 RiverATLAS v1.0 vector file (``.gpkg``, ``.geoparquet``, ``.parquet``, ``.shp``), FileGDB directory (``.gdb``), regional or nested RiverATLAS / HydroRIVERS directory, HydroRIVERS shapefile, or MERIT-Basins river directory (required when ``--mode hybrid``; note that the standalone ``delineate-catchment`` CLI uses ``--riveratlas-path`` / ``--hydrorivers-shp``).
   * - ``--tiles-dir``
     - Conditional
     - Local directory or ``gs://`` URI (paired with ``--cache-dir``) containing 5° × 5° ``.npy`` D8 flow-direction tiles (provide ``--tiles-dir`` or ``--gcs-uri``).
   * - ``--gcs-uri`` / ``--cache-dir``
     - Conditional
     - GCS URI containing 5° × 5° ``.npy`` tiles and local download cache directory (``--cache-dir`` is required when ``--gcs-uri`` is used or when ``--tiles-dir`` is a ``gs://`` URI).
   * - ``--workers``
     - No
     - Number of parallel worker processes (default ``8``).
   * - ``--snap-window``
     - No
     - Snap search window half-width in 90 m grid cells (default ``12``).
   * - ``--no-area-hint``
     - No
     - Disable passing ``reference_area_km2`` as the expected area hint.
   * - ``--area-tolerance``
     - No
     - Allowed relative difference around ``reference_area_km2`` (default ``0.50``).
   * - ``--output``
     - No
     - Output file path (``.csv`` or ``.parquet``) for per-basin benchmark results.
   * - ``--save-geometries``
     - No
     - Include delineated polygon WKT (``del_geometry_wkt``) in ``--output``.
   * - ``--export-redelineated-dataset``
     - No
     - Export a copy of ``--dataset`` with ``geometry_wkt`` replaced by ``del_geometry_wkt`` for downstream cascade benchmarking.

.. code-block:: bash

   # 1,200-basin open CC-BY-4.0 cohort (1,003 GRDC + 197 CAMELS-IND)
   python -m benchmarks.catchment_delineation \
     --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_1000.parquet \
     --tiles-dir /path/to/tiles_5deg \
     --workers 16 \
     --save-geometries \
     --output ./benchmark_out/catchment_1000_results.parquet \
     --export-redelineated-dataset ./benchmark_out/benchmark_basins_1000_redelineated.parquet

2. ``benchmarks.static_extractor``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Key CLI flags (run ``python -m benchmarks.static_extractor --help`` for all options):

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Flag
     - Required
     - Description
   * - ``--dataset``
     - Yes
     - Path or ``gs://`` URI to benchmark Parquet dataset containing ``geometry_wkt`` and ``ref_*`` Caravan columns.
   * - ``--output-dir``, ``-o``
     - Yes
     - Directory to write ``benchmark_attribute_metrics.csv``, ``benchmark_basin_metrics.csv``, and ``benchmark_report.md``.
   * - ``--gdb-path``
     - Conditional
     - Local path to ``BasinATLAS_v10.gdb`` (or pass ``--gcs-gdb-uri`` with ``--no-download``).
   * - ``--era5-source``
     - Yes
     - Climate extraction mode: ``hybas``, ``gridded``, or ``none`` (195 HydroATLAS Level 12 + 1 derived (``area_fraction_used_for_aggregation``) = 196 attributes only, out of 210 benchmarked / 216 extracted).
   * - ``--era5-cache-dir``
     - Conditional
     - Local directory containing ``{continent}_climate_indices.txt`` tables when ``--era5-source hybas``.
   * - ``--gridded-era5-uri``
     - Conditional
     - Path or ``gs://`` URI to gridded daily ERA5-Land Zarr store when ``--era5-source gridded``.
   * - ``--workers``
     - No
     - Number of parallel worker processes (default ``8``).

.. code-block:: bash

   python -m benchmarks.static_extractor \
     --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_500.parquet \
     --gdb-path /path/to/BasinATLAS_v10.gdb \
     --era5-source hybas \
     --era5-cache-dir /path/to/era5_climate \
     --workers 16 \
     -o ./benchmark_out/static_benchmark_out

3. ``benchmarks.gridded_archive_builders``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Key CLI flags (run ``python -m benchmarks.gridded_archive_builders --help`` for all options):

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Flag
     - Required
     - Description
   * - ``--product``
     - Yes
     - Gridded precipitation product to rebuild and verify: ``CPC`` or ``IMERG``.
   * - ``--start-date``, ``--end-date``
     - Yes
     - Inclusive date window (``YYYY-MM-DD``).
   * - ``--reference-zarr``
     - Yes
     - Path or ``gs://`` URI to the reference ``daily_surface.zarr`` store.
   * - ``--output-dir``
     - Yes
     - Directory for summary/daily CSV tables, ``benchmark_report.md``, and the rebuilt Zarr store.
   * - ``--cache-dir``
     - No
     - Optional directory to stage downloaded upstream NetCDF/HDF5 files.
   * - ``--cleanup-cache``
     - No
     - Remove downloaded upstream cache files after building.
   * - ``--num-workers``
     - No
     - Number of parallel download/extraction workers (default ``4``).

For ``IMERG``, supply NASA Earthdata credentials via ``~/.netrc`` or ``EARTHDATA_TOKEN`` / ``EARTHDATA_USERNAME`` + ``EARTHDATA_PASSWORD`` environment variables.

.. code-block:: bash

   python -m benchmarks.gridded_archive_builders \
     --product CPC \
     --start-date 2020-01-01 \
     --end-date 2020-01-31 \
     --reference-zarr gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
     --output-dir ./benchmark_out/cpc_archive_bench

4. ``benchmarks.timeseries_extractors``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Key CLI flags (run ``python -m benchmarks.timeseries_extractors --help`` for all options):

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Flag
     - Required
     - Description
   * - ``--dataset``
     - Yes
     - Path or ``gs://`` URI to benchmark basin dataset (``.parquet``, ``.geojson``, or ``.shp``).
   * - ``--canonical-dir``
     - Yes
     - Root directory or ``gs://`` URI containing canonical ``<PRODUCT>/timeseries.zarr`` stores (e.g., ``gs://caravan-multimet/v1.1``).
   * - ``--archive-store``
     - Yes
     - Repeatable ``PRODUCT=URI`` mapping for gridded Zarr archives (e.g., ``CPC=/path/to/cpc_daily_surface.zarr``).
   * - ``--date-windows``
     - Yes
     - One or more ``START:END`` date windows (``YYYY-MM-DD:YYYY-MM-DD``).
   * - ``--output-dir``
     - Yes
     - Directory where CSV tables, ``per_basin_metrics.parquet``, and ``benchmark_report.md`` are written.
   * - ``--save-reconstructed-zarr``
     - No
     - Optional directory to write reconstructed ``<PRODUCT>/timeseries.zarr`` stores for downstream model benchmarking.
   * - ``--num-workers``
     - No
     - Number of threads for ``ZonalWeightMatrix`` construction (default ``8``).

.. code-block:: bash

   python -m benchmarks.timeseries_extractors \
     --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_500.parquet \
     --canonical-dir gs://caravan-multimet/v1.1 \
     --archive-store CPC=gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
     --date-windows 2016-01-01:2023-12-31 \
     --output-dir ./benchmark_out/timeseries_bench \
     --num-workers 8

5. ``benchmarks.return_periods``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Key CLI flags (run ``python -m benchmarks.return_periods --help`` for all options):

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Flag
     - Required
     - Description
   * - ``--mode``
     - No
     - ``external-usgs`` (default, 4-way comparison against compiled USGS Fortran ``peakfqr`` and CRAN R ``MGBT``) or ``live`` (pure-Python verification on Caravan Zarr/NetCDF).
   * - ``--caravan-dir``
     - Yes*
     - Path to Caravan dataset root directory (Zarr or NetCDF; not required when ``--print-setup-instructions`` is set).
   * - ``--output-dir``, ``-o``
     - Yes*
     - Directory for outputs: ``return_periods_live_benchmark.csv`` (``live`` mode), or ``caravan_benchmark_results.csv``, ``caravan_annual_peaks.npz``, and 3 PNG figures under ``figures/`` (``external-usgs`` mode; not required when ``--print-setup-instructions`` is set).
   * - ``--dataset``
     - No
     - Optional benchmark basin Parquet file to filter basins in ``--mode live``.
   * - ``--peaks-npz``
     - No
     - Optional path to cached CSR ``caravan_annual_peaks.npz`` (created automatically if omitted).
   * - ``--peakfqr-repo``
     - Conditional
     - Path to cloned ``https://code.usgs.gov/water/peakfqr.git`` repository (required when ``--mode external-usgs``).
   * - ``--mgbt-repo``
     - Conditional
     - Path to cloned ``https://github.com/cran/MGBT.git`` repository (required when ``--mode external-usgs``).
   * - ``--peakfq-so``
     - No
     - Optional explicit path to compiled ``peakfq.so`` shared library.
   * - ``--r-bin``
     - No
     - Path or binary name for the ``R`` executable (not ``Rscript``; invoked with ``--vanilla --slave -f``, default ``R``).
   * - ``--workers``
     - No
     - Number of parallel worker processes (default ``16``).
   * - ``--basin-timeout-sec``
     - No
     - Per-basin timeout in seconds before terminating a hung Fortran worker (default ``25.0``).
   * - ``--max-basins``
     - No
     - Optional limit on the number of basins to evaluate (for smoke testing).
   * - ``--print-setup-instructions``
     - No
     - Print step-by-step instructions for cloning and compiling the USGS Fortran and R repositories and exit.

.. code-block:: bash

   # Pure-Python live verification mode (no Fortran or R required)
   python -m benchmarks.return_periods \
     --mode live \
     --caravan-dir /path/to/Caravan-zarr \
     --dataset /path/to/benchmark_basins_500.parquet \
     --output-dir ./benchmark_out/return_periods_live

   # External USGS Fortran peakfqr + CRAN R MGBT parity mode
   python -m benchmarks.return_periods \
     --mode external-usgs \
     --caravan-dir /path/to/Caravan-nc \
     --peakfqr-repo /path/to/peakfqr \
     --mgbt-repo /path/to/MGBT \
     --output-dir ./benchmark_out/return_periods_external

6. ``benchmarks.model``
^^^^^^^^^^^^^^^^^^^^^^^

Key CLI flags (run ``python -m benchmarks.model --help`` for all options):

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Flag
     - Required
     - Description
   * - ``--mode``
     - No
     - ``all`` (default), ``compare-forcings`` (alias ``forcing-sensitivity``), ``architectures``, or ``hot-start``.
   * - ``--canonical-multimet-dir``
     - Yes
     - Path to canonical MultiMet Zarr directory (alias ``--canonical-dynamics-dir``).
   * - ``--reconstructed-multimet-dir``
     - Conditional
     - Path to reconstructed MultiMet Zarr directory (required except in ``--mode hot-start``).
   * - ``--caravan-dir``
     - Yes
     - Path to Caravan directory containing ``streamflow.zarr`` and ``attributes.zarr`` (alias ``--targets-dir``).
   * - ``--statics-dir``
     - No
     - Optional override directory for static attributes (defaults to ``--caravan-dir``).
   * - ``--basin-file``
     - Yes
     - Path to text file listing gauge IDs (alias ``--basins-file``).
   * - ``--seq-length``, ``--lead-time``
     - No
     - Hindcast sequence length (default ``30``) and forecast lead time (default ``7``).
   * - ``--epochs``
     - No
     - Number of training epochs per benchmark run (default ``2``).
   * - ``--train-start-date``, ``--train-end-date``, ``--test-start-date``, ``--test-end-date``
     - No
     - Training and evaluation date bounds in ``DD/MM/YYYY`` format (e.g., ``01/04/2018``).
   * - ``--architectures``
     - No
     - Optional list of architectures for ``--mode architectures``; valid choices are ``mean_embedding_forecast_lstm``, ``handoff_forecast_lstm``, and ``handoff_forecast_lstm_cmal``.
   * - ``--device``
     - No
     - PyTorch device string (e.g., ``cpu``, ``cuda:0``, default ``cpu``).
   * - ``--output-dir``, ``-o``
     - Yes
     - Directory to write CSV and JSON benchmark outputs.

.. code-block:: bash

   python -m benchmarks.model \
     --mode all \
     --basin-file /path/to/basins_25.txt \
     --caravan-dir /path/to/Caravan-zarr \
     --canonical-multimet-dir /path/to/canonical_zarr \
     --reconstructed-multimet-dir /path/to/reconstructed_zarr \
     --output-dir ./benchmark_out/model_bench \
     --seq-length 180 \
     --lead-time 7 \
     --epochs 3 \
     --device cpu
