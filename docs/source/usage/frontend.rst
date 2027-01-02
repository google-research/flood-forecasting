======================================================
Interactive Web UI (``python -m frontend.server``)
======================================================

The repository-only ``frontend`` package provides a local, browser-based user interface for exploring global weather forecasts, comparing external global flood models, delineating watersheds, extracting static attributes, building historical weather archives, fine-tuning models, and running live flood forecasts with data assimilation.

.. note::
   ``frontend/`` is repository-only and excluded from the PyPI wheel. Run it from a clone of the repository after installing with ``pip install -e ".[frontend]"``.

.. warning::
   Forecasts displayed by the web UI are for **research and exploratory analysis only** and must not be used for operational flood warnings or life-safety decisions.

.. contents:: On this page
   :local:
   :depth: 2

Overview: The 8 Workflow Tabs
-----------------------------

``python -m frontend.server`` starts a local HTTP server with eight interactive tabs in one browser window:

1. **Weather Viewer:** Browse operational weather forecasts and recent precipitation observations synchronized by ``python -m frontend.weather_fetcher.cli --data-dir <dir>`` (``--data-dir`` is required; supports ``ecmwf_hres``, ``ecmwf_ifs``, ``ecmwf_aifs``, ``noaa_gfs``, ``noaa_gefs``, ``noaa_hrrr``, ``nasa_imerg``, and ``noaa_cpc``). All products are shown on one global ``0.25°`` (``EPSG:4326``) grid, for up to 10 days in 3-hour steps, with precipitation in ``mm/h`` (rate) and ``mm`` (accumulation). Includes animated wind particles, timeline playback, and click-anywhere point forecasts.
2. **Models-as-a-Service:** Compare live river discharge (``m³/s``) forecasts from Google FloodHub, Copernicus GloFAS v4, and GEOGLOWS ECMWF v2. River reaches are colored by flood return period, using each model's own color scheme (for GloFAS: ``Normal < 2-yr``, ``>= 2-yr Medium``, ``>= 5-yr High``, ``>= 20-yr Severe``). The forecast view includes symmetric reference selectors for both GloFAS (``Control``, ``Median``, ``Mean``) and GEOGLOWS (``Median``, ``Mean``, ``High-Res (HRES)``), along with ensemble toggles (``+ Ensemble``, ``+ Range``) for each.
3. **Basin Delineation:** Click any river outlet on the map (using HydroRIVERS / HydroSHEDS 90m DEM or MERIT-Basins / MERIT-Hydro 90m DEM) or upload a custom GeoJSON file to trace upstream watershed boundaries and calculate drainage area (``km²``).
4. **Geographical Features:** Extract, inspect, search, export (CSV/JSON), and map the 216 Caravan and HydroATLAS v1.0 (``BasinATLAS_v10.gdb``) static attributes for your delineated watersheds.
5. **Historical Archives (Training Tab):** Extract multi-year historical weather time series for your basins from configured local or GCS Zarr archives into one multi-basin Zarr archive (``historical_training_master.zarr``) and browse saved local archives. Full multi-basin model training runs from the CLI via ``openhydronet-run train``.
6. **Fine Tuning:** Adapt the shipped pre-trained global checkpoint (``google-floodhub-settings-110-epochs``, pretrained on historical 1982–2023 MultiMet forcings and handling absent live inputs via masked mean-embedding dropout) or a saved profile checkpoint to a local watershed. Training uses an uploaded streamflow gauge CSV (in ``m³/s`` or ``mm/day``) together with global forcings extracted for the basin, optional local precipitation/temperature CSVs, or both. Includes an epoch scrubber, KPI cards, an input-forcing chart, and a streamflow hydrograph. You can save any epoch to the model inventory.
7. **Forecasting and Data Assimilation:** Run Cold-Start (365-day lookback) or Hot-Start (``t0 - 1d`` cached state) research flood forecasts, assimilate live streamflow observations using Nudging (Persistence) or Embedding Variational data assimilation, and drag future rainfall/temperature values on the chart to run interactive What-If weather scenarios.
8. **Account:** Create or switch local user accounts, see how much data each account holds (six summary cards, including total disk use), and rename or delete basins across all stores from one table. The default ``Guest`` account is emptied every time the server starts.

Starting the Server
-------------------

After installing the package with the optional frontend extra (``pip install -e ".[frontend]"``), start the web server from the repository root:

.. code-block:: bash

   python -m frontend.server --host 127.0.0.1 --port 8080

Then open ``http://127.0.0.1:8080`` in your browser. If you leave out ``--port``, the server uses port ``8080``, or the value of the ``PORT`` environment variable if it is set.

.. warning::
   Do **not** pass ``--host 0.0.0.0`` on an untrusted or shared network. Profile and workspace endpoints accept a client-supplied username without password authentication; keep the default ``127.0.0.1`` loopback binding unless the server is protected behind an authenticated proxy or SSH tunnel. Even when bound to ``0.0.0.0`` or ``::``, the server defaults to allowing only loopback ``Host`` headers (``localhost``, ``127.0.0.1``, ``::1``); when bound to a specific non-loopback address, only that bound address is allowed unless overridden with ``--allowed-hosts`` or ``OPENHYDRONET_ALLOWED_HOSTS``.

HTTP Host, CORS, CSRF, and Header Checks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Allowed ``Host`` headers:** Controlled by ``--allowed-hosts`` (or ``OPENHYDRONET_ALLOWED_HOSTS``). Defaults to loopback-only (``localhost``, ``127.0.0.1``, ``::1``) on loopback or wildcard (``0.0.0.0``, ``::``) bindings, and to the bound IP alone when bound to a specific non-loopback interface.
* **Exact-port single-``Origin`` CORS & CSRF:** ``Access-Control-Allow-Origin`` reflects only a single, exact-port loopback ``http(s)`` ``Origin`` header, and only when the server is bound to a loopback address or that loopback hostname appears in the effective allowed-hosts list (non-loopback bindings, and wildcard bindings whose allowed-hosts omit loopback, do not reflect loopback origins). Mutating ``POST`` requests also enforce a matching ``Origin`` / ``Referer`` header (exact-port loopback on loopback bindings; same-host on non-loopback bindings) and ``Content-Type: application/json``.
* **Duplicate single-value header rejection:** Requests containing more than one ``Host``, ``Origin``, ``Referer``, ``Sec-Fetch-Site``, ``Content-Type``, ``Content-Length``, ``Transfer-Encoding``, or ``X-User-Profile`` header are rejected with HTTP ``400``.

Command-Line Options
^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Flag
     - Default
     - Description
   * - ``--host``
     - ``127.0.0.1``
     - Network interface to bind. Keep ``127.0.0.1`` for local use; do not expose ``0.0.0.0`` on an untrusted network.
   * - ``--port``, ``-p``
     - ``8080`` (or ``$PORT``)
     - TCP port for the HTTP server.
   * - ``--allowed-hosts``
     - Loopback-only (or bound non-loopback IP)
     - Comma-separated list of allowed ``Host`` header hostnames (overrides ``OPENHYDRONET_ALLOWED_HOSTS``).

Environment Variables & Data Paths
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Variable
     - Default
     - What it controls
   * - ``OPENHYDRONET_DATA_DIR``
     - ``<repo>/frontend/data``
     - Root folder for the server's local data, including user accounts (``profiles/``).
   * - ``OPENHYDRONET_ALLOWED_HOSTS``
     - Not set (loopback-only, or bound non-loopback IP)
     - Comma-separated list of allowed ``Host`` header hostnames used when ``--allowed-hosts`` is not supplied.
   * - ``OPENHYDRONET_PROFILES_DIR``
     - ``profiles/`` inside the data folder
     - Folder for user accounts. Each account is stored in ``<folder>/<username>/``.
   * - ``FLOOD_FORECASTING_REPO_DIR``
     - The repository root (the folder that contains ``frontend/``)
     - OpenHydroNet repository used to find the pre-trained models in ``pretrained-models/``.
   * - ``OPENHYDRONET_WEATHER_DATA_DIR``
     - ``~/.cache/openhydronet/weather``
     - Weather runs downloaded by ``python -m frontend.weather_fetcher.cli --data-dir <dir>`` (``--data-dir`` is required; see ``frontend/weather_fetcher/README.md``). The **Weather Viewer** tab reads them from here.
   * - ``FLOODHUB_API_KEY``
     - Not set
     - Google Flood Forecasting API key for FloodHub forecasts in the **Models-as-a-Service** tab. If it is not set, the server reads the key from ``~/.cache/openhydronet/floodhub_api_key``. Without a key, FloodHub forecasts are not downloaded from the API.
   * - ``HYDROATLAS_GDB_PATH``
     - ``~/.cache/openhydronet/data/hydroatlas``
     - Local path to HydroATLAS v1.0 (``BasinATLAS_v10.gdb``) or directory of Level-12 GeoParquet files for static attribute extraction.
   * - ``ERA5_CLIMATE_CACHE_DIR``
     - ``~/.cache/openhydronet/data/era5_climate``
     - Local cache directory for pre-computed ERA5-Land 1981–2020 catchment climate indices.
   * - ``OPENHYDRONET_EE_PROJECT``
     - Not set
     - Optional Google Cloud project ID for Google Earth Engine when downloading missing MERIT-Hydro 90 m D8 tiles on demand.
   * - ``OPENHYDRONET_*_URI``
     - Not set (explicit opt-in)
     - Explicit local or GCS archive URIs: ``OPENHYDRONET_HYDROATLAS_GCS_URI``, ``OPENHYDRONET_ERA5_CLIMATE_GCS_URI``, ``OPENHYDRONET_ERA5_ARCHIVE_URI``, ``OPENHYDRONET_CPC_ARCHIVE_URI``, ``OPENHYDRONET_IMERG_ARCHIVE_URI``, and ``OPENHYDRONET_HRES_ARCHIVE_URI``. There is no silent runtime fallback to public buckets.

DEM tiles, river networks (CC-BY-4.0 ``RiverATLAS_v10`` or ``HydroRIVERS_v10.shp``), and HydroATLAS tables cached locally by the server are stored in ``~/.cache/openhydronet/data/``. Use ``download-hydrography`` to download upstream hydrography and Models-as-a-Service (MaaS) static files directly from their official publishers (run ``download-hydrography --list`` to see supported datasets and license terms). This cache folder is fixed: ``OPENHYDRONET_DATA_DIR`` does not change it. Publicly redistributable archives hosted in ``gs://open-multimet-public/`` (including ``ancillary-data/hydroatlas/riveratlas/``, ``ancillary-data/ui-pyramids/``, ``ancillary-data/glofas/glofas_v4/``, ``ancillary-data/geoglows/geoglows_v2/``, and ``gridded-data-archives/{CPC,IMERG,ERA5_LAND}/daily_surface.zarr``; note that redistribution clearance is pending for the hosted ``0.1°`` ``HRES`` staging snapshot) require explicit opt-in via the ``OPENHYDRONET_*_URI`` environment variables above; review ``gs://open-multimet-public/LICENSE`` and the repository ``NOTICE`` file for per-dataset license terms.

Basemaps & Building River Pyramids
----------------------------------

* **Shaded Relief vs. Local DEM basemaps:** The map picker includes a keyless **Shaded Relief** basemap (Esri ``World_Shaded_Relief``, requires no API key or local DEM tiles) alongside **Local DEM** (``/api/tiles/dem/{z}/{x}/{y}.png``, rendered on demand from locally cached HydroSHEDS 90 m elevation tiles).
* **Building UI GeoJSON & MaaS ``.npz`` river pyramids:** Pre-built UI pyramids are hosted at ``gs://open-multimet-public/ancillary-data/ui-pyramids/`` (sync them directly into ``frontend/data/base_layers/river_networks/`` — or ``$OPENHYDRONET_DATA_DIR/base_layers/river_networks/`` — as real files, not symlinks; the server does not search a nested ``ui-pyramids/`` subfolder). You can also generate them locally from CC-BY-4.0 RiverATLAS v1.0, HydroRIVERS, MERIT-Basins, and MaaS network directories using ``frontend/tools/build_river_pyramids.py``:

.. code-block:: bash

   python -m frontend.tools.build_river_pyramids \
     --output-dir frontend/data/base_layers/river_networks \
     --riveratlas-path ~/.cache/openhydronet/data/riveratlas/RiverATLAS_v10.gdb \
     --river-networks-dir ~/.cache/openhydronet/data \
     --models glofas,geoglows
