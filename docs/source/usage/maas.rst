=================================================
Models-as-a-Service (MaaS) Flood Forecast Fetcher
=================================================

The ``openhydronet.maas`` package downloads live and historical river discharge forecasts from three global flood forecasting systems and aligns them on a single UTC timeline:

1. **Google FloodHub** (:py:class:`openhydronet.maas.floodhub.FloodHubClient`): Gauge-level AI river forecasts, return-period thresholds, and operational severity levels (``NO_FLOODING``, ``WARNING``, ``DANGER``, ``EXTREME_DANGER``) via HTTPS with ``X-Goog-Api-Key`` header authentication. Discharge gauges reported in ``CUBIC_FEET_PER_SECOND`` are converted to ``m³/s`` at parse time; stage-only ``METERS`` gauges (``value_type='water_level_m'``) and gauges with missing/unspecified units (``value_type='unknown'``) are preserved in ``models['floodhub']`` and never mixed into ``m³/s`` discharge series or DataFrames.
2. **Copernicus GloFAS v4** (:py:class:`openhydronet.maas.glofas.GloFASClient`): Daily river discharge on a global ``0.05°`` grid (about ``5 km``), read from the Open-Meteo Flood API or from a local GloFAS v4 Zarr/NetCDF archive. Each forecast includes the unperturbed control run, the ensemble median, the ensemble mean, the 25th/75th percentiles, the min/max range, and all 50 perturbed ensemble members.
3. **GEOGLOWS ECMWF v2** (:py:class:`openhydronet.maas.geoglows.GeoGLOWSClient`): 3-hourly river forecasts across roughly 6.8 million global TDX-Hydro river reaches (identified by 9-digit ``LINKNO`` reach IDs) via the GEOGLOWS REST API, public HTTPS CloudFront Zarr stores, or local Zarr/NetCDF archives.

All discharge values in aligned multi-model outputs are in cubic meters per second (``m³/s``), and all daily timestamps are UTC calendar dates (``YYYY-MM-DD``). Return-period exceedance classifications produced by :py:func:`openhydronet.maas.thresholds.classify_exceedance` use the canonical risk levels ``NORMAL``, ``WARNING``, ``SEVERE``, ``EXTREME``, and ``UNKNOWN``.

.. contents:: On this page
   :local:
   :depth: 2

Do You Need This Package?
-------------------------

* **Yes:** Use ``openhydronet.maas`` (or the ``fetch-maas-forecast`` CLI) when you want **live operational flood forecasts** for a river location, or when you want to compare Google FloodHub, Copernicus GloFAS, and GEOGLOWS side by side.
* **No:** You do **not** need ``openhydronet.maas`` to train or evaluate OpenHydroNet deep learning models on static Caravan datasets.

Prerequisites
-------------

.. code-block:: bash

   conda activate openhydronet
   pip install -e .

* **GloFAS and GEOGLOWS** are public and require no API keys.
* **Google FloodHub** requires an API key. In Python, pass ``MaaSConfig(floodhub_api_key=...)`` explicitly (for example ``os.environ.get('FLOODHUB_API_KEY', '')``); the ``fetch-maas-forecast`` CLI reads the ``FLOODHUB_API_KEY`` environment variable automatically (or ``--floodhub-api-key-file``). If no key is provided, FloodHub is reported as ``unavailable`` with an explicit configuration message while GloFAS and GEOGLOWS still run normally.
* Two local directories must always be provided explicitly: ``cache_dir`` (for local SQLite caches and optional auxiliary caches ``floodhub_gauges_v1.npz`` and ``geoglows_return_periods_v1.npz``; must not be a system/home/temp/working root directory or a symlinked path — on HPC clusters with symlinked ``/home`` or ``/scratch``, pass a resolved path such as ``Path(...).resolve()``) and ``river_networks_dir`` (searched before ``cache_dir`` for optional static river network snap indices: ``floodhub_network_v1.npz``, ``glofas_network_v1.npz``, and ``geoglows_network_v1.npz``). Open CC-BY-4.0 GloFAS v4 and GEOGLOWS v2 static network assets are also hosted for explicit opt-in download at ``gs://open-multimet-public/ancillary-data/glofas/glofas_v4/`` and ``gs://open-multimet-public/ancillary-data/geoglows/geoglows_v2/`` (see ``NOTICE`` for dataset attributions).

Quick Start (Python)
--------------------

Every call below runs cleanly on an empty cache directory under ``~/.cache/openhydronet/maas`` (example location: Mississippi River at St. Louis, ``lat=38.6270, lon=-90.2050``, GEOGLOWS ``river_id=760684821``). Without local snap indices there is no drainage-area matching across networks, so inspect discharge magnitudes or pass ``river_id`` explicitly:

.. code-block:: python

   import os
   from pathlib import Path
   from openhydronet.maas import (
       MaaSConfig,
       MaaSDataFetcher,
       fetch_forecasts,
       fetch_gauges,
       fetch_historical,
       fetch_return_periods,
       resolve_reaches,
   )

   cache_dir = (Path.home() / '.cache' / 'openhydronet' / 'maas').resolve()
   config = MaaSConfig(
       cache_dir=cache_dir,
       river_networks_dir=cache_dir,
       floodhub_api_key=os.environ.get('FLOODHUB_API_KEY', ''),
   )

   # 1. Resolve matching river reaches across FloodHub, GloFAS, and GEOGLOWS.
   #    Uses local snap indices when available; without a local GEOGLOWS index,
   #    fallback_to_api=True queries /getriverid without drainage-area matching
   #    (which snaps to a small nearby creek at St. Louis), so pass river_id
   #    explicitly to pin the Mississippi mainstem.
   reaches = resolve_reaches(
       config,
       38.6270,
       -90.2050,
       river_id=760684821,
       fallback_to_api=True,
   )

   # 2. Fetch forecasts, return periods, and aligned daily series on one UTC timeline
   bundle = fetch_forecasts(
       config,
       38.6270,
       -90.2050,
       river_id=760684821,
       models=['floodhub', 'glofas', 'geoglows'],
       glofas_reference='control',  # 'control' | 'median' | 'mean'
       rp_method='gema',            # 'gema' | 'weibull' | 'gumbel'
   )
   print(bundle['peaks'])             # Peak discharge (m³/s) and peak date per model
   print(bundle['glofas_reference'])  # Which GloFAS summary series was selected
   print(bundle['dataframe'].head())  # Float64 daily aligned discharge DataFrame

   # 3. Fetch historical daily discharge (tz-naive UTC DatetimeIndex) and
   #    return-period thresholds (keys: return_period_2 .. return_period_100)
   river_id = bundle['location']['river_id'] or 760684821
   historical = fetch_historical(config, 'geoglows', river_id=river_id)
   thresholds = fetch_return_periods(
       config, 'geoglows', river_id=river_id, method='gema'
   )

   # 4. List FloodHub gauges inside a bounding box (reads floodhub_gauges_v1.npz
   #    when present, else queries the live API with a key; logs a warning and
   #    returns [] if neither catalog nor API key is configured)
   gauges = fetch_gauges(config, (38.0, -91.0, 39.0, -90.0), page_size=500)

   # 5. Reuse connections and the persistent worker pool across multiple locations
   with MaaSDataFetcher(config) as fetcher:
       full = fetcher.fetch_forecasts(
           38.6270,
           -90.2050,
           river_id=760684821,
           models=['glofas', 'geoglows'],
           glofas_reference='control',
           rp_method='gema',
       )

.. note::

   :py:func:`~openhydronet.maas.fetcher.fetch_historical` and
   :py:func:`~openhydronet.maas.fetcher.fetch_return_periods` accept either
   ``river_id`` or ``reach_id`` for 9-digit GEOGLOWS ``LINKNO`` reach IDs.
   In :py:func:`~openhydronet.maas.fetcher.fetch_forecasts` and
   :py:func:`~openhydronet.maas.fetcher.resolve_reaches`, ``river_id`` is
   reserved strictly for 9-digit GEOGLOWS ``LINKNO`` IDs, whereas ``reach_id``
   is reserved for HydroRIVERS ``HYRIV_ID`` reach IDs.

Unified ``fetch_forecasts`` Return Schema
-----------------------------------------

Both :py:func:`openhydronet.maas.fetcher.fetch_forecasts` and :py:meth:`openhydronet.maas.fetcher.MaaSDataFetcher.fetch_forecasts` return the same unified dictionary:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Key
     - Contents
   * - ``location``
     - Resolved coordinates and IDs (``lat``, ``lon``, ``gauge_id``, ``river_id``, ``reach_id``).
   * - ``reaches``
     - Cross-network snapping metadata for ``probe``, ``floodhub``, ``glofas``, and ``geoglows``.
   * - ``models``
     - Raw normalized per-provider forecast payloads for every requested provider (unavailable providers carry ``available=False``, ``status='unavailable'``, and ``message``).
   * - ``return_periods``
     - Model-specific return-period dictionaries keyed by ``glofas`` and ``geoglows``.
   * - ``thresholds``
     - Primary ``m³/s`` threshold ladder (``warning_2yr``, ``danger_5yr``, ``extreme_20yr``, ``extreme_100yr``, ``source``, ``unit``).
   * - ``glofas_reference``
     - Descriptor of the active GloFAS reference curve (``key``, ``field``, ``label``, ``options``).
   * - ``daily``
     - Daily mean ``m³/s`` discharge mappings (``{YYYY-MM-DD: value}``) for discharge-reporting models only.
   * - ``peaks``
     - Forecast window peak discharge (``peak_flow``) and UTC date (``peak_date``) per model; GloFAS also includes ``peaks['glofas']['reference']`` naming the active GloFAS reference curve (``'control'``, ``'median'``, or ``'mean'``).
   * - ``aligned_dates`` / ``aligned_series``
     - Union of UTC forecast dates and date-aligned ``list[float | None]`` series per model.
   * - ``dataframe``
     - ``pandas.DataFrame`` indexed by UTC calendar date with strictly ``float64`` columns (missing entries as ``NaN``; omitted from CLI JSON output).
   * - ``meta``
     - Request metadata (``requested_models``, ``rp_method``, ``return_periods``, ``forecast_days``, ``glofas_reference``, ``use_cache``, ``generated_at``, ``elapsed_s``).

Return-Period Methods (``rp_method`` / ``method``)
--------------------------------------------------

Canonical return periods are ``(2, 5, 10, 20, 50, 100)`` years (keys ``return_period_2`` through ``return_period_100``). Three estimators are supported across :py:func:`openhydronet.maas.fetcher.fetch_return_periods`, :py:func:`openhydronet.maas.fetcher.fetch_forecasts`, and :py:func:`openhydronet.maas.thresholds.fit_return_periods`. GloFAS and GEOGLOWS reanalysis return-period summaries require at least 8 complete annual maxima (``min_years=8``, with ``>= 300`` valid days per year), while direct calls to :py:func:`~openhydronet.maas.thresholds.fit_return_periods` with ``'gema'`` require ``>= 5`` positive annual peak years for default MGBT screening (``>= 10`` years recommended for stable upper-tail quantiles):

* ``'gema'`` *(default)*: Parametric USGS Bulletin 17C Expected Moments Algorithm (EMA) Log-Pearson Type III with Multiple Grubbs-Beck Test (MGBT) low-outlier screening via :py:class:`~openhydronet.return_periods.return_period_calculator.ReturnPeriodCalculator` (``fitter='gema'``). Default MGBT screening requires ``>= 5`` positive annual peak years (``>= 10`` years recommended for stable upper-tail quantiles). For GEOGLOWS, ``'gema'`` always computes directly from retrospective daily flows rather than substituting the official Gumbel table.
* ``'weibull'``: Empirical Weibull plotting positions via :py:func:`~openhydronet.return_periods.empirical_distribution_utilities.simple_empirical_plotting_position` with log-linear interpolation (``fitter='log_linear'``) and Jennings-Benson zero-flow probability adjustment. For GEOGLOWS, ``'weibull'`` always computes from retrospective daily flows.
* ``'gumbel'`` (alias ``'ev1'``): Method-of-moments EV1 (Gumbel) distribution on annual maxima. For GEOGLOWS, ``'gumbel'`` queries the official GEOGLOWS EV1 return-period dataset when all requested return periods are covered by it, and falls back to retrospective daily flows otherwise.

Choosing the GloFAS Reference Series
------------------------------------

GloFAS publishes three summary curves for each grid cell and day. The ``glofas_reference`` argument (default ``'control'``) selects which curve drives the primary GloFAS daily series, peak discharge (``m³/s``), and aligned DataFrame column:

.. list-table::
   :header-rows: 1
   :widths: 16 30 54

   * - Key
     - Record Field
     - Meaning
   * - ``control``
     - ``discharge_deterministic``
     - Control (unperturbed) forecast run forced by the single ECMWF control weather forecast.
   * - ``median``
     - ``discharge_median``
     - Median (50th percentile) across the 50 perturbed ensemble members on each day.
   * - ``mean``
     - ``discharge_mean``
     - Arithmetic mean across the 50 perturbed ensemble members on each day.

Every GloFAS record always includes all three fields (``discharge_deterministic``, ``discharge_median``, and ``discharge_mean``), so you can switch between them without re-downloading. Passing an unrecognized key raises ``ValueError``.

Reading Local GloFAS v4 Zarr or NetCDF Archives
-----------------------------------------------

Instead of querying the Open-Meteo HTTP API, ``fetch_historical(..., zarr_path=...)`` and :py:func:`openhydronet.maas.glofas.extract_glofas_zarr_series` can read a GloFAS v4 Zarr or NetCDF archive stored on local disk. The archive needs ``time`` (or ``valid_time``), ``latitude`` (or ``lat``), and ``longitude`` (or ``lon``) coordinates and a discharge variable (default ``dis24``, in ``m³/s``). If the archive also has a forecast lead-time dimension (``step``) or an ensemble member dimension (``number``), pass ``step_index`` and ``member_index`` explicitly:

.. code-block:: python

   from pathlib import Path
   from openhydronet.maas import extract_glofas_zarr_series

   records = extract_glofas_zarr_series(
       Path('glofas_forecast.zarr'),
       38.6270,
       -90.2050,
       step_index=0,     # required when the archive has a `step` dimension
       member_index=0,   # required when the archive has a `number` dimension
   )

Missing timesteps are returned as ``NaN`` without interpolation, and ``fetch_historical`` normalizes both Zarr and REST series onto a uniform tz-naive UTC calendar-date ``DatetimeIndex``.

Command-Line Usage (``fetch-maas-forecast``)
--------------------------------------------

Installing OpenHydroNet registers the ``fetch-maas-forecast`` command (also runnable via ``python -m openhydronet.maas.cli``):

.. code-block:: bash

   fetch-maas-forecast \
     --lat 38.6270 \
     --lon -90.2050 \
     --river-id 760684821 \
     --models glofas,geoglows \
     --rp-method gema \
     --glofas-reference control \
     --cache-dir ~/.cache/openhydronet/maas \
     --river-networks-dir data/river_networks \
     --output forecast_bundle.json

Command-Line Flags
^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 26 18 56

   * - Flag
     - Default
     - Description
   * - ``--lat``
     - *(required)*
     - Target latitude in decimal degrees (``EPSG:4326``, finite ``-90`` to ``90``).
   * - ``--lon``
     - *(required)*
     - Target longitude in decimal degrees (``EPSG:4326``, finite ``-180`` to ``180``).
   * - ``--cache-dir``
     - *(required)*
     - Local directory for SQLite forecast and return-period caches.
   * - ``--river-networks-dir``
     - ``--cache-dir``
     - Local directory containing river network spatial index files (defaults to ``--cache-dir`` when omitted).
   * - ``--models``
     - ``floodhub,glofas,geoglows``
     - Comma-separated subset of providers to query.
   * - ``--gauge-id``
     - ``None``
     - Explicit Google FloodHub gauge ID (skips spatial gauge search when set).
   * - ``--river-id``
     - ``None``
     - Explicit GEOGLOWS 9-digit ``LINKNO`` reach ID (skips spatial reach snapping when set).
   * - ``--reach-id``
     - ``None``
     - Explicit HydroRIVERS ``HYRIV_ID`` reach ID.
   * - ``--floodhub-api-key-file``
     - ``$FLOODHUB_API_KEY``
     - Optional regular file (``<= 4096`` bytes) containing the Google FloodHub API key (avoids leaking secrets in process arguments).
   * - ``--forecast-days``
     - ``15``
     - Number of GloFAS forecast days to request (integer ``>= 1``).
   * - ``--rp-method``
     - ``gema``
     - Return-period estimator: ``gema``, ``weibull``, or ``gumbel``.
   * - ``--glofas-reference``
     - ``control``
     - Native GloFAS summary series: ``control``, ``median``, or ``mean``.
   * - ``--no-cache``
     - ``False``
     - Disable reading and writing local SQLite and catalog caches.
   * - ``--timeout``
     - ``12.0``
     - Finite positive HTTP timeout in seconds applied per connect/read socket call (not a total wall-clock cap across retries or multi-page responses).
   * - ``--output``
     - stdout
     - Optional non-symlink regular file path to write strict RFC-8259 JSON atomically.

Exit Codes
^^^^^^^^^^

* ``0``: Forecast bundle generated and written successfully — including when one or all requested providers report ``status='unavailable'`` inside ``models[provider]`` (inspect ``models[provider]['status']`` in the emitted JSON to verify live data).
* ``1``: I/O or SQLite error (for example, a missing ``--floodhub-api-key-file`` or an unwritable output path).
* ``2``: Invalid CLI flags, coordinates, non-regular/symlinked paths, or API key validation error.

What to Watch Out For
---------------------

* **No drainage-area matching without local snap indices:** When optional local snap indices (``floodhub_network_v1.npz``, ``glofas_network_v1.npz``, and ``geoglows_network_v1.npz``, searched in ``river_networks_dir`` then ``cache_dir``) are absent, ``resolve_reaches`` and ``fetch_forecasts`` cannot match upstream drainage areas across networks — inspect discharge magnitudes or pass ``river_id`` explicitly. The optional ``cache_dir``-only files ``floodhub_gauges_v1.npz`` and ``geoglows_return_periods_v1.npz`` accelerate gauge listing and official Gumbel lookups but perform no drainage-area matching.
* **FloodHub gauge listing (``fetch_gauges``):** :py:func:`~openhydronet.maas.fetcher.fetch_gauges` queries ``floodhub_gauges_v1.npz`` first when ``use_cache=True``, falling back to the live FloodHub API with canonicalized severity labels. If neither a local catalog nor ``floodhub_api_key`` is configured, it logs a warning and returns ``[]``.
* **Per-read HTTP timeouts (``http_timeout_s`` / ``--timeout``):** Timeouts apply per ``requests`` connect/read socket operation rather than as a total wall-clock cap across retries, pagination, or parallel provider requests.
* **Symlinked HPC directories:** ``SQLiteCache`` and ``--output`` refuse symlinked paths for security. On HPC clusters where ``/home`` or ``/scratch`` is a symlink, pass a resolved path (``Path(...).resolve()``) for ``cache_dir``.
* **Daily mean vs. 3-hourly instantaneous flow:** FloodHub and GloFAS (``dis24``) report daily mean river discharge at ``00:00 UTC``, whereas GEOGLOWS reports 3-hourly instantaneous discharge.
* **Discharge vs. stage-only FloodHub gauges:** FloodHub gauges reported in ``CUBIC_FEET_PER_SECOND`` are converted to ``m³/s`` automatically; stage-only ``METERS`` gauges (``value_type='water_level_m'``) and unknown-unit gauges (``value_type='unknown'``) are excluded from multi-model ``m³/s`` discharge DataFrames and thresholds.
* **No silent interpolation:** Missing values remain ``None`` in JSON output and ``NaN`` in ``float64`` ``pandas`` DataFrames.
* **Return period calculation:** Local return-period fitting delegates to :py:class:`~openhydronet.return_periods.return_period_calculator.ReturnPeriodCalculator` (``fitter='gema'`` for USGS Bulletin 17C EMA + MGBT, or ``fitter='log_linear'`` with :py:func:`~openhydronet.return_periods.empirical_distribution_utilities.simple_empirical_plotting_position` for empirical Weibull) from :doc:`return_periods`, returning keys ``return_period_2`` through ``return_period_100``.

Data & API Licenses and Terms of Use
------------------------------------

While the ``openhydronet.maas`` source code is licensed under Apache-2.0, upstream data providers apply separate terms that users must follow:

* **Open-Meteo Flood API:** Free public endpoint access is restricted to non-commercial use under the `Open-Meteo Terms of Use <https://open-meteo.com/en/terms>`_ (with CC BY 4.0 data attribution to Open-Meteo.com and rate limits); commercial use requires a paid Open-Meteo commercial license or direct Copernicus CEMS access.
* **Copernicus CEMS GloFAS v4:** Licensed under **CC BY 4.0** / Copernicus Emergency Management Service (CEMS) terms. Mandatory attribution: *"Generated using Copernicus Emergency Management Service information."* Neither the European Commission nor ECMWF is responsible for any use made of the information.
* **GEOGLOWS ECMWF v2 & NGA TDX-Hydro:** GEOGLOWS ECMWF v2 forecasts and retrospective simulations are licensed under **CC BY 4.0** with attribution to GEOGLOWS / ECMWF (public CloudFront Zarr stores hosted on AWS Open Data). The underlying **TDX-Hydro** river network is publicly released by the U.S. National Geospatial-Intelligence Agency (NGA); downstream redistributions such as the NOAA hydrofabric apply **CC BY-SA 4.0** — verify the upstream NGA/VPU distribution notice before redistributing derived snap indices.
* **Google FloodHub API:** Data is licensed under **CC BY 4.0**; programmatic API access requires an authorized API key and is subject to the Google APIs Terms of Service and `Google Flood Forecasting <https://developers.google.com/flood-forecasting>`_ pilot access terms. HTTPS is enforced whenever an API key is configured.
* **HydroRIVERS & HydroBASINS (HydroSHEDS):** Freely available for scientific, educational, and commercial use under the HydroSHEDS License Agreement (requiring citation to Lehner & Grill, 2013; subject to redistribution and warranty terms at `hydrosheds.org <https://www.hydrosheds.org/>`_).

Testing
-------

.. code-block:: bash

   # Offline unit tests (no network required)
   pytest openhydronet/maas/tests -m "not canary"

   # Opt-in live canary against Open-Meteo GloFAS and GEOGLOWS
   MAAS_LIVE_CANARY=1 pytest openhydronet/maas/tests/test_canary_live.py -m canary -v

API reference: :doc:`../api/openhydronet.maas`.
