==========================
v1 to v2 Migration Guide
==========================

OpenHydroNet ``v2.0.0`` renames the package from ``googlehydrology`` to
``openhydronet``, expands the library with modular data pipelines
(``multimet``, ``return_periods``, ``maas``, ``utils``), enforces explicit data
URIs with no silent cloud fallbacks, and moves the web UI and verification
benchmarks into repo-only directories.

This guide summarizes every breaking change and how to update existing v1
scripts, configs, and workflows.

.. contents:: On this page
   :local:
   :depth: 2

1. Environment & Package Installation
-------------------------------------

OpenHydroNet ``v2.0.0`` requires **Python >= 3.12** and **PyTorch >= 2.10**.

.. code-block:: bash

   # Recreate the Conda environment under the new name
   conda env create -f environments/conda.yml
   conda activate openhydronet

   # Install in editable mode (--no-deps preserves Conda binaries)
   pip install --no-deps -e .

Optional extras:

* ``pip install -e ".[dynamical]"`` — Dynamical.org Icechunk catalogs
  (``AIFS``, ``AIFS_ENS``, ``GFS``, ``GEFS``, ``IFS_ENS``,
  ``DYNAMICAL_IMERG``) and ``eccodes`` GRIB2 decoding.
* ``pip install -e ".[frontend]"`` — Dependencies for the repository-only local
  web UI (``python -m frontend.server``).

2. Python Import Changes
------------------------

All modeling modules that previously lived at the top level of
``googlehydrology`` now live under ``openhydronet.model``:

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - v1 (``googlehydrology``)
     - v2 (``openhydronet``)
   * - ``import googlehydrology``
     - ``import openhydronet``
   * - ``from googlehydrology.utils.config import Config``
     - ``from openhydronet.model.utils.config import Config``
   * - ``from googlehydrology.run import start_run, eval_run``
     - ``from openhydronet.model.run import start_run, eval_run``
   * - ``from googlehydrology.modelzoo import get_model``
     - ``from openhydronet.model.modelzoo import get_model``
   * - ``from googlehydrology.datautils.convert import convert_caravan_to_zarr``
     - ``from openhydronet.model.datautils.convert import convert_caravan_to_zarr``
   * - ``from googlehydrology.evaluation import get_tester``
     - ``from openhydronet.model.evaluation import get_tester``

New v2 subpackages live directly under ``openhydronet``:

* ``openhydronet.multimet`` (catchment delineation, static attribute extractor,
  gridded archive builders, and MultiMet time-series extractors)
* ``openhydronet.return_periods`` (USGS Bulletin 17C return periods and causal
  flood-event forecast evaluation)
* ``openhydronet.maas`` (Models-as-a-Service clients for Google FloodHub,
  Copernicus GloFAS v4, and GEOGLOWS ECMWF v2)
* ``openhydronet.utils`` (shared path, HTTP, locking, atomic-write, and safety
  utilities, including ``openhydronet.utils.safety`` shared across
  ``openhydronet`` and ``frontend``)

3. CLI Command Changes
----------------------

Modeling CLIs were renamed to match the new package name:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - v1 Command
     - v2 Command
   * - ``googlehydrology-run``
     - ``openhydronet-run`` (``train``, ``continue_training``, ``finetune``, ``evaluate``, ``infer``, ``convert-caravan``)
   * - ``googlehydrology-schedule-runs``
     - ``openhydronet-schedule-runs``

``v2.0.0`` also registers 12 additional CLIs (14 total):
``delineate-catchment``, ``download-hydrography``, ``download-merit-d8-tiles``,
``slice-continental-dems``, ``extract-caravan-static``,
``extract-caravan-static-batch``, ``build-cpc-archive``,
``build-imerg-archive``, ``extract-multimet``, ``extract-multimet-dask``,
``multimet-realtime``, and ``fetch-maas-forecast``.

4. Explicit-URI Policy
----------------------

In ``v2.0.0``, runtime tools never fall back silently to hardcoded ``gs://``
buckets. Always pass data locations explicitly:

* **MultiMet extraction:** pass ``--archive-store PRODUCT=URI`` when using
  ``--source archive``, or use ``--source public`` / ``--source open_data`` for
  live upstream feeds.
* **Catchment delineation:** pass ``--tiles-dir`` (local or ``gs://`` with
  ``--cache-dir``) or ``--gcs-uri`` + ``--cache-dir``; pass
  ``--riveratlas-path`` (or ``--hydrorivers-shp``) for HydroSHEDS hybrid/vector
  modes.
* **Static attributes:** pass ``--gdb-path`` (or ``--gcs-gdb-uri``) and
  ``--era5-source`` explicitly.
* **Local web UI (``frontend/``):** configure ``OPENHYDRONET_*_URI``
  environment variables to opt into hosted ``gs://open-multimet-public/``
  archives (see :doc:`frontend`).

5. Fine-Tuning & Caravan Zarr Conversion
----------------------------------------

* Use ``openhydronet-run convert-caravan --caravan-dir <nc_dir> --output-dir <zarr_dir>``
  to convert Caravan NetCDF/CSV directories into ``streamflow.zarr`` and
  ``attributes.zarr`` (direct local NetCDF reads remain supported).
* For fine-tuning the shipped pre-trained checkpoint, start from the two new
  example configs: ``example-configs/finetune-target-config.yml`` (target
  fine-tuning) and ``example-configs/finetune-input-config.yml`` (local-input
  fine-tuning with optional residual ``local_static_embeddings_fc``). Always
  override ``dynamics_data_dir``, ``targets_data_dir``, and
  ``statics_data_dir`` explicitly in fine-tuning configs.

6. Removed & Repo-Only Components
---------------------------------

* **Removed:** The legacy top-level ``tools/`` directory, email/SMTP alert
  utilities, and ``.github/workflows/publish-pypi.yml`` (releases are
  distributed via GitHub Releases) were removed in ``v2.0.0``.
* **Repo-only:** ``frontend/`` (``python -m frontend.server``) and
  ``benchmarks/`` (``python -m benchmarks.<module>``) are excluded from built
  wheels and sdists and are run directly from a repository checkout.
* **Return-period evaluation:** ``evaluate_forecast_return_periods`` now
  enforces Option A strict causal onset precision by default (``causal=True``).
  Pass ``causal=False`` if you need to reproduce legacy symmetric
  ``±window_days`` crossing-vs-exceedance matching (Nearing et al., 2024). See
  :doc:`return_periods`.
