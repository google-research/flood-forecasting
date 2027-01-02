# Changelog

All notable changes to OpenHydroNet (`google-research/flood-forecasting`) are documented in this file.

## [2.0.0] - 2027-01-XX

OpenHydroNet `v2.0.0` is a major release that renames the package from `googlehydrology` to `openhydronet`, consolidates hydrological modeling, MultiMet data pipelines, USGS Bulletin 17C flood frequency analysis, and Models-as-a-Service (MaaS) flood forecast clients under one `openhydronet` namespace, enforces an explicit-URI policy with no silent cloud defaults, and ships machine-readable AI documentation (`AGENTS.md`, `llms.txt`, `llms-full.txt`).

### Breaking Changes

- **Package & Namespace Rename (`googlehydrology` → `openhydronet`):**
  - Distribution name changed from `googlehydrology` to `openhydronet` (requires Python `>= 3.12`).
  - All modeling imports moved from `googlehydrology.*` to `openhydronet.model.*`.
  - Modeling CLIs renamed from `googlehydrology-run` / `googlehydrology-schedule-runs` to `openhydronet-run` / `openhydronet-schedule-runs`.
  - Default Conda environment renamed to `openhydronet` (`environments/conda.yml`).
- **Explicit-URI Policy (No Silent Cloud Defaults):**
  - Runtime CLIs and Python APIs no longer fall back silently to hardcoded `gs://` buckets. Pass explicit URIs or local paths via `--archive-store`, `--gcs-uri`, `--gcs-gdb-uri`, `--gridded-era5-uri`, or `OPENHYDRONET_*_URI` environment variables.
- **Removed Legacy Tools & Alerting:**
  - Removed the legacy top-level `tools/` directory, all email/SMTP alerting code, and `.github/workflows/publish-pypi.yml` (releases are distributed via GitHub Releases).
- **Repo-Only Directories Excluded from Wheels/SDists:**
  - `frontend/` (local web UI, `python -m frontend.server`, optional extra `openhydronet[frontend]`) and `benchmarks/` (canonical verification suite, `python -m benchmarks.<module>`) are repository-only tools and are not installed into `site-packages`.

### Added

- **New Subpackages under `openhydronet`:**
  - `openhydronet.multimet`: Catchment delineation (`catchment_delineation`), Caravan/HydroATLAS static attribute extraction (`static_extractor`), gridded daily precipitation archive builders (`gridded_archive_builders`), and area-weighted historical + real-time basin weather time-series extractors (`timeseries_extractors`).
  - `openhydronet.return_periods`: USGS Bulletin 17C flood frequency analysis (`MultipleGrubbsBeckTester`, `GEMAFitter`, `ReturnPeriodCalculator`) and causal multi-lead flood-event forecast evaluation (`evaluate_forecast_return_periods`).
  - `openhydronet.maas`: Models-as-a-Service (MaaS) client unifying live and historical river discharge (`m³/s`) forecasts and return-period thresholds across Google FloodHub, Copernicus GloFAS v4, and GEOGLOWS ECMWF v2.
  - `openhydronet.utils`: Shared file-path, HTTP, locking, atomic-write, and safety helpers (`openhydronet.utils.safety`, shared across `openhydronet` and `frontend`).
- **14 Registered CLI Entry Points (`pyproject.toml`):**
  - Modeling: `openhydronet-run`, `openhydronet-schedule-runs`
  - Catchment delineation & hydrography: `delineate-catchment`, `download-hydrography`, `download-merit-d8-tiles`, `slice-continental-dems`
  - Static basin attributes: `extract-caravan-static`, `extract-caravan-static-batch`
  - Gridded weather archives: `build-cpc-archive`, `build-imerg-archive`
  - Basin weather time series: `extract-multimet`, `extract-multimet-dask`, `multimet-realtime`
  - External flood forecasts (MaaS): `fetch-maas-forecast`
- **Upstream Hydrography Downloader & CC-BY-4.0 RiverATLAS v1.0 Support:**
  - Added `download-hydrography` CLI (`download-hydrography --list`) to download upstream hydrography datasets directly from their official publishers, including CC-BY-4.0 RiverATLAS v1.0 (`--riveratlas-path` / `RiverNetwork.from_riveratlas`), HydroSHEDS v1 90 m D8 flow-direction GeoTIFFs, GEOGLOWS v2, and local archive installers for MERIT-Basins and GloFAS v4.
- **Target & Local-Input Fine-Tuning Configs:**
  - Added `example-configs/finetune-target-config.yml` (output head and static embedding adaptation) and `example-configs/finetune-input-config.yml` (local weather forcing adaptation with `nan_handling_method: masked_mean` and optional zero-initialized residual `local_static_embeddings_fc`).
- **Repository-Only Interactive Web UI & Canonical Benchmarks:**
  - `frontend/` local 8-tab browser UI (`python -m frontend.server`), river pyramid builder (`frontend/tools/build_river_pyramids.py`), and keyless `Shaded Relief` basemap alongside `Local DEM`.
  - `benchmarks/` 6-module verification suite (`python -m benchmarks.<module>`) including the 1,200-basin open CC-BY-4.0 `benchmark_basins_1000.parquet` cohort (`1,003` GRDC + `197` CAMELS-IND).
- **AI-Readable Documentation:**
  - Added `AGENTS.md`, `llms.txt`, and `llms-full.txt` (generated via `docs/tools/build_llms_txt.py`) for coding agents and LLM tools.

### Fixed

- **Option A Causal Onset-Precision Evaluation (`openhydronet.return_periods.forecast_evaluation`):**
  - Axis 0 of `obs_2d` and `sim_2d` must be indexed by **valid (target) dates** (matching `tester.py`'s *shape* after slicing `time_step >= 1`, not its issue-date coordinate; align column `k` to valid date `D + k - 1`). When `causal=True` (default), simulated up-crossings whose in-bounds forecast issue day `t_sim - L` falls while observed flow is already flooding (`>= obs_thresh`) or non-finite are excluded from precision (neither hit nor false alarm); when `t_sim < L`, day `0` (`obs[0]`) is checked instead (excluded if `>= obs_thresh` or non-finite, kept if finite and `< obs_thresh`). Remaining pre-onset simulated crossings must match an observed onset (raw up-crossing, no mandatory dead-band) within `[t_sim - c, t_sim + window_days]` where `c = min(window_days, max(0, L - 1))`. If the window left boundary `lo = max(0, t_sim - c)` has `lo > 0`, `obs[lo] >= obs_thresh`, and a non-finite predecessor `obs[lo - 1]`, the crossing is excluded as non-evaluable unless a confirmed observed onset already falls inside `[lo, t_sim + window_days]` (preserving confirmed hits). Missed onsets remain penalized in recall and F1.

---

## v1 → v2 Migration Guide

See [`docs/source/usage/migration.rst`](./docs/source/usage/migration.rst) for the complete Sphinx guide. Key migration steps:

1. **Update Python & Package Installation:**
   - Upgrade to Python `>= 3.12`.
   - Recreate your Conda environment from `environments/conda.yml` (`conda activate openhydronet`) and install with `pip install --no-deps -e .` (or `pip install -e .` in a pure-pip environment).
   - Install optional extras if needed: `pip install -e ".[dynamical]"` (Dynamical.org Icechunk & `eccodes`) or `pip install -e ".[frontend]"` (repo-only web UI).
2. **Update Python Imports:**
   - Replace `googlehydrology.` with `openhydronet.model.` across scripts and notebooks:
     - `from googlehydrology.utils.config import Config` → `from openhydronet.model.utils.config import Config`
     - `from googlehydrology.run import start_run, eval_run` → `from openhydronet.model.run import start_run, eval_run`
     - `from googlehydrology.modelzoo import get_model` → `from openhydronet.model.modelzoo import get_model`
3. **Update CLI Commands:**
   - `googlehydrology-run` → `openhydronet-run` (supports `train`, `continue_training`, `finetune`, `evaluate`, `infer`, `convert-caravan`).
   - `googlehydrology-schedule-runs` → `openhydronet-schedule-runs`.
4. **Provide Explicit Data URIs & Paths:**
   - Pass explicit paths or `gs://` URIs to MultiMet and benchmark CLIs (`--archive-store`, `--tiles-dir` / `--gcs-uri` + `--cache-dir`, `--gdb-path` / `--gcs-gdb-uri`) and configure `OPENHYDRONET_*_URI` environment variables for `frontend/` if reading hosted archives from `gs://open-multimet-public/`.
5. **Convert or Point to Caravan Data:**
   - Use `openhydronet-run convert-caravan --caravan-dir <nc_dir> --output-dir <zarr_dir>` to generate `streamflow.zarr` and `attributes.zarr` (direct NetCDF reads remain supported).
6. **Review Removed Features:**
   - Scripts previously under `tools/` and SMTP/email alert utilities have been removed in `v2.0.0`.
