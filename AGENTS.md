# AGENTS.md — OpenHydroNet Contributor & AI Agent Guide

This guide documents the repository layout, CLI entry points, scientific and
engineering invariants, and verification commands for **OpenHydroNet**
(`openhydronet`, Python >= 3.12, Apache-2.0).

> **Naming note:** The legacy v1 package name was `googlehydrology`. Always use
> `openhydronet` in v2 across imports, CLI commands, configuration files,
> environment variables, and documentation.

---

## 1. Repository Layout & Packaging Boundary

OpenHydroNet separates its installable Python package from repository-only
applications and benchmark harnesses:

- **`openhydronet/`** *(installable Python wheel & sdist)*
  - `openhydronet.model` — PyTorch flood forecasting models
    (`MeanEmbeddingForecastLSTM`, `HandoffForecastLSTM`, `BaseModel`), dataset
    loaders, scalers, training, evaluation, cold-start/hot-start state handoff,
    and data assimilation.
  - `openhydronet.multimet` — Watershed delineation (`catchment_delineation`),
    216 Caravan static catchment attributes (`static_extractor`), daily gridded
    precipitation archive builders (`gridded_archive_builders`), historical and
    real-time meteorological forcing extractors (`timeseries_extractors`), and
    shared spatial/zonal/storage utilities (`utils`).
  - `openhydronet.return_periods` — USGS Bulletin 17C (GEMA) / Log-Pearson
    Type III return-period quantiles and causal flood-event forecast evaluation
    (`forecast_evaluation`).
  - `openhydronet.maas` — Models-as-a-Service (MaaS) unified fetcher for
    external global river forecasts (Google FloodHub, Copernicus GloFAS,
    GEOGLOWS ECMWF).
  - `openhydronet.utils` — Shared path, HTTP, locking, and security helpers
    (`safety`, `file_paths`, `http`, `locks`).
- **`frontend/`** *(repository-only; excluded from built wheel/sdist)* — Local
  interactive web server (`python -m frontend.server`, optional extra
  `.[frontend]`).
- **`benchmarks/`** *(repository-only; excluded from built wheel/sdist)* —
  Canonical benchmark suite (`python -m benchmarks.<module>`) verifying
  numerical parity against Caravan, Caravan-MultiMet v1.1, HydroATLAS v1.0, and
  USGS Bulletin 17C (`peakfqr` / `MGBT`).
- **`docs/`**, **`example-configs/`**, **`pretrained-models/`**,
  **`tutorial/`**, **`environments/`** — Documentation, reference YAML configs,
  pretrained checkpoints, tutorials, and Conda specs.

**Strict boundary rule:** Never import `frontend` or `benchmarks` from inside
`openhydronet/`. Installed wheels must remain completely self-contained.

---

## 2. CLI Entry Points (14 Console Scripts)

All console scripts are declared in `pyproject.toml` under `[project.scripts]`:

| Command | Target | Purpose |
| :--- | :--- | :--- |
| `openhydronet-run` | `openhydronet.model.run:_main` | Train, fine-tune, or evaluate forecasting models from a YAML config. |
| `openhydronet-schedule-runs` | `openhydronet.model.run_scheduler:_main` | Schedule multiple training/evaluation runs across available devices. |
| `delineate-catchment` | `openhydronet.multimet.catchment_delineation.cli:main` | Delineate upstream watershed polygons and drainage areas from 90 m D8 grids. |
| `download-hydrography` | `openhydronet.multimet.catchment_delineation.tools.download_hydrography:main` | Download upstream hydrography (CC-BY-4.0 `riveratlas`, `geoglows-v2`, HydroSHEDS / HydroRIVERS) and install local `merit-basins` / `glofas-v4` archives. |
| `download-merit-d8-tiles` | `openhydronet.multimet.catchment_delineation.tools.download_merit_d8_tiles:main` | Download MERIT-Hydro 90 m D8 flow-direction tiles. |
| `slice-continental-dems` | `openhydronet.multimet.catchment_delineation.tools.slice_continental_dems:main` | Slice continental DEM rasters into 5-degree D8 tiles. |
| `extract-caravan-static` | `openhydronet.multimet.static_extractor.cli:main` | Extract 216 Caravan static catchment attributes for a basin shapefile/GeoJSON. |
| `extract-caravan-static-batch` | `openhydronet.multimet.static_extractor.batch_runner:main` | Batch-extract Caravan static attributes across multiple datasets. |
| `build-cpc-archive` | `openhydronet.multimet.gridded_archive_builders.build_cpc_archive:main` | Build or incrementally extend a 0.5-degree NOAA CPC daily Zarr archive. |
| `build-imerg-archive` | `openhydronet.multimet.gridded_archive_builders.build_imerg_archive:main` | Build or incrementally extend a 0.1-degree NASA GPM IMERG V07 daily Zarr archive. |
| `extract-multimet` | `openhydronet.multimet.timeseries_extractors.runner:main` | Serially extract basin-averaged MultiMet forcing time series to Zarr. |
| `extract-multimet-dask` | `openhydronet.multimet.timeseries_extractors.dask_runner:main` | Parallel Dask extraction of basin-averaged MultiMet time series from archives. |
| `multimet-realtime` | `openhydronet.multimet.timeseries_extractors.realtime:main` | Fetch real-time forcing updates for Cold-Start or Hot-Start forecasting. |
| `fetch-maas-forecast` | `openhydronet.maas.cli:main` | Fetch and align live/historical river forecasts from FloodHub, GloFAS, and GEOGLOWS. |

---

## 3. Scientific & Engineering Invariants

Do not violate these invariants when modifying or extending the codebase:

1. **Missing data stays `NaN`:**
   - Never silently substitute `0.0`, apply `ffill`/`bfill`, impute gaps, mask
     missing observations into fake valid values, or fall back silently to a
     different variable or data source.
   - Missing observations and failed/insufficient-coverage aggregations must
     remain `NaN`.

2. **NASA GPM IMERG V07 only & 48-granule completeness:**
   - Ingest IMERG Early **V07** only (`precipitation` in upstream NetCDF-4/HDF5
     granules, stored as `imerg_precipitation` in `mm/day`).
   - In local HDF5 mode (`--local-format=h5`), all **48 unique half-hourly
     granules** for the UTC day must be present, and all 48 half-hourly values
     at a grid cell must be finite for the daily accumulation at that cell to
     be finite; any cell with a missing half-hour is `NaN`.

3. **Exact spherical `cos(lat)` zonal weights & `>= 80%` valid coverage:**
   - Polygon-to-grid reductions use exact spherical latitude-band mean
     `cos(lat)` area weighting (`ZonalWeightCalculator` and `ZonalWeightMatrix`
     in `openhydronet/multimet/utils/zonal.py`).
   - A basin reduction requires at least **80%** of total basin weight to be
     finite (`MIN_VALID_COVERAGE_FRACTION = 0.80`); below that threshold the
     result is `NaN`.
   - Extracted basin forcing stores write a companion
     `<prefix>_missing_fraction` variable alongside each product.

4. **Contiguous `1D` daily axes & publication lag:**
   - Gridded and basin-level Zarr time axes must be contiguous daily (`1D`)
     UTC sequences with no skipped dates.
   - Gridded archive builders cap incremental extension probes using
     `MAX_PUBLICATION_LAG_DAYS = 7` (`build_cpc_archive.py` and
     `build_imerg_archive.py`).

5. **Zarr schemas, units, UTC+0 left-labeling, and 1-indexed `lead_time`:**
   - **Gridded daily archives:** 3D `(time, latitude, longitude)` for
     historical/analysis products (`CPC`, `IMERG`, `ERA5_LAND`) and 4D
     `(time, lead_time, latitude, longitude)` for forecast products (`HRES`).
   - **Basin-level MultiMet Zarr stores:** 2D `(basin, date)` for
     historical/analysis series and 3D `(basin, date, lead_time)` for forecast
     series (`float32`).
   - **Standardized units:** precipitation in `mm/day`, temperature in `°C` (or
     `K` where specified by the product schema), radiation in `W/m²`, pressure
     in `kPa`, wind in `m/s`, and streamflow/discharge in `mm/day` or `m³/s`.
   - **Timestamps:** UTC+0 daily windows (`00:00:00` to `24:00:00` UTC),
     **left-labeled** at midnight (`YYYY-MM-DD`).
   - **Lead times:** **1-indexed** `lead_time` (`1..10` for 10-day forecasts).

6. **Train-only scalers, state handoff, and Option A causal flood evaluation:**
   - Fit feature and target scalers strictly on training data only; never leak
     validation or test statistics.
   - **Cold-Start vs. Hot-Start:** Cold-Start runs the full historical spin-up
     (e.g., 365-day hindcast) and persists LSTM hidden/cell state via
     `model.save_state(...)`. Hot-Start resumes from a saved state via
     `model.load_state_from_disk(...)` for incremental updates. Always run
     Cold-Start before Hot-Start.
   - **Option A causal onset precision:** In
     `openhydronet.return_periods.forecast_evaluation`, `causal=True` is the
     default for `evaluate_forecast_return_periods`. A lead-`L` (`L >= 1`)
     forecast for valid day `t_sim` is issued on day `t_sim - L` and must
     strictly precede an observed flood onset on `t_obs`
     (`t_sim - L <= t_obs - 1`), bounding the late-forecast tolerance to
     `c = min(window_days, max(0, L - 1))` while allowing full early warning up
     to `window_days`. In `compute_precision_recall_f1_single_rp`, passing
     `lead_day` enables this mode and defaults `late_window_days` to `c` when
     omitted:
     - **Pre-onset filtering:** Simulated up-crossings whose in-bounds issue
       day `t_sim - L` falls while `obs[t_sim - L] >= obs_thresh` (already
       flooding) or non-finite are excluded from precision (neither hit nor
       false alarm). When `t_sim < L`, day `0` (`obs[0]`) is checked instead:
       excluded if `obs[0] >= obs_thresh` or non-finite, and kept if finite and
       below `obs_thresh`.
     - **Onset-to-onset matching:** Events are raw upward threshold crossings
       (no dead-band; interior `NaN` gaps do not split an exceedance).
       Remaining pre-onset simulated crossings must match an observed **onset**
       (up-crossing) in `[t_sim - c, t_sim + window_days]`. Observed onsets are
       still evaluated for recall against simulated exceedances in
       `[t_obs - window_days, t_obs + c]`, so missed onsets remain penalized in
       recall and F1.
     - **Boundary-predecessor `NaN` non-evaluability:** In causal onset mode,
       if a simulated crossing's precision window left boundary
       `lo = max(0, t_sim - c)` has `lo > 0`, `obs[lo] >= obs_thresh`, and a
       non-finite predecessor `obs[lo - 1]`, that crossing is marked
       non-evaluable and excluded from precision unless a confirmed observed
       onset already falls inside `[lo, t_sim + window_days]` (preserving
       confirmed hits). Any non-finite day inside `[lo, t_sim + window_days]`
       also excludes the crossing from precision.

7. **Explicit-URI policy (zero silent cloud fallbacks):**
   - Never silently fall back at runtime to `gs://open-multimet-public/` or any
     other remote bucket.
   - Remote archive and ancillary URIs must always be supplied explicitly by
     the caller via CLI flags or environment variables.

8. **Native-resolution synthetic test fixtures:**
   - Tests for spatial alignment, coordinate wrapping, zonal weighting, or
     temporal alignment must use spatially/temporally varying synthetic grids
     at native-like resolution rather than fake constant arrays that can mask
     indexing, transposition, or weight-normalization bugs.

9. **Security & open-source hygiene:**
   - Use `openhydronet.utils.safety` (shared across `openhydronet` and
     `frontend`) for SSRF defense and IP pinning
     (`validate_public_https_url`, `resolve_public_https_ips`), symlink and
     NTFS-junction rejection (`is_link_or_junction`,
     `assert_no_symlink_components`, `validate_safe_directory`), and
     `O_NOFOLLOW` regular-file opens (`open_nofollow_regular_fd`).
   - Never add plaintext secret CLI flags (pass credentials via `~/.netrc` or
     environment variables such as `EARTHDATA_TOKEN` and `FLOODHUB_API_KEY`).
   - Respect all third-party dataset licenses and attributions documented in
     `NOTICE` (including non-commercial restrictions on free Open-Meteo Flood
     API and MERIT datasets).
   - Keep all files strictly public open-source with zero private paths,
     internal URLs, or personal usernames.

---

## 4. Development, Testing & Verification Commands

Run these from the repository root (Python 3.12 with `pip install -e ".[dev,docs]"`):

```bash
# Unit & integration test suite (excluding GPU and live-network canary tests)
pytest -m "not gpu and not canary"

# Linting and formatting (Ruff: line-length=80, single quotes, LF endings)
# Matches .github/workflows/pytest-ci.yml (legacy openhydronet/model uses a reduced rule set)
ruff check --select E9,F63,F7,F82,S602,S605 openhydronet benchmarks frontend
ruff check openhydronet/utils openhydronet/return_periods openhydronet/multimet openhydronet/maas openhydronet/model/tests/test_forecast_evaluation_integration.py benchmarks frontend docs/tools
ruff format --check openhydronet/utils openhydronet/return_periods openhydronet/multimet openhydronet/maas openhydronet/model/tests/test_forecast_evaluation_integration.py benchmarks frontend docs/tools

# Sphinx documentation build (warnings treated as errors)
SPHINXOPTS="-W" make -C docs html

# Verify llms.txt and llms-full.txt are up to date
python docs/tools/build_llms_txt.py --check

# Regenerate llms.txt and llms-full.txt after documentation changes
python docs/tools/build_llms_txt.py
```
