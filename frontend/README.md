# OpenHydroNet Interactive Web Platform (`frontend`)

> **Do you need these tools?**
> If you only want to train or evaluate flood forecasting models on existing basins, you do **not** need to run the interactive web server. Pre-built basin datasets are available in `gs://caravan-multimet/v1.1`, and publicly redistributable archives (`CPC`, `IMERG`, `ERA5_LAND`, HydroATLAS v1.0, and ERA5-Land climate indices) are hosted in `gs://open-multimet-public/` as **explicit opt-in URIs** (there are no silent runtime defaults; see `gs://open-multimet-public/LICENSE` and [`NOTICE`](../NOTICE) for per-dataset license terms). You can run models directly from the command line with `openhydronet-run` (see the top-level [`README.md`](../README.md)). Use the repo-only `frontend` web server (`python -m frontend.server`) when you want a browser interface to view weather forecasts, compare external river forecasts, delineate new watershed boundaries on a map, extract basin attributes, or run interactive forecasts.

> **Research & Experimental Only:** Forecasts shown in this web platform are for research and exploratory analysis only and must **not** be used for operational flood warnings or life-safety decisions.

---

## Overview

The `frontend` package runs a local web server and browser interface for OpenHydroNet. All spatial coordinates use `EPSG:4326` latitude and longitude degrees, and all dates use UTC (`YYYY-MM-DD`).

| Browser Tab | Module | What It Does | Resolution & Units |
| :--- | :--- | :--- | :--- |
| **Weather Viewer** (`#tab-weather`) | `frontend.weather_engine`, `frontend.weather_viewer` | Displays global weather forecast maps, wind particle animations, point values, and basin time series across all 8 supported products: **ECMWF** (`HRES`, `IFS ENS`, `AIFS`), **NOAA** (`GFS`, `GEFS`, `HRRR`, `CPC`), and **NASA** (`IMERG`). | `0.25°` unified global grid; precipitation in `mm/h` (rate) and `mm` (accumulation), temperature in `°C`, pressure in `hPa`, wind in `m/s` |
| **Models-as-a-Service (MaaS) Hub** (`#tab-maas`) | `frontend.maas_engine`, `frontend.maas_viewer` | Compares live river discharge forecasts from three global providers: **Google FloodHub**, **Copernicus GloFAS** (with a **GloFAS Reference** selector — `Control (Unperturbed)`, `Ensemble Median`, or `Ensemble Mean` — driving both the plotted line and the consensus / return-period exceedance summary, plus `+ Ensemble` 50-member trajectories and `+ Range` `Min–Max` envelope toggles in Forecast View), and **GEOGLOWS ECMWF** (with a symmetric **GEOGLOWS** reference selector — `Ensemble Median`, `Ensemble Mean`, or `High-Res (HRES)` — plus `+ Ensemble` 51-member trajectories and `+ Range` `Min–Max` envelope toggles), plotting points at each model's native prediction cadence (daily or 3-hourly) with USGS Bulletin 17C flood return period thresholds (`return_periods`). | River reaches (`EPSG:4326`); discharge in `m³/s` ($\text{m}^3/\text{s}$) |
| **Basin Delineation** (`#tab-delineation`) | `frontend.delineator`, `frontend.river_indexer` | Traces upstream watershed boundaries (`Polygon` / `MultiPolygon`) from any map click using 90 m D8 flow-direction grids (**HydroSHEDS 90 m DEM ↔ HydroRIVERS** or **MERIT-Hydro 90 m DEM ↔ MERIT-Basins**) or custom GeoJSON uploads. | `3 arc-second` (~`90 m`); drainage area in $\text{km}^2$ |
| **Geographical Features** (`#tab-geo-features`) | `frontend.static_attributes` | Computes and maps 216 Caravan static catchment attributes from HydroATLAS v1.0 (`BasinATLAS_v10.gdb`) Level-12 sub-basins and ERA5-Land (1981–2020) climate averages. | Level-12 sub-basins; area-weighted averages ($\ge 80\%$ valid coverage) |
| **Historical Archives** (`#tab-training`) | `frontend.historical_zarr`, `frontend.jobs` | Extracts historical basin meteorological time series from configured local or GCS Zarr archives into a unified multi-basin Zarr store (`historical_training_master.zarr`) and browses saved local archives. For multi-basin model training use `openhydronet-run train` from the CLI; for interactive single-basin adaptation use the **Fine-Tuning** tab. | Daily (`1D`) UTC steps; precipitation in `mm/day`, radiation in `W/m²`, pressure in `kPa` |
| **Fine-Tuning** (`#tab-finetuning`) | `frontend.finetune_service` | Fine-tunes pretrained or user `BaseModel` checkpoints on local catchment CSV data (`precip`, `temp`, `streamflow`) with interactive module freeze/unfreeze controls and train/validation hydrograph diagnostics. | Daily (`1D`) UTC steps; precipitation in `mm/day`, temperature in `°C`, discharge in `mm/day` or `m³/s` |
| **Forecasting & Data Assimilation** (`#tab-forecasting`) | `frontend.realtime_forecast_service`, `frontend.forecast_zarr` | Runs 365-day Cold-Start spin-up (saving LSTM hidden/cell state via `save_state`) and incremental Hot-Start updates (loading prior state via `load_state_from_disk`), Nudging or Embedding Variational data assimilation, and interactive What-If weather scaling. | Daily (`1D`) UTC lead steps; discharge in `m³/s` and `mm/day` |
| **Account & Profile Workspace** (`#tab-account`) | `frontend.profile_manager` | Manages isolated per-user workspaces (`catchments/`, `statics/`, `dynamics/`, `realtime/`, `targets/`, `assimilation/`, `models/`, `forecasts/`, `maas/`, `jobs/`). | Local directory tree under `frontend/data/profiles/<username>/` |

---

## Prerequisites & Optional Environment Variables

Activate the Conda environment and install the package with the optional `frontend` extra (which installs `Pillow`):

```bash
conda activate openhydronet
pip install -e ".[frontend]"
```

If you also plan to download operational gridded weather feeds for the Weather Viewer with `frontend.weather_fetcher.cli` (Dynamical.org Icechunk catalogs and native GRIB2 decoding), include the `dynamical` extra as well:

```bash
pip install -e ".[frontend,dynamical]"
```

You can configure local dataset caches, explicit opt-in GCS archive URIs, and API credentials using the following optional environment variables:

| Environment Variable | Default Path / Value | Purpose |
| :--- | :--- | :--- |
| `OPENHYDRONET_DATA_DIR` | `<repo>/frontend/data` | Root directory for local server data, including user profiles (`profiles/`), shared layers, and archives. |
| `OPENHYDRONET_PROFILES_DIR` | `frontend/data/profiles` | Root directory where per-user profile workspaces (`<dir>/<username>/`) and user model runs are stored. |
| `FLOOD_FORECASTING_REPO_DIR` | Repository root containing `frontend/` | Repository root used to locate pre-trained checkpoints in `pretrained-models/`. |
| `OPENHYDRONET_WEATHER_DATA_DIR` | `~/.cache/openhydronet/weather` | Local directory where `python -m frontend.weather_fetcher.cli --data-dir <dir>` stores global weather forecast grids for the Weather Viewer. |
| `FLOODHUB_API_KEY` | `~/.cache/openhydronet/floodhub_api_key` | Google FloodHub API key required to query live FloodHub discharge forecasts in the MaaS Hub. |
| `HYDROATLAS_GDB_PATH` | `~/.cache/openhydronet/data/hydroatlas` | Local path to HydroATLAS v1.0 (`BasinATLAS_v10.gdb`) or directory of `hybas_*_lev12_v1c.geoparquet` files for static attribute extraction. |
| `ERA5_CLIMATE_CACHE_DIR` | `~/.cache/openhydronet/data/era5_climate` | Local cache directory for pre-computed ERA5-Land 1981–2020 catchment climate indices. |
| `OPENHYDRONET_EE_PROJECT` | *(none)* | Google Cloud project ID for Google Earth Engine when downloading missing MERIT-Hydro 90 m D8 tiles on demand. |
| `OPENHYDRONET_HYDROATLAS_GCS_URI` | *(unset; explicit opt-in)* | Explicit GCS URI for HydroATLAS v1.0 ancillary data (e.g., `gs://open-multimet-public/ancillary-data/hydroatlas/BasinATLAS_v10.gdb`). Never falls back silently. |
| `OPENHYDRONET_ERA5_CLIMATE_GCS_URI` | *(unset; explicit opt-in)* | Explicit GCS URI for pre-computed ERA5-Land climate indices (e.g., `gs://open-multimet-public/ancillary-data/hydroatlas/era5_climate`). |
| `OPENHYDRONET_ERA5_ARCHIVE_URI`, `OPENHYDRONET_CPC_ARCHIVE_URI`, `OPENHYDRONET_IMERG_ARCHIVE_URI`, `OPENHYDRONET_HRES_ARCHIVE_URI` | *(unset; explicit opt-in)* | Explicit local or GCS Zarr archive URIs for historical extraction (`CPC`, `IMERG`, `ERA5_LAND` public examples live in `gs://open-multimet-public/`; redistribution clearance is pending for the hosted `0.1°` `HRES` staging snapshot — use CC-BY-4.0 `0.25°` ECMWF Open Data / WeatherBench 2 via `--source open_data` / `--source wb2`; see `gs://open-multimet-public/LICENSE` and [`NOTICE`](../NOTICE)). |

---

## Quick Start Examples

### 1. Start the Local Web Server

The interactive frontend is **repository-only** (not packaged in the PyPI wheel). Run it directly from a checkout of this repository:

```bash
# Start the local web server (listens on http://127.0.0.1:8080 by default):
python -m frontend.server --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` in your browser.

### 2. Build River Network Vector Pyramids (Optional)

To pre-build simplified river network `.geojson` overview files and MaaS `.npz` spatial pyramids for fast map rendering:

```bash
python -m frontend.tools.build_river_pyramids --output-dir frontend/data/base_layers/river_networks
```

Pass `--river-networks-dir`, `--riveratlas-path` (CC-BY-4.0 RiverATLAS v1.0 `.gpkg`/`.gdb`/`.shp` or directory; alias `--hydrorivers-shp`), or `--merit-rivers-dir` to specify source river network files.

### 3. Python API Usage

```python
from frontend.server import OpenHydroNetHandler, run_server
from frontend.delineator import HydroDelineator
from frontend.static_attributes import get_attributes_extractor
from frontend import realtime_forecast_service

# Initialize the 90 m D8 watershed delineator:
delineator = HydroDelineator('hydroatlas')

# Start the local HTTP server programmatically:
run_server(host='127.0.0.1', port=8080)
```

---

## What to Watch Out For

- **Localhost binding (`127.0.0.1`) & `Host`/CORS/header hardening:** The server binds to `127.0.0.1` by default because profile and workspace endpoints accept a client-supplied username without password authentication. Do not pass `--host 0.0.0.0` on an untrusted network. By default, the server accepts only loopback `Host` headers (`localhost`, `127.0.0.1`, `::1`) even when bound to `0.0.0.0` or `::`, and only the bound address when bound to a specific non-loopback IP; pass `--allowed-hosts` or set `OPENHYDRONET_ALLOWED_HOSTS` to authorize additional `Host` hostnames. CORS (`Access-Control-Allow-Origin`) reflects only a single, exact-port loopback `http(s)` `Origin`, and only when bound to loopback or when that loopback host is in the effective allowed-hosts list (so non-loopback bindings do not reflect loopback origins); mutating `POST` requests also enforce matching `Origin`/`Referer` and `Content-Type: application/json`. Requests with duplicate single-value headers (`Host`, `Origin`, `Referer`, `Sec-Fetch-Site`, `Content-Type`, `Content-Length`, `Transfer-Encoding`, or `X-User-Profile`) are rejected with HTTP `400`.
- **Explicit opt-in public archives & licensing:** OpenHydroNet never silently falls back to `gs://open-multimet-public/` at runtime. Set the desired `OPENHYDRONET_*_URI` environment variables explicitly and review `gs://open-multimet-public/LICENSE` and [`NOTICE`](../NOTICE) for per-dataset license terms (including non-commercial restrictions on the free Open-Meteo Flood API and MERIT datasets).
- **80% valid spatial coverage threshold:** Area-weighted catchment aggregation requires at least **80%** of the polygon's area to have finite (non-`NaN`) values. If fewer than 80% of a basin is covered by valid data on a given date, the extracted value is set to `NaN`.
- **Cold-Start before Hot-Start:** Before running a Hot-Start forecast for a basin, run a Cold-Start forecast first so the model executes the 365-day historical spin-up and writes a saved `(h, c)` state file (`save_state`) to `models/hot_start/`.
- **Default forecast model:** The Forecasting tab uses the pre-trained checkpoint in `pretrained-models/google-floodhub-settings-110-epochs` by default (or any fine-tuned checkpoint saved in the active user profile's model inventory). It is a former operational architecture trained on historical 1982–2023 MultiMet forcings and handles absent live inputs via masked mean-embedding dropout. Your basin must have every static attribute listed under `static_attributes` in that run's `config.yml`; otherwise the forecast stops with a `KeyError` that names the missing attributes.
- **Local 90 m DEM tiles & upstream hydrography:** Exact 90 m D8 watershed delineation requires 5° × 5° flow-direction `.npy` tiles in `frontend/data/base_layers/dem/<dem_id>/tiles_5deg` or `~/.cache/openhydronet/data/`. Use `download-merit-d8-tiles` (MERIT-Hydro via Earth Engine) or `download-hydrography` (for HydroSHEDS v1 90 m D8 tiles, run `download-hydrography --dataset hydrosheds-dir-3s ...` **followed by** `slice-continental-dems` to create the 5° × 5° `.npy` tiles; `download-hydrography` also downloads CC-BY-4.0 RiverATLAS v1.0, GEOGLOWS v2, and installs MERIT-Basins / GloFAS v4 archives) before running offline. The frontend automatically discovers CC-BY-4.0 `RiverATLAS_v10` before falling back to `HydroRIVERS_v10.shp`.

---

## Command-Line Arguments Reference (`python -m frontend.server`)

| Flag / Variable | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--host` | `str` | `127.0.0.1` | Host interface address to bind the HTTP server to. Use `127.0.0.1` for local use. |
| `--port`, `-p` | `int` | `8080` | TCP port number for the HTTP server (overrides the `PORT` environment variable). |
| `--allowed-hosts` | `str` | loopback-only (or bound non-loopback IP) | Comma-separated list of allowed `Host` header hostnames (overrides `OPENHYDRONET_ALLOWED_HOSTS`). |
| `PORT` | env var (`int`) | `8080` | Fallback TCP port used when `--port` / `-p` is not passed on the command line. |
| `OPENHYDRONET_ALLOWED_HOSTS` | env var (`str`) | Not set | Fallback comma-separated list of allowed `Host` header hostnames when `--allowed-hosts` is omitted. Defaults to loopback-only (`localhost`, `127.0.0.1`, `::1`) on loopback or wildcard (`0.0.0.0`, `::`) bindings, or the bound IP on a specific non-loopback binding. |

---

## Running Tests

Run the frontend unit and integration test suite with `pytest`:

```bash
pytest frontend/tests
```
