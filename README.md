# OpenHydroNet: Riverine Flood Forecasting

[![Documentation](https://img.shields.io/badge/docs-readthedocs-blue.svg)](https://openhydronet.readthedocs.io/)

OpenHydroNet (`google-research/flood-forecasting`) is an open-source Python library for global daily river streamflow and flood forecasting.

Built on [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology) (see [`NOTICE`](./NOTICE)), OpenHydroNet trains, fine-tunes, evaluates, and runs deep learning hydrological models alongside modular data pipelines for catchment delineation, Caravan static attribute extraction, MultiMet gridded meteorological archives and basin time series, USGS Bulletin 17C flood return periods, and external multi-model operational flood forecasts (Models-as-a-Service).

The forecasting models combine:
- **Past weather (*hindcasts*):** Historical rain, snow, temperature, radiation, and pressure from satellites, rain gauges, reanalyses, and weather models.
- **Future weather (*forecasts*):** Predicted weather over the forecast horizon (typically 7 to 10 days).
- **Static basin attributes:** Catchment properties such as drainage area (km²), elevation, slope, soil, land cover, and climatology.

The deep learning architectures in this repository (`MeanEmbeddingForecastLSTM` and `HandoffForecastLSTM`) are **former operational models** that powered earlier generations of [Google FloodHub](https://sites.research.google/floods/). A newer model release has since replaced them in production.

> *This is not an officially supported Google product. This project is not eligible for the Google Open Source Software Vulnerability Rewards Program.*

---

## Quick Links

- **Step-by-Step Tutorial (Setup, CLIs & Python APIs):** [`TUTORIAL.md`](./TUTORIAL.md)
- **Interactive Tutorial Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google/github/google-research/flood-forecasting/blob/main/tutorial/OpenHydroNet_Tutorial.ipynb) ([YouTube Walkthrough](https://www.youtube.com/watch?v=431Kr3mxidU))
- **Full Documentation (ReadTheDocs):** [openhydronet.readthedocs.io](https://openhydronet.readthedocs.io/)
- **Release Notes & v1 → v2 Migration Guide:** [`CHANGELOG.md`](./CHANGELOG.md)
- **AI / Coding-Agent Documentation:** [`AGENTS.md`](./AGENTS.md), [`llms.txt`](./llms.txt), [`llms-full.txt`](./llms-full.txt)
- **Pre-Built Caravan-MultiMet Dataset:** `gs://caravan-multimet/v1.1` ([Shalev & Kratzert, 2024](https://arxiv.org/abs/2411.09459), *Caravan MultiMet: Extending Caravan with Multiple Weather Nowcasts and Forecasts*)
- **Public Gridded Archives & Ancillary Data (explicit opt-in URIs):** `gs://open-multimet-public/` — pass URIs explicitly via `--archive-store`, `--gcs-gdb-uri`, or `OPENHYDRONET_*_URI` (no silent runtime defaults; see `gs://open-multimet-public/LICENSE` and [`NOTICE`](./NOTICE) for per-dataset license terms):
  - Gridded weather archives: `gridded-data-archives/{CPC,IMERG,ERA5_LAND}/daily_surface.zarr` (redistribution clearance is pending for the hosted `0.1°` `HRES` staging snapshot; use CC-BY-4.0 `0.25°` ECMWF Open Data / WeatherBench 2 via `--source open_data` / `--source wb2`)
  - Hydrography & MaaS networks: `ancillary-data/hydroatlas/` (including `ancillary-data/hydroatlas/riveratlas/` CC-BY-4.0 RiverATLAS v1.0), `ancillary-data/glofas/glofas_v4/`, `ancillary-data/geoglows/geoglows_v2/`, and `ancillary-data/ui-pyramids/`
  - Benchmark cohorts: `ancillary-data/benchmarks/benchmark_basins_1000.parquet` (`1,200` open CC-BY-4.0 basins: `1,003` GRDC + `197` CAMELS-IND) and `benchmark_basins_500.parquet` (`490` Caravan basins)
  - Caravan Extensions streamflow: `caravan-new/caravan-extensions/timeseries/streamflow.zarr` (contains `337` CC-BY-NC-4.0 basins — `camelscz` `249` + `lamahice` `88`; filter out gauge IDs starting with `camelscz_` or `lamahice_` when strictly commercial licensing is required)
- **Pre-Trained Global Model Checkpoint:** [`pretrained-models/Pretrained-Models-README.md`](./pretrained-models/Pretrained-Models-README.md)

---

## What Is Inside This Repository

All installable Python modules live under the single `openhydronet` namespace:

| Package | Path | What It Does | Detailed Guide |
| :--- | :--- | :--- | :--- |
| **Forecasting Models** | [`openhydronet/model/`](./openhydronet/model/) | Trains, fine-tunes, evaluates, and runs deep learning river flow models (`MeanEmbeddingForecastLSTM`, `HandoffForecastLSTM`), including variational data assimilation, hot-start state handoff (`.npz` / `.csv`), training-time input dropout, and Zarr + NetCDF input support (`openhydronet-run`, `openhydronet-schedule-runs`). | [`pretrained-models/Pretrained-Models-README.md`](./pretrained-models/Pretrained-Models-README.md) |
| **Watershed Delineation** | [`openhydronet/multimet/catchment_delineation/`](./openhydronet/multimet/catchment_delineation/) | Traces upstream river basin boundaries (`Polygon` / `MultiPolygon`) and calculates drainage area (km²) from 90-meter (`3-arc-second`) D8 flow-direction maps and hydrography networks (`delineate-catchment`, `download-hydrography`, `download-merit-d8-tiles`, `slice-continental-dems`). | [`openhydronet/multimet/catchment_delineation/README.md`](./openhydronet/multimet/catchment_delineation/README.md) |
| **Static Basin Attributes** | [`openhydronet/multimet/static_extractor/`](./openhydronet/multimet/static_extractor/) | Computes 216 Caravan-compatible static attributes from HydroATLAS v1.0 (`BasinATLAS_v10.gdb`) Level 12 and ERA5-Land climate indices (`extract-caravan-static`, `extract-caravan-static-batch`). | [`openhydronet/multimet/static_extractor/README.md`](./openhydronet/multimet/static_extractor/README.md) |
| **Gridded Weather Archives** | [`openhydronet/multimet/gridded_archive_builders/`](./openhydronet/multimet/gridded_archive_builders/) | Downloads daily global precipitation grids from NOAA CPC (`0.5°`) and NASA GPM IMERG V07 (`0.1°`) into Zarr archives (Zarr v3 by default without consolidated metadata; `build-cpc-archive`, `build-imerg-archive`). | [`openhydronet/multimet/gridded_archive_builders/README.md`](./openhydronet/multimet/gridded_archive_builders/README.md) |
| **Basin Weather Time Series** | [`openhydronet/multimet/timeseries_extractors/`](./openhydronet/multimet/timeseries_extractors/) | Computes area-weighted daily weather time series over watershed polygons from historical archives (`extract-multimet`, `extract-multimet-dask`) and live operational feeds (`multimet-realtime`). | [`openhydronet/multimet/timeseries_extractors/README.md`](./openhydronet/multimet/timeseries_extractors/README.md) |
| **External Flood Forecasts (MaaS)** | [`openhydronet/maas/`](./openhydronet/maas/) | Queries, aligns, and compares operational river forecasts and return-period thresholds across Google FloodHub, Copernicus GloFAS v4, and GEOGLOWS ECMWF v2 (`fetch-maas-forecast`). | [`openhydronet/maas/README.md`](./openhydronet/maas/README.md) |
| **Flood Return Periods** | [`openhydronet/return_periods/`](./openhydronet/return_periods/) | Computes flood return periods using the official USGS Bulletin 17C methodology (`MultipleGrubbsBeckTester` + `GEMAFitter` Expected Moments Algorithm) and causal flood-event forecast evaluation. | [`openhydronet/return_periods/README.md`](./openhydronet/return_periods/README.md) |
| **Verification Benchmarks** *(repo-only)* | [`benchmarks/`](./benchmarks/) | Standalone verification suite (run via `python -m benchmarks.<module>`, not installed into `site-packages`) checking numerical parity against Caravan, Caravan-MultiMet v1.1, HydroATLAS, and USGS `peakfqr`/`MGBT`. | [`benchmarks/README.md`](./benchmarks/README.md) |
| **Interactive Web UI** *(repo-only)* | [`frontend/`](./frontend/) | Local browser platform (run via `python -m frontend.server`, not packaged into wheels) for weather maps, MaaS flood comparison, basin delineation, static attributes, fine-tuning, and live forecasting with data assimilation; includes keyless `Shaded Relief` vs. `Local DEM` basemaps and `frontend/tools/build_river_pyramids.py` for building UI/MaaS river pyramids. | [`frontend/README.md`](./frontend/README.md) |

---

## Installation

We recommend **Conda** (`conda-forge`) to install Python (>= 3.12), PyTorch (>= 2.10), and geospatial C libraries (GDAL, GEOS, PROJ):

```bash
# 1. Clone the repository
git clone https://github.com/google-research/flood-forecasting.git
cd flood-forecasting

# 2. Create and activate the Conda environment
conda env create -f environments/conda.yml
conda activate openhydronet

# 3. Install OpenHydroNet in editable mode (--no-deps preserves Conda-managed compiled binaries)
pip install --no-deps -e .
```

If you prefer a pure-pip / virtual environment without Conda (Python >= 3.12), install dependencies directly with `pip install -e .`.

Optional extras for Dynamical.org Icechunk catalogs and native GRIB2 decoding:

```bash
pip install -e ".[dynamical]"
```

For full setup details (including NASA Earthdata `~/.netrc` configuration, Earth Engine authentication, and `$FLOODHUB_API_KEY`), see **Section 1** of [`TUTORIAL.md`](./TUTORIAL.md#section-1-setup-and-installation).

---

## Quick Start

### 1. Prepare Caravan Streamflow & Static Data

OpenHydroNet supports **Zarr** stores (`attributes.zarr`, `streamflow.zarr`) as well as direct reads from local **NetCDF** (`.nc` / `.nc4`) directories (see [`docs/source/usage/config.rst`](./docs/source/usage/config.rst)).

1. Download the Caravan NetCDF archive (`Caravan-nc.tar.gz`) from [Zenodo](https://doi.org/10.5281/zenodo.6522634) and unpack it.
2. Convert Caravan NetCDF/CSV directories into Zarr stores:
   ```bash
   openhydronet-run convert-caravan --caravan-dir ~/data/Caravan-nc --output-dir ~/data/Caravan-zarr
   ```
3. Stream MultiMet forcings directly from Google Cloud Storage by setting `dynamics_data_dir: gs://caravan-multimet/v1.1` in your YAML configuration file (or point to a local directory). For custom basins, pass explicit read-only URIs from `gs://open-multimet-public/` (for example `gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr` or `gs://open-multimet-public/ancillary-data/hydroatlas`) to `extract-multimet` / `extract-caravan-static` as shown in [`TUTORIAL.md`](./TUTORIAL.md).

### 2. Train, Fine-Tune, Evaluate, and Run Forecasts

```bash
# Train a model from scratch using a YAML configuration file
openhydronet-run train --config-file example-configs/floodhub-settings-config.yml

# Continue an interrupted training run
openhydronet-run continue_training --run-dir /path/to/your/model_run/

# Fine-tune a pre-trained global model on local basins
openhydronet-run finetune --config-file /path/to/your/finetune-config.yml

# Evaluate accuracy metrics (NSE, KGE) on the test period
# (Add --assimilate to enable variational data assimilation)
openhydronet-run evaluate --run-dir /path/to/your/model_run/

# Generate predictions for all dates (including days without gauge observations)
openhydronet-run infer --run-dir /path/to/your/model_run/
```

See **Section 2** of [`TUTORIAL.md`](./TUTORIAL.md#section-2-using-the-backend-cli-commands-and-python-apis) for end-to-end CLI and Python API walkthroughs for every subpackage.

---

## Forecasting Models & Pre-Trained Checkpoints

### Model Architectures

- **Mean-Embedding-Forecast-LSTM (`mean_embedding_forecast_lstm`):** Embeds static attributes and each weather product separately and averages available embeddings at each day before running the hindcast and forecast LSTMs ([`openhydronet/model/modelzoo/mean_embedding_forecast_lstm.py`](./openhydronet/model/modelzoo/mean_embedding_forecast_lstm.py)). Supports missing-input dropout (`nan_sequence_probability` / `nan_streak_probability`), residual local static fine-tuning (`local_static_embeddings_fc`), and gradient-based variational data assimilation ([`openhydronet/model/evaluation/assimilation.py`](./openhydronet/model/evaluation/assimilation.py)).
  - **FloodHub History:** Former operational model for [Google FloodHub](https://sites.research.google/floods/) (2025 generation; superseded by a newer model release).
  - **Paper:** Gauch, Martin, et al. "[How to deal with missing input data](https://hess.copernicus.org/articles/29/6221/2025/)." *Hydrology and Earth System Sciences* (2025).
- **Handoff-Forecast-LSTM (`handoff_forecast_lstm`):** Runs a hindcast LSTM up to the forecast issue date, then passes its hidden and cell states through a nonlinear handoff network to initialize a separate forecast LSTM ([`openhydronet/model/modelzoo/handoff_forecast_lstm.py`](./openhydronet/model/modelzoo/handoff_forecast_lstm.py)).
  - **FloodHub History:** Former operational model for [Google FloodHub](https://sites.research.google/floods/) (2024 generation; superseded by later model releases).
  - **Paper:** Nearing, Grey, et al. "[Global prediction of extreme floods in ungauged watersheds](https://www.nature.com/articles/s41586-024-07145-1)." *Nature* (2024).

### Example Configurations & Pre-Trained Weights

- **Example YAML Configurations ([`example-configs/`](./example-configs/)):**
  - [`floodhub-settings-config.yml`](./example-configs/floodhub-settings-config.yml): Global Caravan-MultiMet training setup for `mean_embedding_forecast_lstm` (2025 FloodHub generation settings).
  - [`handoff-forecast-lstm-config.yml`](./example-configs/handoff-forecast-lstm-config.yml): Global Caravan-MultiMet training setup for `handoff_forecast_lstm` (2024 FloodHub generation settings).
  - [`template_hot_start_config.yml`](./example-configs/template_hot_start_config.yml): Template configuration for saving and reloading LSTM states (`save_state`, `save_state_format`, `hot_start_path`).
  - [`finetune-target-config.yml`](./example-configs/finetune-target-config.yml): Target fine-tuning setup adapting `static_embedding_fc` and `head` on local streamflow observations.
  - [`finetune-input-config.yml`](./example-configs/finetune-input-config.yml): Local-input fine-tuning setup adding regional weather forcings under `nan_handling_method: masked_mean` (with optional zero-initialized residual `local_static_embeddings_fc`).
  - [`camels-multimet-mean-embedding-forecast-lstm-config.yml`](./example-configs/camels-multimet-mean-embedding-forecast-lstm-config.yml): 531-basin CAMELS-US benchmark setup for `mean_embedding_forecast_lstm`.
  - [`camels-multimet-mean-embedding-forecast-lstm-assimilation-config.yml`](./example-configs/camels-multimet-mean-embedding-forecast-lstm-assimilation-config.yml): 531-basin CAMELS-US setup with variational data assimilation (`assimilation_config`).
  - [`camels-multimet-handoff-forecast-lstm-config.yml`](./example-configs/camels-multimet-handoff-forecast-lstm-config.yml): 531-basin CAMELS-US benchmark setup for `handoff_forecast_lstm`.
- **Pre-Trained Global Checkpoint ([`pretrained-models/`](./pretrained-models/)):**
  - [`pretrained-models/google-floodhub-settings-110-epochs/`](./pretrained-models/google-floodhub-settings-110-epochs/): Global `mean_embedding_forecast_lstm` trained with `HRES`, `GraphCast`, `IMERG`, and `CPC` (`model_epoch110.pt`, `scaler.zarr`, `config.yml`).
  - See [`pretrained-models/Pretrained-Models-README.md`](./pretrained-models/Pretrained-Models-README.md) for evaluation and fine-tuning instructions.

---

## Third-Party Data & API Licensing Notices

OpenHydroNet source code is licensed under Apache-2.0 (with NeuralHydrology BSD-3-Clause attribution preserved in [`NOTICE`](./NOTICE)). OpenHydroNet does **not** bundle or redistribute third-party hydrography, elevation, meteorological, or operational flood forecast datasets. Users accessing external datasets or APIs through OpenHydroNet tools are responsible for complying with each provider's license and terms of service:

- **HydroSHEDS / HydroBASINS / HydroRIVERS** (Lehner et al., 2008; Lehner & Grill, 2013): Subject to the [HydroSHEDS License Agreement](https://www.hydrosheds.org/) (scientific, educational, and commercial use; redistribution subject to dataset terms). **HydroATLAS** (Linke et al., 2019) is licensed under **CC BY 4.0**.
- **MERIT Hydro / MERIT-Basins** (Yamazaki et al., 2019; Lin et al., 2019): MERIT Hydro is subject to **CC BY-NC 4.0 / ODbL 1.0** terms (and Google Earth Engine Terms of Service when downloaded via `download-merit-d8-tiles`); MERIT-Basins is licensed under **CC BY-NC-SA 4.0**.
- **Copernicus CEMS GloFAS v4 & ERA5-Land:** Licensed under **CC BY 4.0** / Copernicus terms (attribution required; neither the European Commission nor ECMWF is responsible for any use made of the information or data).
- **Open-Meteo Flood API** (used by `openhydronet.maas.glofas` for live GloFAS queries): Free public endpoint is licensed under **CC BY 4.0 for non-commercial use only**; commercial usage requires an Open-Meteo commercial license or local GloFAS Zarr/NetCDF archives.
- **Google FloodHub API** (`openhydronet.maas.floodhub`): Data licensed under **CC BY 4.0**; programmatic API access is subject to Google APIs Terms of Service and Flood Forecasting pilot access terms.
- **GEOGLOWS ECMWF v2 & NGA TDX-Hydro** (`openhydronet.maas.geoglows`): GEOGLOWS ECMWF v2 forecasts and retrospective flows are **CC BY 4.0** (via AWS Open Data); the underlying NGA TDX-Hydro network is publicly released by NGA (downstream redistributions such as NOAA hydrofabric apply **CC BY-SA 4.0**).
- **ECMWF Open Data, WeatherBench 2, NOAA CPC / GFS / GEFS, dynamical.org, and NASA GPM IMERG V07** (requires free NASA Earthdata Login): Subject to each provider's attribution and data-use policies (see [`openhydronet/multimet/README.md`](./openhydronet/multimet/README.md)).

---

## Issue Reporting

If you encounter a bug, please open an issue on the [GitHub Issue Tracker](https://github.com/google-research/flood-forecasting/issues) with steps to reproduce it and the expected result.
