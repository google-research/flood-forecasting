# OpenHydroNet Tutorial

This tutorial shows you how to install and use **OpenHydroNet** from the command line and Python. It has two sections:

1. **[Section 1: Setup and Installation](#section-1-setup-and-installation)** — Installing the software, configuring optional credentials, and preparing datasets.
2. **[Section 2: Using the Backend (CLI Commands and Python APIs)](#section-2-using-the-backend-cli-commands-and-python-apis)** — Running every command-line tool and Python library API across catchment delineation, static attributes, gridded weather archives, basin time series, flood return periods, external flood models (MaaS), hydrological models, and repo-only verification benchmarks.

---

## Section 1: Setup and Installation

### 1.1 System Requirements

Before you start, make sure your computer has:

- **Operating System**: Linux or macOS (Windows users can use native Python/Conda or WSL2).
- **Python**: Version `3.12` or newer.
- **Conda**: [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or [Mamba/Miniforge](https://github.com/conda-forge/miniforge) using `conda-forge`. Conda is the easiest way to install geospatial C libraries like GDAL, GEOS, and PROJ.
- **Disk Space**: At least `10 GB` of free space for code, sample data, and model weights.
- **GPU (Optional)**: An NVIDIA GPU with CUDA speeds up model training, while a CPU is sufficient for testing, fine-tuning small basins, and running inference.

---

### 1.2 Step-by-Step Installation

#### Step 1: Clone the repository

```bash
git clone https://github.com/google-research/flood-forecasting.git
cd flood-forecasting
```

#### Step 2: Create and activate the Conda environment

Use `environments/conda.yml` (or `environments/environment_cpu.yml` for CPU-only machines) to create an environment named `openhydronet`:

```bash
conda env create -f environments/conda.yml
conda activate openhydronet
```

> **Note:** Activate `conda activate openhydronet` whenever you open a new terminal window.

#### Step 3: Install OpenHydroNet

Install the `openhydronet` package in editable mode with `--no-deps` so `pip` registers all command-line tools without overwriting Conda-managed compiled geospatial and PyTorch binaries:

```bash
pip install --no-deps -e .
```

*(If you are installing into a pure-pip / virtual environment without Conda on Python >= 3.12, run `pip install -e .` instead so `pip` installs all dependencies.)*

#### Step 4: Install optional Dynamical.org / GRIB2 dependencies (if needed)

If you plan to read Dynamical.org Icechunk catalogs (`AIFS`, `GFS`, `GEFS`, `IFS_ENS`) or decode native GRIB2 files with `eccodes`, install the optional `dynamical` extra:

```bash
pip install -e ".[dynamical]"
```

#### Step 5: Verify your installation

Check that the primary command-line tools work:

```bash
openhydronet-run --help
delineate-catchment --help
fetch-maas-forecast --help
```

If all commands print help messages, your installation is ready.

---

### 1.3 Credentials and API Keys (Optional)

Pre-extracted Caravan-MultiMet training forcings are publicly readable at `gs://caravan-multimet/v1.1`, and publicly cleared gridded archive snapshots (`CPC`, `IMERG`, `ERA5_LAND`) plus HydroATLAS static-attribute tables live at `gs://open-multimet-public/` (the hosted `0.1°` `HRES` snapshot in `gs://open-multimet-public/` is staged pending ECMWF redistribution clearance, while `0.25°` ECMWF Open Data is CC-BY-4.0; pass URIs explicitly via CLI flags — runtime tools never use implicit bucket defaults). You only need credentials for three optional upstream services:

| Data Source | When You Need It | How to Set It Up |
| :--- | :--- | :--- |
| **NASA Earthdata** | Downloading NASA GPM IMERG V07 satellite rainfall (`build-imerg-archive`, `extract-multimet`, or `multimet-realtime` with `IMERG`). | Create a free account at [urs.earthdata.nasa.gov](https://urs.earthdata.nasa.gov/) and add `machine urs.earthdata.nasa.gov login <USER> password <PASS>` to `~/.netrc` (`chmod 600 ~/.netrc`), or export `EARTHDATA_TOKEN` (or `EARTHDATA_USERNAME` + `EARTHDATA_PASSWORD`) in your environment. |
| **Google Earth Engine (GEE)** | Downloading raw MERIT-Hydro 90 m flow-direction tiles from Earth Engine (`download-merit-d8-tiles`). | Authenticate Application Default Credentials with `gcloud auth application-default login` and pass `--ee-project your-gcp-project-id`. |
| **Google FloodHub API** | Querying live FloodHub gauge forecasts in `openhydronet.maas` (`fetch-maas-forecast`). | Export `export FLOODHUB_API_KEY="YOUR_KEY"` or pass `--floodhub-api-key-file /path/to/key.txt` (`chmod 600`). |

---

### 1.4 Downloading Training Data and Pre-Trained Models

#### Caravan Streamflow and Static Attributes

Global models train on the **Caravan** dataset (streamflow in `mm/day` and static catchment attributes) paired with **MultiMet** weather forcings.

1. Download the [Caravan NetCDF archive (`Caravan-nc.tar.gz`) from Zenodo](https://doi.org/10.5281/zenodo.6522634) and unpack it.
2. Convert the Caravan NetCDF and CSV files into fast Zarr stores (`streamflow.zarr` and `attributes.zarr`) using the built-in converter:

```bash
openhydronet-run convert-caravan \
  --caravan-dir ~/data/Caravan-nc \
  --output-dir ~/data/Caravan-zarr
```

*(You can also point `statics_data_dir`, `targets_data_dir`, and `dynamics_data_dir` directly at local `.nc`/`.nc4` NetCDF directories without converting to Zarr; see [`docs/source/usage/config.rst`](./docs/source/usage/config.rst).)*

#### MultiMet Historical Weather Archives

Pre-extracted MultiMet Zarr time series for global Caravan basins are available in the public Google Cloud Storage bucket `gs://caravan-multimet/v1.1`. If you extract weather forcings or static attributes for your own custom basins without building archives from scratch, pass the explicit read-only URIs from `gs://open-multimet-public/` via `--archive-store` / `--gcs-gdb-uri` (runtime flags stay explicit — there are no silent bucket defaults):

- `gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr` (NOAA CPC gauge precipitation, `0.5°`)
- `gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface.zarr` (NASA IMERG V07 satellite precipitation, `0.1°`)
- `gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr` (ECMWF ERA5-Land reanalysis, `0.1°`, 39 daily variables)
- `gs://open-multimet-public/ancillary-data/hydroatlas` (HydroATLAS v1.0 `BasinATLAS_v10.gdb`, Parquet, `era5_climate/` tables, and `ancillary-data/hydroatlas/riveratlas/` CC-BY-4.0 RiverATLAS v1.0)
- `gs://open-multimet-public/ancillary-data/glofas/glofas_v4/` and `gs://open-multimet-public/ancillary-data/geoglows/geoglows_v2/` (CC-BY-4.0 MaaS static river network assets)
- `gs://open-multimet-public/ancillary-data/ui-pyramids/` (pre-built GeoJSON and MaaS `.npz` river pyramids for the local web UI)
- `gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_1000.parquet` (`1,200` open CC-BY-4.0 basins: `1,003` GRDC + `197` CAMELS-IND) and `benchmark_basins_500.parquet` (`490` Caravan basins)
- `gs://open-multimet-public/caravan-new/caravan-extensions/timeseries/streamflow.zarr` (Caravan Extensions streamflow; includes `337` CC-BY-NC-4.0 basins — `camelscz` `249` + `lamahice` `88`). For strictly commercial workflows, filter those two prefixes out when opening the store:

```python
import xarray as xr

ds = xr.open_zarr(
    "gs://open-multimet-public/caravan-new/caravan-extensions/timeseries/streamflow.zarr",
    storage_options={"token": "anon"},
)
commercial_ids = [
    b for b in ds["basin"].values
    if not str(b).startswith(("camelscz_", "lamahice_"))
]
ds_commercial = ds.sel(basin=commercial_ids)
```

> **Note on ECMWF `0.1°` HRES:** Redistribution clearance is currently pending for the hosted `0.1°` `HRES` staging snapshot. For publicly cleared CC-BY-4.0 HRES forecasts, use `0.25°` ECMWF Open Data (`--source open_data`, `2024-02-29` to present) and WeatherBench 2 (`--source wb2`, `2016-01-01` to `2023-01-10`; note the `2023-01-11`–`2024-02-28` public gap).

If you prefer building your own writable archives, run `build-cpc-archive` / `build-imerg-archive` or point `--archive-store` to your own Zarr store. Note that `gs://open-multimet-public/` is a static snapshot (not continuously updated); use `--source public` or `multimet-realtime` for the newest live days. Each dataset in `gs://open-multimet-public/` retains its upstream license — see `gs://open-multimet-public/LICENSE` and [`NOTICE`](./NOTICE) for attribution and share-alike obligations.

#### Pre-Trained Model Weights

The repository includes a pre-trained global `MeanEmbeddingForecastLSTM` checkpoint inside `pretrained-models/`:

- `pretrained-models/google-floodhub-settings-110-epochs/` (`model_epoch110.pt`, `scaler.zarr`, `config.yml`) — Trained with `HRES`, `GraphCast`, `IMERG`, and `CPC`.

This checkpoint replicates the 2025 generation of Google FloodHub (a former operational model that has since been superseded by a newer model release). See [`pretrained-models/Pretrained-Models-README.md`](./pretrained-models/Pretrained-Models-README.md) for usage and fine-tuning instructions.

---

## Section 2: Using the Backend (CLI Commands and Python APIs)

Below is a summary of the command-line tools installed by `pip install --no-deps -e .` (or `pip install -e .` in a pure-pip environment):

| Category | CLI Command | Purpose |
| :--- | :--- | :--- |
| **Catchment Delineation** | `delineate-catchment` | Trace upstream basin boundaries from `(lat, lon)` outlet points. |
| | `download-hydrography` | Download upstream hydrography datasets (CC-BY-4.0 RiverATLAS v1.0, HydroSHEDS D8 GeoTIFFs, GEOGLOWS v2, etc.). |
| | `download-merit-d8-tiles` | Download `5° × 5°` MERIT-Hydro 90 m flow-direction tiles from Earth Engine. |
| | `slice-continental-dems` | Slice raw HydroSHEDS or MERIT GeoTIFFs into `5° × 5°` `.npy` D8 tiles. |
| **Static Attributes** | `extract-caravan-static` | Extract 216 Caravan/HydroATLAS static attributes for a polygon file. |
| | `extract-caravan-static-batch` | Extract Caravan static attributes across multiple dataset folders or files. |
| **Gridded Weather Archives** | `build-cpc-archive` | Build or update a global NOAA CPC daily precipitation Zarr archive. |
| | `build-imerg-archive` | Build or update a global NASA IMERG V07 daily precipitation Zarr archive. |
| **Weather Time Series** | `extract-multimet` | Extract basin-averaged historical weather time series (single process). |
| | `extract-multimet-dask` | Extract basin-averaged historical weather time series in parallel with Dask. |
| | `multimet-realtime` | Fetch live Cold-Start or Hot-Start weather time series for basins. |
| **Return Periods** | *(Python API)* | Fit USGS Bulletin 17C flood return-period thresholds (`openhydronet.return_periods`). |
| **External Flood Forecasts** | `fetch-maas-forecast` | Fetch external flood forecasts from FloodHub, GloFAS v4, and GEOGLOWS v2. |
| **Hydrological Models** | `openhydronet-run` | Train, continue training, fine-tune, evaluate, run inference, or convert Caravan data. |
| | `openhydronet-schedule-runs` | Run multiple training, evaluation, or fine-tuning jobs across GPUs. |
| **Benchmarks** *(repo-only)* | `python -m benchmarks.<module>` | Run speed and numerical parity benchmarks from a repository checkout (not installed into `site-packages`). |

---

### 2.1 Step 1: Catchment Delineation (`openhydronet.multimet.catchment_delineation`)

Catchment delineation finds the boundary polygon of all land draining into a river at a given `(latitude, longitude)` point. Output polygons use WGS84 geographic coordinates (`EPSG:4326`) and include the drainage area in square kilometers (`km²`).

OpenHydroNet supports two 90-meter (`3-arc-second`) Digital Elevation Models (`--dem`):
- `hydrosheds_90m` (default) — HydroSHEDS 90 m flow-direction tiles (obtain raw GeoTIFFs from [hydrosheds.org](https://www.hydrosheds.org/) and slice them into `5° × 5°` `.npy` tiles with `slice-continental-dems`).
- `merit_hydro_90m` — MERIT-Hydro 90 m flow-direction tiles (obtain via `download-merit-d8-tiles`).

And five delineation modes (`--mode`):
- `dem` (default) — Pure 90 m D8 flow-direction pixel tracing.
- `hybrid` — Snaps to a vector river reach (HydroRIVERS or MERIT-Basins) and traces the 90 m D8 grid inside the outlet catchment.
- `ridgeline` — Dissolves upstream vector unit catchments (HydroBASINS Level 12 or MERIT-Basins).
- `exact_pour_point` — Combines upstream vector unit catchments with a vector-clipped (at the pour point) outlet unit catchment.
- `unit_catchment` — Returns only the local unit catchment polygon containing the point.

#### CLI Commands

**Delineate a single basin (`delineate-catchment`)**:

```bash
delineate-catchment \
  --lat 38.85 \
  --lon -121.05 \
  --id my_basin_01 \
  --dem hydrosheds_90m \
  --mode dem \
  --tiles-dir /path/to/hydrosheds_tiles_5deg \
  --snap-window 12 \
  --output my_basin_01.geojson
```

*(If your `5° × 5°` `.npy` tiles are stored in a GCS bucket, pass `--gcs-uri gs://<your-bucket>/dems/tiles_5deg --cache-dir ~/.cache/openhydronet/hydrosheds_tiles_5deg`.)*

**Delineate many basins from a CSV or Parquet file in parallel**:

Create a CSV file with columns `gauge_id,lat,lon`, then run:

```bash
delineate-catchment \
  --csv gauges.csv \
  --tiles-dir /path/to/hydrosheds_tiles_5deg \
  --workers 8 \
  --output all_basins.geojson
```

**Slice raw continental D8 GeoTIFFs into `5° × 5°` `.npy` tiles (`slice-continental-dems`)**:

```bash
slice-continental-dems \
  --input-tifs /path/to/raw_hydrosheds_tifs/*.tif \
  --output-dir /path/to/hydrosheds_tiles_5deg
```

**Download MERIT-Hydro 90 m D8 tiles from Earth Engine (`download-merit-d8-tiles`)**:

```bash
download-merit-d8-tiles \
  --output-dir /path/to/merit_tiles_5deg \
  --ee-project your-gcp-project-id \
  --bbox -125 32 -114 42 \
  --workers 12
```

#### Python API

```python
from pathlib import Path
from openhydronet.multimet.catchment_delineation import (
    DemDelineator,
    RiverNetwork,
    delineate_hybrid,
)

# 1. Pure 90m DEM delineation using local 5x5 degree D8 tiles
delineator = DemDelineator(
    tiles_dir=Path("/path/to/hydrosheds_tiles_5deg"),
)
feature = delineator.delineate(
    lat=38.85,
    lon=-121.05,
    catchment_id="my_basin_01",
    snap_window_cells=12,
)
print("Area (km²):", feature["properties"]["area_km2"])

# 2. Hybrid vector-river + 90m DEM delineation
rivers = RiverNetwork.from_hydrorivers(
    "/path/to/HydroRIVERS_v10_shp/HydroRIVERS_v10.shp"
)
hybrid_feature = delineate_hybrid(
    dem=delineator,
    network=rivers,
    lat=38.85,
    lon=-121.05,
    catchment_id="my_basin_01",
)
```

---

### 2.2 Step 2: Static Catchment Attributes (`openhydronet.multimet.static_extractor`)

Hydrological models use static catchment attributes (drainage area, elevation, slope, soil clay fraction, forest cover, and long-term climate indices) to learn how different landscapes respond to rain. OpenHydroNet extracts `216` Caravan-compatible attributes by combining **HydroATLAS Level 12** sub-basin properties (`195` attributes), **ERA5-Land** climate indices (`18` attributes: `14` stored indices plus `4` `*_FAO_PM` aliases), and `3` derived attributes (`210` attributes are benchmarked against published Caravan `ref_*` columns). Obtain `BasinATLAS_v10.gdb` directly from [hydrosheds.org](https://www.hydrosheds.org/hydroatlas).

#### CLI Commands

**Extract static attributes for one vector file (`extract-caravan-static`)**:

```bash
# Recommended for external users: pre-extracted basin ERA5-Land timeseries and/or daily gridded ERA5-Land archive
extract-caravan-static \
  --input my_basin_01.geojson \
  --output my_basin_01_static.csv \
  --id-column gauge_id \
  --gdb-path /path/to/BasinATLAS_v10.gdb \
  --era5-source gridded \
  --gridded-era5-uri gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr \
  --workers 4

# Or in default 'auto' mode combining pre-extracted basin timeseries Zarr with gridded fallback
extract-caravan-static \
  --input my_basin_01.geojson \
  --output my_basin_01_static.csv \
  --id-column gauge_id \
  --gdb-path /path/to/BasinATLAS_v10.gdb \
  --era5-timeseries-zarr /path/to/ERA5_LAND/timeseries.zarr \
  --gridded-era5-uri gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr \
  --prefer-gridded-over-hybas \
  --workers 4
```

> **Note on `--era5-cache-dir` (`hybas` mode):** `--era5-cache-dir` expects precomputed continental HydroBASINS Level 12 JSONL climate tables (`<continent>_climate_indices.txt`), which are **not** bundled in the Python package. Stream them directly from `gs://open-multimet-public/ancillary-data/hydroatlas/era5_climate` with `--no-download`, or use `--era5-timeseries-zarr` / `--gridded-era5-uri` for offline or custom-boundary runs. See [`docs/source/usage/static_extractor.rst`](./docs/source/usage/static_extractor.rst) for full source selection details, `hybas` schema documentation, and GCS streaming options.

**Extract static attributes across multiple files (`extract-caravan-static-batch`)**:

```bash
extract-caravan-static-batch \
  --input-files all_basins.geojson \
  --output-dir ./extracted_attributes \
  --id-column gauge_id \
  --gdb-path /path/to/BasinATLAS_v10.gdb \
  --era5-source gridded \
  --gridded-era5-uri gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr \
  --partition-outputs \
  --combine \
  --workers 8
```

*(To stream HydroATLAS GeoParquet exports and precomputed continental `hybas` climate tables directly from the public GCS mirror without downloading to disk, pass `--era5-source hybas --gcs-gdb-uri gs://open-multimet-public/ancillary-data/hydroatlas --gcs-era5-climate-uri gs://open-multimet-public/ancillary-data/hydroatlas/era5_climate --no-download`.)*

#### Python API

```python
from openhydronet.multimet.static_extractor import StaticAttributesExtractor

extractor = StaticAttributesExtractor(
    gdb_path="/path/to/BasinATLAS_v10.gdb",
    era5_source="auto",
    era5_timeseries_zarr="/path/to/ERA5_LAND/timeseries.zarr",
    gridded_era5_uri="/path/to/ERA5_LAND/daily_surface.zarr",
)

# Extract 216 Caravan/HydroATLAS static attributes to a DataFrame and CSV
df = extractor.extract_attributes_from_file(
    input_path="my_basin_01.geojson",
    output_csv_path="my_basin_01_static.csv",
    id_column="gauge_id",
    workers=4,
)
print(df[["area", "ele_mt_sav", "slp_dg_sav", "p_mean", "aridity_ERA5_LAND"]])
```

---

### 2.3 Step 3: Building Gridded Weather Archives (`openhydronet.multimet.gridded_archive_builders`)

To build or extend your own global gridded daily precipitation Zarr archives directly from NOAA and NASA upstream servers, use `build-cpc-archive` and `build-imerg-archive`.

#### CLI Commands

**Build or extend the NOAA CPC unified gauge precipitation archive (`build-cpc-archive`)**:

```bash
build-cpc-archive \
  --target-zarr ./cpc_daily_surface.zarr \
  --start-year 1979 \
  --end-year 2025 \
  --num-workers 8
```

Pass `--extend-archive` to append newly published days to an existing archive.

**Build or extend the NASA IMERG Early V07 daily precipitation archive (`build-imerg-archive`)**:

```bash
# Requires NASA Earthdata credentials in ~/.netrc or $EARTHDATA_TOKEN
build-imerg-archive \
  --target-zarr ./imerg_daily_surface.zarr \
  --start-date 2000-06-01 \
  --end-date 2025-12-31 \
  --source gesdisc \
  --batch-size 30 \
  --num-workers 4
```

#### Python API

```python
from openhydronet.multimet.gridded_archive_builders.build_cpc_archive import (
    build_cpc_archive,
)
from openhydronet.multimet.gridded_archive_builders.build_imerg_archive import (
    build_imerg_archive,
)

# 1. Build or extend a NOAA CPC 0.5-degree daily precipitation Zarr archive
build_cpc_archive(
    target_zarr="./cpc_daily_surface.zarr",
    start_year=2023,
    end_year=2024,
    num_workers=4,
)

# 2. Build or extend a NASA IMERG V07 0.1-degree daily precipitation Zarr archive
build_imerg_archive(
    target_zarr="./imerg_daily_surface.zarr",
    start_date="2024-01-01",
    end_date="2024-01-31",
    source_type="gesdisc",
    num_workers=4,
)
```

---

### 2.4 Step 4: Weather Time-Series Extraction (`openhydronet.multimet.timeseries_extractors`)

Area-weighted daily basin weather time series are saved in Caravan-MultiMet layout at `<output_dir>/<PRODUCT>/timeseries.zarr`.

#### Historical Extraction (`extract-multimet` and `extract-multimet-dask`)

Supported `--products`:
- Core products: `CPC`, `ERA5_LAND`, `IMERG`, `HRES`
- Additional forecast & ensemble products: `AIFS`, `AIFS_ENS`, `GFS`, `GEFS`, `IFS_ENS`, `DYNAMICAL_IMERG`

**Serial CLI example (`extract-multimet`)**:

```bash
extract-multimet \
  --basins-path my_basin_01.geojson \
  --output-dir ./multimet_extracted \
  --products CPC,ERA5_LAND,IMERG \
  --start-date 2020-01-01 \
  --end-date 2023-12-31 \
  --source archive \
  --archive-store CPC=gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
  --archive-store ERA5_LAND=gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr \
  --archive-store IMERG=gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface.zarr \
  --id-column gauge_id
```

**Parallel Dask CLI example (`extract-multimet-dask`)**:

```bash
extract-multimet-dask \
  --basins-path all_basins.geojson \
  --output-dir ./multimet_extracted \
  --products CPC,ERA5_LAND,IMERG \
  --start-date 2015-01-01 \
  --end-date 2023-12-31 \
  --source archive \
  --archive-store CPC=gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
  --archive-store ERA5_LAND=gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr \
  --archive-store IMERG=gs://open-multimet-public/gridded-data-archives/IMERG/daily_surface.zarr \
  --num-workers 8 \
  --memory-limit 8GB \
  --id-column gauge_id
```

*(To include `HRES`, pass your own local archive via `--archive-store HRES=/path/to/hres_daily_surface.zarr`, or use CC-BY-4.0 `0.25°` forecasts with `--source open_data` / `--source wb2`; the hosted `0.1°` `HRES` snapshot in `gs://open-multimet-public/` is staged pending ECMWF redistribution clearance.)*

#### Real-Time Extraction for Operational Forecasting (`multimet-realtime`)

`multimet-realtime` supports two modes (`--mode`):
1. **`coldstart`** — Fetches a **365-day historical spin-up window** (`[t₀ - 365d, t₀]`) plus the **10-day operational forecast** issued on `t₀`.
2. **`hotstart`** (default) — Inspects existing `<output_dir>/<PRODUCT>/timeseries.zarr` stores and downloads only newly elapsed days up to `t₀` plus the new forecast (automatically backfilling 365 days for any newly added basins).

```bash
# Cold-Start: fetch 365 days of spin-up + latest 10-day forecast
multimet-realtime \
  --basins-path my_basin_01.geojson \
  --output-dir ./realtime_forcings \
  --mode coldstart \
  --reference-date latest \
  --products HRES,IMERG,CPC \
  --id-column gauge_id

# Hot-Start: incrementally update an existing store with today's new weather
multimet-realtime \
  --basins-path my_basin_01.geojson \
  --output-dir ./realtime_forcings \
  --mode hotstart \
  --reference-date latest \
  --products HRES,IMERG,CPC
```

#### Python API

```python
from openhydronet.multimet.timeseries_extractors import (
    extract_multimet_serial,
    fetch_realtime_multimet,
)

# 1. Extract historical weather time series from gridded archives
stores = extract_multimet_serial(
    basins="my_basin_01.geojson",
    output_dir="./multimet_extracted",
    products=["CPC", "ERA5_LAND"],
    start_date="2020-01-01",
    end_date="2022-12-31",
    source="archive",
    archive_stores={
        "CPC": "gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr",
        "ERA5_LAND": "gs://open-multimet-public/gridded-data-archives/ERA5_LAND/daily_surface.zarr",
    },
    id_column="gauge_id",
)
print("Extracted Zarr stores:", stores)

# 2. Fetch live Cold-Start or Hot-Start weather forcings
rt_result = fetch_realtime_multimet(
    basins="my_basin_01.geojson",
    output_dir="./realtime_forcings",
    mode="coldstart",
    reference_date="latest",
    products=["HRES", "CPC"],
    id_column="gauge_id",
)
print(rt_result.summary())
```

---

### 2.5 Step 5: Flood Return Periods (`openhydronet.return_periods`)

A **return period** (such as the 2-year, 5-year, 20-year, or 100-year flood) expresses flood severity relative to historical annual peak flows. OpenHydroNet implements the official **USGS Bulletin 17C** methodology (`ReturnPeriodCalculator`):
1. **Multiple Grubbs-Beck Test (`MultipleGrubbsBeckTester`)** — Screens low drought-year outliers (*Potentially Influential Low Floods*, PILFs).
2. **Expected Moments Algorithm (`GEMAFitter`, `fitter='gema'`)** — Fits a Log-Pearson Type III (`LP-III`) extreme-value distribution. Also supports `fitter='simple_lp3'` (`SimpleLogPearson3Fitter`) and `fitter='log_linear'` (`LogLogTrendFitter`).

#### Python API

```python
import numpy as np
import pandas as pd
from openhydronet.return_periods import (
    MultipleGrubbsBeckTester,
    ReturnPeriodCalculator,
)

# Option A: Fit return periods directly from an Annual Maximum Series (m³/s)
annual_peaks = pd.Series(
    [2080, 1670, 1480, 2940, 1560, 2380, 2720, 2860, 2620, 1710, 3150, 1890],
    index=range(2012, 2024),
)
rpc = ReturnPeriodCalculator(peaks_series=annual_peaks, fitter="gema")

# Compute discharge thresholds for 2, 5, 10, 20, 50, and 100-year floods
return_periods = [2, 5, 10, 20, 50, 100]
flood_thresholds = rpc.flow_values_from_return_periods(return_periods)
for rp, q_val in zip(return_periods, flood_thresholds):
    print(f"{rp}-year flood: {q_val:.1f} m³/s")

# Convert any flow value back into an estimated return period (in years)
estimated_rps = rpc.return_periods_from_flow_values([2500.0, 3200.0])

# Option B: Fit return periods from a daily streamflow Series (extracts annual peaks)
# Use water_year_start_month=10 for October-September water years
rng = np.random.default_rng(42)
daily_dates = pd.date_range("1990-01-01", "2023-12-31", freq="D")
seasonal = 40.0 + 30.0 * np.sin(2.0 * np.pi * daily_dates.dayofyear / 365.25)
daily_flow = pd.Series(
    seasonal + rng.lognormal(mean=2.5, sigma=0.8, size=len(daily_dates)),
    index=daily_dates,
)
rpc_daily = ReturnPeriodCalculator(
    hydrograph_series=daily_flow,
    fitter="gema",
    max_missing_days_in_year=30,
    water_year_start_month=10,
)
print(rpc_daily.flow_values_from_return_periods([2, 5, 20, 100]))

# Option C: Run standalone Multiple Grubbs-Beck low-outlier screening
tester = MultipleGrubbsBeckTester(
    data=annual_peaks.values, is_log_transformed=False
)
print("Number of low outliers (klow):", tester.klow)
```

---

### 2.6 Step 6: External Global Flood Models (`openhydronet.maas`)

The **Models-as-a-Service (`openhydronet.maas`)** package queries operational river discharge forecasts, historical reanalysis, and flood return-period thresholds across three global flood forecasting systems for any `(latitude, longitude)` point:

1. **Google FloodHub** (`floodhub`, `FloodHubClient`) — Gauge- and reach-level forecasts and severity thresholds via `https://floodforecasting.googleapis.com/v1` (API key sent via `X-Goog-Api-Key` header; stage-only `METERS` gauges are kept segregated from `m³/s` discharge series).
2. **Copernicus GloFAS v4** (`glofas`, `GloFASClient`) — ECMWF-forced LISFLOOD global `0.05°` river discharge forecasts (deterministic control run, ensemble mean/median/percentiles, and 50 ensemble members) via the Open-Meteo Flood API (`https://flood-api.open-meteo.com/v1/flood`, CC BY 4.0 non-commercial) or local GloFAS Zarr/NetCDF archives.
3. **GEOGLOWS ECMWF v2** (`geoglows`, `GeoGLOWSClient`) — Reach-level streamflow forecasts on ~6.8M global TDX-Hydro reaches (`LINKNO`) via `https://geoglows.ecmwf.int/api/v2` and public anonymous HTTPS Zarr retrospective archives.

Discharge series are normalized to cubic meters per second (**`m³/s`**).

#### CLI Command (`fetch-maas-forecast`)

```bash
export FLOODHUB_API_KEY="YOUR_KEY"  # optional; omit if not querying FloodHub

fetch-maas-forecast \
  --lat 38.6270 \
  --lon -90.2050 \
  --river-id 760684821 \
  --models floodhub,glofas,geoglows \
  --rp-method gema \
  --glofas-reference control \
  --cache-dir ~/.cache/openhydronet/maas \
  --output maas_forecast_bundle.json
```

**Key CLI flags for `fetch-maas-forecast`**:
- `--lat`, `--lon`: Target latitude and longitude in decimal degrees (`EPSG:4326`, required).
- `--cache-dir`: Directory for SQLite caches and optional auxiliary caches (required).
- `--river-networks-dir`: Optional directory containing flat static river network snap indices (`floodhub_network_v1.npz`, `glofas_network_v1.npz`, `geoglows_network_v1.npz`; defaults to `--cache-dir`).
- `--models`: Comma-separated list of providers (`floodhub,glofas,geoglows`).
- `--gauge-id`: Optional Google FloodHub gauge ID.
- `--river-id`: Optional GEOGLOWS v2 9-digit reach ID (`LINKNO`).
- `--reach-id`: Optional HydroRIVERS reach ID (`HYRIV_ID`).
- `--rp-method`: Return-period estimator (`gema` default, `weibull`, or `gumbel`).
- `--glofas-reference`: GloFAS summary series (`control` default, `median`, or `mean`).
- `--forecast-days`: Number of GloFAS forecast days to request (default: `15`).
- `--floodhub-api-key-file`: Optional path to a file containing the FloodHub API key (defaults to `$FLOODHUB_API_KEY`).
- `--no-cache`: Disable local SQLite caches and query upstream APIs directly.
- `--timeout`: Per-socket HTTP request timeout in seconds (default: `12.0`).
- `--output`: Output JSON file path (prints to stdout if omitted).

#### Python API

```python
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

cache_dir = (Path.home() / ".cache" / "openhydronet" / "maas").resolve()
config = MaaSConfig(
    cache_dir=cache_dir,
    river_networks_dir=cache_dir,
    floodhub_api_key=os.environ.get("FLOODHUB_API_KEY", ""),
)

# 1. Resolve matching river reaches (Mississippi River at St. Louis)
reaches = resolve_reaches(
    config, 38.6270, -90.2050, river_id=760684821, fallback_to_api=True
)
print("Resolved reaches:", reaches)

# 2. Fetch multi-model operational forecasts & aligned daily series (in m³/s)
#    glofas_reference: 'control' | 'median' | 'mean'; rp_method: 'gema' | 'weibull' | 'gumbel'
forecasts = fetch_forecasts(
    config,
    38.6270,
    -90.2050,
    river_id=760684821,
    models=["floodhub", "glofas", "geoglows"],
    glofas_reference="control",
    rp_method="gema",
)

# 3. Fetch historical daily discharge, return-period thresholds, & FloodHub gauges
geoglows_id = reaches["geoglows"]["river_id"] or 760684821
historical = fetch_historical(config, "geoglows", river_id=geoglows_id)
thresholds = fetch_return_periods(
    config, "geoglows", river_id=geoglows_id, method="gema"
)
gauges = fetch_gauges(config, (38.0, -91.0, 39.0, -90.0))

# 4. Reuse HTTP sessions and worker pool across multiple queries
with MaaSDataFetcher(config) as fetcher:
    full = fetcher.fetch_forecasts(38.6270, -90.2050, river_id=760684821)
```

---

### 2.7 Step 7: Hydrological Modeling (`openhydronet.model`)

The `openhydronet.model` package trains, fine-tunes, evaluates, and runs inference with PyTorch river forecasting models.

#### Supported Model Architectures (`model:` in `config.yml`)
- **`mean_embedding_forecast_lstm`** (`MeanEmbeddingForecastLSTM`) — Encodes static attributes, hindcast weather products, and forecast weather products with separate multilayer perceptrons (`statics_embedding`, `hindcast_embedding`, `forecast_embedding`), averages available embeddings at each day, and runs a sequential hindcast-to-forecast LSTM with a probabilistic CMAL or regression head. Supports missing-input dropout (`nan_sequence_probability` / `nan_streak_probability`), residual local static fine-tuning (`local_static_embeddings_fc`), and variational data assimilation.
- **`handoff_forecast_lstm`** (`HandoffForecastLSTM`) — Runs a hindcast LSTM over `seq_length` days and passes its final hidden and cell states through a feed-forward handoff network to initialize a separate forecast LSTM over `lead_time` days.

#### CLI Commands (`openhydronet-run` and `openhydronet-schedule-runs`)

Example YAML configurations live in `example-configs/`:
- `example-configs/floodhub-settings-config.yml` — Global `mean_embedding_forecast_lstm` setup.
- `example-configs/handoff-forecast-lstm-config.yml` — Global `handoff_forecast_lstm` setup.
- `example-configs/template_hot_start_config.yml` — Template for saving (`save_state`, `save_state_format`) and loading (`hot_start_path`) daily LSTM states.
- `example-configs/finetune-target-config.yml` — Target fine-tuning setup adapting `static_embedding_fc` and `head` on local streamflow observations.
- `example-configs/finetune-input-config.yml` — Local-input fine-tuning setup adding regional weather forcings under `nan_handling_method: masked_mean` (with optional zero-initialized residual `local_static_embeddings_fc`).
- `example-configs/camels-multimet-mean-embedding-forecast-lstm-assimilation-config.yml` — CAMELS-US setup with variational data assimilation (`assimilation_config`).

**1. Train a new model (`openhydronet-run train`)**:

```bash
openhydronet-run train --config-file example-configs/floodhub-settings-config.yml --gpu 0
```

Flags for `--gpu`:
- `--gpu 0`: Use GPU device `0` (`cuda:0`).
- `--gpu -1`: Force CPU execution (`cpu`).
- Omit `--gpu`: Use the `device:` setting in `config.yml`.

**2. Continue training an interrupted run (`openhydronet-run continue_training`)**:

```bash
openhydronet-run continue_training --run-dir ./runs/my_experiment_run --gpu 0
```

**3. Fine-tune a pre-trained model on local basins (`openhydronet-run finetune`)**:

```bash
openhydronet-run finetune --config-file finetune_config.yml --gpu 0
```

In `finetune_config.yml`, set `base_run_dir` to a pre-trained checkpoint directory (such as `pretrained-models/google-floodhub-settings-110-epochs`) and list the submodules to train under `finetune_modules` (`static_embedding_fc`, `local_static_embeddings_fc`, `hindcast_embeddings_fc`, `forecast_embeddings_fc`, `shared_embeddings_fc`, `hindcast_lstm`, `forecast_lstm`, `head`). See [`pretrained-models/Pretrained-Models-README.md`](./pretrained-models/Pretrained-Models-README.md).

**4. Evaluate a trained model (`openhydronet-run evaluate`)**:

```bash
openhydronet-run evaluate \
  --run-dir ./runs/my_experiment_run \
  --period test \
  --epoch 110 \
  --gpu 0
```

Pass `--assimilate` to enable variational data assimilation during evaluation.

**5. Run operational inference on all dates (`openhydronet-run infer`)**:

```bash
# Standard forecast inference (runs even when target streamflow observations are NaN)
openhydronet-run infer \
  --run-dir ./runs/my_experiment_run \
  --epoch 110

# Forecast inference with variational streamflow data assimilation enabled
openhydronet-run infer \
  --run-dir ./runs/my_experiment_run \
  --epoch 110 \
  --assimilate
```

**6. Convert Caravan NetCDF files to Zarr (`openhydronet-run convert-caravan`)**:

```bash
openhydronet-run convert-caravan \
  --caravan-dir ~/data/Caravan-nc \
  --output-dir ~/data/Caravan-zarr
```

**7. Schedule multiple runs across GPUs (`openhydronet-schedule-runs`)**:

```bash
openhydronet-schedule-runs train \
  --directory ./my_config_files/ \
  --gpu-ids 0 1 2 3 \
  --runs-per-gpu 2
```

#### Python API

```python
from pathlib import Path
from openhydronet.model.utils.config import Config
from openhydronet.model.run import start_run, finetune, eval_run
from openhydronet.model.datautils.convert import convert_caravan_to_zarr

# 1. Convert Caravan NetCDF archive to Zarr from Python
convert_caravan_to_zarr(
    Path("~/data/Caravan-nc").expanduser(),
    Path("~/data/Caravan-zarr").expanduser(),
)

# 2. Load and customize a YAML configuration in Python
cfg = Config(Path("example-configs/floodhub-settings-config.yml"))
cfg.update_config({"epochs": 5, "device": "cpu", "run_dir": Path("./runs")})

# 3. Train a model
start_run(config=cfg, gpu=-1)

# 4. Fine-tune a pre-trained model using a fine-tune config file
finetune(config_file=Path("finetune_config.yml"), gpu=-1)

# 5. Evaluate or run inference on a trained run directory
run_dir = Path("./runs/my_experiment_run")
run_cfg = Config(run_dir / "config.yml")
run_cfg.inference_mode = True
run_cfg.tester_skip_obs_all_nan = False
eval_run(
    config=run_cfg,
    run_dir=run_dir,
    period="test",
    epoch=110,
    gpu=-1,
    assimilate=False,
)
```

---

### 2.8 Step 8: Running Verification Benchmarks (`benchmarks/`, repo-only)

The `benchmarks/` suite lives at the repository root (it is **not** installed into `site-packages`) and is invoked from a repository checkout via `python -m benchmarks.<module>` (see [`benchmarks/README.md`](./benchmarks/README.md) for all flags):

```bash
# 1. Benchmark catchment delineation against the 1,200-basin open CC-BY-4.0 cohort (1,003 GRDC + 197 CAMELS-IND)
python -m benchmarks.catchment_delineation \
  --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_1000.parquet \
  --tiles-dir /path/to/hydrosheds_tiles_5deg \
  --workers 8 \
  --output ./benchmark_out/catchment_results.parquet

# 2. Benchmark Caravan static attribute extraction against 210 reference attributes
python -m benchmarks.static_extractor \
  --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_500.parquet \
  --gdb-path /path/to/BasinATLAS_v10.gdb \
  --era5-source hybas \
  --era5-cache-dir /path/to/era5_climate \
  --workers 8 \
  -o ./benchmark_out/static_benchmark_out

# 3. Benchmark CPC or IMERG gridded archive builders against reference Zarr stores
python -m benchmarks.gridded_archive_builders \
  --product CPC \
  --start-date 2020-01-01 --end-date 2020-01-31 \
  --reference-zarr gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
  --output-dir ./benchmark_out/cpc_archive_bench

# 4. Benchmark weather time-series extraction against canonical Caravan-MultiMet v1.1
python -m benchmarks.timeseries_extractors \
  --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_500.parquet \
  --canonical-dir gs://caravan-multimet/v1.1 \
  --archive-store CPC=gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
  --date-windows 2016-01-01:2023-12-31 \
  --output-dir ./benchmark_out/timeseries_bench

# 5. Benchmark USGS Bulletin 17C return-period calculator
python -m benchmarks.return_periods \
  --mode live \
  --caravan-dir ~/data/Caravan-zarr \
  --output-dir ./benchmark_out/return_periods_bench

# 6. Benchmark hydrological model architectures and hot-start state handoff
python -m benchmarks.model \
  --mode all \
  --basin-file /path/to/basins_25.txt \
  --caravan-dir ~/data/Caravan-zarr \
  --canonical-multimet-dir /path/to/canonical_zarr \
  --reconstructed-multimet-dir /path/to/reconstructed_zarr \
  --output-dir ./benchmark_out/model_bench
```

---

### 2.9 Local Interactive Web UI (`frontend/`, repo-only)

After installing the optional frontend extra (`pip install -e ".[frontend]"`), launch the 8-tab local browser UI from the repository root:

```bash
python -m frontend.server --host 127.0.0.1 --port 8080
```

- **Basemaps:** Switch between the keyless **Shaded Relief** basemap (Esri `World_Shaded_Relief`, no API key or local DEM tiles required) and **Local DEM** (`/api/tiles/dem/{z}/{x}/{y}.png`, served from locally cached HydroSHEDS 90 m elevation tiles).
- **Building River Pyramids:** Sync pre-built pyramids from `gs://open-multimet-public/ancillary-data/ui-pyramids/` directly into `frontend/data/base_layers/river_networks/` (or `$OPENHYDRONET_DATA_DIR/base_layers/river_networks/`) as real files, not symlinks, or build local `z2`/`z4` GeoJSON and MaaS `.npz` river pyramids from CC-BY-4.0 RiverATLAS v1.0 and MaaS network directories with `frontend/tools/build_river_pyramids.py`:

```bash
python -m frontend.tools.build_river_pyramids \
  --output-dir frontend/data/base_layers/river_networks \
  --riveratlas-path ~/.cache/openhydronet/data/riveratlas/RiverATLAS_v10.gdb \
  --river-networks-dir ~/.cache/openhydronet/data \
  --models glofas,geoglows
```

See [`docs/source/usage/frontend.rst`](./docs/source/usage/frontend.rst) for all environment variables and workflow tabs.
