# OpenHydroNet Canonical Benchmark Suite (`benchmarks/`)

> **Do you need these tools?**
> Most users training or running flood forecasting models do not need to run this benchmark suite. These repo-only command-line harnesses are intended for contributors and researchers verifying numerical parity against published reference datasets after modifying data extractors, catchment delineation, return period fitting, or model architectures.

The `benchmarks/` package is a **repository-only** suite (not packaged into wheels or installed into `site-packages`, and registering no console scripts). Run every benchmark module directly from the repository root via `python -m benchmarks.<module>` to evaluate `openhydronet` components against published reference datasets (Caravan, Caravan-MultiMet v1.1 `gs://caravan-multimet/v1.1`, HydroATLAS v1.0, and USGS Bulletin 17C `peakfqr` / `MGBT`).

---

## 1. Available Benchmark Modules (Repo-Only Invocation)

| Command | Python Module | Target Package / Submodule | Reference Ground Truth |
| :--- | :--- | :--- | :--- |
| **`python -m benchmarks.catchment_delineation`** | [`benchmarks.catchment_delineation`](./catchment_delineation.py) | `openhydronet.multimet.catchment_delineation` | `1,200` global gauges (`benchmark_basins_1000.parquet`) & `490` Caravan gauges (`benchmark_basins_500.parquet`) |
| **`python -m benchmarks.static_extractor`** | [`benchmarks.static_extractor`](./static_extractor.py) | `openhydronet.multimet.static_extractor` | `210` published Caravan reference attributes (`ref_*`) across `490` Caravan basins |
| **`python -m benchmarks.gridded_archive_builders`** | [`benchmarks.gridded_archive_builders`](./gridded_archive_builders.py) | `openhydronet.multimet.gridded_archive_builders` | Reference `CPC` (`0.5°`) & `IMERG` (`0.1°`) `daily_surface.zarr` archives |
| **`python -m benchmarks.timeseries_extractors`** | [`benchmarks.timeseries_extractors`](./timeseries_extractors.py) | `openhydronet.multimet.timeseries_extractors` | Canonical `gs://caravan-multimet/v1.1/{CPC,IMERG,HRES}/timeseries.zarr` |
| **`python -m benchmarks.return_periods`** | [`benchmarks.return_periods`](./return_periods.py) | `openhydronet.return_periods` | USGS Fortran `peakfqr` v8.0 (`EMA`) & CRAN R `MGBT` v1.1.6 across `11,213` Caravan basins |
| **`python -m benchmarks.model`** | [`benchmarks.model`](./model.py) | `openhydronet.model` | Canonical vs. reconstructed MultiMet forcings, model architectures (`MeanEmbeddingForecastLSTM`, `HandoffForecastLSTM`), and cold-start vs. hot-start state handoff |

Auxiliary dataset-preparation scripts live in [`benchmarks/tools/`](./tools/):
- [`benchmarks/tools/build_benchmark_dataset.py`](./tools/build_benchmark_dataset.py) (`python -m benchmarks.tools.build_benchmark_dataset`): Builds a stratified multi-continent geometry/area reference cohort Parquet file (`gauge_id`, `continent`, `hemisphere`, `size_tier`, `latitude`, `longitude`, `reference_area_km2`, `geometry_wkt`) from reference shapefiles and coordinate tables. Note that this tool exports geometry and drainage-area cohorts for delineation/time-series benchmarks rather than the published Caravan `ref_*` attribute columns required by `benchmarks.static_extractor`.

---

## 2. Benchmark Evaluation Principles

Every benchmark in `benchmarks/` reports both **conditional** metrics (evaluated on valid outputs) and **unconditional** metrics (where in-coverage failures or unexpected `NaN` outputs are penalized rather than dropped), following five principles so errors are never hidden:

1. **No Fallback to Reference Data:** Benchmarks never substitute reference polygons, `ref_*` attributes, or `union_mapping` fallback variables when a component fails or outputs `NaN`.
2. **Explicit Missing-Data (`NaN`) Accounting:** Every benchmark counts and reports instances where a component outputs `NaN` while the reference value is valid (`pred_nan_when_ref_valid` / `extracted_only_nan_count`).
3. **Full Cohort Retention:** All input basins in the benchmark cohort are retained in headline summary tables.
4. **No Imputation:** Missing outputs remain `NaN` and are never interpolated or filled before computing error metrics.
5. **Tail & Failure-Rate Reporting:** Reports include hard failure rates, lower-tail skill percentiles (`[Min, P1, P5, P10, P25, P50]`), and upper-tail error percentiles (`[P50, P75, P90, P95, P99, Max]`).

---

## 3. CLI Flags & Quick-Start Examples

### 3.1 `python -m benchmarks.catchment_delineation`

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--dataset` | Yes | Explicit path or `gs://` URI to benchmark Parquet dataset (`benchmark_basins_1000.parquet` or `benchmark_basins_500.parquet`). |
| `--dem` | No | DEM dataset identifier or alias (default: `hydrosheds_90m`; also supports `merit_hydro_90m`). |
| `--mode` | No | Delineation mode: `dem` (default) or `hybrid`. |
| `--river-network-path` | Conditional | Path to HydroRIVERS shapefile, CC-BY-4.0 RiverATLAS v1.0 dataset (e.g., `RiverATLAS_v10.gdb` or regional shapefile/directory), or MERIT-Basins river directory (`riv_pfaf_*.shp`) (used when `--mode hybrid`). |
| `--tiles-dir` | Conditional | Local directory or `gs://` URI (paired with `--cache-dir`) containing `5° × 5°` `.npy` D8 flow-direction tiles (provide `--tiles-dir` or `--gcs-uri`). |
| `--gcs-uri` | Conditional | Explicit `gs://` URI containing `5° × 5°` DEM `.npy` tiles (paired with `--cache-dir`; provide `--gcs-uri` or `--tiles-dir`). |
| `--cache-dir` | Conditional | Local cache directory required when `--gcs-uri` is used or when `--tiles-dir` points to a `gs://` URI. |
| `--clean-cache` | No | Delete only tile files downloaded during this benchmark run. |
| `--samples` | No | Optional stratified subsample size. |
| `--continents` | No | Filter by specific continents/datasets. |
| `--size-tiers` | No | Filter by specific basin size tiers. |
| `--workers` | No | Number of parallel worker processes (default: `8`). |
| `--snap-window` | No | Snap search window half-width in cells (default: `12`). |
| `--no-area-hint` | No | Disable area-guided snapping (`expected_area_km2`). |
| `--area-tolerance` | No | Relative tolerance around `expected_area_km2` (default: `0.50`). |
| `--output` | No | Optional path to save per-basin benchmark metrics as `.parquet` or `.csv`. |
| `--save-geometries` | No | Include `del_geometry_wkt` in `--output`. |
| `--export-redelineated-dataset` | No | Export a copy of `--dataset` with `geometry_wkt` replaced by `del_geometry_wkt` (`None` on failed delineations) and `delineation_status` for cascaded downstream benchmarks. |

```bash
python -m benchmarks.catchment_delineation \
  --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_500.parquet \
  --tiles-dir /path/to/tiles_5deg \
  --snap-window 12 \
  --workers 16 \
  --save-geometries \
  --output /path/to/catchment_500_results.parquet \
  --export-redelineated-dataset /path/to/benchmark_basins_500_redelineated.parquet
```

### 3.2 `python -m benchmarks.static_extractor`

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--dataset` | Yes | Local path or `gs://`/fsspec URI to `benchmark_basins_500.parquet`. |
| `--era5-source` | Yes | Climate extraction mode: `hybas`, `gridded`, or `none` (195 HydroATLAS Level 12 + 1 derived (`area_fraction_used_for_aggregation`) = 196 attributes, out of 210 benchmarked / 216 extracted). |
| `--output-dir`, `-o` | Yes | Directory to write `benchmark_attribute_metrics.csv`, `benchmark_basin_metrics.csv`, and `benchmark_report.md`. |
| `--gdb-path` | Conditional | Local path to `BasinATLAS_v10.gdb`, shapefile, or GeoParquet (required unless `--no-download` is paired with `--gcs-gdb-uri`). |
| `--era5-cache-dir` | Conditional | Local directory containing `{continent}_climate_indices.txt` when `--era5-source hybas`. |
| `--gridded-era5-uri` | Conditional | Local path or URI to gridded ERA5-Land Zarr store (required when `--era5-source gridded`). |
| `--gcs-gdb-uri` | No | Optional GCS URI for HydroATLAS data. |
| `--gcs-era5-climate-uri` | No | Optional GCS URI for continental ERA5 climate tables. |
| `--no-download` | No | Stream HydroATLAS and ERA5 data from GCS in memory without downloading to local disk. |
| `--samples` | No | Optional stratified subsample size. |
| `--regions`, `--datasets` | No | Filter by source datasets/regions (`camels`, `camelsaus`, `camelsbr`, `camelscl`, `camelsgb`, `hysets`, `lamah`). |
| `--size-tiers` | No | Filter by size tiers (`1_micro`, `2_small`, `3_medium`, `4_large`, `5_macro`). |
| `--workers` | No | Number of parallel worker processes (default: `8`). |

```bash
python -m benchmarks.static_extractor \
  --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_500.parquet \
  --gdb-path /path/to/BasinATLAS_v10.gdb \
  --era5-source hybas \
  --era5-cache-dir /path/to/era5_climate \
  --workers 16 \
  -o /path/to/static_benchmark_out
```

### 3.3 `python -m benchmarks.gridded_archive_builders`

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--product` | Yes | Gridded product to rebuild: `CPC` or `IMERG`. |
| `--start-date`, `--end-date` | Yes | Inclusive date window (`YYYY-MM-DD`). |
| `--reference-zarr` | Yes | Local path or `gs://` URI to reference `daily_surface.zarr`. |
| `--output-dir` | Yes | Directory for `summary_metrics.csv`, `daily_metrics.csv`, `benchmark_report.md`, and default rebuilt Zarr (`rebuilt_<product>.zarr`). |
| `--rebuilt-zarr` | No | Optional explicit target path for the rebuilt Zarr store (defaults to `<output-dir>/rebuilt_<product>.zarr`). |
| `--cache-dir` | No | Optional directory to stage downloaded upstream NetCDF/HDF5 files. |
| `--cleanup-cache` | No | Remove downloaded upstream cache files after building. |
| `--source-url-template` | No | Upstream NOAA PSL URL template containing `{year}` (CPC only). |
| `--imerg-source` | No | IMERG upstream source mode: `gesdisc` (default) or `local`. |
| `--imerg-local-dir` | Conditional | Local directory containing IMERG granules when `--imerg-source local`. |
| `--imerg-local-format` | No | Local IMERG granule format: `nc4` (default) or `h5`. |
| `--gesdisc-url` | No | Base URL for NASA GES DISC IMERG daily archive. |
| `--earthdata-username` | No | Optional NASA Earthdata Login username. Supply passwords/tokens via `EARTHDATA_PASSWORD` / `EARTHDATA_TOKEN` environment variables or `~/.netrc` (never via CLI flags). |
| `--netrc-path` | No | Optional custom path to `.netrc` file for Earthdata authentication. |
| `--num-workers` | No | Number of parallel download/extraction workers (default: `4`). |
| `--project` | No | Optional GCP project for `gs://` access. |

```bash
python -m benchmarks.gridded_archive_builders \
  --product CPC \
  --start-date 2020-01-01 --end-date 2020-01-31 \
  --reference-zarr gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
  --output-dir /path/to/cpc_archive_bench
```

### 3.4 `python -m benchmarks.timeseries_extractors`

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--dataset` | Yes | Local path or `gs://`/fsspec URI to benchmark basin dataset (`.parquet`, `.geoparquet`, `.geojson`, `.shp`, or `.gpkg`). |
| `--canonical-dir` | Yes | Root directory or `gs://` URI of canonical MultiMet Zarr stores (e.g. `gs://caravan-multimet/v1.1`). |
| `--archive-store` | Yes | Repeatable `PRODUCT=URI` mapping (`CPC=...`, `IMERG=...`, `HRES=...`). |
| `--date-windows` | Yes | One or more `START:END` date windows (`YYYY-MM-DD:YYYY-MM-DD`). |
| `--output-dir` | Yes | Directory for `summary_metrics.csv`, `metrics_by_size_tier.csv`, `metrics_by_dataset.csv`, `metrics_by_window.csv`, `hres_metrics_by_lead.csv`, `per_basin_metrics.parquet`, `per_basin_metrics.csv`, and `benchmark_report.md`. |
| `--products` | No | Optional subset of products to benchmark (`CPC`, `IMERG`, `HRES`). |
| `--save-reconstructed-zarr` | No | Optional directory to save reconstructed `<PRODUCT>/timeseries.zarr` stores. |
| `--id-column` | No | Optional basin ID column name in `--dataset`. |
| `--area-mismatch-threshold` | No | Relative area difference threshold to flag revised geometries (default: `0.50`). |
| `--num-workers` | No | Number of worker threads for zonal weight computation and Dask evaluation (default: `8`). |
| `--project` | No | Optional GCP project ID for `gs://` dataset/archive access. |

```bash
python -m benchmarks.timeseries_extractors \
  --dataset gs://open-multimet-public/ancillary-data/benchmarks/benchmark_basins_500.parquet \
  --canonical-dir gs://caravan-multimet/v1.1 \
  --archive-store CPC=gs://open-multimet-public/gridded-data-archives/CPC/daily_surface.zarr \
  --date-windows 2016-01-01:2023-12-31 \
  --output-dir /path/to/timeseries_bench \
  --num-workers 8
```

*(See the repository [`NOTICE`](../NOTICE) alongside `gs://open-multimet-public/LICENSE` and `gs://open-multimet-public/NOTICE` for per-dataset attribution and license terms covering `benchmark_basins_500.parquet` and hosted gridded archives.)*

### 3.5 `python -m benchmarks.return_periods`

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--mode` | No | `external-usgs` (default; full benchmark against compiled Fortran `peakfqr` and CRAN R `MGBT`) or `live` (pure-Python unit-invariance verification on Caravan Zarr/NetCDF). |
| `--caravan-dir` | Yes* | Path to Caravan dataset root directory (NetCDF or Zarr; not required if `--print-setup-instructions` is set). |
| `--output-dir`, `-o` | Yes* | Directory for outputs: `return_periods_live_benchmark.csv` (`live` mode), or `caravan_benchmark_results.csv`, `caravan_annual_peaks.npz`, and 3 PNGs under `figures/` (`external-usgs` mode). |
| `--dataset` | No | Optional Parquet file to filter evaluated basins in `--mode live`. |
| `--peaks-npz` | No | Optional path to cached CSR `caravan_annual_peaks.npz`. |
| `--peakfqr-repo` | Conditional | Path to cloned USGS `peakfqr` repository (required when `--mode external-usgs`). |
| `--peakfq-so` | No | Optional explicit path to compiled `peakfq.so` (auto-compiled from `--peakfqr-repo` if omitted). |
| `--mgbt-repo` | Conditional | Path to cloned CRAN `MGBT` repository (required when `--mode external-usgs`). |
| `--r-bin` | No | Path or binary name for the `R` executable (not `Rscript`; invoked with `--vanilla --slave -f`, default: `R`). |
| `--workers` | No | Number of parallel worker processes (default: `16`). |
| `--basin-timeout-sec` | No | Per-basin timeout in seconds for Fortran workers (default: `25.0`). |
| `--max-basins` | No | Optional limit on number of basins to evaluate. |
| `--print-setup-instructions` | No | Print cloning and compilation instructions for USGS `peakfqr` and CRAN `MGBT` and exit. |

```bash
# Pure-Python live verification mode (no Fortran or R required)
python -m benchmarks.return_periods \
  --mode live \
  --caravan-dir /path/to/Caravan-zarr \
  --dataset /path/to/benchmark_basins_500.parquet \
  --output-dir /path/to/return_periods_live

# External USGS Fortran peakfqr + CRAN R MGBT parity mode
python -m benchmarks.return_periods \
  --mode external-usgs \
  --caravan-dir /path/to/Caravan-nc \
  --peakfqr-repo /path/to/peakfqr \
  --mgbt-repo /path/to/MGBT \
  --output-dir /path/to/return_periods_external
```

### 3.6 `python -m benchmarks.model`

| Flag | Required | Description |
| :--- | :--- | :--- |
| `--mode` | No | `all` (default), `compare-forcings` (alias `forcing-sensitivity`), `architectures`, or `hot-start`. |
| `--canonical-multimet-dir` | Yes | Path to canonical MultiMet Zarr directory (alias `--canonical-dynamics-dir`). |
| `--reconstructed-multimet-dir` | Conditional | Path to reconstructed MultiMet Zarr directory (alias `--reconstructed-dynamics-dir`; required except in `--mode hot-start`). |
| `--caravan-dir` | Yes | Path to Caravan directory containing `streamflow.zarr` and `attributes.zarr` (alias `--targets-dir`). |
| `--statics-dir` | No | Optional separate static attributes directory (defaults to `--caravan-dir`). |
| `--basin-file` | Yes | Path to text file listing gauge IDs (alias `--basins-file`). |
| `--output-dir`, `-o` | Yes | Directory for `benchmark_summary.json` and sub-suite CSVs (`compare_forcings/forcings_comparison_*.csv`, `architectures/architecture_benchmark.csv`, `architectures/memory_scaling_benchmark.csv`, `architectures/architecture_by_lead_benchmark.csv`, `hot_start/hot_start_state_benchmark.csv`, `hot_start/hot_start_convergence_benchmark.csv`). |
| `--seq-length`, `--lead-time` | No | Sequence length (default: `30`) and forecast lead time (default: `7`). |
| `--forecast-overlap`, `--predict-last-n` | No | Optional overlap and loss window overrides. |
| `--hidden-size`, `--batch-size`, `--epochs`, `--seed` | No | Training hyperparameters (defaults: `32`, `32`, `2`, `42`). |
| `--device` | No | PyTorch device string (default: `cpu`). |
| `--train-start-date`, `--train-end-date`, `--test-start-date`, `--test-end-date` | No | Training and evaluation date bounds in `DD/MM/YYYY` format (e.g., `01/04/2018`). |
| `--architectures` | No | Optional list of architectures for `--mode architectures`; valid choices are `mean_embedding_forecast_lstm`, `handoff_forecast_lstm`, and `handoff_forecast_lstm_cmal`. |

```bash
python -m benchmarks.model \
  --mode all \
  --basin-file /path/to/basins_25.txt \
  --caravan-dir /path/to/Caravan-zarr \
  --canonical-multimet-dir /path/to/canonical_zarr \
  --reconstructed-multimet-dir /path/to/reconstructed_zarr \
  --output-dir /path/to/model_bench \
  --seq-length 180 \
  --lead-time 7 \
  --epochs 3 \
  --device cpu
```
