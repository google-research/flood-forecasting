# Pre-Trained OpenHydroNet Weights (2025 FloodHub Generation)

This directory (`pretrained-models/`) contains a pre-trained global model checkpoint (`google-floodhub-settings-110-epochs`) using the `mean_embedding_forecast_lstm` architecture in `openhydronet.model`. This checkpoint replicates the 2025 generation of Google FloodHub (a **former operational model** that has since been superseded by a newer model release). Use these weights to warm-start fine-tuning on local watersheds or to run spatial generalization (Prediction in Ungauged Basins) experiments.

> **IMPORTANT — Methodological Caveat (Read Before Using):**
>
> **This model was trained on the full historical period (`01/01/1982`–`30/09/2023`) without a temporal holdout split.**
>
> Because the model saw the entire `01/01/1982`–`30/09/2023` timeline during training, **do not evaluate temporal forecasting skill on the 1982–2023 period for basins in the training list.** Evaluating on in-sample dates and basins causes data leakage and produces artificially inflated metrics. See **Appropriate & Inappropriate Use Cases** below.

---

## 0. Compatibility Note (version 1.13.0)

Version 1.13.0 of the codebase corrected an off-by-one error in how forecast lead times were aligned with hindcast inputs and targets (GitHub issue #332). The weights in this directory were **retrained with the corrected code**. Weights produced by earlier versions of the code base (including the previous release of this model) are not compatible with version 1.13.0 and later: they expect inputs shifted by one day and will produce degraded forecasts. Likewise, do not load these weights with code older than 1.13.0.

---

## 1. Model Overview

We provide a pre-trained global baseline checkpoint trained on the Caravan-MultiMet dataset (excluding the CHIRPS precipitation product):

| Checkpoint Directory | Weights File | Hindcast Weather Inputs | Forecast Weather Inputs |
| :--- | :--- | :--- | :--- |
| **`google-floodhub-settings-110-epochs/`** | `model_epoch110.pt` | `hres`, `graphcast`, `imerg`, `cpc` | `hres`, `graphcast` |

- **Model Architecture:** `mean_embedding_forecast_lstm` (`openhydronet.model.modelzoo.mean_embedding_forecast_lstm.MeanEmbeddingForecastLSTM`, Gauch et al., 2025)
- **Reference Configuration:** [`example-configs/floodhub-settings-config.yml`](../example-configs/floodhub-settings-config.yml)
- **Training Period:** `01/01/1982` to `30/09/2023`
- **Training Basin List:** `15,955` listed basins (`10,137` evaluable basins with streamflow observations) in [`example-configs/multimet-basins-list-without-chirps.txt`](../example-configs/multimet-basins-list-without-chirps.txt)

---

## 2. Contents of the Release

To ensure seamless integration with the OpenHydroNet framework, we release the complete runtime directory (`google-floodhub-settings-110-epochs/`) rather than an isolated weight file:

- **Model Weights (`model_epoch110.pt`):** Trained neural network parameters saved at epoch 110.
- **Pre-Computed Scalers (`scaler.zarr/`):** Feature and target normalization statistics (`center`, `scale`, `mean`, `std`) computed across the global training dataset. When you fine-tune this model, `openhydronet` automatically loads `scaler.zarr` so your local inputs are normalized consistently with the pre-trained features.
- **Original Configuration (`config.yml`):** Exact hyperparameters, dynamic input products, and static catchment attributes used for the run, ensuring full reproducibility.
- **In-Sample Evaluation Metrics (`test/model_epoch110/test_metrics.csv`):** Full-dataset (`10,137`-basin) in-sample evaluation metrics for verification.

---

## 3. Appropriate & Inappropriate Use Cases

### Inappropriate Uses (Do Not Do This)

- **Historical Benchmarking on Training Basins:** Running evaluation on the `01/01/1982`–`30/09/2023` training period for basins included in `multimet-basins-list-without-chirps.txt` and reporting NSE, KGE, or other skill scores.
- **Unvalidated Operational Deployment:** Using these weights directly for live flood forecasting without local validation and fine-tuning.

### Appropriate Uses (Recommended)

- **Fine-Tuning (Transfer Learning):** Initializing a model from `google-floodhub-settings-110-epochs` and fine-tuning on a local dataset with a dedicated temporal validation and test split (see also [`tutorial/OpenHydroNet_Tutorial.ipynb`](../tutorial/OpenHydroNet_Tutorial.ipynb)).
- **Spatial Generalization (Prediction in Ungauged Basins):** Evaluating the model on basins that were completely excluded from `multimet-basins-list-without-chirps.txt`.
- **Forward Inference After Training Cutoff:** Running inference on new observations and forecasts strictly after the training cutoff (`30/09/2023`).

---

## 4. How to Use for Fine-Tuning

You can warm-start a fine-tuning run from `google-floodhub-settings-110-epochs` by setting `base_run_dir` in a fine-tuning YAML configuration file.

### Example Fine-Tuning Configuration

Create a configuration file for your local basins (for example, `finetune_config.yml`) and point `base_run_dir` to `pretrained-models/google-floodhub-settings-110-epochs`:

```yaml
# Example fine-tuning configuration (update paths and dates for your dataset)

# --- Experiment & Base Model Setup ---
base_run_dir: pretrained-models/google-floodhub-settings-110-epochs
checkpoint_path: pretrained-models/google-floodhub-settings-110-epochs/model_epoch110.pt
experiment_name: finetune-local-basins
run_dir: ./runs

# --- Fine-Tuning Module Selection ---
# Valid module_parts for mean_embedding_forecast_lstm:
#   static_embedding_fc, local_static_embeddings_fc, hindcast_embeddings_fc,
#   forecast_embeddings_fc, shared_embeddings_fc, hindcast_lstm, forecast_lstm, head
finetune_modules:
  - static_embedding_fc
  - head

# --- Training Hyperparameters ---
epochs: 30
batch_size: 256
initial_learning_rate: 0.0005
learning_rate_strategy: StepLR
learning_rate_drop_factor: 0.9
learning_rate_epochs_drop: 5

# --- Dataset Paths & Temporal Splits ---
targets_data_dir: /path/to/your/Caravan-zarr
statics_data_dir: /path/to/your/Caravan-zarr
dynamics_data_dir: gs://caravan-multimet/v1.1
# The base config's union_mapping fills gaps using ERA5_LAND; uncomment below
# (and set nan_handling_method: masked_mean) if you omit ERA5_LAND.
# union_mapping: {}

train_basin_file: /path/to/your/local_finetune_basins.txt
train_start_date: 01/01/1990
train_end_date: 31/12/2015

validation_basin_file: /path/to/your/local_finetune_basins.txt
validation_start_date: 01/01/2016
validation_end_date: 31/12/2019

# Set test dates strictly after 30/09/2023 for basins in the training list
# (or use any held-out period for spatially held-out PUB basins).
test_basin_file: /path/to/your/local_finetune_basins.txt
test_start_date: 01/10/2023
test_end_date: 31/12/2024
```

Run fine-tuning with the `openhydronet-run` CLI:

```bash
openhydronet-run finetune --config-file finetune_config.yml
```

### Fine-Tuning with Additional Local Weather Products (Local QPE / QPF) and Local Static Attributes

You can also add local historical weather observations (such as rain gauge or radar QPE), local weather forecasts (QPF), and local static catchment attributes alongside the global Caravan-MultiMet inputs:

1. **Zarr / NetCDF Layout & Naming Contract:** Store each local dynamic product in `<local_dynamics_dir>/<PRODUCT>/timeseries.zarr` (or as NetCDF files in `<local_dynamics_dir>/<PRODUCT>/*.nc` / `*.nc4`), where `<PRODUCT>` is the canonical uppercase product name (e.g., `DAYMET`, `GEFS_REFORECAST`) and variable names start with the lowercase product prefix (`<product>_<band>`). For compound product names containing underscores (such as `gefs_reforecast`), use the dictionary form of `hindcast_inputs` / `forecast_inputs` (and prefer the dictionary form for `local_static_attributes` so group names match `finetune_modules` explicitly). All floating-point variables must have dtype `float32`, `date` must be daily `datetime64[ns]`, and forecast products must have a 1-indexed `lead_time` coordinate (`timedelta64[ns]`) starting at `1 day`.
2. **Multi-Directory `dynamics_data_dir` and `statics_data_dir`:** Pass a list of per-product root directories to `dynamics_data_dir` (every local directory in the list must exist on disk; a list `dynamics_data_dir` cannot contain a single unified `.zarr` store). The loader resolves local Zarr and NetCDF product stores first and falls back to cloud paths (`gs://caravan-multimet/v1.1`) for global products. If you omit `ERA5_LAND` from `dynamics_data_dir`, also set `union_mapping: {}` to clear the gap-fill mapping inherited from `base_run_dir/config.yml`. Similarly, `statics_data_dir` accepts a list of attribute Zarr stores or flat NetCDF directories (resolved in list order) when combining global Caravan attributes with local static attributes configured via `local_static_attributes`.
3. **Preserve Base Products & Unfreeze New Embeddings:** Setting `hindcast_inputs` or `forecast_inputs` in `finetune_config.yml` **replaces** the lists from `base_run_dir/config.yml`. Include all retained base products with their exact band lists (and do not move a pretrained product between hindcast-only, forecast-only, and shared groups). Every newly added product or local static group key **must** be listed in `finetune_modules` (leaving a newly initialized embedding frozen raises a `ValueError`). Local static embeddings are added as a zero-initialized residual onto `static_embedding_fc`, preserving the pretrained global prior at epoch 0:

```yaml
# Required for product-grouped hindcast_inputs / forecast_inputs and
# partial-record local products or NaN-tolerant local_static_attributes.
nan_handling_method: masked_mean
# Clear inherited ERA5_LAND gap-filling if ERA5_LAND is omitted.
# union_mapping: {}

statics_data_dir:
  - /path/to/your/Caravan-zarr
  - /path/to/your/local_attributes.zarr

dynamics_data_dir:
  - gs://caravan-multimet/v1.1
  - /path/to/your/local_dynamics_zarr

local_static_attributes:
  local_survey:
    - soil_depth
    - geol_porosity

hindcast_inputs:
  hres:
    - hres_surface_net_solar_radiation
    - hres_surface_net_thermal_radiation
    - hres_surface_pressure
    - hres_temperature_2m
    - hres_total_precipitation
  graphcast:
    - graphcast_temperature_2m
    - graphcast_total_precipitation
  imerg:
    - imerg_precipitation
  cpc:
    - cpc_precipitation
  daymet:
    - daymet_prcp
    - daymet_tmax
    - daymet_tmin

forecast_inputs:
  hres:
    - hres_surface_net_solar_radiation
    - hres_surface_net_thermal_radiation
    - hres_surface_pressure
    - hres_temperature_2m
    - hres_total_precipitation
  graphcast:
    - graphcast_temperature_2m
    - graphcast_total_precipitation
  gefs_reforecast:
    - gefs_reforecast_apcp_sfc
    - gefs_reforecast_tmp_2m

finetune_modules:
  hindcast_embeddings_fc:
    - daymet
  forecast_embeddings_fc:
    - gefs_reforecast
  local_static_embeddings_fc:
    - local_survey
  static_embedding_fc: true
  head: true
```

### Note on Data Scaling

When fine-tuning with `base_run_dir`, `openhydronet.model` loads `scaler.zarr` from `base_run_dir` so all pre-trained global dynamic features, static attributes, and target variables use their exact pre-trained normalization statistics. If you add new local dynamic variables in `hindcast_inputs` / `forecast_inputs` or local static variables in `local_static_attributes`, `openhydronet.model` automatically computes finite, non-zero `center` and `scale` statistics for the new variables over the training data window (`seq_length` days before `train_start_date` through `lead_time` days after `train_end_date`) and always writes the resulting scaler to `<run_dir>/scaler.zarr` so the fine-tuned run directory is self-contained for validation and evaluation. Fine-tuning stops with an error if a new variable has no valid values in this window.

---

## 5. How to Use for Data Assimilation

The released model (`mean_embedding_forecast_lstm` with a CMAL head) is compatible with the gradient-based data assimilation (DA) of OpenHydroNet (see `openhydronet/model/evaluation/assimilation.py` and the "Data assimilation settings" section of the configuration docs). DA does not train or change the weights: at every forecast issue date it adjusts the model's `hindcast_embedding` and `static_embedding` so that the output matches the streamflow observed in a window before the issue date, then rolls the forecast out from the corrected state. This is a valid use of the released weights for *future inference* and *spatially held-out basins*; the in-sample caveat above still applies to the training period.

The shipped `config.yml` contains **no** `assimilation_config` block. Add one to a **copy** of the config (do not edit the file in the run directory) and pass the copy via `--config-file` together with `--run-dir`. For `evaluate` / `infer`, `--config-file` *replaces* the run's `config.yml` entirely, so the copy must keep all other settings. In that copy you must also set the paths and basin files for your data (`run_dir`, `test_basin_file`, `test_start_date` / `test_end_date`, `statics_data_dir`, `targets_data_dir`, `dynamics_data_dir`), as the released values are empty or point to the original training machine.

### Example Data Assimilation Block

Append this to the copied config (mirrors `example-configs/camels-multimet-mean-embedding-forecast-lstm-assimilation-config.yml`):

```yaml
assimilate: true  # or leave false and pass --assimilate on the command line
assimilation_config:
  assimilation_components:
    - hindcast_embedding
    - static_embedding
  assimilation_window: 90       # observed days before the issue date; <= seq_length - lead_time = 358
  regularization_weight: 0.5    # background term, dimensionless
  initial_learning_rate: 0.001  # mandatory; not inherited from training
  epochs: 50
  optimizer: Adam
  loss: NSE                     # or CMAL (this model has a CMAL head); default MSE
  clip_gradient_norm: 1.0
  early_stopping_tolerance: 0.05
```

**To run inference with data assimilation:**

```bash
openhydronet-run infer --run-dir /path/to/downloaded/google-floodhub-settings-110-epochs --config-file /path/to/config_with_da.yml --assimilate
```

Outputs are written next to the regular results with the suffix `_data_assimilation` (`test_metrics_data_assimilation.csv`, `test_results_data_assimilation.zarr`), so unassimilated results are never overwritten.
