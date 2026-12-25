# Gridded Precipitation Archive Builders (`openhydronet.multimet.gridded_archive_builders`)

Command-line tools to download public gridded precipitation datasets from NOAA and NASA and build standardized daily Zarr archives.

> **Do you need these tools?**
> If you only want to train or evaluate flood-forecasting models using the published MultiMet dataset, point `dynamics_data_dir` to `gs://caravan-multimet/v1.1` instead. For custom basins that only need historical `CPC` or `IMERG` snapshots, read-only archives are also hosted at `gs://open-multimet-public/gridded-data-archives/{CPC,IMERG}/daily_surface.zarr` (see `gs://open-multimet-public/LICENSE` and `NOTICE`). Use these tools when building or extending your own writable gridded precipitation Zarr archives.

## CLI Tools

| Command | Dataset | Spatial Grid | Coverage |
| :--- | :--- | :--- | :--- |
| `build-cpc-archive` | NOAA CPC Global Unified Daily Precipitation | 0.5° (`360 × 720`) | 1979 to present |
| `build-imerg-archive` | NASA GPM IMERG Early V07 Daily Precipitation | 0.1° (`1800 × 3600`) | 1998-01-01 to present (CLI default `--start-date 2000-06-01`) |

## Quickstart

```bash
conda activate openhydronet
pip install -e .

# Build a NOAA CPC archive (no account required)
build-cpc-archive \
  --target-zarr ./data/cpc_daily.zarr \
  --start-year 2020 \
  --end-year 2022 \
  --cleanup-cache

# Build a NASA GPM IMERG V07 archive (credentials via ~/.netrc or EARTHDATA_TOKEN)
build-imerg-archive \
  --target-zarr ./data/imerg_daily.zarr \
  --start-date 2024-01-01 \
  --end-date 2024-01-10 \
  --cleanup-cache

# Incrementally extend an existing archive up to the latest published day
build-cpc-archive \
  --target-zarr ./data/cpc_daily.zarr \
  --extend-archive \
  --cleanup-cache
```

## Full Documentation

See [`docs/source/usage/gridded_archives.rst`](../../../docs/source/usage/gridded_archives.rst) for the complete CLI reference, credential setup, local-file ingestion options, data-integrity guarantees, and third-party license details.

## Third-Party Data Licenses & Attribution

- **NOAA CPC Global Unified Daily Precipitation:** NOAA Physical Sciences Laboratory (PSL), U.S. Government public domain data.
- **NASA GPM IMERG Early Run V07 (`GPM_3IMERGDE.07`):** NASA GES DISC under NASA's Earth Science Open Data Policy (Huffman et al., 2023; DOI year 2023; free NASA Earthdata Login required; cite the dataset DOI).
