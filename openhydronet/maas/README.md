# Models-as-a-Service Flood Forecast Fetcher (`openhydronet.maas`)

Query, time-align, and evaluate operational streamflow forecasts, historical daily discharge, FloodHub gauge catalogs, cross-network river reaches, and return-period flood thresholds across three global systems:

- **Google FloodHub** (`FloodHubClient`) — gauge-level AI river forecasts, thresholds, and severity levels (`NO_FLOODING`, `WARNING`, `DANGER`, `EXTREME_DANGER`) via HTTPS (`X-Goog-Api-Key`), converting CFS to `m³/s` and isolating stage-only (`water_level_m`) or unknown-unit gauges.
- **Copernicus GloFAS v4** (`GloFASClient`) — global `0.05°` control, ensemble median/mean/percentiles, and 50 perturbed ensemble members via the Open-Meteo Flood API or local Zarr/NetCDF archives (`extract_glofas_zarr_series`).
- **GEOGLOWS ECMWF v2** (`GeoGLOWSClient`) — reach-level streamflow forecasts and retrospective daily flows across ~6.8M TDX-Hydro reaches (`LINKNO`) via the GEOGLOWS REST API, HTTPS CloudFront Zarr stores, or local archives (`extract_geoglows_zarr_series`).

## Quickstart (Python)

Without optional local snap indices (`floodhub_network_v1.npz`, `glofas_network_v1.npz`, `geoglows_network_v1.npz` in `river_networks_dir` or `cache_dir`), there is no drainage-area matching — inspect discharge magnitudes or pass `river_id` explicitly (optional `cache_dir`-only caches `floodhub_gauges_v1.npz` and `geoglows_return_periods_v1.npz` speed up gauge listing and official Gumbel lookups without area matching). In Python, pass `MaaSConfig(floodhub_api_key=os.environ.get('FLOODHUB_API_KEY', ''))` explicitly (`FLOODHUB_API_KEY` is read automatically only by the `fetch-maas-forecast` CLI). On HPC clusters with symlinked `/home` or `/scratch`, pass a resolved `cache_dir` (`Path(...).resolve()`).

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
)

cache_dir = (Path.home() / '.cache' / 'openhydronet' / 'maas').resolve()
config = MaaSConfig(
    cache_dir=cache_dir,
    river_networks_dir=cache_dir,
    floodhub_api_key=os.environ.get('FLOODHUB_API_KEY', ''),
)

# Works on an empty cache directory; Mississippi River at St. Louis
bundle = fetch_forecasts(
    config,
    38.6270,
    -90.2050,
    river_id=760684821,
    models=['glofas', 'geoglows'],
    glofas_reference='control',  # 'control' | 'median' | 'mean'
    rp_method='gema',  # 'gema' | 'weibull' | 'gumbel'
)
print(bundle['peaks'], bundle['dataframe'].head())

# Historical daily flow, return periods, and FloodHub bounding-box gauges
historical = fetch_historical(config, 'geoglows', river_id=760684821)
rps = fetch_return_periods(config, 'geoglows', river_id=760684821)
gauges = fetch_gauges(config, (38.0, -91.0, 39.0, -90.0))
with MaaSDataFetcher(config) as fetcher:
    full = fetcher.fetch_forecasts(38.6270, -90.2050, river_id=760684821)
```

## Quickstart (CLI)

The CLI reads `FLOODHUB_API_KEY` automatically (or `--floodhub-api-key-file`), applies `--timeout` per connect/read socket call, and exits `0` even when all providers report `unavailable` in the JSON payload (`1` = I/O/SQLite error, `2` = usage error):

```bash
FLOODHUB_API_KEY="$MY_KEY" fetch-maas-forecast \
    --lat 38.6270 --lon -90.2050 --river-id 760684821 \
    --models floodhub,glofas,geoglows --rp-method gema --glofas-reference control \
    --cache-dir ~/.cache/openhydronet/maas --output forecast_bundle.json
```

## Full Documentation

For unified bundle schemas, GloFAS reference selection, return-period estimators (`gema`, `weibull`, `gumbel`), local Zarr/NetCDF archives, and all CLI flags, see the **[Sphinx Usage Guide](../../docs/source/usage/maas.rst)**.

## Third-Party Data Licenses

`openhydronet.maas` code is Apache-2.0; upstream feeds and static river networks carry separate terms that users must follow:

- **Google FloodHub API**: CC BY 4.0 data license; programmatic access is subject to Google APIs Terms of Service and Flood Forecasting pilot access terms.
- **Open-Meteo Flood API**: Free public endpoint access is non-commercial only under [Open-Meteo Terms of Use](https://open-meteo.com/en/terms) (CC BY 4.0 attribution to Open-Meteo.com; rate-limited); commercial use requires a paid license or direct Copernicus CEMS access.
- **Copernicus CEMS GloFAS v4**: CC BY 4.0 / Copernicus CEMS terms (*"Generated using Copernicus Emergency Management Service information"*; neither the European Commission nor ECMWF is responsible for any use made of the data).
- **GEOGLOWS ECMWF v2 & NGA TDX-Hydro**: GEOGLOWS ECMWF v2 forecasts and retrospective flows are CC BY 4.0 (via AWS Open Data, attribution to GEOGLOWS / ECMWF). The underlying NGA TDX-Hydro river network is publicly released by the U.S. National Geospatial-Intelligence Agency; downstream redistributions such as NOAA hydrofabric apply CC BY-SA 4.0 — check the upstream NGA/VPU distribution notice before redistributing derived snap indices.
- **HydroRIVERS & HydroBASINS (HydroSHEDS)**: Freely available for scientific, educational, and commercial use under the HydroSHEDS License Agreement (citation to Lehner & Grill, 2013; redistribution/warranty terms at [hydrosheds.org](https://www.hydrosheds.org/)).
