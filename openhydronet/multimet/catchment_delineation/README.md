# Catchment Delineation (`openhydronet.multimet.catchment_delineation`)

Delineate upstream watershed boundary polygons and drainage areas ($\text{km}^2$) for streamflow gauges from 90-meter (3-arc-second) D8 flow-direction tiles (HydroSHEDS 90m: `56°S` to `60°N`; MERIT-Hydro 90m: `60°S` to `90°N`) and optional vector/hybrid hydrography (HydroBASINS / HydroRIVERS / MERIT-Basins), plus 3-arc-second elevation sampling.

Outputs are written in `EPSG:4326` (WGS84) as GeoJSON, GeoParquet, or Shapefile with cell-center snapped coordinates for downstream Caravan static attribute extraction and MultiMet workflows.

## Quickstart (CLI)

```bash
# Single gauge with an optional expected drainage area hint (km²)
delineate-catchment \
  --lat 39.6828 \
  --lon -88.7729 \
  --id my_gauge_01 \
  --expected-area 480.0 \
  --tiles-dir /path/to/tiles_5deg \
  -o basin.geojson \
  --pretty

# Batch delineation from a CSV/Parquet gauge table
delineate-catchment \
  --csv gauges.csv \
  --area-col area_km2 \
  --tiles-dir /path/to/tiles_5deg \
  --workers 8 \
  -o basins.geoparquet
```

To obtain upstream DEMs, flow-direction grids, or vector river networks directly from their official publishers (without OpenHydroNet redistributing restricted files), use `download-hydrography`:

```bash
# List all supported upstream datasets and license terms
download-hydrography --list

# Download CC-BY-4.0 RiverATLAS v1.0 global river network from Figshare
download-hydrography --dataset riveratlas --output-dir ~/.cache/openhydronet/data

# Download HydroSHEDS v1 3s flow direction for North America (after reviewing terms)
download-hydrography --dataset hydrosheds-dir-3s --regions na \
  --accept-hydrosheds-license --output-dir /path/to/raw_hydrosheds
```

To prepare 5°×5° `.npy` tiles from raw GeoTIFFs or Google Earth Engine, use `slice-continental-dems` or `download-merit-d8-tiles --bbox -90 35 -80 45` (`MIN_LON MIN_LAT MAX_LON MAX_LAT` order).

## Quickstart (Python)

```python
import numpy as np
from openhydronet.multimet.catchment_delineation import (
    DemDelineator,
    ElevationTiles,
    RiverNetwork,
    delineate_hybrid,
)

delineator = DemDelineator(tiles_dir='/path/to/tiles_5deg')
feature = delineator.delineate(
    lat=39.6828,
    lon=-88.7729,
    catchment_id='my_gauge_01',
    expected_area_km2=480.0,
)
print(feature['properties']['catchment_id'], feature['properties']['area_km2'])

# Works with CC-BY-4.0 RiverATLAS v1.0 (.gpkg, .gdb, .shp, or regional dir) or HydroRIVERS_v10.shp
network = RiverNetwork.from_riveratlas('/path/to/RiverATLAS_v10.gdb')
hybrid = delineate_hybrid(
    dem=delineator, network=network, lat=39.6828, lon=-88.7729
)

elev = ElevationTiles('/path/to/elevation_tiles_5deg').sample(
    np.array([39.6828]), np.array([-88.7729])
)
```

`ElevationTiles` reads user-supplied `6000×6000` `.npy` elevation grids in metres using the same 5° tile filenames (such as `n40w090.npy`).

## Full Documentation

For tile preparation, hybrid/vector modes, Caravan folder output layout, GCS streaming, common pitfalls (including DEM-only flags and area calculation notes), and the complete CLI reference, see:

- **[Sphinx Usage Guide](../../../docs/source/usage/catchment_delineation.rst)**

## Third-Party Data Licenses

OpenHydroNet does not bundle or redistribute third-party hydrography or elevation datasets (aside from a tiny 5-basin unit-test fixture under `openhydronet/multimet/tests/test_data/`). Obtain raw datasets directly from upstream providers and follow their license terms:

- **RiverATLAS v1.0 / HydroATLAS** (Linke et al., 2019, `DOI: 10.6084/m9.figshare.9890531.v1`): **CC BY 4.0** via [hydrosheds.org/hydroatlas](https://www.hydrosheds.org/hydroatlas).
- **HydroSHEDS / HydroBASINS / HydroRIVERS** (Lehner et al., 2008; Lehner & Grill, 2013): HydroSHEDS License Agreement (and CC BY 4.0 for newer v2 products).
- **MERIT Hydro** (Yamazaki et al., 2019): **CC BY-NC 4.0 / ODbL 1.0**; programmatic downloads via `download-merit-d8-tiles` are additionally subject to the Google Earth Engine Terms of Service.
- **MERIT-Basins** (Lin et al., 2019): **CC BY-NC-SA 4.0** via [reachhydro.org](https://www.reachhydro.org/home/params/merit-basins).

See [`openhydronet/multimet/README.md`](../README.md) for full attribution details.
