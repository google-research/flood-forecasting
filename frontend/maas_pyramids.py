# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Frontend MaaS river-network map pyramids, UI constants, and click resolver.

Holds the web-viewer presentation constants (labels, severity colors, LOD
tables) and slippy-map `.npz` pyramid builders/extractors inside `frontend/`,
while delegating core snapping and provider APIs to `openhydronet.maas`.
"""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pyogrio
import shapely
import xarray as xr
from shapely.geometry import mapping

from openhydronet.maas.config import (
    GLOFAS_NLAT,
    GLOFAS_NLON,
    GLOFAS_RES_DEG,
    PROVIDERS,
    parse_finite_float,
)
from openhydronet.maas.networks import (
    as_linkno,
    glofas_cell_center,
    is_geoglows_river_id,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# UI Display Constants (Labels, Severity Mappings & Exceedance Palette)
# ---------------------------------------------------------------------------
MODELS: tuple[str, ...] = PROVIDERS

MAAS_MODEL_NAMES: dict[str, str] = {
    'floodhub': 'Google FloodHub',
    'glofas': 'Copernicus GloFAS v4',
    'geoglows': 'GEOGLOWS ECMWF v2',
}

NETWORK_LABELS: dict[str, str] = {
    'floodhub': 'HydroSHEDS HydroRIVERS reaches',
    'glofas': 'GloFAS v4 LISFLOOD 0.05° river grid',
    'geoglows': 'GEOGLOWS v2 TDX-Hydro streams',
}

FH_SEVERITY_LABELS: dict[str, str] = {
    'NO_FLOODING': 'Normal (FloodHub official)',
    'WARNING': 'Warning level (FloodHub official)',
    'DANGER': 'Danger level (FloodHub official)',
    'EXTREME_DANGER': 'Extreme danger (FloodHub official)',
}

FH_SEVERITY_TO_RISK: dict[str, str] = {
    'NO_FLOODING': 'NORMAL',
    'WARNING': 'WARNING',
    'DANGER': 'SEVERE',
    'EXTREME_DANGER': 'EXTREME',
}

EXCEEDANCE_CLASSES: tuple[dict[str, Any], ...] = (
    {
        'rank': 0,
        'label': 'Normal',
        'risk_level': 'NORMAL',
        'return_period': '< 2-yr',
        'color': '#1e8e3e',
    },
    {
        'rank': 1,
        'label': '2-Yr Warning',
        'risk_level': 'WARNING',
        'return_period': '≥ 2-yr',
        'color': '#f9ab00',
    },
    {
        'rank': 2,
        'label': '5-Yr Severe',
        'risk_level': 'SEVERE',
        'return_period': '≥ 5-yr',
        'color': '#e8710a',
    },
    {
        'rank': 3,
        'label': '20-Yr+ Extreme',
        'risk_level': 'EXTREME',
        'return_period': '≥ 20-yr',
        'color': '#d93025',
    },
    {
        'rank': 4,
        'label': '100-Yr+ Extreme',
        'risk_level': 'EXTREME',
        'return_period': '≥ 100-yr',
        'color': '#a50e0e',
    },
)

UNASSESSED_COLOR = '#80868b'
RISK_RANK: dict[str, int] = {
    'UNKNOWN': -1,
    'NORMAL': 0,
    'WARNING': 1,
    'SEVERE': 2,
    'EXTREME': 3,
}

# ---------------------------------------------------------------------------
# Zoom-Stratified Level-of-Detail (LOD) Pyramid Tables
# ---------------------------------------------------------------------------
GLOFAS_LOD: list[tuple[int, float, float]] = [
    (3, 25000, 0.08),
    (4, 15000, 0.04),
    (5, 10000, 0.02),
    (6, 5000, 0.01),
    (7, 2500, 0.005),
    (8, 1000, 0.0),
    (9, 500, 0.0),
    (10, 250, 0.0),
    (99, 100, 0.0),
]

GEOGLOWS_LOD: list[tuple[int, float, float | None]] = [
    (3, 25000, 0.08),
    (4, 15000, 0.04),
    (5, 10000, 0.02),
    (6, 5000, 0.01),
    (7, 2500, 0.005),
    (8, 1000, 0.002),
    (9, 500, 0.001),
    (10, 250, 0.0),
    (99, 100, 0.0),
]

FLOODHUB_LOD: list[tuple[int, int]] = [
    (4, 9),
    (5, 8),
    (6, 7),
    (7, 6),
    (8, 5),
    (9, 3),
    (10, 2),
    (99, 1),
]

FLOODHUB_PYRAMID_LOD: list[tuple[int, float, float]] = [
    (3, 25000, 0.08),
    (4, 15000, 0.04),
    (5, 10000, 0.02),
    (6, 5000, 0.01),
    (7, 2500, 0.005),
    (8, 1000, 0.002),
    (9, 500, 0.001),
    (10, 250, 0.0),
    (99, 100, 0.0),
]

CACHE_VERSION = 1
GLOFAS_MIN_AREA_KM2 = 100.0

# PCRaster LDD keypad codes (7 8 9 / 4 5 6 / 1 2 3; 5 = pit) as row/col steps.
LDD_DROW = np.array([0, 1, 1, 1, 0, 0, 0, -1, -1, -1], dtype=np.int64)
LDD_DCOL = np.array([0, -1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int64)

_LAT0_TOL = 1e-6
_LDD_PIT_CODE = 5
_BASE_MIN_AREA_KM2 = 100.0
_COARSE_DOWN_AREA_KM2 = 5000.0
_FINE_KEEP_AREA_KM2 = 500.0
_MIN_POLYLINE_VERTICES = 2


def lod_for_zoom(
    table: Sequence[tuple[Any, ...]],
    zoom: int,
) -> tuple[Any, ...]:
    """Return the first level-of-detail row matching `zoom <= row[0]`."""
    return next(row for row in table if zoom <= row[0])


def pyramid_signature(table: Sequence[tuple[Any, ...]]) -> str:
    """Return a versioned cache signature for a level-of-detail table."""
    return f'v{CACHE_VERSION}:' + ';'.join(
        f'{r[1]}/{r[2]}' for r in table if r[2] is not None
    )


def glofas_cell_polygon(
    lat: float,
    lon: float,
    res: float = GLOFAS_RES_DEG,
) -> dict[str, Any]:
    """GeoJSON Feature for the GloFAS v4 0.05° LISFLOOD grid cell."""
    cell_lat, cell_lon = glofas_cell_center(lat, lon, res)
    half = res / 2.0
    box_coords = [
        [round(cell_lon - half, 5), round(cell_lat - half, 5)],
        [round(cell_lon + half, 5), round(cell_lat - half, 5)],
        [round(cell_lon + half, 5), round(cell_lat + half, 5)],
        [round(cell_lon - half, 5), round(cell_lat + half, 5)],
        [round(cell_lon - half, 5), round(cell_lat - half, 5)],
    ]
    area_km2 = round(
        (res * 111.0) * (res * 111.0 * math.cos(math.radians(cell_lat))), 1
    )
    return {
        'type': 'Feature',
        'geometry': {
            'type': 'Polygon',
            'coordinates': [box_coords],
        },
        'properties': {
            'fabric': 'glofas_cell',
            'fabric_name': 'Copernicus GloFAS 0.05° River Cell',
            'model': 'LISFLOOD Routing Grid',
            'cell_center_lat': round(cell_lat, 4),
            'cell_center_lon': round(cell_lon, 4),
            'area_km2': area_km2,
            'resolution': '0.05° (~5 km)',
            'bbox': {
                'min_lon': round(cell_lon - half, 5),
                'min_lat': round(cell_lat - half, 5),
                'max_lon': round(cell_lon + half, 5),
                'max_lat': round(cell_lat + half, 5),
            },
        },
    }


def _split_chains(
    down: np.ndarray,
    keep: np.ndarray,
    *,
    include_end: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the kept part of a river tree into chains running downstream."""
    d = np.where(keep, down, -1)
    linked = d >= 0
    d[linked] = np.where(keep[d[linked]], d[linked], -1)
    indeg = np.bincount(d[d >= 0], minlength=len(d))
    heads = np.flatnonzero(keep & (indeg != 1))
    dl, il = d.tolist(), indeg.tolist()
    nodes: list[int] = []
    own: list[bool] = []
    offsets = [0]
    min_len = 2 if include_end else 1
    for h in heads.tolist():
        seq = [h]
        c = h
        extra_end = False
        while len(seq) <= len(dl):
            nxt = dl[c]
            if nxt < 0:
                break
            if il[nxt] != 1:
                if include_end:
                    seq.append(nxt)
                    extra_end = True
                break
            seq.append(nxt)
            c = nxt
        if len(seq) >= min_len:
            nodes.extend(seq)
            own.extend([True] * (len(seq) - 1))
            own.append(not extra_end)
            offsets.append(len(nodes))
    return (
        np.asarray(nodes, dtype=np.int64),
        np.asarray(offsets, dtype=np.int64),
        np.asarray(own, dtype=bool),
    )


def _gather_ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Concatenated index ranges `[starts[i], starts[i] + lengths[i])`."""
    total = int(lengths.sum())
    if not total:
        return np.zeros(0, dtype=np.int64)
    shift = np.repeat(
        starts - np.concatenate([[0], np.cumsum(lengths)[:-1]]),
        lengths,
    )
    return shift + np.arange(total, dtype=np.int64)


def _pack_level(  # noqa: PLR0913, PLR0917
    xy: np.ndarray,
    line_of_vertex: np.ndarray,
    n_lines: int,
    amin: np.ndarray,
    amax: np.ndarray,
    tol: float,
    **extra: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build CSR polylines with bounding boxes and area ranges."""
    lines = shapely.linestrings(xy, indices=line_of_vertex)
    if tol and tol > 0:
        lines = shapely.simplify(lines, tol, preserve_topology=False)
    coords, idx = shapely.get_coordinates(lines, return_index=True)
    counts = np.bincount(idx, minlength=n_lines)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    starts = offsets[:-1]
    ok = counts > 0
    bbox = np.zeros((n_lines, 4), dtype=np.float32)
    if ok.any():
        s = starts[ok]
        bbox[ok, 0] = np.minimum.reduceat(coords[:, 0], s)
        bbox[ok, 1] = np.minimum.reduceat(coords[:, 1], s)
        bbox[ok, 2] = np.maximum.reduceat(coords[:, 0], s)
        bbox[ok, 3] = np.maximum.reduceat(coords[:, 1], s)
    bbox[~ok] = np.nan
    out: dict[str, np.ndarray] = {
        'coords': coords.astype(np.float32),
        'offsets': offsets,
        'bbox': bbox,
        'amin': amin.astype(np.float32),
        'amax': amax.astype(np.float32),
    }
    out.update(extra)
    return out


def _point_levels(
    node_xy: np.ndarray,
    node_area: np.ndarray,
    down: np.ndarray,
    table: Sequence[tuple[Any, ...]],
) -> list[dict[str, np.ndarray]]:
    """Build zoom-stratified levels for point-based river networks."""
    levels = []
    for _, min_area, tol in table:
        nodes, offsets, own = _split_chains(
            down, node_area >= min_area, include_end=True
        )
        n = len(offsets) - 1
        counts = np.diff(offsets)
        a = np.where(own, node_area[nodes], np.nan)
        levels.append(
            _pack_level(
                node_xy[nodes],
                np.repeat(np.arange(n), counts),
                n,
                np.fmin.reduceat(a, offsets[:-1]) if n else a[:0],
                np.fmax.reduceat(a, offsets[:-1]) if n else a[:0],
                float(tol or 0.0),
            )
        )
    return levels


def save_network_pyramid(
    path: Path,
    levels: Sequence[Mapping[str, np.ndarray]],
    signature: str,
    **extra: np.ndarray,
) -> None:
    """Atomically save a multi-level river network pyramid to an `.npz` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f'L{i}_{k}': v for i, lvl in enumerate(levels) for k, v in lvl.items()
    }
    tmp = path.with_suffix('.tmp.npz')
    np.savez(
        tmp,
        signature=np.array(signature),
        n_levels=np.array(len(levels)),
        **arrays,
        **extra,
    )
    tmp.replace(path)


_PYRAMID_LOAD_CACHE: dict[tuple[str, str, int], dict[str, Any]] = {}


def load_network_pyramid(
    path: Path,
    signature: str,
) -> dict[str, Any] | None:
    """Load a cached river network pyramid if `path` matches `signature`."""
    if not path.exists():
        return None
    cache_key = (str(path.resolve()), signature, path.stat().st_mtime_ns)
    cached = _PYRAMID_LOAD_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with np.load(path) as z:
        if 'signature' not in z.files or str(z['signature']) != signature:
            return None
        n = int(z['n_levels'])
        levels: list[dict[str, np.ndarray]] = [{} for _ in range(n)]
        out: dict[str, Any] = {'levels': levels}
        for k in z.files:
            if k in ('signature', 'n_levels'):
                continue
            if k.startswith('L') and '_' in k:
                prefix, subkey = k.split('_', 1)
                if prefix[1:].isdigit():
                    idx = int(prefix[1:])
                    if 0 <= idx < n:
                        levels[idx][subkey] = z[k]
                        continue
            out[k] = z[k]
    _PYRAMID_LOAD_CACHE[cache_key] = out
    return out


def _read_glofas_rasters(glofas_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read JRC GloFAS v4 `upArea_repaired.nc` and `ldd_repaired.nc` rasters."""
    up_path = glofas_dir / 'upArea_repaired.nc'
    ldd_path = glofas_dir / 'ldd_repaired.nc'
    if not up_path.exists():
        raise FileNotFoundError(
            f'Missing GloFAS upstream area raster: {up_path}'
        )
    if not ldd_path.exists():
        raise FileNotFoundError(f'Missing GloFAS LDD raster: {ldd_path}')
    with xr.open_dataset(up_path) as ds:
        if 'Band1' not in ds or 'lat' not in ds:
            raise KeyError(
                f"Expected 'Band1' and 'lat' in {up_path}, "
                f'got {list(ds.variables)}'
            )
        up = ds['Band1'].to_numpy()
        lat0 = float(ds['lat'].to_numpy()[0])
    with xr.open_dataset(ldd_path) as ds:
        if 'Band1' not in ds:
            raise KeyError(
                f"Expected 'Band1' in {ldd_path}, got {list(ds.variables)}"
            )
        ldd = ds['Band1'].to_numpy()
    if (
        up.shape != (GLOFAS_NLAT, GLOFAS_NLON)
        or abs(lat0 - (90.0 - GLOFAS_RES_DEG / 2.0)) > _LAT0_TOL
    ):
        raise ValueError(
            f'Unexpected GloFAS grid {up.shape}, first latitude {lat0}'
        )
    up_km2 = np.where(np.isfinite(up), up / 1e6, 0.0).astype(np.float32)
    ldd_arr = np.where(np.isfinite(ldd), ldd, 0).astype(np.int64)
    return up_km2, ldd_arr


def _step(
    rows: np.ndarray,
    cols: np.ndarray,
    ldd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One step down the PCRaster drain directions; off-grid links are cut."""
    nlat, nlon = ldd.shape
    code = ldd[rows, cols]
    r2 = rows + LDD_DROW[code]
    c2 = cols + LDD_DCOL[code]
    ok = (
        (code >= 1)
        & (code != _LDD_PIT_CODE)
        & (r2 >= 0)
        & (r2 < nlat)
        & (c2 >= 0)
        & (c2 < nlon)
    )
    return np.where(ok, r2, 0), np.where(ok, c2, 0), ok


def _cell_xy(
    rows: np.ndarray,
    cols: np.ndarray,
    res: float = GLOFAS_RES_DEG,
) -> np.ndarray:
    """Convert `(rows, cols)` indices to `(lon, lat)` cell-center coords."""
    return np.stack(
        [-180.0 + (cols + 0.5) * res, 90.0 - (rows + 0.5) * res],
        axis=1,
    )


def _index_of(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Position of each key in `sorted_keys`, or `-1`."""
    if not len(sorted_keys):
        return np.full(len(keys), -1, dtype=np.int64)
    pos = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return np.where(sorted_keys[pos] == keys, pos, -1)


def build_glofas_pyramid(
    glofas_dir: Path,
) -> dict[str, Any]:
    """Build the GloFAS 0.05° pyramid from rasters."""
    t0 = time.time()
    up, ldd = _read_glofas_rasters(glofas_dir)

    rows, cols = np.nonzero(up >= GLOFAS_MIN_AREA_KM2)
    lin = rows * GLOFAS_NLON + cols
    area = up[rows, cols]
    r2, c2, ok = _step(rows, cols, ldd)
    down = np.where(ok, _index_of(lin, r2 * GLOFAS_NLON + c2), -1)
    glofas = {
        'levels': _point_levels(_cell_xy(rows, cols), area, down, GLOFAS_LOD),
        'cell_lin': lin.astype(np.int64),
        'cell_area': area.astype(np.float32),
    }
    logger.info(
        'Built GloFAS (%d cells) network in %.1f s',
        len(lin),
        time.time() - t0,
    )
    return glofas


def build_geoglows_pyramid(geoglows_dir: Path) -> dict[str, Any]:  # noqa: PLR0915
    """Build the zoom-stratified GEOGLOWS v2 TDX-Hydro pyramid."""
    gpkg_path = geoglows_dir / 'global_streams_simplified.gpkg'
    attrs_path = geoglows_dir / 'geoglows_attrs_v1.npz'
    if not gpkg_path.exists():
        raise FileNotFoundError(f'Missing GEOGLOWS GeoPackage: {gpkg_path}')
    if not attrs_path.exists():
        raise FileNotFoundError(f'Missing GEOGLOWS attributes: {attrs_path}')

    t0 = time.time()
    table = [row for row in GEOGLOWS_LOD if row[2] is not None]
    with np.load(attrs_path) as z:
        sel = z['area_km2'] >= min(row[1] for row in table)
        linkno = z['linkno'][sel]
        area = z['area_km2'][sel]
        ds_link = z['ds_linkno'][sel]

    ids = pyogrio.read_dataframe(
        gpkg_path,
        read_geometry=False,
        fid_as_index=True,
        columns=['LINKNO'],
    )
    gpkg_link = ids['LINKNO'].to_numpy()
    gpkg_fid = ids.index.to_numpy()
    o = np.argsort(gpkg_link)
    pos = _index_of(gpkg_link[o], linkno)
    found = pos >= 0
    linkno = linkno[found]
    area = area[found]
    ds_link = ds_link[found]
    fids = gpkg_fid[o][pos[found]]
    df = pyogrio.read_dataframe(gpkg_path, fids=fids)
    where = _index_of(linkno, df['LINKNO'].to_numpy())
    geoms = np.empty(len(linkno), dtype=object)
    geoms[where[where >= 0]] = df.geometry.to_numpy()[where >= 0]
    has_geom = np.array([g is not None for g in geoms])
    linkno = linkno[has_geom]
    area = area[has_geom]
    ds_link = ds_link[has_geom]
    geoms = geoms[has_geom]

    coords, vidx = shapely.get_coordinates(geoms, return_index=True)
    vcount = np.bincount(vidx, minlength=len(geoms))
    voff = np.concatenate([[0], np.cumsum(vcount)]).astype(np.int64)
    down = _index_of(linkno, ds_link)

    first = coords[voff[:-1]]
    last = coords[np.maximum(voff[1:] - 1, 0)]
    has_down = down >= 0
    ds = down[has_down]

    def _gap(p: np.ndarray) -> np.ndarray:
        return np.minimum(
            np.hypot(*(p - first[ds]).T),
            np.hypot(*(p - last[ds]).T),
        )

    reversed_ = np.zeros(len(geoms), dtype=bool)
    reversed_[has_down] = _gap(first[has_down]) + 1e-9 < _gap(last[has_down])
    for i in np.flatnonzero(reversed_).tolist():
        coords[voff[i] : voff[i + 1]] = coords[voff[i] : voff[i + 1]][::-1]

    first = coords[voff[:-1]]
    last = coords[np.maximum(voff[1:] - 1, 0)]
    mid = coords[(voff[:-1] + np.maximum(voff[1:] - 1, 0)) // 2]
    lat_order = np.argsort(mid[:, 1])

    levels = []
    for _, min_area, tol in table:
        nodes, offsets, _ = _split_chains(
            down, area >= min_area, include_end=False
        )
        n = len(offsets) - 1
        lengths = vcount[nodes]
        vertex = _gather_ranges(voff[nodes], lengths)
        line_of_vertex = np.repeat(
            np.repeat(np.arange(n), np.diff(offsets)),
            lengths,
        )
        a = area[nodes]
        chain_river_id = (
            linkno[nodes[offsets[1:] - 1]].astype(np.int32)
            if n
            else np.zeros(0, dtype=np.int32)
        )
        levels.append(
            _pack_level(
                coords[vertex],
                line_of_vertex,
                n,
                np.minimum.reduceat(a, offsets[:-1]) if n else a[:0],
                np.maximum.reduceat(a, offsets[:-1]) if n else a[:0],
                float(tol or 0.0),
                river_id=chain_river_id,
            )
        )
    logger.info(
        'Built GEOGLOWS pyramid (%d reaches, %d flipped) in %.1f s',
        len(linkno),
        int(reversed_.sum()),
        time.time() - t0,
    )
    return {
        'levels': levels,
        'reach_lat': mid[lat_order, 1].astype(np.float32),
        'reach_lon': mid[lat_order, 0].astype(np.float32),
        'reach_lon0': first[lat_order, 0].astype(np.float32),
        'reach_lat0': first[lat_order, 1].astype(np.float32),
        'reach_lon1': last[lat_order, 0].astype(np.float32),
        'reach_lat1': last[lat_order, 1].astype(np.float32),
        'reach_linkno': linkno[lat_order].astype(np.int32),
        'reach_area': area[lat_order].astype(np.float32),
    }


def build_floodhub_pyramid(  # noqa: PLR0915
    shp_path: Path,
    lut_path: Path | None = None,
) -> dict[str, Any]:
    """Build the zoom-stratified HydroRIVERS + FloodHub forecast pyramid."""
    if not shp_path.exists():
        raise FileNotFoundError(f'Missing HydroRIVERS shapefile: {shp_path}')

    t0 = time.time()
    fields = set(pyogrio.read_info(str(shp_path)).get('fields', ()))
    cols = ['HYRIV_ID', 'NEXT_DOWN', 'UPLAND_SKM', 'ORD_STRA']
    has_hybas_col = 'HYBAS_L12' in fields
    if has_hybas_col:
        cols.append('HYBAS_L12')
    df = pyogrio.read_dataframe(
        str(shp_path),
        columns=cols,
        where='UPLAND_SKM >= 50',
    )
    hyriv = df['HYRIV_ID'].to_numpy(dtype=np.int32)
    next_d = df['NEXT_DOWN'].to_numpy(dtype=np.int32)
    area = df['UPLAND_SKM'].to_numpy(dtype=np.float32)
    order = df['ORD_STRA'].to_numpy(dtype=np.int8)
    shp_hybas = (
        df['HYBAS_L12'].to_numpy(dtype=np.int64)
        if has_hybas_col
        else np.zeros(len(hyriv), dtype=np.int64)
    )
    geoms = df.geometry.to_numpy()

    o = np.argsort(hyriv)
    hyriv = hyriv[o]
    next_d = next_d[o]
    area = area[o]
    order = order[o]
    shp_hybas = shp_hybas[o]
    geoms = geoms[o]

    if lut_path is not None and lut_path.exists():
        with np.load(lut_path, allow_pickle=False) as z:
            lut_ids = z['hyriv_id'].astype(np.int32)
            lut_fc = z['has_forecast'].astype(np.bool_)
            lut_hb = z['hybas_l12'].astype(np.int64)
        pos_lut = _index_of(lut_ids, hyriv)
        no_fc = np.zeros(len(hyriv), dtype=np.bool_)
        has_fc = np.where(pos_lut >= 0, lut_fc[np.maximum(pos_lut, 0)], no_fc)
        hybas = np.where(
            pos_lut >= 0, lut_hb[np.maximum(pos_lut, 0)], shp_hybas
        )
    else:
        has_fc = np.ones(len(hyriv), dtype=np.bool_)
        hybas = shp_hybas

    has_geom = np.array([g is not None and not g.is_empty for g in geoms])
    keep_base = has_geom & ((area >= _BASE_MIN_AREA_KM2) | has_fc)
    hyriv = hyriv[keep_base]
    next_d = next_d[keep_base]
    area = area[keep_base]
    order = order[keep_base]
    has_fc = has_fc[keep_base]
    hybas = hybas[keep_base]
    geoms = geoms[keep_base]

    coords, vidx = shapely.get_coordinates(geoms, return_index=True)
    vcount = np.bincount(vidx, minlength=len(geoms))
    voff = np.concatenate([[0], np.cumsum(vcount)]).astype(np.int64)
    down_raw = _index_of(hyriv, next_d)

    first = coords[voff[:-1]]
    last = coords[np.maximum(voff[1:] - 1, 0)]
    has_down = down_raw >= 0
    ds = down_raw[has_down]

    def _gap(p: np.ndarray) -> np.ndarray:
        return np.minimum(
            np.hypot(*(p - first[ds]).T),
            np.hypot(*(p - last[ds]).T),
        )

    reversed_ = np.zeros(len(geoms), dtype=bool)
    reversed_[has_down] = _gap(first[has_down]) + 1e-9 < _gap(last[has_down])
    for i in np.flatnonzero(reversed_).tolist():
        coords[voff[i] : voff[i + 1]] = coords[voff[i] : voff[i + 1]][::-1]

    mid = coords[(voff[:-1] + np.maximum(voff[1:] - 1, 0)) // 2]
    fc_idx = np.flatnonzero(has_fc)
    fc_order = fc_idx[np.argsort(mid[fc_idx, 1])]

    same_fc = (down_raw >= 0) & (has_fc == has_fc[np.maximum(down_raw, 0)])
    down_fc = np.where(same_fc, down_raw, -1)
    same_hb = same_fc & ((~has_fc) | (hybas == hybas[np.maximum(down_raw, 0)]))
    down_hb = np.where(same_hb, down_raw, -1)

    levels = []
    for _, min_area, tol in FLOODHUB_PYRAMID_LOD:
        down_lvl = down_fc if min_area >= _COARSE_DOWN_AREA_KM2 else down_hb
        keep = (
            (area >= min_area)
            if min_area > _FINE_KEEP_AREA_KM2
            else ((area >= min_area) | has_fc)
        )
        nodes, offsets, _ = _split_chains(down_lvl, keep, include_end=False)
        n = len(offsets) - 1
        lengths = vcount[nodes]
        vertex = _gather_ranges(voff[nodes], lengths)
        line_of_vertex = np.repeat(
            np.repeat(np.arange(n), np.diff(offsets)),
            lengths,
        )
        a = area[nodes]
        end_nodes = nodes[offsets[1:] - 1] if n else np.zeros(0, dtype=np.int64)
        start_nodes = nodes[offsets[:-1]] if n else np.zeros(0, dtype=np.int64)
        levels.append(
            _pack_level(
                coords[vertex],
                line_of_vertex,
                n,
                np.minimum.reduceat(a, offsets[:-1]) if n else a[:0],
                np.maximum.reduceat(a, offsets[:-1]) if n else a[:0],
                float(tol or 0.0),
                river_id=hyriv[end_nodes].astype(np.int32),
                hybas_l12=hybas[end_nodes].astype(np.int64),
                has_forecast=has_fc[start_nodes].astype(np.uint8),
                stream_order=order[end_nodes].astype(np.int8),
            )
        )
    logger.info(
        'Built FloodHub HydroRIVERS pyramid (%d reaches, %d flipped) in %.1f s',
        len(hyriv),
        int(reversed_.sum()),
        time.time() - t0,
    )
    return {
        'levels': levels,
        'reach_lat': mid[fc_order, 1].astype(np.float32),
        'reach_lon': mid[fc_order, 0].astype(np.float32),
        'reach_hyriv_id': hyriv[fc_order].astype(np.int32),
        'reach_hybas_l12': hybas[fc_order].astype(np.int64),
        'reach_area': area[fc_order].astype(np.float32),
    }


def query_geoglows_reaches(  # noqa: PLR0913, PLR0917
    gpkg_path: Path,
    lookup: tuple[np.ndarray, np.ndarray],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area: float,
) -> list[dict[str, Any]]:
    """Query single TDX-Hydro reaches (with `LINKNO`) in a bounding box."""
    if not gpkg_path.exists():
        return []
    df = pyogrio.read_dataframe(
        gpkg_path,
        bbox=(min_lon, min_lat, max_lon, max_lat),
    )
    if df.empty:
        return []
    keys, areas = lookup
    links = df['LINKNO'].to_numpy()
    pos = _index_of(keys, links)
    a = np.where(pos >= 0, areas[np.maximum(pos, 0)], 0.0)
    feats: list[dict[str, Any]] = []
    for i in np.flatnonzero(a >= min_area):
        geom = df.geometry.to_numpy()[i]
        if geom is None or geom.is_empty:
            continue
        feats.append(
            {
                'type': 'Feature',
                'geometry': mapping(geom),
                'properties': {
                    'river_id': int(links[i]),
                    'upstream_area_km2': round(float(a[i]), 1),
                },
            }
        )
    return feats


def extract_level_features(  # noqa: PLR0913
    level: Mapping[str, np.ndarray],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    *,
    hybas_to_sev: Mapping[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Extract GeoJSON LineString features intersecting a bounding box."""
    b = level['bbox']
    idx = np.flatnonzero(
        (b[:, 2] >= min_lon)
        & (b[:, 0] <= max_lon)
        & (b[:, 3] >= min_lat)
        & (b[:, 1] <= max_lat)
    )
    if not idx.size:
        return []
    offsets = level['offsets']
    starts = offsets[idx]
    lengths = offsets[idx + 1] - starts
    keep = lengths >= _MIN_POLYLINE_VERTICES
    if not keep.all():
        idx = idx[keep]
        starts = starts[keep]
        lengths = lengths[keep]
        if not idx.size:
            return []

    v_idx = _gather_ranges(starts, lengths)
    all_xy = np.round(level['coords'][v_idx].astype(np.float64), 4).tolist()
    v_off = np.concatenate([[0], np.cumsum(lengths)]).tolist()
    amax_list = np.round(level['amax'][idx].astype(np.float64), 1).tolist()
    amin_list = np.round(level['amin'][idx].astype(np.float64), 1).tolist()

    river_id = level.get('river_id')
    has_fc_arr = level.get('has_forecast')
    hybas_arr = level.get('hybas_l12')
    order_arr = level.get('stream_order')
    is_floodhub = has_fc_arr is not None

    rids = river_id[idx].tolist() if river_id is not None else None
    if is_floodhub:
        fcs = has_fc_arr[idx].tolist()
        hbs = (
            hybas_arr[idx].tolist() if hybas_arr is not None else [0] * len(idx)
        )
        ords = order_arr[idx].tolist() if order_arr is not None else None
        feats: list[dict[str, Any]] = []
        for k in range(len(idx)):
            rid = rids[k] if rids is not None else 0
            has_fc = bool(fcs[k])
            hb_id = hbs[k]
            props: dict[str, Any] = {
                'upstream_area_km2': amax_list[k],
                'area_min_km2': amin_list[k],
                'river_id': f'HYRIV_{rid}' if rid > 0 else None,
                'has_forecast': has_fc,
                'gauge_id': f'hybas_{hb_id}'
                if (has_fc and hb_id > 0)
                else None,
                'severity_rank': (
                    int(hybas_to_sev.get(hb_id, 0))
                    if (has_fc and hybas_to_sev is not None)
                    else 0
                ),
            }
            if ords is not None:
                props['stream_order'] = ords[k]
            feats.append(
                {
                    'type': 'Feature',
                    'geometry': {
                        'type': 'LineString',
                        'coordinates': all_xy[v_off[k] : v_off[k + 1]],
                    },
                    'properties': props,
                }
            )
        return feats

    if rids is not None:
        return [
            {
                'type': 'Feature',
                'geometry': {
                    'type': 'LineString',
                    'coordinates': all_xy[v_off[k] : v_off[k + 1]],
                },
                'properties': {
                    'upstream_area_km2': amax_list[k],
                    'area_min_km2': amin_list[k],
                    'river_id': rids[k],
                },
            }
            for k in range(len(idx))
        ]

    return [
        {
            'type': 'Feature',
            'geometry': {
                'type': 'LineString',
                'coordinates': all_xy[v_off[k] : v_off[k + 1]],
            },
            'properties': {
                'upstream_area_km2': amax_list[k],
                'area_min_km2': amin_list[k],
            },
        }
        for k in range(len(idx))
    ]


def _deduplicate_floodhub_by_hybas(
    net: Mapping[str, Any],
    idx: np.ndarray,
) -> np.ndarray:
    """Keep the reach with maximum `reach_area` per unique `reach_hybas_l12`."""
    if idx.size <= 1:
        return idx
    order = np.lexsort((net['reach_area'][idx], net['reach_hybas_l12'][idx]))
    sorted_idx = idx[order]
    sorted_hbs = net['reach_hybas_l12'][sorted_idx]
    keep = np.concatenate([sorted_hbs[1:] != sorted_hbs[:-1], [True]])
    return sorted_idx[keep]


def _floodhub_prediction_points(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float,
    max_points: int,
) -> list[dict[str, Any]]:
    """Extract deduplicated FloodHub forecast reach points in a bbox."""
    if 'reach_lat' not in net or 'reach_hybas_l12' not in net:
        return []
    rlat = net['reach_lat']
    i0 = int(np.searchsorted(rlat, min_lat, side='left'))
    i1 = int(np.searchsorted(rlat, max_lat, side='right'))
    if i0 >= i1:
        return []
    rlon = net['reach_lon'][i0:i1]
    hbs = net['reach_hybas_l12'][i0:i1]
    rarea = net['reach_area'][i0:i1]
    hit = i0 + np.flatnonzero(
        (rlon >= min_lon)
        & (rlon <= max_lon)
        & (hbs > 0)
        & (rarea >= min_area_km2)
    )
    if not hit.size:
        return []
    hit = _deduplicate_floodhub_by_hybas(net, hit)
    if len(hit) > max_points:
        hit = hit[np.argsort(-net['reach_area'][hit])[:max_points]]
    hrids = net.get('reach_hyriv_id')
    return [
        {
            'lat': round(float(net['reach_lat'][i]), 4),
            'lon': round(float(net['reach_lon'][i]), 4),
            'gauge_id': f'hybas_{int(net["reach_hybas_l12"][i])}',
            'river_id': (
                f'HYRIV_{int(hrids[i])}'
                if hrids is not None and int(hrids[i]) > 0
                else None
            ),
            'upstream_area_km2': round(float(net['reach_area'][i]), 1),
            'has_forecast': True,
        }
        for i in hit.tolist()
    ]


def _glofas_prediction_points(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float,
    max_points: int,
) -> list[dict[str, Any]]:
    """Extract GloFAS 0.05-deg river cell centers in a bbox."""
    if 'cell_lin' not in net or 'cell_area' not in net:
        return []
    r_min = max(0, math.floor((90.0 - max_lat) / GLOFAS_RES_DEG - 0.5))
    r_max = min(
        GLOFAS_NLAT - 1,
        math.ceil((90.0 - min_lat) / GLOFAS_RES_DEG - 0.5),
    )
    cell_lin = net['cell_lin']
    j0 = int(np.searchsorted(cell_lin, r_min * GLOFAS_NLON, side='left'))
    j1 = int(np.searchsorted(cell_lin, (r_max + 1) * GLOFAS_NLON, side='left'))
    if j0 >= j1:
        return []
    sub_lin = cell_lin[j0:j1]
    sub_area = net['cell_area'][j0:j1]
    rows = sub_lin // GLOFAS_NLON
    cols = sub_lin % GLOFAS_NLON
    lats = 90.0 - (rows + 0.5) * GLOFAS_RES_DEG
    lons = -180.0 + (cols + 0.5) * GLOFAS_RES_DEG
    hit = np.flatnonzero(
        (lats >= min_lat)
        & (lats <= max_lat)
        & (lons >= min_lon)
        & (lons <= max_lon)
        & (sub_area >= min_area_km2)
    )
    if not hit.size:
        return []
    if len(hit) > max_points:
        hit = hit[np.argsort(-sub_area[hit])[:max_points]]
    return [
        {
            'lat': round(float(lats[k]), 3),
            'lon': round(float(lons[k]), 3),
            'river_id': f'{float(lats[k]):.3f},{float(lons[k]):.3f}',
            'upstream_area_km2': round(float(sub_area[k]), 1),
            'has_forecast': True,
        }
        for k in hit.tolist()
    ]


def _geoglows_prediction_points(  # noqa: PLR0913, PLR0917
    net: Mapping[str, Any],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float,
    max_points: int,
) -> list[dict[str, Any]]:
    """Extract GEOGLOWS TDX-Hydro reach prediction points in a bbox."""
    if 'reach_lat' not in net or 'reach_linkno' not in net:
        return []
    rlat = net['reach_lat']
    k0 = int(np.searchsorted(rlat, min_lat, side='left'))
    k1 = int(np.searchsorted(rlat, max_lat, side='right'))
    if k0 >= k1:
        return []
    rlon = net['reach_lon'][k0:k1]
    rarea = net['reach_area'][k0:k1]
    hit = k0 + np.flatnonzero(
        (rlon >= min_lon) & (rlon <= max_lon) & (rarea >= min_area_km2)
    )
    if not hit.size:
        return []
    if len(hit) > max_points:
        hit = hit[np.argsort(-net['reach_area'][hit])[:max_points]]
    return [
        {
            'lat': round(float(net['reach_lat'][i]), 4),
            'lon': round(float(net['reach_lon'][i]), 4),
            'river_id': int(net['reach_linkno'][i]),
            'upstream_area_km2': round(float(net['reach_area'][i]), 1),
            'has_forecast': True,
        }
        for i in hit.tolist()
    ]


def extract_prediction_points(  # noqa: PLR0913, PLR0917
    model: str,
    net: Mapping[str, Any] | None,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    min_area_km2: float = 0.0,
    max_points: int = 600,
) -> list[dict[str, Any]]:
    """Extract discrete model prediction points inside a bounding box."""
    if net is None:
        return []
    if model == 'floodhub':
        return _floodhub_prediction_points(
            net, min_lon, min_lat, max_lon, max_lat, min_area_km2, max_points
        )
    if model == 'glofas':
        return _glofas_prediction_points(
            net, min_lon, min_lat, max_lon, max_lat, min_area_km2, max_points
        )
    if model == 'geoglows':
        return _geoglows_prediction_points(
            net, min_lon, min_lat, max_lon, max_lat, min_area_km2, max_points
        )
    return []


def resolve_cross_network_click(  # noqa: C901, PLR0912, PLR0913, PLR0917
    lat: float,
    lon: float,
    upstream_area_km2: object,
    snap_glofas_fn: Callable[..., dict[str, Any] | None],
    snap_geoglows_fn: Callable[..., dict[str, Any] | None],
    area_min_km2: object = None,
    network: str | None = None,
    river_id: object = None,
    snap_floodhub_fn: Callable[..., dict[str, Any] | None] | None = None,
    gauge_id: str | None = None,
) -> dict[str, Any] | None:
    """Map a click on one river network to every model's forecast element."""
    area = parse_finite_float(upstream_area_km2)
    if area is None or area <= 0.0:
        return None
    amin = (
        parse_finite_float(area_min_km2)
        if area_min_km2 not in (None, '')
        else None
    )
    rng = (amin, area) if amin is not None and 0.0 < amin <= area else None
    out: dict[str, Any] = {
        'network': network,
        'target_area_km2': area,
        'floodhub': None,
        'glofas': None,
        'geoglows': None,
    }
    linkno = as_linkno(river_id)
    if network == 'geoglows':
        if linkno is not None and (rng is None or rng[0] >= rng[1]):
            out['geoglows'] = {
                'river_id': linkno,
                'lat': round(float(lat), 4),
                'lon': round(float(lon), 4),
                'upstream_area_km2': round(area, 1),
                'offset_km': 0.0,
            }
        else:
            snapped = snap_geoglows_fn(lat, lon, area, area_range=rng)
            if snapped is not None:
                out['geoglows'] = snapped
            elif linkno is not None:
                out['geoglows'] = {
                    'river_id': linkno,
                    'lat': round(float(lat), 4),
                    'lon': round(float(lon), 4),
                    'upstream_area_km2': round(area, 1),
                    'offset_km': 0.0,
                }
        if out['geoglows']:
            out['target_area_km2'] = out['geoglows']['upstream_area_km2']
        out['glofas'] = snap_glofas_fn(
            lat, lon, out['target_area_km2'], radius_cells=4
        )
        if snap_floodhub_fn is not None:
            out['floodhub'] = snap_floodhub_fn(
                lat, lon, out['target_area_km2'], radius_deg=0.25
            )
    elif network == 'glofas':
        out['glofas'] = snap_glofas_fn(
            lat,
            lon,
            area,
            area_range=rng,
            radius_cells=3,
        )
        gg_lat, gg_lon = lat, lon
        if out['glofas']:
            out['target_area_km2'] = out['glofas']['upstream_area_km2']
            gg_lat = float(out['glofas']['lat'])
            gg_lon = float(out['glofas']['lon'])
        out['geoglows'] = snap_geoglows_fn(
            gg_lat, gg_lon, out['target_area_km2'], radius_deg=0.20
        )
        if snap_floodhub_fn is not None:
            out['floodhub'] = snap_floodhub_fn(
                gg_lat, gg_lon, out['target_area_km2'], radius_deg=0.25
            )
    else:
        fh_reach_id = (
            str(river_id)
            if river_id and not is_geoglows_river_id(river_id)
            else None
        )
        if gauge_id and (rng is None or rng[0] >= rng[1]):
            out['floodhub'] = {
                'gauge_id': gauge_id,
                'river_id': fh_reach_id,
                'lat': round(float(lat), 4),
                'lon': round(float(lon), 4),
                'upstream_area_km2': round(area, 1),
                'offset_km': 0.0,
            }
        elif snap_floodhub_fn is not None:
            snapped_fh = snap_floodhub_fn(
                lat, lon, area, area_range=rng, radius_deg=0.20
            )
            if snapped_fh is not None:
                out['floodhub'] = snapped_fh
                out['target_area_km2'] = snapped_fh['upstream_area_km2']
            elif gauge_id:
                out['floodhub'] = {
                    'gauge_id': gauge_id,
                    'river_id': fh_reach_id,
                    'lat': round(float(lat), 4),
                    'lon': round(float(lon), 4),
                    'upstream_area_km2': round(area, 1),
                    'offset_km': 0.0,
                }
        target_a = out['target_area_km2']
        out['glofas'] = snap_glofas_fn(
            lat, lon, target_a, area_range=rng, radius_cells=4
        )
        out['geoglows'] = snap_geoglows_fn(
            lat, lon, target_a, area_range=rng, radius_deg=0.20
        )
    return out


def find_hydrorivers_shp(search_dirs: Sequence[Path]) -> Path | None:
    """Locate `HydroRIVERS_v10.shp` across `search_dirs`."""
    for base in search_dirs:
        cand = base / 'HydroRIVERS_v10_shp' / 'HydroRIVERS_v10.shp'
        if cand.is_file():
            return cand
        direct = base / 'HydroRIVERS_v10.shp'
        if direct.is_file():
            return direct
    return None


def find_floodhub_lut(search_dirs: Sequence[Path]) -> Path | None:
    """Locate `hydrorivers_floodhub_v1.npz` across `search_dirs` if present."""
    for base in search_dirs:
        cand = base / 'hydrorivers_floodhub_v1.npz'
        if cand.is_file():
            return cand
    return None


def build_all_pyramids(
    river_networks_dir: Path,
    output_dir: Path | None = None,
    models: Sequence[str] = ('glofas', 'geoglows'),
) -> dict[str, list[int]]:
    """Build and persist zoom-stratified river network pyramids for `models`.

    Args:
        river_networks_dir: Directory containing `glofas_v4/`, `geoglows_v2/`,
            and/or `HydroRIVERS_v10_shp/`.
        output_dir: Optional output directory for `.npz` pyramids (defaults to
            each model's subdirectory under `river_networks_dir`).
        models: Sequence of model identifiers to build (`'glofas'`,
            `'geoglows'`, `'floodhub'`).

    Returns:
        Mapping from model name to list of polyline counts per zoom level.
    """
    if not river_networks_dir.exists():
        raise FileNotFoundError(
            f'river_networks_dir does not exist: {river_networks_dir}'
        )
    glofas_dir = river_networks_dir / 'glofas_v4'
    geoglows_dir = river_networks_dir / 'geoglows_v2'

    out_counts: dict[str, list[int]] = {}
    if 'glofas' in models:
        glofas_net = build_glofas_pyramid(glofas_dir)
        glofas_out = (
            output_dir if output_dir is not None else glofas_dir
        ) / f'glofas_network_v{CACHE_VERSION}.npz'
        save_network_pyramid(
            glofas_out,
            glofas_net['levels'],
            pyramid_signature(GLOFAS_LOD),
            cell_lin=glofas_net['cell_lin'],
            cell_area=glofas_net['cell_area'],
        )
        out_counts['glofas'] = [
            len(lvl['offsets']) - 1 for lvl in glofas_net['levels']
        ]

    if 'geoglows' in models:
        gg_net = build_geoglows_pyramid(geoglows_dir)
        gg_out = (
            output_dir if output_dir is not None else geoglows_dir
        ) / f'geoglows_network_v{CACHE_VERSION}.npz'
        gg_extra = {k: v for k, v in gg_net.items() if k != 'levels'}
        save_network_pyramid(
            gg_out,
            gg_net['levels'],
            pyramid_signature(GEOGLOWS_LOD),
            **gg_extra,
        )
        out_counts['geoglows'] = [
            len(lvl['offsets']) - 1 for lvl in gg_net['levels']
        ]

    if 'floodhub' in models:
        search_dirs = (river_networks_dir, river_networks_dir.parent)
        shp_path = find_hydrorivers_shp(search_dirs)
        if shp_path is None:
            raise FileNotFoundError(
                f'Missing HydroRIVERS_v10.shp under {river_networks_dir}'
            )
        fh_net = build_floodhub_pyramid(
            shp_path, find_floodhub_lut(search_dirs)
        )
        fh_target_dir = output_dir if output_dir is not None else glofas_dir
        fh_target_dir.mkdir(parents=True, exist_ok=True)
        fh_out = fh_target_dir / f'floodhub_network_v{CACHE_VERSION}.npz'
        fh_extra = {k: v for k, v in fh_net.items() if k != 'levels'}
        save_network_pyramid(
            fh_out,
            fh_net['levels'],
            pyramid_signature(FLOODHUB_PYRAMID_LOD),
            **fh_extra,
        )
        out_counts['floodhub'] = [
            len(lvl['offsets']) - 1 for lvl in fh_net['levels']
        ]
    return out_counts
