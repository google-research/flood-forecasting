# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for frontend MaaS river-network pyramids and UI constants."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
import xarray as xr
from shapely.geometry import LineString, MultiLineString

import frontend.maas_pyramids as mp
from frontend.maas_pyramids import (
    EXCEEDANCE_CLASSES,
    FH_SEVERITY_LABELS,
    FH_SEVERITY_TO_RISK,
    FLOODHUB_PYRAMID_LOD,
    GEOGLOWS_LOD,
    GLOFAS_LOD,
    LDD_DCOL,
    LDD_DROW,
    MAAS_MODEL_NAMES,
    NETWORK_LABELS,
    RISK_RANK,
    UNASSESSED_COLOR,
    build_all_pyramids,
    build_floodhub_pyramid,
    build_geoglows_pyramid,
    build_glofas_pyramid,
    clear_pyramid_load_cache,
    extract_level_features,
    extract_prediction_points,
    find_floodhub_lut,
    find_hydrorivers_shp,
    glofas_cell_polygon,
    index_of_sorted,
    load_floodhub_lut_arrays,
    load_network_pyramid,
    lod_for_zoom,
    pyramid_signature,
    resolve_cross_network_click,
    save_network_pyramid,
)
from frontend.tests.conftest import make_symlink

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _clear_pyramid_cache() -> Iterator[None]:
    """Ensure pyramid load cache starts and finishes clean for every test."""
    clear_pyramid_load_cache()
    yield
    clear_pyramid_load_cache()


def _make_valid_level(n_lines: int = 1) -> dict[str, np.ndarray]:
    """Build a minimal valid pyramid level containing `n_lines` polylines."""
    coords = np.zeros((n_lines * 2, 2), dtype=np.float32)
    bbox = np.zeros((n_lines, 4), dtype=np.float32)
    for i in range(n_lines):
        x0, y0 = float(i), 10.0
        coords[2 * i] = [x0, y0]
        coords[2 * i + 1] = [x0 + 0.5, y0 + 0.5]
        bbox[i] = [x0, y0, x0 + 0.5, y0 + 0.5]
    return {
        'coords': coords,
        'offsets': np.arange(0, (n_lines + 1) * 2, 2, dtype=np.int64),
        'bbox': bbox,
        'amin': np.full(n_lines, 500.0, dtype=np.float32),
        'amax': np.full(n_lines, 1500.0, dtype=np.float32),
    }


def _write_glofas_rasters(
    glofas_dir: Path,
    up_km2: np.ndarray,
    ldd: np.ndarray,
    *,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
) -> None:
    """Write synthetic GloFAS `upArea_repaired.nc` and `ldd_repaired.nc`."""
    glofas_dir.mkdir(parents=True, exist_ok=True)
    nlat, nlon = up_km2.shape
    res = mp.GLOFAS_RES_DEG
    lat_arr = (
        lat
        if lat is not None
        else 90.0 - (np.arange(nlat, dtype=np.float64) + 0.5) * res
    )
    lon_arr = (
        lon
        if lon is not None
        else -180.0 + (np.arange(nlon, dtype=np.float64) + 0.5) * res
    )
    ds_up = xr.Dataset(
        {'Band1': (('lat', 'lon'), (up_km2 * 1e6).astype(np.float32))},
        coords={'lat': lat_arr, 'lon': lon_arr},
    )
    ds_ldd = xr.Dataset(
        {'Band1': (('lat', 'lon'), ldd.astype(np.float32))},
        coords={'lat': lat_arr, 'lon': lon_arr},
    )
    ds_up.to_netcdf(glofas_dir / 'upArea_repaired.nc')
    ds_ldd.to_netcdf(glofas_dir / 'ldd_repaired.nc')


def _write_hydrorivers_shp(
    shp_path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write a synthetic HydroRIVERS shapefile at `shp_path`."""
    shp_path.parent.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame(rows, geometry='geometry', crs='EPSG:4326')
    pyogrio.write_dataframe(gdf, shp_path)


@pytest.mark.unit
def test_ui_constants_cover_all_providers_and_are_immutable() -> None:
    """Verify display labels, severity mappings, immutability, and aliases."""
    assert set(MAAS_MODEL_NAMES) == {'floodhub', 'glofas', 'geoglows'}
    assert set(NETWORK_LABELS) == {'floodhub', 'glofas', 'geoglows'}
    assert set(FH_SEVERITY_LABELS) == set(FH_SEVERITY_TO_RISK)
    assert len(EXCEEDANCE_CLASSES) == 5
    assert RISK_RANK['EXTREME'] > RISK_RANK['NORMAL'] > RISK_RANK['UNKNOWN']
    assert UNASSESSED_COLOR.startswith('#')
    assert FLOODHUB_PYRAMID_LOD is GEOGLOWS_LOD
    assert isinstance(GLOFAS_LOD, tuple)
    assert isinstance(GEOGLOWS_LOD, tuple)
    assert not hasattr(mp, 'query_geoglows_reaches')

    with pytest.raises(TypeError):
        MAAS_MODEL_NAMES['x'] = 'y'  # type: ignore[index]
    with pytest.raises(TypeError):
        EXCEEDANCE_CLASSES[0]['label'] = 'mutated'  # type: ignore[index]
    with pytest.raises(ValueError, match='read-only'):
        LDD_DROW[0] = 99
    with pytest.raises(ValueError, match='read-only'):
        LDD_DCOL[0] = 99


@pytest.mark.unit
def test_lod_for_zoom_validation_and_bounds() -> None:
    """Verify strict int zoom validation without StopIteration."""
    assert lod_for_zoom(GLOFAS_LOD, 0)[0] == 3
    assert lod_for_zoom(GLOFAS_LOD, 3)[0] == 3
    assert lod_for_zoom(GLOFAS_LOD, 15)[0] == 99
    assert lod_for_zoom(GLOFAS_LOD, 22)[0] == 99

    for bad in (-1, 23, 100, True, False, 3.5, '5'):
        with pytest.raises(ValueError, match='zoom'):
            lod_for_zoom(GLOFAS_LOD, bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='No LOD row'):
        lod_for_zoom(((3, 1000.0, 0.05),), 10)


@pytest.mark.unit
def test_index_of_sorted_handles_empty_and_missing() -> None:
    """Verify binary lookup helper handles empty arrays without IndexError."""
    empty = np.array([], dtype=np.int64)
    vals = np.array([10, 20], dtype=np.int64)
    np.testing.assert_array_equal(index_of_sorted(empty, vals), [-1, -1])
    np.testing.assert_array_equal(index_of_sorted(vals, empty), [])
    np.testing.assert_array_equal(index_of_sorted(empty, empty), [])
    np.testing.assert_array_equal(
        index_of_sorted(np.array([5, 10, 20]), np.array([1, 10, 15, 20, 99])),
        [-1, 1, -1, 2, -1],
    )


@pytest.mark.unit
def test_pyramid_save_load_roundtrip_and_mtime_invalidation(
    tmp_path: Path,
) -> None:
    """Verify persistence, signature check, and mtime cache eviction."""
    sig = pyramid_signature(GLOFAS_LOD)
    out = tmp_path / 'glofas_network_v1.npz'
    save_network_pyramid(
        out,
        [_make_valid_level(1)],
        sig,
        cell_lin=np.array([42], dtype=np.int64),
    )
    loaded1 = load_network_pyramid(out, sig)
    assert loaded1 is not None
    assert len(loaded1['levels']) == 1
    np.testing.assert_array_equal(loaded1['cell_lin'], np.array([42]))
    assert load_network_pyramid(out, 'wrong-sig') is None

    # Re-save with new payload and ensure previous mtime entry is evicted.
    save_network_pyramid(
        out,
        [_make_valid_level(2)],
        sig,
        cell_lin=np.array([42, 99], dtype=np.int64),
    )
    st = out.stat()
    os.utime(out, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    loaded2 = load_network_pyramid(out, sig)
    assert loaded2 is not None
    np.testing.assert_array_equal(loaded2['cell_lin'], np.array([42, 99]))
    assert len(mp._PYRAMID_LOAD_CACHE) == 1  # noqa: SLF001


@pytest.mark.unit
def test_load_network_pyramid_recovers_from_corrupt_and_invalid_files(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify corrupt ZIP, raw .npy, bad n_levels, and missing arrays."""
    sig = pyramid_signature(GLOFAS_LOD)
    caplog.set_level(logging.WARNING, logger=mp.logger.name)

    # Corrupt bytes
    bad_zip = tmp_path / 'corrupt.npz'
    bad_zip.write_bytes(b'not-a-valid-zip-archive')
    assert load_network_pyramid(bad_zip, sig) is None

    # Plain .npy instead of .npz
    raw_npy = tmp_path / 'plain.npy'
    np.save(raw_npy, np.array([1, 2, 3]))
    assert load_network_pyramid(raw_npy, sig) is None

    # Oversized n_levels (> 32)
    oversized = tmp_path / 'oversized.npz'
    np.savez(oversized, signature=np.array(sig), n_levels=np.array(33))
    assert load_network_pyramid(oversized, sig) is None

    # Zero n_levels rejected to prevent levels[0]/levels[-1] IndexError
    zero_levels = tmp_path / 'zero.npz'
    np.savez(zero_levels, signature=np.array(sig), n_levels=np.array(0))
    assert load_network_pyramid(zero_levels, sig) is None

    # Negative n_levels
    neg_levels = tmp_path / 'neg.npz'
    np.savez(neg_levels, signature=np.array(sig), n_levels=np.array(-1))
    assert load_network_pyramid(neg_levels, sig) is None

    # Missing required level arrays (bbox/amin/amax absent)
    incomplete = tmp_path / 'incomplete.npz'
    np.savez(
        incomplete,
        signature=np.array(sig),
        n_levels=np.array(1),
        L0_coords=np.zeros((2, 2), dtype=np.float32),
        L0_offsets=np.array([0, 2], dtype=np.int64),
    )
    assert load_network_pyramid(incomplete, sig) is None

    # Pickled object array rejected by allow_pickle=False (with valid level 0)
    pickled = tmp_path / 'pickled.npz'
    valid_lvl = _make_valid_level(1)
    np.savez(
        pickled,
        signature=np.array(sig),
        n_levels=np.array(1),
        **{f'L0_{k}': v for k, v in valid_lvl.items()},
        extra=np.array([{'a': 1}], dtype=object),
    )
    assert load_network_pyramid(pickled, sig) is None
    assert len(caplog.records) >= 6

    # Unsafe parent directory rejected loudly.
    with pytest.raises(ValueError, match=r'dangerous root|protected|system'):
        save_network_pyramid(Path('/bad.npz'), [_make_valid_level(1)], sig)


@pytest.mark.unit
def test_pyramid_save_and_load_reject_symlinks(tmp_path: Path) -> None:
    """Verify symlinked pyramid paths are rejected on load and save."""
    sig = pyramid_signature(GLOFAS_LOD)
    real_file = tmp_path / 'real.npz'
    save_network_pyramid(real_file, [_make_valid_level(1)], sig)
    link_file = tmp_path / 'link.npz'
    make_symlink(link_file, real_file)
    with pytest.raises(ValueError, match='symlink'):
        load_network_pyramid(link_file, sig)
    with pytest.raises(ValueError, match='symlink'):
        save_network_pyramid(link_file, [_make_valid_level(1)], sig)


@pytest.mark.unit
def test_load_floodhub_lut_arrays_validation_and_recovery(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify safe FloodHub LUT loader handles empty, unsorted, corrupt."""
    caplog.set_level(logging.WARNING, logger=mp.logger.name)
    assert load_floodhub_lut_arrays(tmp_path / 'missing.npz') is None

    # Empty LUT returns valid empty arrays (no crash).
    empty_lut = tmp_path / 'empty.npz'
    np.savez(
        empty_lut,
        hyriv_id=np.zeros(0, dtype=np.int32),
        hybas_l12=np.zeros(0, dtype=np.int64),
        has_forecast=np.zeros(0, dtype=np.bool_),
    )
    loaded_empty = load_floodhub_lut_arrays(empty_lut)
    assert loaded_empty is not None
    assert all(arr.size == 0 for arr in loaded_empty)

    # Non-NPZ .npy file recovers cleanly to None.
    raw_npy = tmp_path / 'plain.npy'
    np.save(raw_npy, np.array([1, 2, 3]))
    assert load_floodhub_lut_arrays(raw_npy) is None

    # Mismatched shapes recover cleanly to None.
    bad_shape = tmp_path / 'bad_shape.npz'
    np.savez(
        bad_shape,
        hyriv_id=np.array([1, 2], dtype=np.int32),
        hybas_l12=np.array([10], dtype=np.int64),
        has_forecast=np.array([True, False], dtype=np.bool_),
    )
    assert load_floodhub_lut_arrays(bad_shape) is None

    # Missing required keys recover cleanly to None.
    missing_keys = tmp_path / 'missing_keys.npz'
    np.savez(missing_keys, hyriv_id=np.array([1], dtype=np.int32))
    assert load_floodhub_lut_arrays(missing_keys) is None
    assert len(caplog.records) >= 3


@pytest.mark.unit
def test_fifo_rejected_without_blocking(tmp_path: Path) -> None:
    """Verify POSIX FIFOs are rejected immediately by safe NPZ loaders."""
    if not hasattr(os, 'mkfifo'):
        pytest.skip('os.mkfifo unsupported on this platform')
    fifo_path = tmp_path / 'pipe.npz'
    os.mkfifo(fifo_path)
    with pytest.raises(ValueError, match='non-regular'):
        load_network_pyramid(fifo_path, pyramid_signature(GLOFAS_LOD))
    with pytest.raises(ValueError, match='non-regular'):
        load_floodhub_lut_arrays(fifo_path)


@pytest.mark.unit
def test_glofas_cell_polygon_and_file_finders(tmp_path: Path) -> None:
    """Verify GloFAS grid cell GeoJSON polygon (111.2 km/deg) and finders."""
    feat = glofas_cell_polygon(40.12, -105.23)
    assert feat['type'] == 'Feature'
    assert feat['geometry']['type'] == 'Polygon'
    ring = feat['geometry']['coordinates'][0]
    assert len(ring) == 5
    assert ring[0] == ring[-1]
    cell_lat = feat['properties']['cell_center_lat']
    expected_area = round(
        (0.05 * 111.2) * (0.05 * 111.2 * math.cos(math.radians(cell_lat))), 1
    )
    assert feat['properties']['area_km2'] == expected_area

    shp_dir = tmp_path / 'a'
    shp = shp_dir / 'HydroRIVERS_v10_shp' / 'HydroRIVERS_v10.shp'
    shp.parent.mkdir(parents=True)
    shp.write_bytes(b'')
    assert find_hydrorivers_shp([shp_dir]) == shp

    # Also discovers `hydrorivers/HydroRIVERS_v10.shp` layout
    hr_dir = tmp_path / 'b'
    hr_shp = hr_dir / 'hydrorivers' / 'HydroRIVERS_v10.shp'
    hr_shp.parent.mkdir(parents=True)
    hr_shp.write_bytes(b'')
    assert find_hydrorivers_shp([hr_dir]) == hr_shp

    lut = shp_dir / 'hydrorivers_floodhub_v1.npz'
    lut.write_bytes(b'')
    assert find_floodhub_lut([shp_dir]) == lut


@pytest.mark.unit
def test_glofas_builder_invalid_ldd_and_coord_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GloFAS builder handles nodata LDD codes and validates grids."""
    monkeypatch.setattr(mp, 'GLOFAS_NLAT', 4)
    monkeypatch.setattr(mp, 'GLOFAS_NLON', 6)

    # Row 1 drains east (code 6) into pit (code 5); row 2 has PCRaster nodata
    # 255 and -9999 which must not raise IndexError.
    up = np.zeros((4, 6), dtype=np.float32)
    up[1, 1] = 30_000.0
    up[1, 2] = 40_000.0
    up[1, 3] = 50_000.0
    up[2, 1] = 30_000.0
    up[2, 2] = 30_000.0
    ldd = np.zeros((4, 6), dtype=np.float32)
    ldd[1, 1] = 6.0
    ldd[1, 2] = 6.0
    ldd[1, 3] = 5.0
    ldd[2, 1] = 255.0
    ldd[2, 2] = -9999.0

    gl_dir = tmp_path / 'glofas_v4'
    _write_glofas_rasters(gl_dir, up, ldd)

    lock_acquires = 0
    real_open = xr.open_dataset

    def _checked_open(*args: object, **kwargs: object) -> xr.Dataset:
        nonlocal lock_acquires
        assert mp.NETCDF_LOCK.locked()
        lock_acquires += 1
        return real_open(*args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(mp.xr, 'open_dataset', side_effect=_checked_open):
        net = build_glofas_pyramid(gl_dir)

    assert lock_acquires == 2
    assert len(net['levels']) == len(GLOFAS_LOD)
    assert len(net['cell_lin']) == 5
    # Coarsest level has the 3-cell chain from row 1.
    assert len(net['levels'][0]['offsets']) - 1 == 1

    # Mismatched LDD shape raises ValueError.
    bad_dir = tmp_path / 'bad_ldd'
    _write_glofas_rasters(bad_dir, up, ldd)
    xr.Dataset({'Band1': (('lat', 'lon'), np.zeros((2, 2)))}).to_netcdf(
        bad_dir / 'ldd_repaired.nc'
    )
    with pytest.raises(ValueError, match='LDD grid'):
        build_glofas_pyramid(bad_dir)

    # Non-monotonic latitude raises ValueError.
    bad_lat_dir = tmp_path / 'bad_lat'
    bad_lat = np.array([89.975, 89.975, 89.925, 89.875])
    _write_glofas_rasters(bad_lat_dir, up, ldd, lat=bad_lat)
    with pytest.raises(ValueError, match='strictly decreasing'):
        build_glofas_pyramid(bad_lat_dir)

    # Shifted / [0, 360) longitude origin raises ValueError.
    bad_lon_dir = tmp_path / 'bad_lon'
    bad_lon = 0.025 + np.arange(6, dtype=np.float64) * mp.GLOFAS_RES_DEG
    _write_glofas_rasters(bad_lon_dir, up, ldd, lon=bad_lon)
    with pytest.raises(ValueError, match='first longitude'):
        build_glofas_pyramid(bad_lon_dir)


@pytest.mark.unit
def test_pack_level_filters_single_vertex_chains() -> None:
    """Verify `_pack_level` drops <2-vertex chains cleanly before shapely."""
    xy = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float64)
    line_of_vertex = np.array([0, 1, 1], dtype=np.int64)
    packed = mp._pack_level(  # noqa: SLF001
        xy,
        line_of_vertex,
        2,
        np.array([100.0, 200.0], dtype=np.float32),
        np.array([150.0, 300.0], dtype=np.float32),
        0.0,
        river_id=np.array([11, 22], dtype=np.int32),
    )
    assert len(packed['offsets']) - 1 == 1
    np.testing.assert_array_equal(packed['river_id'], np.array([22]))
    np.testing.assert_array_equal(packed['amax'], np.array([300.0]))


@pytest.mark.unit
def test_build_geoglows_pyramid_unsorted_empty_multilinestring_antimeridian(
    tmp_path: Path,
) -> None:
    """Verify GEOGLOWS builder sorts attrs, cuts antimeridian, drops empties."""
    gg_dir = tmp_path / 'geoglows_v2'
    gg_dir.mkdir(parents=True)

    # Unsorted LINKNOs, reversed reach, MultiLineString, empty geom, and
    # antimeridian pair (179.5 -> -179.5) that must be cut across the seam.
    gdf = gpd.GeoDataFrame(
        [
            {
                'LINKNO': 760000003,
                'geometry': LineString([(-179.9, 10.0), (-179.0, 10.0)]),
            },
            {
                'LINKNO': 760000001,
                # Stored backwards relative to downstream reach 760000003!
                'geometry': LineString([(179.9, 10.0), (179.0, 10.0)]),
            },
            {
                'LINKNO': 760000002,
                'geometry': MultiLineString(
                    [[(10.0, 20.0), (10.5, 20.0)], [(10.5, 20.0), (11.0, 20.0)]]
                ),
            },
            {
                'LINKNO': 760000004,
                'geometry': LineString(),
            },
        ],
        geometry='geometry',
        crs='EPSG:4326',
    )
    pyogrio.write_dataframe(gdf, gg_dir / 'global_streams_simplified.gpkg')
    np.savez(
        gg_dir / 'geoglows_attrs_v1.npz',
        linkno=np.array([760000004, 760000002, 760000001, 760000003]),
        area_km2=np.array([50_000.0, 40_000.0, 30_000.0, 35_000.0]),
        ds_linkno=np.array([0, 0, 760000003, 0]),
    )

    net = build_geoglows_pyramid(gg_dir)
    # Empty geometry (760000004) dropped; 3 valid reaches remain.
    assert set(net['reach_linkno'].tolist()) == {
        760000001,
        760000002,
        760000003,
    }
    # Antimeridian cut prevents 760000001 + 760000003 from merging into 1 line.
    lvl0 = net['levels'][0]
    assert len(lvl0['offsets']) - 1 == 3
    spans = lvl0['bbox'][:, 2] - lvl0['bbox'][:, 0]
    assert np.all(spans < 5.0)
    # Reach 760000001 was flipped so lon0=179.0 -> lon1=179.9 via wrapped _gap!
    idx_1 = int(np.flatnonzero(net['reach_linkno'] == 760000001)[0])
    assert net['reach_lon0'][idx_1] == pytest.approx(179.0, abs=1e-3)
    assert net['reach_lon1'][idx_1] == pytest.approx(179.9, abs=1e-3)

    # Empty filter result (all areas below minimum) succeeds without IndexError.
    np.savez(
        gg_dir / 'geoglows_attrs_v1.npz',
        linkno=np.array([760000001]),
        area_km2=np.array([5.0]),
        ds_linkno=np.array([0]),
    )
    empty_net = build_geoglows_pyramid(gg_dir)
    assert len(empty_net['reach_linkno']) == 0
    assert all(len(lvl['offsets']) == 1 for lvl in empty_net['levels'])

    # Corrupt / non-NPZ attributes file raises ValueError.
    (gg_dir / 'geoglows_attrs_v1.npz').write_bytes(b'corrupt-not-zip')
    with pytest.raises(ValueError, match='Corrupt or invalid GEOGLOWS'):
        build_geoglows_pyramid(gg_dir)


@pytest.mark.unit
def test_build_floodhub_pyramid_missing_lut_unsorted_and_two_vertex_midpoint(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify missing LUT defaults has_forecast=False, sorts LUT, 2-v mid."""
    shp = tmp_path / 'hydrorivers' / 'HydroRIVERS_v10.shp'
    _write_hydrorivers_shp(
        shp,
        [
            {
                'HYRIV_ID': 200,
                'NEXT_DOWN': 0,
                'UPLAND_SKM': 30_000.0,
                'ORD_STRA': 8,
                'HYBAS_L12': 1002,
                'geometry': LineString([(10.0, 20.0), (12.0, 22.0)]),
            },
            {
                'HYRIV_ID': 100,
                'NEXT_DOWN': 200,
                'UPLAND_SKM': 28_000.0,
                'ORD_STRA': 7,
                'HYBAS_L12': 1001,
                'geometry': LineString([(8.0, 18.0), (10.0, 20.0)]),
            },
            {
                'HYRIV_ID': 300,
                'NEXT_DOWN': 0,
                'UPLAND_SKM': 35_000.0,
                'ORD_STRA': 8,
                'HYBAS_L12': 1003,
                'geometry': LineString(),
            },
        ],
    )

    # Missing LUT -> has_forecast=False + warning!
    caplog.set_level(logging.WARNING, logger=mp.logger.name)
    net_no_lut = build_floodhub_pyramid(shp, lut_path=None)
    assert any('LUT missing' in rec.message for rec in caplog.records)
    assert len(net_no_lut['reach_hyriv_id']) == 0
    assert not np.any(net_no_lut['levels'][0]['has_forecast'])

    # Empty LUT (0 rows) must short-circuit without IndexError.
    empty_lut = tmp_path / 'empty_lut.npz'
    np.savez(
        empty_lut,
        hyriv_id=np.zeros(0, dtype=np.int32),
        has_forecast=np.zeros(0, dtype=np.bool_),
        hybas_l12=np.zeros(0, dtype=np.int64),
    )
    net_empty_lut = build_floodhub_pyramid(shp, lut_path=empty_lut)
    assert len(net_empty_lut['reach_hyriv_id']) == 0
    assert not np.any(net_empty_lut['levels'][0]['has_forecast'])

    # Unsorted LUT -> matches 200 (True) and 100 (False), 2-vertex midpoint!
    lut_path = tmp_path / 'hydrorivers_floodhub_v1.npz'
    np.savez(
        lut_path,
        hyriv_id=np.array([200, 100], dtype=np.int32),
        has_forecast=np.array([True, False], dtype=np.bool_),
        hybas_l12=np.array([5002, 5001], dtype=np.int64),
    )
    net_with_lut = build_floodhub_pyramid(shp, lut_path=lut_path)
    np.testing.assert_array_equal(net_with_lut['reach_hyriv_id'], [200])
    np.testing.assert_array_equal(net_with_lut['reach_hybas_l12'], [5002])
    # Exact 2-vertex midpoint of (10, 20) -> (12, 22) is (11, 21)!
    assert net_with_lut['reach_lon'][0] == pytest.approx(11.0, abs=1e-4)
    assert net_with_lut['reach_lat'][0] == pytest.approx(21.0, abs=1e-4)


@pytest.mark.unit
def test_extract_level_features_cap_indices_and_antimeridian() -> None:
    """Verify OOM max_features cap, explicit indices, and antimeridian query."""
    lvl = _make_valid_level(12)
    capped = extract_level_features(
        lvl, -180.0, -90.0, 180.0, 90.0, max_features=5
    )
    assert len(capped) == 5
    assert extract_level_features(lvl, -180, -90, 180, 90, max_features=0) == []

    for bad_cap in (-1, True):
        with pytest.raises(ValueError, match='max_features'):
            extract_level_features(
                lvl, -180.0, -90.0, 180.0, 90.0, max_features=bad_cap
            )

    # Explicit indices + FloodHub fields + extra_properties
    fh_lvl = {
        **_make_valid_level(2),
        'river_id': np.array([101, 202], dtype=np.int32),
        'has_forecast': np.array([1, 0], dtype=np.uint8),
        'hybas_l12': np.array([9001, 9002], dtype=np.int64),
        'stream_order': np.array([7, 5], dtype=np.int8),
    }
    picked = extract_level_features(
        fh_lvl,
        0.0,
        0.0,
        0.0,
        0.0,
        hybas_to_sev={9001: 3},
        indices=np.array([0], dtype=np.int64),
        extra_properties={'promoted_flood': True},
    )
    assert len(picked) == 1
    props = picked[0]['properties']
    assert props['river_id'] == 'HYRIV_101'
    assert props['gauge_id'] == 'hybas_9001'
    assert props['stream_order'] == 7
    assert props['severity_rank'] == 3
    assert props['promoted_flood'] is True

    # Antimeridian split query picks reaches on both +175 and -175
    am_lvl = {
        'coords': np.array(
            [
                [175.0, 0.0],
                [176.0, 0.0],
                [-176.0, 0.0],
                [-175.0, 0.0],
                [0.0, 0.0],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        'offsets': np.array([0, 2, 4, 6], dtype=np.int64),
        'bbox': np.array(
            [
                [175.0, 0.0, 176.0, 0.0],
                [-176.0, 0.0, -175.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        'amin': np.array([100.0, 100.0, 100.0], dtype=np.float32),
        'amax': np.array([500.0, 500.0, 500.0], dtype=np.float32),
    }
    am_feats = extract_level_features(am_lvl, 170.0, -5.0, -170.0, 5.0)
    assert len(am_feats) == 2


@pytest.mark.unit
def test_extract_prediction_points_validation_and_capping() -> None:
    """Verify negative max_points rejection, zero cap, and area capping."""
    fh_net = {
        'reach_lat': np.array([10.0, 10.1, 10.2], dtype=np.float32),
        'reach_lon': np.array([20.0, 20.1, 20.2], dtype=np.float32),
        'reach_hybas_l12': np.array([1, 1, 2], dtype=np.int64),
        'reach_hyriv_id': np.array([10, 11, 12], dtype=np.int32),
        'reach_area': np.array([100.0, 500.0, 900.0], dtype=np.float32),
    }
    for bad in (-1, True):
        with pytest.raises(ValueError, match='max_points'):
            extract_prediction_points(
                'floodhub', fh_net, 0, 0, 30, 30, max_points=bad
            )
    with pytest.raises(ValueError, match='Unknown MaaS model'):
        extract_prediction_points('cama_flood', fh_net, 0, 0, 30, 30)
    assert (
        extract_prediction_points(
            'floodhub', fh_net, 0, 0, 30, 30, max_points=0
        )
        == []
    )
    pts = extract_prediction_points(
        'floodhub', fh_net, 0, 0, 30, 30, max_points=1
    )
    assert len(pts) == 1
    assert pts[0]['gauge_id'] == 'hybas_2'
    assert pts[0]['upstream_area_km2'] == 900.0

    # GEOGLOWS antimeridian prediction points
    gg_net = {
        'reach_lat': np.array([0.0, 0.0, 0.0], dtype=np.float32),
        'reach_lon': np.array([-175.0, 0.0, 175.0], dtype=np.float32),
        'reach_linkno': np.array([760000001, 760000002, 760000003]),
        'reach_area': np.array([500.0, 1000.0, 800.0], dtype=np.float32),
    }
    gg_pts = extract_prediction_points(
        'geoglows', gg_net, 170.0, -5.0, -170.0, 5.0
    )
    assert {p['river_id'] for p in gg_pts} == {760000001, 760000003}

    # GloFAS prediction points
    row = round((90.0 - 40.025) / 0.05 - 0.5)
    col = round((-105.025 + 180.0) / 0.05 - 0.5)
    gl_net = {
        'cell_lin': np.array([row * 7200 + col], dtype=np.int64),
        'cell_area': np.array([2500.0], dtype=np.float32),
    }
    gl_pts = extract_prediction_points(
        'glofas', gl_net, -106.0, 39.0, -104.0, 41.0, min_area_km2=100.0
    )
    assert len(gl_pts) == 1
    assert gl_pts[0]['upstream_area_km2'] == 2500.0


@pytest.mark.unit
def test_resolve_cross_network_click_validation_and_anchors() -> None:
    """Verify validation, lon wrapping, area guards, and FloodHub anchors."""

    def _noop(*_args: object, **_kwargs: object) -> None:
        return None

    # Invalid lat/lon/bool/NaN/Inf -> None
    for bad_lat, bad_lon in (
        (float('nan'), 0.0),
        (0.0, float('inf')),
        (True, 0.0),
        (95.0, 0.0),
    ):
        assert (
            resolve_cross_network_click(
                bad_lat, bad_lon, 500.0, _noop, _noop, network='geoglows'
            )
            is None
        )

    # GEOGLOWS anchor with unwrapped lon + mixed-case network name
    resolved = resolve_cross_network_click(
        lat=40.0,
        lon=255.0,  # wraps to -105.0
        upstream_area_km2=500.0,
        snap_glofas_fn=lambda lat, lon, area, **_kw: {
            'lat': lat,
            'lon': lon,
            'upstream_area_km2': area,
        },
        snap_geoglows_fn=_noop,
        snap_floodhub_fn=lambda lat, lon, area, **_kw: {
            'gauge_id': 'hybas_1',
            'lat': lat,
            'lon': lon,
            'upstream_area_km2': area,
        },
        network='  GEOGLOWS ',
        river_id=760069805,
    )
    assert resolved is not None
    assert resolved['network'] == 'geoglows'
    assert resolved['geoglows']['lon'] == -105.0
    assert resolved['geoglows']['river_id'] == 760069805
    assert resolved['glofas']['upstream_area_km2'] == 500.0
    assert resolved['floodhub']['gauge_id'] == 'hybas_1'

    # FloodHub anchor strips gauge_id and includes both reach_id and river_id
    fh_res = resolve_cross_network_click(
        lat=10.0,
        lon=20.0,
        upstream_area_km2=800.0,
        snap_glofas_fn=_noop,
        snap_geoglows_fn=_noop,
        network=' FloodHub ',
        river_id='HYRIV_42',
        gauge_id='  hybas_99  ',
    )
    assert fh_res is not None
    assert fh_res['floodhub']['gauge_id'] == 'hybas_99'
    assert fh_res['floodhub']['reach_id'] == 'HYRIV_42'
    assert fh_res['floodhub']['river_id'] == 'HYRIV_42'

    # When snapped_fh refines target_area_km2, broad area_range is dropped.
    seen_ranges: list[object] = []

    def _rec_gl(
        _lat: float, _lon: float, area: float, **kw: object
    ) -> dict[str, Any]:
        seen_ranges.append(kw.get('area_range'))
        return {'upstream_area_km2': area}

    fh_refined = resolve_cross_network_click(
        lat=10.0,
        lon=20.0,
        upstream_area_km2=1000.0,
        area_min_km2=200.0,
        snap_glofas_fn=_rec_gl,
        snap_geoglows_fn=_rec_gl,
        snap_floodhub_fn=lambda *_a, **_kw: {
            'gauge_id': 'hybas_7',
            'upstream_area_km2': 650.0,
        },
        network='floodhub',
    )
    assert fh_refined is not None
    assert fh_refined['target_area_km2'] == 650.0
    assert seen_ranges == [None, None]

    # Guard: None upstream_area_km2 from snapper must not clobber target_area.
    fh_none_area = resolve_cross_network_click(
        lat=10.0,
        lon=20.0,
        upstream_area_km2=1000.0,
        area_min_km2=200.0,
        snap_glofas_fn=_noop,
        snap_geoglows_fn=_noop,
        snap_floodhub_fn=lambda *_a, **_kw: {
            'gauge_id': 'hybas_7',
            'upstream_area_km2': None,
        },
        network='floodhub',
    )
    assert fh_none_area is not None
    assert fh_none_area['target_area_km2'] == 1000.0


@pytest.mark.unit
def test_build_all_pyramids_layout_and_model_validation(tmp_path: Path) -> None:
    """Verify build_all_pyramids validates models and uses floodhub/ subdir."""
    src = tmp_path / 'river_networks'
    shp = src / 'hydrorivers' / 'HydroRIVERS_v10.shp'
    _write_hydrorivers_shp(
        shp,
        [
            {
                'HYRIV_ID': 10,
                'NEXT_DOWN': 0,
                'UPLAND_SKM': 30_000.0,
                'ORD_STRA': 8,
                'HYBAS_L12': 1001,
                'geometry': LineString([(0.0, 0.0), (1.0, 1.0)]),
            }
        ],
    )
    with pytest.raises(ValueError, match='Unknown model'):
        build_all_pyramids(src, models=['cama_flood'])

    counts = build_all_pyramids(src, output_dir=None, models=['floodhub'])
    assert 'floodhub' in counts
    assert (src / 'floodhub' / 'floodhub_network_v1.npz').is_file()
    assert not (src / 'glofas_v4' / 'floodhub_network_v1.npz').exists()


@pytest.mark.unit
def test_builders_and_finders_reject_symlinks(tmp_path: Path) -> None:
    """Verify symlinked rasters, GPKGs, shapefiles, and LUTs are rejected."""
    real_dir = tmp_path / 'real'
    real_dir.mkdir()
    real_file = real_dir / 'dummy.bin'
    real_file.write_bytes(b'x')

    # Symlinked FloodHub LUT and HydroRIVERS shapefile
    fh_dir = tmp_path / 'fh'
    fh_dir.mkdir()
    link_shp = fh_dir / 'HydroRIVERS_v10.shp'
    link_lut = fh_dir / 'hydrorivers_floodhub_v1.npz'
    make_symlink(link_shp, real_file)
    make_symlink(link_lut, real_file)
    with pytest.raises(ValueError, match='symlink'):
        find_hydrorivers_shp([fh_dir])
    with pytest.raises(ValueError, match='symlink'):
        find_floodhub_lut([fh_dir])
    with pytest.raises(ValueError, match='symlink'):
        load_floodhub_lut_arrays(link_lut)
    with pytest.raises(ValueError, match='symlink'):
        build_floodhub_pyramid(link_shp)

    # Symlinked GloFAS rasters
    gl_dir = tmp_path / 'gl'
    gl_dir.mkdir()
    make_symlink(gl_dir / 'upArea_repaired.nc', real_file)
    (gl_dir / 'ldd_repaired.nc').write_bytes(b'x')
    with pytest.raises(ValueError, match='symlink'):
        build_glofas_pyramid(gl_dir)

    # Symlinked GEOGLOWS GeoPackage
    gg_dir = tmp_path / 'gg'
    gg_dir.mkdir()
    make_symlink(gg_dir / 'global_streams_simplified.gpkg', real_file)
    (gg_dir / 'geoglows_attrs_v1.npz').write_bytes(b'x')
    with pytest.raises(ValueError, match='symlink'):
        build_geoglows_pyramid(gg_dir)
