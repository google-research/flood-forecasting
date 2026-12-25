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

"""Unit tests for frontend MaaS river-network pyramids and UI constants."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from frontend.maas_pyramids import (
    EXCEEDANCE_CLASSES,
    FH_SEVERITY_LABELS,
    FH_SEVERITY_TO_RISK,
    GLOFAS_LOD,
    MAAS_MODEL_NAMES,
    NETWORK_LABELS,
    RISK_RANK,
    find_floodhub_lut,
    find_hydrorivers_shp,
    glofas_cell_polygon,
    load_network_pyramid,
    lod_for_zoom,
    pyramid_signature,
    resolve_cross_network_click,
    save_network_pyramid,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.unit
def test_ui_constants_cover_all_providers() -> None:
    """Verify MaaS display labels, severity mappings, and palette tables."""
    assert set(MAAS_MODEL_NAMES) == {'floodhub', 'glofas', 'geoglows'}
    assert set(NETWORK_LABELS) == {'floodhub', 'glofas', 'geoglows'}
    assert set(FH_SEVERITY_LABELS) == set(FH_SEVERITY_TO_RISK)
    assert len(EXCEEDANCE_CLASSES) == 5
    assert RISK_RANK['EXTREME'] > RISK_RANK['NORMAL'] > RISK_RANK['UNKNOWN']


@pytest.mark.unit
def test_pyramid_save_load_roundtrip_and_signature_check(
    tmp_path: Path,
) -> None:
    """Verify pyramid persistence validates signatures and preserves arrays."""
    sig = pyramid_signature(GLOFAS_LOD)
    assert lod_for_zoom(GLOFAS_LOD, 3)[0] == 3
    assert lod_for_zoom(GLOFAS_LOD, 15)[0] == 99

    out = tmp_path / 'glofas_network_v1.npz'
    levels = [
        {
            'coords': np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
            'offsets': np.array([0, 2], dtype=np.int32),
        }
    ]
    save_network_pyramid(
        out,
        levels,
        sig,
        cell_lin=np.array([42], dtype=np.int64),
    )
    loaded = load_network_pyramid(out, sig)
    assert loaded is not None
    assert len(loaded['levels']) == 1
    np.testing.assert_array_equal(loaded['cell_lin'], np.array([42]))
    assert load_network_pyramid(out, 'wrong-sig') is None


@pytest.mark.unit
def test_glofas_cell_polygon_and_file_finders(tmp_path: Path) -> None:
    """Verify GloFAS grid cell GeoJSON polygon and HydroRIVERS/LUT discovery."""
    feat = glofas_cell_polygon(40.12, -105.23)
    assert feat['type'] == 'Feature'
    assert feat['geometry']['type'] == 'Polygon'
    ring = feat['geometry']['coordinates'][0]
    assert len(ring) == 5
    assert ring[0] == ring[-1]

    shp = tmp_path / 'HydroRIVERS_v10_shp' / 'HydroRIVERS_v10.shp'
    shp.parent.mkdir(parents=True)
    shp.write_bytes(b'')
    lut = tmp_path / 'hydrorivers_floodhub_v1.npz'
    lut.write_bytes(b'')
    assert find_hydrorivers_shp([tmp_path]) == shp
    assert find_floodhub_lut([tmp_path]) == lut


@pytest.mark.unit
def test_resolve_cross_network_click_geoglows_anchor() -> None:
    """Verify click resolution delegates to each provider snapper."""
    resolved = resolve_cross_network_click(
        lat=40.0,
        lon=-105.0,
        upstream_area_km2=500.0,
        snap_glofas_fn=lambda lat, lon, area, **_kw: {
            'lat': lat,
            'lon': lon,
            'upstream_area_km2': area,
        },
        snap_geoglows_fn=lambda *_args, **_kw: None,
        snap_floodhub_fn=lambda lat, lon, area, **_kw: {
            'gauge_id': 'hybas_1',
            'lat': lat,
            'lon': lon,
            'upstream_area_km2': area,
        },
        network='geoglows',
        river_id=760069805,
    )
    assert resolved is not None
    assert resolved['geoglows']['river_id'] == 760069805
    assert resolved['glofas']['upstream_area_km2'] == 500.0
    assert resolved['floodhub']['gauge_id'] == 'hybas_1'
