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

"""Hermetic unit tests for the frontend river network indexer."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from shapely.geometry import LineString

import frontend.config as _frontend_config
import frontend.river_indexer as _river_indexer
from frontend.river_indexer import (
    HydroRiverNetwork,
    get_river_indexer,
    reset_river_indexer_caches,
)
from openhydronet.multimet.catchment_delineation.hydrography import Reach


def _make_feature(
    reach_id: str,
    coords: list[list[float]],
    *,
    stream_order: int | None = 7,
    river_class: int | None = None,
) -> dict[str, Any]:
    """Construct a synthetic GeoJSON LineString river feature."""
    props: dict[str, Any] = {'reach_id': reach_id, 'dataset': 'hydroatlas'}
    if stream_order is not None:
        props['stream_order'] = stream_order
    if river_class is not None:
        props['river_class'] = river_class
    return {
        'type': 'Feature',
        'geometry': {'type': 'LineString', 'coordinates': coords},
        'properties': props,
    }


def _write_fc(path: Path, features: list[dict[str, Any]]) -> None:
    """Write a GeoJSON FeatureCollection to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({'type': 'FeatureCollection', 'features': features}),
        encoding='utf-8',
    )


@pytest.mark.unit
class RiverIndexerTest(unittest.TestCase):
    """Tests covering validation, antimeridian, filtering, caps, and threads."""

    def setUp(self) -> None:
        """Reset indexer caches before each test."""
        super().setUp()
        reset_river_indexer_caches()

    def tearDown(self) -> None:
        """Reset indexer caches after each test."""
        reset_river_indexer_caches()
        super().tearDown()

    def _enter_isolated_dirs(self, stack: ExitStack) -> Path:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(
            mock.patch.object(_frontend_config, 'RIVER_NETWORKS_DIR', root)
        )
        stack.enter_context(
            mock.patch.object(_frontend_config, 'CACHE_DIR', root / 'cache')
        )
        stack.enter_context(
            mock.patch.object(
                _river_indexer, 'get_river_network', return_value=None
            )
        )
        return root

    def test_bbox_zoom_and_span_validation(self) -> None:
        """Verify NaN, Inf, inverted lat, invalid zoom, and DoS spans raise."""
        for bad_ds in ('unknown_dataset', '', '   '):
            with pytest.raises(ValueError, match='Unknown dataset'):
                HydroRiverNetwork(bad_ds)
            with pytest.raises(ValueError, match='Unknown dataset'):
                get_river_indexer(bad_ds)

        net = HydroRiverNetwork('hydroatlas')

        for bad_bbox in (
            (float('nan'), 0.0, 10.0, 10.0),
            (0.0, float('inf'), 10.0, 10.0),
            (0.0, 0.0, float('-inf'), 10.0),
            (0.0, 20.0, 10.0, 10.0),
            (0.0, -91.0, 10.0, 10.0),
            (0.0, 0.0, 10.0, 91.0),
            (True, 0.0, 10.0, 10.0),
            (np.bool_(1), 0.0, 10.0, 10.0),
            (200.0, 0.0, 100.0, 10.0),
        ):
            with pytest.raises(
                ValueError, match=r'Bounding box|latitude|longitude'
            ):
                net.get_rivers_in_bbox(*bad_bbox, zoom=4)

        for bad_zoom in (-1, 23, True, False):
            with pytest.raises(ValueError, match='zoom'):
                net.get_rivers_in_bbox(
                    -10.0,
                    -10.0,
                    10.0,
                    10.0,
                    zoom=bad_zoom,  # type: ignore[arg-type]
                )

        for bad_order in (True, False, 0, -1):
            with pytest.raises(ValueError, match='min_stream_order'):
                net.get_rivers_in_bbox(
                    -10.0,
                    -10.0,
                    10.0,
                    10.0,
                    zoom=4,
                    min_stream_order=bad_order,
                )

        # High-zoom global query must be blocked before full-res shapefile scan.
        with pytest.raises(ValueError, match='exceeds maximum'):
            net.get_rivers_in_bbox(-180.0, -85.0, 180.0, 85.0, zoom=14)

        # Low-zoom + low min_stream_order global query must also be blocked.
        with mock.patch.object(
            _river_indexer, 'get_river_network'
        ) as mock_get_net:
            with pytest.raises(ValueError, match='exceeds maximum'):
                net.get_rivers_in_bbox(
                    -180.0, -85.0, 180.0, 85.0, zoom=5, min_stream_order=1
                )
            mock_get_net.assert_not_called()

    def test_antimeridian_and_unwrapped_leaflet_bboxes(self) -> None:
        """Verify antimeridian and unwrapped longitudes return both sides."""
        with ExitStack() as stack:
            root = self._enter_isolated_dirs(stack)
            feats = [
                _make_feature(
                    'EAST', [[174.0, 0.0], [176.0, 2.0]], stream_order=8
                ),
                _make_feature(
                    'WEST', [[-176.0, 0.0], [-174.0, 2.0]], stream_order=8
                ),
                _make_feature(
                    'PRIME', [[0.0, 0.0], [2.0, 2.0]], stream_order=8
                ),
            ]
            _write_fc(
                root / 'global_pyramids' / 'global_rivers_fast_z4.geojson',
                feats,
            )

            net = HydroRiverNetwork('hydroatlas')
            for bbox in (
                (170.0, -10.0, -170.0, 10.0),  # explicit antimeridian
                (170.0, -10.0, 190.0, 10.0),  # Leaflet unwrapped east
                (-190.0, -10.0, -170.0, 10.0),  # Leaflet unwrapped west
            ):
                fc = net.get_rivers_in_bbox(*bbox, zoom=4)
                ids = {f['properties']['reach_id'] for f in fc['features']}
                assert ids == {'EAST', 'WEST'}

            # Full >360 span returns all features.
            fc_global = net.get_rivers_in_bbox(
                -200.0, -10.0, 200.0, 10.0, zoom=4
            )
            assert {
                f['properties']['reach_id'] for f in fc_global['features']
            } == {
                'EAST',
                'WEST',
                'PRIME',
            }

            # Verify full RiverNetwork path splits bbox and deduplicates IDs.
            crossing_reach = Reach(
                reach_id=99,
                dataset='hydroatlas',
                stream_order=6,
                upstream_area_km2=500.0,
                next_down=0,
                length_km=12.0,
                geometry=LineString([(179.0, 0.0), (-179.0, 0.0)]),
                extra={'river_class': 2, 'hydrobasins_unit': 1},
            )
            fake_net = mock.Mock()
            fake_net.query_reaches.return_value = [crossing_reach]
            with mock.patch.object(
                _river_indexer, 'get_river_network', return_value=fake_net
            ):
                fc_full = net.get_rivers_in_bbox(
                    170.0, -5.0, -170.0, 5.0, zoom=7
                )
            assert fake_net.query_reaches.call_count == 2
            assert len(fc_full['features']) == 1

    def test_order_filter_returns_empty_and_ignores_inverted_river_class(
        self,
    ) -> None:
        """Verify empty filter returns ``[]`` and ignores inverted ORD_CLAS."""
        with ExitStack() as stack:
            root = self._enter_isolated_dirs(stack)
            feats = [
                _make_feature(
                    'LOW_ORD', [[0.0, 0.0], [1.0, 1.0]], stream_order=5
                ),
                # Missing stream_order, high river_class (9 = tiny tributary).
                _make_feature(
                    'TINY_CREEK',
                    [[0.0, 0.0], [1.0, 1.0]],
                    stream_order=None,
                    river_class=9,
                ),
            ]
            _write_fc(
                root / 'global_pyramids' / 'global_rivers_fast_z2.geojson',
                feats,
            )
            _write_fc(
                root / 'global_pyramids' / 'global_rivers_fast_z4.geojson',
                feats,
            )

            net = HydroRiverNetwork('hydroatlas')
            # Threshold 9 matches neither feature: must return [], not all!
            fc_z2 = net.get_rivers_in_bbox(
                -10.0, -10.0, 10.0, 10.0, zoom=2, min_stream_order=9
            )
            assert fc_z2['features'] == []
            assert fc_z2['properties']['feature_count'] == 0

            # z4 spatial index must not promote river_class=9 to stream_order=9.
            fc_z4 = net.get_rivers_in_bbox(-10.0, -10.0, 10.0, 10.0, zoom=4)
            assert fc_z4['features'] == []

    def test_max_river_features_cap_and_truncation_metadata(self) -> None:
        """Verify ``MAX_RIVER_FEATURES`` caps serialization and flags output."""
        with ExitStack() as stack:
            root = self._enter_isolated_dirs(stack)
            feats = [
                _make_feature(
                    f'R_{i}',
                    [[float(i), 0.0], [float(i) + 0.5, 1.0]],
                    stream_order=9,
                )
                for i in range(12)
            ]
            _write_fc(
                root / 'global_pyramids' / 'global_rivers_fast_z2.geojson',
                feats,
            )
            stack.enter_context(
                mock.patch.object(_river_indexer, 'MAX_RIVER_FEATURES', 5)
            )

            fc = HydroRiverNetwork('hydroatlas').get_rivers_in_bbox(
                -180.0, -85.0, 180.0, 85.0, zoom=2
            )
            assert len(fc['features']) == 5
            assert fc['properties']['feature_count'] == 5
            assert fc['properties']['truncated'] is True
            assert fc['properties']['max_features'] == 5

            # Full RiverNetwork path must slice before reach_to_ui_feature().
            reaches = [
                Reach(
                    reach_id=i,
                    dataset='hydroatlas',
                    stream_order=5,
                    upstream_area_km2=100.0,
                    next_down=0,
                    length_km=5.0,
                    geometry=LineString([(0.0, 0.0), (0.5, 0.5)]),
                    extra={'river_class': 2, 'hydrobasins_unit': i},
                )
                for i in range(12)
            ]
            fake_net = mock.Mock()
            fake_net.query_reaches.return_value = reaches
            with (
                mock.patch.object(
                    _river_indexer, 'get_river_network', return_value=fake_net
                ),
                mock.patch.object(
                    _river_indexer,
                    'reach_to_ui_feature',
                    wraps=_river_indexer.reach_to_ui_feature,
                ) as spy_format,
            ):
                fc_net = HydroRiverNetwork('hydroatlas').get_rivers_in_bbox(
                    -1.0, -1.0, 1.0, 1.0, zoom=8
                )
            assert len(fc_net['features']) == 5
            assert fc_net['properties']['truncated'] is True
            assert spy_format.call_count == 6

    def test_corrupt_geojson_is_isolated(self) -> None:
        """Verify corrupt JSON and invalid GeoJSON schemas fail gracefully."""
        with ExitStack() as stack:
            root = self._enter_isolated_dirs(stack)
            z2_path = root / 'global_pyramids' / 'global_rivers_fast_z2.geojson'
            z2_path.parent.mkdir(parents=True, exist_ok=True)

            for bad_payload in (
                '{not valid json',
                json.dumps({'type': 'Feature', 'features': []}),
                json.dumps({'type': 'FeatureCollection', 'features': 'bad'}),
                '{"type": "FeatureCollection", "features": [{"x": NaN}]}',
                '{"type": "FeatureCollection", "features": [{"x": Infinity}]}',
            ):
                reset_river_indexer_caches()
                z2_path.write_text(bad_payload, encoding='utf-8')
                fc = HydroRiverNetwork('hydroatlas').get_rivers_in_bbox(
                    -10.0, -10.0, 10.0, 10.0, zoom=2
                )
                assert fc['type'] == 'FeatureCollection'
                assert fc['features'] == []
                assert fc['properties']['dataset'] == 'hydroatlas'

    def test_null_properties_and_corrupt_pyramid_features_do_not_crash(
        self,
    ) -> None:
        """Verify RFC 7946 null properties and bad coords/orders are safe."""
        with ExitStack() as stack:
            root = self._enter_isolated_dirs(stack)
            feats: list[dict[str, Any]] = [
                # Valid RFC 7946 feature with null properties.
                {
                    'type': 'Feature',
                    'geometry': {
                        'type': 'LineString',
                        'coordinates': [[0.0, 0.0], [1.0, 1.0]],
                    },
                    'properties': None,
                },
                # Corrupt non-list coordinates on LineString & MultiLineString.
                {
                    'type': 'Feature',
                    'geometry': {'type': 'LineString', 'coordinates': 123},
                    'properties': {'reach_id': 'BAD_LS', 'stream_order': 8},
                },
                {
                    'type': 'Feature',
                    'geometry': {'type': 'MultiLineString', 'coordinates': 123},
                    'properties': {'reach_id': 'BAD_MLS', 'stream_order': 8},
                },
                # Non-numeric and int16-overflowing stream_order values.
                {
                    'type': 'Feature',
                    'geometry': {
                        'type': 'LineString',
                        'coordinates': [[0.0, 0.0], [1.0, 1.0]],
                    },
                    'properties': {
                        'reach_id': 'INF_ORD',
                        'stream_order': 'inf',
                    },
                },
                {
                    'type': 'Feature',
                    'geometry': {
                        'type': 'LineString',
                        'coordinates': [[0.0, 0.0], [1.0, 1.0]],
                    },
                    'properties': {
                        'reach_id': 'HUGE_ORD',
                        'stream_order': 99999,
                    },
                },
            ]
            _write_fc(
                root / 'global_pyramids' / 'global_rivers_fast_z4.geojson',
                feats,
            )

            net = HydroRiverNetwork('hydroatlas')
            fc = net.get_rivers_in_bbox(-5.0, -5.0, 5.0, 5.0, zoom=4)
            ids = {f['properties']['reach_id'] for f in fc['features']}
            assert ids == {'HUGE_ORD'}

            # Degraded z4 fallback must copy RFC 7946 null properties cleanly.
            null_feat = {
                'type': 'Feature',
                'geometry': {
                    'type': 'LineString',
                    'coordinates': [[0.0, 0.0], [1.0, 1.0]],
                },
                'properties': None,
            }
            with mock.patch.object(
                net, '_query_z4_pyramid', return_value=[null_feat]
            ):
                fc_deg = net.get_rivers_in_bbox(-5.0, -5.0, 5.0, 5.0, zoom=6)
            assert fc_deg['properties']['degraded'] is True
            assert fc_deg['features'][0]['properties'] == {'simplified': True}

    def test_lazy_per_dataset_pyramid_loading(self) -> None:
        """Verify querying hydroatlas never opens MERIT pyramid files."""
        with ExitStack() as stack:
            root = self._enter_isolated_dirs(stack)
            _write_fc(
                root / 'global_pyramids' / 'global_rivers_fast_z2.geojson',
                [
                    _make_feature(
                        'HA_1', [[0.0, 0.0], [1.0, 1.0]], stream_order=9
                    )
                ],
            )
            _write_fc(
                root / 'global_pyramids' / 'merit_rivers_fast_z2.geojson',
                [
                    _make_feature(
                        'MH_1', [[0.0, 0.0], [1.0, 1.0]], stream_order=8
                    )
                ],
            )

            opened_files: list[str] = []
            orig_read = _river_indexer.read_json_nofollow

            def _spy_read(path: Path, **kwargs: Any) -> Any:  # noqa: ANN401
                opened_files.append(Path(path).name)
                return orig_read(path, **kwargs)

            with mock.patch.object(
                _river_indexer, 'read_json_nofollow', _spy_read
            ):
                fc = get_river_indexer('hydroatlas').get_rivers_in_bbox(
                    -10.0, -10.0, 10.0, 10.0, zoom=2
                )

            assert len(fc['features']) == 1
            assert opened_files == ['global_rivers_fast_z2.geojson']

    def test_symlinked_pyramid_geojson_is_rejected(self) -> None:
        """Verify symlinked pyramid GeoJSON files are refused without read."""
        with ExitStack() as stack:
            root = self._enter_isolated_dirs(stack)
            outside = root / 'outside_secret.geojson'
            _write_fc(
                outside,
                [
                    _make_feature(
                        'SECRET', [[0.0, 0.0], [1.0, 1.0]], stream_order=9
                    )
                ],
            )
            link = root / 'global_pyramids' / 'global_rivers_fast_z2.geojson'
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(outside)
            except OSError as exc:
                self.skipTest(f'Symlinks unsupported: {exc}')
            fc = HydroRiverNetwork('hydroatlas').get_rivers_in_bbox(
                -10.0, -10.0, 10.0, 10.0, zoom=2
            )
            assert fc['features'] == []

    def test_concurrent_reads_and_resets_are_atomic(self) -> None:
        """Verify concurrent z4 reads and cache resets never race."""
        with ExitStack() as stack:
            root = self._enter_isolated_dirs(stack)
            feats = [
                _make_feature(
                    f'F_{i}',
                    [
                        [float(i % 20), float(i % 10)],
                        [float(i % 20) + 1.0, 11.0],
                    ],
                    stream_order=8,
                )
                for i in range(40)
            ]
            _write_fc(
                root / 'global_pyramids' / 'global_rivers_fast_z4.geojson',
                feats,
            )

            stop = threading.Event()
            net = HydroRiverNetwork('hydroatlas')

            def _reader() -> int:
                for _ in range(40):
                    fc = net.get_rivers_in_bbox(0.0, 0.0, 25.0, 15.0, zoom=4)
                    assert len(fc['features']) == len(feats)
                return 40

            def _resetter() -> None:
                while not stop.is_set():
                    reset_river_indexer_caches()

            with ThreadPoolExecutor(max_workers=5) as pool:
                reset_fut = pool.submit(_resetter)
                reader_futs = [pool.submit(_reader) for _ in range(4)]
                try:
                    completed = [
                        fut.result(timeout=15.0) for fut in reader_futs
                    ]
                finally:
                    stop.set()
                reset_fut.result(timeout=5.0)

            assert completed == [40, 40, 40, 40]


if __name__ == '__main__':
    unittest.main()
