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

"""Offline unit tests for `openhydronet.maas.fetcher` and `cli`."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import logging
import math
import os
import sqlite3
import tempfile
import zlib
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Self
from unittest import mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import requests
import xarray as xr
from shapely.geometry import LineString

from openhydronet.maas import cli
from openhydronet.maas.config import CFS_TO_CMS, MaaSConfig
from openhydronet.maas.fetcher import (
    _FETCHER_POOL_WORKERS,
    MaaSDataFetcher,
    SQLiteCache,
    align_daily_series,
    daily_series,
    fetch_forecasts,
    fetch_gauges,
    fetch_historical,
    fetch_return_periods,
    resolve_reaches,
    window_peak,
)
from openhydronet.maas.networks import glofas_cell_center
from openhydronet.maas.tests.conftest import (
    build_daily_discharge_series,
    build_floodhub_forecast_payload,
    build_floodhub_metadata_payload,
    build_floodhub_snap_index,
    build_geoglows_forecast_payload,
    build_geoglows_retrospective_payload,
    build_geoglows_snap_index,
    build_glofas_forecast_payload,
    build_glofas_snap_index,
    mock_response,
    safe_symlink,
    write_floodhub_catalog_npz,
    write_snap_index_npz,
)

_RIVER_ID = 720010511


def _cli_argv(tmp_path: Path, *extra: str) -> list[str]:
    """Build standard base CLI argv pointing inside `tmp_path`."""
    return [
        '--lat',
        '38.627',
        '--lon',
        '-90.1994',
        '--cache-dir',
        str(tmp_path / 'cache'),
        *extra,
    ]


@pytest.mark.unit
class TestDailySeriesAndSQLiteCache:
    """Tests UTC daily aggregation, window peaks, and hardened SQLiteCache."""

    def test_daily_series_utc_missing_validation_and_window_peak(self) -> None:
        """Verify UTC date shift, missing skip, strict checks, & peaks."""
        records = [
            {'time': '2026-04-01T00:00:00Z', 'q': 100.0},
            {'time': '2026-04-01T12:00:00Z', 'q': 200.0},
            {'time': '2026-04-01T23:00:00-05:00', 'q': 400.0},
        ]
        ds = daily_series(records, 'q')
        assert ds == {'2026-04-01': 150.0, '2026-04-02': 400.0}
        assert align_daily_series(
            ds, ['2026-04-01', '2026-04-02', '2026-04-03']
        ) == [150.0, 400.0, None]
        assert window_peak(ds) == (400.0, '2026-04-02')
        assert window_peak(
            {
                '2026-04-01': float('nan'),
                '2026-04-02': 125.0,
                '2026-04-03': float('inf'),
            },
            today_str='2026-04-01',
        ) == (125.0, '2026-04-02')
        assert window_peak({'2026-04-01': float('nan')}) == (None, None)

        assert daily_series(
            [
                {'time': '2026-04-01', 'q': None},
                {'time': '2026-04-02', 'q': float('nan')},
                {'time': '2026-04-02T12:00:00+00:00', 'q': 30.0},
                {'time': '2026-04-03', 'q': 10},
            ],
            'q',
        ) == {'2026-04-02': 30.0, '2026-04-03': 10.0}
        assert daily_series(None, 'q') == {}
        assert daily_series([], 'q') == {}

        for bad_t in (
            '2026-4-1',
            '20260401',
            'April 1 2026',
            '2026-04-0',
            '2026-13-01',
            '2026-04-01T99:99:99Z',
        ):
            with pytest.raises(
                ValueError, match=r'ISO-8601|month|hour|isoformat|range'
            ):
                daily_series([{'time': bad_t, 'q': 1.0}], 'q')
        with pytest.raises(TypeError, match='ISO-8601 string'):
            daily_series([{'time': 1_775_000_000, 'q': 1.0}], 'q')
        with pytest.raises(KeyError, match='missing a `time` field'):
            daily_series([{'q': 1.0}], 'q')
        for bad_v in ('12.5', True):
            with pytest.raises(TypeError, match='must be numeric or None'):
                daily_series([{'time': '2026-04-01', 'q': bad_v}], 'q')
        with pytest.raises(KeyError, match="missing field 'q'"):
            daily_series([{'time': '2026-04-01', 'other': 1.0}], 'q')
        with pytest.raises(TypeError, match='Expected a mapping record'):
            daily_series([('2026-04-01', 1.0)], 'q')  # type: ignore[list-item]

    def test_sqlite_cache_concurrent_wal_and_table_guards(
        self, tmp_path: Path
    ) -> None:
        """Verify WAL concurrency, table-name guards, NaN TTL, & NaN JSON."""
        db_path = tmp_path / 'sub' / 'concurrent_cache.sqlite'
        cache = SQLiteCache(db_path)

        def _worker(tid: int) -> None:
            for i in range(10):
                key = f't{tid}_k{i}'
                cache.put(key, {'tid': tid, 'i': i})
                assert cache.get(key, max_age_s=60.0) == {'tid': tid, 'i': i}

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for fut in [ex.submit(_worker, tid) for tid in range(12)]:
                fut.result()

        assert cache.get('missing', max_age_s=60.0) is None
        assert cache.get('t0_k0', max_age_s=float('nan')) is None
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            assert (
                str(conn.execute('PRAGMA journal_mode').fetchone()[0]).lower()
                == 'wal'
            )

        kw_db = tmp_path / 'kw_dir' / 'kw.sqlite'
        kw_cache = SQLiteCache(kw_db, table_name='select')
        kw_cache.put('k1', {'ok': True})
        assert kw_cache.get('k1', max_age_s=60.0) == {'ok': True}
        for bad_tbl in ('select; DROP TABLE x', 'sqlite_custom'):
            with pytest.raises(ValueError, match='Invalid SQLite table name'):
                SQLiteCache(kw_db, table_name=bad_tbl)
        with pytest.raises(ValueError, match='Out of range float'):
            kw_cache.put('nan_key', {'val': float('nan')})

    def test_sqlite_cache_rejects_roots_fifo_and_unc_uri(
        self, tmp_path: Path
    ) -> None:
        """Verify dangerous roots, FIFO guards, and UNC URI rewrite."""
        for bad_db in (
            Path('/cache.sqlite'),
            Path.home() / 'cache.sqlite',
            Path(tempfile.gettempdir()) / 'cache.sqlite',
            Path('/etc/sub/cache.sqlite'),
            Path('/usr/bin/sub/cache.sqlite'),
            tmp_path / 'sub' / '..' / 'cache.sqlite',
        ):
            with pytest.raises(ValueError, match='db_path'):
                SQLiteCache(bad_db)

        # max_entries prunes oldest rows atomically and rejects invalid bounds.
        capped = SQLiteCache(tmp_path / 'capped_dir' / 'cache.sqlite')
        with pytest.raises(ValueError, match='max_entries'):
            capped.put('k0', {'v': 0}, max_entries=0)
        with pytest.raises(ValueError, match='max_entries'):
            capped.put('k0', {'v': 0}, max_entries=True)
        for i in range(4):
            capped.put(f'k{i}', {'v': i}, max_entries=2)
        assert capped.get('k0', max_age_s=60.0) is None
        assert capped.get('k1', max_age_s=60.0) is None
        assert capped.get('k2', max_age_s=60.0) == {'v': 2}
        assert capped.get('k3', max_age_s=60.0) == {'v': 3}

        if hasattr(os, 'mkfifo'):
            fifo_db = tmp_path / 'fifo_dir' / 'cache.sqlite'
            fifo_db.parent.mkdir()
            os.mkfifo(fifo_db)
            with pytest.raises(ValueError, match='non-regular'):
                SQLiteCache(fifo_db)

        unc_cache = SQLiteCache(tmp_path / 'unc_dir' / 'cache.sqlite')
        with (
            mock.patch.object(
                Path, 'as_uri', return_value='file://server/share/cache.sqlite'
            ),
            mock.patch('sqlite3.connect') as mock_conn,
        ):
            unc_cache._connect(readonly=True)  # noqa: SLF001
        assert (
            mock_conn.call_args.args[0]
            == 'file:////server/share/cache.sqlite?mode=ro'
        )

    def test_sqlite_cache_rejects_symlinks(self, tmp_path: Path) -> None:
        """Verify symlinked DB, parent directory, and sidecar rejection."""
        real_dir = tmp_path / 'real_dir'
        real_dir.mkdir()
        real_file = real_dir / 'real.sqlite'
        real_file.write_bytes(b'')

        sym_db = tmp_path / 'sym_dir' / 'link.sqlite'
        sym_db.parent.mkdir()
        safe_symlink(sym_db, real_file)
        with pytest.raises(ValueError, match='symlink'):
            SQLiteCache(sym_db)

        sym_parent = tmp_path / 'parent_link'
        safe_symlink(sym_parent, real_dir)
        with pytest.raises(ValueError, match='symlink'):
            SQLiteCache(sym_parent / 'cache.sqlite')

        side_dir = tmp_path / 'side_dir'
        side_dir.mkdir()
        side_db = side_dir / 'cache.sqlite'
        side_cache = SQLiteCache(side_db)
        side_cache.put('k', {'v': 1})
        for suffix in ('wal', 'journal'):
            side_link = Path(f'{side_db}-{suffix}')
            side_link.unlink(missing_ok=True)
            safe_symlink(side_link, real_file)
            with pytest.raises(ValueError, match='symlink'):
                side_cache.get('k', max_age_s=60.0)
            side_link.unlink()

    def test_sqlite_deterministic_ro_wal_immutable_and_oserror_fallback(
        self, tmp_path: Path
    ) -> None:
        """Verify RO WAL immutable=1 gating on -wal & OSError fallback."""
        db_path = tmp_path / 'det_ro' / 'cache.sqlite'
        cache = SQLiteCache(db_path)
        cache.put('rk', {'val': 42})
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')

        real_connect = cache._connect  # noqa: SLF001
        immutable_calls: list[bool] = []

        def _fake_connect(
            *, readonly: bool = False, immutable: bool = False
        ) -> sqlite3.Connection:
            if readonly and not immutable:
                raise sqlite3.OperationalError('unable to open database file')
            immutable_calls.append(immutable)
            return real_connect(readonly=readonly, immutable=immutable)

        wal_file = Path(f'{db_path}-wal')
        with mock.patch.object(cache, '_connect', side_effect=_fake_connect):
            # With -wal file present: returns None and skips immutable=1.
            wal_file.write_bytes(b'uncheckpointed-wal')
            assert cache.get('rk', max_age_s=60.0) is None
            assert immutable_calls == []

            # Without -wal file: retries with immutable=True and returns row.
            wal_file.unlink()
            assert cache.get('rk', max_age_s=60.0) == {'val': 42}
            assert immutable_calls == [True]

        # get_or_set returns live value when mkdir/put/get raise OSError.
        ro_cache = SQLiteCache(tmp_path / 'no_perm' / 'cache.sqlite')
        with mock.patch.object(
            Path, 'mkdir', side_effect=PermissionError('read-only fs')
        ):
            assert ro_cache.get_or_set(
                'k1', 60.0, lambda: {'status': 'live'}
            ) == {'status': 'live'}
        with (
            mock.patch.object(
                ro_cache, 'get', side_effect=PermissionError('ro get')
            ),
            mock.patch.object(
                ro_cache, 'put', side_effect=PermissionError('ro put')
            ),
        ):
            assert ro_cache.get_or_set(
                'k2', 60.0, lambda: {'status': 'live'}
            ) == {'status': 'live'}

    def test_sqlite_corrupt_and_readonly_wal_immutable_fallback(
        self, tmp_path: Path
    ) -> None:
        """Verify corrupt DB & RO WAL immutable fallback never crash fetch."""
        # Corrupt row JSON returns None cleanly.
        corrupt_row_db = tmp_path / 'cr_dir' / 'cr.sqlite'
        cr_cache = SQLiteCache(corrupt_row_db)
        cr_cache.put('ok', {'v': 1})
        with contextlib.closing(sqlite3.connect(str(corrupt_row_db))) as conn:
            conn.execute(
                'INSERT OR REPLACE INTO "flood_cache" '
                '(cache_key, payload, created_at) VALUES (?, ?, ?)',
                ('corrupt', '{not-json', 9_999_999_999.0),
            )
            conn.commit()
        assert cr_cache.get('corrupt', max_age_s=60.0) is None

        # Read-only WAL DB (staying WAL, no DELETE downgrade) uses immutable=1
        # when checkpointed, and does NOT crash fetch_forecasts() on put().
        ro_dir = tmp_path / 'ro_wal_cache'
        ro_dir.mkdir()
        ro_db = ro_dir / 'maas_flood_cache.sqlite'
        ro_cache = SQLiteCache(ro_db)
        ro_cache.put('rk', {'val': 42})
        with contextlib.closing(sqlite3.connect(str(ro_db))) as conn:
            assert (
                str(conn.execute('PRAGMA journal_mode').fetchone()[0]).lower()
                == 'wal'
            )
            conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        Path(f'{ro_db}-wal').unlink(missing_ok=True)
        Path(f'{ro_db}-shm').unlink(missing_ok=True)
        ro_db.chmod(0o444)
        ro_dir.chmod(0o555)
        try:
            assert SQLiteCache(ro_db).get('rk', max_age_s=60.0) == {'val': 42}
            ro_cfg = MaaSConfig(
                cache_dir=ro_dir, river_networks_dir=tmp_path / 'nets'
            )
            with mock.patch(
                'requests.Session.get',
                side_effect=lambda *_a, **_kw: mock_response(
                    200, json_payload=build_glofas_forecast_payload()
                ),
            ):
                out = fetch_forecasts(
                    ro_cfg, 38.6270, -90.1994, models=['glofas']
                )
            assert out['models']['glofas']['status'] == 'live'
        finally:
            ro_dir.chmod(0o755)
            ro_db.chmod(0o644)

        # Corrupt DB bytes do NOT crash fetch_forecasts() on get() or put().
        corrupt_dir = tmp_path / 'corrupt_cache'
        corrupt_dir.mkdir()
        (corrupt_dir / 'maas_flood_cache.sqlite').write_bytes(
            b'not-a-sqlite-database-file'
        )
        corrupt_cfg = MaaSConfig(
            cache_dir=corrupt_dir, river_networks_dir=tmp_path / 'nets'
        )
        with mock.patch(
            'requests.Session.get',
            side_effect=lambda *_a, **_kw: mock_response(
                200, json_payload=build_glofas_forecast_payload()
            ),
        ):
            out_corrupt = fetch_forecasts(
                corrupt_cfg, 38.6270, -90.1994, models=['glofas']
            )
        assert out_corrupt['models']['glofas']['status'] == 'live'


@pytest.mark.unit
class TestMaaSDataFetcher:
    """Tests `MaaSDataFetcher`, unit segregation, cache keys, & lifecycle."""

    def test_maas_config_use_cache_bool_and_api_key_whitespace_unicode(
        self, tmp_path: Path
    ) -> None:
        """Verify MaaSConfig rejects string use_cache & non-ASCII/space keys."""
        with pytest.raises(TypeError, match='use_cache'):
            MaaSConfig(
                cache_dir=tmp_path / 'cache',
                river_networks_dir=tmp_path / 'nets',
                use_cache='false',  # type: ignore[arg-type]
            )
        for bad_key in (
            'secret\vkey',
            'secret\fkey',
            'secret key',
            'secret_clé',
        ):
            with pytest.raises(ValueError, match='printable ASCII') as exc:
                MaaSConfig(
                    cache_dir=tmp_path / 'cache',
                    river_networks_dir=tmp_path / 'nets',
                    floodhub_api_key=bad_key,
                )
            assert 'secret' not in str(exc.value)

    def test_closed_fetcher_raises_runtime_error_across_all_methods(
        self, maas_config: MaaSConfig
    ) -> None:
        """Verify calling any public method after `close()` raises loudly."""
        fetcher = MaaSDataFetcher(maas_config)
        fetcher.close()
        for call in (
            lambda: fetcher.fetch_forecasts(38.6, -90.2, models=['glofas']),
            lambda: fetcher.fetch_gauges((38.0, -91.0, 39.0, -90.0)),
            lambda: fetcher.fetch_historical('glofas', lat=38.6, lon=-90.2),
            lambda: fetcher.fetch_return_periods('glofas', lat=38.6, lon=-90.2),
            lambda: fetcher.resolve_reaches(38.6, -90.2),
        ):
            with pytest.raises(RuntimeError, match='MaaSDataFetcher is closed'):
                call()

    def test_fetcher_unified_forecasts_default_gema_and_pool_bound(
        self, maas_config: MaaSConfig
    ) -> None:
        """Verify unified forecast contract, default GEMA, & session bound."""
        glofas_payload = build_glofas_forecast_payload()
        geoglows_payload = build_geoglows_forecast_payload()
        cached_rp = {
            'return_period_2': 1800.0,
            'return_period_5': 2400.0,
            'return_period_10': 2900.0,
            'return_period_20': 3500.0,
            'return_period_50': 4200.0,
            'return_period_100': 4900.0,
            'source': 'cached_rp_fixture',
            'status': 'live',
        }

        def fake_get(url: str, **kwargs: object) -> Any:  # noqa: ARG001, ANN401
            if 'forecaststats' in str(url):
                return mock_response(200, json_payload=geoglows_payload)
            return mock_response(200, json_payload=glofas_payload)

        with MaaSDataFetcher(maas_config) as fetcher:
            fetcher.flood_cache.put(
                'glofas_rp_gema_38.625_-90.175_2_5_10_20_50_100', cached_rp
            )
            fetcher.flood_cache.put(
                f'geoglows_rp_gema_{_RIVER_ID}_2_5_10_20_50_100', cached_rp
            )
            with mock.patch('requests.Session.get', side_effect=fake_get):
                bundle = fetcher.fetch_forecasts(
                    38.6270,
                    -90.1994,
                    river_id=_RIVER_ID,
                    models=['floodhub', 'glofas', 'geoglows'],
                )
                for i in range(5):
                    fetcher.fetch_forecasts(
                        38.6270 + 0.1 * i,
                        -90.1994,
                        models=['glofas'],
                        use_cache=False,
                    )
            owned = len(fetcher.glofas._owned_sessions)  # noqa: SLF001
            assert 1 <= owned <= _FETCHER_POOL_WORKERS
        assert fetcher.glofas._owned_sessions == []  # noqa: SLF001

        assert set(bundle) == {
            'location',
            'reaches',
            'models',
            'return_periods',
            'thresholds',
            'glofas_reference',
            'daily',
            'peaks',
            'aligned_dates',
            'aligned_series',
            'dataframe',
            'meta',
        }
        assert bundle['meta']['rp_method'] == 'gema'
        assert bundle['models']['floodhub']['status'] == 'unavailable'
        assert bundle['models']['glofas']['status'] == 'live'
        assert bundle['models']['geoglows']['status'] == 'live'
        assert bundle['thresholds']['warning_2yr'] == pytest.approx(1800.0)
        assert bundle['dataframe'].dtypes['glofas'] == np.float64

    def test_fetch_forecasts_unit_segregation_distance_and_zero_coords(
        self, tmp_path: Path
    ) -> None:
        """Verify METERS/unknown exclusion, CFS->m³/s, distance, & (0, 0)."""
        config = MaaSConfig(
            cache_dir=tmp_path / 'cache',
            river_networks_dir=tmp_path / 'river_networks',
            floodhub_api_key='test-key',
        )
        today_iso = f'{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}'
        glofas_payload = build_glofas_forecast_payload()

        def make_fh_get(unit: str | None, val: float) -> Any:  # noqa: ANN401
            fc_body = build_floodhub_forecast_payload(
                'gauge_1', values=[val], issued_time=today_iso
            )

            def _get(url: str, **kwargs: object) -> Any:  # noqa: ARG001, ANN401
                if 'queryGaugeForecasts' in str(url):
                    return mock_response(200, json_payload=fc_body)
                if 'gaugeModels:batchGet' in str(url):
                    return (
                        mock_response(404)
                        if unit is None
                        else mock_response(
                            200,
                            json_payload=build_floodhub_metadata_payload(
                                'gauge_1', unit=unit, warning=5.0
                            ),
                        )
                    )
                if 'queryLatestFloodStatusByGaugeIds' in str(url):
                    return mock_response(
                        200, json_payload={'floodStatuses': []}
                    )
                return mock_response(200, json_payload=glofas_payload)

            return _get

        for unit, expected_vtype in (
            ('METERS', 'water_level_m'),
            (None, 'unknown'),
        ):
            with mock.patch(
                'requests.Session.get', side_effect=make_fh_get(unit, 4.25)
            ):
                out = fetch_forecasts(
                    config,
                    38.6270,
                    -90.1994,
                    models=['floodhub', 'glofas'],
                    gauge_id='gauge_1',
                    use_cache=False,
                )
            assert out['models']['floodhub']['value_type'] == expected_vtype
            assert 'floodhub' not in out['daily']
            assert 'floodhub' not in out['dataframe'].columns

        with mock.patch(
            'requests.Session.get',
            side_effect=make_fh_get('CUBIC_FEET_PER_SECOND', 10000.0),
        ):
            out_cfs = fetch_forecasts(
                config,
                38.6270,
                -90.1994,
                models=['floodhub'],
                gauge_id='gauge_1',
                use_cache=False,
            )
        assert out_cfs['peaks']['floodhub']['peak_flow'] == pytest.approx(
            round(10000.0 * CFS_TO_CMS, 2)
        )

        # Cached floodhub_fc_{gid} never leaks probe distance_km; (0, 0) intact.
        write_floodhub_catalog_npz(
            tmp_path / 'cache' / 'floodhub_gauges_v1.npz',
            [
                {'gauge_id': 'gauge_shared', 'lat': 38.627, 'lon': -90.199},
                {'gauge_id': 'gauge_eq', 'lat': 0.0, 'lon': 0.0},
            ],
        )
        calls = {'n': 0}

        def shared_get(url: str, **kwargs: object) -> Any:  # noqa: ANN401
            calls['n'] += 1
            gid = 'gauge_eq' if 'gauge_eq' in str(kwargs) else 'gauge_shared'
            if 'queryGaugeForecasts' in str(url):
                return mock_response(
                    200,
                    json_payload=build_floodhub_forecast_payload(
                        gid, values=[1500.0], issued_time=today_iso
                    ),
                )
            return mock_response(
                200, json_payload=build_floodhub_metadata_payload(gid)
            )

        with (
            MaaSDataFetcher(config) as fetcher,
            mock.patch('requests.Session.get', side_effect=shared_get),
        ):
            out_a = fetcher.fetch_forecasts(
                38.627, -90.199, models=['floodhub'], gauge_id='gauge_shared'
            )
            calls_after_a = calls['n']
            out_b = fetcher.fetch_forecasts(
                38.727, -90.199, models=['floodhub'], gauge_id='gauge_shared'
            )
            assert calls['n'] == calls_after_a
            raw_cached = fetcher.flood_cache.get(
                'floodhub_fc_gauge_shared', max_age_s=3600.0
            )
            out_eq = fetcher.fetch_forecasts(
                0.0, 0.0, models=['floodhub'], gauge_id='gauge_eq'
            )

        assert raw_cached is not None
        assert 'distance_km' not in raw_cached
        assert out_a['models']['floodhub']['distance_km'] == pytest.approx(
            0.0, abs=0.1
        )
        assert out_b['models']['floodhub']['distance_km'] == pytest.approx(
            11.12, abs=0.2
        )
        assert (
            out_eq['reaches']['floodhub']['lat'],
            out_eq['reaches']['floodhub']['lon'],
        ) == (0.0, 0.0)
        assert out_eq['reaches']['floodhub']['distance_km'] == 0.0

    def test_fetcher_probe_anchor_and_local_npz_gpkg_resolve_reaches(
        self, tmp_path: Path
    ) -> None:
        """Verify FloodHub probe anchor and local `.npz` + `.gpkg` resolve."""
        nets_dir = tmp_path / 'river_networks'
        write_snap_index_npz(
            nets_dir / 'glofas_v4' / 'glofas_network_v1.npz',
            build_glofas_snap_index(),
        )
        write_snap_index_npz(
            nets_dir / 'floodhub' / 'floodhub_network_v1.npz',
            build_floodhub_snap_index(),
        )
        gg_dir = nets_dir / 'geoglows_v2'
        write_snap_index_npz(
            gg_dir / 'geoglows_attrs_v1.npz',
            {
                'linkno': np.array([_RIVER_ID], dtype=np.int32),
                'area_km2': np.array([1_795_000.0], dtype=np.float32),
            },
        )
        pyogrio.write_dataframe(
            gpd.GeoDataFrame(
                {'LINKNO': np.array([_RIVER_ID], dtype=np.int32)},
                geometry=[LineString([[-90.20, 38.62], [-90.17, 38.63]])],
                crs='EPSG:4326',
            ),
            str(gg_dir / 'global_streams_simplified.gpkg'),
        )
        cfg = MaaSConfig(
            cache_dir=tmp_path / 'cache',
            river_networks_dir=nets_dir,
            floodhub_api_key='test-key',
        )
        resolved = resolve_reaches(cfg, 38.625, -90.180)
        assert resolved['glofas']['upstream_area_km2'] == pytest.approx(
            1_800_000.0
        )
        assert resolved['floodhub']['gauge_id'] == 'hybas_7120050010'
        assert resolved['geoglows']['river_id'] == _RIVER_ID

        # FloodHub find_nearest_gauge uses probe (lat, lon), not GloFAS snap.
        probe_lat, probe_lon = 38.6270, -90.1994
        recorded: list[tuple[float, float]] = []
        with (
            MaaSDataFetcher(cfg) as fetcher,
            mock.patch.object(
                fetcher,
                'resolve_reaches',
                return_value={
                    **resolved,
                    'floodhub': {
                        **resolved['floodhub'],
                        'gauge_id': None,
                    },
                    'glofas': {
                        **resolved['glofas'],
                        'cell_center_lat': 38.775,
                        'cell_center_lon': -90.025,
                    },
                },
            ),
            mock.patch.object(
                fetcher.floodhub,
                'find_nearest_gauge',
                side_effect=lambda lat, lon, **_kw: (
                    recorded.append((lat, lon)) or (None, None, None)
                ),
            ),
        ):
            fetcher.fetch_forecasts(probe_lat, probe_lon, models=['floodhub'])
        assert recorded == [(probe_lat, probe_lon)]

    def test_resolve_reaches_rejects_invalid_gauge_id(
        self, maas_config: MaaSConfig
    ) -> None:
        """Verify resolve_reaches rejects `.`, `..`, & >128-char gauge IDs."""
        for bad_gid in ('.', '..', 'a' * 129, '../x'):
            with pytest.raises(ValueError, match='gauge_id'):
                resolve_reaches(maas_config, 38.625, -90.180, gauge_id=bad_gid)

    def test_resolve_reaches_explicit_river_id_gauge_strip_and_corrupt_npz(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Verify explicit river_id lookup, gauge_id strip, & corrupt NPZ."""
        nets_dir = tmp_path / 'river_networks'
        other_rid = 720099999
        absent_rid = 720088888
        write_snap_index_npz(
            nets_dir / 'glofas_v4' / 'glofas_network_v1.npz',
            build_glofas_snap_index(),
        )
        write_snap_index_npz(
            nets_dir / 'geoglows_v2' / 'geoglows_network_v1.npz',
            build_geoglows_snap_index(
                lats=[38.625, 38.660],
                lons=[-90.180, -90.150],
                areas=[500.0, 850_000.0],
                linknos=[_RIVER_ID, other_rid],
            ),
        )
        cfg = MaaSConfig(
            cache_dir=tmp_path / 'cache', river_networks_dir=nets_dir
        )

        # Explicit river_id looks up that exact reach (not nearest 500.0 area),
        # both with network=None and when anchored on network='geoglows'.
        for net_arg in (None, 'geoglows'):
            exact = resolve_reaches(
                cfg,
                38.625,
                -90.180,
                network=net_arg,
                river_id=other_rid,
                gauge_id='  hybas_42  ',
            )
            assert exact['geoglows']['river_id'] == other_rid
            assert exact['geoglows']['upstream_area_km2'] == pytest.approx(
                850_000.0
            )
            assert exact['geoglows']['lat'] == pytest.approx(38.66, abs=1e-3)
            assert exact['probe']['upstream_area_km2'] == pytest.approx(
                850_000.0
            )
            assert exact['floodhub']['gauge_id'] == 'hybas_42'

            # Explicit river_id absent from index clears spatial metadata.
            absent = resolve_reaches(
                cfg,
                38.625,
                -90.180,
                network=net_arg,
                river_id=absent_rid,
                gauge_id='   ',
            )
            assert absent['geoglows']['river_id'] == absent_rid
            assert absent['geoglows']['lat'] is None
            assert absent['geoglows']['lon'] is None
            assert absent['geoglows']['upstream_area_km2'] is None
            assert absent['geoglows']['offset_km'] is None
            assert absent['geoglows']['snap'] is None
            assert absent['floodhub']['gauge_id'] is None

        with pytest.raises(TypeError, match='gauge_id'):
            resolve_reaches(cfg, 38.625, -90.180, gauge_id=123)  # type: ignore[arg-type]

        # Corrupt .npz snap indices & attrs degrade gracefully with warnings.
        corrupt_nets = tmp_path / 'corrupt_nets'
        for rel in (
            'glofas_v4/glofas_network_v1.npz',
            'floodhub/floodhub_network_v1.npz',
            'geoglows_v2/geoglows_network_v1.npz',
            'geoglows_v2/geoglows_attrs_v1.npz',
        ):
            p = corrupt_nets / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b'PK\x03\x04truncated-corrupt')
        pyogrio.write_dataframe(
            gpd.GeoDataFrame(
                {'LINKNO': np.array([_RIVER_ID], dtype=np.int32)},
                geometry=[LineString([[-90.20, 38.62], [-90.17, 38.63]])],
                crs='EPSG:4326',
            ),
            str(
                corrupt_nets / 'geoglows_v2' / 'global_streams_simplified.gpkg'
            ),
        )
        corrupt_cfg = MaaSConfig(
            cache_dir=tmp_path / 'cache2', river_networks_dir=corrupt_nets
        )
        with caplog.at_level(logging.WARNING, logger='openhydronet.maas'):
            degraded = resolve_reaches(
                corrupt_cfg, 38.625, -90.180, upstream_area_km2=5000.0
            )
        assert degraded['glofas']['cell_center_lat'] is not None
        assert degraded['geoglows']['river_id'] is None
        assert 'corrupt' in caplog.text.lower()

        # Bit-flipped member inside a valid-header compressed .npz (lazy CRC /
        # zlib.error on member read) raises ValueError in open_npz_archive and
        # isolates inside fetch_forecasts + fetch_river_id fallback.
        crc_cache = tmp_path / 'crc_cache'
        crc_cache.mkdir()
        bad_member_npz = crc_cache / 'geoglows_network_v1.npz'
        np.savez_compressed(
            bad_member_npz,
            reach_lat=np.linspace(38.0, 39.0, 200, dtype=np.float32),
            reach_lon=np.linspace(-91.0, -90.0, 200, dtype=np.float32),
            reach_area=np.full(200, 5000.0, dtype=np.float32),
            reach_linkno=np.arange(720000000, 720000200, dtype=np.int64),
        )
        raw = bytearray(bad_member_npz.read_bytes())
        # Flip bytes inside the first compressed member payload (past header).
        for idx in range(80, min(140, len(raw) - 64)):
            raw[idx] ^= 0xFF
        bad_member_npz.write_bytes(bytes(raw))
        bad_rp_npz = crc_cache / 'geoglows_return_periods_v1.npz'
        bad_rp_npz.write_bytes(bytes(raw))

        crc_cfg = MaaSConfig(
            cache_dir=crc_cache, river_networks_dir=tmp_path / 'empty_nets'
        )
        with mock.patch(
            'requests.Session.get',
            side_effect=lambda u, **_kw: mock_response(
                200,
                json_payload=(
                    {'river_id': _RIVER_ID}
                    if 'getriverid' in str(u)
                    else build_glofas_forecast_payload()
                ),
            ),
        ):
            with MaaSDataFetcher(crc_cfg) as crc_fetcher:
                assert crc_fetcher.geoglows.fetch_river_id(38.6, -90.2) == (
                    _RIVER_ID
                )
            crc_bundle = fetch_forecasts(
                crc_cfg,
                38.6270,
                -90.2050,
                models=['glofas', 'geoglows'],
                river_id=_RIVER_ID,
                rp_method='gumbel',
                use_cache=False,
            )
        assert crc_bundle['models']['glofas']['status'] == 'live'

    def test_return_periods_methods_timeout_river_id_alias_and_validation(
        self, tmp_path: Path
    ) -> None:
        """Verify RP methods, >=30s timeout, river_id alias, & invalid IDs."""
        cfg = MaaSConfig(
            cache_dir=tmp_path / 'cache',
            river_networks_dir=tmp_path / 'nets',
            http_timeout_s=5.0,
        )
        retro_payload = build_geoglows_retrospective_payload(
            _RIVER_ID, start_year=2005, n_years=15
        )
        official_payload = {
            f'return_period_{t}': float(t) * 10000.0
            for t in (2, 5, 10, 20, 50, 100)
        }
        seen_calls: list[tuple[str, float]] = []

        def fake_get(url: str, **kwargs: Any) -> Any:  # noqa: ANN401
            seen_calls.append((str(url), float(kwargs.get('timeout', 0.0))))
            if '/returnperiods/' in str(url):
                return mock_response(200, json_payload=official_payload)
            return mock_response(200, json_payload=retro_payload)

        with mock.patch('requests.Session.get', side_effect=fake_get):
            # river_id= alias works and enforces timeout >= 30.0s for retro.
            rp_gema = fetch_return_periods(
                cfg, 'geoglows', river_id=_RIVER_ID, method='gema'
            )
            rp_weibull = fetch_return_periods(
                cfg, 'geoglows', reach_id=_RIVER_ID, method='weibull'
            )
            rp_custom = fetch_return_periods(
                cfg,
                'geoglows',
                river_id=_RIVER_ID,
                method='gema',
                return_periods=(2, 15, 75),
            )
            assert not any('/returnperiods/' in u for u, _ in seen_calls)
            assert all(t >= 30.0 for _, t in seen_calls)

            rp_gumbel = fetch_return_periods(
                cfg, 'geoglows', river_id=_RIVER_ID, method='gumbel'
            )

        assert rp_gema is not None
        assert 'Bulletin 17C EMA' in rp_gema['method']
        assert rp_weibull is not None
        assert 'Weibull' in rp_weibull['method']
        assert rp_custom is not None
        assert {'return_period_15', 'return_period_75'}.issubset(rp_custom)
        assert 'return_period_100' not in rp_custom
        assert rp_gumbel is not None
        assert rp_gumbel['return_period_2'] == pytest.approx(20000.0)

        # Conflicting reach_id + river_id and invalid non-9-digit river_id fail.
        with pytest.raises(ValueError, match='Conflicting'):
            fetch_return_periods(
                cfg, 'geoglows', reach_id=_RIVER_ID, river_id=720010512
            )
        with pytest.raises(ValueError, match='Conflicting'):
            fetch_historical(
                cfg, 'geoglows', reach_id=_RIVER_ID, river_id=720010512
            )
        for bad_rid in (12345, 'bad-id'):
            with pytest.raises(ValueError, match='river_id'):
                resolve_reaches(cfg, 38.6, -90.2, river_id=bad_rid)
            with pytest.raises(ValueError, match='river_id'):
                fetch_forecasts(
                    cfg, 38.6, -90.2, models=['geoglows'], river_id=bad_rid
                )
            with pytest.raises(ValueError, match='9-digit'):
                fetch_historical(cfg, 'geoglows', river_id=bad_rid)
            with pytest.raises(ValueError, match='9-digit'):
                fetch_return_periods(cfg, 'geoglows', river_id=bad_rid)
        with pytest.raises(ValueError, match='Unsupported return period'):
            fetch_return_periods(
                cfg, 'geoglows', river_id=_RIVER_ID, method='bogus'
            )

    def test_glofas_reference_and_fetch_historical_zarr_rest(
        self, tmp_path: Path, maas_config: MaaSConfig
    ) -> None:
        """Verify glofas_reference, Zarr/REST historical, & river_id alias."""
        glofas_payload = build_glofas_forecast_payload()
        with mock.patch(
            'requests.Session.get',
            side_effect=lambda *_a, **_kw: mock_response(
                200, json_payload=glofas_payload
            ),
        ):
            for ref, expected_peak in (
                ('control', 2650.0),
                ('median', 2600.0),
                ('mean', 2700.0),
            ):
                out = fetch_forecasts(
                    maas_config,
                    38.6270,
                    -90.1994,
                    models=['glofas'],
                    glofas_reference=ref,
                )
                assert out['peaks']['glofas']['peak_flow'] == pytest.approx(
                    expected_peak
                )
            with pytest.raises(ValueError, match='Unsupported GloFAS'):
                fetch_forecasts(
                    maas_config,
                    38.6270,
                    -90.1994,
                    models=['glofas'],
                    glofas_reference='p75',
                )

        cell_lat, cell_lon = glofas_cell_center(38.6270, -90.1994)
        times = pd.date_range('2020-01-01', periods=2, freq='D')
        gl_zarr, gg_zarr = tmp_path / 'gl.zarr', tmp_path / 'gg.zarr'
        xr.Dataset(
            {
                'dis24': (
                    ('time', 'latitude', 'longitude'),
                    np.array([[[1100.0]], [[1200.0]]], dtype=np.float32),
                )
            },
            coords={
                'time': times,
                'latitude': np.array([cell_lat]),
                'longitude': np.array([cell_lon]),
            },
        ).to_zarr(gl_zarr, mode='w', zarr_format=2, consolidated=True)
        xr.Dataset(
            {
                'Qout': (
                    ('time', 'rivid'),
                    np.array([[1050.0], [1150.0]], dtype=np.float32),
                )
            },
            coords={'time': times, 'rivid': np.array([_RIVER_ID])},
        ).to_zarr(gg_zarr, mode='w', zarr_format=2, consolidated=True)

        s_gl_z = fetch_historical(
            maas_config, 'glofas', lat=38.6270, lon=-90.1994, zarr_path=gl_zarr
        )
        s_gg_z = fetch_historical(
            maas_config, 'geoglows', river_id=_RIVER_ID, zarr_path=gg_zarr
        )
        with mock.patch(
            'requests.Session.get',
            side_effect=[
                mock_response(
                    200,
                    json_payload={
                        'daily': {
                            'time': ['2020-01-01', '2020-01-02'],
                            'river_discharge': [1100.0, None],
                        }
                    },
                ),
                mock_response(
                    200,
                    json_payload={
                        'datetime': [
                            '2020-01-01T00:00:00Z',
                            '2020-01-02T00:00:00+00:00',
                        ],
                        str(_RIVER_ID): [1050.0, 1150.0],
                    },
                ),
            ],
        ):
            s_gl_r = fetch_historical(
                maas_config, 'glofas', lat=38.6270, lon=-90.1994
            )
            s_gg_r = fetch_historical(
                maas_config, 'geoglows', river_id=_RIVER_ID
            )

        for series in (s_gl_z, s_gg_z, s_gl_r, s_gg_r):
            assert isinstance(series.index, pd.DatetimeIndex)
            assert series.index.tz is None
            assert series.index.equals(times)
        assert math.isnan(s_gl_r.iloc[1])

    def test_fetch_historical_slicing_subdaily_aggregation_and_sentinels(
        self, tmp_path: Path, maas_config: MaaSConfig
    ) -> None:
        """Verify date slicing, sub-daily daily-mean, & negative sentinels."""
        # Sub-daily (3-hourly) GEOGLOWS archive across 2020-01-01..2020-01-04
        # with -9999.0 sentinels.
        sub_times = pd.date_range(
            '2020-01-01 00:00', '2020-01-04 21:00', freq='3h'
        )
        vals = np.full(len(sub_times), 100.0, dtype=np.float32)
        # Day 2 (2020-01-02): alternating 200, 400, plus a -9999.0 sentinel.
        day2_mask = sub_times.normalize() == pd.Timestamp('2020-01-02')
        day2_vals = np.array(
            [200.0, 400.0, -9999.0, 200.0, 400.0, 200.0, 400.0, 300.0],
            dtype=np.float32,
        )
        vals[day2_mask] = day2_vals
        # Day 3 (2020-01-03): all -9999.0 sentinels -> NaN after aggregation.
        day3_mask = sub_times.normalize() == pd.Timestamp('2020-01-03')
        vals[day3_mask] = -9999.0

        sub_zarr = tmp_path / 'gg_subdaily.zarr'
        xr.Dataset(
            {'Qout': (('time', 'rivid'), vals[:, None])},
            coords={'time': sub_times, 'rivid': np.array([_RIVER_ID])},
        ).to_zarr(sub_zarr, mode='w', zarr_format=2, consolidated=True)

        sliced_z = fetch_historical(
            maas_config,
            'geoglows',
            river_id=_RIVER_ID,
            start_date='2020-01-02',
            end_date='2020-01-03',
            zarr_path=sub_zarr,
        )
        assert sliced_z.index.is_unique
        assert sliced_z.index.is_monotonic_increasing
        assert sliced_z.index.tolist() == [
            pd.Timestamp('2020-01-02'),
            pd.Timestamp('2020-01-03'),
        ]
        assert sliced_z.loc[pd.Timestamp('2020-01-02')] == pytest.approx(300.0)
        assert math.isnan(sliced_z.loc[pd.Timestamp('2020-01-03')])

        # Local GloFAS Zarr slicing with date objects & end_year.
        cell_lat, cell_lon = glofas_cell_center(38.6270, -90.1994)
        gl_dates = pd.date_range('2019-12-30', '2021-01-02', freq='D')
        gl_data = np.arange(len(gl_dates), dtype=np.float32) + 10.0
        gl_data[gl_dates == pd.Timestamp('2020-06-01')] = -9999.0
        gl_zarr = tmp_path / 'gl_multi.zarr'
        xr.Dataset(
            {
                'dis24': (
                    ('time', 'latitude', 'longitude'),
                    gl_data[:, None, None],
                )
            },
            coords={
                'time': gl_dates,
                'latitude': np.array([cell_lat]),
                'longitude': np.array([cell_lon]),
            },
        ).to_zarr(gl_zarr, mode='w', zarr_format=2, consolidated=True)

        gl_2020 = fetch_historical(
            maas_config,
            'glofas',
            lat=38.6270,
            lon=-90.1994,
            start_date=date(2020, 1, 1),
            end_year=2020,
            zarr_path=gl_zarr,
        )
        assert gl_2020.index[0] == pd.Timestamp('2020-01-01')
        assert gl_2020.index[-1] == pd.Timestamp('2020-12-31')
        assert math.isnan(gl_2020.loc[pd.Timestamp('2020-06-01')])

        # GEOGLOWS REST slicing with start_date / end_date and end_year,
        # including sub-daily timestamps and negative sentinels.
        rest_payload = {
            'datetime': [
                '2019-12-31T00:00:00Z',
                '2020-01-02T00:00:00Z',
                '2020-01-02T12:00:00Z',
                '2020-01-02T18:00:00Z',
                '2020-06-15T00:00:00Z',
                '2021-01-05T00:00:00Z',
            ],
            str(_RIVER_ID): [50.0, 100.0, 300.0, -9999.0, 450.0, 900.0],
        }
        with mock.patch(
            'requests.Session.get',
            side_effect=lambda *_a, **_kw: mock_response(
                200, json_payload=rest_payload
            ),
        ):
            gg_range = fetch_historical(
                maas_config,
                'geoglows',
                river_id=_RIVER_ID,
                start_date=datetime(2020, 1, 1, 0, 0, tzinfo=UTC),
                end_date='2020-01-02',
            )
            gg_yr = fetch_historical(
                maas_config,
                'geoglows',
                river_id=_RIVER_ID,
                start_date='2020-01-01',
                end_year=2020,
            )
        assert gg_range.index.tolist() == [pd.Timestamp('2020-01-02')]
        assert gg_range.iloc[0] == pytest.approx(200.0)
        assert gg_yr.index.tolist() == [
            pd.Timestamp('2020-01-02'),
            pd.Timestamp('2020-06-15'),
        ]

        # Invalid date bounds fail loudly with ValueError.
        for bad_kw in (
            {'start_date': '2021-01-01', 'end_date': '2020-01-01'},
            {'end_year': True},
            {'end_year': 0},
            {'start_date': 'not-a-date'},
            {'start_date': pd.NaT},
            {'start_date': 12345},
        ):
            with pytest.raises(
                ValueError, match=r'start_date|end_year|Invalid'
            ):
                fetch_historical(
                    maas_config,
                    'geoglows',
                    river_id=_RIVER_ID,
                    zarr_path=sub_zarr,
                    **bad_kw,  # type: ignore[arg-type]
                )

    def test_fetch_gauges_verified_prefilter_and_live_pagination_cap(
        self, tmp_path: Path
    ) -> None:
        """Verify cached verified filter + limit and live paginated page cap."""
        cache_dir = tmp_path / 'cache'
        write_floodhub_catalog_npz(
            cache_dir / 'floodhub_gauges_v1.npz',
            [
                {
                    'gauge_id': 'g_unver1',
                    'lat': 38.5,
                    'lon': -90.5,
                    'quality_verified': False,
                    'upstream_area_km2': 90000.0,
                },
                {
                    'gauge_id': 'g_unver2',
                    'lat': 38.55,
                    'lon': -90.45,
                    'quality_verified': False,
                    'upstream_area_km2': 80000.0,
                },
                {
                    'gauge_id': 'g_ver1',
                    'lat': 38.6,
                    'lon': -90.4,
                    'quality_verified': True,
                    'upstream_area_km2': 5000.0,
                },
                {
                    'gauge_id': 'g_ver2',
                    'lat': 38.7,
                    'lon': -90.3,
                    'quality_verified': True,
                    'upstream_area_km2': 3000.0,
                },
            ],
        )
        cfg_cached = MaaSConfig(
            cache_dir=cache_dir,
            river_networks_dir=tmp_path / 'nets',
            use_cache=True,
        )
        ver = fetch_gauges(
            cfg_cached,
            (38.0, -91.0, 39.0, -90.0),
            include_non_verified=False,
            page_size=2,
        )
        assert {g['gauge_id'] for g in ver} == {'g_ver1', 'g_ver2'}
        assert (
            len(
                fetch_gauges(
                    cfg_cached, (38.0, -91.0, 39.0, -90.0), page_size=1
                )
            )
            == 1
        )

        # B7: Live paginated API returning 4 gauges is capped to page_size=2.
        cfg_live = MaaSConfig(
            cache_dir=cache_dir,
            river_networks_dir=tmp_path / 'nets',
            floodhub_api_key='test-key',
            use_cache=False,
        )
        pages = iter(
            [
                {
                    'floodStatuses': [
                        {
                            'gaugeId': 'gl1',
                            'gaugeLocation': {
                                'latitude': 38.5,
                                'longitude': -90.5,
                            },
                            'severity': 'SEVERE',
                            'qualityVerified': True,
                        },
                        {
                            'gaugeId': 'gl2',
                            'gaugeLocation': {
                                'latitude': 38.6,
                                'longitude': -90.4,
                            },
                            'severity': 'ABOVE_NORMAL',
                            'qualityVerified': True,
                        },
                    ],
                    'nextPageToken': 'p2',
                },
                {
                    'floodStatuses': [
                        {
                            'gaugeId': 'gl3',
                            'gaugeLocation': {
                                'latitude': 38.7,
                                'longitude': -90.3,
                            },
                            'severity': 'NORMAL',
                            'qualityVerified': True,
                        },
                        {
                            'gaugeId': 'gl4',
                            'gaugeLocation': {
                                'latitude': 38.8,
                                'longitude': -90.2,
                            },
                            'severity': 'BOGUS_LEVEL',
                            'qualityVerified': True,
                        },
                    ]
                },
            ]
        )
        seen_body: list[dict[str, Any]] = []

        def fake_post(
            _url: str,
            *,
            json: dict[str, Any],
            **kwargs: object,  # noqa: ARG001
        ) -> Any:  # noqa: ANN401
            seen_body.append(json)
            return mock_response(200, json_payload=next(pages))

        with mock.patch('requests.Session.post', side_effect=fake_post):
            live = fetch_gauges(
                cfg_live,
                (38.0, -91.0, 39.0, -90.0),
                include_non_verified=False,
                page_size=2,
            )
        assert len(live) == 2
        assert [g['severity'] for g in live] == ['DANGER', 'WARNING']
        assert seen_body[0]['includeNonQualityVerified'] is False
        assert seen_body[0]['pageSize'] == 2

        # Live severity normalization covers NO_FLOODING and UNKNOWN too.
        norm_payload = {
            'floodStatuses': [
                {
                    'gaugeId': 'gn1',
                    'gaugeLocation': {'latitude': 38.5, 'longitude': -90.5},
                    'severity': 'NO_FLOODING',
                },
                {
                    'gaugeId': 'gn2',
                    'gaugeLocation': {'latitude': 38.6, 'longitude': -90.4},
                    'severity': 'EXTREME',
                },
                {
                    'gaugeId': 'gn3',
                    'gaugeLocation': {'latitude': 38.7, 'longitude': -90.3},
                    'severity': None,
                },
            ]
        }
        with mock.patch(
            'requests.Session.post',
            return_value=mock_response(200, json_payload=norm_payload),
        ):
            norm_live = fetch_gauges(
                cfg_live, (38.0, -91.0, 39.0, -90.0), page_size=10
            )
        assert [g['severity'] for g in norm_live] == [
            'NO_FLOODING',
            'EXTREME_DANGER',
            'UNKNOWN',
        ]

    def test_fetcher_isolates_provider_errors_and_resolves_api_fallback(
        self, maas_config: MaaSConfig, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Verify provider error isolation, unconfigured warning, & fallback."""
        glofas_payload = build_glofas_forecast_payload()
        times, flows = build_daily_discharge_series(start_year=2000, n_years=15)

        def fake_get(url: str, **kwargs: object) -> Any:  # noqa: ANN401
            if 'getriverid' in str(url):
                return mock_response(200, json_payload={'river_id': _RIVER_ID})
            if 'geoglows' in str(url):
                raise requests.ConnectionError('geoglows outage')
            if 'start_date' in str(kwargs):
                return mock_response(
                    200,
                    json_payload={
                        'daily': {'time': times, 'river_discharge': flows}
                    },
                )
            return mock_response(200, json_payload=glofas_payload)

        with (
            mock.patch('requests.Session.get', side_effect=fake_get),
            caplog.at_level(logging.WARNING, logger='openhydronet.maas'),
        ):
            assert fetch_gauges(maas_config, (38.0, -91.0, 39.0, -90.0)) == []
            assert 'no FloodHub API key' in caplog.text
            reaches = resolve_reaches(
                maas_config, 38.6270, -90.1994, fallback_to_api=True
            )
            assert reaches['geoglows']['river_id'] == _RIVER_ID
            rps = fetch_return_periods(
                maas_config,
                'glofas',
                lat=38.6270,
                lon=-90.1994,
                method='gumbel',
            )
            assert rps is not None
            assert rps['return_period_2'] > 1000.0
            bundle = fetch_forecasts(
                maas_config,
                38.6270,
                -90.1994,
                models=['glofas', 'geoglows'],
                river_id=_RIVER_ID,
                use_cache=False,
            )
        assert bundle['models']['glofas']['status'] == 'live'
        assert bundle['models']['geoglows']['status'] == 'unavailable'
        assert 'outage' in bundle['models']['geoglows']['message']

    def test_fetch_forecasts_isolates_malformed_timestamps_without_caching(
        self, maas_config: MaaSConfig
    ) -> None:
        """Verify malformed provider timestamps degrade cleanly & skip cache."""
        glofas_payload = build_glofas_forecast_payload()
        for bad_time in (None, '0001-01-01T00:00:00+05:00'):
            malformed_gg = {
                'model': 'geoglows_v2',
                'available': True,
                'status': 'live',
                'river_id': _RIVER_ID,
                'data': [{'time': bad_time, 'flow_med': 1234.0}],
            }
            with (
                MaaSDataFetcher(maas_config) as fetcher,
                mock.patch.object(
                    fetcher.glofas,
                    'fetch_forecast',
                    return_value={
                        'model': 'copernicus_glofas',
                        'available': True,
                        'status': 'live',
                        'data': [
                            {
                                'time': '2026-04-01',
                                'discharge_deterministic': 2250.0,
                            }
                        ],
                    },
                ),
                mock.patch.object(
                    fetcher.glofas,
                    'fetch_reanalysis_return_periods',
                    return_value=None,
                ),
                mock.patch.object(
                    fetcher.geoglows,
                    'fetch_forecast',
                    return_value=malformed_gg,
                ),
                mock.patch.object(
                    fetcher.geoglows,
                    'fetch_retrospective_payload',
                    return_value=None,
                ),
                mock.patch(
                    'requests.Session.get',
                    return_value=mock_response(
                        200, json_payload=glofas_payload
                    ),
                ),
            ):
                bundle = fetcher.fetch_forecasts(
                    38.6270,
                    -90.1994,
                    models=['glofas', 'geoglows'],
                    river_id=_RIVER_ID,
                    use_cache=True,
                )
                cached_gg = fetcher.flood_cache.get(
                    f'geoglows_fc_v2_{_RIVER_ID}', max_age_s=3600.0
                )

            assert bundle['models']['glofas']['status'] == 'live'
            assert bundle['models']['geoglows']['status'] == 'unavailable'
            assert bundle['models']['geoglows']['available'] is False
            assert (
                'malformed' in bundle['models']['geoglows']['message'].lower()
            )
            assert 'geoglows' not in bundle['daily']
            assert 'glofas' in bundle['daily']
            assert cached_gg is None

    def test_fetcher_corrupt_cloudfront_zarr_chunk_fallback(
        self, tmp_path: Path
    ) -> None:
        """Verify corrupt CloudFront chunk falls back cleanly in fetch."""
        glofas_payload = build_glofas_forecast_payload()
        cf_cache = tmp_path / 'cf_cache'
        cf_cache.mkdir()
        np.save(
            cf_cache / 'geoglows_zarr_rivid_v1.npy',
            np.array([_RIVER_ID], dtype=np.int64),
        )
        zmeta = {
            'metadata': {
                'Qout/.zarray': {
                    'shape': [52, 2, 1],
                    'chunks': [52, 2, 1],
                    'dtype': '<f4',
                    'order': 'C',
                    'compressor': {'id': 'zlib', 'level': 1},
                },
                'Qout/.zattrs': {
                    '_ARRAY_DIMENSIONS': ['ensemble', 'time', 'rivid']
                },
                'time/.zarray': {
                    'shape': [2],
                    'chunks': [2],
                    'dtype': '<i8',
                    'order': 'C',
                    'compressor': {'id': 'zlib', 'level': 1},
                },
                'time/.zattrs': {'units': 'hours since 2026-4-1 0:00:00 UTC'},
            }
        }
        enc_t = zlib.compress(np.array([0, 6], dtype='<i8').tobytes())
        gg_rest = build_geoglows_forecast_payload()

        def cf_corrupt_get(url: str, **kwargs: object) -> Any:  # noqa: ARG001, ANN401
            u = str(url)
            if '.zmetadata' in u:
                return mock_response(200, json_payload=zmeta)
            if '/time/0' in u:
                return mock_response(200, content=enc_t)
            if '/Qout/' in u:
                return mock_response(200, content=b'corrupt-zarr-chunk')
            if 'forecaststats' in u:
                return mock_response(200, json_payload=gg_rest)
            if 'retrospectivedaily' in u:
                return mock_response(404)
            return mock_response(200, json_payload=glofas_payload)

        cf_cfg = MaaSConfig(
            cache_dir=cf_cache, river_networks_dir=tmp_path / 'nets'
        )
        with mock.patch('requests.Session.get', side_effect=cf_corrupt_get):
            cf_out = fetch_forecasts(
                cf_cfg,
                38.6270,
                -90.1994,
                models=['glofas', 'geoglows'],
                river_id=_RIVER_ID,
                use_cache=False,
            )
        assert cf_out['models']['glofas']['status'] == 'live'
        assert cf_out['models']['geoglows']['status'] == 'live'


@pytest.mark.unit
class TestMaaSCLI:
    """Tests CLI validation, credential loading, symlink/FIFO safety, wiring."""

    def test_cli_key_loading_symlink_fifo_and_validation_errors(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Verify key-file security (O_NOFOLLOW/FIFO/size) & usage errors."""
        with pytest.raises(SystemExit):
            cli.parse_args(
                _cli_argv(tmp_path, '--floodhub-api-key', 'leaked-in-cmdline')
            )

        key_file = tmp_path / 'fh.key'
        key_file.write_text('  file-secret-key \n', encoding='utf-8')
        assert cli._load_floodhub_api_key(key_file) == 'file-secret-key'  # noqa: SLF001
        monkeypatch.setenv('FLOODHUB_API_KEY', 'env-secret-key')
        assert cli._load_floodhub_api_key(None) == 'env-secret-key'  # noqa: SLF001

        for bad_argv in (
            [
                '--lat',
                '999',
                '--lon',
                '0',
                '--cache-dir',
                str(tmp_path / 'cache'),
            ],
            _cli_argv(tmp_path, '--models', 'bogus'),
            _cli_argv(tmp_path, '--timeout', 'nan'),
        ):
            assert cli.main(bad_argv) == 2
            assert 'Error:' in capsys.readouterr().err

        # Missing API key file -> exit code 1 (I/O error).
        assert (
            cli.main(
                _cli_argv(
                    tmp_path,
                    '--models',
                    'glofas',
                    '--floodhub-api-key-file',
                    str(tmp_path / 'nonexistent.key'),
                )
            )
            == 1
        )

        # Oversized key file -> exit code 2 (usage error).
        big_key = tmp_path / 'big.key'
        big_key.write_text('A' * 5000, encoding='utf-8')
        assert (
            cli.main(
                _cli_argv(
                    tmp_path,
                    '--models',
                    'glofas',
                    '--floodhub-api-key-file',
                    str(big_key),
                )
            )
            == 2
        )

        # FIFO --floodhub-api-key-file rejected cleanly without hanging.
        if hasattr(os, 'mkfifo'):
            fifo_key = tmp_path / 'key.fifo'
            os.mkfifo(fifo_key)
            assert (
                cli.main(
                    _cli_argv(
                        tmp_path,
                        '--models',
                        'glofas',
                        '--floodhub-api-key-file',
                        str(fifo_key),
                    )
                )
                == 2
            )

    def test_cli_key_file_and_output_reject_symlinks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify symlink/junction bans and `~` expansion on key & output."""
        fake_home = tmp_path / 'home'
        fake_home.mkdir()
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        home_key = fake_home / 'fh.key'
        home_key.write_text('home-secret-key\n', encoding='utf-8')
        assert cli._load_floodhub_api_key(Path('~/fh.key')) == 'home-secret-key'  # noqa: SLF001

        key_file = tmp_path / 'fh.key'
        key_file.write_text('file-secret-key\n', encoding='utf-8')
        sym_key = tmp_path / 'sym.key'
        safe_symlink(sym_key, key_file)
        assert (
            cli.main(
                _cli_argv(
                    tmp_path,
                    '--models',
                    'glofas',
                    '--floodhub-api-key-file',
                    str(sym_key),
                )
            )
            == 2
        )

        # Ancestor symlink on key file and `~` expansion on --output.
        real_key_dir = tmp_path / 'real_key_dir'
        real_key_dir.mkdir()
        nested_key = real_key_dir / 'k.key'
        nested_key.write_text('nested-secret\n', encoding='utf-8')
        sym_key_dir = tmp_path / 'sym_key_dir'
        safe_symlink(sym_key_dir, real_key_dir)
        assert (
            cli.main(
                _cli_argv(
                    tmp_path,
                    '--models',
                    'glofas',
                    '--floodhub-api-key-file',
                    str(sym_key_dir / 'k.key'),
                )
            )
            == 2
        )
        expected_out = (fake_home / 'expanded' / 'out.json').resolve()
        assert cli._validate_output_path(Path('~/expanded/out.json')) == (  # noqa: SLF001
            expected_out
        )
        monkeypatch.chdir(tmp_path)
        with mock.patch(
            'requests.Session.get',
            side_effect=lambda *_a, **_kw: mock_response(
                200, json_payload=build_glofas_forecast_payload()
            ),
        ):
            assert (
                cli.main(
                    _cli_argv(
                        tmp_path, '--models', 'glofas', '--output', '~/out.json'
                    )
                )
                == 0
            )
        assert (fake_home / 'out.json').is_file()
        assert not (tmp_path / '~').exists()

        target = tmp_path / 'victim.json'
        target.write_text('untouched', encoding='utf-8')
        sym_out = tmp_path / 'out_link.json'
        safe_symlink(sym_out, target)
        assert (
            cli.main(
                _cli_argv(
                    tmp_path, '--models', 'glofas', '--output', str(sym_out)
                )
            )
            == 2
        )
        assert target.read_text(encoding='utf-8') == 'untouched'

    def test_cli_output_non_regular_atomic_json_wiring_and_sqlite_exit(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Verify dir/FIFO --output ban, RFC-8259 JSON, wiring, & sqlite err."""
        out_dir = tmp_path / 'existing_dir'
        out_dir.mkdir()
        with pytest.raises(ValueError, match='non-regular'):
            cli._validate_output_path(out_dir)  # noqa: SLF001
        assert (
            cli.main(
                _cli_argv(
                    tmp_path, '--models', 'glofas', '--output', str(out_dir)
                )
            )
            == 2
        )
        assert 'Error:' in capsys.readouterr().err

        if hasattr(os, 'mkfifo'):
            fifo_out = tmp_path / 'out.fifo'
            os.mkfifo(fifo_out)
            with pytest.raises(ValueError, match='non-regular'):
                cli._validate_output_path(fifo_out)  # noqa: SLF001
            assert (
                cli.main(
                    _cli_argv(
                        tmp_path,
                        '--models',
                        'glofas',
                        '--output',
                        str(fifo_out),
                    )
                )
                == 2
            )
            assert 'Error:' in capsys.readouterr().err

        out_json = tmp_path / 'out.json'
        with mock.patch(
            'requests.Session.get',
            side_effect=lambda *_a, **_kw: mock_response(
                200, json_payload=build_glofas_forecast_payload()
            ),
        ):
            assert (
                cli.main(
                    _cli_argv(
                        tmp_path,
                        '--models',
                        'glofas',
                        '--output',
                        str(out_json),
                    )
                )
                == 0
            )

        def _reject_nan_const(token: str) -> Any:  # noqa: ANN401
            raise ValueError(f'Non-RFC-8259 JSON constant: {token}')

        written = json.loads(
            out_json.read_text(encoding='utf-8'),
            parse_constant=_reject_nan_const,
        )
        assert 'dataframe' not in written
        assert written['models']['glofas']['status'] == 'live'

        captured_kwargs: dict[str, Any] = {}
        captured_config: list[MaaSConfig] = []

        class _StubFetcher:
            def __init__(self, config: MaaSConfig) -> None:
                captured_config.append(config)

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def fetch_forecasts(self, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
                captured_kwargs.update(kwargs)
                return {
                    'models': {'glofas': {'status': 'live'}},
                    'dataframe': pd.DataFrame(),
                }

        with mock.patch(
            'openhydronet.maas.fetcher.MaaSDataFetcher', _StubFetcher
        ):
            rc = cli.main(
                _cli_argv(
                    tmp_path,
                    '--models',
                    'glofas',
                    '--rp-method',
                    'weibull',
                    '--glofas-reference',
                    'median',
                    '--no-cache',
                )
            )
        assert rc == 0
        assert captured_config[0].use_cache is False
        assert captured_kwargs['rp_method'] == 'weibull'
        assert captured_kwargs['glofas_reference'] == 'median'
        assert captured_kwargs['use_cache'] is False
        assert (
            json.loads(capsys.readouterr().out)['models']['glofas']['status']
            == 'live'
        )

        # sqlite3.Error exits cleanly with code 1.
        with mock.patch(
            'openhydronet.maas.fetcher.MaaSDataFetcher',
            side_effect=sqlite3.OperationalError('db locked'),
        ):
            assert cli.main(_cli_argv(tmp_path, '--models', 'glofas')) == 1
            assert 'Error: db locked' in capsys.readouterr().err
