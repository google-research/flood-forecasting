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

"""Pure data-fetching and hydrological orchestration API.

Provides `MaaSDataFetcher`, thread-safe hardened `SQLiteCache`, and top-level
functional entry points (`resolve_reaches`, `fetch_gauges`, `fetch_forecasts`,
`fetch_historical`, `fetch_return_periods`).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import logging
import math
import os
import re
import sqlite3
import stat
import threading
import time
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pandas as pd
import requests

from openhydronet.maas._io import assert_no_symlink_in_path
from openhydronet.maas.config import (
    CANONICAL_RETURN_PERIODS,
    DEFAULT_RETURN_PERIOD_METHOD,
    GLOFAS_RES_DEG,
    MAX_LAT,
    MAX_LON,
    MIN_LAT,
    MIN_LON,
    OFFICIAL_GEOGLOWS_RP_YEARS,
    MaaSConfig,
    haversine_km,
    normalize_requested_models,
    parse_finite_float,
)
from openhydronet.maas.floodhub import (
    FloodHubClient,
    normalize_floodhub_severity,
)
from openhydronet.maas.geoglows import (
    GeoGLOWSClient,
    extract_geoglows_zarr_series,
    extract_retrospective_series,
)
from openhydronet.maas.glofas import (
    DEFAULT_GLOFAS_REFERENCE,
    GloFASClient,
    describe_glofas_reference,
    extract_glofas_zarr_series,
    normalize_glofas_reference,
)
from openhydronet.maas.networks import (
    as_linkno,
    glofas_cell_center,
    load_geoglows_lookup,
    load_snap_index,
    resolve_cross_network_reaches,
    snap_floodhub_reach_from_network,
    snap_geoglows_reach_from_gpkg,
    snap_geoglows_reach_from_network,
    snap_glofas_cell_from_network,
)
from openhydronet.maas.thresholds import (
    fit_return_periods,
    format_rp_key,
    normalize_return_period_method,
    normalize_return_periods,
    thresholds_from_return_periods,
)
from openhydronet.return_periods import ReturnPeriodError
from openhydronet.utils.file_paths import is_dangerous_root
from openhydronet.utils.http import sanitize_secret_text

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

_ISO_DATE_LEN: int = 10
_MIN_VALID_YEAR: int = 1
_MAX_VALID_YEAR: int = 9999
_ISO_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_TABLE_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_SQLITE_TIMEOUT_S: float = 5.0
_SQLITE_BUSY_TIMEOUT_MS: int = int(_SQLITE_TIMEOUT_S * 1000)
_CACHE_DIR_MODE: int = 0o700
_FORECAST_CACHE_MAX_AGE_S: float = 1800.0
_GLOFAS_RP_CACHE_MAX_AGE_S: float = 90.0 * 86400.0
_GEOGLOWS_RP_CACHE_MAX_AGE_S: float = 180.0 * 86400.0
_RETROSPECTIVE_MIN_TIMEOUT_S: float = 30.0
_FETCHER_POOL_WORKERS: int = 5
_SNAP_LOAD_ERRORS = (
    ValueError,
    OSError,
    EOFError,
    zipfile.BadZipFile,
    zlib.error,
)
_GEOGLOWS_SUBDIRS: tuple[str, ...] = ('geoglows_v2', 'geoglows', '')
_GLOFAS_SUBDIRS: tuple[str, ...] = ('glofas_v4', 'glofas', '')
_FLOODHUB_SUBDIRS: tuple[str, ...] = ('floodhub', 'glofas_v4', '')
_SNAP_COORD_KEYS = ('lat', 'lon', 'upstream_area_km2', 'offset_km')
_EMPTY_THRESHOLDS: dict[str, Any] = {
    'warning_2yr': None,
    'danger_5yr': None,
    'extreme_20yr': None,
    'extreme_100yr': None,
    'source': None,
    'unit': 'm³/s',
}
_MODEL_NAMES: dict[str, str] = {
    'floodhub': 'google_floodhub',
    'glofas': 'copernicus_glofas',
    'geoglows': 'geoglows',
}
_PROVIDER_RUNTIME_ERRORS = (
    requests.RequestException,
    ReturnPeriodError,
    sqlite3.Error,
    OSError,
    ValueError,
    KeyError,
    TypeError,
    RuntimeError,
)


@dataclass(frozen=True)
class _DispatchResult:
    """Collected provider outputs from a single `fetch_forecasts` dispatch."""

    fh_fc: dict[str, Any] | None
    eff_gauge_id: str | None
    gl_fc: dict[str, Any] | None
    gl_rp: dict[str, Any] | None
    gg_fc: dict[str, Any] | None
    gg_rp: dict[str, Any] | None
    eff_river_id: int | None


def _validate_lat_lon(lat: object, lon: object) -> tuple[float, float]:
    """Validate that `(lat, lon)` are finite WGS84 coordinates."""
    if isinstance(lat, bool) or isinstance(lon, bool):
        raise TypeError('`lat` and `lon` must be finite numbers, not bool.')
    if not isinstance(lat, Real) or not isinstance(lon, Real):
        raise TypeError('`lat` and `lon` must be finite real numbers.')
    flat, flon = float(lat), float(lon)
    if not (math.isfinite(flat) and math.isfinite(flon)):
        raise ValueError(f'`lat` and `lon` must be finite: ({lat!r}, {lon!r}).')
    if not (MIN_LAT <= flat <= MAX_LAT):
        raise ValueError(f'`lat` must be in [{MIN_LAT}, {MAX_LAT}], got {flat}')
    if not (MIN_LON <= flon <= MAX_LON):
        raise ValueError(f'`lon` must be in [{MIN_LON}, {MAX_LON}], got {flon}')
    return flat, flon


def _validate_positive_int(value: object, *, label: str) -> int:
    """Validate that `value` is a strictly positive integer (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'`{label}` must be a positive integer.')
    if value < 1:
        raise ValueError(f'`{label}` must be >= 1, got {value}.')
    return value


def _validate_river_id(river_id: int | str | None) -> int | None:
    """Validate an optional explicit GEOGLOWS 9-digit LINKNO `river_id`."""
    if river_id is None:
        return None
    if (linkno := as_linkno(river_id)) is None:
        raise ValueError(
            f'Invalid GEOGLOWS river_id {river_id!r}; '
            'expected a 9-digit LINKNO integer.'
        )
    return linkno


def _normalize_retro_provider(provider: object, *, kind: str) -> str:
    """Validate a historical/return-period provider (`'glofas'|'geoglows'`)."""
    if not isinstance(provider, str):
        raise TypeError(
            f'`provider` must be a string, got {type(provider).__name__}.'
        )
    prov = provider.strip().lower()
    if prov not in ('glofas', 'geoglows'):
        raise ValueError(
            f'Unsupported {kind} provider {provider!r}; '
            "expected 'glofas' or 'geoglows'."
        )
    return prov


def _reconcile_reach_river_id(
    reach_id: int | str | None, river_id: int | str | None
) -> int | str | None:
    """Return the unified GEOGLOWS ID, rejecting conflicting arguments."""
    if reach_id is not None and river_id is not None:
        lr, lv = as_linkno(reach_id), as_linkno(river_id)
        same = (
            lr == lv
            if (lr is not None and lv is not None)
            else str(reach_id).strip() == str(river_id).strip()
        )
        if not same:
            raise ValueError(
                f'Conflicting `reach_id`={reach_id!r} and '
                f'`river_id`={river_id!r}.'
            )
    return reach_id if reach_id is not None else river_id


def _rp_cache_key(
    prefix: str,
    method: str,
    loc_key: str,
    return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
) -> str:
    """Build a canonical return-period cache key including method & RPs."""
    mkey = normalize_return_period_method(method)
    toks = sorted(
        {
            format_rp_key(t).removeprefix('return_period_')
            for t in return_periods
        },
        key=float,
    )
    return f'{prefix}_rp_{mkey}_{loc_key}_{"_".join(toks)}'


def _has_valid_record_times(payload: Mapping[str, Any]) -> bool:
    """Return True when every record in `payload['data']` has valid ISO time."""
    records = payload.get('data')
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        return False
    try:
        for rec in records:
            if not isinstance(rec, Mapping):
                return False
            _record_day(rec)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _is_live_payload(payload: Mapping[str, Any]) -> bool:
    """Return True when a provider forecast is `'live'` with valid times."""
    return payload.get('status') == 'live' and _has_valid_record_times(payload)


class SQLiteCache:
    """Thread-safe hardened SQLite key-value JSON cache (explicit `db_path`)."""

    def __init__(
        self, db_path: Path | str, table_name: str = 'flood_cache'
    ) -> None:
        """Initialize the SQLite cache bound to `db_path` and `table_name`."""
        if db_path is None:
            raise ValueError('SQLiteCache requires a non-empty `db_path`.')
        if not isinstance(db_path, (str, os.PathLike)):
            raise TypeError(f'`db_path` must be Path/str: {type(db_path)}')
        raw = os.fspath(db_path)
        if not isinstance(raw, str):
            raise TypeError('`db_path` must be a str or PathLike[str].')
        if not raw.strip() or '\x00' in raw:
            raise ValueError('SQLiteCache requires a non-empty `db_path`.')
        if (
            not isinstance(table_name, str)
            or not _TABLE_NAME_RE.fullmatch(table_name)
            or table_name.lower().startswith('sqlite_')
        ):
            raise ValueError(f'Invalid SQLite table name: {table_name!r}')
        path = Path(raw).expanduser().absolute()
        if is_dangerous_root(path.parent) or is_dangerous_root(path):
            raise ValueError(f'Unsafe SQLiteCache `db_path`: {path!r}.')
        self.db_path = path
        self.table_name = table_name
        self._lock = threading.Lock()
        self._initialized = False
        self._assert_no_symlinks()

    def _assert_no_symlinks(self) -> None:
        """Reject symlinked ancestors/files and non-regular SQLite paths."""
        assert_no_symlink_in_path(self.db_path)
        for cand in (
            self.db_path,
            *(Path(f'{self.db_path}-{s}') for s in ('wal', 'shm', 'journal')),
        ):
            try:
                st = cand.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f'Refusing symlinked cache path: {cand}')
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f'Refusing non-regular cache path: {cand}')

    def _connect(
        self, *, readonly: bool = False, immutable: bool = False
    ) -> sqlite3.Connection:
        if readonly:
            uri = self.db_path.as_uri()
            if uri.startswith('file://') and not uri.startswith('file:///'):
                uri = 'file:////' + uri.removeprefix('file://')
            suffix = '?mode=ro&immutable=1' if immutable else '?mode=ro'
            conn = sqlite3.connect(
                f'{uri}{suffix}', uri=True, timeout=_SQLITE_TIMEOUT_S
            )
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=_SQLITE_TIMEOUT_S)
        try:
            conn.execute(f'PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS}')
        except BaseException:
            conn.close()
            raise
        return conn

    def _read_row_ro_locked(
        self, cache_key: str
    ) -> tuple[object, object] | None:
        """Query one row read-only, falling back to `immutable=1` for RO WAL."""
        sql = (
            f'SELECT payload, created_at '  # noqa: S608
            f'FROM "{self.table_name}" WHERE cache_key = ?'
        )
        try:
            with closing(self._connect(readonly=True)) as conn:
                return conn.execute(sql, (cache_key,)).fetchone()
        except sqlite3.OperationalError:
            if Path(f'{self.db_path}-wal').exists():
                return None
            with closing(self._connect(readonly=True, immutable=True)) as conn:
                return conn.execute(sql, (cache_key,)).fetchone()

    def _ensure_initialized_locked(self) -> None:
        self._assert_no_symlinks()
        if self._initialized and self.db_path.exists():
            return
        existed = self.db_path.parent.exists()
        self.db_path.parent.mkdir(
            parents=True, exist_ok=True, mode=_CACHE_DIR_MODE
        )
        if not existed:
            with contextlib.suppress(OSError):
                self.db_path.parent.chmod(_CACHE_DIR_MODE)
        self._assert_no_symlinks()
        with closing(self._connect()) as conn:
            with contextlib.suppress(sqlite3.DatabaseError):
                conn.execute('PRAGMA journal_mode=WAL')
            conn.execute(
                f'CREATE TABLE IF NOT EXISTS "{self.table_name}" ('
                'cache_key TEXT PRIMARY KEY, payload TEXT, created_at REAL)'
            )
            conn.commit()
        self._initialized = True

    def get(self, cache_key: str, max_age_s: float) -> dict[str, Any] | None:
        """Read a cached JSON payload without creating or modifying the DB."""
        with self._lock:
            self._assert_no_symlinks()
            if (
                not math.isfinite(max_age_s)
                or max_age_s < 0
                or not self.db_path.exists()
            ):
                return None
            try:
                row = self._read_row_ro_locked(cache_key)
            except sqlite3.Error:
                return None
        if not row or not row[0]:
            return None
        created = parse_finite_float(row[1])
        if created is None or (time.time() - created) > max_age_s:
            return None
        with contextlib.suppress(ValueError, TypeError):
            payload = json.loads(str(row[0]))
            if isinstance(payload, dict):
                return payload
        return None

    def put(self, cache_key: str, payload: Mapping[str, Any]) -> None:
        """Persist a strict RFC-8259 JSON payload (`allow_nan=False`)."""
        serialized = json.dumps(dict(payload), allow_nan=False)
        now_ts = time.time()
        sql = (
            f'INSERT OR REPLACE INTO "{self.table_name}" '  # noqa: S608
            '(cache_key, payload, created_at) VALUES (?, ?, ?)'
        )
        with self._lock:
            for attempt in range(2):
                self._assert_no_symlinks()
                self._ensure_initialized_locked()
                try:
                    with closing(self._connect()) as conn:
                        conn.execute(sql, (cache_key, serialized, now_ts))
                        conn.commit()
                except sqlite3.OperationalError:
                    if attempt == 1:
                        raise
                    self._initialized = False
                else:
                    return

    def get_or_set(
        self,
        key: str,
        max_age_s: float,
        loader: Callable[[], dict[str, Any] | None],
        *,
        enabled: bool = True,
        accept: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any] | None:
        """Return a fresh cached value, or compute via `loader` and cache it."""
        if enabled:
            try:
                cached = self.get(key, max_age_s=max_age_s)
            except (sqlite3.Error, OSError) as exc:
                logger.warning('SQLite read failed (%r): %s', key, exc)
                cached = None
            if cached is not None and (accept is None or accept(cached)):
                return cached
        res = loader()
        if enabled and res is not None and (accept is None or accept(res)):
            try:
                self.put(key, res)
            except (sqlite3.Error, OSError) as exc:
                logger.warning('SQLite write failed (%r): %s', key, exc)
        return res


def _is_discharge_m3s_forecast(forecast: Mapping[str, Any] | None) -> bool:
    """Return True only when a FloodHub forecast reports discharge in m³/s."""
    return (
        isinstance(forecast, Mapping)
        and str(forecast.get('value_type') or '').strip() == 'discharge_m3s'
        and str(forecast.get('unit') or '').strip().upper()
        == 'CUBIC_METERS_PER_SECOND'
    )


def _record_day(record: Mapping[str, Any]) -> str:
    """Return the validated UTC `YYYY-MM-DD` date of a record's `time`."""
    if 'time' not in record:
        raise KeyError(f'Forecast record is missing a `time` field: {record!r}')
    raw_time = record['time']
    if not isinstance(raw_time, str):
        raise TypeError(
            f'Forecast record `time` must be an ISO-8601 string: {raw_time!r}'
        )
    text = raw_time.strip()
    if not _ISO_DATE_RE.match(text[:_ISO_DATE_LEN]) or (
        len(text) > _ISO_DATE_LEN and text[_ISO_DATE_LEN] not in ('T', 't', ' ')
    ):
        raise ValueError(
            f'Forecast record `time` is not an ISO-8601 timestamp: {raw_time!r}'
        )
    try:
        dt = datetime.fromisoformat(
            text[:-1] + '+00:00' if text[-1] in ('Z', 'z') else text
        )
        utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt
    except OverflowError as exc:
        raise ValueError(
            f'Forecast record `time` is out of UTC datetime range: {raw_time!r}'
        ) from exc
    return utc_dt.strftime('%Y-%m-%d')


def _record_value(record: Mapping[str, Any], key: str) -> float | None:
    """Return the finite float at `record[key]`, or `None` when missing."""
    if key not in record:
        raise KeyError(f'Forecast record is missing field {key!r}: {record!r}')
    raw = record[key]
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise TypeError(
            f'Forecast record field {key!r} must be numeric or None: {raw!r}'
        )
    val = float(raw)
    return val if math.isfinite(val) else None


def daily_series(
    records: Sequence[Mapping[str, Any]] | None, key: str
) -> dict[str, float]:
    """Aggregate (sub-)daily records into UTC daily means."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for record in records or ():
        if not isinstance(record, Mapping):
            raise TypeError(f'Expected a mapping record, got {record!r}')
        day = _record_day(record)
        if (value := _record_value(record, key)) is not None:
            sums[day] = sums.get(day, 0.0) + value
            counts[day] = counts.get(day, 0) + 1
    return {t: sums[t] / counts[t] for t in sorted(sums)}


def align_daily_series(
    daily: Mapping[str, float], dates: Sequence[str], ndigits: int = 2
) -> list[float | None]:
    """Align `{date: value}` onto `dates`; missing/non-finite become `None`."""
    return [
        round(v, ndigits)
        if (v := parse_finite_float(daily.get(day))) is not None
        else None
        for day in dates
    ]


def window_peak(
    daily: Mapping[str, float], today_str: str | None = None
) -> tuple[float | None, str | None]:
    """Return the peak finite `(value, date)` on or after `today_str`."""
    today = (
        today_str
        if today_str is not None
        else datetime.now(UTC).strftime('%Y-%m-%d')
    )
    finite = [
        (d, fv)
        for d, v in daily.items()
        if (fv := parse_finite_float(v)) is not None
    ]
    items = [(d, v) for d, v in finite if d >= today] or finite
    if not items:
        return None, None
    peak_day, peak_val = max(items, key=lambda kv: kv[1])
    return round(peak_val, 3), peak_day


def _central_series_and_peak(
    forecast: Mapping[str, Any], key: str
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute daily-mean series of `forecast['data'][key]` and peak summary."""
    series = daily_series(forecast.get('data'), key)
    peak_val, peak_date = window_peak(series)
    return series, {'peak_flow': peak_val, 'peak_date': peak_date}


def _parse_iso_date(raw: object, *, label: str) -> pd.Timestamp | None:
    """Parse an optional ISO-8601 date/`date`/`datetime` to UTC midnight."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        if pd.isna(raw):
            raise ValueError(f'Invalid `{label}`: {raw!r}.')
        try:
            dt = raw.astimezone(UTC) if raw.tzinfo is not None else raw
        except OverflowError as exc:
            raise ValueError(f'Invalid `{label}`: {raw!r}.') from exc
        return pd.Timestamp(dt.date())
    if isinstance(raw, date):
        return pd.Timestamp(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if (
            not text
            or not _ISO_DATE_RE.match(text[:_ISO_DATE_LEN])
            or (
                len(text) > _ISO_DATE_LEN
                and text[_ISO_DATE_LEN] not in ('T', 't', ' ')
            )
        ):
            raise ValueError(
                f'Invalid `{label}` {raw!r}; expected ISO-8601 YYYY-MM-DD.'
            )
        try:
            dt = datetime.fromisoformat(
                text[:-1] + '+00:00' if text[-1] in ('Z', 'z') else text
            )
            d = (dt.astimezone(UTC) if dt.tzinfo is not None else dt).date()
        except OverflowError as exc:
            raise ValueError(
                f'Invalid `{label}` {raw!r}; out of UTC datetime range.'
            ) from exc
        return pd.Timestamp(d)
    raise ValueError(
        f'Invalid `{label}` {raw!r}; expected ISO string, date, or datetime.'
    )


def _resolve_date_bounds(
    start_date: str | date | None,
    end_date: str | date | None,
    end_year: int | None,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Validate and normalize inclusive `[start_date, end_date]` bounds."""
    start_ts = _parse_iso_date(start_date, label='start_date')
    if end_date is not None:
        end_ts = _parse_iso_date(end_date, label='end_date')
    elif end_year is not None:
        if isinstance(end_year, bool) or not isinstance(end_year, int):
            raise ValueError(
                f'`end_year` must be an integer, got {end_year!r}.'
            )
        if not (_MIN_VALID_YEAR <= end_year <= _MAX_VALID_YEAR):
            raise ValueError(f'Invalid `end_year`: {end_year!r}.')
        end_ts = pd.Timestamp(date(end_year, 12, 31))
    else:
        end_ts = None
    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        raise ValueError(
            f'`start_date` ({start_ts.strftime("%Y-%m-%d")}) must be <= '
            f'`end_date` ({end_ts.strftime("%Y-%m-%d")}).'
        )
    return start_ts, end_ts


def _slice_date_range(
    series: pd.Series,
    start_ts: pd.Timestamp | None,
    end_ts: pd.Timestamp | None,
) -> pd.Series:
    """Slice a daily tz-naive UTC Series to inclusive `[start_ts, end_ts]`."""
    if series.empty or (start_ts is None and end_ts is None):
        return series
    mask = np.ones(len(series), dtype=bool)
    if start_ts is not None:
        mask &= series.index >= start_ts
    if end_ts is not None:
        mask &= series.index <= end_ts
    return series.loc[mask]


def _to_discharge_series(
    raw_times: Sequence[object], raw_values: Sequence[object]
) -> pd.Series:
    """Build a sorted tz-naive UTC daily `float64` discharge `pd.Series`."""
    n = min(len(raw_times), len(raw_values))
    if n == 0:
        return pd.Series(
            [],
            index=pd.DatetimeIndex([], dtype='datetime64[ns]'),
            name='discharge_m3s',
            dtype=np.float64,
        )
    idx = (
        pd.to_datetime(list(raw_times[:n]), utc=True, format='ISO8601')
        .tz_convert(None)
        .normalize()
    )
    vals = [
        v
        if (v := parse_finite_float(x)) is not None and v >= 0.0
        else float('nan')
        for x in raw_values[:n]
    ]
    series = pd.Series(vals, index=idx, name='discharge_m3s', dtype=np.float64)
    if series.index.isna().any():
        series = series[series.index.notna()]
    if series.index.has_duplicates:
        return series.groupby(level=0, sort=True).mean()
    return (
        series.sort_index()
        if not series.index.is_monotonic_increasing
        else series
    )


def _find_asset(
    roots: Sequence[Path], subdirs: Sequence[str], filename: str
) -> Path | None:
    """Return the first existing file under `roots`/`subdirs`/`filename`."""
    for root in dict.fromkeys(roots):
        for sub in subdirs:
            if (cand := root / sub / filename).is_file():
                return cand
    return None


def _load_opt_snap(
    roots: Sequence[Path], subdirs: Sequence[str], filename: str
) -> dict[str, Any] | None:
    """Load the first matching snap index NPZ under `roots`/`subdirs`."""
    p = _find_asset(roots, subdirs, filename)
    if p is None:
        return None
    try:
        return load_snap_index(p)
    except _SNAP_LOAD_ERRORS as exc:
        logger.warning('Skipping corrupt snap index %s: %s', p, exc)
        return None


def _clean_gauge_id(gauge_id: str | None) -> str | None:
    """Validate and strip an optional FloodHub `gauge_id`."""
    if gauge_id is None:
        return None
    if not isinstance(gauge_id, str):
        raise TypeError('`gauge_id` must be a string or None.')
    return gauge_id.strip() or None


def _make_geoglows_snapper(
    gg_net: Mapping[str, Any] | None,
    gpkg: Path | None,
    attrs: Path | None,
) -> Callable[..., dict[str, Any] | None]:
    """Return a GEOGLOWS reach snapper with GPKG fallback & error guard."""

    def _snap_gg(
        qlat: float,
        qlon: float,
        area: float,
        *,
        area_range: tuple[float, float] | None = None,
        radius_deg: float | None = None,
    ) -> dict[str, Any] | None:
        kw: dict[str, Any] = {'area_range': area_range}
        if radius_deg is not None:
            kw['radius_deg'] = radius_deg
        hit = snap_geoglows_reach_from_network(gg_net, qlat, qlon, area, **kw)
        if hit is not None or not (gpkg and attrs):
            return hit
        try:
            lookup = load_geoglows_lookup(attrs)
        except (*_SNAP_LOAD_ERRORS, KeyError) as exc:
            logger.warning(
                'Skipping corrupt GEOGLOWS attributes index %s: %s',
                attrs,
                exc,
            )
            return None
        return snap_geoglows_reach_from_gpkg(
            gpkg, lookup, qlat, qlon, area, **kw
        )

    return _snap_gg


def _lookup_geoglows_snap(
    gg_net: Mapping[str, Any] | None,
    linkno: int,
    probe_lat: float,
    probe_lon: float,
) -> dict[str, Any] | None:
    """Look up an explicit GEOGLOWS `LINKNO` in a loaded snap index."""
    if gg_net is None or not gg_net.keys() >= {
        'reach_linkno',
        'reach_lat',
        'reach_lon',
    }:
        return None
    matches = np.flatnonzero(gg_net['reach_linkno'] == linkno)
    if not matches.size:
        return None
    idx = int(matches[0])
    rlat = parse_finite_float(gg_net['reach_lat'][idx])
    rlon = parse_finite_float(gg_net['reach_lon'][idx])
    area = (
        parse_finite_float(gg_net['reach_area'][idx])
        if 'reach_area' in gg_net
        else None
    )
    offset = (
        round(haversine_km(probe_lat, probe_lon, rlat, rlon), 2)
        if rlat is not None and rlon is not None
        else None
    )
    return {
        'river_id': linkno,
        'lat': round(rlat, 4) if rlat is not None else None,
        'lon': round(rlon, 4) if rlon is not None else None,
        'upstream_area_km2': round(area, 1) if area is not None else None,
        'offset_km': offset,
    }


def _unavailable_model_payload(
    provider: str, message: str, **extra: object
) -> dict[str, Any]:
    """Build a consistent unavailable-provider payload for `models`."""
    payload: dict[str, Any] = {
        'model': _MODEL_NAMES[provider],
        'available': False,
        'status': 'unavailable',
        'data': [],
        'message': message,
    }
    if provider in ('glofas', 'geoglows'):
        payload.update(ensemble_members={}, return_periods=None)
    payload.update(extra)
    return payload


def _attach_probe_distance(
    payload: Mapping[str, Any],
    probe_lat: float,
    probe_lon: float,
    fallback_dist_km: float | None = None,
) -> dict[str, Any]:
    """Return a copy of a FloodHub payload with probe-relative `distance_km`."""
    loc = payload.get('gauge_location')
    glat = (
        parse_finite_float(loc.get('lat')) if isinstance(loc, Mapping) else None
    )
    glon = (
        parse_finite_float(loc.get('lon')) if isinstance(loc, Mapping) else None
    )
    dist = (
        round(haversine_km(probe_lat, probe_lon, glat, glon), 2)
        if glat is not None and glon is not None
        else fallback_dist_km
    )
    return {**payload, 'distance_km': dist}


def _select_bundle_thresholds(
    fh_fc: Mapping[str, Any] | None,
    gl_rp: Mapping[str, Any] | None,
    gg_rp: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Select the primary m³/s flood threshold ladder for a forecast bundle."""
    fh_th = (fh_fc or {}).get('thresholds') or {}
    fh_warn = parse_finite_float(fh_th.get('warning_2yr'))
    if (
        (fh_fc or {}).get('status') == 'live'
        and _is_discharge_m3s_forecast(fh_fc)
        and fh_warn is not None
        and fh_warn > 0.0
    ):
        return {
            **_EMPTY_THRESHOLDS,
            'warning_2yr': fh_warn,
            'danger_5yr': fh_th.get('danger_5yr'),
            'extreme_20yr': fh_th.get('extreme_20yr'),
            'source': 'Google FloodHub gauge model thresholds',
        }
    for rp, src in (
        (gl_rp, 'Copernicus GloFAS v4 reanalysis'),
        (gg_rp, 'GEOGLOWS v2'),
    ):
        if rp is not None and (
            th := thresholds_from_return_periods(
                rp, str(rp.get('source') or src)
            )
        ):
            return th
    return dict(_EMPTY_THRESHOLDS)


def _build_aligned_dataframe(
    aligned: Mapping[str, Sequence[float | None]], dates: Sequence[str]
) -> pd.DataFrame:
    """Build a strictly float64 DataFrame (`np.nan` for missing values)."""
    if not dates:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            model: np.array(
                [np.nan if v is None else float(v) for v in series],
                dtype=np.float64,
            )
            for model, series in aligned.items()
        },
        index=pd.to_datetime(dates),
    )


class MaaSDataFetcher:
    """Backend fetcher for multi-model flood forecasts and return periods."""

    def __init__(self, config: MaaSConfig) -> None:
        """Initialize provider clients and SQLite cache."""
        if not isinstance(config, MaaSConfig):
            raise TypeError('MaaSDataFetcher requires a `MaaSConfig`.')
        self.config = config
        t, cdir = config.http_timeout_s, config.cache_dir
        self.floodhub = FloodHubClient(
            api_key=config.floodhub_api_key,
            base_url=config.floodhub_base_url,
            timeout_s=t,
            cache_dir=cdir,
        )
        self.glofas = GloFASClient(base_url=config.glofas_base_url, timeout_s=t)
        self.geoglows = GeoGLOWSClient(
            base_url=config.geoglows_base_url, timeout_s=t, cache_dir=cdir
        )
        self.flood_cache = SQLiteCache(cdir / 'maas_flood_cache.sqlite')
        self._state_lock = threading.Lock()
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._closed = False

    def _ensure_open(self) -> None:
        """Raise `RuntimeError` when this fetcher has already been closed."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError('MaaSDataFetcher is closed.')

    def _get_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        """Return the worker pool, creating it lazily on first forecast call."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError('MaaSDataFetcher is closed.')
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_FETCHER_POOL_WORKERS,
                    thread_name_prefix='maas-fetcher',
                )
            return self._executor

    def close(self) -> None:
        """Shut down worker pool and close all provider HTTP sessions."""
        with self._state_lock:
            self._closed = True
            executor, self._executor = self._executor, None
        with contextlib.ExitStack() as stack:
            stack.callback(self.geoglows.close)
            stack.callback(self.glofas.close)
            stack.callback(self.floodhub.close)
            if executor is not None:
                stack.callback(executor.shutdown, wait=True)

    def __enter__(self) -> Self:
        """Enter context manager and return self."""
        return self

    def __exit__(self, *_: object) -> None:
        """Shut down worker pool and close provider HTTP sessions on exit."""
        self.close()

    def _search_roots(self) -> tuple[Path, ...]:
        """Return deduplicated network/cache search roots in priority order."""
        return tuple(
            dict.fromkeys(
                (self.config.river_networks_dir, self.config.cache_dir)
            )
        )

    def resolve_reaches(  # noqa: PLR0913
        self,
        lat: float,
        lon: float,
        *,
        upstream_area_km2: float | str | None = None,
        network: str | None = None,
        gauge_id: str | None = None,
        river_id: int | str | None = None,
        reach_id: str | None = None,
        fallback_to_api: bool = False,
    ) -> dict[str, Any]:
        """Resolve and snap `(lat, lon)` across FloodHub, GloFAS, & GEOGLOWS."""
        self._ensure_open()
        flat, flon = _validate_lat_lon(lat, lon)
        explicit_linkno = _validate_river_id(river_id)
        cleaned_gid = _clean_gauge_id(gauge_id)
        cleaned_reach_id = (
            str(reach_id).strip() or None if reach_id is not None else None
        )
        gl_lat, gl_lon = glofas_cell_center(flat, flon)
        up_area = parse_finite_float(upstream_area_km2)
        roots = self._search_roots()

        gl_net = _load_opt_snap(roots, _GLOFAS_SUBDIRS, 'glofas_network_v1.npz')
        fh_net = _load_opt_snap(
            roots, _FLOODHUB_SUBDIRS, 'floodhub_network_v1.npz'
        )
        gg_net = _load_opt_snap(
            roots, _GEOGLOWS_SUBDIRS, 'geoglows_network_v1.npz'
        )
        gpkg = _find_asset(
            roots, _GEOGLOWS_SUBDIRS, 'global_streams_simplified.gpkg'
        )
        attrs = _find_asset(roots, _GEOGLOWS_SUBDIRS, 'geoglows_attrs_v1.npz')

        explicit_gg_snap = (
            _lookup_geoglows_snap(gg_net, explicit_linkno, flat, flon)
            if explicit_linkno is not None
            else None
        )
        if up_area is None or up_area <= 0.0:
            explicit_area = (
                parse_finite_float(explicit_gg_snap.get('upstream_area_km2'))
                if explicit_gg_snap is not None
                else None
            )
            if explicit_area is not None and explicit_area > 0.0:
                up_area = explicit_area
            else:
                up_area = self._infer_upstream_area(
                    flat, flon, network, fh_net, gg_net, gl_net
                )
        cross_snap: dict[str, Any] | None = None
        if up_area is not None and up_area > 0.0:
            cross_snap = resolve_cross_network_reaches(
                flat,
                flon,
                up_area,
                glofas_net=gl_net,
                geoglows_net=gg_net,
                floodhub_net=fh_net,
                network=network,
                river_id=explicit_linkno,
                gauge_id=cleaned_gid,
                reach_id=cleaned_reach_id,
                snap_geoglows_fn=_make_geoglows_snapper(gg_net, gpkg, attrs),
            )

        snaps = cross_snap or {}
        gl_snap, fh_snap, gg_snap = (
            snaps.get('glofas') or {},
            snaps.get('floodhub') or {},
            snaps.get('geoglows') or {},
        )
        gg_snap_raw = snaps.get('geoglows')
        if explicit_linkno is not None:
            gg_snap_raw = explicit_gg_snap
            gg_snap = gg_snap_raw or {}
        if gl_snap.get('lat') is not None and gl_snap.get('lon') is not None:
            gl_lat, gl_lon = float(gl_snap['lat']), float(gl_snap['lon'])
        fh_rid = cleaned_reach_id or (
            str(fh_snap['reach_id']) if fh_snap.get('reach_id') else None
        )
        eff_rid = (
            explicit_linkno
            if explicit_linkno is not None
            else (
                int(gg_snap['river_id'])
                if gg_snap.get('river_id') is not None
                else None
            )
        )
        if eff_rid is None and fallback_to_api:
            eff_rid = self.geoglows.fetch_river_id(flat, flon)
        t_area = snaps.get('target_area_km2')
        return {
            'probe': {
                'lat': flat,
                'lon': flon,
                'network': network,
                'upstream_area_km2': up_area if t_area is None else t_area,
            },
            'floodhub': {
                'gauge_id': cleaned_gid or fh_snap.get('gauge_id'),
                'reach_id': fh_rid,
                **{k: fh_snap.get(k) for k in _SNAP_COORD_KEYS},
                'snap': snaps.get('floodhub'),
            },
            'glofas': {
                'cell_center_lat': gl_lat,
                'cell_center_lon': gl_lon,
                'resolution_deg': GLOFAS_RES_DEG,
                'upstream_area_km2': gl_snap.get('upstream_area_km2'),
                'offset_cells': gl_snap.get('offset_cells'),
                'snap': snaps.get('glofas'),
            },
            'geoglows': {
                'river_id': eff_rid,
                **{k: gg_snap.get(k) for k in _SNAP_COORD_KEYS},
                'snap': gg_snap_raw,
            },
        }

    @staticmethod
    def _infer_upstream_area(  # noqa: PLR0913, PLR0917
        lat: float,
        lon: float,
        network: str | None,
        fh_net: Mapping[str, Any] | None,
        gg_net: Mapping[str, Any] | None,
        gl_net: Mapping[str, Any] | None,
    ) -> float | None:
        """Infer target upstream drainage area from available snap indices."""
        snappers: dict[
            str, tuple[Callable[..., dict[str, Any] | None], Any]
        ] = {
            'floodhub': (snap_floodhub_reach_from_network, fh_net),
            'geoglows': (snap_geoglows_reach_from_network, gg_net),
            'glofas': (snap_glofas_cell_from_network, gl_net),
        }
        norm = network.strip().lower() if isinstance(network, str) else None
        first = norm if norm in snappers else 'glofas'
        for key in (first, *(k for k in snappers if k != first)):
            fn, net = snappers[key]
            hit = fn(net, lat, lon, None)
            val = (
                parse_finite_float(hit.get('upstream_area_km2'))
                if hit
                else None
            )
            if val is not None and val > 0.0:
                return val
        return None

    def fetch_gauges(
        self,
        bbox: tuple[float, float, float, float],
        *,
        include_non_verified: bool = True,
        page_size: int = 500,
    ) -> list[dict[str, Any]]:
        """Fetch FloodHub gauges in `(min_lat, min_lon, max_lat, max_lon)`."""
        self._ensure_open()
        limit = _validate_positive_int(page_size, label='page_size')
        min_lat, min_lon = _validate_lat_lon(bbox[0], bbox[1])
        max_lat, max_lon = _validate_lat_lon(bbox[2], bbox[3])
        if self.config.use_cache:
            cached = self.floodhub.query_cached_gauges_bbox(
                min_lat=min_lat,
                min_lon=min_lon,
                max_lat=max_lat,
                max_lon=max_lon,
                limit=limit,
                include_non_verified=include_non_verified,
            )
            if cached is not None:
                if len(cached) >= limit:
                    logger.info(
                        'FloodHub cached gauge query reached page_size=%d '
                        'limit; additional gauges in bbox may be truncated.',
                        limit,
                    )
                return cached[:limit]
        if not self.config.floodhub_api_key:
            logger.warning(
                'fetch_gauges returning []: no FloodHub API key configured '
                '(pass MaaSConfig(floodhub_api_key=...)) and no cached '
                'FloodHub gauge catalog available in %s.',
                self.config.cache_dir,
            )
            return []
        live = self.floodhub.search_gauges_bbox(
            min_lat=min_lat,
            min_lon=min_lon,
            max_lat=max_lat,
            max_lon=max_lon,
            page_size=limit,
            include_non_verified=include_non_verified,
        )
        if len(live) > limit:
            logger.info(
                'FloodHub live gauge query truncated from %d to page_size=%d.',
                len(live),
                limit,
            )
        return [
            {
                **row,
                'severity': normalize_floodhub_severity(row.get('severity')),
            }
            for row in live[:limit]
        ]

    def fetch_historical(  # noqa: PLR0913
        self,
        provider: str,
        *,
        lat: float | None = None,
        lon: float | None = None,
        reach_id: int | str | None = None,
        river_id: int | str | None = None,
        start_date: str | date | None = '1984-01-01',
        end_date: str | date | None = None,
        end_year: int | None = None,
        zarr_path: Path | None = None,
        step_index: int | None = None,
        member_index: int | None = None,
        ensemble_index: int | None = None,
    ) -> pd.Series:
        """Fetch tz-naive UTC daily historical discharge `pd.Series` (m³/s)."""
        self._ensure_open()
        prov = _normalize_retro_provider(provider, kind='historical')
        eff_rid = _reconcile_reach_river_id(reach_id, river_id)
        start_ts, end_ts = _resolve_date_bounds(start_date, end_date, end_year)

        if prov == 'glofas':
            if lat is None or lon is None:
                raise ValueError(
                    "`fetch_historical` for 'glofas' requires `lat` and `lon`."
                )
            flat, flon = _validate_lat_lon(lat, lon)
            if zarr_path is not None:
                recs = extract_glofas_zarr_series(
                    Path(zarr_path),
                    flat,
                    flon,
                    step_index=step_index,
                    member_index=member_index,
                )
                series = _to_discharge_series(
                    [r['time'] for r in recs],
                    [r.get('discharge') for r in recs],
                )
                return _slice_date_range(series, start_ts, end_ts)
            clat, clon = glofas_cell_center(flat, flon)
            gl_start = (
                start_ts.strftime('%Y-%m-%d')
                if start_ts is not None
                else '1984-01-01'
            )
            gl_end = end_ts.strftime('%Y-%m-%d') if end_ts is not None else None
            payload = self.glofas.fetch_reanalysis_payload(
                clat, clon, start_date=gl_start, end_date=gl_end
            )
            daily = payload.get('daily') if isinstance(payload, Mapping) else {}
            daily = daily if isinstance(daily, Mapping) else {}
            series = _to_discharge_series(
                daily.get('time') or (), daily.get('river_discharge') or ()
            )
            return _slice_date_range(series, start_ts, end_ts)

        if (rid := as_linkno(eff_rid)) is None:
            raise ValueError(
                "`fetch_historical` for 'geoglows' requires a 9-digit "
                '`river_id` or `reach_id`.'
            )
        if zarr_path is not None:
            recs = extract_geoglows_zarr_series(
                Path(zarr_path), rid, ensemble_index=ensemble_index
            )
            series = _to_discharge_series(
                [r['time'] for r in recs], [r.get('discharge') for r in recs]
            )
            return _slice_date_range(series, start_ts, end_ts)
        timeout = max(self.config.http_timeout_s, _RETROSPECTIVE_MIN_TIMEOUT_S)
        payload = self.geoglows.fetch_retrospective_payload(
            rid, timeout_s=timeout
        )
        extracted = extract_retrospective_series(payload, rid)
        series = _to_discharge_series(*(extracted or ((), ())))
        return _slice_date_range(series, start_ts, end_ts)

    def _fetch_glofas_rp(
        self,
        clat: float,
        clon: float,
        method_key: str,
        rps: tuple[float, ...],
        *,
        use_cache: bool,
    ) -> dict[str, Any] | None:
        """Fetch or cache GloFAS reanalysis return periods."""
        key = _rp_cache_key('glofas', method_key, f'{clat:.3f}_{clon:.3f}', rps)
        return self.flood_cache.get_or_set(
            key,
            _GLOFAS_RP_CACHE_MAX_AGE_S,
            lambda: self.glofas.fetch_reanalysis_return_periods(
                clat, clon, method=method_key, return_periods=rps
            ),
            enabled=use_cache,
        )

    def _fetch_geoglows_rp(
        self,
        rid: int,
        method_key: str,
        rps: tuple[float, ...],
        *,
        use_cache: bool,
    ) -> dict[str, Any] | None:
        """Fetch or cache GEOGLOWS return periods respecting `method_key`."""
        rp_key = _rp_cache_key('geoglows', method_key, str(rid), rps)
        use_official = method_key == 'gumbel' and all(
            t.is_integer() and int(t) in OFFICIAL_GEOGLOWS_RP_YEARS for t in rps
        )
        expected = frozenset(format_rp_key(t) for t in rps)
        timeout = max(self.config.http_timeout_s, _RETROSPECTIVE_MIN_TIMEOUT_S)

        def _load() -> dict[str, Any] | None:
            if use_official:
                official = self.geoglows.fetch_return_periods(rid)
                if official is not None and all(
                    parse_finite_float(official.get(k)) is not None
                    for k in expected
                ):
                    return {
                        k: v
                        for k, v in official.items()
                        if not str(k).startswith('return_period_')
                        or k in expected
                    }
            return self.geoglows.fetch_retrospective_return_periods(
                rid, method=method_key, return_periods=rps, timeout_s=timeout
            )

        return self.flood_cache.get_or_set(
            rp_key, _GEOGLOWS_RP_CACHE_MAX_AGE_S, _load, enabled=use_cache
        )

    def fetch_return_periods(  # noqa: PLR0913
        self,
        provider: str,
        *,
        lat: float | None = None,
        lon: float | None = None,
        reach_id: int | str | None = None,
        river_id: int | str | None = None,
        method: str = DEFAULT_RETURN_PERIOD_METHOD,
        return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
        historical_series: pd.Series | Sequence[float] | None = None,
        use_cache: bool | None = None,
    ) -> dict[str, Any] | None:
        """Compute or fetch return-period discharge thresholds in m³/s."""
        self._ensure_open()
        prov = _normalize_retro_provider(provider, kind='return-period')
        mkey = normalize_return_period_method(method)
        norm_rps = normalize_return_periods(return_periods)
        eff_rid = _reconcile_reach_river_id(reach_id, river_id)
        eff_cache = (
            self.config.use_cache if use_cache is None else bool(use_cache)
        )
        if historical_series is not None:
            return fit_return_periods(
                historical_series, method=mkey, return_periods=norm_rps
            )
        if prov == 'glofas':
            if lat is None or lon is None:
                raise ValueError(
                    "`fetch_return_periods` for 'glofas' requires `lat` & `lon`"
                )
            clat, clon = glofas_cell_center(*_validate_lat_lon(lat, lon))
            return self._fetch_glofas_rp(
                clat, clon, mkey, norm_rps, use_cache=eff_cache
            )
        if (rid := as_linkno(eff_rid)) is None:
            raise ValueError(
                "`fetch_return_periods` for 'geoglows' requires a 9-digit "
                '`river_id` or `reach_id`.'
            )
        return self._fetch_geoglows_rp(rid, mkey, norm_rps, use_cache=eff_cache)

    @staticmethod
    def _run_safe[T](label: str, fn: Callable[[], T]) -> T | None:
        """Execute a provider helper, logging and isolating runtime errors."""
        try:
            return fn()
        except _PROVIDER_RUNTIME_ERRORS as exc:
            logger.warning('%s failed: %s', label, exc)
            return None

    def _run_cached_forecast_task(  # noqa: PLR0913
        self,
        provider: str,
        label: str,
        cache_key: str,
        loader: Callable[[], dict[str, Any]],
        *,
        use_cache: bool,
        unavailable_msg: str,
        **extra: object,
    ) -> dict[str, Any]:
        """Fetch/cache a provider forecast with per-provider error isolation."""
        try:
            res = self.flood_cache.get_or_set(
                cache_key,
                _FORECAST_CACHE_MAX_AGE_S,
                loader,
                enabled=use_cache,
                accept=_is_live_payload,
            )
        except _PROVIDER_RUNTIME_ERRORS as exc:
            logger.warning('%s forecast failed: %s', label, exc)
            return _unavailable_model_payload(
                provider, f'{label} forecast failed: {exc}', **extra
            )
        if res is None:
            return _unavailable_model_payload(
                provider, f'{label} forecast unavailable.', **extra
            )
        if not res.get('available') and 'message' not in res:
            return {**res, 'message': unavailable_msg}
        return res

    def _run_floodhub_task(
        self,
        probe_lat: float,
        probe_lon: float,
        *,
        eff_gauge_id: str | None,
        target_area_km2: float | None,
        use_cache: bool,
    ) -> tuple[dict[str, Any], str | None]:
        """Fetch/cache FloodHub forecast without caching probe `distance_km`."""

        def _unavail(
            msg: str, g: str | None = None
        ) -> tuple[dict[str, Any], str | None]:
            return _unavailable_model_payload('floodhub', msg, gauge_id=g), g

        if not self.config.floodhub_api_key:
            return _unavail(
                'FloodHub API key not configured (in Python, pass '
                'MaaSConfig(floodhub_api_key=...); in the fetch-maas-forecast '
                'CLI, set FLOODHUB_API_KEY or --floodhub-api-key-file).',
                eff_gauge_id,
            )
        gid, meta, dist = eff_gauge_id, None, None
        try:
            if not gid:
                gid, meta, dist = self.floodhub.find_nearest_gauge(
                    probe_lat, probe_lon, target_area_km2=target_area_km2
                )
            if not gid:
                return _unavail('No FloodHub gauge found near location.')

            def _load_fh() -> dict[str, Any]:
                out = self.floodhub.enrich_forecast_status(
                    gid, self.floodhub.fetch_forecast(gid), gauge_meta=meta
                )
                out.pop('distance_km', None)
                return out

            cached = self.flood_cache.get_or_set(
                f'floodhub_fc_{gid}',
                _FORECAST_CACHE_MAX_AGE_S,
                _load_fh,
                enabled=use_cache,
                accept=_is_live_payload,
            )
            if cached is None:
                return _unavail('FloodHub forecast unavailable.', gid)
            return _attach_probe_distance(
                cached, probe_lat, probe_lon, dist
            ), gid
        except _PROVIDER_RUNTIME_ERRORS as exc:
            msg = sanitize_secret_text(str(exc), self.config.floodhub_api_key)
            logger.warning('FloodHub forecast failed for %s: %s', gid, msg)
            return _unavail(f'FloodHub forecast failed: {msg}', gid)

    def _submit_geoglows(
        self,
        ex: concurrent.futures.ThreadPoolExecutor,
        rid: int,
        rp_method_key: str,
        norm_rps: tuple[float, ...],
        *,
        use_cache: bool,
    ) -> tuple[
        concurrent.futures.Future[dict[str, Any]],
        concurrent.futures.Future[dict[str, Any] | None],
    ]:
        """Submit GEOGLOWS forecast and return-period futures for `rid`."""
        return (
            ex.submit(
                self._run_cached_forecast_task,
                'geoglows',
                'GEOGLOWS',
                f'geoglows_fc_v2_{rid}',
                lambda: self.geoglows.fetch_forecast(rid),
                use_cache=use_cache,
                unavailable_msg=f'GEOGLOWS unavailable (river_id={rid}).',
                river_id=rid,
            ),
            ex.submit(
                self._run_safe,
                f'GEOGLOWS RPs ({rid})',
                lambda: self._fetch_geoglows_rp(
                    rid, rp_method_key, norm_rps, use_cache=use_cache
                ),
            ),
        )

    def _dispatch_provider_tasks(  # noqa: PLR0913, PLR0917
        self,
        flat: float,
        flon: float,
        req_models: Sequence[str],
        reaches: Mapping[str, Any],
        forecast_days: int,
        rp_method_key: str,
        norm_rps: tuple[float, ...],
        *,
        use_cache: bool,
    ) -> _DispatchResult:
        """Submit active provider tasks flatly onto the worker pool."""
        ex = self._get_executor()
        gl_lat = float(reaches['glofas']['cell_center_lat'])
        gl_lon = float(reaches['glofas']['cell_center_lon'])
        eff_gid: str | None = reaches['floodhub'].get('gauge_id')
        eff_rid: int | None = reaches['geoglows'].get('river_id')

        f_fh = (
            ex.submit(
                self._run_floodhub_task,
                flat,
                flon,
                eff_gauge_id=eff_gid,
                target_area_km2=reaches['probe'].get('upstream_area_km2'),
                use_cache=use_cache,
            )
            if 'floodhub' in req_models
            else None
        )
        f_gl_fc = f_gl_rp = f_gg_fc = f_gg_rp = f_gg_rid = None
        if 'glofas' in req_models:
            f_gl_fc = ex.submit(
                self._run_cached_forecast_task,
                'glofas',
                'GloFAS',
                f'glofas_fc_v2_{gl_lat:.3f}_{gl_lon:.3f}_{forecast_days}d',
                lambda: self.glofas.fetch_forecast(
                    gl_lat, gl_lon, forecast_days=forecast_days
                ),
                use_cache=use_cache,
                unavailable_msg='GloFAS forecast unavailable for this cell.',
                lat=gl_lat,
                lon=gl_lon,
            )
            f_gl_rp = ex.submit(
                self._run_safe,
                f'GloFAS RPs ({gl_lat:.3f}, {gl_lon:.3f})',
                lambda: self._fetch_glofas_rp(
                    gl_lat, gl_lon, rp_method_key, norm_rps, use_cache=use_cache
                ),
            )
        if 'geoglows' in req_models:
            if eff_rid is not None:
                f_gg_fc, f_gg_rp = self._submit_geoglows(
                    ex, eff_rid, rp_method_key, norm_rps, use_cache=use_cache
                )
            else:
                f_gg_rid = ex.submit(
                    self._run_safe,
                    f'GEOGLOWS river ID ({flat:.4f}, {flon:.4f})',
                    lambda: self.geoglows.fetch_river_id(flat, flon),
                )
        if f_gg_rid is not None and (eff_rid := f_gg_rid.result()) is not None:
            f_gg_fc, f_gg_rp = self._submit_geoglows(
                ex, eff_rid, rp_method_key, norm_rps, use_cache=use_cache
            )
        fh_fc, eff_gid = f_fh.result() if f_fh is not None else (None, eff_gid)
        return _DispatchResult(
            fh_fc=fh_fc,
            eff_gauge_id=eff_gid,
            gl_fc=f_gl_fc.result() if f_gl_fc else None,
            gl_rp=f_gl_rp.result() if f_gl_rp else None,
            gg_fc=f_gg_fc.result() if f_gg_fc else None,
            gg_rp=f_gg_rp.result() if f_gg_rp else None,
            eff_river_id=eff_rid,
        )

    @staticmethod
    def _assemble_models_and_daily(
        req_models: Sequence[str],
        res: _DispatchResult,
        reaches: Mapping[str, Any],
        gl_ref: Mapping[str, Any],
    ) -> tuple[
        dict[str, dict[str, Any]],
        dict[str, dict[str, float]],
        dict[str, dict[str, Any]],
    ]:
        """Build `models`, `daily` (m³/s discharge only), and `peaks`."""
        gl = reaches['glofas']
        specs = (
            (
                'floodhub',
                res.fh_fc,
                None,
                'No FloodHub gauge available.',
                {'gauge_id': res.eff_gauge_id},
                'discharge',
            ),
            (
                'glofas',
                res.gl_fc,
                res.gl_rp,
                'GloFAS forecast unavailable.',
                {
                    'lat': float(gl['cell_center_lat']),
                    'lon': float(gl['cell_center_lon']),
                },
                str(gl_ref['field']),
            ),
            (
                'geoglows',
                res.gg_fc,
                res.gg_rp,
                'No GEOGLOWS reach resolved.',
                {'river_id': res.eff_river_id},
                'flow_med',
            ),
        )
        models_out: dict[str, dict[str, Any]] = {}
        daily_central: dict[str, dict[str, float]] = {}
        peaks: dict[str, dict[str, Any]] = {}
        for prov, fc, rp, msg, extra, fkey in specs:
            if prov not in req_models:
                continue
            out = (
                _unavailable_model_payload(prov, msg, **extra)
                if fc is None
                else (
                    fc if prov == 'floodhub' else {**fc, 'return_periods': rp}
                )
            )
            models_out[prov] = out
            if (
                out.get('available')
                and out.get('data')
                and (prov != 'floodhub' or _is_discharge_m3s_forecast(out))
            ):
                try:
                    series, peak = _central_series_and_peak(out, fkey)
                except (ValueError, TypeError, KeyError) as exc:
                    logger.warning(
                        '%s daily aggregation failed (malformed forecast '
                        'payload): %s',
                        prov,
                        exc,
                    )
                    rp_extra = (
                        {'return_periods': rp}
                        if prov in ('glofas', 'geoglows')
                        else {}
                    )
                    models_out[prov] = _unavailable_model_payload(
                        prov,
                        f'{prov} forecast payload malformed: {exc}',
                        **extra,
                        **rp_extra,
                    )
                    continue
                daily_central[prov], peaks[prov] = series, peak
                if prov == 'glofas':
                    peaks[prov]['reference'] = gl_ref['key']
        return models_out, daily_central, peaks

    @staticmethod
    def _annotate_reaches_status(
        reaches: dict[str, Any],
        models_output: Mapping[str, Mapping[str, Any]],
        res: _DispatchResult,
        eff_reach_id: str | None,
    ) -> None:
        """Update resolved IDs, coordinates (0.0-safe), and statuses."""
        fh = reaches['floodhub']
        fh_loc = (res.fh_fc or {}).get('gauge_location') or {}
        fh_dist = (res.fh_fc or {}).get('distance_km')
        patches: dict[str, dict[str, Any]] = {
            'floodhub': {
                'gauge_id': res.eff_gauge_id,
                'reach_id': eff_reach_id,
                'lat': fh_loc.get('lat')
                if fh.get('lat') is None
                else fh['lat'],
                'lon': fh_loc.get('lon')
                if fh.get('lon') is None
                else fh['lon'],
                'distance_km': (
                    fh.get('offset_km') if fh_dist is None else fh_dist
                ),
            },
            'glofas': {},
            'geoglows': {'river_id': res.eff_river_id},
        }
        for prov, patch in patches.items():
            mod = models_output.get(prov)
            reaches[prov] = {
                **reaches[prov],
                **patch,
                'status': mod.get('status') if mod is not None else None,
            }

    def fetch_forecasts(  # noqa: PLR0913
        self,
        lat: float,
        lon: float,
        *,
        models: Sequence[str] | None = None,
        gauge_id: str | None = None,
        river_id: int | str | None = None,
        reach_id: str | None = None,
        upstream_area_km2: float | str | None = None,
        network: str | None = None,
        glofas_reference: str = DEFAULT_GLOFAS_REFERENCE,
        forecast_days: int = 15,
        rp_method: str = DEFAULT_RETURN_PERIOD_METHOD,
        return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
        use_cache: bool | None = None,
    ) -> dict[str, Any]:
        """Fetch and align multi-model forecasts, reaches, & return periods."""
        self._ensure_open()
        t0 = time.monotonic()
        flat, flon = _validate_lat_lon(lat, lon)
        explicit_linkno = _validate_river_id(river_id)
        req_models = normalize_requested_models(models)
        ref_key = normalize_glofas_reference(glofas_reference)
        gl_ref = describe_glofas_reference(ref_key)
        eff_days = _validate_positive_int(forecast_days, label='forecast_days')
        rp_mkey = normalize_return_period_method(rp_method)
        norm_rps = normalize_return_periods(return_periods)
        eff_cache = (
            self.config.use_cache if use_cache is None else bool(use_cache)
        )

        reaches = self.resolve_reaches(
            flat,
            flon,
            upstream_area_km2=upstream_area_km2,
            network=network,
            gauge_id=gauge_id,
            river_id=explicit_linkno,
            reach_id=reach_id,
        )
        eff_reach_id: str | None = reaches['floodhub'].get('reach_id')
        res = self._dispatch_provider_tasks(
            flat,
            flon,
            req_models,
            reaches,
            eff_days,
            rp_mkey,
            norm_rps,
            use_cache=eff_cache,
        )
        models_out, daily_central, peaks = self._assemble_models_and_daily(
            req_models, res, reaches, gl_ref
        )
        dates = sorted({day for col in daily_central.values() for day in col})
        aligned = {
            m: align_daily_series(col, dates)
            for m, col in daily_central.items()
        }
        self._annotate_reaches_status(reaches, models_out, res, eff_reach_id)
        return {
            'location': {
                'lat': flat,
                'lon': flon,
                'gauge_id': res.eff_gauge_id,
                'river_id': res.eff_river_id,
                'reach_id': eff_reach_id,
            },
            'reaches': reaches,
            'models': models_out,
            'return_periods': {'glofas': res.gl_rp, 'geoglows': res.gg_rp},
            'thresholds': _select_bundle_thresholds(
                models_out.get('floodhub'), res.gl_rp, res.gg_rp
            ),
            'glofas_reference': gl_ref,
            'daily': daily_central,
            'peaks': peaks,
            'aligned_dates': dates,
            'aligned_series': aligned,
            'dataframe': _build_aligned_dataframe(aligned, dates),
            'meta': {
                'requested_models': req_models,
                'rp_method': rp_mkey,
                'return_periods': [
                    int(t) if t.is_integer() else t for t in norm_rps
                ],
                'forecast_days': eff_days,
                'glofas_reference': ref_key,
                'use_cache': eff_cache,
                'generated_at': datetime.now(UTC).strftime(
                    '%Y-%m-%dT%H:%M:%SZ'
                ),
                'elapsed_s': round(time.monotonic() - t0, 2),
            },
        }


def resolve_reaches(  # noqa: PLR0913
    config: MaaSConfig,
    lat: float,
    lon: float,
    *,
    upstream_area_km2: float | str | None = None,
    network: str | None = None,
    gauge_id: str | None = None,
    river_id: int | str | None = None,
    reach_id: str | None = None,
    fallback_to_api: bool = False,
) -> dict[str, Any]:
    """Resolve and snap `(lat, lon)` across all three model river networks.

    Uses optional local snap indices (`glofas_network_v1.npz`,
    `floodhub_network_v1.npz`, `geoglows_network_v1.npz`) when present under
    `config.river_networks_dir` or `config.cache_dir`.

    Args:
        config: Explicit `MaaSConfig` specifying directories, optional
            credentials, and HTTP timeout settings.
        lat: Probe latitude in WGS84 decimal degrees (`[-90, 90]`).
        lon: Probe longitude in WGS84 decimal degrees (`[-180, 180]`).
        upstream_area_km2: Optional target upstream drainage area in km² used
            to constrain cross-network snapping so mainstem probes avoid
            snapping onto small tributaries. When omitted or non-positive,
            inferred from local snap indices when available.
        network: Optional anchor network name (`'floodhub'`, `'glofas'`, or
            `'geoglows'`) indicating which network `(lat, lon)` belongs to
            during cross-network snapping (defaults to FloodHub anchoring).
        gauge_id: Optional explicit Google FloodHub gauge ID (whitespace is
            stripped; blank strings are treated as `None`).
        river_id: Optional explicit 9-digit GEOGLOWS v2 TDX-Hydro `LINKNO`
            reach ID. Overrides spatial GEOGLOWS snapping; reach metadata is
            populated only if `river_id` is present in the local GEOGLOWS snap
            index (otherwise coordinate/area fields are `None`).
        reach_id: Optional explicit HydroRIVERS `HYRIV_ID` reach ID (for
            example `'HYRIV_41000001'`), distinct from GEOGLOWS `river_id`.
        fallback_to_api: If `True` and no GEOGLOWS `river_id` was supplied or
            snapped locally, query GEOGLOWS `/getriverid` over HTTPS.

    Returns:
        Dictionary with `'probe'`, `'floodhub'`, `'glofas'`, and `'geoglows'`
        entries containing resolved IDs, coordinates, upstream drainage areas,
        and snap metadata (`None` where unavailable).

    Raises:
        TypeError: If `config` is not a `MaaSConfig`, or coordinates/`gauge_id`
            have invalid types.
        ValueError: If `(lat, lon)` are non-finite or out of WGS84 bounds, or
            `river_id` is not a valid 9-digit GEOGLOWS `LINKNO`.
    """
    with MaaSDataFetcher(config) as f:
        return f.resolve_reaches(
            lat,
            lon,
            upstream_area_km2=upstream_area_km2,
            network=network,
            gauge_id=gauge_id,
            river_id=river_id,
            reach_id=reach_id,
            fallback_to_api=fallback_to_api,
        )


def fetch_gauges(
    config: MaaSConfig,
    bbox: tuple[float, float, float, float],
    *,
    include_non_verified: bool = True,
    page_size: int = 500,
) -> list[dict[str, Any]]:
    """Fetch FloodHub gauges inside `(min_lat, min_lon, max_lat, max_lon)`.

    Queries the local cached catalog (`floodhub_gauges_v1.npz`) first when
    `config.use_cache` is `True`, falling back to the live FloodHub REST API
    when `config.floodhub_api_key` is configured.

    Args:
        config: Explicit `MaaSConfig` specifying cache directory, optional
            `floodhub_api_key`, and HTTP timeout settings.
        bbox: Bounding box tuple `(min_lat, min_lon, max_lat, max_lon)` in
            WGS84 decimal degrees.
        include_non_verified: Whether to include gauges whose FloodHub
            `qualityVerified` flag is `False`.
        page_size: Maximum number of gauge records to return (positive integer;
            also used as the live API page size).

    Returns:
        List of normalized FloodHub gauge dictionaries with canonical severity
        labels (`'NO_FLOODING'`, `'WARNING'`, `'DANGER'`, `'EXTREME_DANGER'`,
        or `'UNKNOWN'`). Returns an empty list `[]` (and logs a warning) when
        neither a cached local catalog nor `config.floodhub_api_key` is
        available.

    Raises:
        TypeError: If `config` is not a `MaaSConfig`, coordinates are not real
            numbers, or `page_size` is not an integer.
        ValueError: If bounding box coordinates are non-finite/out of bounds or
            `page_size < 1`.
    """
    with MaaSDataFetcher(config) as f:
        return f.fetch_gauges(
            bbox, include_non_verified=include_non_verified, page_size=page_size
        )


def fetch_historical(  # noqa: PLR0913
    config: MaaSConfig,
    provider: str,
    *,
    lat: float | None = None,
    lon: float | None = None,
    reach_id: int | str | None = None,
    river_id: int | str | None = None,
    start_date: str | date | None = '1984-01-01',
    end_date: str | date | None = None,
    end_year: int | None = None,
    zarr_path: Path | None = None,
    step_index: int | None = None,
    member_index: int | None = None,
    ensemble_index: int | None = None,
) -> pd.Series:
    """Fetch a tz-naive UTC daily historical discharge `pd.Series` in m³/s.

    Negative sentinel values are converted to `NaN`, sub-daily timestamps are
    aggregated to UTC daily means, and the resulting series is sorted and
    sliced inclusively to `[start_date, end_date]` across all providers and
    local archives.

    Args:
        config: Explicit `MaaSConfig` specifying cache/network directories and
            HTTP timeout settings.
        provider: Historical data provider: `'glofas'` or `'geoglows'`.
        lat: Target latitude in WGS84 decimal degrees (required for
            `'glofas'`).
        lon: Target longitude in WGS84 decimal degrees (required for
            `'glofas'`).
        reach_id: Provider reach ID alias accepted for `'geoglows'` (9-digit
            `LINKNO`; must not conflict with `river_id`).
        river_id: GEOGLOWS v2 9-digit `LINKNO` reach ID (required via
            `river_id` or `reach_id` for `'geoglows'`).
        start_date: Inclusive start date (`'YYYY-MM-DD'`, `date`, or
            `datetime`); `None` leaves the start unbounded (GloFAS REST
            defaults to `'1984-01-01'`).
        end_date: Optional inclusive end date (`'YYYY-MM-DD'`, `date`, or
            `datetime`); takes precedence over `end_year`.
        end_year: Optional inclusive calendar year (`YYYY-12-31`) used when
            `end_date` is omitted.
        zarr_path: Optional local Zarr or NetCDF archive path read instead of
            querying remote REST endpoints.
        step_index: Optional lead-time index for local GloFAS archives with a
            `step` dimension.
        member_index: Optional ensemble-member index for local GloFAS archives
            with a `number` dimension.
        ensemble_index: Optional ensemble index for local GEOGLOWS archives
            with an `ensemble` dimension.

    Returns:
        Sorted, tz-naive UTC daily `pandas.Series` (`name='discharge_m3s'`,
        `dtype=float64`) in `m³/s`. Returns an empty `float64` Series when no
        timesteps fall inside the requested date window.

    Raises:
        TypeError: If `config` is not a `MaaSConfig` or `provider` is not a
            string.
        ValueError: If `provider` is unsupported, required location/ID
            arguments are missing or invalid, `reach_id` conflicts with
            `river_id`, or dates are invalid / `start_date > end_date`.
        FileNotFoundError: If `zarr_path` does not exist.
    """
    with MaaSDataFetcher(config) as f:
        return f.fetch_historical(
            provider,
            lat=lat,
            lon=lon,
            reach_id=reach_id,
            river_id=river_id,
            start_date=start_date,
            end_date=end_date,
            end_year=end_year,
            zarr_path=zarr_path,
            step_index=step_index,
            member_index=member_index,
            ensemble_index=ensemble_index,
        )


def fetch_return_periods(  # noqa: PLR0913
    config: MaaSConfig,
    provider: str,
    *,
    lat: float | None = None,
    lon: float | None = None,
    reach_id: int | str | None = None,
    river_id: int | str | None = None,
    method: str = DEFAULT_RETURN_PERIOD_METHOD,
    return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
    historical_series: pd.Series | Sequence[float] | None = None,
    use_cache: bool | None = None,
) -> dict[str, Any] | None:
    """Compute or fetch return-period discharge thresholds in m³/s.

    Args:
        config: Explicit `MaaSConfig` specifying cache directory and HTTP
            timeout settings.
        provider: Target provider: `'glofas'` or `'geoglows'`.
        lat: Target latitude in WGS84 decimal degrees (required for `'glofas'`
            unless `historical_series` is supplied).
        lon: Target longitude in WGS84 decimal degrees (required for `'glofas'`
            unless `historical_series` is supplied).
        reach_id: Provider reach ID alias accepted for `'geoglows'` (9-digit
            `LINKNO`; must not conflict with `river_id`).
        river_id: GEOGLOWS v2 9-digit `LINKNO` reach ID (required via
            `river_id` or `reach_id` for `'geoglows'` unless
            `historical_series` is supplied).
        method: Return-period estimator: `'gema'` (default, USGS Bulletin 17C
            EMA + MGBT), `'weibull'`, or `'gumbel'` (alias `'ev1'`).
        return_periods: Positive recurrence intervals in years (default
            `(2, 5, 10, 20, 50, 100)`).
        historical_series: Optional pre-fetched discharge `pd.Series` or
            numeric sequence to fit locally without network calls.
        use_cache: Optional override for `config.use_cache` controlling SQLite
            return-period caching.

    Returns:
        Dictionary containing `return_period_<T>` discharge thresholds in
        `m³/s` and fitting metadata, or `None` when the upstream record has
        insufficient complete annual maxima or is unavailable.

    Raises:
        TypeError: If `config` is not a `MaaSConfig` or `provider` is not a
            string.
        ValueError: If `provider`, `method`, `return_periods`, coordinates, or
            `river_id`/`reach_id` are invalid or conflicting.
    """
    with MaaSDataFetcher(config) as f:
        return f.fetch_return_periods(
            provider,
            lat=lat,
            lon=lon,
            reach_id=reach_id,
            river_id=river_id,
            method=method,
            return_periods=return_periods,
            historical_series=historical_series,
            use_cache=use_cache,
        )


def fetch_forecasts(  # noqa: PLR0913
    config: MaaSConfig,
    lat: float,
    lon: float,
    *,
    models: Sequence[str] | None = None,
    gauge_id: str | None = None,
    river_id: int | str | None = None,
    reach_id: str | None = None,
    upstream_area_km2: float | str | None = None,
    network: str | None = None,
    glofas_reference: str = DEFAULT_GLOFAS_REFERENCE,
    forecast_days: int = 15,
    rp_method: str = DEFAULT_RETURN_PERIOD_METHOD,
    return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
    use_cache: bool | None = None,
) -> dict[str, Any]:
    """Fetch and align multi-model discharge forecasts, reaches, and RPs.

    Executes requested provider calls concurrently, isolates per-provider
    network and payload errors, and aligns `m³/s` discharge forecasts onto a
    single UTC calendar-date timeline.

    Args:
        config: Explicit `MaaSConfig` specifying cache/network directories,
            optional `floodhub_api_key`, and HTTP timeout settings.
        lat: Target latitude in WGS84 decimal degrees (`[-90, 90]`).
        lon: Target longitude in WGS84 decimal degrees (`[-180, 180]`).
        models: Optional sequence of provider names (`'floodhub'`, `'glofas'`,
            `'geoglows'`, or canonical aliases); defaults to all three.
        gauge_id: Optional explicit Google FloodHub gauge ID (skips spatial
            gauge discovery when set).
        river_id: Optional explicit 9-digit GEOGLOWS v2 TDX-Hydro `LINKNO`
            reach ID (skips spatial reach snapping and `/getriverid` lookup).
        reach_id: Optional explicit HydroRIVERS `HYRIV_ID` reach ID (for
            example `'HYRIV_41000001'`), distinct from GEOGLOWS `river_id`.
        upstream_area_km2: Optional target upstream drainage area in km² for
            area-aware cross-network snapping when local snap indices exist.
        network: Optional anchor network (`'floodhub'`, `'glofas'`, or
            `'geoglows'`) for cross-network reach resolution.
        glofas_reference: Native GloFAS summary curve driving aligned daily
            outputs: `'control'` (default), `'median'`, or `'mean'`.
        forecast_days: Positive integer number of GloFAS forecast days to
            request (default `15`).
        rp_method: Return-period estimator (`'gema'`, `'weibull'`, or
            `'gumbel'`).
        return_periods: Positive recurrence intervals in years (default
            `(2, 5, 10, 20, 50, 100)`).
        use_cache: Optional override for `config.use_cache`.

    Returns:
        Unified multi-model bundle dictionary with keys `'location'`,
        `'reaches'`, `'models'`, `'return_periods'`, `'thresholds'`,
        `'glofas_reference'`, `'daily'`, `'peaks'`, `'aligned_dates'`,
        `'aligned_series'`, `'dataframe'`, and `'meta'`. Failed or
        unconfigured providers appear with `status='unavailable'` in
        `models[provider]`, and `return_periods[provider]` is `None` when
        thresholds cannot be estimated.

    Raises:
        TypeError: If `config` or argument types are invalid.
        ValueError: If coordinates, `models`, `river_id`, `glofas_reference`,
            `forecast_days`, `rp_method`, or `return_periods` are invalid.
    """
    with MaaSDataFetcher(config) as f:
        return f.fetch_forecasts(
            lat,
            lon,
            models=models,
            gauge_id=gauge_id,
            river_id=river_id,
            reach_id=reach_id,
            upstream_area_km2=upstream_area_km2,
            network=network,
            glofas_reference=glofas_reference,
            forecast_days=forecast_days,
            rp_method=rp_method,
            return_periods=return_periods,
            use_cache=use_cache,
        )


__all__ = [
    'MaaSDataFetcher',
    'SQLiteCache',
    'align_daily_series',
    'daily_series',
    'fetch_forecasts',
    'fetch_gauges',
    'fetch_historical',
    'fetch_return_periods',
    'resolve_reaches',
    'window_peak',
]
