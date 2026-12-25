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

"""Frontend viewer pairing `openhydronet.maas.fetcher` with UI presentation."""

from __future__ import annotations

import contextlib
import logging
import math
import re
import sqlite3
import stat
import threading
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Self

import numpy as np
import requests

from frontend._safety import (
    assert_no_symlink_components,
    is_link_or_junction,
)
from frontend.delineator import HydroDelineator, get_vector_delineator
from frontend.maas_pyramids import (
    FH_SEVERITY_LABELS,
    FH_SEVERITY_TO_RISK,
    glofas_cell_polygon,
)
from frontend.maas_viewer.consensus import (
    build_aligned_timeline,
    build_consensus_row,
    build_flood_summary,
    floodhub_value_spec,
    reach_exceedance_summary,
    spread_confidence,
)
from openhydronet.maas.config import (
    MAX_LAT,
    MAX_LON,
    MIN_LAT,
    MIN_LON,
    MaaSConfig,
    normalize_requested_models,
    parse_finite_float,
    parse_int,
)
from openhydronet.maas.fetcher import (
    MaaSDataFetcher,
    SQLiteCache,
    daily_series,
    window_peak,
)
from openhydronet.maas.floodhub import FH_SEVERITY_RANK
from openhydronet.maas.glofas import (
    DEFAULT_GLOFAS_REFERENCE,
    describe_glofas_reference,
)
from openhydronet.maas.networks import as_linkno
from openhydronet.maas.thresholds import thresholds_from_return_periods

logger = logging.getLogger(__name__)

_WATERSHED_CACHE_TABLE: str = 'watershed_cache'
_WATERSHED_CACHE_MAX_AGE_S: float = 30.0 * 86400.0
_WATERSHED_CACHE_MAX_ENTRIES: int = 512
_WATERSHED_CACHE_TIMEOUT_S: float = 5.0
_WATERSHED_CACHE_BUSY_MS: int = int(_WATERSHED_CACHE_TIMEOUT_S * 1000)
_WATERSHED_CACHE_PRUNE_SQL: str = (
    'DELETE FROM "watershed_cache" WHERE cache_key IN ('
    'SELECT cache_key FROM "watershed_cache" '
    'ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?)'
)
_SQLITE_SIDECAR_SUFFIXES: tuple[str, ...] = ('-wal', '-shm', '-journal')
_GAUGE_ID_RE = re.compile(r'^[A-Za-z0-9_.:-]{1,128}$')
_FH_TH_KEYS: frozenset[str] = frozenset(
    {'warning_2yr', 'danger_5yr', 'extreme_20yr', 'extreme_100yr'}
)


def _validate_lat_lon(lat: object, lon: object) -> tuple[float, float]:
    """Validate finite WGS84 `(lat, lon)` coordinates, rejecting booleans."""
    if isinstance(lat, (bool, np.bool_)) or isinstance(lon, (bool, np.bool_)):
        raise TypeError(
            f'Coordinates ({lat!r}, {lon!r}) must be finite numbers, not bool.'
        )
    if not isinstance(lat, Real) or not isinstance(lon, Real):
        raise TypeError(
            f'Coordinates ({lat!r}, {lon!r}) must be finite real numbers.'
        )
    lat_f, lon_f = float(lat), float(lon)
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        raise ValueError(
            f'Coordinates ({lat!r}, {lon!r}) must be finite numbers.'
        )
    if not (MIN_LAT <= lat_f <= MAX_LAT):
        raise ValueError(
            f'Latitude must be in [{MIN_LAT}, {MAX_LAT}], got {lat_f}.'
        )
    if not (MIN_LON <= lon_f <= MAX_LON):
        raise ValueError(
            f'Longitude must be in [{MIN_LON}, {MAX_LON}], got {lon_f}.'
        )
    return lat_f, lon_f


def _validate_optional_gauge_id(gauge_id: str | None) -> str | None:
    """Validate an optional FloodHub `gauge_id` against cache-key injection."""
    if gauge_id is None:
        return None
    if not isinstance(gauge_id, str):
        raise TypeError(
            '`gauge_id` must be a string or None, '
            f'got {type(gauge_id).__name__}.'
        )
    cleaned = gauge_id.strip()
    if not cleaned:
        return None
    if '..' in cleaned or not _GAUGE_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f'Invalid `gauge_id` {gauge_id!r}; expected 1-128 characters '
            'matching [A-Za-z0-9_.:-] without "..".'
        )
    return cleaned


def _validate_watershed_db_path(db_path: Path) -> None:
    """Reject symlink/junction components and non-regular SQLite sidecars."""
    assert_no_symlink_components(db_path, label='watershed cache DB')
    for candidate in (
        db_path,
        *(Path(f'{db_path}{suffix}') for suffix in _SQLITE_SIDECAR_SUFFIXES),
    ):
        if is_link_or_junction(candidate):
            raise ValueError(
                'Refusing symlink or junction watershed cache path: '
                f'{candidate}'
            )
        try:
            st = candidate.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(
                f'Refusing symlinked watershed cache path: {candidate}'
            )
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(
                f'Refusing non-regular watershed cache path: {candidate}'
            )


def _validate_optional_river_id(river_id: object) -> int | None:
    """Validate an optional GEOGLOWS `river_id` (int, numeric str, or None)."""
    if river_id is None:
        return None
    if isinstance(river_id, (bool, np.bool_)):
        raise TypeError(
            '`river_id` must be an integer, numeric string, or None, not bool.'
        )
    if isinstance(river_id, Integral):
        return int(river_id)
    if isinstance(river_id, str):
        cleaned = river_id.strip()
        if not cleaned:
            return None
        parsed = parse_int(cleaned)
        if parsed is None:
            raise ValueError(
                f'Invalid `river_id` {river_id!r}; expected an integer or '
                'numeric string.'
            )
        return parsed
    raise TypeError(
        '`river_id` must be an integer, numeric string, or None, '
        f'got {type(river_id).__name__}.'
    )


def _clean_optional_str(value: str | None, *, label: str) -> str | None:
    """Validate an optional string, normalizing whitespace-only to `None`."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(
            f'`{label}` must be a string or None, got {type(value).__name__}.'
        )
    return value.strip() or None


def _normalize_fabric(fabric: object, geofabric: object) -> str:
    """Validate `fabric` / `geofabric` types and resolve canonical key."""
    if fabric is not None and not isinstance(fabric, str):
        raise ValueError(
            f'`fabric` must be a string or None, got {type(fabric).__name__}.'
        )
    if geofabric is not None and not isinstance(geofabric, str):
        raise ValueError(
            '`geofabric` must be a string or None, '
            f'got {type(geofabric).__name__}.'
        )
    clean_geo = geofabric.strip() if geofabric else ''
    clean_fab = fabric.strip() if fabric else ''
    return (clean_geo or clean_fab or 'hydroatlas_full').lower()


def _sanitize_threshold_values(fh_th: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of `fh_th` free of `NaN`/`Inf` floats."""
    return {
        k: (
            parse_finite_float(v)
            if (k in _FH_TH_KEYS or isinstance(v, (float, np.floating)))
            else v
        )
        for k, v in fh_th.items()
    }


def _coords_to_lists(obj: object) -> Any:  # noqa: ANN401
    """Convert nested GeoJSON coordinate tuples to JSON-native lists."""
    return (
        [_coords_to_lists(x) for x in obj]
        if isinstance(obj, (tuple, list))
        else obj
    )


def _optional_daily_value(
    records: Sequence[Mapping[str, Any]] | None,
    key: str,
    day: str | None,
) -> float | None:
    """Return the daily-mean value of an optional record key on `day`."""
    if not day or not records:
        return None
    present = [r for r in records if isinstance(r, Mapping) and key in r]
    return daily_series(present, key).get(day) if present else None


def _build_ensemble_consensus_row(  # noqa: PLR0913
    model: str,
    fc: Mapping[str, Any] | None,
    rps: Mapping[str, Any] | None,
    *,
    value_key: str,
    p25_key: str,
    p75_key: str,
    peak_info: Mapping[str, Any] | None = None,
    **extra: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Build a GloFAS or GEOGLOWS row for the Multi-Model Consensus Matrix."""
    if not (fc and fc.get('available')):
        return build_consensus_row(
            model,
            'unavailable',
            None,
            None,
            None,
            None,
            'N/A',
            available=False,
            **extra,
        )
    if peak_info and 'peak_flow' in peak_info and 'peak_date' in peak_info:
        peak, when = peak_info.get('peak_flow'), peak_info.get('peak_date')
    else:
        peak, when = window_peak(daily_series(fc.get('data'), value_key))
    records = fc.get('data')
    p25 = _optional_daily_value(records, p25_key, when)
    p75 = _optional_daily_value(records, p75_key, when)
    return build_consensus_row(
        model,
        fc.get('status'),
        peak,
        when,
        rps,
        (rps or {}).get('source'),
        spread_confidence(peak, p25, p75),
        available=True,
        **extra,
    )


class MaaSViewer:
    """Frontend presenter combining `openhydronet.maas` data with UI views.

    Attributes:
        config: Explicit `MaaSConfig` for cache/network paths and credentials.
        fetcher: Underlying `openhydronet.maas.fetcher.MaaSDataFetcher`.
        watershed_cache: Local `SQLiteCache` for delineated watershed polygons.
    """

    def __init__(
        self,
        config: MaaSConfig,
        fetcher: MaaSDataFetcher | None = None,
    ) -> None:
        """Initialize the viewer with a `MaaSConfig` and optional fetcher.

        Args:
            config: Explicit `MaaSConfig` for paths, caching, and timeouts.
            fetcher: Optional externally managed `MaaSDataFetcher`; if omitted,
                `MaaSViewer` creates and owns its own fetcher.

        Raises:
            TypeError: If `config` is not a `MaaSConfig`.
        """
        if not isinstance(config, MaaSConfig):
            raise TypeError('MaaSViewer requires a `MaaSConfig`.')
        self.config = config
        self._watershed_lock = threading.Lock()
        cache_db_path = self.config.cache_dir / 'maas_watershed_cache.sqlite'
        _validate_watershed_db_path(cache_db_path)
        self.watershed_cache = SQLiteCache(
            cache_db_path,
            table_name=_WATERSHED_CACHE_TABLE,
        )
        self._owns_fetcher = fetcher is None
        self.fetcher = (
            fetcher if fetcher is not None else MaaSDataFetcher(config)
        )

    def close(self) -> None:
        """Close owned resources (`fetcher` if owned, and `watershed_cache`)."""
        with contextlib.ExitStack() as stack:
            cache_close = getattr(self.watershed_cache, 'close', None)
            if callable(cache_close):
                stack.callback(cache_close)
            if self._owns_fetcher:
                stack.callback(self.fetcher.close)

    def __enter__(self) -> Self:
        """Enter context manager and return `self`."""
        return self

    def __exit__(self, *_: object) -> None:
        """Release owned resources on context exit."""
        self.close()

    def _get_watershed_cache(self, cache_key: str) -> dict[str, Any] | None:
        """Read a cached watershed GeoJSON feature when caching is enabled."""
        if not self.config.use_cache:
            return None
        with self._watershed_lock:
            if isinstance(self.watershed_cache, SQLiteCache):
                _validate_watershed_db_path(self.watershed_cache.db_path)
            try:
                return self.watershed_cache.get(
                    cache_key, max_age_s=_WATERSHED_CACHE_MAX_AGE_S
                )
            except (sqlite3.Error, OSError) as exc:
                logger.warning(
                    'Watershed cache read failed (%r): %s', cache_key, exc
                )
                return None

    def _put_watershed_cache(
        self, cache_key: str, feature: Mapping[str, Any]
    ) -> None:
        """Persist a watershed feature and prune entries beyond the cap."""
        if not self.config.use_cache:
            return
        with self._watershed_lock:
            is_sqlite = isinstance(self.watershed_cache, SQLiteCache)
            if is_sqlite:
                _validate_watershed_db_path(self.watershed_cache.db_path)
            try:
                self.watershed_cache.put(cache_key, feature)
            except (sqlite3.Error, OSError) as exc:
                logger.warning(
                    'Watershed cache write failed (%r): %s', cache_key, exc
                )
                return
            if (
                not is_sqlite
                or self.watershed_cache.table_name != _WATERSHED_CACHE_TABLE
            ):
                return
            db_path = self.watershed_cache.db_path
            _validate_watershed_db_path(db_path)
            if not db_path.exists():
                return
            try:
                with contextlib.closing(
                    sqlite3.connect(
                        str(db_path), timeout=_WATERSHED_CACHE_TIMEOUT_S
                    )
                ) as conn:
                    conn.execute(
                        f'PRAGMA busy_timeout = {_WATERSHED_CACHE_BUSY_MS}'
                    )
                    conn.execute(
                        _WATERSHED_CACHE_PRUNE_SQL,
                        (_WATERSHED_CACHE_MAX_ENTRIES,),
                    )
                    conn.commit()
            except sqlite3.Error as exc:
                logger.warning('Watershed cache prune failed: %s', exc)

    def _finalize_watershed_feature(
        self,
        res: Mapping[str, Any],
        feature_props: dict[str, Any],
        *,
        default_mode: str,
        cache_key: str,
    ) -> dict[str, Any]:
        """Propagate mode metadata, normalize geometry, cache, and return."""
        props = res.get('properties') or {}
        feature_props['delineation_mode'] = str(
            props.get('delineation_mode') or default_mode
        )
        if 'requested_delineation_mode' in props:
            feature_props['requested_delineation_mode'] = props[
                'requested_delineation_mode'
            ]
        if 'mode_fallback' in props:
            feature_props['mode_fallback'] = bool(props['mode_fallback'])
        geom = dict(res['geometry'])
        if 'coordinates' in geom:
            geom['coordinates'] = _coords_to_lists(geom['coordinates'])
        feature: dict[str, Any] = {
            'type': 'Feature',
            'geometry': geom,
            'properties': feature_props,
        }
        self._put_watershed_cache(cache_key, feature)
        return feature

    def _build_floodhub_consensus_row(
        self,
        fh_fc: Mapping[str, Any] | None,
        fh_th: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build the FloodHub row for the consensus table."""
        live = bool(
            fh_fc and fh_fc.get('available') and fh_fc.get('status') == 'live'
        )
        severity = (fh_fc or {}).get('severity')
        sev_key = str(severity or '').strip().upper()
        sev_risk = FH_SEVERITY_TO_RISK.get(sev_key)
        sev_live = (
            bool(sev_risk)
            and (fh_fc or {}).get('severity_source') == 'floodhub_flood_status'
        )
        if not (live or sev_live):
            return build_consensus_row(
                'floodhub',
                'unavailable',
                None,
                None,
                None,
                None,
                'N/A',
                unit='unknown',
                available=False,
            )

        fh_key, fh_unit, fh_axis = floodhub_value_spec(fh_fc)
        if live:
            peak, when = window_peak(
                daily_series((fh_fc or {}).get('data'), fh_key)
            )
            fh_rps: dict[str, Any] | None = {
                'return_period_2': fh_th.get('warning_2yr'),
                'return_period_5': fh_th.get('danger_5yr'),
                'return_period_20': fh_th.get('extreme_20yr'),
            }
        else:
            peak, when, fh_rps = None, None, None

        row = build_consensus_row(
            'floodhub',
            (fh_fc or {}).get('status') if live else 'severity_only',
            peak,
            when,
            fh_rps,
            'FloodHub gauge model thresholds'
            if live
            else 'FloodHub official flood status',
            'High'
            if bool((fh_fc or {}).get('quality_verified', False))
            else 'Medium',
            unit=fh_unit,
            available=True,
            value_type=fh_axis,
            severity=severity,
            trend=(fh_fc or {}).get('trend'),
        )
        if sev_risk:
            prev_risk = row['risk_level']
            row['risk_level'] = sev_risk
            row['risk_source'] = 'floodhub_severity'
            if (not live and sev_live) or prev_risk != sev_risk:
                rank = FH_SEVERITY_RANK.get(sev_key, -1)
                row.update(
                    exceedance_rank=rank if rank >= 0 else None,
                    exceedance_label=FH_SEVERITY_LABELS.get(sev_key, sev_key),
                    return_period=None,
                    return_period_yrs=None,
                )
        return row

    def render_forecast_view(  # noqa: PLR0913, PLR0917
        self,
        lat: float,
        lon: float,
        gauge_id: str | None = None,
        river_id: int | None = None,
        reach_id: str | None = None,
        requested_models: Sequence[str] | None = None,
        *,
        upstream_area_km2: float | str | None = None,
        area_min_km2: float | str | None = None,  # noqa: ARG002
        network: str | None = None,
        glofas_reference: str = DEFAULT_GLOFAS_REFERENCE,
    ) -> dict[str, Any]:
        """Fetch multi-model forecasts and enrich with timeline and consensus.

        Args:
            lat: Probe latitude in WGS84 degrees (`[-90, 90]`).
            lon: Probe longitude in WGS84 degrees (`[-180, 180]`).
            gauge_id: Optional FloodHub gauge identifier.
            river_id: Optional 9-digit GEOGLOWS TDX-Hydro `LINKNO`.
            reach_id: Optional HydroRIVERS reach identifier.
            requested_models: Optional provider sequence; defaults to all 3.
            upstream_area_km2: Optional upstream area (km²) for snapping.
            area_min_km2: Retained for `frontend.server` / `maas_engine`
                keyword compatibility; ignored by `MaaSDataFetcher`.
            network: Optional anchor network (`'floodhub'|'glofas'|'geoglows'`).
            glofas_reference: GloFAS curve (`'control'`, `'median'`, `'mean'`).

        Returns:
            Strict-JSON-compatible multi-model forecast UI payload dictionary.

        Raises:
            TypeError: On invalid coordinate, string ID, or model types.
            ValueError: On out-of-range coords, bad IDs, models, or reference.
        """
        lat_f, lon_f = _validate_lat_lon(lat, lon)
        clean_gid = _validate_optional_gauge_id(gauge_id)
        clean_river_id = _validate_optional_river_id(river_id)
        clean_reach_id = _clean_optional_str(reach_id, label='reach_id')
        models = normalize_requested_models(requested_models)
        gl_ref = describe_glofas_reference(glofas_reference)
        gl_field = gl_ref['field']

        raw_bundle = self.fetcher.fetch_forecasts(
            lat=lat_f,
            lon=lon_f,
            models=models,
            gauge_id=clean_gid,
            river_id=clean_river_id,
            reach_id=clean_reach_id,
            upstream_area_km2=upstream_area_km2,
            network=network,
            glofas_reference=gl_ref['key'],
        )
        models_out = dict(raw_bundle['models'])
        gl_fc, gg_fc, fh_fc = (
            models_out.get('glofas'),
            models_out.get('geoglows'),
            models_out.get('floodhub'),
        )
        raw_rps = raw_bundle.get('return_periods') or {}
        gl_rp = (gl_fc or {}).get('return_periods') or raw_rps.get('glofas')
        gg_rp = (gg_fc or {}).get('return_periods') or raw_rps.get('geoglows')
        raw_peaks = raw_bundle.get('peaks') or {}

        _, fh_unit, _ = floodhub_value_spec(fh_fc)
        fh_th = _sanitize_threshold_values(
            (fh_fc or {}).get('thresholds') or {}
        )
        if isinstance(fh_fc, Mapping) and 'thresholds' in fh_fc:
            fh_fc = {**fh_fc, 'thresholds': fh_th}
            models_out['floodhub'] = fh_fc

        consensus: list[dict[str, Any]] = []
        if 'floodhub' in models:
            consensus.append(self._build_floodhub_consensus_row(fh_fc, fh_th))
        if 'glofas' in models:
            gl_peak = raw_peaks.get('glofas')
            if (
                isinstance(gl_peak, Mapping)
                and gl_peak.get('reference') != gl_ref['key']
            ):
                gl_peak = None
            consensus.append(
                _build_ensemble_consensus_row(
                    'glofas',
                    gl_fc,
                    gl_rp,
                    value_key=gl_field,
                    p25_key='discharge_p25',
                    p75_key='discharge_p75',
                    peak_info=gl_peak,
                    reference=gl_ref['key'],
                    reference_field=gl_field,
                    reference_label=gl_ref['label'],
                )
            )
        if 'geoglows' in models:
            gg_extra = (
                {'thresholds_status': (gg_rp or {}).get('status')}
                if (gg_fc and gg_fc.get('available'))
                else {}
            )
            consensus.append(
                _build_ensemble_consensus_row(
                    'geoglows',
                    gg_fc,
                    gg_rp,
                    value_key='flow_med',
                    p25_key='flow_25p',
                    p75_key='flow_75p',
                    peak_info=raw_peaks.get('geoglows'),
                    **gg_extra,
                )
            )

        reaches = raw_bundle.get('reaches') or {}
        raw_vs = raw_bundle.get('virtual_station')
        vs = (
            dict(raw_vs)
            if isinstance(raw_vs, Mapping)
            else {
                'probe': reaches.get('probe'),
                'floodhub_gauge': reaches.get('floodhub'),
                'glofas_cell': reaches.get('glofas'),
                'geoglows_reach': reaches.get('geoglows'),
                'hydrorivers_reach': clean_reach_id
                or (raw_bundle.get('location') or {}).get('reach_id'),
            }
        )
        thresholds_by_model = {
            'floodhub': (
                {**fh_th, 'unit': fh_unit}
                if (fh_fc and fh_fc.get('status') == 'live')
                else None
            ),
            'glofas': (
                thresholds_from_return_periods(
                    gl_rp, str(gl_rp.get('source') or 'GloFAS v4')
                )
                if gl_rp
                else None
            ),
            'geoglows': (
                thresholds_from_return_periods(
                    gg_rp, str(gg_rp.get('source') or 'GEOGLOWS v2')
                )
                if gg_rp
                else None
            ),
        }
        base_bundle = {k: v for k, v in raw_bundle.items() if k != 'dataframe'}
        if isinstance(base_bundle.get('thresholds'), Mapping):
            base_bundle['thresholds'] = _sanitize_threshold_values(
                base_bundle['thresholds']
            )
        meta = dict(raw_bundle.get('meta') or {})
        meta.setdefault('models_requested', list(models))
        return {
            **base_bundle,
            'models': models_out,
            'virtual_station': vs,
            'glofas_reference': gl_ref,
            'thresholds_by_model': thresholds_by_model,
            'timeline': build_aligned_timeline(
                models,
                fh_fc,
                gl_fc,
                gg_fc,
                glofas_reference=gl_ref['key'],
            ),
            'consensus': consensus,
            'flood_summary': build_flood_summary(consensus, fh_fc),
            'reach_exceedance': reach_exceedance_summary(
                gl_fc, gl_rp, gg_fc, gg_rp, glofas_reference=gl_ref['key']
            ),
            'meta': meta,
        }

    def _render_merit_watershed(
        self, lat: float, lon: float, river_id: int | None
    ) -> dict[str, Any]:
        """Resolve a MERIT-Basins reach unit catchment polygon."""
        clean_river_id = _validate_optional_river_id(river_id)
        linkno = (
            as_linkno(clean_river_id) if clean_river_id is not None else None
        )
        if clean_river_id is None:
            try:
                linkno = as_linkno(
                    self.fetcher.geoglows.fetch_river_id(lat, lon)
                )
            except requests.RequestException as exc:
                logger.warning(
                    'GEOGLOWS fetch_river_id failed at (%.4f, %.4f); '
                    'falling back to local MERIT delineation: %s',
                    lat,
                    lon,
                    exc,
                )
                linkno = None

        cache_key = (
            f'merit_reach:linkno:{linkno}:{lat:.4f}:{lon:.4f}'
            if linkno is not None
            else f'merit_reach:coord:{lat:.4f}:{lon:.4f}'
        )
        if (cached := self._get_watershed_cache(cache_key)) is not None:
            return cached

        res: dict[str, Any] | None = None
        vec_delin = get_vector_delineator('merit-hydro')
        if vec_delin is not None:
            unit_id = vec_delin.layer.try_locate_unit(lat, lon)
            if unit_id is not None:
                res = vec_delin.delineate_unit_catchment(unit_id).to_feature()
        if res is None:
            res = HydroDelineator('merit-hydro').delineate_catchment(
                lat, lon, mode='unit_catchment'
            )

        props = res.get('properties') or {}
        area_km2 = parse_finite_float(props.get('area_km2'))
        if area_km2 is None or area_km2 < 0.0:
            raise ValueError(
                'MERIT-Basins delineation result is missing finite area_km2.'
            )
        comid = parse_int(props.get('outlet_unit_id'))
        cid_label = props.get('catchment_id') or (
            f'COMID {comid}' if comid is not None else 'Reach'
        )
        return self._finalize_watershed_feature(
            res,
            {
                'fabric': 'merit_reach',
                'fabric_name': f'MERIT Reach Catchment ({cid_label})',
                'model': 'GEOGLOWS ECMWF',
                'comid': comid,
                'linkno': linkno,
                'area_km2': round(area_km2, 1),
                'resolution': '90m MERIT-Basins',
            },
            default_mode='unit_catchment',
            cache_key=cache_key,
        )

    def render_watershed_polygon(  # noqa: PLR0913, PLR0917
        self,
        lat: float,
        lon: float,
        fabric: str = 'hydroatlas_full',
        gauge_id: str | None = None,
        river_id: int | None = None,
        geofabric: str | None = None,
    ) -> dict[str, Any]:
        """Resolve the watershed GeoJSON polygon for the selected hydrofabric.

        Args:
            lat: Pour-point latitude in WGS84 degrees (`[-90, 90]`).
            lon: Pour-point longitude in WGS84 degrees (`[-180, 180]`).
            fabric: `'glofas_cell'`, `'merit_reach'`, `'hydroatlas_unit'`, or
                `'hydroatlas_full'`.
            gauge_id: Optional FloodHub gauge ID (`[A-Za-z0-9_.:-]`, 1-128).
            river_id: Optional 9-digit GEOGLOWS TDX-Hydro `LINKNO` (stored
                separately as `linkno`, never conflated with MERIT `comid`).
            geofabric: Optional alias overriding `fabric` when non-empty.

        Returns:
            Strict-JSON GeoJSON `Feature` dictionary with delineation metadata.

        Raises:
            TypeError: If coordinates, `gauge_id`, or `river_id` have bad type.
            ValueError: If coordinates, fabric, `gauge_id`, or `area_km2` fail
                validation.
        """
        lat_f, lon_f = _validate_lat_lon(lat, lon)
        clean_gid = _validate_optional_gauge_id(gauge_id)
        clean_river_id = _validate_optional_river_id(river_id)
        eff_fabric = _normalize_fabric(fabric, geofabric)

        if eff_fabric == 'glofas_cell':
            return glofas_cell_polygon(lat_f, lon_f)
        if eff_fabric == 'merit_reach':
            return self._render_merit_watershed(lat_f, lon_f, clean_river_id)
        if eff_fabric not in ('hydroatlas_unit', 'hydroatlas_full'):
            raise ValueError(
                f'Unsupported watershed fabric {eff_fabric!r}. Expected one of '
                "'glofas_cell', 'merit_reach', 'hydroatlas_unit', "
                "'hydroatlas_full'."
            )

        cache_key = (
            f'{eff_fabric}:gid:{clean_gid}:{lat_f:.4f}:{lon_f:.4f}'
            if clean_gid
            else f'{eff_fabric}:coord:{lat_f:.4f}:{lon_f:.4f}'
        )
        if (cached := self._get_watershed_cache(cache_key)) is not None:
            return cached

        mode = (
            'unit_catchment'
            if eff_fabric == 'hydroatlas_unit'
            else 'official_ridgeline'
        )
        res = HydroDelineator('hydroatlas').delineate_catchment(
            lat_f, lon_f, mode=mode
        )
        props = res.get('properties') or {}
        area_km2 = parse_finite_float(props.get('area_km2'))
        if area_km2 is None or area_km2 < 0.0:
            raise ValueError(
                'HydroATLAS delineation result is missing finite area_km2.'
            )
        r_attrs = props.get('reach_attributes') or {}
        hybas_id = (
            r_attrs.get('hydrobasins_unit')
            or props.get('outlet_unit_id')
            or clean_gid
            or ''
        )
        feat_name = (
            f'HydroATLAS Full Drainage Area ({hybas_id or "Basin"})'
            if eff_fabric == 'hydroatlas_full'
            else f'HydroATLAS Level 12 Unit Catchment ({hybas_id or "Unit"})'
        )
        return self._finalize_watershed_feature(
            res,
            {
                'fabric': eff_fabric,
                'fabric_name': feat_name,
                'model': 'Google FloodHub',
                'hybas_id': hybas_id,
                'area_km2': round(area_km2, 1),
                'resolution': '15 arc-sec HydroATLAS',
                'upstream_count': props.get('upstream_reaches_count', 1),
            },
            default_mode=mode,
            cache_key=cache_key,
        )
