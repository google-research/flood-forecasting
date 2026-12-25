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

"""Frontend multi-model consensus rows, flood summaries, and chart timelines.

Translates `openhydronet.maas` forecasts and return periods into UI tables,
reach exceedance summaries, flood summaries, and aligned chart timelines.
"""

from __future__ import annotations

import itertools
import logging
import math
import statistics
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any

from frontend.maas_pyramids import (
    EXCEEDANCE_CLASSES,
    MAAS_MODEL_NAMES,
    RISK_RANK,
    UNASSESSED_COLOR,
)
from openhydronet.maas.config import (
    normalize_requested_models,
    parse_finite_float,
)
from openhydronet.maas.fetcher import (
    align_daily_series,
    daily_series,
    window_peak,
)
from openhydronet.maas.glofas import (
    DEFAULT_GLOFAS_REFERENCE,
    GLOFAS_REFERENCE_FIELDS,
    glofas_reference_field,
    normalize_glofas_reference,
)
from openhydronet.maas.thresholds import (
    UNASSESSED_LABEL,
    classify_exceedance,
    estimate_return_period_years,
)

logger = logging.getLogger(__name__)

# Relative interquartile spread (`(p75 - p25) / central`) cutoffs:
# `< 0.25` -> 'High', `< 0.60` -> 'Medium', `>= 0.60` -> 'Low'.
_HIGH_CONFIDENCE_REL_SPREAD: float = 0.25
_MEDIUM_CONFIDENCE_REL_SPREAD: float = 0.60

_EXCEEDANCE_BY_RANK: Mapping[int, Mapping[str, Any]] = MappingProxyType(
    {int(c['rank']): MappingProxyType(c) for c in EXCEEDANCE_CLASSES}
)

_ISO_DATE_LEN: int = 10
_ISO_MINUTE_LEN: int = 16
_MAX_ISO_TIMESTAMP_LEN: int = 64
_MIN_CADENCE_SAMPLES: int = 2
_SECONDS_PER_MINUTE: float = 60.0
_SECONDS_PER_HOUR: float = 3600.0
_HOURS_PER_DAY: float = 24.0
_WHOLE_DAY_TOLERANCE: float = 0.05
_NAMED_CADENCES: tuple[tuple[float, float, str], ...] = (
    (1.0, 0.1, 'hourly'),
    (3.0, 0.25, '3-hourly'),
    (24.0, 0.5, 'daily'),
)
_GLOFAS_SERIES_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        'deterministic': GLOFAS_REFERENCE_FIELDS['control'],
        'median': GLOFAS_REFERENCE_FIELDS['median'],
        'mean': GLOFAS_REFERENCE_FIELDS['mean'],
        'p25': 'discharge_p25',
        'p75': 'discharge_p75',
        'max': 'discharge_max',
        'min': 'discharge_min',
    }
)
_GLOFAS_REF_TO_KEY: Mapping[str, str] = MappingProxyType(
    {'control': 'deterministic', 'median': 'median', 'mean': 'mean'}
)
_GEOGLOWS_SERIES_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        'median': 'flow_med',
        'mean': 'flow_avg',
        'deterministic': 'high_res',
        'p25': 'flow_25p',
        'p75': 'flow_75p',
        'max': 'flow_max',
        'min': 'flow_min',
    }
)


def _nonneg_float(value: object) -> float | None:
    """Return a finite non-negative float, or `None`."""
    parsed = parse_finite_float(value)
    return parsed if (parsed is not None and parsed >= 0.0) else None


def floodhub_value_spec(
    fh_fc: Mapping[str, Any] | None,
    *,
    fh_is_q: bool | None = None,
) -> tuple[str, str, str]:
    """Return fail-closed `(record_key, display_unit, axis)` for FloodHub.

    Maps `value_type` `'discharge_m3s'` -> `'discharge'`, `'water_level_m'` ->
    `'water_level_m'`, else `'value'`. Requires matching canonical `unit`
    (`'CUBIC_METERS_PER_SECOND'` or `'METERS'`) before labeling `'m³/s'` or
    `'m'`, failing closed to `('unknown', 'unknown')` otherwise.
    """
    vtype = str((fh_fc or {}).get('value_type') or '').strip().lower()
    raw_unit = str((fh_fc or {}).get('unit') or '').strip().upper()
    rec_key = (
        'discharge'
        if vtype == 'discharge_m3s'
        else ('water_level_m' if vtype == 'water_level_m' else 'value')
    )
    if (
        vtype == 'discharge_m3s'
        and raw_unit == 'CUBIC_METERS_PER_SECOND'
        and fh_is_q is not False
    ):
        return rec_key, 'm³/s', 'discharge'
    if vtype == 'water_level_m' and raw_unit == 'METERS':
        return rec_key, 'm', 'stage'
    return rec_key, 'unknown', 'unknown'


def spread_confidence(
    central: float | None,
    p25: float | None,
    p75: float | None,
    *,
    live: bool = True,
) -> str:
    """Compute `'High'`/`'Medium'`/`'Low'` confidence from interquartile spread.

    Uses relative spread ``IQR / central = (p75 - p25) / central`` with cutoffs
    ``< 0.25`` (`'High'`), ``< 0.60`` (`'Medium'`), and ``>= 0.60`` (`'Low'`).
    Returns `'Low'` when `live` is `False`, and `'Medium'` when any input is
    non-finite, ``central <= 0``, or ``p75 < p25``.

    Args:
        central: Peak central forecast value.
        p25: Lower quartile (25th percentile) at peak time.
        p75: Upper quartile (75th percentile) at peak time.
        live: Whether the forecast is live.

    Returns:
        Confidence label: `'High'`, `'Medium'`, or `'Low'`.
    """
    if not live:
        return 'Low'
    c_val = parse_finite_float(central)
    lo_val = parse_finite_float(p25)
    hi_val = parse_finite_float(p75)
    if (
        c_val is None
        or lo_val is None
        or hi_val is None
        or c_val <= 0.0
        or hi_val < lo_val
    ):
        return 'Medium'
    rel = (hi_val - lo_val) / c_val
    if not math.isfinite(rel):
        return 'Medium'
    if rel < _HIGH_CONFIDENCE_REL_SPREAD:
        return 'High'
    if rel < _MEDIUM_CONFIDENCE_REL_SPREAD:
        return 'Medium'
    return 'Low'


def build_consensus_row(  # noqa: PLR0913, PLR0917
    model: str,
    status: str | None,
    peak: float | None,
    peak_time: str | None,
    rps: Mapping[str, Any] | None,
    thresholds_source: str | None,
    confidence: str,
    unit: str = 'm³/s',
    *,
    available: bool,
    independent: bool = True,
    **extra: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Build a single provider row for the Multi-Model Consensus Matrix.

    Args:
        model: Canonical provider key (`'floodhub'`, `'glofas'`, `'geoglows'`).
        status: Provider status (`'live'`, `'unavailable'`, `'severity_only'`).
        peak: Peak forecast value (sanitized to finite non-negative or `None`).
        peak_time: ISO date/timestamp of the peak.
        rps: Model-specific return-period thresholds mapping.
        thresholds_source: Provenance label for thresholds.
        confidence: Confidence label (`'High'`, `'Medium'`, `'Low'`, `'N/A'`).
        unit: Display unit (`'m³/s'`, `'m'`, or `'unknown'`).
        available: Whether the provider returned an active forecast or status.
        independent: Whether the row counts toward multi-model agreement.
        **extra: Provider-specific fields merged into the returned row.

    Returns:
        Strict-JSON-safe consensus row dictionary.
    """
    clean_peak = _nonneg_float(peak) if available else None
    cls = classify_exceedance(clean_peak, rps) if available else None
    assessed = cls is not None and cls['rank'] >= 0
    row: dict[str, Any] = {
        'model': model,
        'name': MAAS_MODEL_NAMES.get(model, model),
        'available': available,
        'status': status,
        'unit': unit,
        'peak_flow': round(clean_peak, 2) if clean_peak is not None else None,
        'peak_time': peak_time if clean_peak is not None else None,
        'return_period': cls['return_period'] if cls else None,
        'return_period_yrs': (
            estimate_return_period_years(clean_peak, rps)
            if (assessed and unit == 'm³/s')
            else None
        ),
        'exceedance_rank': cls['rank'] if cls else None,
        'exceedance_label': cls['label'] if cls else None,
        'risk_level': cls['risk_level'] if cls else 'UNKNOWN',
        'confidence': confidence if available else 'N/A',
        'thresholds_source': thresholds_source,
        'independent': independent,
    }
    row.update(extra)
    return row


def _exceedance_sort_key(
    rank: int, entry: Mapping[str, Any]
) -> tuple[int, float, int]:
    """Return tie-breaking sort key `(rank, return_period_yrs, risk_rank)`."""
    rp = parse_finite_float(entry.get('return_period_yrs'))
    return (
        int(rank),
        rp if rp is not None else -1.0,
        RISK_RANK.get(str(entry.get('risk_level') or ''), -1),
    )


def reach_exceedance_summary(
    glofas_fc: Mapping[str, Any] | None,
    glofas_rp: Mapping[str, Any] | None,
    geoglows_fc: Mapping[str, Any] | None,
    geoglows_rp: Mapping[str, Any] | None,
    *,
    glofas_reference: str = DEFAULT_GLOFAS_REFERENCE,
) -> dict[str, Any]:
    """Compute forecast-peak return-period exceedance of the reach.

    Evaluates GloFAS on `glofas_reference` (`'control'`, `'median'`, `'mean'`)
    and GEOGLOWS on `flow_med`. Unavailable or missing-peak models are recorded
    in `excluded_models`. Only assessed models (`rank >= 0`) govern; ties break
    by highest `return_period_yrs`, then `RISK_RANK`.

    Args:
        glofas_fc: Normalized `openhydronet.maas.glofas` forecast mapping.
        glofas_rp: GloFAS return-period thresholds mapping.
        geoglows_fc: Normalized `openhydronet.maas.geoglows` forecast mapping.
        geoglows_rp: GEOGLOWS return-period thresholds mapping.
        glofas_reference: Native GloFAS reference curve.

    Returns:
        Summary dictionary with governing exceedance class and `per_model`.

    Raises:
        TypeError: If `glofas_reference` is not a string or `None`.
        ValueError: If `glofas_reference` is unsupported.
    """
    gl_reference = normalize_glofas_reference(glofas_reference)
    gl_field = glofas_reference_field(gl_reference)
    per_model: dict[str, dict[str, Any]] = {}
    excluded: list[str] = []

    for key, fc, rps, value_key in (
        ('glofas', glofas_fc, glofas_rp, gl_field),
        ('geoglows', geoglows_fc, geoglows_rp, 'flow_med'),
    ):
        if fc is None:
            continue
        if not fc.get('available') or not fc.get('data'):
            excluded.append(key)
            continue
        raw_peak, when = window_peak(daily_series(fc.get('data'), value_key))
        peak = _nonneg_float(raw_peak)
        if peak is None:
            excluded.append(key)
            continue
        cls = classify_exceedance(peak, rps)
        assessed = cls['rank'] >= 0
        entry: dict[str, Any] = {
            'peak_flow': peak,
            'peak_time': when,
            'rank': cls['rank'],
            'label': cls['label'],
            'risk_level': cls['risk_level'],
            'return_period_yrs': (
                estimate_return_period_years(peak, rps) if assessed else None
            ),
            'thresholds_status': (rps or {}).get('status'),
        }
        if key == 'glofas':
            entry['reference'] = gl_reference
            entry['reference_field'] = gl_field
        per_model[key] = entry

    assessed_keys = [
        k
        for k, info in per_model.items()
        if info['rank'] >= 0 and info['rank'] in _EXCEEDANCE_BY_RANK
    ]
    if not assessed_keys:
        return {
            'rank': -1,
            'label': UNASSESSED_LABEL,
            'risk_level': 'UNKNOWN',
            'return_period': None,
            'color': UNASSESSED_COLOR,
            'governing_model': None,
            'per_model': per_model,
            'excluded_models': excluded,
            'unit': 'm³/s',
            'glofas_reference': gl_reference,
        }

    gov = max(
        assessed_keys,
        key=lambda k: _exceedance_sort_key(per_model[k]['rank'], per_model[k]),
    )
    out = dict(_EXCEEDANCE_BY_RANK[int(per_model[gov]['rank'])])
    out.update(
        {
            'governing_model': gov,
            'per_model': per_model,
            'excluded_models': excluded,
            'unit': 'm³/s',
            'glofas_reference': gl_reference,
        }
    )
    return out


def _assessed_rank(row: Mapping[str, Any]) -> int | None:
    """Return non-negative integer `exceedance_rank`, or `None`."""
    rank = row.get('exceedance_rank')
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        return None
    return rank


def build_flood_summary(
    consensus: Sequence[Mapping[str, Any]],
    fh_fc: Mapping[str, Any] | None,
    fh_status: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize overall multi-model flood warning status across models.

    Args:
        consensus: Sequence of consensus row mappings.
        fh_fc: Normalized `openhydronet.maas.floodhub` forecast mapping.
        fh_status: Optional FloodHub status mapping supplementing `fh_fc`.

    Returns:
        Dictionary summarizing FloodHub status, governing exceedance, model
        agreement counts (assessed models only), and overall risk level.
    """
    active = [
        r
        for r in consensus
        if r.get('available')
        and r.get('independent')
        and r.get('status') in ('live', 'severity_only')
    ]
    assessed = [
        (rank, r) for r in active if (rank := _assessed_rank(r)) is not None
    ]
    n_eval = len(assessed)
    n_exceed = sum(1 for rank, _ in assessed if rank >= 1)
    worst_rank, worst = (
        max(assessed, key=lambda item: _exceedance_sort_key(item[0], item[1]))
        if assessed
        else (None, None)
    )
    risks = [
        str(r['risk_level'])
        for r in active
        if r.get('risk_level') in RISK_RANK and r.get('risk_level') != 'UNKNOWN'
    ]
    overall = max(risks, key=lambda k: RISK_RANK[k]) if risks else 'UNKNOWN'
    fh_meta: Mapping[str, Any] = (
        fh_fc or {}
        if (fh_status is None or fh_status is fh_fc)
        else {**(fh_fc or {}), **fh_status}
    )
    return {
        'floodhub_severity': fh_meta.get('severity') or 'UNAVAILABLE',
        'floodhub_trend': fh_meta.get('trend'),
        'floodhub_severity_source': fh_meta.get('severity_source'),
        'return_period_exceedance': (
            worst['exceedance_label'] if worst is not None else 'Unknown'
        ),
        'return_period_exceedance_model': (
            worst['name'] if worst is not None else None
        ),
        'max_exceedance_rank': worst_rank,
        'models_exceeding_2yr': n_exceed,
        'independent_models_evaluated': n_eval,
        'overall_risk_level': overall,
        'agreement': (
            f'{n_exceed} of {n_eval} independent models forecast '
            '≥ 2-yr exceedance'
        ),
    }


def _normalize_timestamp(raw_time: object) -> str:
    """Validate and normalize an ISO-8601 timestamp to UTC ISO-Z format."""
    if not isinstance(raw_time, str):
        raise TypeError(f'Expected ISO-8601 timestamp string, got {raw_time!r}')
    cleaned = raw_time.strip()
    if (
        len(cleaned) < _ISO_DATE_LEN
        or len(cleaned) > _MAX_ISO_TIMESTAMP_LEN
        or cleaned[4] != '-'
        or cleaned[7] != '-'
        or (
            len(cleaned) > _ISO_DATE_LEN
            and (
                len(cleaned) < _ISO_MINUTE_LEN
                or cleaned[_ISO_DATE_LEN] not in ('T', 't', ' ')
                or ':' not in cleaned[_ISO_DATE_LEN:]
            )
        )
    ):
        raise ValueError(f'Invalid ISO-8601 timestamp {raw_time!r}')
    iso_text = (
        f'{cleaned[:-1]}+00:00' if cleaned.endswith(('Z', 'z')) else cleaned
    )
    try:
        parsed = datetime.fromisoformat(iso_text)
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(UTC)
    except OverflowError as exc:
        raise ValueError(
            f'ISO-8601 timestamp out of UTC range: {raw_time!r}'
        ) from exc
    return (
        f'{parsed.year:04d}-{parsed.month:02d}-{parsed.day:02d}'
        f'T{parsed.hour:02d}:{parsed.minute:02d}:{parsed.second:02d}Z'
    )


def _infer_cadence_label(timestamps: Sequence[str]) -> str:
    """Infer a cadence label (`'hourly'`, `'3-hourly'`, `'daily'`, etc.)."""
    sorted_ts = sorted(set(timestamps))
    if len(sorted_ts) >= _MIN_CADENCE_SAMPLES:
        parsed_ts = [datetime.fromisoformat(ts) for ts in sorted_ts]
        diffs_seconds = [
            (b - a).total_seconds()
            for a, b in itertools.pairwise(parsed_ts)
            if b > a
        ]
        if diffs_seconds:
            median_s = statistics.median(diffs_seconds)
            median_h = median_s / _SECONDS_PER_HOUR
            for target_h, tol_h, label in _NAMED_CADENCES:
                if abs(median_h - target_h) < tol_h:
                    return label
            if median_s < _SECONDS_PER_MINUTE:
                rounded_s = round(median_s, 2)
                return (
                    f'{rounded_s:g}-second' if rounded_s > 0 else 'sub-second'
                )
            if median_s < _SECONDS_PER_HOUR:
                return f'{round(median_s / _SECONDS_PER_MINUTE, 2):g}-minute'
            if median_h >= _HOURS_PER_DAY:
                days = median_h / _HOURS_PER_DAY
                nearest = round(days)
                if (
                    nearest >= _MIN_CADENCE_SAMPLES
                    and abs(days - nearest) < _WHOLE_DAY_TOLERANCE
                ):
                    return f'{nearest}-daily'
            return f'{round(median_h, 2):g}-hourly'
    return (
        '3-hourly'
        if any(not ts.endswith('T00:00:00Z') for ts in sorted_ts)
        else 'daily'
    )


def _extract_series_map(
    records: Sequence[Mapping[str, Any]] | None,
    field_map: Mapping[str, str],
) -> tuple[dict[str, dict[str, float]], set[str]]:
    """Extract `{out_key: {iso_utc: val}}` and timestamps in a single pass."""
    series: dict[str, dict[str, float]] = {k: {} for k in field_map}
    timestamps: set[str] = set()
    for record in records or ():
        if not isinstance(record, Mapping):
            raise TypeError(
                f'Expected mapping record in forecast data, got {record!r}'
            )
        ts = _normalize_timestamp(record.get('time'))
        for out_key, rec_key in field_map.items():
            val = parse_finite_float(record.get(rec_key))
            if val is not None:
                series[out_key][ts] = round(val, 2)
                timestamps.add(ts)
    return series, timestamps


def _align_ensemble_members(
    fc: Mapping[str, Any] | None,
    dates: Sequence[str],
    *,
    provider: str = 'ensemble',
) -> dict[str, list[float | None]]:
    """Align provider ensemble member arrays onto `dates`."""
    if not isinstance(fc, Mapping):
        return {}
    raw_members = fc.get('ensemble_members')
    if not isinstance(raw_members, Mapping) or not raw_members:
        return {}
    raw_times: list[str] = []
    for record in fc.get('data') or ():
        if not isinstance(record, Mapping):
            raise TypeError(
                f'Expected mapping record in {provider} data, got {record!r}'
            )
        raw_times.append(_normalize_timestamp(record.get('time')))
    aligned: dict[str, list[float | None]] = {}
    for member_key, vals in sorted(
        raw_members.items(), key=lambda kv: str(kv[0])
    ):
        if not isinstance(vals, Sequence) or isinstance(vals, (str, bytes)):
            raise TypeError(
                f'Expected sequence for {provider} member {member_key!r}'
            )
        if len(vals) != len(raw_times):
            logger.warning(
                '%s ensemble member %r length (%d) != data length (%d); '
                'aligning common prefix.',
                provider,
                member_key,
                len(vals),
                len(raw_times),
            )
        member_series = {
            ts: fv
            for ts, raw_v in zip(raw_times, vals, strict=False)
            if (fv := parse_finite_float(raw_v)) is not None
        }
        aligned[str(member_key)] = align_daily_series(member_series, dates)
    return aligned


def build_aligned_timeline(  # noqa: PLR0913
    models: Sequence[str],
    fh_fc: Mapping[str, Any] | None,
    gl_fc: Mapping[str, Any] | None = None,
    gg_fc: Mapping[str, Any] | None = None,
    *,
    fh_is_q: bool | None = None,
    glofas_reference: str = DEFAULT_GLOFAS_REFERENCE,
) -> dict[str, Any]:
    """Build a timestamp-aligned timeline at each requested model's cadence.

    Args:
        models: Sequence of requested provider keys.
        fh_fc: Normalized `openhydronet.maas.floodhub` forecast mapping.
        gl_fc: Normalized `openhydronet.maas.glofas` forecast mapping.
        gg_fc: Normalized `openhydronet.maas.geoglows` forecast mapping.
        fh_is_q: Optional keyword-only flag restricting FloodHub discharge
            labeling when `False`; `None` derives units from `fh_fc`.
        glofas_reference: Native GloFAS curve (`'control'`, `'median'`,
            `'mean'`).

    Returns:
        Dictionary containing `'dates'`, `'unit'`, `'series'`, and `'status'`.

    Raises:
        TypeError: If `models`, forecast records, or member arrays have
            invalid types.
        ValueError: If `models`, `glofas_reference`, or any timestamp is
            invalid.
    """
    gl_ref = normalize_glofas_reference(glofas_reference)
    requested = set(normalize_requested_models(models))
    fh_rec_key, fh_unit, fh_axis = floodhub_value_spec(fh_fc, fh_is_q=fh_is_q)

    def _active(name: str, fc: Mapping[str, Any] | None) -> bool:
        return name in requested and bool(fc) and fc.get('available', True)

    fh_s, fh_ts = (
        _extract_series_map(fh_fc.get('data'), {'central': fh_rec_key})
        if _active('floodhub', fh_fc) and fh_fc is not None
        else ({'central': {}}, set())
    )
    gl_s, gl_ts = (
        _extract_series_map(gl_fc.get('data'), _GLOFAS_SERIES_FIELDS)
        if _active('glofas', gl_fc) and gl_fc is not None
        else ({}, set())
    )
    gg_s, gg_ts = (
        _extract_series_map(gg_fc.get('data'), _GEOGLOWS_SERIES_FIELDS)
        if _active('geoglows', gg_fc) and gg_fc is not None
        else ({}, set())
    )

    dates = sorted(fh_ts | gl_ts | gg_ts)
    series: dict[str, Any] = {}
    if fh_ts:
        fh_vals = align_daily_series(fh_s['central'], dates)
        typed_key = (
            'discharge'
            if fh_axis == 'discharge'
            else ('water_level_m' if fh_axis == 'stage' else 'value')
        )
        series['floodhub'] = {
            'central': fh_vals,
            typed_key: fh_vals,
            'unit': fh_unit,
            'axis': fh_axis,
            'cadence': _infer_cadence_label(tuple(fh_ts)),
        }
    if gl_ts:
        gl_al = {k: align_daily_series(c, dates) for k, c in gl_s.items()}
        series['glofas'] = {
            'central': gl_al[_GLOFAS_REF_TO_KEY[gl_ref]],
            'reference': gl_ref,
            **gl_al,
            'members': _align_ensemble_members(gl_fc, dates, provider='glofas'),
            'cadence': _infer_cadence_label(tuple(gl_ts)),
        }
    if gg_ts:
        gg_al = {k: align_daily_series(c, dates) for k, c in gg_s.items()}
        series['geoglows'] = {
            'central': gg_al['median'],
            **gg_al,
            'members': _align_ensemble_members(
                gg_fc, dates, provider='geoglows'
            ),
            'cadence': _infer_cadence_label(tuple(gg_ts)),
        }

    only_fh = set(series) == {'floodhub'} or (
        not series and requested == {'floodhub'} and fh_fc is not None
    )
    return {
        'dates': dates,
        'unit': fh_unit if only_fh else 'm³/s',
        'series': series,
        'status': {
            name: (fc.get('status') if (name in requested and fc) else None)
            for name, fc in (
                ('floodhub', fh_fc),
                ('glofas', gl_fc),
                ('geoglows', gg_fc),
            )
        },
    }
