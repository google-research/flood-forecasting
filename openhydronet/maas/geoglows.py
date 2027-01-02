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

"""GEOGLOWS ECMWF v2 REST and Zarr client for forecasts and return periods."""

from __future__ import annotations

import bz2
import contextlib
import logging
import lzma
import math
import re
import stat
import struct
import threading
import time
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta, timezone
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, TypeGuard

import numpy as np
import requests

from openhydronet.maas._io import (
    MtimeFileCache,
    finalize_archive_series,
    open_archive_dataset,
    open_npz_archive,
)
from openhydronet.maas.config import (
    CANONICAL_RETURN_PERIODS,
    DEFAULT_HTTP_TIMEOUT_S,
    DEFAULT_RETURN_PERIOD_METHOD,
    GEOGLOWS_BASE_URL,
    GEOGLOWS_CLOUDFRONT_URL,
    MAX_LAT,
    MAX_LON,
    MIN_LAT,
    MIN_LON,
    OFFICIAL_GEOGLOWS_RP_YEARS,
    parse_finite_float,
    parse_int,
    utc_calendar_day,
)
from openhydronet.maas.networks import (
    as_linkno,
    is_geoglows_river_id,
    load_snap_index,
    snap_geoglows_reach_from_network,
)
from openhydronet.maas.thresholds import (
    gumbel_quantile_from_return_periods,
    normalize_return_period_method,
    summarize_reanalysis_return_periods,
)
from openhydronet.utils.http import (
    ThreadLocalSessionMixin,
    build_http_session,
    close_response,
    request_bounded,
    validate_https_url,
    validate_timeout,
)
from openhydronet.utils.safety import (
    assert_no_symlink_components,
    is_link_or_junction,
)

if TYPE_CHECKING:
    from pathlib import Path

_MIN_RP_COUNT = 3
logger = logging.getLogger(__name__)
_MIN_RETRO_YEARS = 8
_ENSEMBLE_MEMBER_COUNT = 51
_HIGH_RES_MEMBER_NUM = 52
_CANONICAL_RP_YEARS: tuple[int, ...] = (2, 5, 20, 100)

_STDLIB_ZARR_CODECS: frozenset[str] = frozenset({'zlib', 'gzip', 'bz2', 'lzma'})
_BINARY_ZARR_CODECS: frozenset[str] = frozenset({'blosc', 'lz4', 'zstd'})
_ALLOWED_ZARR_CODECS: frozenset[str] = (
    frozenset({'none'}) | _STDLIB_ZARR_CODECS | _BINARY_ZARR_CODECS
)
_BINARY_CODEC_ATTRS: dict[str, str] = {
    'blosc': 'Blosc',
    'lz4': 'LZ4',
    'zstd': 'Zstd',
}
_ALLOWED_LZMA_FORMATS: frozenset[int] = frozenset(
    {lzma.FORMAT_AUTO, lzma.FORMAT_XZ, lzma.FORMAT_ALONE}
)
_ALLOWED_ZARR_DTYPES: frozenset[str] = frozenset(
    {
        '|i1',
        '|u1',
        *(f'{e}{k}{b}' for e in '<>' for k in 'iu' for b in (2, 4, 8)),
        *(f'{e}f{b}' for e in '<>' for b in (4, 8)),
    }
)
_ALLOWED_DIM_SEPARATORS: frozenset[str] = frozenset({'.', '/'})
_ALLOWED_ZARR_ORDERS: frozenset[str] = frozenset({'C', 'F'})
_EXPECTED_QOUT_DIMS: tuple[str, str, str] = ('ensemble', 'time', 'rivid')

_MAX_ZMETADATA_BYTES: int = 4 * 1024 * 1024  # 4 MiB
_MAX_ZARR_PAYLOAD_BYTES: int = 64 * 1024 * 1024  # 64 MiB
_MIN_LZMA_MEMLIMIT_BYTES: int = 16 * 1024 * 1024  # 16 MiB
_MAX_TIME_CHUNKS: int = 2000
_MAX_CF_TIME_UNITS_LEN: int = 256
_MAX_CF_TIME_OFFSET_SECONDS: float = 3.0e11  # ~9500 years
_BLOSC_HEADER_BYTES: int = 16
_LZ4_HEADER_BYTES: int = 4
_ZSTD_MIN_HEADER_BYTES: int = 5
_ZSTD_MAGIC: bytes = b'\x28\xb5\x2f\xfd'
_ZSTD_DID_SIZES: tuple[int, int, int, int] = (0, 1, 2, 4)
_ZSTD_FCS_SPECS: tuple[tuple[int, str, int], ...] = (
    (1, '<B', 0),
    (2, '<H', 256),
    (4, '<I', 0),
    (8, '<Q', 0),
)
_GZIP_WBITS: int = 16 + zlib.MAX_WBITS
_ISO_DATE_LEN: int = 10
_BINARY_HEADERS: dict[str, str] = {'Accept-Encoding': 'identity'}
_DECODE_ERRORS = (zlib.error, lzma.LZMAError, OSError, RuntimeError)
_CLOUDFRONT_ERRORS = (
    requests.RequestException,
    ValueError,
    TypeError,
    OSError,
    EOFError,
)
_PCT_KEYS: tuple[str, ...] = (
    'flow_min',
    'flow_25p',
    'flow_med',
    'flow_75p',
    'flow_max',
)
_FORECAST_EXTRA_FIELDS: tuple[str, ...] = (
    'flow_max',
    'flow_min',
    'flow_25p',
    'flow_75p',
)

_CF_TIME_UNITS_RE = re.compile(
    r'^(seconds?|minutes?|hours?|days?)\s+since\s+(\S[^\r\n]*)$',
    re.IGNORECASE,
)
_CF_REF_DATETIME_RE = re.compile(
    r'^(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})'
    r'(?:[T\s]+(?P<H>\d{1,2}):(?P<M>\d{1,2})'
    r'(?::(?P<S>\d{1,2})(?:\.(?P<frac>\d+))?)?)?'
    r'\s*(?P<tz>Z|UTC|GMT|[+-]\d{2}:?\d{2})?$',
    re.IGNORECASE,
)
_CF_UNIT_SECONDS: dict[str, float] = {
    'second': 1.0,
    'minute': 60.0,
    'hour': 3600.0,
    'day': 86400.0,
}

_RETRO_SOURCE_BY_METHOD: dict[str, str] = {
    'gema': (
        'GEOGLOWS v2 retrospective simulation '
        '(USGS Bulletin 17C EMA fit computed locally)'
    ),
    'weibull': (
        'GEOGLOWS v2 retrospective simulation '
        '(empirical Weibull fit computed locally)'
    ),
    'gumbel': 'GEOGLOWS v2 retrospective simulation (EV1 fit computed locally)',
}

_GEOGLOWS_CACHE_LOCK = threading.Lock()
_GEOGLOWS_RP_TABLE: MtimeFileCache[dict[str, Any]] = MtimeFileCache()
_ZARR_RIVID_INDEX: MtimeFileCache[dict[str, np.ndarray]] = MtimeFileCache()
_ZARR_STORE_META: dict[str, dict[str, Any]] = {}


def _is_seq(obj: object) -> TypeGuard[Sequence[Any]]:
    """Return True for non-string/non-bytes sequences."""
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes))


def _instantiate_binary_codec(codec_id: str) -> Any:  # noqa: ANN401
    """Instantiate an allowlisted `numcodecs` binary decoder directly."""
    import numcodecs  # noqa: PLC0415

    attr = _BINARY_CODEC_ATTRS.get(codec_id)
    if attr is None:
        raise ValueError(f'Unsupported binary Zarr codec id: {codec_id!r}.')
    return getattr(numcodecs, attr)()


def _get_safe_zarr_codec(compressor: object) -> dict[str, Any]:
    """Validate `compressor` against an allowlist and build a safe descriptor.

    Accepts `None` (uncompressed Zarr v2) and allowlisted codec IDs; builds
    binary decoders directly without calling `numcodecs.get_codec`.
    """
    if compressor is None:
        return {'id': 'none'}
    if not isinstance(compressor, Mapping):
        raise ValueError(  # noqa: TRY004
            'Invalid Zarr compressor specification: expected a mapping or '
            f'None, got {type(compressor).__name__}.'
        )
    codec_id = compressor.get('id')
    if not isinstance(codec_id, str) or codec_id not in _ALLOWED_ZARR_CODECS:
        raise ValueError(
            f'Disallowed Zarr compressor id {codec_id!r}; expected one of '
            f'{sorted(_ALLOWED_ZARR_CODECS)}.'
        )
    if codec_id == 'lzma':
        if compressor.get('filters'):
            raise ValueError('Custom LZMA filters are not permitted.')
        raw_fmt = compressor.get('format', lzma.FORMAT_AUTO)
        if (
            isinstance(raw_fmt, bool)
            or not isinstance(raw_fmt, int)
            or raw_fmt not in _ALLOWED_LZMA_FORMATS
        ):
            raise ValueError(f'Disallowed LZMA format: {raw_fmt!r}.')
        return {'id': 'lzma', 'config': {'format': raw_fmt}}
    if codec_id in _BINARY_ZARR_CODECS:
        return {'id': codec_id, 'codec': _instantiate_binary_codec(codec_id)}
    return {'id': codec_id}


def _parse_zstd_frame_content_size(raw: bytes) -> int:
    """Parse RFC 8878 Zstd `Frame_Content_Size`, rejecting unknown sizes."""
    if len(raw) < _ZSTD_MIN_HEADER_BYTES or raw[:4] != _ZSTD_MAGIC:
        raise ValueError('Invalid Zstd frame header in Zarr chunk.')
    fhd = raw[4]
    if fhd & 0x08:
        raise ValueError('Invalid Zstd frame header reserved bit.')
    fcs_flag, single_seg = (fhd >> 6) & 0x03, bool((fhd >> 5) & 0x01)
    if fcs_flag == 0 and not single_seg:
        raise ValueError(
            'Zstd Zarr chunk omits Frame_Content_Size and cannot be '
            'safely bounded before allocation.'
        )
    offset = (
        _ZSTD_MIN_HEADER_BYTES
        + (0 if single_seg else 1)
        + _ZSTD_DID_SIZES[fhd & 0x03]
    )
    n_bytes, fmt, add_val = _ZSTD_FCS_SPECS[fcs_flag]
    if len(raw) < offset + n_bytes:
        raise ValueError('Truncated Zstd frame header.')
    return int(struct.unpack_from(fmt, raw, offset)[0]) + add_val


def _decode_stdlib_bounded(
    raw: bytes,
    codec_id: str,
    codec_spec: Mapping[str, Any],
    expected_bytes: int,
) -> bytes:
    """Stream-decompress `zlib`/`gzip`/`bz2`/`lzma` with hard output cap."""
    try:
        if codec_id == 'zlib':
            decomp: Any = zlib.decompressobj(zlib.MAX_WBITS)
        elif codec_id == 'gzip':
            decomp = zlib.decompressobj(_GZIP_WBITS)
        elif codec_id == 'bz2':
            decomp = bz2.BZ2Decompressor()
        else:
            cfg = codec_spec.get('config')
            raw_fmt = codec_spec.get(
                'format',
                cfg.get('format', lzma.FORMAT_AUTO)
                if isinstance(cfg, Mapping)
                else lzma.FORMAT_AUTO,
            )
            memlimit = min(
                _MAX_ZARR_PAYLOAD_BYTES,
                max(expected_bytes * 2, _MIN_LZMA_MEMLIMIT_BYTES),
            )
            decomp = lzma.LZMADecompressor(
                format=int(raw_fmt), memlimit=memlimit
            )
        out = decomp.decompress(raw, max_length=expected_bytes + 1)
    except _DECODE_ERRORS as exc:
        raise ValueError(f'Failed to decode Zarr chunk: {exc}') from exc

    if len(out) > expected_bytes or not decomp.eof:
        raise ValueError('Decompressed Zarr chunk exceeds expected size.')
    if getattr(decomp, 'unconsumed_tail', b'') or getattr(
        decomp, 'unused_data', b''
    ):
        raise ValueError('Unexpected trailing bytes in Zarr chunk stream.')
    if len(out) != expected_bytes:
        raise ValueError(
            f'Decompressed Zarr chunk size ({len(out)}) != {expected_bytes}.'
        )
    return bytes(out)


def _validate_binary_chunk_header(
    raw: bytes, codec_id: str, expected_bytes: int
) -> None:
    """Inspect binary codec headers and reject oversized/corrupt chunks."""
    if codec_id == 'blosc':
        if len(raw) < _BLOSC_HEADER_BYTES:
            raise ValueError('Truncated Blosc Zarr chunk.')
        nbytes = int(struct.unpack_from('<I', raw, 4)[0])
        cbytes = int(struct.unpack_from('<I', raw, 12)[0])
        if cbytes < _BLOSC_HEADER_BYTES or cbytes != len(raw):
            raise ValueError('Corrupt Blosc chunk compressed length.')
    elif codec_id == 'lz4':
        if len(raw) < _LZ4_HEADER_BYTES:
            raise ValueError('Truncated LZ4 Zarr chunk.')
        nbytes = int(struct.unpack_from('<I', raw, 0)[0])
    elif codec_id == 'zstd':
        nbytes = _parse_zstd_frame_content_size(raw)
    else:
        raise ValueError(f'Unsupported Zarr codec id: {codec_id!r}.')
    if nbytes != expected_bytes:
        raise ValueError(
            f'{codec_id} uncompressed size ({nbytes}) != {expected_bytes}.'
        )


def _decode_zarr_chunk_bounded(
    raw: bytes, codec_spec: Mapping[str, Any], expected_bytes: int
) -> bytes:
    """Decompress a Zarr chunk while enforcing a hard `expected_bytes` cap."""
    if not 0 < expected_bytes <= _MAX_ZARR_PAYLOAD_BYTES:
        raise ValueError(f'Invalid expected Zarr chunk size: {expected_bytes}.')
    codec_id = str(codec_spec['id'])
    if codec_id == 'none':
        if len(raw) != expected_bytes:
            raise ValueError(
                f'Raw Zarr chunk size ({len(raw)}) != {expected_bytes}.'
            )
        return bytes(raw)
    if codec_id in _STDLIB_ZARR_CODECS:
        return _decode_stdlib_bounded(raw, codec_id, codec_spec, expected_bytes)
    _validate_binary_chunk_header(raw, codec_id, expected_bytes)
    codec = codec_spec.get('codec') or _instantiate_binary_codec(codec_id)
    try:
        decoded = codec.decode(raw, out=bytearray(expected_bytes))
    except (*_DECODE_ERRORS, ValueError) as exc:
        raise ValueError(f'Failed to decode Zarr chunk: {exc}') from exc
    if len(decoded) != expected_bytes:
        raise ValueError(
            f'Decoded Zarr chunk size ({len(decoded)}) != {expected_bytes}.'
        )
    return bytes(decoded)


def _validate_positive_int_tuple(
    raw: object, *, ndim: int, label: str
) -> tuple[int, ...]:
    """Validate a Zarr `shape`/`chunks` tuple of strictly positive ints."""
    if not _is_seq(raw) or len(raw) != ndim:
        raise ValueError(f'Zarr `{label}` must be a sequence of length {ndim}.')
    if not all(
        not isinstance(x, bool) and isinstance(x, int) and x > 0 for x in raw
    ):
        raise ValueError(f'Zarr `{label}` entries must be positive integers.')
    return tuple(int(x) for x in raw)


def _validate_zarr_attrs(
    attrs: object, *, expected_dims: tuple[str, ...] | None = None
) -> Mapping[str, Any]:
    """Validate `.zattrs` rejecting unsupported CF packing or wrong dims."""
    if attrs is None:
        return {}
    if not isinstance(attrs, Mapping):
        raise ValueError('Zarr `.zattrs` must be a mapping.')  # noqa: TRY004
    for key, identity in (('scale_factor', 1.0), ('add_offset', 0.0)):
        if key in attrs and parse_finite_float(attrs[key]) != identity:
            raise ValueError(f'Unsupported Zarr `{key}`: {attrs[key]!r}.')
    if expected_dims is not None and '_ARRAY_DIMENSIONS' in attrs:
        dims = attrs['_ARRAY_DIMENSIONS']
        if not _is_seq(dims) or tuple(str(d) for d in dims) != expected_dims:
            raise ValueError(
                f'Unexpected Zarr `_ARRAY_DIMENSIONS` {dims!r}; '
                f'expected {list(expected_dims)!r}.'
            )
    return attrs


def _validate_zarr_array_meta(
    zarray: Mapping[str, Any], *, ndim: int, label: str
) -> dict[str, Any]:
    """Validate a Zarr v2 `.zarray` mapping before any decompression."""
    if zarray.get('filters'):
        raise ValueError(f'Unsupported Zarr filters on `{label}`.')
    dtype_str = zarray.get('dtype')
    if not isinstance(dtype_str, str) or dtype_str not in _ALLOWED_ZARR_DTYPES:
        raise ValueError(f'Disallowed Zarr dtype {dtype_str!r} on `{label}`.')
    dtype = np.dtype(dtype_str)
    shape = _validate_positive_int_tuple(
        zarray.get('shape'), ndim=ndim, label=f'{label}.shape'
    )
    chunks = _validate_positive_int_tuple(
        zarray.get('chunks'), ndim=ndim, label=f'{label}.chunks'
    )
    order = str(zarray.get('order') or 'C').upper()
    sep = str(zarray.get('dimension_separator') or '.')
    if order not in _ALLOWED_ZARR_ORDERS:
        raise ValueError(f'Invalid Zarr order {order!r} on `{label}`.')
    if sep not in _ALLOWED_DIM_SEPARATORS:
        raise ValueError(f'Invalid dimension_separator {sep!r} on `{label}`.')
    chunk_bytes = math.prod(chunks) * dtype.itemsize
    if not 0 < chunk_bytes <= _MAX_ZARR_PAYLOAD_BYTES:
        raise ValueError(
            f'Zarr `{label}` chunk size ({chunk_bytes} bytes) exceeds limit.'
        )
    return {
        'dtype': dtype,
        'shape': shape,
        'chunks': chunks,
        'order': order,
        'sep': sep,
        'chunk_bytes': chunk_bytes,
        'codec': _get_safe_zarr_codec(zarray.get('compressor')),
        'fill_value': zarray.get('fill_value'),
    }


def _collect_fill_values(
    zarray_fill: object, zattrs: Mapping[str, Any]
) -> tuple[float, ...]:
    """Extract finite numeric fill sentinels from `.zarray` and `.zattrs`."""
    fills: list[float] = []
    if (fv := parse_finite_float(zarray_fill)) is not None and fv != 0.0:
        fills.append(fv)
    for k in ('_FillValue', 'missing_value'):
        av = parse_finite_float(zattrs[k]) if k in zattrs else None
        if av is not None and av not in fills:
            fills.append(av)
    return tuple(fills)


def _parse_cf_time_units(units_str: str) -> tuple[datetime, float]:
    """Parse CF time units (e.g. `'days since 1940-1-1 0:00:00 UTC'`)."""
    raw = str(units_str or '')
    if len(raw) > _MAX_CF_TIME_UNITS_LEN:
        raise ValueError(
            f'CF time units string exceeds {_MAX_CF_TIME_UNITS_LEN} characters.'
        )
    cleaned = raw.strip()
    match = _CF_TIME_UNITS_RE.match(cleaned)
    if match is None:
        raise ValueError(f'Unsupported CF time units string: {units_str!r}.')
    rm = _CF_REF_DATETIME_RE.match(match.group(2))
    if rm is None:
        raise ValueError(f'Unsupported CF reference timestamp: {units_str!r}.')
    frac, tz_raw = rm.group('frac'), (rm.group('tz') or '').upper()
    try:
        if tz_raw in ('', 'Z', 'UTC', 'GMT'):
            tzinfo = UTC
        else:
            sgn, dig = (
                (1 if tz_raw[0] == '+' else -1),
                tz_raw[1:].replace(':', ''),
            )
            tzinfo = timezone(
                timedelta(hours=sgn * int(dig[:2]), minutes=sgn * int(dig[2:4]))
            )
        ref_dt = datetime(
            int(rm.group('y')),
            int(rm.group('m')),
            int(rm.group('d')),
            int(rm.group('H') or 0),
            int(rm.group('M') or 0),
            int(rm.group('S') or 0),
            int(frac[:6].ljust(6, '0')) if frac else 0,
            tzinfo=tzinfo,
        ).astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f'Invalid CF timestamp: {units_str!r}.') from exc
    return ref_dt, _CF_UNIT_SECONDS[match.group(1).lower().rstrip('s')]


def _decode_cf_iso_times(t_offsets: np.ndarray, units_str: str) -> list[str]:
    """Convert CF numeric time offsets into canonical UTC ISO-8601 strings."""
    base_dt, unit_s = _parse_cf_time_units(units_str)
    iso_times: list[str] = []
    for raw_off in t_offsets:
        off = parse_finite_float(raw_off)
        if off is None:
            raise ValueError('Non-finite CF time offset in Zarr time array.')
        delta_s = off * unit_s
        if (
            not math.isfinite(delta_s)
            or abs(delta_s) > _MAX_CF_TIME_OFFSET_SECONDS
        ):
            raise ValueError(f'CF time offset out of range: {raw_off!r}.')
        try:
            dt = base_dt + timedelta(seconds=delta_s)
        except OverflowError as exc:
            raise ValueError(f'CF time offset overflow: {raw_off!r}.') from exc
        iso_times.append(dt.strftime('%Y-%m-%dT%H:%M:%SZ'))
    return iso_times


def _nonneg_rounded_at(
    seq: Sequence[Any], idx: int, ndigits: int = 2
) -> float | None:
    """Return rounded non-negative finite float at `seq[idx]`, else `None`."""
    if idx < 0 or idx >= len(seq):
        return None
    raw = parse_finite_float(seq[idx])
    return round(raw, ndigits) if raw is not None and raw >= 0.0 else None


def _geoglows_forecast_payload(
    river_id: int,
    records: list[dict[str, Any]],
    ensemble_members: dict[str, list[float | None]],
) -> dict[str, Any]:
    """Build a canonical GEOGLOWS forecast response mapping."""
    has_live = bool(records)
    return {
        'model': 'geoglows',
        'available': has_live,
        'status': 'live' if has_live else 'unavailable',
        'river_id': river_id,
        'unit': 'CUBIC_METERS_PER_SECOND',
        'data': records,
        'ensemble_members': ensemble_members,
    }


def parse_geoglows_forecast_response(
    payload: Mapping[str, Any] | None,
    river_id: int,
) -> dict[str, Any]:
    """Parse GEOGLOWS `/forecaststats/{river_id}` JSON into normalized records.

    Skips rows where both `flow_med` and `flow_avg` are missing/negative
    sentinels, filters negative sentinels to `None`, and keeps `ensemble_52`
    separate as `high_res` rather than inside `ensemble_members`.
    """
    records: list[dict[str, Any]] = []
    ensemble_members: dict[str, list[float | None]] = {}
    if isinstance(payload, Mapping) and 'datetime' in payload:
        meds, avgs = (
            payload.get('flow_med') or (),
            payload.get('flow_avg') or (),
        )
        extras = {k: payload.get(k) or () for k in _FORECAST_EXTRA_FIELDS}
        high_res = payload.get('high_res') or ()
        raw_52 = payload.get('ensemble_52') or payload.get('member52')
        ens52: Sequence[Any] = raw_52 if _is_seq(raw_52) else ()
        kept: list[int] = []
        for i, raw_t in enumerate(payload.get('datetime') or ()):
            med_val = _nonneg_rounded_at(meds, i)
            avg_val = _nonneg_rounded_at(avgs, i)
            if med_val is None and avg_val is None:
                continue
            kept.append(i)
            hres_val = _nonneg_rounded_at(high_res, i)
            if hres_val is None:
                hres_val = _nonneg_rounded_at(ens52, i)
            records.append(
                {
                    'time': str(raw_t),
                    'flow_med': med_val,
                    'flow_avg': avg_val,
                    **{k: _nonneg_rounded_at(s, i) for k, s in extras.items()},
                    'high_res': hres_val,
                }
            )
        for mk, seq in sorted(payload.items()):
            if not str(mk).startswith(('ensemble_', 'member')) or not _is_seq(
                seq
            ):
                continue
            sfx = str(mk).replace('ensemble_', '').replace('member', '').strip()
            is_num = sfx.isascii() and sfx.isdigit()
            if is_num and int(sfx) == _HIGH_RES_MEMBER_NUM:
                continue
            key = f'member{int(sfx):02d}' if is_num else str(mk)
            ensemble_members[key] = [_nonneg_rounded_at(seq, i) for i in kept]

    return _geoglows_forecast_payload(river_id, records, ensemble_members)


def _extract_rp_entry(
    out: dict[str, float], river_id: int, period: object, value: object
) -> None:
    """Parse a single `(period, value)` return-period entry into `out`."""
    val_inner = value
    if isinstance(val_inner, Mapping):
        if str(river_id) in val_inner:
            val_inner = val_inner[str(river_id)]
        elif river_id in val_inner:
            val_inner = val_inner[river_id]
        elif len(val_inner) == 1 and not any(
            is_geoglows_river_id(k) for k in val_inner
        ):
            val_inner = next(iter(val_inner.values()))
        else:
            return
    if isinstance(val_inner, list):
        val_inner = val_inner[0] if val_inner else None
    cleaned = str(period).strip().lower().replace('return_period_', '')
    p_float = parse_finite_float(cleaned)
    if p_float is None or not p_float.is_integer():
        return
    t, fv = int(p_float), parse_finite_float(val_inner)
    if fv is not None and fv > 0.0 and t in OFFICIAL_GEOGLOWS_RP_YEARS:
        out.setdefault(f'return_period_{t}', round(fv, 2))


def _fill_canonical_return_periods(out: dict[str, float]) -> None:
    """Populate any missing canonical return periods via EV1 interpolation."""
    for t_req in _CANONICAL_RP_YEARS:
        req_key = f'return_period_{t_req}'
        if req_key not in out:
            q_val = gumbel_quantile_from_return_periods(out, float(t_req))
            if q_val is not None:
                out[req_key] = q_val


def _has_conflicting_river_id(
    payload: Mapping[str, Any], river_id: int
) -> bool:
    """Return True when `payload` declares a different 9-digit river ID."""
    for id_key in ('river_id', 'rivid'):
        declared = parse_int(payload[id_key]) if id_key in payload else None
        if (
            declared is not None
            and is_geoglows_river_id(declared)
            and declared != int(river_id)
        ):
            return True
    return False


def _collect_rp_candidates(
    payload: Mapping[str, Any], river_id: int
) -> list[Mapping[str, Any]] | None:
    """Gather top-level and nested RP dicts, rejecting conflicting river IDs."""
    if _has_conflicting_river_id(payload, river_id):
        return None
    candidates: list[Mapping[str, Any]] = [payload]
    for key in (
        str(river_id),
        'return_periods',
        'returnperiods',
        'gumbel',
        'data',
    ):
        sub = payload.get(key)
        if isinstance(sub, Mapping):
            if _has_conflicting_river_id(sub, river_id):
                return None
            candidates.append(sub)
    return candidates


def parse_geoglows_return_periods_payload(
    payload: object, river_id: int
) -> dict[str, float] | None:
    """Parse GEOGLOWS v2 `/returnperiods` JSON payload variants."""
    if not isinstance(payload, Mapping):
        return None
    candidates = _collect_rp_candidates(payload, river_id)
    if candidates is None:
        return None

    out: dict[str, float] = {}
    for cand in candidates:
        for key, val in cand.items():
            skey = str(key).strip()
            if skey.startswith('return_period_') or (
                skey.isascii() and skey.isdigit()
            ):
                _extract_rp_entry(out, river_id, key, val)
    periods = payload.get('return_period')
    values = (
        payload.get('gumbel')
        if payload.get('gumbel') is not None
        else payload.get('logpearson3')
    )
    if not out and isinstance(periods, list) and isinstance(values, list):
        for period, value in zip(periods, values, strict=False):
            _extract_rp_entry(out, river_id, period, value)
    if len(out) < _MIN_RP_COUNT:
        return None
    _fill_canonical_return_periods(out)
    return out


def extract_retrospective_series(
    payload: Mapping[str, Any] | None,
    river_id: int,
) -> tuple[list[object], list[object]] | None:
    """Extract matched `(times, values)` lists for `river_id`, or `None`."""
    rid = int(river_id)
    if not isinstance(payload, Mapping) or _has_conflicting_river_id(
        payload, rid
    ):
        return None
    times = payload.get('datetime')
    if not isinstance(times, list) or not times:
        return None
    values = payload.get(str(rid))
    if not isinstance(values, list):
        values = next(
            (
                v
                for k, v in payload.items()
                if k not in ('datetime', 'metadata')
                and isinstance(v, list)
                and not (is_geoglows_river_id(k) and int(k) != rid)
            ),
            None,
        )
    if not isinstance(values, list) or len(values) != len(times):
        return None
    return times, values


def _iso_date_str(raw: object) -> str:
    """Trim a date/timestamp value to a UTC `YYYY-MM-DD` string, or `''`."""
    if raw is None:
        return ''
    if (day := utc_calendar_day(raw)) is not None:
        return f'{day[0]:04d}-{day[1]:02d}-{day[2]:02d}'
    return str(raw).strip()[:_ISO_DATE_LEN]


def parse_geoglows_retrospective_response(
    payload: Mapping[str, Any] | None,
    river_id: int,
    method: str = DEFAULT_RETURN_PERIOD_METHOD,
    official_endpoint_error: str | None = None,
    *,
    return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
) -> dict[str, Any] | None:
    """Compute return periods from GEOGLOWS `/retrospectivedaily` JSON."""
    method_key = normalize_return_period_method(method)
    extracted = extract_retrospective_series(payload, river_id)
    if extracted is None or not isinstance(payload, Mapping):
        return None
    times, values = extracted
    raw_meta = payload.get('metadata')
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    record_start = _iso_date_str(meta.get('start_date')) or _iso_date_str(
        times[0]
    )
    record_end = _iso_date_str(meta.get('end_date')) or _iso_date_str(times[-1])
    period_label = (
        f'{record_start} to {record_end}' if record_start and record_end else ''
    )
    summary = summarize_reanalysis_return_periods(
        times,
        values,
        method=method_key,
        return_periods=return_periods,
        min_years=_MIN_RETRO_YEARS,
        source_label=_RETRO_SOURCE_BY_METHOD[method_key],
        period_label=period_label,
    )
    if summary is None:
        return None
    return {
        'provider': 'geoglows',
        'status': 'computed',
        'river_id': river_id,
        'record_start': record_start,
        'record_end': record_end,
        'official_endpoint_error': official_endpoint_error,
        **summary,
    }


def extract_geoglows_zarr_series(
    zarr_path: Path,
    river_id: int,
    var_name: str = 'Qout',
    *,
    ensemble_index: int | None = None,
) -> list[dict[str, Any]]:
    """Extract a reach discharge series from a local GEOGLOWS Zarr/NetCDF."""
    with open_archive_dataset(zarr_path) as ds:
        if var_name not in ds:
            raise KeyError(
                f'Variable {var_name!r} not found in {zarr_path}; '
                f'available: {list(ds.data_vars)}'
            )
        riv_dim = 'rivid' if 'rivid' in ds.coords else 'river_id'
        if riv_dim not in ds.coords:
            raise KeyError(
                f'Missing river ID coordinate in {zarr_path}; '
                f'available: {list(ds.coords)}'
            )
        matches = np.flatnonzero(
            np.asarray(ds[riv_dim].to_numpy(), dtype=np.int64) == int(river_id)
        )
        if len(matches) == 0:
            raise KeyError(f'river_id {river_id} not found in {zarr_path}')
        return finalize_archive_series(
            ds[var_name].isel({riv_dim: int(matches[0])}),
            zarr_path,
            axes=(('ensemble', ensemble_index, 'ensemble_index'),),
            include_time=True,
            label='GEOGLOWS reach series',
        )


def _get_zarr_rivid_index(npy_path: Path) -> dict[str, np.ndarray] | None:
    """Load and sort the CloudFront Zarr river_id lookup array (mtime-keyed)."""
    if npy_path is None:
        raise ValueError('npy_path must be explicitly provided')

    def _load(path: Path) -> dict[str, np.ndarray]:
        try:
            loaded = np.load(path, allow_pickle=False)
        except zipfile.BadZipFile as exc:
            raise ValueError(
                f'Corrupt GEOGLOWS river_id index at {path}: {exc}'
            ) from exc
        if not isinstance(loaded, np.ndarray):
            close_response(loaded)
            raise ValueError(  # noqa: TRY004
                f'Expected .npy array at {path}, got {type(loaded).__name__}.'
            )
        raw = np.asarray(loaded, dtype=np.int64)
        if raw.ndim != 1:
            raise ValueError(
                f'Expected 1-D river_id array at {path}, got ndim={raw.ndim}.'
            )
        order = np.argsort(raw).astype(np.int64)
        return {'sorted_rids': raw[order].astype(np.int64), 'orig_idx': order}

    return _ZARR_RIVID_INDEX.get_or_load(npy_path, _load, reject_empty=True)


def _parse_cloudfront_zmetadata(
    zmeta: Mapping[str, Any],
) -> tuple[
    dict[str, Any], dict[str, Any], Mapping[str, Any], tuple[float, ...]
]:
    """Validate `Qout` and `time` Zarr metadata before decoding chunks."""
    q_raw, t_raw = zmeta.get('Qout/.zarray'), zmeta.get('time/.zarray')
    if not isinstance(q_raw, Mapping) or not isinstance(t_raw, Mapping):
        raise ValueError(  # noqa: TRY004
            'Missing `Qout/.zarray` or `time/.zarray` metadata.'
        )
    q_attrs = _validate_zarr_attrs(
        zmeta.get('Qout/.zattrs'), expected_dims=_EXPECTED_QOUT_DIMS
    )
    t_attrs = _validate_zarr_attrs(zmeta.get('time/.zattrs'))
    t_info = _validate_zarr_array_meta(t_raw, ndim=1, label='time')
    if t_info['shape'][0] > t_info['chunks'][0]:
        raise ValueError('Multi-chunk `time` array is not supported.')
    if t_info['chunks'][0] > _MAX_TIME_CHUNKS:
        raise ValueError(f'`time` chunk length exceeds {_MAX_TIME_CHUNKS}.')
    q_info = _validate_zarr_array_meta(q_raw, ndim=3, label='Qout')
    if (
        q_info['shape'][0] > q_info['chunks'][0]
        or q_info['shape'][1] > q_info['chunks'][1]
    ):
        raise ValueError('Multi-chunk `Qout` ensemble/time is not supported.')
    fills = _collect_fill_values(q_info['fill_value'], q_attrs)
    return q_info, t_info, t_attrs, fills


def _decode_zarr_array(raw: bytes, info: Mapping[str, Any]) -> np.ndarray:
    """Decode and reshape one validated Zarr chunk into an `np.ndarray`."""
    decoded = _decode_zarr_chunk_bounded(
        raw, info['codec'], info['chunk_bytes']
    )
    return np.frombuffer(decoded, dtype=info['dtype']).reshape(
        info['chunks'], order=info['order']
    )


def _get_bounded(
    session: requests.Session,
    url: str,
    *,
    timeout_s: float,
    as_json: bool,
    max_bytes: int,
) -> bytes | Mapping[str, Any] | None:
    """Stream-fetch bounded JSON mapping or bytes (`None` on HTTP error)."""
    try:
        payload = request_bounded(
            session,
            url,
            as_json=as_json,
            max_bytes=max_bytes,
            timeout=timeout_s,
            require_https=url.lower().startswith('https://'),
            headers=None if as_json else _BINARY_HEADERS,
            ok_statuses=(HTTPStatus.OK,),
        )
    except requests.HTTPError:
        return None
    if as_json:
        return payload if isinstance(payload, Mapping) else None
    return payload if isinstance(payload, bytes) else None


def _get_cloudfront_zarr_meta(
    session: requests.Session,
    *,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
    cloudfront_base_url: str = GEOGLOWS_CLOUDFRONT_URL,
) -> dict[str, Any] | None:
    """Resolve and cache the latest GEOGLOWS v2 CloudFront Zarr metadata."""
    base_url = cloudfront_base_url.rstrip('/')
    with _GEOGLOWS_CACHE_LOCK:
        cached = _ZARR_STORE_META.get(base_url)
        if cached and time.monotonic() < cached.get('expires_at', 0.0):
            return cached

    now_utc = datetime.now(UTC)
    for day_offset in (0, 1, 2, 3):
        zarr_url = (
            f'{base_url}/{(now_utc - timedelta(days=day_offset)):%Y%m%d}00.zarr'
        )
        doc = _get_bounded(
            session,
            f'{zarr_url}/.zmetadata',
            timeout_s=timeout_s,
            as_json=True,
            max_bytes=_MAX_ZMETADATA_BYTES,
        )
        zmeta = doc.get('metadata') if isinstance(doc, Mapping) else None
        if not isinstance(zmeta, Mapping) or not (
            'Qout/.zarray' in zmeta and 'time/.zarray' in zmeta
        ):
            continue
        q_info, t_info, t_attrs, fills = _parse_cloudfront_zmetadata(zmeta)
        raw_t = _get_bounded(
            session,
            f'{zarr_url}/time/0',
            timeout_s=timeout_s,
            as_json=False,
            max_bytes=_MAX_ZARR_PAYLOAD_BYTES,
        )
        if not isinstance(raw_t, bytes):
            continue
        t_arr = _decode_zarr_array(raw_t, t_info)[: t_info['shape'][0]]
        entry = {
            'zarr_url': zarr_url,
            'q_info': q_info,
            'q_fill_values': fills,
            'iso_times': _decode_cf_iso_times(
                t_arr, str(t_attrs.get('units') or '')
            ),
            'expires_at': time.monotonic() + 1800.0,
        }
        with _GEOGLOWS_CACHE_LOCK:
            _ZARR_STORE_META[base_url] = entry
        return entry
    return None


def _mask_zarr_fill_values(
    raw_slice: np.ndarray, fill_values: Sequence[float]
) -> np.ndarray:
    """Cast `raw_slice` to float64 and mask explicit fill sentinels as NaN."""
    arr = raw_slice.astype(np.float64, copy=True)
    for fv in fill_values:
        mask = arr == fv
        with contextlib.suppress(OverflowError, ValueError):
            mask |= raw_slice == np.asarray(fv, dtype=raw_slice.dtype)
        if np.issubdtype(raw_slice.dtype, np.floating):
            mask |= np.isclose(arr, fv, rtol=1e-6, atol=0.0)
        arr[mask] = np.nan
    return arr


def _build_zarr_forecast_records(
    rq: np.ndarray, iso_times: list[str]
) -> tuple[list[dict[str, Any]], dict[str, list[float | None]]]:
    """Summarize ensemble trajectories `rq` across `iso_times`."""
    ens_all = rq[:_ENSEMBLE_MEMBER_COUNT, :]
    hres = (
        rq[_ENSEMBLE_MEMBER_COUNT, :]
        if rq.shape[0] > _ENSEMBLE_MEMBER_COUNT
        else None
    )
    records: list[dict[str, Any]] = []
    kept: list[int] = []
    for t_idx, t_str in enumerate(iso_times[: ens_all.shape[1]]):
        col = ens_all[:, t_idx]
        valid = col[np.isfinite(col) & (col >= 0.0)]
        if valid.size == 0:
            continue
        kept.append(t_idx)
        pcts = np.percentile(valid, [0, 25, 50, 75, 100])
        h_ok = (
            hres is not None and np.isfinite(hres[t_idx]) and hres[t_idx] >= 0
        )
        records.append(
            {
                'time': t_str,
                **{
                    k: round(float(v), 2)
                    for k, v in zip(_PCT_KEYS, pcts, strict=True)
                },
                'flow_avg': round(float(np.mean(valid)), 2),
                'high_res': round(float(hres[t_idx]), 2) if h_ok else None,
            }
        )
    members = {
        f'member{m + 1:02d}': [
            round(float(v), 2) if np.isfinite(v) and v >= 0.0 else None
            for v in (ens_all[m, t] for t in kept)
        ]
        for m in range(ens_all.shape[0])
    }
    return records, members


def _resolve_zarr_rivid_slot(
    npy_path: Path | None, rid: int
) -> tuple[int, int] | None:
    """Resolve `rid` into `(zarr_idx, index_len)` from the rivid index."""
    tbl = _get_zarr_rivid_index(npy_path) if npy_path is not None else None
    if tbl is None:
        return None
    rids = tbl['sorted_rids']
    pos = int(np.searchsorted(rids, rid))
    if pos >= len(rids) or int(rids[pos]) != rid:
        return None
    zarr_idx = int(tbl['orig_idx'][pos])
    return (zarr_idx, len(rids)) if zarr_idx >= 0 else None


def _fetch_forecast_from_cloudfront_zarr(
    river_id: int,
    session: requests.Session | None = None,
    npy_path: Path | None = None,
    *,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
    cloudfront_base_url: str = GEOGLOWS_CLOUDFRONT_URL,
) -> dict[str, Any] | None:
    """Fetch 51-member ensemble forecast for `river_id` from CloudFront Zarr."""
    rid = int(river_id)
    slot = _resolve_zarr_rivid_slot(npy_path, rid)
    if slot is None:
        return None
    zarr_idx, index_len = slot
    require_https = (
        cloudfront_base_url.rstrip('/').lower().startswith('https://')
    )
    sess_ctx = (
        contextlib.nullcontext(session)
        if session is not None
        else build_http_session(mount_http=not require_https)
    )
    with sess_ctx as sess:
        meta = _get_cloudfront_zarr_meta(
            sess, timeout_s=timeout_s, cloudfront_base_url=cloudfront_base_url
        )
        if meta is None:
            return None
        q_info = meta['q_info']
        q_shape, q_chunks = q_info['shape'], q_info['chunks']
        if index_len != q_shape[2]:
            raise ValueError(
                f'Local GEOGLOWS rivid index length ({index_len}) does not '
                f'match CloudFront Zarr Qout rivid dimension ({q_shape[2]}).'
            )
        chunk_id, offset = divmod(zarr_idx, q_chunks[2])
        valid_r = min(q_chunks[2], q_shape[2] - chunk_id * q_chunks[2])
        if zarr_idx >= q_shape[2] or offset >= valid_r:
            return None
        sep = q_info['sep']
        raw_chunk = _get_bounded(
            sess,
            f'{meta["zarr_url"]}/Qout/0{sep}0{sep}{chunk_id}',
            timeout_s=timeout_s,
            as_json=False,
            max_bytes=_MAX_ZARR_PAYLOAD_BYTES,
        )
        if not isinstance(raw_chunk, bytes):
            return None
        q_arr = _decode_zarr_array(raw_chunk, q_info)[
            : q_shape[0], : q_shape[1], :valid_r
        ]

    rq = _mask_zarr_fill_values(q_arr[:, :, offset], meta['q_fill_values'])
    records, members = _build_zarr_forecast_records(rq, meta['iso_times'])
    return (
        _geoglows_forecast_payload(rid, records, members) if records else None
    )


_RP_TABLE_NDIM = 2


def _validate_rp_periods(
    raw_periods: object, expected_len: int, path: Path
) -> np.ndarray:
    """Validate 1-D finite positive-integer return-period headers."""
    periods = np.asarray(raw_periods)
    is_int = np.issubdtype(periods.dtype, np.integer)
    is_float = np.issubdtype(periods.dtype, np.floating)
    is_real_numeric = (is_int or is_float) and not np.issubdtype(
        periods.dtype, np.bool_
    )
    if (
        periods.ndim != 1
        or periods.shape[0] != expected_len
        or not is_real_numeric
        or not bool(np.all(np.isfinite(periods)))
    ):
        raise ValueError(
            f'Expected 1-D finite numeric return_periods array of length '
            f'{expected_len} in {path}, got shape {periods.shape} and dtype '
            f'{periods.dtype}.'
        )
    if not bool(np.all(periods > 0)) or (
        is_float
        and (
            bool(np.any(periods != np.trunc(periods)))
            or bool(
                np.any(
                    periods > float(1 << (np.finfo(periods.dtype).nmant + 1))
                )
            )
        )
    ):
        raise ValueError(
            f'Expected strictly positive exact integer return_periods in '
            f'{path}, got {periods.tolist()}.'
        )
    return periods


def _load_geoglows_rp_table(npz_path: Path) -> dict[str, Any] | None:
    """Load, sort by `river_id`, and mtime-cache `geoglows_return_periods`."""

    def _load(path: Path) -> dict[str, Any]:
        with open_npz_archive(path) as z:
            rids = np.asarray(z['river_id'], dtype=np.int64)
            if rids.ndim != 1:
                raise ValueError(
                    f'Expected 1-D river_id array in {path}, got shape '
                    f'{rids.shape}.'
                )
            periods = (
                z['return_periods']
                if 'return_periods' in z.files
                else z['periods']
            )
            if 'gumbel_daily' in z.files:
                vals = np.asarray(z['gumbel_daily'])
            else:
                gumbel = np.asarray(z['gumbel'])
                if gumbel.ndim != _RP_TABLE_NDIM:
                    raise ValueError(
                        f'Expected 2-D gumbel array in {path}, got shape '
                        f'{gumbel.shape}.'
                    )
                vals = gumbel if gumbel.shape[0] == len(rids) else gumbel.T
            if vals.ndim != _RP_TABLE_NDIM or vals.shape[0] != len(rids):
                raise ValueError(
                    f'Expected 2-D return-period array aligned with '
                    f'{len(rids)} river IDs in {path}, got shape {vals.shape}.'
                )
            periods = _validate_rp_periods(periods, vals.shape[1], path)
            order = np.argsort(rids)
            return {
                'path': str(path),
                'river_id': rids[order],
                'return_periods': periods,
                'values': vals[order],
            }

    return _GEOGLOWS_RP_TABLE.get_or_load(npz_path, _load, reject_empty=True)


def lookup_cached_geoglows_return_periods(
    river_id: int, npz_path: Path | None = None
) -> dict[str, Any] | None:
    """Look up pre-cached GEOGLOWS return periods in O(log N)."""
    if npz_path is None:
        raise ValueError('npz_path must be explicitly provided')
    table = _load_geoglows_rp_table(npz_path)
    if table is None:
        return None

    rids, rid = table['river_id'], int(river_id)
    idx = int(np.searchsorted(rids, rid))
    if idx >= len(rids) or int(rids[idx]) != rid:
        return None
    out = {
        f'return_period_{int(p)}': round(float(val), 2)
        for p, val in zip(
            table['return_periods'], table['values'][idx], strict=False
        )
        if np.isfinite(float(val)) and float(val) > 0.0
    }
    if len(out) < _MIN_RP_COUNT:
        return None
    _fill_canonical_return_periods(out)
    return {
        'provider': 'geoglows',
        'status': 'live',
        'river_id': rid,
        'source': 'GEOGLOWS v2 official return periods (return-periods.zarr)',
        'method': 'EV1 (Gumbel, method of moments) daily return periods',
        'unit': 'm³/s',
        **out,
    }


def _resolve_geoglows_cache_file(
    cache_dir: Path | None, filename: str
) -> Path | None:
    """Resolve `filename` strictly inside `cache_dir` (no global fallback)."""
    if cache_dir is None:
        return None
    try:
        resolved_cache = assert_no_symlink_components(
            cache_dir, label='GEOGLOWS cache_dir'
        )
    except (ValueError, OSError):
        return None
    for cand in (
        resolved_cache / 'geoglows_v2' / filename,
        resolved_cache / filename,
    ):
        try:
            if is_link_or_junction(cand.parent) or is_link_or_junction(cand):
                continue
            st = cand.lstat()
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_size > 0:
            return cand
    return None


class GeoGLOWSClient(ThreadLocalSessionMixin):
    """Client for GEOGLOWS ECMWF v2 REST and CloudFront Zarr endpoints."""

    def __init__(  # noqa: PLR0913
        self,
        base_url: str = GEOGLOWS_BASE_URL,
        timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
        session: requests.Session | None = None,
        cache_dir: Path | None = None,
        *,
        use_local_index: bool = True,
        use_cloudfront_zarr: bool = True,
        enable_circuit_breaker: bool = True,
        cloudfront_base_url: str = GEOGLOWS_CLOUDFRONT_URL,
    ) -> None:
        """Initialize the GEOGLOWS v2 client."""
        self.base_url = validate_https_url(
            base_url, require_https=False, label='geoglows_base_url'
        ).rstrip('/')
        self.timeout_s = validate_timeout(timeout_s)
        self.cache_dir = cache_dir
        self.use_local_index = use_local_index
        self.use_cloudfront_zarr = use_cloudfront_zarr
        self.enable_circuit_breaker = enable_circuit_breaker
        self.cloudfront_base_url = validate_https_url(
            cloudfront_base_url,
            require_https=False,
            label='cloudfront_base_url',
        ).rstrip('/')
        self._state_lock = threading.Lock()
        self._forecaststats_broken_until: float = 0.0
        self._returnperiods_broken_until: float = 0.0
        super().__init__(
            session=session,
            mount_http=not (
                self.base_url.lower().startswith('https://')
                and self.cloudfront_base_url.lower().startswith('https://')
            ),
            disable_redirects=True,
        )

    def _get_json(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
        breaker: tuple[str, float, bool] | None = None,
    ) -> Mapping[str, Any] | None:
        """Fetch a bounded JSON mapping from the GEOGLOWS REST API."""
        eff_timeout = (
            self.timeout_s if timeout_s is None else validate_timeout(timeout_s)
        )
        if breaker is not None and self.enable_circuit_breaker:
            with self._state_lock:
                if time.monotonic() < float(getattr(self, breaker[0])):
                    return None
        try:
            payload = request_bounded(
                self.session,
                f'{self.base_url}{path}',
                as_json=True,
                timeout=eff_timeout,
                require_https=self.base_url.lower().startswith('https://'),
                params=params,
            )
        except requests.HTTPError as exc:
            status = getattr(exc.response, 'status_code', None)
            if status == HTTPStatus.NOT_FOUND:
                return None
            if (
                breaker is not None
                and self.enable_circuit_breaker
                and isinstance(status, int)
                and status >= HTTPStatus.INTERNAL_SERVER_ERROR
            ):
                with self._state_lock:
                    setattr(self, breaker[0], time.monotonic() + breaker[1])
                if not breaker[2]:
                    return None
            raise
        return payload if isinstance(payload, Mapping) else None

    def _try_cloudfront_forecast(
        self, rid: int, npy_path: Path
    ) -> dict[str, Any] | None:
        """Attempt CloudFront Zarr fetch, swallowing index/net/decode errors."""
        try:
            return _fetch_forecast_from_cloudfront_zarr(
                rid,
                self.session,
                npy_path=npy_path,
                timeout_s=self.timeout_s,
                cloudfront_base_url=self.cloudfront_base_url,
            )
        except _CLOUDFRONT_ERRORS:
            return None

    def fetch_river_id(self, lat: float, lon: float) -> int | None:
        """Snap `(lat, lon)` to a 9-digit GEOGLOWS LINKNO."""
        if isinstance(lat, (bool, np.bool_)) or isinstance(
            lon, (bool, np.bool_)
        ):
            raise ValueError(  # noqa: TRY004 - ValueError contract
                f'`lat` and `lon` must be finite numbers, not bool: '
                f'({lat!r}, {lon!r}).'
            )
        flat, flon = float(lat), float(lon)
        if not (math.isfinite(flat) and math.isfinite(flon)):
            raise ValueError(
                f'`lat` and `lon` must be finite: ({lat!r}, {lon!r}).'
            )
        if not (MIN_LAT <= flat <= MAX_LAT) or not (MIN_LON <= flon <= MAX_LON):
            raise ValueError(
                f'`lat` must be in [{MIN_LAT}, {MAX_LAT}] and `lon` in '
                f'[{MIN_LON}, {MAX_LON}], got ({flat}, {flon}).'
            )
        npz_path = (
            _resolve_geoglows_cache_file(
                self.cache_dir, 'geoglows_network_v1.npz'
            )
            if self.use_local_index
            else None
        )
        if npz_path is not None:
            snapped = None
            try:
                net = load_snap_index(npz_path)
                if net:
                    snapped = snap_geoglows_reach_from_network(
                        net, flat, flon, None, radius_deg=0.15
                    )
            except (
                OSError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                logger.warning(
                    'Ignoring corrupt local GEOGLOWS snap index %s: %s',
                    npz_path,
                    exc,
                )
            if snapped and snapped.get('river_id'):
                return int(snapped['river_id'])

        payload = self._get_json(
            '/getriverid', params={'lat': flat, 'lon': flon}
        )
        return (
            as_linkno(payload['river_id'])
            if payload and 'river_id' in payload
            else None
        )

    def fetch_forecast(self, river_id: int) -> dict[str, Any]:
        """Fetch 15-day ensemble forecast statistics for `river_id`."""
        rid = int(river_id)
        npy_path = (
            _resolve_geoglows_cache_file(
                self.cache_dir, 'geoglows_zarr_rivid_v1.npy'
            )
            if self.use_cloudfront_zarr
            else None
        )
        if npy_path is not None and (
            zarr_fc := self._try_cloudfront_forecast(rid, npy_path)
        ):
            return zarr_fc

        payload = self._get_json(
            f'/forecaststats/{rid}',
            params={'format': 'json'},
            breaker=('_forecaststats_broken_until', 300.0, True),
        )
        return parse_geoglows_forecast_response(payload, river_id=rid)

    def fetch_return_periods(self, river_id: int) -> dict[str, Any] | None:
        """Fetch official GEOGLOWS return periods from cache or REST API."""
        rid = int(river_id)
        rp_npz = (
            _resolve_geoglows_cache_file(
                self.cache_dir, 'geoglows_return_periods_v1.npz'
            )
            if self.use_local_index
            else None
        )
        if rp_npz is not None:
            try:
                cached_rp = lookup_cached_geoglows_return_periods(rid, rp_npz)
            except (
                OSError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                OverflowError,
            ) as exc:
                logger.warning(
                    'Ignoring corrupt local GEOGLOWS return-period cache '
                    '%s: %s',
                    rp_npz,
                    exc,
                )
                cached_rp = None
            if cached_rp:
                return cached_rp

        payload = self._get_json(
            f'/returnperiods/{rid}',
            params={'format': 'json'},
            breaker=('_returnperiods_broken_until', 600.0, False),
        )
        rps = parse_geoglows_return_periods_payload(payload, river_id=rid)
        if not rps:
            return None
        return {
            'provider': 'geoglows',
            'status': 'live',
            'river_id': rid,
            'source': 'GEOGLOWS v2 official return periods (/returnperiods)',
            'method': 'Official GEOGLOWS return-period dataset',
            'unit': 'm³/s',
            **rps,
        }

    def fetch_retrospective_payload(
        self, river_id: int, *, timeout_s: float | None = None
    ) -> dict[str, Any] | None:
        """Fetch raw daily retrospective JSON for `river_id` (`None` on 404)."""
        payload = self._get_json(
            f'/retrospectivedaily/{int(river_id)}',
            params={'format': 'json'},
            timeout_s=timeout_s,
        )
        return dict(payload) if payload is not None else None

    def fetch_retrospective_return_periods(
        self,
        river_id: int,
        method: str = DEFAULT_RETURN_PERIOD_METHOD,
        timeout_s: float | None = None,
        *,
        return_periods: Sequence[float] = CANONICAL_RETURN_PERIODS,
    ) -> dict[str, Any] | None:
        """Fetch daily retrospective series and compute return periods."""
        payload = self.fetch_retrospective_payload(
            river_id, timeout_s=timeout_s
        )
        return (
            parse_geoglows_retrospective_response(
                payload,
                river_id=int(river_id),
                method=method,
                return_periods=return_periods,
            )
            if payload is not None
            else None
        )


__all__ = [
    'GeoGLOWSClient',
    'extract_geoglows_zarr_series',
    'extract_retrospective_series',
    'lookup_cached_geoglows_return_periods',
    'parse_geoglows_forecast_response',
    'parse_geoglows_retrospective_response',
    'parse_geoglows_return_periods_payload',
]
