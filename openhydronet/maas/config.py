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

"""Configuration, constants, API-key validation, and scalar/geo helpers."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING

from openhydronet.utils import http as _http
from openhydronet.utils.safety import validate_safe_directory

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

FLOODHUB_BASE_URL: str = 'https://floodforecasting.googleapis.com/v1'
GEOGLOWS_BASE_URL: str = 'https://geoglows.ecmwf.int/api/v2'
GEOGLOWS_CLOUDFRONT_URL: str = 'https://d14ritg1bypdp7.cloudfront.net'
GLOFAS_BASE_URL: str = 'https://flood-api.open-meteo.com/v1/flood'

PROVIDERS: tuple[str, ...] = ('floodhub', 'glofas', 'geoglows')

_MODEL_ALIASES: MappingProxyType[str, str] = MappingProxyType(
    {
        'floodhub': 'floodhub',
        'google_floodhub': 'floodhub',
        'glofas': 'glofas',
        'copernicus_glofas': 'glofas',
        'geoglows': 'geoglows',
    }
)

GLOFAS_RES_DEG: float = 0.05
GLOFAS_NLAT: int = 3600
GLOFAS_NLON: int = 7200
GEOGLOWS_MIN_AREA_KM2: float = 100.0

MIN_LAT: float = -90.0
MAX_LAT: float = 90.0
MIN_LON: float = -180.0
MAX_LON: float = 180.0

EARTH_RADIUS_KM: float = 6371.0088
FEET_TO_METERS: float = 0.3048
CFS_TO_CMS: float = 0.028316846592

CMS_UNIT_TOKENS: frozenset[str] = frozenset(
    {'m3/s', 'm³/s', 'cms', 'cubic_meters_per_second'}
)
CFS_UNIT_TOKENS: frozenset[str] = frozenset(
    {'ft3/s', 'ft³/s', 'cfs', 'cubic_feet_per_second'}
)

CANONICAL_RETURN_PERIODS: tuple[int, ...] = (2, 5, 10, 20, 50, 100)
OFFICIAL_GEOGLOWS_RP_YEARS: tuple[int, ...] = (2, 5, 10, 20, 25, 50, 100)
DEFAULT_RETURN_PERIOD_METHOD: str = 'gema'
DEFAULT_HTTP_TIMEOUT_S: float = 12.0

_PRINTABLE_ASCII_MIN: int = 0x21
_PRINTABLE_ASCII_MAX: int = 0x7E
_FLOAT_RE = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')
_INT_RE = re.compile(r'^[+-]?\d+$')
_ISO_DATE_PREFIX_RE = re.compile(r'^\d{4}-\d{2}-\d{2}(?:$|[Tt ])')


def validate_api_key(api_key: str, *, label: str = 'floodhub_api_key') -> str:
    """Validate an API key without echoing its value in error messages."""
    if not isinstance(api_key, str):
        raise TypeError(
            f'`{label}` must be a string, got {type(api_key).__name__}.'
        )
    cleaned = api_key.strip(' ')
    if not cleaned:
        return ''
    if any(
        not (_PRINTABLE_ASCII_MIN <= ord(ch) <= _PRINTABLE_ASCII_MAX)
        for ch in cleaned
    ):
        raise ValueError(
            f'{label} must contain only printable ASCII characters without '
            'whitespace or control characters.'
        )
    return cleaned


def _validate_directory(value: object, *, label: str) -> Path:
    """Validate, expand, and resolve a required non-system directory path."""
    if value is None:
        raise ValueError(f'MaaSConfig requires a non-empty `{label}`.')
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(
            f'MaaSConfig `{label}` must be a Path or str, '
            f'got {type(value).__name__}.'
        )
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip() or '\x00' in raw:
        raise ValueError(f'MaaSConfig requires a non-empty `{label}`.')
    return validate_safe_directory(raw, label=label)


@dataclass(frozen=True)
class MaaSConfig:
    """Explicit configuration for `MaaSDataFetcher` and provider clients.

    Do not log `dataclasses.asdict(config)`: `asdict` includes `repr=False`
    fields such as `floodhub_api_key`.
    """

    cache_dir: Path
    river_networks_dir: Path
    floodhub_api_key: str = field(default='', repr=False)
    floodhub_base_url: str = FLOODHUB_BASE_URL
    geoglows_base_url: str = GEOGLOWS_BASE_URL
    glofas_base_url: str = GLOFAS_BASE_URL
    http_timeout_s: float = DEFAULT_HTTP_TIMEOUT_S
    use_cache: bool = True

    def __post_init__(self) -> None:
        """Validate required directories, credentials, URLs, and timeouts."""
        if not isinstance(self.use_cache, bool):
            raise TypeError(
                '`use_cache` must be a bool, '
                f'got {type(self.use_cache).__name__}.'
            )
        raw_key = validate_api_key(self.floodhub_api_key)
        updates = {
            'cache_dir': _validate_directory(self.cache_dir, label='cache_dir'),
            'river_networks_dir': _validate_directory(
                self.river_networks_dir, label='river_networks_dir'
            ),
            'floodhub_api_key': raw_key,
            'http_timeout_s': _http.validate_timeout(
                self.http_timeout_s, label='http_timeout_s'
            ),
            'floodhub_base_url': _http.validate_https_url_for_credentials(
                self.floodhub_base_url, raw_key, label='floodhub_base_url'
            ),
            'geoglows_base_url': _http.validate_https_url(
                self.geoglows_base_url,
                require_https=False,
                label='geoglows_base_url',
            ),
            'glofas_base_url': _http.validate_https_url(
                self.glofas_base_url,
                require_https=False,
                label='glofas_base_url',
            ),
        }
        for name, val in updates.items():
            object.__setattr__(self, name, val)


def _unwrap_scalar(val: object) -> object:
    """Unwrap 0-d array/NumPy scalars via `.item()`; reject non-0-d arrays."""
    ndim = getattr(val, 'ndim', None)
    if ndim is None:
        return val
    size = getattr(val, 'size', None)
    if ndim != 0 or (isinstance(size, int) and size != 1):
        return None
    item_fn = getattr(val, 'item', None)
    return item_fn() if callable(item_fn) else None


def _is_bool_scalar(value: object) -> bool:
    """Return True for Python `bool` or 0-d boolean scalars (`np.bool_`)."""
    return isinstance(_unwrap_scalar(value), bool)


def validate_lat_lon(lat: object, lon: object) -> tuple[float, float]:
    """Validate that `(lat, lon)` are finite WGS84 coordinates."""
    if _is_bool_scalar(lat) or _is_bool_scalar(lon):
        raise TypeError('`lat` and `lon` must be finite numbers, not bool.')
    if not isinstance(lat, Real) or not isinstance(lon, Real):
        raise TypeError('`lat` and `lon` must be finite real numbers.')
    try:
        flat, flon = float(lat), float(lon)
    except OverflowError as exc:
        raise ValueError(
            f'`lat` and `lon` must be finite: ({lat!r}, {lon!r}).'
        ) from exc
    if not (math.isfinite(flat) and math.isfinite(flon)):
        raise ValueError(f'`lat` and `lon` must be finite: ({lat!r}, {lon!r}).')
    if not (MIN_LAT <= flat <= MAX_LAT):
        raise ValueError(f'`lat` must be in [{MIN_LAT}, {MAX_LAT}], got {flat}')
    if not (MIN_LON <= flon <= MAX_LON):
        raise ValueError(f'`lon` must be in [{MIN_LON}, {MAX_LON}], got {flon}')
    return flat, flon


def validate_positive_int(
    val: object,
    *,
    label: str = 'value',
    min_val: int = 1,
    max_val: int | None = None,
) -> int:
    """Validate that `val` is a non-bool integer within `[min_val, max_val]`."""
    if _is_bool_scalar(val) or not isinstance(val, int) or val < min_val:
        raise ValueError(
            f'`{label}` must be an integer >= {min_val}, got {val!r}.'
        )
    if max_val is not None and val > max_val:
        raise ValueError(
            f'`{label}` must be an integer <= {max_val}, got {val!r}.'
        )
    return val


def ensure_utc(dt: datetime | None = None) -> datetime:
    """Return a UTC-aware `datetime`, defaulting to `datetime.now(UTC)`."""
    if dt is None:
        return datetime.now(UTC)
    if math.isnan(dt.year):
        raise ValueError(f'Cannot convert {dt!r} to a UTC datetime.')
    is_naive = dt.tzinfo is None or dt.utcoffset() is None
    return dt.replace(tzinfo=UTC) if is_naive else dt.astimezone(UTC)


def parse_iso_utc(raw: object, *, strict: bool = False) -> datetime | None:
    """Parse an ISO-8601 string into a UTC-aware `datetime`, or `None`.

    When `strict=True`, requires a hyphenated `YYYY-MM-DD` prefix (optionally
    followed by `T`, `t`, or space and a time component).
    """
    if not isinstance(raw, str) or not (text := raw.strip()):
        return None
    if strict and not _ISO_DATE_PREFIX_RE.match(text):
        return None
    if text[-1] in ('Z', 'z'):
        text = f'{text[:-1]}+00:00'
    try:
        return ensure_utc(datetime.fromisoformat(text))
    except (ValueError, OverflowError):
        return None


def utc_calendar_day(
    raw: object, *, strict: bool = False
) -> tuple[int, int, int] | None:
    """Parse a date, timestamp, `np.datetime64`, or ISO string to `(Y,M,D)`."""
    if type(raw).__name__ == 'datetime64' and type(raw).__module__ == 'numpy':
        import numpy as np  # noqa: PLC0415

        raw = None if np.isnat(raw) else str(np.datetime_as_string(raw, 'D'))
    if isinstance(raw, str):
        dt = parse_iso_utc(raw, strict=strict)
        return (dt.year, dt.month, dt.day) if dt is not None else None
    if isinstance(raw, date):
        if not isinstance(raw.year, int):
            return None
        if not isinstance(raw, datetime):
            return raw.year, raw.month, raw.day
        try:
            utc_dt = ensure_utc(raw)
        except OverflowError:
            return None
        return utc_dt.year, utc_dt.month, utc_dt.day
    return None


def parse_finite_float(val: object) -> float | None:
    """Parse a finite float without exception masking, or return `None`."""
    scalar = _unwrap_scalar(val)
    if scalar is None or isinstance(scalar, bool):
        return None
    if isinstance(scalar, (int, float)):
        try:
            fval = float(scalar)
        except OverflowError:
            return None
        return fval if math.isfinite(fval) else None
    if isinstance(scalar, str):
        text = scalar.strip()
        if text and _FLOAT_RE.match(text):
            fval = float(text)
            return fval if math.isfinite(fval) else None
    return None


def parse_int(val: object) -> int | None:
    """Parse an integer value without exception masking, or return `None`."""
    scalar = _unwrap_scalar(val)
    if scalar is None or isinstance(scalar, bool):
        return None
    if isinstance(scalar, int):
        return scalar
    if isinstance(scalar, float):
        return (
            int(scalar)
            if math.isfinite(scalar) and scalar.is_integer()
            else None
        )
    if isinstance(scalar, str):
        text = scalar.strip()
        if _INT_RE.match(text):
            try:
                return int(text)
            except ValueError:
                return None
    return None


def rounded_at(
    seq: Sequence[object], idx: int, ndigits: int = 2
) -> float | None:
    """Return `round(seq[idx], ndigits)` if finite, else `None`."""
    if idx < 0 or idx >= len(seq):
        return None
    val = parse_finite_float(seq[idx])
    return round(val, ndigits) if val is not None else None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2.0) ** 2
        + math.cos(p1)
        * math.cos(p2)
        * math.sin(math.radians(lon2 - lon1) / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def normalize_requested_models(requested: Sequence[str] | None) -> list[str]:
    """Normalize model names/aliases to deduplicated canonical `PROVIDERS`."""
    if requested is None:
        return list(PROVIDERS)
    if isinstance(requested, (str, bytes)):
        raise TypeError(
            'models must be a sequence of model names, not a bare string.'
        )
    out: list[str] = []
    for raw in requested:
        if not isinstance(raw, str):
            raise TypeError(
                f'Each model name must be a string, got {type(raw).__name__}.'
            )
        token = raw.strip().lower().replace('-', '_').replace(' ', '_')
        canonical = _MODEL_ALIASES.get(token)
        if canonical is None:
            raise ValueError(
                f'Unknown model {token!r}; valid models are {list(PROVIDERS)}.'
            )
        if canonical not in out:
            out.append(canonical)
    if not out:
        raise ValueError(
            'models must be a non-empty sequence of model names; '
            f'valid models are {list(PROVIDERS)}.'
        )
    return out


__all__ = [
    'CANONICAL_RETURN_PERIODS',
    'CFS_TO_CMS',
    'CFS_UNIT_TOKENS',
    'CMS_UNIT_TOKENS',
    'DEFAULT_HTTP_TIMEOUT_S',
    'DEFAULT_RETURN_PERIOD_METHOD',
    'EARTH_RADIUS_KM',
    'FEET_TO_METERS',
    'FLOODHUB_BASE_URL',
    'GEOGLOWS_BASE_URL',
    'GEOGLOWS_CLOUDFRONT_URL',
    'GEOGLOWS_MIN_AREA_KM2',
    'GLOFAS_BASE_URL',
    'GLOFAS_NLAT',
    'GLOFAS_NLON',
    'GLOFAS_RES_DEG',
    'MAX_LAT',
    'MAX_LON',
    'MIN_LAT',
    'MIN_LON',
    'OFFICIAL_GEOGLOWS_RP_YEARS',
    'PROVIDERS',
    'MaaSConfig',
    'ensure_utc',
    'haversine_km',
    'normalize_requested_models',
    'parse_finite_float',
    'parse_int',
    'parse_iso_utc',
    'rounded_at',
    'utc_calendar_day',
    'validate_api_key',
    'validate_lat_lon',
    'validate_positive_int',
]
