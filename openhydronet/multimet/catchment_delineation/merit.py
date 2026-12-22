# Copyright 2025 Google LLC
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

"""Earth Engine MERIT-Hydro 90m D8 flow-direction tile fetcher."""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from openhydronet.multimet.catchment_delineation.config import (
    RES_DEG,
    TILE_CELLS,
    valid_d8_mask,
)
from openhydronet.multimet.catchment_delineation.datasets import (
    MERIT_HYDRO_90M,
)
from openhydronet.multimet.catchment_delineation.tiles import (
    is_tile_in_coverage,
    tile_key_to_filename,
)
from openhydronet.utils.file_paths import atomic_write_path

MERIT_HYDRO_EE_ASSET = 'MERIT/Hydro/v1_0_1'
EE_MERIT_GET_PIXELS_URL = (
    'https://earthengine-highvolume.googleapis.com/v1/'
    f'projects/earthengine-public/assets/{MERIT_HYDRO_EE_ASSET}:getPixels'
)

__all__ = [
    'EE_MERIT_GET_PIXELS_URL',
    'FULL_COLS',
    'HALF_ROWS',
    'MERIT_HYDRO_EE_ASSET',
    'MIN_TILE_FILE_BYTES',
    'VALID_D8_CODES',
    'CredentialsProtocol',
    'download_merit_d8_tile',
    'fetch_merit_d8_half_tile',
]

HALF_ROWS: int = TILE_CELLS // 2
FULL_COLS: int = TILE_CELLS
VALID_D8_CODES: np.ndarray = np.array(
    [1, 2, 4, 8, 16, 32, 64, 128], dtype=np.int16
)
VALID_D8_CODES.setflags(write=False)
MIN_TILE_FILE_BYTES: int = 36_000_000
_MAX_RESPONSE_BYTES: int = 256 * 1024 * 1024
_RESPONSE_CHUNK_BYTES: int = 1024 * 1024
_HTTP_UNAUTHORIZED: int = 401
_EE_SCOPES: tuple[str, ...] = (
    'https://www.googleapis.com/auth/earthengine.readonly',
)
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

_CRED_LOCK = threading.Lock()
_CRED_CACHE: dict[str, CredentialsProtocol] = {}


class CredentialsProtocol(Protocol):
    """Minimal OAuth2 credential interface for Earth Engine token refresh."""

    @property
    def valid(self) -> bool:
        """Return whether the current access token is still valid."""

    @property
    def token(self) -> str | None:
        """Return the current OAuth2 bearer token, if available."""

    def refresh(self, request: object) -> None:
        """Refresh the OAuth2 bearer token using the given transport."""


def _get_access_token(
    credentials: CredentialsProtocol | None = None,
    *,
    force_refresh: bool = False,
    failed_token: str | None = None,
) -> str:
    """Obtain a valid Google Cloud OAuth2 access token with CAS refresh."""
    try:
        import google.auth  # noqa: PLC0415 - optional cloud dependency
        import google.auth.transport.requests as ga_req  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            'Fetching MERIT-Hydro tiles requires "google-auth". '
            'Install it with: pip install google-auth requests'
        ) from exc

    with _CRED_LOCK:
        creds = credentials
        if creds is None:
            if 'default' not in _CRED_CACHE:
                default_creds, _ = google.auth.default(scopes=list(_EE_SCOPES))
                _CRED_CACHE['default'] = default_creds
            creds = _CRED_CACHE['default']

        current_token = creds.token
        needs_refresh = not creds.valid or not current_token
        if failed_token is not None:
            needs_refresh = needs_refresh or (current_token == failed_token)
        elif force_refresh:
            needs_refresh = True

        if needs_refresh:
            creds.refresh(ga_req.Request())
        token = creds.token
        if not token:
            raise RuntimeError(
                'Failed to obtain Google Cloud Application Default Credentials '
                'access token for Earth Engine.'
            )
        return str(token)


def _read_bounded_response(resp: object, max_bytes: int) -> bytes:
    """Read an HTTP response body while enforcing a strict byte cap."""
    headers = getattr(resp, 'headers', None) or {}
    content_length = headers.get('Content-Length') or headers.get(
        'content-length'
    )
    if content_length is not None:
        try:
            parsed_len = int(content_length)
        except (TypeError, ValueError):
            parsed_len = -1
        if parsed_len > max_bytes:
            raise ValueError(
                f'Earth Engine response Content-Length {parsed_len} exceeds '
                f'limit of {max_bytes} bytes.'
            )

    iter_content = getattr(resp, 'iter_content', None)
    if callable(iter_content):
        buf = bytearray()
        for chunk in iter_content(chunk_size=_RESPONSE_CHUNK_BYTES):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(
                    f'Earth Engine response exceeded limit of '
                    f'{max_bytes} bytes.'
                )
        return bytes(buf)

    raw_bytes = bytes(getattr(resp, 'content', b''))
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f'Earth Engine response exceeded limit of {max_bytes} bytes.'
        )
    return raw_bytes


def _build_merit_pixels_payload(lat_top: float, lon_left: float) -> bytes:
    """Encode the Earth Engine getPixels JSON payload for one half-tile."""
    return json.dumps(
        {
            'fileFormat': 'NPY',
            'bandIds': ['dir'],
            'grid': {
                'dimensions': {'width': FULL_COLS, 'height': HALF_ROWS},
                'affineTransform': {
                    'scaleX': RES_DEG,
                    'shearX': 0.0,
                    'translateX': float(lon_left),
                    'shearY': 0.0,
                    'scaleY': -RES_DEG,
                    'translateY': float(lat_top),
                },
                'crsCode': 'EPSG:4326',
            },
        }
    ).encode('utf-8')


def _close_response(resp: object | None) -> None:
    """Close an HTTP response object if it exposes a close method."""
    if resp is not None and callable(close_fn := getattr(resp, 'close', None)):
        close_fn()


def fetch_merit_d8_half_tile(
    lat_top: float,
    lon_left: float,
    *,
    ee_project: str,
    credentials: CredentialsProtocol | None = None,
    retries: int = 3,
) -> np.ndarray:
    """Fetch a (3000, 6000) half-tile of MERIT/Hydro/v1_0_1 'dir' band."""
    if not ee_project or not str(ee_project).strip():
        raise ValueError(
            'An explicit ee_project (Google Cloud project ID) is required to '
            'fetch MERIT-Hydro tiles from Earth Engine.'
        )
    if retries < 1:
        raise ValueError(f'retries must be >= 1; got {retries}')

    try:
        import requests  # noqa: PLC0415 - optional HTTP dependency
    except ImportError as exc:
        raise ImportError(
            'Fetching MERIT-Hydro tiles requires "requests". '
            'Install it with: pip install requests'
        ) from exc

    payload = _build_merit_pixels_payload(lat_top, lon_left)
    project_header = str(ee_project).strip()
    failed_token: str | None = None
    for attempt in range(retries):
        token = _get_access_token(
            credentials=credentials, failed_token=failed_token
        )
        failed_token = None
        resp: object | None = None
        try:
            resp = requests.post(
                EE_MERIT_GET_PIXELS_URL,
                data=payload,
                headers={
                    'Authorization': f'Bearer {token}',
                    'x-goog-user-project': project_header,
                    'Content-Type': 'application/json',
                },
                timeout=60,
                allow_redirects=False,
                stream=True,
            )
            status = getattr(resp, 'status_code', None)
            if status == _HTTP_UNAUTHORIZED and attempt + 1 < retries:
                failed_token = token
                continue
            if status in _RETRYABLE_STATUS_CODES and attempt + 1 < retries:
                time.sleep(min(2**attempt, 8))
                continue

            resp.raise_for_status()
            raw_bytes = _read_bounded_response(resp, _MAX_RESPONSE_BYTES)
        except requests.HTTPError:
            raise
        except requests.RequestException:
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 8))
                continue
            raise
        finally:
            _close_response(resp)

        raw = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        return np.asarray(raw['dir'])

    raise RuntimeError(
        f'Failed to fetch MERIT-Hydro half-tile ({lat_top}, {lon_left}) '
        f'after {retries} attempts.'
    )


def download_merit_d8_tile(
    lat_top: int,
    lon_left: int,
    target_dir: str | Path,
    *,
    ee_project: str,
    credentials: CredentialsProtocol | None = None,
) -> Path:
    """Download a 5x5 deg (6000, 6000) uint8 MERIT-Hydro D8 tile atomically."""
    if not target_dir:
        raise ValueError('An explicit target_dir must be provided.')
    if not ee_project or not str(ee_project).strip():
        raise ValueError('An explicit ee_project must be provided.')

    tile_lat = int(lat_top)
    tile_lon = int(lon_left)
    tile_name = tile_key_to_filename(tile_lat, tile_lon)
    if not is_tile_in_coverage(tile_lat, tile_lon, dataset=MERIT_HYDRO_90M):
        raise ValueError(
            f'Tile {tile_name} is outside the MERIT-Hydro coverage domain '
            f'({MERIT_HYDRO_90M.min_lat}° to {MERIT_HYDRO_90M.max_lat}° '
            'latitude).'
        )

    directory = Path(target_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    out_path = directory / tile_name
    if out_path.is_file() and out_path.stat().st_size >= MIN_TILE_FILE_BYTES:
        return out_path

    top_arr = fetch_merit_d8_half_tile(
        float(tile_lat),
        float(tile_lon),
        ee_project=ee_project,
        credentials=credentials,
    )
    bot_arr = fetch_merit_d8_half_tile(
        float(tile_lat) - 2.5,
        float(tile_lon),
        ee_project=ee_project,
        credentials=credentials,
    )
    expected_half = (HALF_ROWS, FULL_COLS)
    if top_arr.shape != expected_half or bot_arr.shape != expected_half:
        raise ValueError(
            f'Unexpected MERIT-Hydro half-tile shapes for {tile_name}: '
            f'top={top_arr.shape}, bottom={bot_arr.shape}; '
            f'expected {expected_half}.'
        )

    full_raw = np.vstack([top_arr, bot_arr]).astype(np.int16, copy=False)
    d8_uint8 = np.where(valid_d8_mask(full_raw), full_raw, 0).astype(np.uint8)

    with atomic_write_path(out_path, suffix='.npy') as tmp_path:
        np.save(tmp_path, d8_uint8)
    return out_path
