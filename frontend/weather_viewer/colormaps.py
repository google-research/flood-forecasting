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
"""RGBA colormaps, PNG encoding, and colorbar LUT rendering."""

from __future__ import annotations

import struct
import zlib
from typing import TYPE_CHECKING

import numpy as np

from frontend.weather_fetcher.config import SUPPORTED_VARIABLES

if TYPE_CHECKING:
    from collections.abc import Sequence

TEMP_LEVELS: int = 128
PRESSURE_LEVELS: int = 51
WIND_LEVELS: int = 128

_PNG_SIGNATURE: bytes = b'\x89PNG\r\n\x1a\n'
_PNG_BIT_DEPTH: int = 8
_PNG_COLOR_TYPE_INDEXED: int = 3
_PNG_COLOR_TYPE_RGBA: int = 6
_RGBA_COMPRESS_LEVEL: int = 1
_INDEXED_COMPRESS_LEVEL: int = 6

_JET_ALPHA: int = 180
_PRESSURE_RGB: tuple[int, int, int] = (14, 165, 233)
_PRESSURE_ALPHA_MIN: float = 30.0
_PRESSURE_ALPHA_SPAN: float = 50.0
_ISOBAR_RGBA: tuple[int, int, int, int] = (255, 255, 255, 220)
_ISOBAR_INTERVAL_HPA: float = 4.0
_ISOBAR_LOW_REM: float = 0.3
_ISOBAR_HIGH_REM: float = 3.7

_SMOOTH_KERNEL_SIZE: int = 3
_MAX_COLORBAR_WIDTH: int = 4096
_MAX_COLORBAR_HEIGHT: int = 1024

RAIN_RATE_CLASSES: tuple[tuple[float, tuple[int, int, int, int]], ...] = (
    (0.1, (125, 211, 252, 150)),
    (0.5, (59, 130, 246, 185)),
    (2.0, (34, 197, 94, 205)),
    (5.0, (234, 179, 8, 220)),
    (10.0, (239, 68, 68, 235)),
    (20.0, (192, 38, 211, 245)),
)

RAIN_ACCUM_CLASSES: tuple[tuple[float, tuple[int, int, int, int]], ...] = (
    (1.0, (125, 211, 252, 140)),
    (5.0, (59, 130, 246, 175)),
    (10.0, (34, 197, 94, 195)),
    (25.0, (234, 179, 8, 215)),
    (50.0, (239, 68, 68, 230)),
    (100.0, (192, 38, 211, 245)),
)


def _is_strict_int(value: object) -> bool:
    """Return True iff ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack('!I', len(data))
        + tag
        + data
        + struct.pack('!I', zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def _encode_png(  # noqa: PLR0913
    width: int,
    height: int,
    color_type: int,
    raw_scanlines: bytes | bytearray,
    *,
    compress_level: int,
    extra_chunks: Sequence[tuple[bytes, bytes]] = (),
) -> bytes:
    """Assemble an 8-bit PNG byte stream from standard chunks."""
    ihdr = struct.pack(
        '!IIBBBBB', width, height, _PNG_BIT_DEPTH, color_type, 0, 0, 0
    )
    chunks = [
        _PNG_SIGNATURE,
        _png_chunk(b'IHDR', ihdr),
        *(_png_chunk(tag, payload) for tag, payload in extra_chunks),
        _png_chunk(
            b'IDAT', zlib.compress(bytes(raw_scanlines), compress_level)
        ),
        _png_chunk(b'IEND', b''),
    ]
    return b''.join(chunks)


def make_png_bytes(
    width: int, height: int, raw_pixels: bytes | bytearray
) -> bytes:
    """Encode raw RGBA scanlines (with filter byte per row) into PNG bytes."""
    return _encode_png(
        width,
        height,
        _PNG_COLOR_TYPE_RGBA,
        raw_pixels,
        compress_level=_RGBA_COMPRESS_LEVEL,
    )


def encode_rgba_png(rgba: np.ndarray) -> bytes:
    """Encode an `(H, W, 4)` uint8 RGBA array as a PNG byte stream."""
    height, width, _ = rgba.shape
    raw = np.zeros((height, 1 + width * 4), dtype=np.uint8)
    raw[:, 1:] = rgba.reshape(height, width * 4)
    return make_png_bytes(width, height, raw.tobytes())


def encode_indexed_png(idx: np.ndarray, palette: np.ndarray) -> bytes:
    """Encode an 8-bit palette PNG with per-entry alpha (tRNS)."""
    height, width = idx.shape
    raw = np.zeros((height, width + 1), dtype=np.uint8)
    raw[:, 1:] = idx
    return _encode_png(
        width,
        height,
        _PNG_COLOR_TYPE_INDEXED,
        raw.tobytes(),
        compress_level=_INDEXED_COMPRESS_LEVEL,
        extra_chunks=(
            (b'PLTE', palette[:, :3].astype(np.uint8).tobytes()),
            (b'tRNS', palette[:, 3].astype(np.uint8).tobytes()),
        ),
    )


def classify_values(
    values: np.ndarray,
    classes: Sequence[tuple[float, tuple[int, int, int, int]]],
) -> np.ndarray:
    """Map 2D scalar values into discrete RGBA color classes."""
    rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
    for lower, color in classes:
        rgba[values >= lower] = color
    return rgba


def _normalize(values: np.ndarray, var_key: str) -> np.ndarray:
    """Normalize ``values`` to ``[0, 1]`` using ``SUPPORTED_VARIABLES``."""
    cfg = SUPPORTED_VARIABLES[var_key]
    vmin = float(cfg['min'])
    vmax = float(cfg['max'])
    return np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)


def _jet_rgba(norm: np.ndarray, alpha: int = _JET_ALPHA) -> np.ndarray:
    """Map normalized ``[0, 1]`` scalars to jet-like RGBA uint8 colors."""
    rgba = np.empty((*norm.shape, 4), dtype=np.uint8)
    for channel, centre in ((0, 3), (1, 2), (2, 1)):
        rgba[..., channel] = (
            255 * np.clip(1.5 - np.abs(norm * 4.0 - centre), 0.0, 1.0)
        ).astype(np.uint8)
    rgba[..., 3] = alpha
    return rgba


def colorize_rgba(
    var_key: str,
    values: np.ndarray,
    *,
    draw_isobars: bool = True,
) -> np.ndarray:
    """Map 2D physical field values to an `(H, W, 4)` RGBA uint8 array."""
    finite = np.isfinite(values)
    v = np.where(finite, values, 0.0)
    if var_key == 'precipitation':
        rgba = classify_values(v, RAIN_RATE_CLASSES)
    elif var_key == 'accumulated_precip':
        rgba = classify_values(v, RAIN_ACCUM_CLASSES)
    elif var_key in {'temperature', 'wind'}:
        rgba = _jet_rgba(_normalize(v, var_key))
    elif var_key == 'pressure':
        norm = _normalize(v, 'pressure')
        rgba = np.empty((*v.shape, 4), dtype=np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = _PRESSURE_RGB
        rgba[..., 3] = (
            _PRESSURE_ALPHA_MIN + norm * _PRESSURE_ALPHA_SPAN
        ).astype(np.uint8)
        if draw_isobars:
            rem = np.abs(np.mod(v, _ISOBAR_INTERVAL_HPA))
            isobar = (rem < _ISOBAR_LOW_REM) | (rem > _ISOBAR_HIGH_REM)
            rgba[isobar] = _ISOBAR_RGBA
    else:
        rgba = np.zeros((*v.shape, 4), dtype=np.uint8)
    rgba[~finite] = 0
    return rgba


def _pad_spherical(arr: np.ndarray) -> np.ndarray:
    """Pad 1 cell vertically (edge-clamped) and horizontally (wrapped)."""
    return np.pad(
        np.pad(arr, ((1, 1), (0, 0)), mode='edge'),
        ((0, 0), (1, 1)),
        mode='wrap',
    )


def _box_smooth(values: np.ndarray) -> np.ndarray:
    """NaN-aware 3x3 box smooth with antimeridian wrap and polar clamping."""
    arr = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(arr)
    padded_vals = _pad_spherical(np.where(finite, arr, np.float32(0.0)))
    padded_mask = _pad_spherical(finite.astype(np.float32))
    h, w = arr.shape
    total = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    for dy in range(_SMOOTH_KERNEL_SIZE):
        for dx in range(_SMOOTH_KERNEL_SIZE):
            total += padded_vals[dy : dy + h, dx : dx + w]
            count += padded_mask[dy : dy + h, dx : dx + w]
    safe_count = np.where(count > 0.0, count, np.float32(1.0))
    return np.where(
        finite & (count > 0.0), total / safe_count, np.float32(np.nan)
    )


def colorize_indexed(
    var_key: str, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return palette indices (uint8) and RGBA palette (0 is transparent)."""
    finite = np.isfinite(values)
    v = np.where(finite, values, 0.0).astype(np.float32)
    if var_key in {'precipitation', 'accumulated_precip'}:
        classes = (
            RAIN_RATE_CLASSES
            if var_key == 'precipitation'
            else RAIN_ACCUM_CLASSES
        )
        bounds = np.array([lower for lower, _ in classes], dtype=np.float32)
        idx = np.searchsorted(bounds, v, side='right').astype(np.uint8)
        palette = np.array(
            [(0, 0, 0, 0)] + [color for _, color in classes], dtype=np.uint8
        )
    elif var_key in {'temperature', 'wind'}:
        n = TEMP_LEVELS if var_key == 'temperature' else WIND_LEVELS
        norm = _normalize(v, var_key)
        idx = (1 + np.rint(norm * (n - 1))).astype(np.uint8)
        palette = np.zeros((n + 1, 4), dtype=np.uint8)
        palette[1:] = _jet_rgba(np.linspace(0.0, 1.0, n))
    elif var_key == 'pressure':
        n = PRESSURE_LEVELS
        smooth = _box_smooth(values)
        smooth_finite = np.isfinite(smooth)
        safe_smooth = np.where(smooth_finite, smooth, np.float32(0.0))
        norm = _normalize(safe_smooth, 'pressure')
        idx = (1 + np.rint(norm * (n - 1))).astype(np.uint8)
        band = np.floor(safe_smooth / _ISOBAR_INTERVAL_HPA)
        edge = np.zeros(band.shape, dtype=bool)
        edge[:-1, :] |= band[:-1, :] != band[1:, :]
        edge[:, :-1] |= band[:, :-1] != band[:, 1:]
        if band.shape[1] > 1:
            edge[:, -1] |= band[:, -1] != band[:, 0]
        eroded_finite = smooth_finite.copy()
        eroded_finite[:-1, :] &= smooth_finite[1:, :]
        eroded_finite[1:, :] &= smooth_finite[:-1, :]
        eroded_finite[:, :-1] &= smooth_finite[:, 1:]
        eroded_finite[:, 1:] &= smooth_finite[:, :-1]
        if band.shape[1] > 1:
            eroded_finite[:, -1] &= smooth_finite[:, 0]
            eroded_finite[:, 0] &= smooth_finite[:, -1]
        edge &= eroded_finite
        idx[edge] = n + 1
        levels = np.linspace(0.0, 1.0, n)
        palette = np.zeros((n + 2, 4), dtype=np.uint8)
        palette[1 : n + 1, :3] = _PRESSURE_RGB
        palette[1 : n + 1, 3] = (
            _PRESSURE_ALPHA_MIN + levels * _PRESSURE_ALPHA_SPAN
        ).astype(np.uint8)
        palette[n + 1] = _ISOBAR_RGBA
    else:
        idx = np.zeros(v.shape, dtype=np.uint8)
        palette = np.zeros((1, 4), dtype=np.uint8)
    idx[~finite] = 0
    return idx, palette


def render_colorbar_lut_png(
    var_key: str, width: int = 256, height: int = 16
) -> bytes:
    """Render a horizontal colorbar LUT PNG for a supported variable."""
    if var_key not in SUPPORTED_VARIABLES:
        msg = (
            f'Unsupported variable {var_key!r}. Supported:'
            f' {list(SUPPORTED_VARIABLES)}'
        )
        raise ValueError(msg)
    if not _is_strict_int(width) or not (1 <= width <= _MAX_COLORBAR_WIDTH):
        raise ValueError(
            f'Colorbar width must be an int in [1, {_MAX_COLORBAR_WIDTH}];'
            f' got {width!r}.'
        )
    if not _is_strict_int(height) or not (1 <= height <= _MAX_COLORBAR_HEIGHT):
        raise ValueError(
            f'Colorbar height must be an int in [1, {_MAX_COLORBAR_HEIGHT}];'
            f' got {height!r}.'
        )
    var_cfg = SUPPORTED_VARIABLES[var_key]
    vmin = float(var_cfg['min'])
    vmax = float(var_cfg['max'])
    ramp = np.linspace(vmin, vmax, width, dtype=np.float32)[None, :]
    grid = np.repeat(ramp, height, axis=0)
    rgba = colorize_rgba(var_key, grid, draw_isobars=False)
    return encode_rgba_png(rgba)
