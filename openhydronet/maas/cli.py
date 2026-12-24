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

"""Command-line entry point (`fetch-maas-forecast`) for `openhydronet.maas`."""

from __future__ import annotations

import argparse
import errno
import json
import logging
import math
import os
import sqlite3
import stat
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from openhydronet.maas import config as maas_cfg
from openhydronet.maas._io import assert_no_symlink_in_path
from openhydronet.utils.file_paths import atomic_write_path
from openhydronet.utils.http import validate_timeout

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

_MAX_KEY_BYTES = 4096
_POSIX_GROUP_OTHER_MASK = 0o077
_EXIT_IO_ERROR = 1
_EXIT_USAGE_ERROR = 2


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for `fetch-maas-forecast`."""
    parser = argparse.ArgumentParser(
        prog='fetch-maas-forecast',
        description='Fetch FloodHub, GloFAS, and GEOGLOWS forecasts.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    add = parser.add_argument
    add('--lat', type=float, required=True, help='Probe latitude (EPSG:4326).')
    add('--lon', type=float, required=True, help='Probe longitude (EPSG:4326).')
    add(
        '--cache-dir',
        type=Path,
        required=True,
        help='Local directory for SQLite forecast and return-period caches.',
    )
    add('--river-networks-dir', type=Path, help='River network directory.')
    add('--models', default=','.join(maas_cfg.PROVIDERS), help='Providers CSV.')
    add('--gauge-id', help='Google FloodHub gauge ID.')
    add('--river-id', type=int, help='GEOGLOWS v2 9-digit reach ID (LINKNO).')
    add('--reach-id', help='HydroRIVERS reach ID (e.g. HYRIV_41000001).')
    add('--floodhub-api-key-file', type=Path, help='FloodHub API key file.')
    add('--forecast-days', type=int, default=15, help='GloFAS forecast days.')
    add(
        '--rp-method',
        choices=('gema', 'gumbel', 'weibull'),
        default=maas_cfg.DEFAULT_RETURN_PERIOD_METHOD,
        help='RP estimator.',
    )
    add(
        '--glofas-reference',
        choices=('control', 'median', 'mean'),
        default='control',
        help='GloFAS reference.',
    )
    add('--no-cache', action='store_true', help='Disable local caches.')
    t_def = maas_cfg.DEFAULT_HTTP_TIMEOUT_S
    add('--timeout', type=float, default=t_def, help='Timeout (s).')
    add('--output', type=Path, help='Output JSON path (stdout if omitted).')
    return parser.parse_args(argv)


def _check_key_stat(fd: int, key_file: Path) -> None:
    """Validate `fstat(fd)` is a regular file within size limits."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f'--floodhub-api-key-file not regular: {key_file}')
    mode = stat.S_IMODE(st.st_mode)
    if os.name == 'posix' and mode & _POSIX_GROUP_OTHER_MASK:
        logger.warning('Key file %s mode %o; use chmod 600.', key_file, mode)
    if st.st_size > _MAX_KEY_BYTES:
        raise ValueError(f'Key file > {_MAX_KEY_BYTES} bytes: {key_file}')


def _load_floodhub_api_key(key_file: Path | None) -> str:
    """Resolve the FloodHub API key from a bounded regular file or env var."""
    if key_file is None:
        return maas_cfg.validate_api_key(
            os.environ.get('FLOODHUB_API_KEY', '').strip()
        )
    if not hasattr(os, 'O_NOFOLLOW') and key_file.is_symlink():
        raise ValueError(f'Key file is a symlink: {key_file}')
    flags = (
        os.O_RDONLY
        | getattr(os, 'O_BINARY', 0)
        | getattr(os, 'O_NONBLOCK', 0)
        | getattr(os, 'O_NOFOLLOW', 0)
    )
    try:
        fd = os.open(key_file, flags)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f'Key file missing: {key_file}') from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f'Key file is a symlink: {key_file}') from exc
        raise
    try:
        _check_key_stat(fd, key_file)
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, 'rb') as handle:
        raw = handle.read(_MAX_KEY_BYTES + 1)
    if len(raw) > _MAX_KEY_BYTES:
        raise ValueError(f'Key file > {_MAX_KEY_BYTES} bytes: {key_file}')
    try:
        key_text = raw.decode('utf-8').strip()
    except UnicodeDecodeError as exc:
        raise ValueError(f'Key file not UTF-8: {key_file}') from exc
    return maas_cfg.validate_api_key(key_text, label='--floodhub-api-key-file')


def _validate_output_path(output: Path | None) -> None:
    """Reject symlink or non-regular `--output` targets."""
    if output is None:
        return
    abs_out = output.expanduser().absolute()
    assert_no_symlink_in_path(abs_out)
    try:
        st = abs_out.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f'Refusing symlink --output path: {output}')
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f'Refusing non-regular output path: {output}')


def _validate_cli_args(args: argparse.Namespace) -> None:
    """Validate parsed CLI numeric flags and output target upfront."""
    for flag, val, lo, hi in (
        ('--lat', args.lat, maas_cfg.MIN_LAT, maas_cfg.MAX_LAT),
        ('--lon', args.lon, maas_cfg.MIN_LON, maas_cfg.MAX_LON),
    ):
        if not (math.isfinite(val) and lo <= val <= hi):
            raise ValueError(f'{flag} must be in [{lo:g}, {hi:g}]: {val}')
    validate_timeout(args.timeout, label='--timeout')
    if args.forecast_days < 1:
        raise ValueError(f'--forecast-days must be >= 1: {args.forecast_days}')
    _validate_output_path(args.output)


def _run(args: argparse.Namespace) -> int:
    """Validate inputs, fetch forecasts, and emit RFC-8259 JSON output."""
    _validate_cli_args(args)
    from openhydronet.maas.fetcher import MaaSDataFetcher  # noqa: PLC0415

    models = maas_cfg.normalize_requested_models(
        [m.strip() for m in args.models.split(',') if m.strip()]
    )
    use_cache = not args.no_cache
    config = maas_cfg.MaaSConfig(
        cache_dir=args.cache_dir,
        river_networks_dir=args.river_networks_dir or args.cache_dir,
        floodhub_api_key=_load_floodhub_api_key(args.floodhub_api_key_file),
        http_timeout_s=args.timeout,
        use_cache=use_cache,
    )
    with MaaSDataFetcher(config) as fetcher:
        result = fetcher.fetch_forecasts(
            lat=args.lat,
            lon=args.lon,
            models=models,
            gauge_id=args.gauge_id,
            river_id=args.river_id,
            reach_id=args.reach_id,
            glofas_reference=args.glofas_reference,
            forecast_days=args.forecast_days,
            rp_method=args.rp_method,
            use_cache=use_cache,
        )
    payload = {k: v for k, v in result.items() if k != 'dataframe'}
    text = json.dumps(payload, indent=2, allow_nan=False) + '\n'
    if args.output is None:
        sys.stdout.write(text)
    else:
        _validate_output_path(args.output)
        with atomic_write_path(args.output) as tmp_path:
            tmp_path.write_text(text, encoding='utf-8')
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Execute `fetch-maas-forecast` CLI command."""
    args = parse_args(argv)
    try:
        return _run(args)
    except (ValueError, TypeError) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_USAGE_ERROR
    except (OSError, sqlite3.Error) as exc:
        sys.stderr.write(f'Error: {exc}\n')
        return _EXIT_IO_ERROR


if __name__ == '__main__':
    raise SystemExit(main())
