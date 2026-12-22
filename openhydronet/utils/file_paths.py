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
"""Shared cache path helpers for OpenHydroNet."""

import os
from pathlib import Path


def get_cache_root() -> Path:
    """Return user-private cache root honoring safe absolute XDG_CACHE_HOME.

    Resolves ``XDG_CACHE_HOME/openhydronet`` when ``XDG_CACHE_HOME`` is a safe
    absolute path (no NUL bytes, no ``..`` traversal, and no cross-user
    ``~otheruser`` tilde expansion), otherwise falls back to
    ``~/.cache/openhydronet``. Computed lazily so importing this module never
    touches the filesystem or freezes ``HOME``.

    Returns
    -------
    Path
        Path to the OpenHydroNet cache root directory.
    """
    xdg_cache = os.environ.get('XDG_CACHE_HOME', '').strip()
    if xdg_cache and '\x00' not in xdg_cache:
        if xdg_cache.startswith('~') and not (
            xdg_cache == '~' or xdg_cache.startswith(('~/', '~\\'))
        ):
            return Path.home() / '.cache' / 'openhydronet'
        candidate = Path(xdg_cache).expanduser()
        if candidate.is_absolute() and '..' not in candidate.parts:
            return candidate / 'openhydronet'
    return Path.home() / '.cache' / 'openhydronet'


__all__ = ['get_cache_root']
