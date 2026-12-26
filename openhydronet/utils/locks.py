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
"""Process-wide synchronization primitives shared across OpenHydroNet."""

from __future__ import annotations

import threading

# Process-wide mutex serializing non-thread-safe libnetcdf / libhdf5 C calls
# shared across multimet and maas modules.
NETCDF_LOCK = threading.Lock()

__all__ = ['NETCDF_LOCK']
