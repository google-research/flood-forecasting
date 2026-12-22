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

"""Shared pytest hooks, resource cleanup, and Zarr v2 helpers for benchmarks."""

from __future__ import annotations

import gc
import logging
import sys
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import pytest
import torch

if TYPE_CHECKING:
    from pathlib import Path

    import xarray as xr


def write_zarr_v2(ds: xr.Dataset, path: Path) -> Path:
    """Write an ``xarray.Dataset`` to Zarr v2 with consolidated metadata.

    Explicitly specifying ``zarr_format=2, consolidated=True`` avoids Zarr v3
    ``ZarrUserWarning`` and ``UnstableSpecificationWarning`` notices on string
    coordinates while matching OpenHydroNet's production Zarr store format.
    """
    ds.to_zarr(path, mode='w', zarr_format=2, consolidated=True)
    return path


def symlink_or_skip(link: Path, target: Path) -> None:
    """Create a symlink, skipping cleanly on Windows lacking symlink rights."""
    try:
        link.symlink_to(target)
    except OSError as exc:
        if sys.platform == 'win32':
            pytest.skip(f'Symlink creation unavailable on Windows: {exc}')
        raise


def pytest_collection_finish(session: pytest.Session) -> None:
    """Freeze import-time objects to eliminate per-dataset ``gc.collect`` cost.

    ``Multimet.__init__`` calls ``memory.release()`` (``gc.collect()``) four
    times per dataset initialization. Freezing permanent modules avoids
    rescanning hundreds of thousands of import-time objects on every call.
    """
    del session
    gc.collect()
    gc.freeze()


@pytest.fixture(autouse=True, scope='session')
def _single_thread_cpu_torch() -> None:
    """Avoid multi-core CPU thread oversubscription on tiny unit-test LSTMs."""
    torch.set_num_threads(1)


def _close_file_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            handler.close()
            logger.removeHandler(handler)


def _cleanup_open_resources() -> None:
    """Close open logging FileHandlers, matplotlib figures, and Zarr caches."""
    _close_file_handlers(logging.root)
    for obj in list(logging.Logger.manager.loggerDict.values()):
        if isinstance(obj, logging.Logger) and obj.handlers:
            _close_file_handlers(obj)
    if plt.get_fignums():
        plt.close('all')
    mm_mod = sys.modules.get('openhydronet.model.datasetzoo.multimet')
    if mm_mod is not None:
        open_zarr = getattr(mm_mod, '_open_zarr', None)
        if open_zarr is not None and hasattr(open_zarr, 'cache_clear'):
            open_zarr.cache_clear()
    cd_mod = sys.modules.get('benchmarks.catchment_delineation')
    if cd_mod is not None:
        reset_fn = getattr(cd_mod, '_reset_worker_delineator', None)
        if callable(reset_fn):
            reset_fn()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(
    item: pytest.Item, nextitem: pytest.Item | None
) -> None:
    """Clean up logging file handles and caches before tmp_path teardown."""
    del item, nextitem
    _cleanup_open_resources()
