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

"""Per-process C BFS kernel compiler and loader for 5x5 degree D8 tiles."""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from openhydronet.multimet.catchment_delineation.config import TILE_CELLS

logger = logging.getLogger(__name__)

_C_EXPECTED_TILE_CELLS: int = 6000
_NON_OWNER_WRITE_MASK: int = stat.S_IWGRP | stat.S_IWOTH
_MAX_COMPILE_TIMEOUT_ATTEMPTS: int = 2

_C_BFS_SOURCE = r"""
#include <stdint.h>

static const int DR[8]  = {-1, -1,  0,  1,  1,  1,  0, -1};
static const int DC[8]  = { 0,  1,  1,  1,  0, -1, -1, -1};
static const uint8_t REQ[8] = {4, 8, 16, 32, 64, 128, 1, 2};

int64_t bfs_tile_c(
    const uint8_t* grid,
    uint8_t* visited,
    int32_t* queue,
    int32_t q_tail,
    int32_t* b_r,
    int32_t* b_c,
    uint8_t* b_req,
    int32_t max_b,
    int32_t* out_b_count,
    int64_t remaining_budget
) {
    const int TILE = 6000;
    const int32_t MAX_CELLS = TILE * TILE;
    if (q_tail < 0 || q_tail > MAX_CELLS) {
        *out_b_count = 0;
        return 0;
    }
    int32_t head = 0;
    int32_t b_cnt = 0;
    int64_t popped = 0;

    while (head < q_tail) {
        if (remaining_budget >= 0 && popped >= remaining_budget) {
            *out_b_count = -1;
            return popped;
        }
        int32_t idx = queue[head++];
        if (idx < 0 || idx >= MAX_CELLS) {
            continue;
        }
        popped++;
        int r = idx / TILE;
        int c = idx % TILE;

        if (r > 0 && r < TILE - 1 && c > 0 && c < TILE - 1) {
            for (int d = 0; d < 8; d++) {
                int nidx = idx + DR[d] * TILE + DC[d];
                if (!visited[nidx] && grid[nidx] == REQ[d]) {
                    visited[nidx] = 1;
                    if (q_tail < MAX_CELLS) {
                        queue[q_tail++] = nidx;
                    }
                }
            }
        } else {
            for (int d = 0; d < 8; d++) {
                int nr = r + DR[d];
                int nc = c + DC[d];
                if (nr >= 0 && nr < TILE && nc >= 0 && nc < TILE) {
                    int nidx = nr * TILE + nc;
                    if (!visited[nidx] && grid[nidx] == REQ[d]) {
                        visited[nidx] = 1;
                        if (q_tail < MAX_CELLS) {
                            queue[q_tail++] = nidx;
                        }
                    }
                } else if (b_cnt < max_b) {
                    b_r[b_cnt] = nr;
                    b_c[b_cnt] = nc;
                    b_req[b_cnt] = REQ[d];
                    b_cnt++;
                }
            }
        }
    }
    *out_b_count = b_cnt;
    return popped;
}
"""


@dataclass
class _CBfsState:
    """Process-local state for the optional compiled C BFS shared library."""

    lib: ctypes.CDLL | None = None
    initialized: bool = False
    timeout_attempts: int = 0


_C_BFS_STATE = _CBfsState()
_C_LIB_LOCK = threading.Lock()


def _find_trusted_compiler() -> str | None:
    """Return resolved path to the first trusted C compiler on PATH."""
    if not hasattr(os, 'geteuid'):
        return None
    euid = os.geteuid()
    for name in ('gcc', 'clang', 'cc'):
        raw_compiler = shutil.which(name)
        if not raw_compiler:
            continue
        comp_path = Path(raw_compiler)
        try:
            if comp_path.lstat().st_uid not in (0, euid):
                logger.debug('Skipping untrusted compiler: %s', raw_compiler)
                continue
            resolved = comp_path.resolve()
            parent_st = resolved.parent.lstat()
            file_st = resolved.lstat()
        except OSError:
            continue
        if (
            stat.S_ISDIR(parent_st.st_mode)
            and parent_st.st_uid in (0, euid)
            and (parent_st.st_mode & _NON_OWNER_WRITE_MASK) == 0
            and stat.S_ISREG(file_st.st_mode)
            and file_st.st_uid in (0, euid)
            and (file_st.st_mode & _NON_OWNER_WRITE_MASK) == 0
        ):
            return str(resolved)
        logger.debug('Skipping untrusted C compiler at %s', raw_compiler)
    return None


def _compile_c_bfs_lib(compiler: str) -> ctypes.CDLL:
    """Compile the C BFS kernel into a fresh 0o700 temp dir and load it."""
    flags = (
        ['-O3', '-dynamiclib']
        if sys.platform == 'darwin'
        else ['-O3', '-shared', '-fPIC']
    )
    so_ext = '.dylib' if sys.platform == 'darwin' else '.so'
    tmpdir = tempfile.mkdtemp(prefix='openhydronet_bfs_')
    atexit.register(shutil.rmtree, tmpdir, ignore_errors=True)
    try:
        tmp_path = Path(tmpdir)
        tmp_path.chmod(0o700)
        src_path = tmp_path / 'bfs.c'
        so_path = tmp_path / f'bfs{so_ext}'
        src_path.write_text(_C_BFS_SOURCE, encoding='utf-8')
        compile_env = {
            'PATH': f'{Path(compiler).parent}:/usr/bin:/bin',
            'TMPDIR': tmpdir,
            'HOME': tmpdir,
        }
        subprocess.run(  # noqa: S603 - resolved trusted compiler and fixed args
            [compiler, *flags, str(src_path), '-o', str(so_path)],
            check=True,
            capture_output=True,
            timeout=30,
            env=compile_env,
        )
        so_path.chmod(0o700)
        lib = ctypes.CDLL(str(so_path))
    except Exception:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.bfs_tile_c.restype = ctypes.c_int64
    lib.bfs_tile_c.argtypes = [
        u8_p,
        u8_p,
        i32_p,
        ctypes.c_int32,
        i32_p,
        i32_p,
        u8_p,
        ctypes.c_int32,
        i32_p,
        ctypes.c_int64,
    ]
    return lib


def get_c_bfs_lib() -> ctypes.CDLL | None:
    """Return the compiled C BFS library, compiling lazily if available."""
    if _C_BFS_STATE.initialized:
        return _C_BFS_STATE.lib

    with _C_LIB_LOCK:
        if _C_BFS_STATE.initialized:
            return _C_BFS_STATE.lib
        if (
            sys.platform == 'win32'
            or not hasattr(os, 'geteuid')
            or TILE_CELLS != _C_EXPECTED_TILE_CELLS
        ):
            _C_BFS_STATE.lib = None
            _C_BFS_STATE.initialized = True
            return None

        retryable_timeout = False
        try:
            compiler = _find_trusted_compiler()
            _C_BFS_STATE.lib = (
                _compile_c_bfs_lib(compiler) if compiler is not None else None
            )
        except subprocess.TimeoutExpired as exc:
            _C_BFS_STATE.timeout_attempts += 1
            retryable_timeout = (
                _C_BFS_STATE.timeout_attempts < _MAX_COMPILE_TIMEOUT_ATTEMPTS
            )
            logger.debug('C BFS compile timed out; using NumPy: %s', exc)
            _C_BFS_STATE.lib = None
        except (OSError, subprocess.SubprocessError, AttributeError) as exc:
            logger.debug('C BFS unavailable; using NumPy fallback: %s', exc)
            _C_BFS_STATE.lib = None
        finally:
            if not retryable_timeout:
                _C_BFS_STATE.initialized = True
    return _C_BFS_STATE.lib
