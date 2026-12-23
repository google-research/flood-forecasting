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

"""Shared Google Cloud Storage utilities for MultiMet data workflows."""

from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

logger = logging.getLogger(__name__)
_GCS_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_WILDCARD_CHARS = frozenset("*?[]")


def is_gcs_path(path: str | Path | None) -> bool:
  """Returns whether path is a Google Cloud Storage URI."""
  return path is not None and str(path).startswith(
      ("gs://", "gcs://", "gs:/", "gcs:/")
  )


def normalize_gcs_path(path: str | Path) -> str:
  """Normalizes a GCS URI, restoring double slashes if Path() stripped one."""
  if path is None:
    raise ValueError("Cannot normalize a None path.")
  raw = str(path).strip()
  if not raw:
    raise ValueError("Cannot normalize an empty path.")
  if raw.startswith("gs:/") and not raw.startswith("gs://"):
    return "gs://" + raw[4:]
  if raw.startswith("gcs:/") and not raw.startswith("gcs://"):
    return "gcs://" + raw[5:]
  return raw


def _require_gcs_uri(
    uri: str | Path, *, allow_wildcards: bool = False
) -> str:
  """Validates a GCS URI and normalizes gcs:// to gs:// for gcloud."""
  normalized = normalize_gcs_path(uri)
  if normalized.startswith("gcs://"):
    normalized = "gs://" + normalized[6:]
  if not normalized.startswith("gs://"):
    raise ValueError(f"Expected a gs:// or gcs:// URI, got {str(uri)!r}.")
  bucket, _, obj_path = normalized[5:].partition("/")
  if not _GCS_BUCKET_RE.fullmatch(bucket):
    raise ValueError(f"Invalid GCS bucket name in URI: {normalized!r}.")
  if any(seg == ".." for seg in obj_path.split("/")):
    raise ValueError(f'Path traversal ("..") not allowed in URI: {normalized!r}.')
  if not allow_wildcards and any(ch in _WILDCARD_CHARS for ch in obj_path):
    raise ValueError(f"Wildcards are not allowed in GCS URI: {normalized!r}.")
  return normalized


def strip_gcs_prefix(gcs_uri: str) -> str:
  """Strips the gs:// or gcs:// prefix from a GCS URI for gcsfs calls."""
  normalized = normalize_gcs_path(gcs_uri)
  if normalized.startswith("gs://"):
    return normalized[5:]
  if normalized.startswith("gcs://"):
    return normalized[6:]
  return normalized


def _run_gcloud(
    subcommand: list[str], *operands: str, timeout: int
) -> subprocess.CompletedProcess[str] | None:
  """Runs `gcloud <subcommand> -- <operands>` if gcloud is on PATH."""
  gcloud_bin = shutil.which("gcloud")
  if not gcloud_bin:
    return None
  return subprocess.run(
      [gcloud_bin, *subcommand, "--", *operands],
      capture_output=True,
      text=True,
      timeout=timeout,
      check=False,
  )


def _atomic_replace(src: Path, dst: Path) -> None:
  """Replaces dst with src, tolerating Windows concurrent-replace races."""
  try:
    src.replace(dst)
  except PermissionError:
    if sys.platform != "win32":
      raise
    for _ in range(5):
      with contextlib.suppress(OSError):
        st = dst.stat()
        if stat.S_ISREG(st.st_mode) and st.st_size > 0:
          return
      time.sleep(0.02)
    raise


def gcs_path_exists(gcs_uri: str, timeout: int = 60) -> bool:
  """Checks if a GCS URI exists (`timeout` in seconds applies to gcloud)."""
  normalized = _require_gcs_uri(gcs_uri, allow_wildcards=True)
  res = _run_gcloud(["storage", "ls"], normalized, timeout=timeout)
  if res is not None:
    return res.returncode == 0

  import gcsfs

  fs = gcsfs.GCSFileSystem()
  return bool(fs.exists(strip_gcs_prefix(normalized).rstrip("/")))


def read_bytes_from_gcs(source_uri: str) -> bytes:
  """Streams a remote GCS object directly into memory as bytes."""
  if not source_uri:
    raise ValueError("source_uri must be explicitly provided.")
  import gcsfs

  fs = gcsfs.GCSFileSystem()
  normalized = _require_gcs_uri(source_uri)
  remote_path = strip_gcs_prefix(normalized)
  if not fs.exists(remote_path):
    raise FileNotFoundError(f"Remote GCS object does not exist: {normalized}")
  data = fs.cat_file(remote_path)
  return data.encode("utf-8") if isinstance(data, str) else bytes(data)


def download_file_from_gcs(
    source_uri: str, dest_path: str | Path, timeout: int = 120
) -> Path:
  """Atomically downloads a single GCS object to a local path."""
  if not source_uri:
    raise ValueError("source_uri must be explicitly provided.")
  if not dest_path:
    raise ValueError("dest_path must be explicitly provided.")

  normalized_src = _require_gcs_uri(source_uri)
  target_file = Path(dest_path).expanduser()
  target_file.parent.mkdir(parents=True, exist_ok=True)
  tmp_file: Path | None = None

  try:
    with tempfile.NamedTemporaryFile(
        dir=target_file.parent,
        prefix=f".{target_file.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
      tmp_file = Path(handle.name)

    res = _run_gcloud(
        ["storage", "cp"], normalized_src, str(tmp_file), timeout=timeout
    )
    if res is not None:
      if res.returncode != 0:
        detail = res.stderr.strip() or f"exit code {res.returncode}"
        raise FileNotFoundError(
            f"Failed to download {normalized_src} to {target_file}: {detail}"
        )
    else:
      import gcsfs

      fs = gcsfs.GCSFileSystem()
      remote_path = strip_gcs_prefix(normalized_src)
      if not fs.exists(remote_path):
        raise FileNotFoundError(
            f"Remote GCS file does not exist: {normalized_src}"
        )
      fs.get(remote_path, str(tmp_file))
      if sys.platform != "win32":
        with contextlib.suppress(OSError):
          os.chmod(tmp_file, 0o644)

    if tmp_file.exists() and tmp_file.stat().st_size > 0:
      _atomic_replace(tmp_file, target_file)
      return target_file
    raise FileNotFoundError(
        f"Failed to download {normalized_src} to {target_file}: "
        "downloaded file is empty or missing."
    )
  finally:
    if tmp_file is not None:
      for candidate in (tmp_file, tmp_file.with_name(tmp_file.name + "_.gstmp")):
        with contextlib.suppress(OSError):
          candidate.unlink(missing_ok=True)


def download_directory_from_gcs(
    source_uri: str, dest_dir: str | Path, timeout: int = 600
) -> Path:
  """Atomically downloads a GCS directory into `dest_dir`."""
  if not source_uri:
    raise ValueError("source_uri must be explicitly provided.")
  if not dest_dir:
    raise ValueError("dest_dir must be explicitly provided.")

  normalized_src = _require_gcs_uri(source_uri).rstrip("/")
  dest_path = Path(dest_dir).expanduser()
  dest_path.parent.mkdir(parents=True, exist_ok=True)
  stage_dir = Path(
      tempfile.mkdtemp(
          prefix=f".{dest_path.name}.", suffix=".tmp", dir=dest_path.parent
      )
  )
  try:
    res = _run_gcloud(
        ["storage", "rsync", "-r"],
        f"{normalized_src}/",
        str(stage_dir),
        timeout=timeout,
    )
    if res is not None:
      if res.returncode != 0 or not any(stage_dir.iterdir()):
        detail = res.stderr.strip() or "downloaded directory is empty"
        raise RuntimeError(
            f"Failed to download {normalized_src} to {dest_path}: {detail}"
        )
    else:
      import gcsfs

      fs = gcsfs.GCSFileSystem()
      clean_src = strip_gcs_prefix(normalized_src).rstrip("/")
      if not fs.exists(clean_src):
        raise FileNotFoundError(
            f"GCS directory does not exist at {normalized_src}."
        )
      fs.get(f"{clean_src}/", str(stage_dir), recursive=True)

    if sys.platform != "win32":
      with contextlib.suppress(OSError):
        os.chmod(stage_dir, 0o755)
    if dest_path.exists():
      shutil.rmtree(dest_path)
    stage_dir.replace(dest_path)
    return dest_path
  finally:
    if stage_dir.exists():
      with contextlib.suppress(OSError):
        shutil.rmtree(stage_dir)


def download_hydroatlas_from_gcs(
    target_dir: str | Path, source_uri: str
) -> Path:
  """Downloads BasinATLAS_v10.gdb from GCS to `target_dir` if missing."""
  if not target_dir:
    raise ValueError("target_dir must be explicitly provided.")
  if not source_uri:
    raise ValueError("source_uri must be explicitly provided.")

  target_path = Path(target_dir).expanduser()
  dest_path = (
      target_path
      if target_path.name.endswith(".gdb")
      else target_path / "BasinATLAS_v10.gdb"
  )
  if dest_path.exists() and any(dest_path.iterdir()):
    logger.debug("BasinATLAS GDB already exists at: %s", dest_path)
    return dest_path

  logger.info(
      "Downloading HydroATLAS GDB from %s to %s...", source_uri, dest_path
  )
  return download_directory_from_gcs(source_uri=source_uri, dest_dir=dest_path)


def sync_gcs_directory(
    gcs_uri: str, local_dest: str | Path, timeout: int = 600
) -> Path:
  """Syncs a GCS directory to a local directory (`timeout` in seconds for gcloud)."""
  if not gcs_uri:
    raise ValueError("gcs_uri must be explicitly provided.")
  if not local_dest:
    raise ValueError("local_dest must be explicitly provided.")

  dest_path = Path(local_dest).expanduser()
  dest_path.mkdir(parents=True, exist_ok=True)
  normalized_uri = _require_gcs_uri(gcs_uri).rstrip("/") + "/"
  logger.debug("Syncing %s to local directory %s...", normalized_uri, dest_path)

  res = _run_gcloud(
      ["storage", "rsync", "-r"], normalized_uri, str(dest_path), timeout=timeout
  )
  if res is not None:
    if res.returncode == 0:
      return dest_path
    raise RuntimeError(
        f"Failed to sync GCS URI {gcs_uri} to {dest_path}: {res.stderr.strip()}"
    )

  import gcsfs

  fs = gcsfs.GCSFileSystem()
  clean_src = strip_gcs_prefix(normalized_uri).rstrip("/")
  if not fs.exists(clean_src):
    raise FileNotFoundError(f"GCS directory does not exist: {gcs_uri}")
  fs.get(f"{clean_src}/", str(dest_path), recursive=True)
  return dest_path


def upload_to_gcs(
    local_path: str | Path, gcs_dest_uri: str, timeout: int = 600
) -> None:
  """Uploads a local file or directory to GCS (`timeout` in seconds for gcloud)."""
  if not local_path:
    raise ValueError("local_path must be explicitly provided.")
  if not gcs_dest_uri:
    raise ValueError("gcs_dest_uri must be explicitly provided.")

  local_p = Path(local_path).expanduser()
  if not local_p.exists():
    raise FileNotFoundError(f"Local path {local_p} not found for GCS upload.")

  gcs_dest_clean = _require_gcs_uri(gcs_dest_uri).rstrip("/") + "/"
  if local_p.is_file():
    upload_file_to_gcs(
        local_p, f"{gcs_dest_clean}{local_p.name}", timeout=timeout
    )
    return

  logger.debug("Uploading %s to %s...", local_p, gcs_dest_clean)
  res = _run_gcloud(
      ["storage", "rsync", "-r"], str(local_p), gcs_dest_clean, timeout=timeout
  )
  if res is not None:
    if res.returncode == 0:
      return
    raise RuntimeError(
        f"Failed to upload {local_p} to {gcs_dest_clean}: {res.stderr.strip()}"
    )

  import gcsfs

  fs = gcsfs.GCSFileSystem()
  fs.put(
      f"{local_p.as_posix().rstrip('/')}/",
      strip_gcs_prefix(gcs_dest_clean),
      recursive=True,
  )


def upload_file_to_gcs(
    local_path: str | Path, gcs_uri: str, timeout: int = 120
) -> None:
  """Uploads a single local file to a GCS object URI (`timeout` in seconds for gcloud)."""
  if not local_path:
    raise ValueError("local_path must be explicitly provided.")
  if not gcs_uri:
    raise ValueError("gcs_uri must be explicitly provided.")

  local_p = Path(local_path).expanduser()
  if not local_p.is_file():
    raise FileNotFoundError(f"Local file {local_p} not found for GCS upload.")

  normalized_uri = _require_gcs_uri(gcs_uri)
  res = _run_gcloud(
      ["storage", "cp"], str(local_p), normalized_uri, timeout=timeout
  )
  if res is not None:
    if res.returncode == 0:
      return
    raise RuntimeError(
        f"Failed to upload {local_p} to {normalized_uri}: {res.stderr.strip()}"
    )

  import gcsfs

  fs = gcsfs.GCSFileSystem()
  fs.put(str(local_p), strip_gcs_prefix(normalized_uri))
