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

"""Non-destructive cache and staging cleanup context manager."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import contextlib
import logging
from pathlib import Path
import shutil
import tempfile

from openhydronet.multimet.utils.gcs import is_gcs_path

logger = logging.getLogger(__name__)


def _snapshot_target(
    raw_path: str | Path | None, dangerous_roots: frozenset[Path]
) -> tuple[Path, frozenset[str] | None] | None:
  """Returns `(path, preexisting_entries_or_None)` or None if unsafe/file."""
  if not raw_path or is_gcs_path(raw_path):
    return None
  path = Path(raw_path).expanduser()
  if path.is_symlink():
    logger.debug("Skipping cleanup snapshot for symlinked path: %s", path)
    return None
  try:
    if path.resolve() in dangerous_roots:
      logger.warning("Refusing automatic cleanup on root/shared path: %s", path)
      return None
    if not path.exists():
      return (path, None)
    if path.is_dir():
      return (path, frozenset(e.name for e in path.iterdir()))
  except OSError:
    return None
  return None


def _remove_entry(entry: Path) -> None:
  """Deletes a file, symlink, or directory without masking prior exceptions."""
  try:
    if entry.is_symlink() or entry.is_file():
      entry.unlink(missing_ok=True)
    elif entry.is_dir():
      shutil.rmtree(entry)
  except OSError as err:
    logger.warning("Could not clean up temporary path %s: %s", entry, err)


@contextlib.contextmanager
def cleanup_created_paths(
    targets: Iterable[str | Path | None],
    *,
    protected_paths: Iterable[str | Path | None] = (),
) -> Iterator[None]:
  """Snapshots local targets on entry and deletes only newly created entries."""
  dangerous: set[Path] = set()
  for root in (Path("/"), Path.home(), Path(tempfile.gettempdir()), Path.cwd()):
    with contextlib.suppress(OSError):
      dangerous.add(root.resolve())
  snapshots = [
      snap
      for raw in targets
      if (snap := _snapshot_target(raw, frozenset(dangerous))) is not None
  ]
  try:
    protected = tuple(
        Path(p).expanduser().resolve()
        for p in protected_paths
        if p and not is_gcs_path(p)
    )
  except OSError as err:
    logger.warning("Disabling cleanup; could not resolve protected path: %s", err)
    snapshots, protected = [], ()

  def _is_protected(candidate: Path) -> bool:
    try:
      resolved = candidate.resolve()
    except OSError:
      return True
    return any(p.is_relative_to(resolved) for p in protected)

  try:
    yield
  finally:
    for target, preexisting in snapshots:
      if not (target.exists() or target.is_symlink()):
        continue
      if preexisting is None:
        if not _is_protected(target):
          _remove_entry(target)
        continue
      if target.is_symlink() or not target.is_dir():
        continue
      try:
        if target.resolve() in protected:
          continue
        entries = list(target.iterdir())
      except OSError as err:
        logger.warning("Could not inspect %s during cleanup: %s", target, err)
        continue
      for entry in entries:
        if entry.name not in preexisting and not _is_protected(entry):
          _remove_entry(entry)
