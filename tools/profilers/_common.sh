#!/usr/bin/env bash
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

# Shared setup and cleanup helpers for tools/profilers/*.sh.

set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: $0 [path/to/config.yml]"
  exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_FILE="${1:-$REPO_ROOT/example-configs/camels-multimet-mean-embedding-forecast-lstm-config.yml}"

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Error: Config file not found: $CONFIG_FILE" >&2
  echo "Usage: $0 [path/to/config.yml]" >&2
  exit 1
fi

require_tools() {
  local packages="$1"
  shift
  for cmd in "$@"; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      echo "Error: Required tool '$cmd' is not installed." >&2
      echo "Install with: conda install --override-channels -c conda-forge $packages" >&2
      exit 1
    fi
  done
}

init_profile_dir() {
  local tool="$1"
  local tmp_base="${TMPDIR:-/tmp}"
  tmp_base="${tmp_base%/}"
  OUT_DIR="$(mktemp -d -- "${tmp_base}/openhydronet-${tool}.XXXXXX")"
  cleanup_on_fail() { rm -rf -- "${OUT_DIR:?}"; }
  trap cleanup_on_fail ERR
  trap 'cleanup_on_fail; exit 130' INT
  trap 'cleanup_on_fail; exit 143' TERM
}

finish_profile() {
  local label="$1"
  local out_file="$2"
  trap - ERR
  echo "$label written to: $out_file"
  if [[ "$(uname -s)" == "Darwin" ]] && command -v open >/dev/null 2>&1; then
    open "$out_file" >/dev/null 2>&1 || true
  elif [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$out_file" >/dev/null 2>&1 || true
  fi
}
