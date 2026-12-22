#!/usr/bin/env bash
# Copyright 2025 Google LLC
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

# shellcheck source=tools/profilers/_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

require_tools "gprof2dot graphviz" gprof2dot dot
init_profile_dir "cprofile"

PSTATS_FILE="$OUT_DIR/profile.pstats"
PNG_FILE="$OUT_DIR/profile.png"

python3 -m cProfile -o "$PSTATS_FILE" "$REPO_ROOT/openhydronet/model/run.py" \
  train --config-file="$CONFIG_FILE"
gprof2dot -f pstats "$PSTATS_FILE" | dot -Tpng -o "$PNG_FILE"
rm -f -- "$PSTATS_FILE"

finish_profile "Profile graph" "$PNG_FILE"
