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

require_tools "scalene" scalene
init_profile_dir "scalene"

HTML_FILE="$OUT_DIR/scalene_output.html"

echo "Profiling with Scalene (generating the report after training finishes may take a moment)..."
scalene --profile-all --stacks --html --no-browser --outfile "$HTML_FILE" \
  "$REPO_ROOT/openhydronet/model/run.py" --- train --config-file="$CONFIG_FILE"

finish_profile "Scalene profile" "$HTML_FILE"
