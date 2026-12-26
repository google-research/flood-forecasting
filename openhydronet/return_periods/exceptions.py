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

"""Custom exception types for flood return period calculations."""


class ReturnPeriodError(Exception):
    """Base error for flood frequency and return-period calculations."""


class DistributionParameterError(ReturnPeriodError):
    """Invalid or degenerate parameters of a fitted flood distribution."""


class NotEnoughDataError(ReturnPeriodError):
    """Insufficient peak-flow observations to fit a distribution."""


class InvalidFlowValueError(ReturnPeriodError):
    """Invalid streamflow value (negative, NaN, or infinite discharge)."""


class DuplicateIndexError(ReturnPeriodError):
    """Peak-flow series contains duplicate index labels."""
