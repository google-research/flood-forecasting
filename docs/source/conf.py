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

"""Sphinx documentation configuration for OpenHydroNet."""

import datetime
import shutil
import sys
from pathlib import Path
from typing import Any

from sphinx.ext import apidoc
from sphinx.util import logging as sphinx_logging

_DOCS_SOURCE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DOCS_SOURCE_DIR.parent.parent

sys.path.insert(0, str(_DOCS_SOURCE_DIR))
sys.path.insert(0, str(_REPO_ROOT))

from openhydronet.__about__ import __version__ as release  # noqa: E402

LOGGER = sphinx_logging.getLogger(__name__)

# -- Project information -----------------------------------------------------
project = 'OpenHydroNet'
copyright = f'{datetime.datetime.now(tz=datetime.UTC).year}, Google Research'  # noqa: A001
author = 'Grey Nearing, adapted from work by Frederik Kratzert and others.'
version = release

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'nbsphinx',
]

templates_path: list[str] = []
exclude_patterns = ['**.ipynb_checkpoints', '_build']

# -- Options for HTML output -------------------------------------------------
html_theme = 'sphinx_rtd_theme'
html_static_path: list[str] = []

# -- Napoleon & autodoc options ----------------------------------------------
autodoc_default_options = {
    'ignore-module-all': True,
}
napoleon_numpy_docstring = True
napoleon_use_ivar = True
nbsphinx_execute = 'never'


def generate_api_docs(app: Any) -> None:  # noqa: ANN401
    """Regenerate Sphinx API stubs before building documentation."""
    del app
    api_dir = _DOCS_SOURCE_DIR / 'api'
    shutil.rmtree(api_dir, ignore_errors=True)
    apidoc.main(
        [
            '-f',
            '-e',
            '-o',
            str(api_dir),
            str(_REPO_ROOT / 'openhydronet'),
            str(_REPO_ROOT / 'openhydronet' / '*' / 'tests'),
            str(_REPO_ROOT / 'openhydronet' / '*' / '*' / 'tests'),
        ]
    )


def copy_notebooks(app: Any) -> None:  # noqa: ANN401
    """Copy tutorial notebooks into the Sphinx source tree before building."""
    del app
    src_path = _REPO_ROOT / 'tutorial' / 'OpenHydroNet_Tutorial.ipynb'
    dst_path = _DOCS_SOURCE_DIR / 'tutorial' / 'OpenHydroNet_Tutorial.ipynb'
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.exists():
        shutil.copyfile(src_path, dst_path)
    else:
        LOGGER.warning('Tutorial notebook not found at %s', src_path)


def setup(app: Any) -> None:  # noqa: ANN401
    """Register Sphinx build hooks."""
    app.connect('builder-inited', generate_api_docs)
    app.connect('builder-inited', copy_notebooks)
