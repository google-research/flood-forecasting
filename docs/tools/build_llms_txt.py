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

"""Generate and verify ``llms.txt`` and ``llms-full.txt`` for OpenHydroNet.

Uses only the Python 3.12 standard library so it can run cleanly in lightweight
CI environments without extra dependencies.
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

GITHUB_BLOB_BASE = (
    'https://github.com/google-research/flood-forecasting/blob/main'
)
_MAX_DIFF_LINES = 80
_HEADER_SCAN_LINES = 25

_CORE_DOCS: tuple[tuple[str, str], ...] = (
    (
        'README.md',
        'Project overview, installation, quickstart, and architecture summary.',
    ),
    (
        'AGENTS.md',
        (
            'Repository layout, 14 CLI scripts, scientific invariants, and '
            'dev commands for AI coding agents.'
        ),
    ),
    (
        'CHANGELOG.md',
        'Release history and v2 migration notes.',
    ),
    (
        'TUTORIAL.md',
        (
            'End-to-end walkthrough for training and evaluating flood '
            'forecasting models.'
        ),
    ),
    (
        'NOTICE',
        'Third-party dataset licenses, attributions, and usage terms.',
    ),
)

_USAGE_DESCRIPTIONS: dict[str, str] = {
    'benchmarks.rst': (
        'Canonical benchmark suite for verifying parity against Caravan, '
        'HydroATLAS, and USGS Bulletin 17C.'
    ),
    'catchment_delineation.rst': (
        'Delineating watershed polygons and drainage areas from 90 m D8 '
        'flow-direction grids.'
    ),
    'config.rst': (
        'Complete reference of YAML configuration arguments for training and '
        'evaluation.'
    ),
    'frontend.rst': (
        'Repo-only local web platform for weather viewing, MaaS comparison, '
        'delineation, fine-tuning, and forecasting.'
    ),
    'gridded_archives.rst': (
        'Building and extending daily NOAA CPC and NASA GPM IMERG V07 gridded '
        'Zarr archives.'
    ),
    'maas.rst': (
        'Fetching and aligning river discharge forecasts from FloodHub, '
        'GloFAS, and GEOGLOWS.'
    ),
    'models.rst': (
        'Overview of forecasting model architectures in the OpenHydroNet '
        'model zoo.'
    ),
    'multimet_extractor.rst': (
        'Extracting basin-averaged daily meteorological forcings into '
        'Caravan-MultiMet Zarr stores.'
    ),
    'quickstart.rst': ('Installation and first-run guide for OpenHydroNet.'),
    'return_periods.rst': (
        'USGS Bulletin 17C return-period quantiles and causal flood-event '
        'forecast evaluation.'
    ),
    'static_extractor.rst': (
        'Computing 216 Caravan static catchment attributes from HydroATLAS '
        'and ERA5-Land.'
    ),
}

_CONFIG_DESCRIPTIONS: dict[str, str] = {
    'camels-multimet-handoff-forecast-lstm-config.yml': (
        'CAMELS-US MultiMet configuration using HandoffForecastLSTM.'
    ),
    'camels-multimet-mean-embedding-forecast-lstm-assimilation-config.yml': (
        'CAMELS-US MultiMet MeanEmbeddingForecastLSTM with streamflow data '
        'assimilation.'
    ),
    'camels-multimet-mean-embedding-forecast-lstm-config.yml': (
        'CAMELS-US MultiMet configuration using MeanEmbeddingForecastLSTM.'
    ),
    'finetune-input-config.yml': (
        'Example configuration for fine-tuning a pretrained model on custom '
        'inputs.'
    ),
    'finetune-target-config.yml': (
        'Example configuration for fine-tuning a pretrained model on custom '
        'targets.'
    ),
    'floodhub-settings-config.yml': (
        'Reference configuration matching former FloodHub multi-source '
        'training settings.'
    ),
    'handoff-forecast-lstm-config.yml': (
        'Minimal configuration for HandoffForecastLSTM.'
    ),
    'template_hot_start_config.yml': (
        'Template configuration for incremental Hot-Start forecasting from '
        'saved LSTM states.'
    ),
}

_REPO_ONLY_DOCS: tuple[tuple[str, str], ...] = (
    (
        'frontend/README.md',
        (
            'Local interactive web UI (python -m frontend.server) '
            'architecture, tabs, and environment variables.'
        ),
    ),
    (
        'benchmarks/README.md',
        (
            'Repo-only benchmark harnesses (python -m benchmarks.<module>) '
            'and evaluation methodology.'
        ),
    ),
)

_APACHE_HASH_RE = re.compile(
    r'\A(?:# Copyright [^\n]*\n)(?:#[^\n]*\n)*?'
    r'# limitations under the License\.\n+',
)
_APACHE_RST_RE = re.compile(
    r'\A(?:\.\. Copyright [^\n]*\n)(?:[ \t]*\.\.[^\n]*\n|[ \t]*\n)*?'
    r'[ \t]*limitations under the License\.\n+',
)
_RST_UNDERLINE_RE = re.compile(r'^[=\-~^"+`*#:_]{3,}$')


def _github_url(rel_path: str) -> str:
    """Return a GitHub blob URL for a repository-relative POSIX path."""
    return f'{GITHUB_BLOB_BASE}/{rel_path}'


def _read_text_lf(path: Path) -> str:
    """Read UTF-8 text from ``path`` with normalized LF line endings."""
    return path.read_text(encoding='utf-8').replace('\r\n', '\n')


def _strip_apache_header(text: str) -> str:
    """Strip leading Apache-2.0 license comment blocks if present."""
    cleaned = _APACHE_HASH_RE.sub('', text)
    return _APACHE_RST_RE.sub('', cleaned)


def _extract_rst_title(path: Path) -> str:
    """Extract the first section title from an RST document as a fallback."""
    lines = _read_text_lf(path).splitlines()
    for idx, line in enumerate(lines[:_HEADER_SCAN_LINES]):
        stripped = line.strip()
        if (
            stripped
            and not _RST_UNDERLINE_RE.match(stripped)
            and idx + 1 < len(lines)
            and _RST_UNDERLINE_RE.match(lines[idx + 1].strip())
        ):
            return stripped.replace('``', '`')
    return path.stem.replace('_', ' ').title()


def _format_link(rel_path: str, label: str, description: str) -> str:
    """Format a single llmstxt.org Markdown bullet link."""
    return f'- [{label}]({_github_url(rel_path)}): {description}'


def _require_file(repo_root: Path, rel_path: str) -> Path:
    """Return ``repo_root / rel_path``, raising if the file does not exist."""
    path = repo_root / rel_path
    if not path.is_file():
        raise FileNotFoundError(f'Required documentation file missing: {path}')
    return path


def build_llms_txt(repo_root: Path) -> str:
    """Build the concise ``llms.txt`` index following llmstxt.org."""
    lines: list[str] = [
        '# OpenHydroNet',
        '',
        (
            '> Open-source deep learning flood forecasting models, '
            'meteorological forcing extractors, catchment delineation, '
            'static catchment attributes, USGS Bulletin 17C return-period '
            'analytics, and Models-as-a-Service forecast tools '
            '(Python >= 3.12, Apache-2.0).'
        ),
        '',
        '## Core Documentation',
        '',
    ]

    for rel_path, desc in _CORE_DOCS:
        _require_file(repo_root, rel_path)
        lines.append(_format_link(rel_path, rel_path, desc))

    lines.extend(['', '## Usage Guides', ''])
    usage_dir = repo_root / 'docs' / 'source' / 'usage'
    for rst_path in sorted(usage_dir.glob('*.rst')):
        rel_path = rst_path.relative_to(repo_root).as_posix()
        desc = _USAGE_DESCRIPTIONS.get(
            rst_path.name,
            f'Usage guide: {_extract_rst_title(rst_path)}.',
        )
        lines.append(_format_link(rel_path, rst_path.name, desc))

    lines.extend(['', '## Example Configurations', ''])
    config_dir = repo_root / 'example-configs'
    for cfg_path in sorted(config_dir.glob('*.yml')):
        rel_path = cfg_path.relative_to(repo_root).as_posix()
        desc = _CONFIG_DESCRIPTIONS.get(
            cfg_path.name,
            f'Example OpenHydroNet YAML configuration ({cfg_path.name}).',
        )
        lines.append(_format_link(rel_path, cfg_path.name, desc))

    lines.extend(['', '## Repository-Only Tools', ''])
    for rel_path, desc in _REPO_ONLY_DOCS:
        _require_file(repo_root, rel_path)
        lines.append(_format_link(rel_path, rel_path, desc))

    return '\n'.join(lines).rstrip() + '\n'


def _format_pyproject_summary(repo_root: Path) -> str:
    """Render ``[project.scripts]`` and ``[project.optional-dependencies]``."""
    pyproject_path = _require_file(repo_root, 'pyproject.toml')
    data = tomllib.loads(_read_text_lf(pyproject_path))
    project = data.get('project', {})
    scripts: dict[str, str] = project.get('scripts', {})
    opt_deps: dict[str, list[str]] = project.get('optional-dependencies', {})

    lines: list[str] = [
        '## Package Metadata (`pyproject.toml`)',
        '',
        '### Console Scripts (`[project.scripts]`)',
        '',
    ]
    for name, target in scripts.items():
        lines.append(f'- `{name}` = `{target}`')

    lines.extend(
        [
            '',
            '### Optional Dependencies (`[project.optional-dependencies]`)',
            '',
        ]
    )
    for extra, deps in opt_deps.items():
        joined = ', '.join(f'`{dep}`' for dep in deps)
        lines.append(f'- `{extra}`: {joined}')

    return '\n'.join(lines)


def _format_section(rel_path: str, content: str) -> str:
    """Wrap a source document in a deterministic section block."""
    cleaned = _strip_apache_header(content).strip()
    return f'---\n\n<!-- Source: {rel_path} -->\n\n{cleaned}'


def build_llms_full_txt(repo_root: Path) -> str:
    """Build the self-contained ``llms-full.txt`` reference document."""
    sections: list[str] = [
        '# OpenHydroNet — Complete Reference',
        '',
        (
            '> Auto-generated by `docs/tools/build_llms_txt.py`. '
            'Do not edit by hand.'
        ),
    ]

    for rel_path in ('README.md', 'AGENTS.md', 'CHANGELOG.md'):
        path = _require_file(repo_root, rel_path)
        sections.append(_format_section(rel_path, _read_text_lf(path)))

    sections.append(f'---\n\n{_format_pyproject_summary(repo_root)}')

    usage_dir = repo_root / 'docs' / 'source' / 'usage'
    for rst_path in sorted(usage_dir.glob('*.rst')):
        rel_path = rst_path.relative_to(repo_root).as_posix()
        sections.append(_format_section(rel_path, _read_text_lf(rst_path)))

    for rel_path in ('frontend/README.md', 'benchmarks/README.md'):
        path = _require_file(repo_root, rel_path)
        sections.append(_format_section(rel_path, _read_text_lf(path)))

    return '\n\n'.join(sections).rstrip() + '\n'


def _check_file(target: Path, expected: str) -> list[str]:
    """Return error/diff lines if ``target`` is missing or differs."""
    if not target.is_file():
        return [f'MISSING: {target}']
    actual = _read_text_lf(target)
    if actual == expected:
        return []
    diff_lines = list(
        difflib.unified_diff(
            actual.splitlines(),
            expected.splitlines(),
            fromfile=f'a/{target.name}',
            tofile=f'b/{target.name}',
            lineterm='',
        )
    )
    header = (
        f'STALE: {target} ({len(diff_lines)} diff lines; '
        'run `python docs/tools/build_llms_txt.py`)'
    )
    if len(diff_lines) > _MAX_DIFF_LINES:
        truncated = diff_lines[:_MAX_DIFF_LINES]
        truncated.append(
            f'... ({len(diff_lines) - _MAX_DIFF_LINES} more diff lines omitted)'
        )
        return [header, *truncated]
    return [header, *diff_lines]


def _write_lf(target: Path, content: str) -> None:
    """Write ``content`` to ``target`` using UTF-8 and LF line endings."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(content)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description='Generate or verify llms.txt and llms-full.txt.',
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help='Verify llms.txt and llms-full.txt are present and up to date.',
    )
    parser.add_argument(
        '--repo-root',
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help='Path to the OpenHydroNet repository root.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Directory to write/check output files (defaults to repo root).',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on success or 1 on check failure."""
    args = build_arg_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    output_dir = (
        args.output_dir.resolve() if args.output_dir is not None else repo_root
    )

    outputs: tuple[tuple[Path, str], ...] = (
        (output_dir / 'llms.txt', build_llms_txt(repo_root)),
        (output_dir / 'llms-full.txt', build_llms_full_txt(repo_root)),
    )

    if args.check:
        errors: list[str] = []
        for target, expected in outputs:
            errors.extend(_check_file(target, expected))
        if errors:
            sys.stderr.write('\n'.join(errors) + '\n')
            return 1
        sys.stdout.write('llms.txt and llms-full.txt are up to date.\n')
        return 0

    for target, content in outputs:
        _write_lf(target, content)
        sys.stdout.write(f'Wrote {target}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
