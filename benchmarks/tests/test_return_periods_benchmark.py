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

"""Unit tests for ``benchmarks.return_periods``."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
import psutil
import pytest
import xarray as xr
from scipy import stats

from benchmarks import return_periods as rp_bench
from benchmarks.tests.conftest import symlink_or_skip, write_zarr_v2
from openhydronet.return_periods import (
    generalized_expected_moments_algorithm as gema_mod,
)
from openhydronet.return_periods.theoretical_distribution_utilities import (
    adjust_skew,
    sample_moments,
)

pytestmark = pytest.mark.unit

_THREE_BASINS = 3
_TWO_VALID = 2
_UNIT_DIFF_TOL = 1e-3
_RETURN_PERIOD_AEP = 1.0 / np.asarray(
    (2, 5, 10, 25, 50, 100, 200, 500), dtype=np.float64
)


def _make_plot_row(
    *,
    basin_id: str = 'b1',
    zero_error: bool = False,
    klow_17b_cfs: int = 1,
) -> dict[str, object]:
    """Create a minimal master CSV row for benchmark plotting tests."""
    row: dict[str, object] = {
        'basin_id': basin_id,
        'fortran_status': 'OK',
        'klow_py_cfs': 1,
        'klow_py_mm': 1,
        'nlow_censored_fortran_cfs': 1,
        'nlow_censored_fortran_mm': 1,
        'klow_r_17c_cfs': 1,
        'klow_r_17c_mm': 1,
        'klow_r_verb_cfs': 1,
        'klow_r_2016_cfs': 1,
        'klow_r_2013_cfs': 1,
        'klow_r_nb_cfs': 1,
        'klow_17b_cfs': klow_17b_cfs,
    }
    for rp_int in (2, 5, 10, 25, 50, 100, 200, 500):
        base = float(rp_int * 10)
        row[f'q{rp_int}_py_cfs'] = base
        row[f'q{rp_int}_fortran_cfs'] = base
        row[f'q{rp_int}_fortran_mm_in_cfs'] = base
        row[f'q{rp_int}_simple_lp3'] = base if zero_error else base * 1.05
        row[f'q{rp_int}_mgbt_0step'] = base if zero_error else base * 1.02
        row[f'q{rp_int}_mgbt_1step'] = base if zero_error else base * 1.01
        row[f'q{rp_int}_mgbt_2step'] = base if zero_error else base * 1.005
    return row


def _create_fake_usgs_repos(root: Path) -> tuple[Path, Path, Path]:
    """Create empty placeholder files matching peakfqr and CRAN MGBT layouts."""
    peakfqr_repo = root / 'peakfqr'
    (peakfqr_repo / 'src').mkdir(parents=True)
    (peakfqr_repo / 'R').mkdir(parents=True)
    peakfq_so = peakfqr_repo / 'src' / 'peakfq.so'
    peakfq_so.write_bytes(b'fake')
    for fname in ('main.R', 'fortranWrappers.R'):
        (peakfqr_repo / 'R' / fname).write_text('# stub\n', encoding='utf-8')

    mgbt_repo = root / 'mgbt'
    (mgbt_repo / 'R').mkdir(parents=True)
    for fname in rp_bench._MGBT_R_FILES:  # noqa: SLF001
        (mgbt_repo / 'R' / fname).write_text('# stub\n', encoding='utf-8')
    return peakfqr_repo, peakfq_so, mgbt_repo


def _install_fake_r_popen(
    monkeypatch: pytest.MonkeyPatch, py_code: str
) -> None:
    """Redirect ``fake-R`` worker invocations to a real Python child process."""
    real_which = rp_bench.shutil.which
    real_popen = subprocess.Popen

    def _fake_which(
        name: str | os.PathLike[str],
        mode: int = os.F_OK | os.X_OK,
        path: str | None = None,
    ) -> str | None:
        if name == 'fake-R':
            return sys.executable
        return real_which(name, mode=mode, path=path)

    def _fake_popen(
        cmd: list[str],
        *,
        stdout: int | IO[Any] | None = None,
        stderr: int | IO[Any] | None = None,
        start_new_session: bool = False,
    ) -> subprocess.Popen[bytes]:
        if cmd and cmd[0] == sys.executable and '--args' in cmd:
            worker_args = cmd[cmd.index('--args') + 1 :]
            cmd = [sys.executable, '-c', py_code, *worker_args]
        return real_popen(
            cmd,
            stdout=stdout,
            stderr=stderr,
            start_new_session=start_new_session,
        )

    monkeypatch.setattr(rp_bench.shutil, 'which', _fake_which)
    monkeypatch.setattr(rp_bench.subprocess, 'Popen', _fake_popen)


@pytest.fixture(scope='module')
def synthetic_caravan_zarr_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Create a synthetic Caravan Zarr v2 directory with streamflow/attrs."""
    caravan_dir = tmp_path_factory.mktemp('caravan_zarr')

    basins = ['camels_01', 'camels_02', 'camels_short']
    dates = pd.date_range('1990-10-01', '2005-09-30', freq='1D')
    rng = np.random.default_rng(42)

    sf_data = np.full((len(basins), len(dates)), 1.0, dtype=np.float32)
    for wy_idx in range(15):
        peak_day = wy_idx * 365 + 150
        if peak_day < len(dates):
            sf_data[0, peak_day] = float(
                10.0
                ** stats.pearson3.rvs(
                    skew=0.2, loc=1.2, scale=0.25, random_state=rng
                )
            )
            sf_data[1, peak_day] = float(
                10.0
                ** stats.pearson3.rvs(
                    skew=-0.3, loc=1.5, scale=0.2, random_state=rng
                )
            )
    sf_data[0, 150] = 0.05
    sf_data[1, 10] = -2.5  # Negative streamflow value should be counted/logged.
    sf_data[2, 365 * 5 :] = np.nan

    ds_sf = xr.Dataset(
        data_vars={'streamflow': (('basin', 'date'), sf_data)},
        coords={'basin': basins, 'date': dates},
    )
    write_zarr_v2(ds_sf, caravan_dir / 'streamflow.zarr')

    ds_attr = xr.Dataset(
        data_vars={
            'area': (
                ('basin',),
                np.array([250.0, 1200.0, 500.0], dtype=np.float32),
            )
        },
        coords={'basin': basins},
    )
    write_zarr_v2(ds_attr, caravan_dir / 'attributes.zarr')
    return caravan_dir


def test_main_requires_explicit_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify main() exits with code 2 when required paths are missing."""
    with pytest.raises(SystemExit) as exc_info:
        rp_bench.main([])
    assert exc_info.value.code == 2
    assert '--caravan-dir is required' in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        rp_bench.main(['--caravan-dir', str(tmp_path / 'caravan')])
    assert exc_info.value.code == 2
    assert '--output-dir is required' in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        rp_bench.main(
            [
                '--mode',
                'external-usgs',
                '--caravan-dir',
                str(tmp_path / 'caravan'),
                '--output-dir',
                str(tmp_path / 'out'),
            ]
        )
    assert exc_info.value.code == 2
    assert '--peakfqr-repo is required' in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        rp_bench.main(
            [
                '--mode',
                'external-usgs',
                '--caravan-dir',
                str(tmp_path / 'caravan'),
                '--output-dir',
                str(tmp_path / 'out'),
                '--peakfqr-repo',
                str(tmp_path / 'peakfqr'),
            ]
        )
    assert exc_info.value.code == 2
    assert '--mgbt-repo is required' in capsys.readouterr().err


@pytest.mark.parametrize(
    'bad_argv',
    [
        ['--workers', '0'],
        ['--workers', '-1'],
        ['--workers', '257'],
        ['--basin-timeout-sec', '0'],
        ['--basin-timeout-sec', 'nan'],
        ['--max-basins', '0'],
        ['--rscript-bin', '/usr/bin/Rscript'],
    ],
)
def test_cli_rejects_invalid_and_removed_flags(bad_argv: list[str]) -> None:
    """Verify CLI rejects invalid numeric bounds and removed --rscript-bin."""
    with pytest.raises(SystemExit) as exc_info:
        rp_bench.parse_args(bad_argv)
    assert exc_info.value.code == 2


def test_return_periods_live_mode_end_to_end(
    synthetic_caravan_zarr_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify --mode live runs pure-Python checks and reports negatives."""
    out_dir = tmp_path / 'rp_live_out'
    with caplog.at_level(logging.WARNING, logger='benchmarks.return_periods'):
        rc = rp_bench.main(
            [
                '--mode',
                'live',
                '--caravan-dir',
                str(synthetic_caravan_zarr_dir),
                '--output-dir',
                str(out_dir),
            ]
        )
    assert rc == 0
    csv_path = out_dir / 'return_periods_live_benchmark.csv'
    assert csv_path.exists()

    df = pd.read_csv(csv_path)
    assert len(df) == _THREE_BASINS
    valid_df = df[df['valid_10yr']]
    assert len(valid_df) == _TWO_VALID
    assert set(valid_df['basin_id']) == {'camels_01', 'camels_02'}
    assert (~valid_df['fit_failed']).all()
    assert (valid_df['klow_exact_match']).all()
    assert (valid_df['q100_unit_rel_diff_pct'] < _UNIT_DIFF_TOL).all()

    neg_row = df[df['basin_id'] == 'camels_02'].iloc[0]
    assert int(neg_row['n_negative']) == 1
    assert 'excluded 1 negative streamflow value' in caplog.text

    captured = capsys.readouterr().out
    assert (
        'MGBT klow unit-invariance match: '
        'conditional=100.0000%, unconditional=100.0000%'
    ) in captured
    assert (
        'Q100 unit-invariance rel diff (%) [P50, P75, P90, P95, P99, Max]'
        in captured
    )


def test_peaks_npz_csr_roundtrip_strict_no_pickle(tmp_path: Path) -> None:
    """H3: Ragged peaks NPZ must round-trip strictly with allow_pickle=False."""
    npz_path = tmp_path / 'ragged_peaks.npz'
    mm_list = [
        np.array([1.2, 2.5, 3.8, 4.1], dtype=np.float64),
        np.array([0.0, 5.0, 12.3, 18.7, 25.0, 31.4], dtype=np.float64),
        np.array([10.0, 20.0], dtype=np.float64),
    ]
    cfs_list = [arr * 100.0 for arr in mm_list]
    rp_bench.save_peaks_npz(
        npz_path,
        basin_ids=['camels_01', 'hysets_0202', 'lamah_3'],
        subdatasets=['camels', 'hysets', 'lamah'],
        areas_km2=[100.0, 250.5, 42.0],
        peaks_mm_list=mm_list,
        peaks_cfs_list=cfs_list,
        n_negative_values=[0, 2, 0],
    )

    with np.load(npz_path, allow_pickle=False) as raw:
        for key in raw.files:
            assert raw[key].dtype != np.dtype(object)
        assert raw['basin_ids'].dtype.kind == 'U'
        assert raw['subdatasets'].dtype.kind == 'U'
        assert raw['peaks_mm_offsets'].dtype == np.int64
        assert raw['peaks_mm_values'].dtype == np.float64

    loaded = rp_bench.load_peaks_npz(npz_path)
    assert list(loaded['basin_ids']) == ['camels_01', 'hysets_0202', 'lamah_3']
    assert list(loaded['subdatasets']) == ['camels', 'hysets', 'lamah']
    np.testing.assert_allclose(loaded['areas_km2'], [100.0, 250.5, 42.0])
    np.testing.assert_array_equal(loaded['n_negative_values'], [0, 2, 0])
    assert len(loaded['peaks_mm']) == _THREE_BASINS
    for expected_mm, actual_mm in zip(mm_list, loaded['peaks_mm'], strict=True):
        np.testing.assert_allclose(actual_mm, expected_mm)
    for expected_cfs, actual_cfs in zip(
        cfs_list, loaded['peaks_cfs'], strict=True
    ):
        np.testing.assert_allclose(actual_cfs, expected_cfs)


def test_b3_i7_csr_and_npz_validation_rejects_corrupt_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CSR bounds/dtypes, payload alignment, and NPZ size cap."""
    vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    bad_csr_cases: list[tuple[np.ndarray, np.ndarray]] = [
        (vals, np.array([-1, 4], dtype=np.int64)),
        (vals, np.array([0, -1, 4], dtype=np.int64)),
        (vals, np.array([0, 3, 2, 4], dtype=np.int64)),
        (vals, np.array([0, 2, 10], dtype=np.int64)),
        (vals, np.array([0, 10], dtype=np.uint64)),
        (vals, np.array([1, 4], dtype=np.int64)),
        (vals, np.array([0.0, 4.0], dtype=np.float64)),
        (vals, np.array([False, True], dtype=np.bool_)),
        (np.zeros((2, 2), dtype=np.float64), np.array([0, 4], dtype=np.int64)),
        (
            np.array([1 + 2j, 3 + 4j], dtype=np.complex128),
            np.array([0, 2], dtype=np.int64),
        ),
    ]
    for v_arr, o_arr in bad_csr_cases:
        with pytest.raises(ValueError, match='CSR'):
            rp_bench._unpack_ragged_csr(v_arr, o_arr)  # noqa: SLF001

    with pytest.raises(ValueError, match='Mismatched peaks payload lengths'):
        rp_bench.save_peaks_npz(
            tmp_path / 'bad_len.npz',
            basin_ids=['b1', 'b2'],
            subdatasets=['camels'],
            areas_km2=[100.0, 200.0],
            peaks_mm_list=[np.array([1.0]), np.array([2.0])],
            peaks_cfs_list=[np.array([10.0]), np.array([20.0])],
        )

    with pytest.raises(ValueError, match='Peak shape mismatch'):
        rp_bench.save_peaks_npz(
            tmp_path / 'bad_pair.npz',
            basin_ids=['b1'],
            subdatasets=['camels'],
            areas_km2=[100.0],
            peaks_mm_list=[np.array([1.0, 2.0])],
            peaks_cfs_list=[np.array([10.0])],
        )

    missing_key_npz = tmp_path / 'missing_keys.npz'
    np.savez_compressed(missing_key_npz, basin_ids=np.array(['b1']))
    with pytest.raises(ValueError, match='missing keys'):
        rp_bench.load_peaks_npz(missing_key_npz)

    good_npz = tmp_path / 'cap_test.npz'
    rp_bench.save_peaks_npz(
        good_npz,
        basin_ids=['b1'],
        subdatasets=['camels'],
        areas_km2=[100.0],
        peaks_mm_list=[np.array([1.0, 2.0, 3.0])],
        peaks_cfs_list=[np.array([10.0, 20.0, 30.0])],
    )
    assert rp_bench._MAX_NPZ_BYTES == 2 * 1024 * 1024 * 1024  # noqa: SLF001
    monkeypatch.setattr(rp_bench, '_MAX_NPZ_BYTES', 10)
    with pytest.raises(ValueError, match='size limit'):
        rp_bench.load_peaks_npz(good_npz)


def test_assemble_master_csv_guards_few_positive_peaks_for_gb17b(
    tmp_path: Path,
) -> None:
    """Guard len(pos_cfs) < 10 before calling GrubbsBeckTester."""
    npz_path = tmp_path / 'few_pos.npz'
    # 12 total years, 5 zeros -> only 7 positive values (< 10 for B17B).
    peaks_mm = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 18.0, 25.0],
        dtype=np.float64,
    )
    area = 100.0
    peaks_cfs = peaks_mm * area * rp_bench.MM_DAY_KM2_TO_CFS
    rp_bench.save_peaks_npz(
        npz_path,
        basin_ids=['dry_01'],
        subdatasets=['camels'],
        areas_km2=[area],
        peaks_mm_list=[peaks_mm],
        peaks_cfs_list=[peaks_cfs],
        n_negative_values=[3],
    )

    df = rp_bench.assemble_master_csv(
        peaks_npz_path=npz_path,
        fortran_rows={},
        fortran_crashes={},
        r_rows={},
        r_crashes={},
        output_dir=tmp_path,
        total_basins=1,
    )
    assert len(df) == 1
    assert np.isnan(df.loc[0, 'klow_17b_cfs'])
    assert int(df.loc[0, 'n_negative']) == 3


def test_b7_grubbs_beck_accepts_sub_unit_cfs_peaks() -> None:
    """B7: Peaks < 1.0 cfs (negative log10) must not fail double-log check."""
    area = 25.0
    cfs = np.array(
        [0.2, 0.5, 1.5, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0],
        dtype=np.float64,
    )
    mm = cfs / (area * rp_bench.MM_DAY_KM2_TO_CFS)
    data = {
        'basin_ids': np.array(['tiny_01']),
        'subdatasets': np.array(['camels']),
        'areas_km2': np.array([area]),
        'n_negative_values': np.array([0]),
        'peaks_cfs': [cfs],
        'peaks_mm': [mm],
    }
    rec = rp_bench._fit_python_basin_record(data, 0, _RETURN_PERIOD_AEP)  # noqa: SLF001
    assert np.isfinite(rec['klow_17b_cfs'])
    assert int(rec['klow_17b_cfs']) >= 0
    assert np.isfinite(rec['q100_py_cfs'])
    assert rec['q100_py_cfs'] > 0.0


def test_b8_fortran_min_cols_and_na_token_parsing(tmp_path: Path) -> None:
    """B8: Verify 30-column Fortran schema guard and safe NA token parsing."""
    assert rp_bench._FORTRAN_MIN_COLS == 30  # noqa: SLF001

    out_file = tmp_path / 'out_0.tsv'
    truncated_row = '\t'.join(['1', 'b_short', *(['1.0'] * 23)])
    valid_row = '\t'.join(['2', 'b_ok', *(['1.0'] * 28)])
    out_file.write_text(f'{truncated_row}\n{valid_row}\n', encoding='utf-8')
    rows, crashes = rp_bench._collect_worker_outputs(  # noqa: SLF001
        [{'out': out_file, 'crash': tmp_path / 'crashes_0.tsv'}],
        rp_bench._FORTRAN_MIN_COLS,  # noqa: SLF001
    )
    assert 'b_short' not in rows
    assert 'b_ok' in rows
    assert crashes == {}

    assert np.isnan(rp_bench._parse_num('NA'))  # noqa: SLF001
    assert np.isnan(rp_bench._parse_num('NA', as_int=True))  # noqa: SLF001
    assert np.isnan(rp_bench._parse_num('NaN'))  # noqa: SLF001
    assert np.isnan(rp_bench._parse_num('-1', as_int=True, nonneg=True))  # noqa: SLF001

    fp = ['1', 'b_na'] + ['NA'] * 28
    fp[2] = '1'
    fp[5] = '2.5'
    fp[6] = '0.25'
    rp = ['1', 'b_na', '1', '1.0', 'NA', 'NA', '1', '1', '-1', 'NA']
    rec: dict[str, Any] = {}
    rp_bench._attach_external_columns(  # noqa: SLF001
        rec,
        bid='b_na',
        area=100.0,
        r_rows={'b_na': rp},
        r_crashes={},
        fortran_rows={'b_na': fp},
        fortran_crashes={},
    )
    assert rec['fortran_status'] == 'OK'
    assert rec['r_status'] == 'OK'
    assert rec['nlow_fortran_cfs'] == 1
    assert rec['sigma_fortran_cfs'] == pytest.approx(0.5)
    assert np.isnan(rec['skew_fortran_cfs'])
    assert np.isnan(rec['q100_fortran_cfs'])
    assert np.isnan(rec['klow_r_17c_mm'])
    assert np.isnan(rec['klow_r_2016_cfs'])
    assert np.isnan(rec['klow_r_nb_cfs'])


def test_b9_ema_single_step_zero_skew_and_negative_skew_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B9: Verify mu3==0 safety and exact iteration-1 parity with GEMAFitter."""
    area = 100.0
    sym_cfs = 10.0 ** np.linspace(1.0, 3.0, 12)
    assert sample_moments(np.log10(sym_cfs))[2] == pytest.approx(0.0, abs=1e-12)
    sym_data = {
        'basin_ids': np.array(['sym_01']),
        'subdatasets': np.array(['camels']),
        'areas_km2': np.array([area]),
        'n_negative_values': np.array([0]),
        'peaks_cfs': [sym_cfs],
        'peaks_mm': [sym_cfs / (area * rp_bench.MM_DAY_KM2_TO_CFS)],
    }
    sym_rec = rp_bench._fit_python_basin_record(  # noqa: SLF001
        sym_data, 0, _RETURN_PERIOD_AEP
    )
    for col in ('q100_mgbt_0step', 'q100_mgbt_1step', 'q100_mgbt_2step'):
        assert np.isfinite(sym_rec[col])
        assert sym_rec[col] > 0.0

    # Extreme negative-skew PILF series: verify clamped (-1.41) & unclamped
    # negative-skew iteration-1 parity with GEMAFitter.
    monkeypatch.setattr(gema_mod, '_CONVERGENCE_TOLERANCE', float('inf'))
    clamped_peaks = np.array([0.0, 10.0**2.0, *([10.0**3.0] * 15)])
    gema_clamped = gema_mod.GEMAFitter(data=clamped_peaks, log_transform=True)
    assert gema_clamped.num_pilfs == 1
    m0_m, m0_s, m0_g = sample_moments(
        gema_clamped.outlier_tester.in_population_sample
    )
    assert m0_g < -1.41
    m0_clamped = (m0_m, m0_s, adjust_skew(m0_g, bounds=(-1.41, 9.0)))
    step1_clamped = rp_bench._ema_single_step(gema_clamped, m0_clamped)  # noqa: SLF001
    assert step1_clamped is not None
    iter1_clamped, iters = gema_clamped._run_ema_loop(  # noqa: SLF001
        m0_clamped,
        pilf_threshold=gema_clamped._pilf_threshold,  # noqa: SLF001
    )
    assert iters == 1
    assert step1_clamped == pytest.approx(iter1_clamped, rel=1e-12, abs=1e-12)
    assert step1_clamped[2] == pytest.approx(-1.41)

    u = np.linspace(0.05, 1.0, 20)
    smooth_neg_peaks = np.concatenate(
        [[0.0], 10.0 ** (3.0 - (1.0 - u) ** 2.0 * 1.5)]
    )
    gema_neg = gema_mod.GEMAFitter(data=smooth_neg_peaks, log_transform=True)
    assert gema_neg.num_pilfs == 1
    nm_m, nm_s, nm_g = sample_moments(
        gema_neg.outlier_tester.in_population_sample
    )
    m0_neg = (nm_m, nm_s, adjust_skew(nm_g, bounds=(-1.41, 9.0)))
    step1_neg = rp_bench._ema_single_step(gema_neg, m0_neg)  # noqa: SLF001
    assert step1_neg is not None
    iter1_neg, _ = gema_neg._run_ema_loop(  # noqa: SLF001
        m0_neg,
        pilf_threshold=gema_neg._pilf_threshold,  # noqa: SLF001
    )
    assert step1_neg == pytest.approx(iter1_neg, rel=1e-12, abs=1e-12)
    assert -1.41 < step1_neg[2] < 0.0


def test_b10_dry_basin_fewer_than_five_positive_peaks_and_inf_duplicates(
    tmp_path: Path,
) -> None:
    """B10: Dry basins (<5 positive peaks), +-inf, and duplicates are safe."""
    dates = pd.date_range('1990-10-01', '2000-09-30', freq='1D')
    dry_vals = np.zeros(len(dates), dtype=np.float64)
    for wy_idx in range(4):
        dry_vals[wy_idx * 365 + 100] = float(5.0 + wy_idx * 3.0)

    ann_max, n_yrs, n_neg, has_val = rp_bench._compute_water_year_peaks(  # noqa: SLF001
        dry_vals,
        dates,
        min_valid_days_per_year=330,
        min_years=10,
        basin_id='dry_4pos',
    )
    assert ann_max is None
    assert n_yrs == 10
    assert n_neg == 0
    assert has_val is True

    zarr_dir = tmp_path / 'dry_caravan'
    zarr_dir.mkdir()
    write_zarr_v2(
        xr.Dataset(
            data_vars={
                'streamflow': (
                    ('basin', 'date'),
                    dry_vals[None, :].astype(np.float32),
                )
            },
            coords={'basin': ['dry_4pos'], 'date': dates},
        ),
        zarr_dir / 'streamflow.zarr',
    )
    write_zarr_v2(
        xr.Dataset(
            data_vars={
                'area': (('basin',), np.array([100.0], dtype=np.float32))
            },
            coords={'basin': ['dry_4pos']},
        ),
        zarr_dir / 'attributes.zarr',
    )
    live_df = rp_bench.run_live_python_benchmark(zarr_dir, tmp_path / 'dry_out')
    assert len(live_df) == 1
    assert live_df.loc[0, 'status'] == 'INSUFFICIENT_YEARS'
    assert not bool(live_df.loc[0, 'valid_10yr'])
    assert not bool(live_df.loc[0, 'fit_failed'])

    # Duplicate dates (keep='first') and +-inf (excluded, not negative).
    short_dates = pd.date_range('1990-10-01', '1995-09-30', freq='1D')
    dup_dates = pd.DatetimeIndex([*short_dates, short_dates[50]])
    dup_vals = np.ones(len(dup_dates), dtype=np.float64)
    for wy_idx in range(5):
        dup_vals[wy_idx * 365 + 100] = float(10.0 + wy_idx * 5.0)
    dup_vals[10] = float('inf')
    dup_vals[11] = float('-inf')
    dup_vals[12] = -3.0
    dup_vals[-1] = 9999.0  # Duplicate date must be ignored by keep='first'.

    peaks, n_dup_yrs, n_dup_neg, _ = rp_bench._compute_water_year_peaks(  # noqa: SLF001
        dup_vals,
        dup_dates,
        min_valid_days_per_year=330,
        min_years=5,
    )
    assert peaks is not None
    assert n_dup_yrs == 5
    assert n_dup_neg == 1
    assert float(np.max(peaks)) == pytest.approx(30.0)


def test_extract_caravan_peaks_zarr_and_netcdf_leading_zero(
    synthetic_caravan_zarr_dir: Path, tmp_path: Path
) -> None:
    """Verify Zarr extraction/caching and leading-zero CSV gauge IDs."""
    zarr_npz = tmp_path / 'zarr_peaks.npz'
    extracted = rp_bench.extract_caravan_peaks(
        synthetic_caravan_zarr_dir, zarr_npz
    )
    assert zarr_npz.is_file()
    assert list(extracted['basin_ids']) == ['camels_01', 'camels_02']
    cached = rp_bench.extract_caravan_peaks(
        synthetic_caravan_zarr_dir, zarr_npz
    )
    assert list(cached['basin_ids']) == ['camels_01', 'camels_02']

    nc_root = tmp_path / 'caravan_nc'
    attr_dir = nc_root / 'attributes' / 'camels'
    nc_dir = nc_root / 'timeseries' / 'netcdf' / 'camels'
    attr_dir.mkdir(parents=True)
    nc_dir.mkdir(parents=True)
    (attr_dir / 'attributes_other_camels.csv').write_text(
        'gauge_id,area\n01013500,321.5\n', encoding='utf-8'
    )
    dates = pd.date_range('1990-10-01', '2002-09-30', freq='1D')
    flow = np.ones(len(dates), dtype=np.float32)
    for wy_idx in range(12):
        flow[wy_idx * 365 + 120] = float(5.0 + wy_idx * 2.0)
    xr.Dataset(
        data_vars={'streamflow': (('date',), flow)},
        coords={'date': dates},
    ).to_netcdf(nc_dir / '01013500.nc')

    nc_data = rp_bench.extract_caravan_peaks(nc_root, tmp_path / 'nc_peaks.npz')
    assert list(nc_data['basin_ids']) == ['01013500']
    assert nc_data['areas_km2'][0] == pytest.approx(321.5)
    assert len(nc_data['peaks_mm'][0]) == 12


def test_b1_r_worker_scripts_prog_parsing_shards_and_stale_prog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: Verify atomic RUNNING markers, prog parser, shards, and fail-fast."""
    for script in (
        rp_bench._FORTRAN_WORKER_R_SCRIPT,  # noqa: SLF001
        rp_bench._R_MGBT_WORKER_R_SCRIPT,  # noqa: SLF001
    ):
        assert 'paste0(prog_file, ".tmp")' in script
        assert 'file.rename(tmp, prog_file)' in script
        assert 'write_prog(paste("RUNNING", idx, bid, sep = "\\t"))' in script

    worker = {'prog': tmp_path / 'prog.txt', 'total': 3}
    assert rp_bench._parse_worker_prog(worker) == ('', None, None, [])  # noqa: SLF001
    for corrupt in (
        '',
        'RUNNING',
        'RUNNING\tabc\tb1',
        'RUNNING\t0\tb1',
        'RUNNING\t9\tb1',
    ):
        worker['prog'].write_text(corrupt, encoding='utf-8')
        assert rp_bench._parse_worker_prog(worker) == ('', None, None, [])  # noqa: SLF001
    worker['prog'].write_text(
        'STAGE1\t2\tb2\t1\t2\t3\t4\t5\t6', encoding='utf-8'
    )
    state, idx, bid, parts = rp_bench._parse_worker_prog(worker)  # noqa: SLF001
    assert (state, idx, bid, len(parts)) == ('STAGE1', 2, 'b2', 9)

    for bad_id in ('bad\tid', 'bad\nid', 'bad\rid'):
        with pytest.raises(ValueError, match='forbidden TSV char'):
            rp_bench._write_worker_shards(  # noqa: SLF001
                tmp_path,
                {
                    'basin_ids': np.array([bad_id]),
                    'peaks_cfs': [np.array([1.0])],
                    'peaks_mm': [np.array([1.0])],
                },
                total_basins=1,
                num_workers=1,
            )

    stderr_log = tmp_path / 'stderr.log'
    missing_err = rp_bench._read_worker_stderr({'stderr_log': stderr_log}, 7)  # noqa: SLF001
    assert missing_err == 'EXIT_7'
    stderr_log.write_bytes(b'A' * 65536 + b'B' * 1024)
    capped = rp_bench._read_worker_stderr({'stderr_log': stderr_log}, 1)  # noqa: SLF001
    assert len(capped) == 65536
    assert 'B' not in capped

    # Stale DONE\t1\tb1 must not misattribute basin 2's pre-RUNNING crash
    # and must fail fast after 2 consecutive startup crashes.
    class _ExitedProc:
        def __init__(self, code: int) -> None:
            self._code = code

        def poll(self) -> int:
            return self._code

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return self._code

    prog_path = tmp_path / 'w_prog.txt'
    prog_tmp = Path(f'{prog_path}.tmp')
    prog_path.write_text('DONE\t1\tb1\n', encoding='utf-8')
    prog_tmp.write_text('stale', encoding='utf-8')
    crash_path = tmp_path / 'w_crash.tsv'
    w_state: dict[str, Any] = {
        'wid': 0,
        'cur': 2,
        'total': 3,
        'in': tmp_path / 'w_in.tsv',
        'out': tmp_path / 'w_out.tsv',
        'prog': prog_path,
        'crash': crash_path,
        'stderr_log': tmp_path / 'w_err.log',
        'proc': _ExitedProc(1),
        'last_idx': 1,
        'last_time': time.monotonic(),
        'startup_failures': 0,
    }
    cfg = rp_bench._RWorkerPoolConfig(  # noqa: SLF001
        'fortran',
        'R',
        '',
        (),
        rp_bench._FORTRAN_MIN_COLS,  # noqa: SLF001
        10.0,
    )

    def _fake_spawn(_cfg: object, _script: Path, w: dict[str, Any]) -> None:
        w['prog'].unlink(missing_ok=True)
        Path(f'{w["prog"]}.tmp').unlink(missing_ok=True)
        w['proc'] = _ExitedProc(1)

    monkeypatch.setattr(rp_bench, '_spawn_r_subprocess', _fake_spawn)
    assert rp_bench._advance_r_worker(w_state, cfg, tmp_path / 's.R') is True  # noqa: SLF001
    assert w_state['cur'] == 2
    assert w_state['startup_failures'] == 1
    assert not crash_path.exists()
    assert not prog_path.exists()
    assert not prog_tmp.exists()

    with pytest.raises(
        RuntimeError, match='failed 2 consecutive times before basin 2'
    ):
        rp_bench._advance_r_worker(w_state, cfg, tmp_path / 's.R')  # noqa: SLF001
    assert not crash_path.exists()


def test_b1_r_worker_supervisors_timeout_and_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: Verify timeout kills hanging workers and Ctrl+C cleans children."""
    peakfqr_repo, peakfq_so, mgbt_repo = _create_fake_usgs_repos(tmp_path)
    peaks_data = {
        'basin_ids': np.array(['b1']),
        'subdatasets': np.array(['camels']),
        'areas_km2': np.array([100.0]),
        'n_negative_values': np.array([0]),
        'peaks_cfs': [np.array([10.0, 20.0, 30.0])],
        'peaks_mm': [np.array([1.0, 2.0, 3.0])],
    }

    pid_fortran = tmp_path / 'fortran.pid'
    hang_fortran_py = (
        'import os, pathlib, sys, time\n'
        f'pathlib.Path({str(pid_fortran)!r}).write_text(str(os.getpid()))\n'
        'prog = pathlib.Path(sys.argv[3])\n'
        'tmp = pathlib.Path(str(prog) + ".tmp")\n'
        'tmp.write_text("RUNNING\\t1\\tb1\\n", encoding="utf-8")\n'
        'tmp.replace(prog)\n'
        'time.sleep(5)\n'
    )
    _install_fake_r_popen(monkeypatch, hang_fortran_py)
    f_rows, f_crashes = rp_bench.supervise_fortran_workers(
        peakfqr_repo=peakfqr_repo,
        peakfq_so_path=peakfq_so,
        r_bin='fake-R',
        total_basins=1,
        num_workers=1,
        basin_timeout_sec=0.25,
        peaks_data=peaks_data,
        output_dir=tmp_path / 'fortran_out',
    )
    assert f_rows == {}
    assert f_crashes == {'b1': 'TIMEOUT_0.25s'}
    assert not psutil.pid_exists(int(pid_fortran.read_text(encoding='utf-8')))

    pid_mgbt = tmp_path / 'mgbt.pid'
    stage1_line = 'STAGE1\\t1\\tb1\\t1\\t2.0\\t1\\t0.1\\t1\\t1\\n'
    hang_mgbt_py = (
        'import os, pathlib, sys, time\n'
        f'pathlib.Path({str(pid_mgbt)!r}).write_text(str(os.getpid()))\n'
        'prog = pathlib.Path(sys.argv[3])\n'
        'tmp = pathlib.Path(str(prog) + ".tmp")\n'
        f'tmp.write_text("{stage1_line}", encoding="utf-8")\n'
        'tmp.replace(prog)\n'
        'time.sleep(5)\n'
    )
    _install_fake_r_popen(monkeypatch, hang_mgbt_py)
    r_rows, r_crashes = rp_bench.run_r_mgbt_workers(
        r_bin='fake-R',
        mgbt_repo=mgbt_repo,
        total_basins=1,
        num_workers=1,
        basin_timeout_sec=0.25,
        peaks_data=peaks_data,
        output_dir=tmp_path / 'mgbt_out',
    )
    assert 'b1' in r_rows
    assert r_crashes == {'b1': 'TIMEOUT_0.25s'}
    assert not psutil.pid_exists(int(pid_mgbt.read_text(encoding='utf-8')))

    # KeyboardInterrupt must tear down active child processes in try..finally.
    pid_kb = tmp_path / 'kb.pid'
    hang_kb_py = (
        'import os, pathlib, time\n'
        f'pathlib.Path({str(pid_kb)!r}).write_text(str(os.getpid()))\n'
        'time.sleep(5)\n'
    )
    _install_fake_r_popen(monkeypatch, hang_kb_py)
    real_sleep = time.sleep
    interrupted = False

    def _interrupt_after_spawn(sec: float) -> None:
        nonlocal interrupted
        if interrupted:
            real_sleep(sec)
            return
        interrupted = True
        deadline = time.monotonic() + 3.0
        while not pid_kb.exists() and time.monotonic() < deadline:
            real_sleep(0.02)
        raise KeyboardInterrupt

    monkeypatch.setattr(rp_bench.time, 'sleep', _interrupt_after_spawn)
    with pytest.raises(KeyboardInterrupt):
        rp_bench.supervise_fortran_workers(
            peakfqr_repo=peakfqr_repo,
            peakfq_so_path=peakfq_so,
            r_bin='fake-R',
            total_basins=1,
            num_workers=1,
            basin_timeout_sec=10.0,
            peaks_data=peaks_data,
            output_dir=tmp_path / 'kb_out',
        )
    assert pid_kb.exists()
    assert not psutil.pid_exists(int(pid_kb.read_text(encoding='utf-8')))


def test_ensure_compiled_peakfq_so_symlink_refusal_and_leading_dash_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify symlink refusal and leading-dash repo path resolution."""
    ext = (
        '.dll'
        if sys.platform == 'win32'
        else '.dylib'
        if sys.platform == 'darwin'
        else '.so'
    )
    sym_repo = tmp_path / 'sym_repo'
    (sym_repo / 'src').mkdir(parents=True)
    real_so = tmp_path / f'outside{ext}'
    real_so.write_bytes(b'so')
    symlink_or_skip(sym_repo / 'src' / f'peakfq{ext}', real_so)
    with pytest.raises(ValueError, match='Refusing symlink'):
        rp_bench.ensure_compiled_peakfq_so(sym_repo)

    dash_repo = tmp_path / '-dashrepo'
    (dash_repo / 'src').mkdir(parents=True)
    for fname in ('emafit.f', 'probfun.f', 'imslfake.f'):
        (dash_repo / 'src' / fname).write_text('! stub\n', encoding='utf-8')

    captured_cmd: list[str] = []

    def _fake_run(
        cmd: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        out_path = Path(cmd[cmd.index('-o') + 1])
        out_path.write_bytes(b'compiled')
        return subprocess.CompletedProcess(cmd, 0, stdout='', stderr='')

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rp_bench.shutil, 'which', lambda _: '/usr/bin/gfortran')
    monkeypatch.setattr(rp_bench.subprocess, 'run', _fake_run)

    so_path = rp_bench.ensure_compiled_peakfq_so(Path('-dashrepo'))
    assert so_path.is_file()
    path_args = [arg for arg in captured_cmd if arg.endswith(('.f', ext))]
    assert len(path_args) == 4
    assert all(not arg.startswith('-') for arg in path_args)


def test_r_worker_scripts_are_static_and_plots_create_three_figures(
    tmp_path: Path,
) -> None:
    """M6 & OO plotting: R scripts take paths via args and 3 plots render."""
    assert 'dyn.load(peakfq_so)' in rp_bench._FORTRAN_WORKER_R_SCRIPT  # noqa: SLF001
    assert 'source(main_r)' in rp_bench._FORTRAN_WORKER_R_SCRIPT  # noqa: SLF001
    assert 'source(rf)' in rp_bench._R_MGBT_WORKER_R_SCRIPT  # noqa: SLF001

    fig_dir = tmp_path / 'figs'
    rp_bench.generate_benchmark_plots(
        pd.DataFrame([_make_plot_row()]), fig_dir, dpi=72
    )
    for fname in (
        'fig1-outlier-comparison.png',
        'fig2-quantile-agreement.png',
        'fig3-noniterative-switch.png',
    ):
        assert (fig_dir / fname).is_file()


def test_plotting_edge_cases_emit_zero_warnings(tmp_path: Path) -> None:
    """Verify empty frames, zero log-scale error, <50% bars, and 1-basin CDF."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')

        assert (
            rp_bench.generate_benchmark_plots(
                pd.DataFrame(), tmp_path / 'empty', dpi=72
            )
            == []
        )

        non_ok_df = pd.DataFrame(
            [{**_make_plot_row(), 'fortran_status': 'CRASH'}]
        )
        assert (
            rp_bench.generate_benchmark_plots(
                non_ok_df, tmp_path / 'non_ok', dpi=72
            )
            == []
        )

        # Single-basin frame with 0% B17B match (< 50%) and exact 0.0 errors.
        edge_df = pd.DataFrame(
            [_make_plot_row(zero_error=True, klow_17b_cfs=0)]
        )
        fig1 = rp_bench._plot_fig1_outlier_comparison(edge_df, edge_df)  # noqa: SLF001
        assert fig1.axes[0].get_xlim()[0] <= 0.0
        fig2 = rp_bench._plot_fig2_quantile_agreement(edge_df)  # noqa: SLF001
        fig3 = rp_bench._plot_fig3_noniterative_switch(edge_df)  # noqa: SLF001
        for fig in (fig1, fig2, fig3):
            fig.canvas.draw()


def test_round2_advance_r_worker_toctou_race_and_fast_exit(
    tmp_path: Path,
) -> None:
    """Re-reading prog after proc.wait() prevents STAGE1 overwrite & errors."""
    for script in (
        rp_bench._FORTRAN_WORKER_R_SCRIPT,  # noqa: SLF001
        rp_bench._R_MGBT_WORKER_R_SCRIPT,  # noqa: SLF001
    ):
        assert 'Sys.sleep(0.02)' in script

    cfg = rp_bench._RWorkerPoolConfig(  # noqa: SLF001
        'r_mgbt',
        'R',
        '',
        (),
        rp_bench._R_MIN_COLS,  # noqa: SLF001
        10.0,
        salvage_stage1=True,
    )

    # Case 1: STAGE1 read before poll(), then worker writes real row + DONE
    # and exits 0 before wait() returns; real row must stay with 0 crashes.
    out_path = tmp_path / 'out_race.tsv'
    prog_path = tmp_path / 'prog_race.txt'
    crash_path = tmp_path / 'crash_race.tsv'
    prog_path.write_text(
        'STAGE1\t1\tb1\t1\t2.0\t1\t0.1\t1\t1\n', encoding='utf-8'
    )
    real_row = '1\tb1\t1\t2.0\t1\t0.1\t1\t1\t2\t3\n'

    class _RacingDoneProc:
        returncode: int | None = None

        def poll(self) -> int:
            out_path.write_text(real_row, encoding='utf-8')
            prog_path.write_text('DONE\t1\tb1\n', encoding='utf-8')
            self.returncode = 0
            return 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    worker_race: dict[str, Any] = {
        'wid': 0,
        'cur': 1,
        'total': 1,
        'in': tmp_path / 'in_race.tsv',
        'out': out_path,
        'prog': prog_path,
        'crash': crash_path,
        'stderr_log': tmp_path / 'err_race.log',
        'proc': _RacingDoneProc(),
        'last_idx': -1,
        'last_time': time.monotonic(),
        'startup_failures': 0,
    }
    advanced_race = rp_bench._advance_r_worker(  # noqa: SLF001
        worker_race, cfg, tmp_path / 's.R'
    )
    assert advanced_race is False
    assert worker_race['proc'] is None
    assert not crash_path.exists()
    rows, crashes = rp_bench._collect_worker_outputs(  # noqa: SLF001
        [worker_race],
        rp_bench._R_MIN_COLS,  # noqa: SLF001
    )
    assert crashes == {}
    assert rows['b1'] == ['1', 'b1', '1', '2.0', '1', '0.1', '1', '1', '2', '3']

    # Case 2: Fast exit-0 worker where prog does not exist on initial read.
    fast_out = tmp_path / 'out_fast.tsv'
    fast_prog = tmp_path / 'prog_fast.txt'
    fast_crash = tmp_path / 'crash_fast.tsv'

    class _FastExitProc:
        returncode: int | None = None

        def poll(self) -> int:
            fast_out.write_text(real_row, encoding='utf-8')
            fast_prog.write_text('DONE\t1\tb1\n', encoding='utf-8')
            self.returncode = 0
            return 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    worker_fast: dict[str, Any] = {
        'wid': 1,
        'cur': 1,
        'total': 1,
        'in': tmp_path / 'in_fast.tsv',
        'out': fast_out,
        'prog': fast_prog,
        'crash': fast_crash,
        'stderr_log': tmp_path / 'err_fast.log',
        'proc': _FastExitProc(),
        'last_idx': -1,
        'last_time': time.monotonic(),
        'startup_failures': 0,
    }
    advanced_fast = rp_bench._advance_r_worker(  # noqa: SLF001
        worker_fast, cfg, tmp_path / 's.R'
    )
    assert advanced_fast is False
    assert worker_fast['proc'] is None
    assert worker_fast['startup_failures'] == 0
    assert not fast_crash.exists()


def test_round2_zip_lzma_and_intermediate_dir_symlinks_rejected(
    tmp_path: Path,
) -> None:
    """Reject ZIP_LZMA NPZ members, symlink src/R dirs, and bad pool params."""
    lzma_npz = tmp_path / 'lzma_bomb.npz'
    with zipfile.ZipFile(lzma_npz, 'w', compression=zipfile.ZIP_LZMA) as zf:
        zf.writestr('basin_ids.npy', b'dummy')
    with pytest.raises(ValueError, match='Unsupported ZIP compression'):
        rp_bench.load_peaks_npz(lzma_npz)

    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'peakfq.so').write_bytes(b'so')
    (outside / 'main.R').write_text('# stub\n', encoding='utf-8')
    (outside / 'fortranWrappers.R').write_text('# stub\n', encoding='utf-8')
    for fname in rp_bench._MGBT_R_FILES:  # noqa: SLF001
        (outside / fname).write_text('# stub\n', encoding='utf-8')

    src_sym_repo = tmp_path / 'peakfqr_sym_src'
    src_sym_repo.mkdir()
    symlink_or_skip(src_sym_repo / 'src', outside)
    with pytest.raises(ValueError, match='Refusing symlink'):
        rp_bench.ensure_compiled_peakfq_so(src_sym_repo)
    with pytest.raises(ValueError, match='Refusing symlink'):
        rp_bench._require_regular_file(  # noqa: SLF001
            src_sym_repo / 'src' / 'peakfq.so',
            'peakfq.so',
            repo_root=src_sym_repo,
        )

    real_parent = tmp_path / 'real_parent'
    (real_parent / 'repo' / 'src').mkdir(parents=True)
    real_file = real_parent / 'repo' / 'src' / 'emafit.f'
    real_file.write_text('c ok\n', encoding='utf-8')
    sym_parent = tmp_path / 'sym_parent'
    symlink_or_skip(sym_parent, real_parent)
    assert (
        rp_bench._require_regular_file(  # noqa: SLF001
            sym_parent / 'repo' / 'src' / 'emafit.f',
            'emafit.f',
            repo_root=sym_parent / 'repo',
        )
        == real_file.resolve()
    )

    r_sym_repo = tmp_path / 'peakfqr_sym_r'
    (r_sym_repo / 'src').mkdir(parents=True)
    local_so = r_sym_repo / 'src' / 'peakfq.so'
    local_so.write_bytes(b'so')
    symlink_or_skip(r_sym_repo / 'R', outside)
    peaks_data = {
        'basin_ids': np.array(['b1']),
        'peaks_cfs': [np.array([1.0])],
        'peaks_mm': [np.array([1.0])],
    }
    with pytest.raises(ValueError, match='Refusing symlink'):
        rp_bench.supervise_fortran_workers(
            peakfqr_repo=r_sym_repo,
            peakfq_so_path=local_so,
            r_bin='R',
            total_basins=1,
            num_workers=1,
            peaks_data=peaks_data,
        )
    with pytest.raises(ValueError, match='Refusing symlink'):
        rp_bench.run_r_mgbt_workers(
            r_bin='R',
            mgbt_repo=r_sym_repo,
            total_basins=1,
            num_workers=1,
            peaks_data=peaks_data,
        )

    cfg = rp_bench._RWorkerPoolConfig(  # noqa: SLF001
        'fortran',
        sys.executable,
        '',
        (),
        rp_bench._FORTRAN_MIN_COLS,  # noqa: SLF001
        5.0,
    )
    with pytest.raises(ValueError, match='num_workers must be >= 1'):
        rp_bench._run_r_worker_pool(  # noqa: SLF001
            cfg,
            peaks_npz_path=None,
            peaks_data=peaks_data,
            total_basins=1,
            num_workers=0,
            output_dir=tmp_path,
        )
    with pytest.raises(ValueError, match='exceeds available basins'):
        rp_bench._run_r_worker_pool(  # noqa: SLF001
            cfg,
            peaks_npz_path=None,
            peaks_data=peaks_data,
            total_basins=2,
            num_workers=1,
            output_dir=tmp_path,
        )


def test_round2_tsv_sanitization_and_newline_only_collection(
    tmp_path: Path,
) -> None:
    """Reject empty/control/Unicode basin IDs and sanitize stderr/TSV splits."""
    for bad_id in (
        '',
        'a\x00b',
        'a\x1fb',
        'a\x7fb',
        'a\x85b',
        'a\u2028b',
        'a\u2029b',
    ):
        with pytest.raises(ValueError, match='forbidden TSV char'):
            rp_bench._write_worker_shards(  # noqa: SLF001
                tmp_path,
                {
                    'basin_ids': np.array([bad_id]),
                    'peaks_cfs': [np.array([1.0])],
                    'peaks_mm': [np.array([1.0])],
                },
                total_basins=1,
                num_workers=1,
            )

    stderr_log = tmp_path / 'stderr_ctrl.log'
    stderr_log.write_text(
        'err1\r2\tfake\tmsg\nline2\tcol\x00\x7f\x85u1\u2028u2\u2029u3\r\n',
        encoding='utf-8',
    )
    cleaned = rp_bench._read_worker_stderr({'stderr_log': stderr_log}, 1)  # noqa: SLF001
    for forbidden in (
        '\t',
        '\r',
        '\n',
        '\x00',
        '\x7f',
        '\x85',
        '\u2028',
        '\u2029',
    ):
        assert forbidden not in cleaned
    assert 'err1 | 2 fake msg | line2 col' in cleaned

    # Embedded \r and Unicode line breaks must not forge new crash records.
    crash_file = tmp_path / 'crashes_0.tsv'
    with crash_file.open('w', encoding='utf-8', newline='\n') as fp:
        fp.write(
            '1\tb1\treal_err\r2\tb_forged_cr\tbad\u20283\tb_forged_ls\tbad\n'
        )
    _, crashes = rp_bench._collect_worker_outputs(  # noqa: SLF001
        [{'out': tmp_path / 'missing_out.tsv', 'crash': crash_file}],
        rp_bench._R_MIN_COLS,  # noqa: SLF001
    )
    assert list(crashes) == ['b1']


def test_round2_bytes_zarr_coords_degenerate_basin_and_linear_ema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify |S Zarr coords, degenerate basin survival, and linear EMA."""
    # 1. Fixed-width |S byte string basin coordinates in Caravan Zarr stores.
    zarr_dir = tmp_path / 'bytes_caravan'
    zarr_dir.mkdir()
    raw_basins = np.array([b'camels_01', b'camels_02'], dtype='|S12')
    dates = pd.date_range('1990-10-01', '2002-09-30', freq='1D')
    sf = np.ones((2, len(dates)), dtype=np.float32)
    for wy_idx in range(12):
        sf[0, wy_idx * 365 + 100] = float(5.0 + wy_idx * 2.0)
        sf[1, wy_idx * 365 + 100] = float(8.0 + wy_idx * 3.0)
    write_zarr_v2(
        xr.Dataset(
            data_vars={'streamflow': (('basin', 'date'), sf)},
            coords={'basin': raw_basins, 'date': dates},
        ),
        zarr_dir / 'streamflow.zarr',
    )
    write_zarr_v2(
        xr.Dataset(
            data_vars={
                'area': (('basin',), np.array([150.0, 320.0], dtype=np.float32))
            },
            coords={'basin': raw_basins},
        ),
        zarr_dir / 'attributes.zarr',
    )
    extracted = rp_bench.extract_caravan_peaks(
        zarr_dir, tmp_path / 'bytes_peaks.npz'
    )
    assert list(extracted['basin_ids']) == ['camels_01', 'camels_02']
    np.testing.assert_allclose(extracted['areas_km2'], [150.0, 320.0])

    # 2. Degenerate near-constant basin must not crash assemble_master_csv.
    valid_peaks = np.linspace(10.0, 120.0, 15, dtype=np.float64)
    const_peaks = np.full(15, 25.0, dtype=np.float64)
    few_pos_peaks = np.array([0.0] * 12 + [5.0, 10.0, 15.0], dtype=np.float64)
    peaks_data = {
        'basin_ids': np.array(['ok_01', 'const_02', 'dry_03']),
        'subdatasets': np.array(['camels', 'camels', 'camels']),
        'areas_km2': np.array([100.0, 100.0, 100.0]),
        'n_negative_values': np.array([0, 0, 0]),
        'peaks_mm': [valid_peaks, const_peaks, few_pos_peaks],
        'peaks_cfs': [
            arr * 100.0 * rp_bench.MM_DAY_KM2_TO_CFS
            for arr in (valid_peaks, const_peaks, few_pos_peaks)
        ],
    }
    master_df = rp_bench.assemble_master_csv(
        peaks_data=peaks_data,
        fortran_rows={},
        fortran_crashes={},
        r_rows={},
        r_crashes={},
        output_dir=tmp_path,
        total_basins=3,
    )
    assert len(master_df) == _THREE_BASINS
    assert master_df.loc[0, 'py_status'] == 'OK'
    assert np.isfinite(master_df.loc[0, 'q100_py_cfs'])
    for bad_idx in (1, 2):
        assert str(master_df.loc[bad_idx, 'py_status']).startswith(
            'FIT_FAILED:'
        )
        assert np.isnan(master_df.loc[bad_idx, 'q100_py_cfs'])
        assert np.isnan(master_df.loc[bad_idx, 'mu_py_cfs'])

    # 3. _ema_single_step exact iteration-1 parity in linear space.
    monkeypatch.setattr(gema_mod, '_CONVERGENCE_TOLERANCE', float('inf'))
    lin_peaks = np.array(
        [0.0, 50.0, 80.0, 95.0, 110.0, 125.0, 140.0, 160.0, 185.0, 210.0, 250.0]
    )
    gema_lin = gema_mod.GEMAFitter(data=lin_peaks, log_transform=False)
    assert gema_lin.num_pilfs >= 1
    m0_m, m0_s, m0_g = sample_moments(gema_lin._in_population_sample)  # noqa: SLF001
    m0_lin = (m0_m, m0_s, adjust_skew(m0_g, bounds=(-1.41, 9.0)))
    step1_lin = rp_bench._ema_single_step(gema_lin, m0_lin)  # noqa: SLF001
    assert step1_lin is not None
    assert gema_lin._pilf_threshold is not None  # noqa: SLF001
    iter1_lin, iters = gema_lin._run_ema_loop(  # noqa: SLF001
        m0_lin,
        pilf_threshold=gema_lin._pilf_threshold,  # noqa: SLF001
    )
    assert iters == 1
    assert step1_lin == pytest.approx(iter1_lin, rel=1e-12, abs=1e-12)
