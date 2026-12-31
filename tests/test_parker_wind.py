"""The Parker wind solver's own checks (parker_wind.t) and what the wind stage does with a fluxon that has no solution."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCIENCE = ROOT / "fluxpype" / "science"
VENV_PERL = ROOT / ".venv" / "bin" / "perl"
PERL = str(VENV_PERL) if VENV_PERL.exists() else shutil.which("perl")


def test_parker_solver():
    if not PERL or subprocess.run([PERL, "-Mlocal::lib", "-MPDL", "-e1"], capture_output=True).returncode:
        pytest.skip("needs a perl with PDL")
    r = subprocess.run([PERL, f"-I{SCIENCE}", str(ROOT / "tests" / "parker_wind.t")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_wind_stage_includes_the_last_fluxon_and_counts_failures_in_the_parent():
    src = (SCIENCE / "map_fluxon_flow_parallel_master.pm").read_text()
    assert "for my $fluxon_id (0 .. $max_fluxon_id) {" in src
    assert "push(@no_solution, $ident);" in src
    assert "$failed++" not in src  # a counter in a forked worker never reaches the parent


def test_polarity_follows_the_fluxon_id_when_a_wind_row_is_missing(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr("sys.argv", ["pytest"])
    cycle = pytest.importorskip("fluxpype.plotting.plot_wind_map_latitude_cycle")
    ids = [i for i in range(40) if i != 7]
    wind = [[i, 0.1 * i, 1.0, 0.1 * i, 1.0, 50 + i, 700 + i % 5, 2.0, 3.0] for i in ids]
    np.savetxt(tmp_path / "wind.dat", wind)
    np.savetxt(
        tmp_path / "floc.dat", [[i, i + 100, 0, 0, 1.01] for i in range(40) for _ in range(2)]
    )  # polarity = id + 100
    cycle.generate_clean_wind_data(
        str(tmp_path / "wind.dat"),
        str(tmp_path / "floc.dat"),
        "parker",
        str(tmp_path / "out.npy"),
        str(tmp_path / "out.txt"),
    )
    out = np.load(tmp_path / "out.npy")
    np.testing.assert_allclose(out[8] - 100, out[3] - 50)  # vel0 = id + 50 in the same row
    assert out.shape[1] > 30
