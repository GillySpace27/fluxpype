"""install.sh links a FLUX-aware `perl` into the .venv; every entry point must find it, activated or not."""

import os
import sys

from fluxpype import doctor, venv_perl
from fluxpype.config_runner import _perl
from fluxpype.scenes.relax import find_perl


def _venv(monkeypatch, tmp_path, with_perl):
    (tmp_path / "bin").mkdir()
    if with_perl:
        (tmp_path / "bin" / "perl").write_text("#!/bin/sh\n")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.delenv("FLUX_PERL", raising=False)


def test_the_venv_perl_is_the_default(monkeypatch, tmp_path):
    _venv(monkeypatch, tmp_path, with_perl=True)
    want = str(tmp_path / "bin" / "perl")
    assert venv_perl.default_perl() == _perl({}) == find_perl() == want


def test_config_and_env_still_win(monkeypatch, tmp_path):
    _venv(monkeypatch, tmp_path, with_perl=True)
    assert _perl({"flux_perl": "~/x/perl"}) == os.path.expanduser("~/x/perl")
    monkeypatch.setenv("FLUX_PERL", "/y/perl")
    assert find_perl() == "/y/perl" and find_perl("/z/perl") == "/z/perl"


def test_plain_perl_without_a_linked_one_or_outside_a_venv(monkeypatch, tmp_path):
    _venv(monkeypatch, tmp_path, with_perl=False)
    assert _perl({}) == "perl"
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)
    (tmp_path / "bin" / "perl").write_text("#!/bin/sh\n")
    assert _perl({}) == "perl"


def _fake_perl(tmp_path, body):
    p = tmp_path / "perl"
    p.write_text(f"#!/bin/sh\n{body}\n")
    p.chmod(0o755)
    return str(p)


def test_doctor_names_the_missing_pipeline_modules(monkeypatch, tmp_path):
    fake = _fake_perl(tmp_path, 'case "$*" in *Text::CSV*) printf "Text::CSV Math::RungeKutta ";; *) echo 1.0;; esac')
    monkeypatch.setattr(doctor, "_flux_perl", lambda: fake)
    row = {name: (ok, detail) for name, ok, detail, _ in doctor.checks()}["pipeline Perl modules"]
    assert row == (False, "missing: Text::CSV Math::RungeKutta")


def test_doctor_judges_the_libflux_that_install_sh_linked(monkeypatch, tmp_path):
    fake = _fake_perl(tmp_path, f"printf {tmp_path}/flux/lib/perl5/arch/Flux.pm")
    lib = tmp_path / "flux" / "lib" / "libflux.a"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"")
    (tmp_path / "flux" / "bin").mkdir()
    (tmp_path / "flux" / "bin" / "flux-perl").write_text("")
    monkeypatch.setattr(doctor, "_flux_perl", lambda: fake)
    assert doctor._libflux_candidates() == [str(lib)]
    assert doctor.libflux_check() == (True, f"{lib}: built by install.sh", "")
    assert doctor.flux_loads()


def test_doctor_finds_the_gnuplot_that_only_the_job_perl_has(monkeypatch, tmp_path):
    (tmp_path / "gnuplot").write_text("#!/bin/sh\n")
    (tmp_path / "gnuplot").chmod(0o755)
    fake = _fake_perl(tmp_path, f'case "$*" in *PATH*) printf /nowhere:{tmp_path};; *) echo 1.0;; esac')
    monkeypatch.setattr(doctor, "_flux_perl", lambda: fake)
    monkeypatch.setenv("PATH", "/bin-without-gnuplot")
    row = {name: (ok, detail) for name, ok, detail, _ in doctor.checks()}["gnuplot"]
    assert row == (True, str(tmp_path / "gnuplot"))
