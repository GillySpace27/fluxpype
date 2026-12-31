"""FLUXlight EUV vs AIA metrics (fluxpype.science.euv_compare), offline."""

import json

import numpy as np
import pytest
from astropy.io import fits

from fluxpype.science import euv_compare as ec


def _hdr(n, scale, rsun=960.0):
    h = fits.Header()
    h["CTYPE1"], h["CUNIT1"], h["CRPIX1"], h["CRVAL1"], h["CDELT1"] = "HPLN-TAN", "arcsec", n / 2 + 0.5, 0.0, scale
    h["CTYPE2"], h["CUNIT2"], h["CRPIX2"], h["CRVAL2"], h["CDELT2"] = "HPLT-TAN", "arcsec", n / 2 + 0.5, 0.0, scale
    h["RSUN_OBS"] = rsun
    h["DATE-OBS"] = "2014-05-18T05:23:42"
    return h


def _write(tmp_path, a, m, h):
    p = tmp_path / "cmp.fits"
    fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(a, h, name="AIA_REPROJ"), fits.ImageHDU(m, h, name="MODEL")]
    ).writeto(p)
    return str(p)


def test_radius_map_center_and_limb():
    h = _hdr(201, 12.0)
    r, pix = ec.radius_map(h, (201, 201))
    assert pix == 12.0
    assert r[100, 100] == pytest.approx(0.0, abs=1e-9)
    assert r[100, 180] == pytest.approx(80 * 12.0 / 960.0)


def test_radius_map_degrees_header():
    h = _hdr(201, 12.0)
    h["CUNIT1"] = h["CUNIT2"] = "deg"
    h["CDELT1"] = h["CDELT2"] = 12.0 / 3600.0
    r, pix = ec.radius_map(h, (201, 201))
    assert pix == pytest.approx(12.0)
    assert r[100, 180] == pytest.approx(1.0)


def test_metrics_identical_images_correlate_perfectly(tmp_path):
    n = 128
    h = _hdr(n, 20.0)
    rng = np.random.default_rng(1)
    a = np.exp(rng.normal(3, 1, (n, n)))
    met = ec.metrics(a, a.copy(), h)
    assert met["disk"]["model_over_aia_total"] == pytest.approx(1.0)
    for v in met["disk_log_correlation"].values():
        assert v["r"] == pytest.approx(1.0, abs=1e-9)
    assert met["offlimb"]["pixels"] > 0


def test_metrics_dark_model_and_offlimb_split(tmp_path):
    n = 128
    h = _hdr(n, 20.0)
    r, _ = ec.radius_map(h, (n, n))
    a = np.where(r < 1.0, 100.0, 10.0)
    m = np.where(r < 1.0, 50.0, 0.0)
    met = ec.metrics(a, m, h)
    assert met["disk"]["model_over_aia_total"] == pytest.approx(0.5)
    assert met["offlimb"]["model_over_aia_total"] == 0.0
    assert met["offlimb"]["model_zero_fraction"] == 1.0


def test_flux_per_fluxon(tmp_path):
    ny, nx = 180, 360
    d = np.ones((ny, nx))  # 1 G everywhere: unsigned flux = 4 pi R^2
    mag = tmp_path / "mag.fits"
    fits.writeto(mag, d)
    floc = tmp_path / "floc.dat"
    np.savetxt(floc, np.ones((10, 3)))
    fpf, tot, n = ec.flux_per_fluxon(str(mag), str(floc))
    assert n == 10
    assert tot == pytest.approx(4 * np.pi * 6.957e10**2, rel=1e-9)
    assert fpf == pytest.approx(tot / 10)


def test_cli_metrics_json(tmp_path):
    n = 64
    h = _hdr(n, 40.0)
    a = np.full((n, n), 5.0)
    p = _write(tmp_path, a, a * 2, h)
    out = tmp_path / "m.json"
    assert ec.main(["metrics", p, "--json", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["disk"]["model_over_aia_total"] == pytest.approx(2.0)


def test_figure_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    n = 64
    h = _hdr(n, 40.0)
    r, _ = ec.radius_map(h, (n, n))
    a = np.where(r < 1.0, 100.0, 10.0)
    p = _write(tmp_path, a, a * np.where(r < 0.5, 1.0, 0.0), h)
    out, met = ec.figure(p, str(tmp_path / "f.png"), title="t")
    assert (tmp_path / "f.png").stat().st_size > 1000
    assert "disk" in met


def test_absb_control_projects_magnetogram(tmp_path):
    pytest.importorskip("sunpy")
    pytest.importorskip("reproject")
    # a CEA Carrington map with field only in one longitude band
    ny, nx = 180, 360
    d = np.zeros((ny, nx))
    d[:, 170:190] = -50.0
    mh = fits.Header()
    mh["CTYPE1"], mh["CUNIT1"], mh["CRPIX1"], mh["CRVAL1"], mh["CDELT1"] = "CRLN-CEA", "deg", nx / 2 + 0.5, 180.0, 1.0
    mh["CTYPE2"], mh["CUNIT2"], mh["CRPIX2"], mh["CRVAL2"] = "CRLT-CEA", "deg", ny / 2 + 0.5, 0.0
    mh["CDELT2"], mh["PV2_1"] = 180.0 / np.pi * 2.0 / ny, 1.0
    mh["DATE-OBS"], mh["BUNIT"] = "2014-05-18T05:23:42", "Mx/cm^2"
    mag = tmp_path / "mag.fits"
    fits.writeto(mag, d, mh)
    n = 64
    h = _hdr(n, 40.0)
    h["HGLN_OBS"], h["HGLT_OBS"], h["DSUN_OBS"], h["RSUN_REF"] = 0.0, 0.0, 1.5e11, 6.957e8
    p = _write(tmp_path, np.ones((n, n)), np.ones((n, n)), h)
    out = ec.absb_control(p, str(mag), str(tmp_path / "ctl.fits"))
    with fits.open(out) as f:
        b = f["MODEL"].data
    assert np.nanmax(b) == pytest.approx(50.0, rel=0.05)  # |B|, not B
    assert (b > 0).any() and (b == 0).any()  # the band lands somewhere on the disk, not everywhere
