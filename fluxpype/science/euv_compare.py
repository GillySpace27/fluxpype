"""Quantitative FLUXlight EUV vs AIA comparison: masks, metrics at several spatial scales, and a review figure.

``aia.compare`` writes the reprojected AIA image, the model image and their log ratio. This module reads that file
and answers the questions a first proof of concept needs answered:

* Where is the light? Totals and medians on the disk and off the limb, separately, because the model has no open-
  field emission and no unresolved background, so the two regions fail in different ways.
* Is the structure right? Pearson correlation of log brightness on the disk at the native grid and after Gaussian
  smoothing to coarser scales. A fluxon model with ~10^3 fluxons cannot resolve AIA loops, so the smoothed
  correlations are the fair test of whether bright model regions sit where AIA is bright.
* How does brightness fall with height? Mean brightness in rings of r / R_sun.

It also derives the flux per fluxon from the magnetogram and the footpoint file, which ``fluxlight_euv`` otherwise
takes as an assumed parameter.

    python -m fluxpype.science.euv_compare metrics CMP.fits [--json OUT.json]
    python -m fluxpype.science.euv_compare figure CMP.fits [--world WORLD.flux] [--out OUT.png]
    python -m fluxpype.science.euv_compare flux-per-fluxon MAG_R1.fits FLOC.dat
    python -m fluxpype.science.euv_compare poc WORLD.flux AIA_LEV15.fits --aia-table K.fits
                                           [--mag MAG_R1.fits --floc FLOC.dat | --flux-per-fluxon MX] [--out DIR]

``poc`` is the whole proof of concept in one command: render the world at the AIA image's time with the flux per
fluxon taken from the magnetogram, reproject AIA onto the model grid, and write the metrics JSON and review figure.
"""

import argparse
import json
import warnings

import numpy as np
from astropy.io import fits

SMOOTH_ARCSEC = (0.0, 12.0, 24.0, 48.0)  # Gaussian sigmas for the structure test (choice, not derived)
RING_EDGES = (0.0, 0.5, 0.8, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5)  # r / R_sun


# ---------------------------------------------------------------------------------------------------- inputs


def read_compare(path):
    """AIA_REPROJ, MODEL and the 2-D WCS header of a file written by ``aia.compare``."""
    with fits.open(path) as h:
        a = h["AIA_REPROJ"].data.astype(float)
        m = h["MODEL"].data.astype(float)
        hdr = h["MODEL"].header.copy()
    return a, m, hdr


def radius_map(hdr, shape):
    """r / R_sun in the plane of the sky for every pixel (from CDELT/CRPIX and RSUN_OBS)."""
    ny, nx = shape
    y, x = np.mgrid[0:ny, 0:nx]
    to_arcsec = 3600.0 if str(hdr.get("CUNIT1", "arcsec")).strip() == "deg" else 1.0
    sx, sy = float(hdr["CDELT1"]) * to_arcsec, float(hdr["CDELT2"]) * to_arcsec
    # small-angle plane of sky; exact enough for masks and rings within 1.5 R_sun
    tx = (x + 1 - float(hdr["CRPIX1"])) * sx + float(hdr.get("CRVAL1", 0.0)) * to_arcsec
    ty = (y + 1 - float(hdr["CRPIX2"])) * sy + float(hdr.get("CRVAL2", 0.0)) * to_arcsec
    return np.hypot(tx, ty) / float(hdr["RSUN_OBS"]), abs(sx)


def flux_per_fluxon(mag_r1, floc):
    """Unsigned flux of a full-resolution CEA synoptic magnetogram (Mx) over the number of footpoints in a floc
    file. Approximate: the Hilbert placement works on a smoothed, reduced map, so its flux per footpoint can differ
    somewhat from this total over count. Returns (flux_per_fluxon_Mx, unsigned_flux_Mx, n_footpoints)."""
    with fits.open(mag_r1) as h:
        d = next(x.data for x in h if x.data is not None).astype(float)
    ny, nx = d.shape
    rsun_cm = 6.957e10
    area = rsun_cm**2 * (2 * np.pi / nx) * (2.0 / ny)  # CEA: equal-area pixels in (lon, sin lat)
    unsigned = float(np.nansum(np.abs(d)) * area)
    n = len(np.atleast_2d(np.loadtxt(floc)))
    return unsigned / n, unsigned, n


# ---------------------------------------------------------------------------------------------------- metrics


def _smooth(img, sigma_px):
    from scipy.ndimage import gaussian_filter

    if sigma_px <= 0:
        return img
    good = np.isfinite(img)
    num = gaussian_filter(np.where(good, img, 0.0), sigma_px)
    den = gaussian_filter(good.astype(float), sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.5, num / den, np.nan)


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 3:
        return float("nan"), int(ok.sum())
    with np.errstate(divide="ignore", invalid="ignore"):  # a constant image has no defined correlation: NaN
        return float(np.corrcoef(np.log10(x[ok]), np.log10(y[ok]))[0, 1]), int(ok.sum())


def metrics(aia, model, hdr, smooth_arcsec=SMOOTH_ARCSEC, ring_edges=RING_EDGES):
    """Comparison numbers. All values are computed from the two images; nothing here is fitted."""
    r, pix_arcsec = radius_map(hdr, aia.shape)
    disk = (r < 0.98) & np.isfinite(aia)  # 0.98: stay clear of limb brightening and pointing error at the edge
    limb = (r >= 1.02) & (r < 1.5) & np.isfinite(aia)
    out = dict(pixel_arcsec=pix_arcsec)
    for name, mask in (("disk", disk), ("offlimb", limb)):
        a, m = aia[mask], model[mask]
        out[name] = dict(
            pixels=int(mask.sum()),
            aia_total=float(np.nansum(a)),
            model_total=float(np.nansum(m)),
            model_over_aia_total=float(np.nansum(m) / np.nansum(a)) if np.nansum(a) > 0 else float("nan"),
            aia_median=float(np.nanmedian(a)),
            model_median=float(np.nanmedian(m)),
            model_zero_fraction=float(np.mean(m <= 0)),
        )
    out["disk_log_correlation"] = {}
    for s in smooth_arcsec:
        sa, sm = _smooth(aia, s / pix_arcsec), _smooth(model, s / pix_arcsec)
        c, n = _corr(sa[disk], sm[disk])
        out["disk_log_correlation"][f"{s:g}arcsec"] = dict(r=c, pixels=n)
    rings = []
    for lo, hi in zip(ring_edges[:-1], ring_edges[1:]):
        k = (r >= lo) & (r < hi) & np.isfinite(aia)
        rings.append(
            dict(
                r_lo=lo,
                r_hi=hi,
                aia_mean=float(np.nanmean(aia[k])) if k.any() else float("nan"),
                model_mean=float(np.nanmean(model[k])) if k.any() else float("nan"),
            )
        )
    out["rings"] = rings
    return out


def absb_control(cmp_path, mag, out):
    """The "no model" baseline: the magnetogram's |B_r| projected to the same view, in place of MODEL, written as a
    compare-style file (AIA_REPROJ, MODEL). EUV brightness is known to rise with |B|, so a FLUX synthetic image is
    only adding something where its structure correlation beats this one. Returns ``out``."""
    import sunpy.map
    from astropy.wcs import WCS

    with fits.open(cmp_path) as h:
        a = h["AIA_REPROJ"].data
        mh = h["MODEL"].header.copy()
    m = sunpy.map.Map(mag)
    meta = dict(m.meta)
    meta["date-obs"] = mh["DATE-OBS"]  # a Carrington map: project it at the AIA image's time
    m = sunpy.map.Map(np.abs(np.asarray(m.data, float)), meta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = np.nan_to_num(np.asarray(m.reproject_to(WCS(mh), return_footprint=False).data, float))
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(a, mh, name="AIA_REPROJ"),
            fits.ImageHDU(b.astype(np.float32), mh, name="MODEL"),
        ]
    ).writeto(out, overwrite=True)
    return out


# ---------------------------------------------------------------------------------------------------- figure


def figure(cmp_path, out, world=None, title=None, smooth_arcsec=24.0):
    """Six panels: AIA and model on one log scale, AIA with model contours, both smoothed, the smoothed log ratio,
    and the ring profile. ``world``: also draw the fluxons on the AIA panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    aia, model, hdr = read_compare(cmp_path)
    r, pix = radius_map(hdr, aia.shape)
    met = metrics(aia, model, hdr)
    ny, nx = aia.shape
    ext_r = [(-nx / 2) * pix / hdr["RSUN_OBS"], (nx / 2) * pix / hdr["RSUN_OBS"]]
    extent = [ext_r[0], ext_r[1], (-ny / 2) * pix / hdr["RSUN_OBS"], (ny / 2) * pix / hdr["RSUN_OBS"]]
    pos = np.concatenate([aia[np.isfinite(aia) & (aia > 0) & (r < 1.0)], model[(model > 0) & (r < 1.0)]])
    lo, hi = np.percentile(pos, [2, 99.8]) if pos.size else (1.0, 1e3)
    cmap = "sdoaia193" if "sdoaia193" in plt.colormaps() else "magma"
    try:
        import sunpy.visualization.colormaps  # noqa: F401  registers sdoaia*

        cmap = "sdoaia193"
    except Exception:
        pass

    def logim(ax, img, ttl, vlo=lo, vhi=hi):
        ax.imshow(
            np.log10(np.clip(np.nan_to_num(img), vlo, None)),
            origin="lower",
            cmap=cmap,
            vmin=np.log10(vlo),
            vmax=np.log10(vhi),
            extent=extent,
        )
        ax.set_title(ttl, fontsize=10)

    def limb(ax):
        t = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(t), np.sin(t), color="w", lw=0.5, alpha=0.6)
        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.45, 1.45)
        ax.set_xlabel("x / R_sun (plane of sky)")

    fig, axs = plt.subplots(2, 3, figsize=(16, 10.6))
    logim(axs[0, 0], aia, 'AIA 193 (DN s$^{-1}$ per 0.6" pixel, log)')
    logim(axs[0, 1], model, "FLUXlight 193 synthetic (same scale)")
    logim(axs[0, 2], aia, "AIA 193 + model contours" + (" + fluxons" if world else ""))
    sm_m = _smooth(model, smooth_arcsec / pix)
    sm_a = _smooth(aia, smooth_arcsec / pix)
    on = (r < 1.0) & (sm_m > 0)
    lev = np.unique(np.nanpercentile(sm_m[on], [50, 80, 95])) if on.any() else []
    if len(lev) == 3:  # contour needs increasing levels; a flat model has none to draw
        axs[0, 2].contour(
            np.where(np.isfinite(sm_m), sm_m, 0),
            levels=lev,
            colors=["#7fdbff", "#39cccc", "#ffffff"],
            linewidths=0.7,
            origin="lower",
            extent=extent,
        )
    if world:
        _draw_fluxons(axs[0, 2], world, hdr)
    logim(axs[1, 0], sm_a, f'AIA smoothed (Gaussian sigma {smooth_arcsec:g}")')
    logim(axs[1, 1], sm_m, f'model smoothed (sigma {smooth_arcsec:g}")')
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log10(sm_m / sm_a)
    im = axs[1, 2].imshow(lr, origin="lower", cmap="RdBu_r", vmin=-1.5, vmax=1.5, extent=extent)
    axs[1, 2].set_title("log10(model / AIA), smoothed", fontsize=10)
    fig.colorbar(im, ax=axs[1, 2], fraction=0.046)
    for ax in axs.flat:
        limb(ax)
    c = met["disk_log_correlation"]
    txt = (
        f"disk: model/AIA total {met['disk']['model_over_aia_total']:.2f}, "
        f"model dark pixels {100 * met['disk']['model_zero_fraction']:.0f}%\n"
        f"off-limb (1.02-1.5): model/AIA total {met['offlimb']['model_over_aia_total']:.2f}\n"
        "disk log-brightness correlation r: " + ", ".join(f"{k} {v['r']:.2f}" for k, v in c.items())
    )
    fig.suptitle((title or "") + "\n" + txt, fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out, met


def _draw_fluxons(ax, world, hdr):
    from astropy.time import Time

    from fluxpype.science.fluxlight_euv import observer_frame, occulted, read_world, to_helioprojective

    rot, dsun, _ = observer_frame(Time(hdr["DATE-OBS"]))
    for f in read_world(world):
        p = f["xyz"]
        rr = np.linalg.norm(p, axis=1)
        closed = rr[0] < 1.05 and rr[-1] < 1.05
        p = p[rr < 1.5]
        if len(p) < 2:
            continue
        hcc = p @ rot
        tx, ty = to_helioprojective(hcc, dsun)
        x, y = tx / hdr["RSUN_OBS"], ty / hdr["RSUN_OBS"]
        hid = occulted(hcc, dsun)
        x, y = np.where(hid, np.nan, x), np.where(hid, np.nan, y)
        ax.plot(x, y, lw=0.25, alpha=0.5, color="#b3ffb3" if closed else "#ffdc00")


# ---------------------------------------------------------------------------------------------------- end to end


def poc(
    world, aia_path, aia_table, out_dir, mag=None, floc=None, flux=None, channel=193, npix=1024, scale=2.4, **model
):
    """World + prepped AIA image -> synthetic FITS, comparison FITS, metrics JSON and review PNG in ``out_dir``.
    Returns the metrics dict with a ``run`` entry saying where every input came from."""
    import os

    from fluxpype.science import aia as aia_mod
    from fluxpype.science import fluxlight_euv

    os.makedirs(out_dir, exist_ok=True)
    with fits.open(aia_path) as h:
        hdr = next(x.header for x in h if x.data is not None)
    obstime = hdr["DATE-OBS"]
    run = dict(
        world=os.path.abspath(world),
        aia=os.path.abspath(aia_path),
        aia_table=os.path.abspath(aia_table),
        obstime=obstime,
        aia_prepstep=hdr.get("PREPSTEP", "not recorded"),
    )
    if flux is None:
        if not (mag and floc):
            raise ValueError("give --mag and --floc (flux per fluxon from the magnetogram) or --flux-per-fluxon")
        flux, unsigned, n = flux_per_fluxon(mag, floc)
        run.update(
            flux_source="computed: unsigned magnetogram flux / footpoints",
            unsigned_flux_Mx=unsigned,
            footpoints=n,
            magnetogram=os.path.abspath(mag),
            floc=os.path.abspath(floc),
        )
    else:
        run.update(flux_source="given")
    run["flux_per_fluxon_Mx"] = float(flux)
    base = os.path.join(out_dir, os.path.basename(world).replace(".flux", f"_aia{channel}"))
    hdus, info = fluxlight_euv.render(
        world, obstime=obstime, npix=npix, scale_arcsec=scale, aia_table=aia_table, flux_per_fluxon=flux, **model
    )
    hdus.writeto(base + "_synthetic.fits", overwrite=True)
    run["render"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in info.items()}
    cmp_path, quick = aia_mod.compare(base + "_synthetic.fits", aia_path, channel, base + "_vs_aia.fits", png=False)
    run["aia_compare_summary"] = quick
    _, met = figure(
        cmp_path,
        base + "_review.png",
        world,
        f"{os.path.basename(world)} vs AIA {channel} {obstime[:16]}; flux/fluxon {flux:.2e} Mx",
    )
    if mag:
        ctl = metrics(*read_compare(absb_control(cmp_path, mag, base + "_absB_control.fits")))
        met["absB_control_disk_log_correlation"] = ctl["disk_log_correlation"]
    met["run"] = run
    with open(base + "_metrics.json", "w") as fh:
        fh.write(json.dumps(_jsonable(met), indent=1, default=float))
    return met


# ---------------------------------------------------------------------------------------------------- CLI


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_jsonable(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics")
    m.add_argument("cmp")
    m.add_argument("--json")
    f = sub.add_parser("figure")
    f.add_argument("cmp")
    f.add_argument("--world")
    f.add_argument("--out")
    f.add_argument("--title")
    f.add_argument("--json")
    q = sub.add_parser("flux-per-fluxon")
    q.add_argument("mag_r1")
    q.add_argument("floc")
    e = sub.add_parser("poc")
    e.add_argument("world")
    e.add_argument("aia")
    e.add_argument("--aia-table", required=True)
    e.add_argument("--mag")
    e.add_argument("--floc")
    e.add_argument("--flux-per-fluxon", type=float)
    e.add_argument("--channel", type=int, default=193)
    e.add_argument("--out", default="aia_compare")
    a = p.parse_args(argv)
    if a.cmd == "poc":
        met = poc(a.world, a.aia, a.aia_table, a.out, a.mag, a.floc, a.flux_per_fluxon, a.channel)
        keys = ("disk", "offlimb", "disk_log_correlation", "absB_control_disk_log_correlation")
        print(json.dumps(_jsonable({k: met[k] for k in keys if k in met}), indent=1))
        return 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if a.cmd == "flux-per-fluxon":
            fpf, tot, n = flux_per_fluxon(a.mag_r1, a.floc)
            print(json.dumps(dict(flux_per_fluxon_Mx=fpf, unsigned_flux_Mx=tot, footpoints=n)))
            return 0
        if a.cmd == "metrics":
            met = metrics(*read_compare(a.cmp))
        else:
            out, met = figure(a.cmp, a.out or a.cmp.replace(".fits", "_review.png"), a.world, a.title)
            print(out)
    s = json.dumps(_jsonable(met), indent=1)
    if getattr(a, "json", None):
        with open(a.json, "w") as fh:
            fh.write(s)
    else:
        print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
