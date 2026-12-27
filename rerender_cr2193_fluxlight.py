"""
Standalone re-render of the FLUXlight figure for CR2193.

This deliberately does NOT import fluxpype.science.fluxlight (that module runs
configurations() and hardcodes a dead /Users/cgilbert colormap path at import
time). It calls the pure-Python forward model directly, so it needs NO working
FLUX (Perl/PDL) engine -- only a .flux world text file.

Steps:
  1. read_flux_world(.flux)            -- pure-Python text parse
  2. simulate_thomson_scattering(...)  -- pure-Python LOS integration
  3. cache results to a .light pickle  -- keyed by grid params, so future
                                          renders are instant
  4. render a single panel cropped to the region of interest

Resolution note: image sharpness is set by the SIM GRID (npix) over the SIM
FOV, not by matplotlib DPI. To resolve a small region you must shrink --fov so
the npix pixels actually cover it.

Usage:
  python3 rerender_cr2193_fluxlight.py [--force] [--panel tB|pB|pol] \
      [--npix 500] [--nz 500] [--fov 2.5] \
      [--quadrant] [--clean] [--dpi 600] \
      [--xmin .. --xmax .. --ymin .. --ymax ..]   # explicit crop override
"""
import os
import sys
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib.patches as patches

from fluxpype.science.open_world_python import read_flux_world
from fluxpype.science.thomson_scattering_flux import simulate_thomson_scattering

# --- world file behind the existing cr2193_fluxlight_light_fluxel.png ---
WORLD_FILE = os.path.join(
    os.path.dirname(__file__),
    "fluxpype/data/batches/wind_paper_batch/data/cr2193/world/"
    "cr2193_f1000_hmi_relaxed_s1400.flux",
)

# --- forward-model params (METHOD/scale match do_fluxlight) ---
# NOTE: the original FLUXLight figure used influence_length=0.05; the current
# fluxlight.py default of 1.0 saturates the fluxel enhancement and erases all
# magnetic structure (looks like pure radial falloff). Default here to 0.05.
METHOD = "fluxel"
INFLUENCE_LENGTH = 0.05
SCALE = 20
LOWER_BOUND = 1.05
UPPER_BOUND = 100.0


def run_or_load(flux_world_file, npix, nz, fov, influence_length=INFLUENCE_LENGTH, force=False):
    # cache keyed by grid params so different runs don't collide / mis-load
    suffix = f"_np{npix}_nz{nz}_fov{fov:g}_ell{influence_length:g}.light"
    results_file = flux_world_file.replace(".flux", suffix)
    if os.path.exists(results_file) and not force:
        print(f"Loading cached Fluxlight results from {results_file}")
        with open(results_file, "rb") as f:
            return pickle.load(f)

    flux_world = read_flux_world(flux_world_file)
    world_path = flux_world.out_dir
    light_path = world_path.replace("world", "light")
    os.makedirs(light_path, exist_ok=True)

    print(f"Starting Fluxlight forward model (method={METHOD}, "
          f"npix={npix}, nz={nz}, fov={fov})...")
    results = simulate_thomson_scattering(
        npix=npix,
        nz=nz,
        fov=fov,
        flux_world=flux_world,
        lower_bound=LOWER_BOUND,
        upper_bound=UPPER_BOUND,
        parallel=True,
        influence_length=influence_length,
        scale=SCALE,
        method=METHOD,
    )
    results["nz"] = nz
    results["nxy"] = npix
    results["fov"] = fov
    results["world"] = flux_world
    results["light_path"] = light_path
    with open(results_file, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved Fluxlight results to {results_file}")
    return results


def _val(x, default=None):
    try:
        return x.to_value()
    except AttributeError:
        return float(x) if x is not None else default


def apply_rhef(data, fov_val):
    """RHEF-filter a centered 2D image (disk at center), mirroring densplot()."""
    from astropy import units as u
    from astropy import constants as const
    from sunpy.map import Map
    from sunpy.coordinates import sun
    from sunkit_image.radial import rhef

    arr = np.array(data, dtype=float)
    arr[~np.isfinite(arr)] = 0.0  # rhef chokes on NaN; disk interior -> 0

    nx, ny = arr.shape
    rsun_arcsec = sun.angular_radius().to_value(u.arcsec)
    pixscale_arcsec = (2 * fov_val / nx) * rsun_arcsec
    meta = {
        "cdelt1": pixscale_arcsec, "cdelt2": pixscale_arcsec,
        "cunit1": "arcsec", "cunit2": "arcsec",
        "crpix1": nx / 2, "crpix2": ny / 2,
        "crval1": 0.0, "crval2": 0.0,
        "ctype1": "HPLN-TAN", "ctype2": "HPLT-TAN",
        "rsun_ref": rsun_arcsec, "dsun_obs": const.au.to_value(u.m),
        "hgln_obs": 0.0, "hglt_obs": 0.0, "obsrvtry": "Earth",
        "naxis1": nx, "naxis2": ny,
    }
    filtered = rhef(Map(arr, meta), application_radius=1.05 * u.R_sun, upsilon=None)
    return filtered.data


def render_panel(results, panel="tB", xlim=None, ylim=None, dpi=600,
                 clean=False, rhef=False, cmap_override=None, tag="", save=True):
    """Render ONE panel. xlim/ylim are (lo, hi) tuples in solar radii."""
    from matplotlib.colors import Normalize
    B_total = results["B_total"]
    B_polarized = results["B_polarized"]
    Polarization_fraction = results["Polarization_fraction"]

    fov_val = _val(results["fov"])
    extent = [-fov_val, fov_val, -fov_val, fov_val]
    brightness_norm = LogNorm(
        vmin=np.nanmin([B_total, B_polarized]),
        vmax=np.nanmax([B_total, B_polarized]),
    )

    if panel == "tB":
        data, cmap, norm, title = B_total.to_value(), "plasma", brightness_norm, "Total Brightness (tB)"
    elif panel == "pB":
        data, cmap, norm, title = B_polarized.to_value(), "plasma", brightness_norm, "Polarized Brightness (pB)"
    elif panel == "pol":
        data, cmap, norm, title = Polarization_fraction, "viridis", None, "Polarization Fraction (pB/tB)"
    else:
        raise ValueError(f"unknown panel {panel!r} (use tB|pB|pol)")

    if rhef:
        data = apply_rhef(data, fov_val)
        # RHEF output is radially equalized; use a linear percentile stretch
        finite = data[np.isfinite(data)]
        norm = Normalize(vmin=np.percentile(finite, 1), vmax=np.percentile(finite, 99))
        cmap = "plasma"
        title = f"RHEF-filtered {title}"
        tag = "_rhef" + tag

    if cmap_override:
        # register sunpy's solar colormaps (e.g. sdoaia171) if requested
        if "aia" in cmap_override or "sdo" in cmap_override or "hmi" in cmap_override:
            import sunpy.visualization.colormaps  # noqa: F401  (registers cmaps)
        cmap = cmap_override
        tag = tag + f"_{cmap_override}"

    if xlim is None:
        xlim = (-fov_val, fov_val)
    if ylim is None:
        ylim = (-fov_val, fov_val)

    if clean:
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.set_position([0, 0, 1, 1])  # fill the figure, no margins
    else:
        fig, ax = plt.subplots(figsize=(7, 7))

    ax.imshow(data, origin="lower", extent=extent, cmap=cmap, norm=norm)
    ax.add_patch(patches.Circle((0, 0), 1, color="yellow", alpha=1.0, zorder=10))
    ax.set_facecolor("black")
    ax.set_xlim(list(xlim))
    ax.set_ylim(list(ylim))
    ax.set_aspect("equal")

    cr = results["world"].cr
    if clean:
        ax.set_axis_off()
        savekw = dict(dpi=dpi, bbox_inches="tight", pad_inches=0)
    else:
        fig.colorbar(ax.images[0], ax=ax, label="Intensity" if panel != "pol" else None)
        ax.set_xlabel("Solar Radii")
        ax.set_ylabel("Solar Radii")
        ax.set_title(f"FLUX CR {cr}  {title}")
        plt.tight_layout()
        savekw = dict(dpi=dpi)

    if save:
        out = os.path.join(
            results["light_path"],
            f"cr{cr}_fluxlight_{METHOD}_{panel}_np{results['nxy']}"
            f"_fov{_val(results['fov']):g}_ell{_val(results.get('influence_length')):g}"
            f"{tag}_dpi{dpi}.png",
        )
        plt.savefig(out, **savekw)
        plt.close(fig)
        print(f"WROTE {out}")
        return out
    plt.show()


if __name__ == "__main__":
    a = sys.argv
    force = "--force" in a
    quadrant = "--quadrant" in a
    clean = "--clean" in a
    use_rhef = "--rhef" in a

    def opt(flag, default, cast=str):
        return cast(a[a.index(flag) + 1]) if flag in a else default

    panel = opt("--panel", "tB")
    npix = opt("--npix", 500, int)
    nz = opt("--nz", 500, int)
    fov = opt("--fov", 2.5, float)
    ell = opt("--ell", INFLUENCE_LENGTH, float)
    cmap_override = opt("--cmap", None)
    dpi = opt("--dpi", 600, int)

    print("\nLET THERE BE LIGHT (cr2193 re-render)\n", flush=True)
    results = run_or_load(WORLD_FILE, npix=npix, nz=nz, fov=fov,
                          influence_length=ell, force=force)

    # crop: explicit override > quadrant > full symmetric
    if any(f in a for f in ("--xmin", "--xmax", "--ymin", "--ymax")):
        xlim = (opt("--xmin", -fov, float), opt("--xmax", fov, float))
        ylim = (opt("--ymin", -fov, float), opt("--ymax", fov, float))
        tag = "_crop"
    elif quadrant:
        xlim, ylim, tag = (0, fov), (0, fov), "_quad"
    else:
        xlim = ylim = None
        tag = ""

    render_panel(results, panel=panel, xlim=xlim, ylim=ylim,
                 dpi=dpi, clean=clean, rhef=use_rhef,
                 cmap_override=cmap_override, tag=tag)
