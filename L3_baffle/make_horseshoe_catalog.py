"""Build the bright-star catalogue used by the horseshoe detailer, with the LSST
band magnitudes precomputed with the "redcolor" model of
zemax_geometry/horseshoe_star_mags.ipynb.

Why precompute: the detailer runs inside the scheduler simulation (Peter's
sims_featureScheduler_runs5.3 env), where neither the_monster colour-term yaml
files nor the Hipparcos FITS are available. Writing the final mag_<band>
columns into the FITS keeps the detailer free of new dependencies: it just
reads them (and falls back to its old B-V relations if they are missing).

Magnitude model (per star)
--------------------------
* Hipparcos I/239 (V, B-V, Cousins V-I; complete to V~7.3) is the master list.
  YBSC stars without a Hipparcos counterpart within 15" are appended with
  V-I = NaN (so they get the B-V model).
* U-B comes from the YBSC cross-match (Hipparcos has none).
* DES-like g,r,i,z,y,u from the B-V relations of horseshoe_detailer.py;
  r,i,z are replaced, where V-I is available, by
      I_C = V - (V-I),  (R-I)_C = 0.48 (V-I),
      i = I_C + 0.251 (R-I) + 0.325,  r = i + 0.988 (R-I) - 0.221,
      z = i - 0.580 (R-I) + 0.149          (Jordi, Grebel & Ammon 2006, Pop. I)
* g,r,i,z,y then go through the the_monster DES->ComCam colour-term splines
  (same helpers as L3_baffle/DES_to_LSST.py); colours outside the spline range
  keep the uncorrected value.

Only stars with min(mag_u..mag_y, V) <= MAG_KEEP are written, so the same file
supports any mag_limit up to MAG_KEEP.

Usage (from the straylight repo root):
    setup_sitcom >/dev/null 2>&1
    python L3_baffle/make_horseshoe_catalog.py [--out PATH] [--mag-keep 7.0]
"""

import argparse
import os
import sys
import warnings

import numpy as np
import yaml
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
import astropy.units as u

from scipy.interpolate import make_interp_spline

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class dl:
    """Same math as L3_baffle/DES_to_LSST.py (ab_mag_to_njy, njy_to_ab_mag,
    apply_colorterms), inlined so the builder also runs on python < 3.10
    (DES_to_LSST uses `match`) and without network."""

    @staticmethod
    def ab_mag_to_njy(mags):
        return (np.asarray(mags, float) * u.ABmag).to(u.nJy).value

    @staticmethod
    def njy_to_ab_mag(flux):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (np.asarray(flux, float) * u.nJy).to(u.ABmag).value

    @staticmethod
    def apply_colorterms(f1, f2, f, ct):
        color = dl.njy_to_ab_mag(f1) - dl.njy_to_ab_mag(f2)
        spl = make_interp_spline(ct["nodes"], ct["spline_values"])
        model = np.asarray(f, float) * np.asarray(spl(color))
        model -= ct["flux_offset"]
        bad = (color < ct["nodes"][0]) | (color > ct["nodes"][-1]) | ~np.isfinite(color)
        model[bad] = np.nan
        return model

    @staticmethod
    def get_colorterm_spline(stem, band):
        sys.path.insert(0, ROOT)
        from L3_baffle import DES_to_LSST as _dl  # needs python >= 3.10 + network
        return _dl.get_colorterm_spline(stem, band)

HIP = os.path.join(ROOT, "data", "catalogs", "hip_main_v12.fits")
YBSC = os.path.join(ROOT, "L3_baffle", "ybsc_v5.fits")
CT_DIR = os.path.join(ROOT, "data", "catalogs", "colorterms")
DEFAULT_OUT = os.path.join(ROOT, "L3_baffle", "sims_featureScheduler_runs5.3", "technical",
                           "horseshoe", "bright_stars_lsst_mags.fits")
K_RI = 0.48
BANDS = "ugrizy"
BMV_COEF = {"r": (-0.543, 0.128), "i": (-1.04, 0.312),
            "z": (-1.302, 0.417), "y": (-1.416, 0.504)}


def bmv_model(V, BV, UB):
    """The B-V relations already in horseshoe_detailer.py (fallback: V)."""
    out = {}
    g = V.copy()
    m1 = (BV > -0.2) & (BV <= 0.4)
    m2 = (BV > 0.4) & (BV <= 2.2)
    g[m1] = V[m1] + 0.552 * BV[m1] - 0.099
    g[m2] = V[m2] + 0.493 * BV[m2] - 0.067
    out["g"] = g
    m = (BV > -0.2) & (BV <= 2.2)
    for b, (a, c) in BMV_COEF.items():
        mb = V.copy()
        mb[m] = V[m] + a * BV[m] + c
        out[b] = mb
    um = V.copy()
    mu = np.isfinite(BV) & np.isfinite(UB)
    um[mu] = V[mu] + BV[mu] + UB[mu] - 0.7
    out["u"] = um
    return out


def redcolor(V, BV, UB, VI, k=K_RI):
    out = bmv_model(V, BV, UB)
    ok = np.isfinite(VI)
    ic = V - VI
    ri = k * VI
    i = ic + 0.251 * ri + 0.325
    r = i + 0.988 * ri - 0.221
    z = i - 0.580 * ri + 0.149
    for b, mb in (("r", r), ("i", i), ("z", z)):
        out[b] = np.where(ok, mb, out[b])
    return out, ok


def load_colorterms():
    ct = {}
    for b in "grizy":
        f = os.path.join(CT_DIR, "Monster_to_ComCam_band_%s.yaml" % b)
        if os.path.exists(f):
            ct[b] = yaml.safe_load(open(f))
        else:  # needs network
            ct[b] = dl.get_colorterm_spline("Monster_to_ComCam_band", b)
            os.makedirs(CT_DIR, exist_ok=True)
            with open(f, "w") as fh:
                yaml.safe_dump(ct[b], fh)
    return ct


def apply_colorterms(des):
    ct = load_colorterms()
    f = {b: dl.ab_mag_to_njy(des[b]) for b in "grizy"}
    out = dict(des)
    applied = {}
    for b in "grizy":
        c1, c2 = ("g", "i") if b in "gri" else ("i", "z")
        m = dl.njy_to_ab_mag(dl.apply_colorterms(f[c1], f[c2], f[b], ct[b]))
        applied[b] = np.isfinite(m)
        out[b] = np.where(applied[b], m, des[b])
    return out, applied


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--mag-keep", type=float, default=7.0,
                    help="keep stars with min band magnitude <= this (default 7)")
    args = ap.parse_args()

    # --- Hipparcos -----------------------------------------------------------
    h = fits.open(HIP)[1].data
    ok = np.isfinite(h["_RA.icrs"]) & np.isfinite(h["_DE.icrs"]) & np.isfinite(h["Vmag"])
    ra_h = np.asarray(h["_RA.icrs"][ok], float)
    de_h = np.asarray(h["_DE.icrs"][ok], float)
    V_h = np.asarray(h["Vmag"][ok], float)
    BV_h = np.asarray(h["B-V"][ok], float)
    VI_h = np.asarray(h["V-I"][ok], float)
    id_h = np.array(["HIP%d" % x for x in h["HIP"][ok]])

    # --- YBSC: U-B, names, and stars missing from Hipparcos ------------------
    y = fits.open(YBSC)[1].data
    oky = np.isfinite(y["coord_ra"]) & np.isfinite(y["coord_dec"]) & np.isfinite(y["Vmag"])
    ra_y = np.asarray(y["coord_ra"][oky], float)
    de_y = np.asarray(y["coord_dec"][oky], float)
    V_y = np.asarray(y["Vmag"][oky], float)
    BV_y = np.asarray(y["B-V"][oky], float)
    UB_y = np.asarray(y["U-B"][oky], float)
    name_y = np.array([str(x).strip() for x in y["Name"][oky]])
    hr_y = np.array(["HR%d" % x for x in y["HR"][oky]])

    sc_h = SkyCoord(ra_h * u.deg, de_h * u.deg)
    sc_y = SkyCoord(ra_y * u.deg, de_y * u.deg)
    idx, sep, _ = sc_h.match_to_catalog_sky(sc_y)
    # accept the match only if positions agree and V is compatible (avoid
    # attaching a primary's U-B to a faint companion)
    mt = (sep.arcsec < 15) & (np.abs(V_h - V_y[idx]) < 0.5)
    UB_h = np.where(mt, UB_y[idx], np.nan)
    name_h = np.where(mt, name_y[idx], "")
    hr_h = np.where(mt, hr_y[idx], "")

    matched_y = np.zeros(len(ra_y), bool)
    matched_y[idx[mt]] = True
    # a YBSC star counts as present if any Hipparcos star lies within 15"
    idx2, sep2, _ = sc_y.match_to_catalog_sky(sc_h)
    missing = ~matched_y & (sep2.arcsec > 15)

    ra = np.concatenate([ra_h, ra_y[missing]])
    de = np.concatenate([de_h, de_y[missing]])
    V = np.concatenate([V_h, V_y[missing]])
    BV = np.concatenate([BV_h, BV_y[missing]])
    UB = np.concatenate([UB_h, UB_y[missing]])
    VI = np.concatenate([VI_h, np.full(missing.sum(), np.nan)])
    sid = np.concatenate([id_h, hr_y[missing]])
    hr = np.concatenate([hr_h, hr_y[missing]])
    name = np.concatenate([name_h, name_y[missing]])
    src = np.concatenate([np.full(len(ra_h), "HIP"), np.full(missing.sum(), "YBSC")])

    des, vi_used = redcolor(V, BV, UB, VI)
    lsst, applied = apply_colorterms(des)

    mags = {b: np.asarray(lsst[b], float) for b in BANDS}
    mmin = np.nanmin(np.vstack([V] + [mags[b] for b in BANDS]), axis=0)
    keep = mmin <= args.mag_keep

    t = Table()
    t["coord_ra"] = ra[keep]
    t["coord_dec"] = de[keep]
    t["star_id"] = sid[keep]
    t["HR"] = hr[keep]
    t["Name"] = name[keep]
    t["source"] = src[keep]
    t["Vmag"] = V[keep]
    t["B-V"] = BV[keep]
    t["U-B"] = UB[keep]
    t["V-I"] = VI[keep]
    for b in BANDS:
        t["mag_%s" % b] = mags[b][keep]
    t["vi_used"] = vi_used[keep]
    t["vi_extrap"] = (vi_used & (VI > 1.7))[keep]
    for b in "grizy":
        t["ct_applied_%s" % b] = applied[b][keep]
    t.meta["MAGMODEL"] = "redcolor+monster"
    t.meta["K_RI"] = K_RI
    t.meta["MAGKEEP"] = args.mag_keep
    t.meta["COMMENT"] = ["Built by straylight/L3_baffle/make_horseshoe_catalog.py",
                         "mag_<band>: LSST(ComCam-like) AB mags, see docstring of the builder"]
    t.write(args.out, overwrite=True)

    print("Hipparcos stars: %d ; YBSC-only appended: %d" % (len(ra_h), missing.sum()))
    print("written %d stars (min band mag <= %.1f) -> %s" % (keep.sum(), args.mag_keep, args.out))
    for lim in (4.0, 5.0, 6.0):
        print("  mag_limit %.1f:" % lim, "  ".join("%s %d" % (b, (mags[b][keep] <= lim).sum())
                                               for b in BANDS))


if __name__ == "__main__":
    main()
