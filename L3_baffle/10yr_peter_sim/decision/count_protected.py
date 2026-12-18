"""Quante stelle protegge `mag_limit = 5` con il modello di magnitudine attuale
del detailer (B-V lineare) e con il modello "redcolor" del notebook
zemax_geometry/horseshoe_star_mags.ipynb (r,i,z da V-I Cousins di Hipparcos +
Jordi 2006, poi colour terms the_monster DES->ComCam).

Serve a dimensionare il nuovo catalogo del detailer: con il modello redcolor
una gigante rossa puo' avere i <= 5 con V > 6.5, cioe' fuori dallo YBSC.

Uso: setup_sitcom && python L3_baffle/10yr_peter_sim/decision/count_protected.py
(dalla radice del repo: importa L3_baffle.DES_to_LSST e legge data/catalogs/).
"""

import os
import sys
import warnings

import numpy as np
import yaml
from astropy.io import fits

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
try:
    from L3_baffle import DES_to_LSST as dl  # noqa: E402
except SyntaxError:  # python < 3.10: same helpers, inlined in the catalogue builder
    sys.path.insert(0, os.path.join(ROOT, "L3_baffle"))
    from make_horseshoe_catalog import dl  # noqa: E402

HIP = os.path.join(ROOT, "data", "catalogs", "hip_main_v12.fits")
CT_DIR = os.path.join(ROOT, "data", "catalogs", "colorterms")
LIM = float(os.environ.get("LIM", 5.0))
BAND_COEF = {"r": (-0.543, 0.128), "i": (-1.04, 0.312),
             "z": (-1.302, 0.417), "y": (-1.416, 0.504)}


def bmv_model(V, BV):
    """Il modello in produzione nel detailer: lineare in B-V, fallback a V."""
    out = {"V": V}
    g = V.copy()
    m1 = (BV > -0.2) & (BV <= 0.4)
    m2 = (BV > 0.4) & (BV <= 2.2)
    g[m1] = V[m1] + 0.552 * BV[m1] - 0.099
    g[m2] = V[m2] + 0.493 * BV[m2] - 0.067
    out["g"] = g
    m = (BV > -0.2) & (BV <= 2.2)
    for b, (a, c) in BAND_COEF.items():
        mb = V.copy()
        mb[m] = V[m] + a * BV[m] + c
        out[b] = mb
    return out


def redcolor(V, BV, VI, k=0.48):
    """r,i,z da I_C = V - (V-I), (R-I)_C = k (V-I), relazioni Jordi+2006 Pop. I."""
    out = bmv_model(V, BV)
    okv = np.isfinite(VI)
    ic = V - VI
    ri = k * VI
    i = ic + 0.251 * ri + 0.325
    r = i + 0.988 * ri - 0.221
    z = i - 0.580 * ri + 0.149
    for b, mb in (("r", r), ("i", i), ("z", z)):
        out[b] = np.where(okv, mb, out[b])
    return out


def colorterms(des):
    ct = {b: yaml.safe_load(open(os.path.join(CT_DIR, "Monster_to_ComCam_band_%s.yaml" % b)))
          for b in "grizy"}
    f = {b: dl.ab_mag_to_njy(des[b]) for b in "grizy"}
    out = dict(des)
    for b in "grizy":
        c1, c2 = ("g", "i") if b in "gri" else ("i", "z")
        m = dl.njy_to_ab_mag(dl.apply_colorterms(f[c1], f[c2], f[b], ct[b]))
        out[b] = np.where(np.isfinite(m), m, des[b])
    return out


def main():
    d = fits.open(HIP)[1].data
    ok = np.isfinite(d["_RA.icrs"]) & np.isfinite(d["Vmag"])
    V = np.asarray(d["Vmag"][ok], float)
    BV = np.asarray(d["B-V"][ok], float)
    VI = np.asarray(d["V-I"][ok], float)
    dec = np.asarray(d["_DE.icrs"][ok], float)
    obs = (dec < 15) & (dec > -72)
    print("Hipparcos: %d stelle, %d nel cielo osservabile (dec -72..15)" % (len(V), obs.sum()))

    A0 = bmv_model(V, BV)                  # produzione
    A = colorterms(bmv_model(V, BV))       # stesso modello + colour terms (confronto omogeneo)
    B = colorterms(redcolor(V, BV, VI))    # modello del notebook

    print("\nstelle con m_band <= %.1f nel cielo osservabile:" % LIM)
    print("%-5s %12s %12s %12s   %s" % ("banda", "bmv (prod.)", "bmv+ct", "redcolor+ct",
                                         "di cui V>6.5 (fuori YBSC)"))
    for b in "grizy":
        a0 = (A0[b] <= LIM) & obs
        a = (A[b] <= LIM) & obs
        bb = (B[b] <= LIM) & obs
        print("%-5s %12d %12d %12d   %d" % (b, a0.sum(), a.sum(), bb.sum(), (bb & (V > 6.5)).sum()))

    anyb = np.any([B[b] <= LIM for b in "grizy"], axis=0) & obs
    print("\nunione grizy, redcolor+ct: %d stelle; con V>6.5: %d; con V>8: %d"
          % (anyb.sum(), (anyb & (V > 6.5)).sum(), (anyb & (V > 8)).sum()))
    anyb2 = np.any([B[b] <= LIM + 0.5 for b in "grizy"], axis=0)
    print("V massimo fra le stelle con qualche m_band <= %.1f: %.2f (n=%d)"
          % (LIM + 0.5, V[anyb2].max(), anyb2.sum()))
    for vmax in (7, 8, 9, 10):
        print("  stelle Hipparcos con V <= %d: %d" % (vmax, (V <= vmax).sum()))

    sel = (B["i"] <= LIM) & obs & np.isfinite(VI)
    dm = A0["i"][sel] - B["i"][sel]
    print("\nbanda i, stelle protette (redcolor): bmv - redcolor  mediana %.2f, 90mo pct %.2f, max %.2f mag"
          % (np.median(dm), np.percentile(dm, 90), dm.max()))
    # stelle che cambiano stato alla soglia
    for b in "rizy":
        gained = (B[b] <= LIM) & (A0[b] > LIM) & obs
        lost = (B[b] > LIM) & (A0[b] <= LIM) & obs
        print("banda %s: entrano %d stelle, escono %d" % (b, gained.sum(), lost.sum()))


if __name__ == "__main__":
    main()
