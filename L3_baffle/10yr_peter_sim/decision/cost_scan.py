"""Scansione del COSTO di coverage per anelli arbitrari, col modello diretto.

Il confronto run-vs-baseline costa ~73 min per banda (cella 26 del notebook) e
copre solo i due anelli simulati. Il modello geometrico diretto costa ~0.13 s
per stella per anello e copre QUALUNQUE anello, incluse configurazioni mai
simulate: e' quello che permette di rispondere alla domanda "quale (r, mag) e'
la migliore" senza lanciare nuove simulazioni FBS.

Metodo (identico a sez. 4a del notebook): si prendono i puntamenti della
baseline, si applica lo spostamento dominante del detailer
(sep_new = outer + escape_margin) e si confronta la copertura locale prima e
dopo. Stessa storia di scheduling, nessun caos: misura l'artifact puro.

Il risultato va moltiplicato per A_REAL, l'ampiezza realistica misurata sul
controllo positivo r1 (cella 41 del notebook): la survey vera produce circa
meta' dell'artifact geometrico, perche' lo scheduler insegue una profondita'
target e riempie parte del deficit nelle notti successive.

Uso:  setup_sitcom && python cost_scan.py        (default 30 stelle, bande r+u)
      N_FWD=12 BANDS_RUN=r python cost_scan.py   (giro veloce)
"""

import os
import sys
import time

os.environ.setdefault("RUBIN_SIM_DATA_DIR", "/sdf/data/rubin/shared/rubin_sim_data")

HERE = os.path.dirname(os.path.abspath(__file__))
DETAILER_DIR = os.path.abspath(
    os.path.join(HERE, "..", "..", "sims_featureScheduler_runs5.3",
                 "technical", "horseshoe")
)
sys.path.insert(0, DETAILER_DIR)

import sqlite3

import healpy as hp
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from rubin_scheduler.utils import (
    angular_separation,
    bearing,
    dest_latlon,
    gnomonic_project_toxy,
)

from horseshoe_detailer import HorseshoeAvoidanceDetailer

# ------------------------------------------------------------------ parametri
BANDS = ["u", "g", "r", "i", "z", "y"]
FOV_DEG = 1.75
ESCAPE_MARGIN = 0.015
SKY_DEG2 = 41252.96
MIN_COV = 20            # pixel con meno visite nella baseline: rapporto = rumore
MAG_CUT = 6.5           # per il test di isolamento delle stelle campione

# Ampiezza realistica dal controllo positivo r1, cella 41 del notebook.
A_REAL = 0.536

N_FWD = int(os.environ.get("N_FWD", 30))
BANDS_RUN = os.environ.get("BANDS_RUN", "r,u").split(",")

BASELINE_DB = (
    "/sdf/group/rubin/web_data/sim-data/sims_featureScheduler_runs5.3"
    "/baseline/baseline_v5.3.7_10yrs.db"
)

# Anelli da confrontare. I primi tre calibrano il modello contro il notebook;
# gli altri sono le configurazioni suggerite dal dato empirico (meccanismo in
# 2.00-2.10 con bordo netto a 2.00) e una scansione in larghezza.
ANNULI = {
    # --- gia' simulati o nominali: servono da calibrazione
    "nominale 1.995-2.025": (1.995, 2.025),
    "r0  1.95-2.05": (1.95, 2.05),
    "r1  1.90-2.10": (1.90, 2.10),
    # --- candidati guidati dal dato empirico
    "emp strict 2.00-2.05": (2.000, 2.050),
    "emp 1.99-2.06": (1.990, 2.060),
    "emp full 1.99-2.11": (1.990, 2.110),
    "emp wide 1.98-2.12": (1.980, 2.120),
    # --- scansione in larghezza a centro fisso 2.05 (il centro del meccanismo)
    "w0.04 2.03-2.07": (2.030, 2.070),
    "w0.08 2.01-2.09": (2.010, 2.090),
    "w0.16 1.97-2.13": (1.970, 2.130),
}

# ------------------------------------------------------------- griglia locale
HALF = 4.2
PIX = 0.025
NG = int(round(2 * HALF / PIX))
GRID = -HALF + (np.arange(NG) + 0.5) * PIX
_GX, _GY = np.meshgrid(GRID, GRID)
RMAP = np.hypot(_GX, _GY)
RAD_BINS = np.arange(0.0, HALF + 1e-9, 0.02)
_RIB = np.digitize(RMAP.ravel(), RAD_BINS) - 1
_RGOOD = (_RIB >= 0) & (_RIB < len(RAD_BINS) - 1)
_RIBG = _RIB[_RGOOD]
RAD_C = 0.5 * (RAD_BINS[1:] + RAD_BINS[:-1])


def local_maps(ra0, dec0, v):
    """Conteggi e flusso coadd su una griglia tangente centrata su (ra0, dec0)."""
    sel = angular_separation(v["ra"], v["dec"], ra0, dec0) < HALF * np.sqrt(2) + FOV_DEG
    x, y = gnomonic_project_toxy(np.radians(v["ra"][sel]), np.radians(v["dec"][sel]),
                                 np.radians(ra0), np.radians(dec0))
    x = np.degrees(x)
    y = np.degrees(y)
    f = 10.0 ** (0.8 * v["m5"][sel])
    counts = np.zeros((NG, NG), dtype=np.int32)
    flux = np.zeros((NG, NG))
    r2 = FOV_DEG ** 2
    for xi, yi, fi in zip(x, y, f):
        i0 = max(0, int((yi - FOV_DEG + HALF) / PIX))
        i1 = min(NG, int(np.ceil((yi + FOV_DEG + HALF) / PIX)))
        j0 = max(0, int((xi - FOV_DEG + HALF) / PIX))
        j1 = min(NG, int(np.ceil((xi + FOV_DEG + HALF) / PIX)))
        if i1 <= i0 or j1 <= j0:
            continue
        m = ((GRID[j0:j1][None, :] - xi) ** 2
             + (GRID[i0:i1][:, None] - yi) ** 2) <= r2
        counts[i0:i1, j0:j1] += m
        flux[i0:i1, j0:j1] += m * fi
    return counts, flux


def radial(img):
    vals = img.ravel()[_RGOOD].astype(float)
    ok = np.isfinite(vals)
    s = np.bincount(_RIBG[ok], weights=vals[ok], minlength=len(RAD_BINS) - 1)
    n = np.bincount(_RIBG[ok], minlength=len(RAD_BINS) - 1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def coadd(flux):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.25 * np.log10(np.where(flux > 0, flux, np.nan))


def forward_nudge(ra_deg, dec_deg, s_ra, s_dec, inner, outer,
                  margin=ESCAPE_MARGIN):
    """Spostamento dominante del detailer: la stella finisce a outer + margin."""
    sep = angular_separation(ra_deg, dec_deg, s_ra, s_dec)
    m = (sep >= inner) & (sep <= outer)
    ra_out, dec_out = ra_deg.copy(), dec_deg.copy()
    if m.sum():
        b = bearing(np.radians(ra_deg[m]), np.radians(dec_deg[m]),
                    np.radians(s_ra), np.radians(s_dec))
        d = np.radians(outer - sep[m] + margin)
        lat, lon = dest_latlon(d, b + np.pi,
                               np.radians(dec_deg[m]), np.radians(ra_deg[m]))
        ra_out[m] = np.degrees(lon) % 360.0
        dec_out[m] = np.degrees(lat)
    return ra_out, dec_out, int(m.sum())


def main():
    t0 = time.time()

    # ------------------------------------------------------------- catalogo
    hsd = HorseshoeAvoidanceDetailer()
    magmat = np.column_stack([hsd.star_mags[b] for b in BANDS])
    vmag = np.asarray(hsd.star_mags["V"], dtype=float)
    star_ra = np.degrees(hsd.star_ra_rad)
    star_dec = np.degrees(hsd.star_dec_rad)
    print("catalogo: %d stelle" % len(star_ra))

    # Stelle protette in funzione del limite, in V (la stessa unita' del dato
    # empirico) e nelle bande LSST. Il detailer applica il limite nella banda
    # di osservazione, quindi i due conteggi non coincidono.
    nprot_V = {m: int(np.sum(vmag <= m)) for m in (2, 3, 4, 5, 6)}
    print("stelle con V <= m:", nprot_V)

    # --------------------------------------------------------- puntamenti
    con = sqlite3.connect("file:%s?mode=ro" % BASELINE_DB, uri=True)
    df = pd.read_sql(
        "select fieldRA, fieldDec, band, fiveSigmaDepth from observations;", con)
    con.close()
    print("baseline: %d visite, %.0f s" % (len(df), time.time() - t0))

    tree65 = cKDTree(hsd.xyz_stars[np.nanmin(magmat, axis=1) <= MAG_CUT])

    def isolated(ra_deg, dec_deg, rad_deg, max_neighbors):
        xyz = hp.ang2vec(ra_deg, dec_deg, lonlat=True)
        r = 2.0 * np.sin(np.radians(rad_deg) / 2.0)
        return tree65.query_ball_point(xyz, r=r, return_length=True) <= max_neighbors

    rng = np.random.default_rng(42)
    rows = []
    profiles = {}
    maps2d = {}

    for b in BANDS_RUN:
        j = BANDS.index(b)
        sub = df[df["band"] == b]
        vb = {"ra": sub["fieldRA"].values.astype(np.float64),
              "dec": sub["fieldDec"].values.astype(np.float64),
              "m5": sub["fiveSigmaDepth"].values.astype(np.float64)}
        print("\nbanda %s: %d visite" % (b, len(vb["ra"])))

        # campione: stelle brillanti isolate nel cielo osservabile
        cand = np.where((magmat[:, j] <= 4.0) & (star_dec < 15)
                        & (star_dec > -72))[0]
        cand = cand[isolated(star_ra[cand], star_dec[cand], 1.0, 1)]
        pick = rng.choice(cand, size=min(N_FWD, len(cand)), replace=False)
        print("  %d candidate isolate, %d usate" % (len(cand), len(pick)))

        acc_p = {k: [] for k in ANNULI}
        acc_m = {k: [] for k in ANNULI}
        acc_2d = {k: np.zeros((NG, NG)) for k in ANNULI}
        acc_2dn = {k: np.zeros((NG, NG)) for k in ANNULI}
        moved = {k: [] for k in ANNULI}
        nused = 0

        for ra0, dec0 in zip(star_ra[pick], star_dec[pick]):
            c0, f0 = local_maps(ra0, dec0, vb)
            p0 = radial(c0)
            if np.nanmin(p0) < 5:
                continue            # bordo della survey: rapporti instabili
            pm0 = radial(coadd(f0))
            nused += 1
            for k, (inner, outer) in ANNULI.items():
                ra_n, dec_n, nmoved = forward_nudge(vb["ra"], vb["dec"],
                                                    ra0, dec0, inner, outer)
                c1, f1 = local_maps(ra0, dec0,
                                    {"ra": ra_n, "dec": dec_n, "m5": vb["m5"]})
                acc_p[k].append(radial(c1) / p0 - 1.0)
                acc_m[k].append(radial(coadd(f1)) - pm0)
                rel = np.where(c0 >= MIN_COV, c1 / np.maximum(c0, 1) - 1.0, np.nan)
                acc_2d[k] += np.nan_to_num(rel)
                acc_2dn[k] += np.isfinite(rel)
                moved[k].append(nmoved)
        print("  %d stelle usate, %.0f s" % (nused, time.time() - t0))

        for k, (inner, outer) in ANNULI.items():
            prof = np.nanmean(np.array(acc_p[k]), axis=0)
            profm = np.nanmean(np.array(acc_m[k]), axis=0)
            img = np.where(acc_2dn[k] > 0, acc_2d[k] / np.maximum(acc_2dn[k], 1),
                           np.nan)
            profiles[(b, k)] = (prof, profm)
            maps2d[(b, k)] = img

            # picco del deficit e dell'eccesso ai raggi PREVISTI dalla geometria
            d_lo, d_hi = inner - FOV_DEG, outer + ESCAPE_MARGIN - FOV_DEG
            e_lo, e_hi = inner + FOV_DEG, outer + ESCAPE_MARGIN + FOV_DEG
            md = (RAD_C >= d_lo - 0.02) & (RAD_C <= d_hi + 0.02)
            me = (RAD_C >= e_lo - 0.02) & (RAD_C <= e_hi + 0.02)
            pk_def = float(np.nanmin(prof[md])) if md.any() else np.nan
            pk_exc = float(np.nanmax(prof[me])) if me.any() else np.nan
            pk_m = float(np.nanmin(profm[md])) if md.any() else np.nan

            # aree, scalate all'ampiezza realistica
            area = {}
            for thr in (0.005, 0.01, 0.02):
                area[thr] = PIX ** 2 * int(np.nansum(np.abs(A_REAL * img) > thr))

            rows.append({
                "banda": b, "anello": k, "inner": inner, "outer": outer,
                "larghezza": round(outer - inner, 4),
                "N stelle": nused,
                "visite spostate / stella": float(np.mean(moved[k])),
                "picco deficit geom (%)": 100 * pk_def,
                "picco eccesso geom (%)": 100 * pk_exc,
                "picco deficit reale (%)": 100 * A_REAL * pk_def,
                "picco m5 geom (mmag)": 1000 * pk_m,
                "picco m5 reale (mmag)": 1000 * A_REAL * pk_m,
                "area >0.5% (deg2)": area[0.005],
                "area >1% (deg2)": area[0.01],
                "area >2% (deg2)": area[0.02],
            })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, "cost_scan.csv"), index=False)
    np.savez_compressed(
        os.path.join(HERE, "cost_scan.npz"),
        rad_c=RAD_C,
        nprot_V=np.array([[m, nprot_V[m]] for m in sorted(nprot_V)]),
        vmag=vmag,
        a_real=A_REAL,
        **{"prof__%s__%s" % (b, k): profiles[(b, k)][0] for b, k in profiles},
        **{"profm__%s__%s" % (b, k): profiles[(b, k)][1] for b, k in profiles},
        **{"map__%s__%s" % (b, k): maps2d[(b, k)].astype(np.float32)
           for b, k in maps2d},
    )
    pd.set_option("display.width", 250)
    print("\n" + out.round(3).to_string(index=False))
    print("\nscritto cost_scan.csv e cost_scan.npz, %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
