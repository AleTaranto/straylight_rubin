#!/usr/bin/env python3
"""Genera una figura riepilogativa chiara (9_perche_evitare_rand.png) che mostra
perche' la modalita' `outward` e' preferibile a `random` su r0 (1.95-2.05 deg, mag<=5).
"""

import os
import sys
import time
import sqlite3

os.environ["RUBIN_SIM_DATA_DIR"] = "/sdf/data/rubin/shared/rubin_sim_data"
os.environ["OMP_NUM_THREADS"] = "1"

SIM_DIR = "/sdf/home/a/ataranto/straylight/L3_baffle/10yr_peter_sim"
DETAILER_DIR = os.path.abspath(
    os.path.join(SIM_DIR, "../sims_featureScheduler_runs5.3/technical/horseshoe")
)
sys.path.insert(0, DETAILER_DIR)

import numpy as np
import pandas as pd
import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial import cKDTree
from rubin_scheduler.utils import angular_separation, gnomonic_project_toxy
from horseshoe_detailer import HorseshoeAvoidanceDetailer

plt.rcParams.update({"figure.dpi": 150, "font.size": 9.5})

OUT_DIR = os.path.join(SIM_DIR, "vimag_figs")
os.makedirs(OUT_DIR, exist_ok=True)

BANDS = ["u", "g", "r", "i", "z", "y"]
FOV_DEG = 1.75
BASELINE_DB = (
    "/sdf/group/rubin/web_data/sim-data/sims_featureScheduler_runs5.3"
    "/baseline/baseline_v5.3.7_10yrs.db"
)
DB_OUT = os.path.join(SIM_DIR, "horseshoe_radius_0_mag_5_vimag_v5.3.7_10yrs.db")
DB_RND = os.path.join(SIM_DIR, "horseshoe_radius_0_mag_5_vimag_rand_v5.3.7_10yrs.db")

t0 = time.time()
cat_path = os.path.join(DETAILER_DIR, "bright_stars_lsst_mags.fits")
hsd = HorseshoeAvoidanceDetailer(catalog_path=cat_path)
magmat = np.column_stack([hsd.star_mags[b] for b in BANDS])
star_ra = np.degrees(hsd.star_ra_rad)
star_dec = np.degrees(hsd.star_dec_rad)

def load_all(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    df = pd.read_sql("select fieldRA, fieldDec, band from observations;", con)
    con.close()
    code = np.full(len(df), -1, dtype=np.int8)
    bvals = df["band"].values
    for j, b in enumerate(BANDS):
        code[bvals == b] = j
    return {
        "ra": df["fieldRA"].values.astype(np.float64),
        "dec": df["fieldDec"].values.astype(np.float64),
        "bcode": code,
    }

v_base = load_all(BASELINE_DB)
v_out = load_all(DB_OUT)
v_rnd = load_all(DB_RND)

# ------------------------------------------------------------------ Panel A: separazioni puntamenti
keep = np.where(np.nanmin(magmat, axis=1) <= 5.0)[0]
tree5 = cKDTree(hsd.xyz_stars[keep])
SEP_BINS = np.arange(1.75, 2.2501, 0.005)
sc = 0.5 * (SEP_BINS[1:] + SEP_BINS[:-1])

def sep_hist_le5(v, chunk=250_000):
    d_max = 2.0 * np.sin(np.radians(2.25) / 2.0)
    d_min = 2.0 * np.sin(np.radians(1.75) / 2.0)
    ra, dec = np.radians(v["ra"]), np.radians(v["dec"])
    h = np.zeros(len(SEP_BINS) - 1, dtype=np.int64)
    for start in range(0, len(ra), chunk):
        sl = slice(start, min(start + chunk, len(ra)))
        xyz = np.column_stack([
            np.cos(dec[sl]) * np.cos(ra[sl]),
            np.cos(dec[sl]) * np.sin(ra[sl]),
            np.sin(dec[sl]),
        ])
        lists = tree5.query_ball_point(xyz, r=d_max)
        lens = np.fromiter((len(l) for l in lists), int, len(lists))
        if lens.sum() == 0:
            continue
        flat = np.concatenate([l for l in lists if len(l)])
        owner = np.repeat(np.arange(len(lists)), lens)
        d = np.linalg.norm(hsd.xyz_stars[keep[flat]] - xyz[owner], axis=1)
        m = d >= d_min
        vi = owner[m] + start
        si = keep[flat[m]]
        mag = magmat[si, v["bcode"][vi]]
        ok = np.isfinite(mag) & (mag <= 5.0)
        sep = 2.0 * np.degrees(np.arcsin(np.clip(d[m][ok] / 2.0, 0, 1)))
        h += np.histogram(sep, bins=SEP_BINS)[0]
    return h.astype(float) / len(ra)

hb = sep_hist_le5(v_base)
ho = sep_hist_le5(v_out) / np.maximum(hb, 1e-12)
hr = sep_hist_le5(v_rnd) / np.maximum(hb, 1e-12)
print(f"Panel A pronto in {time.time() - t0:.1f} s")

# ------------------------------------------------------------------ Panel B: profilo radiale WFD r <= 5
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

def local_counts(ra0, dec0, v_ra, v_dec):
    sel = angular_separation(v_ra, v_dec, ra0, dec0) < HALF * np.sqrt(2) + FOV_DEG
    x, y = gnomonic_project_toxy(
        np.radians(v_ra[sel]), np.radians(v_dec[sel]),
        np.radians(ra0), np.radians(dec0),
    )
    x = np.degrees(x)
    y = np.degrees(y)
    counts = np.zeros((NG, NG), dtype=np.int32)
    r2 = FOV_DEG ** 2
    for xi, yi in zip(x, y):
        i0 = max(0, int((yi - FOV_DEG + HALF) / PIX))
        i1 = min(NG, int(np.ceil((yi + FOV_DEG + HALF) / PIX)))
        j0 = max(0, int((xi - FOV_DEG + HALF) / PIX))
        j1 = min(NG, int(np.ceil((xi + FOV_DEG + HALF) / PIX)))
        if i1 <= i0 or j1 <= j0:
            continue
        m = ((GRID[j0:j1][None, :] - xi) ** 2 + (GRID[i0:i1][:, None] - yi) ** 2) <= r2
        counts[i0:i1, j0:j1] += m
    return counts

def radial(img):
    vals = img.ravel()[_RGOOD].astype(float)
    ok = np.isfinite(vals)
    s = np.bincount(_RIBG[ok], weights=vals[ok], minlength=len(RAD_BINS) - 1)
    n = np.bincount(_RIBG[ok], minlength=len(RAD_BINS) - 1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)

j_r = BANDS.index("r")
rb = {k: (v["ra"][v["bcode"] == j_r], v["dec"][v["bcode"] == j_r])
      for k, v in [("b", v_base), ("o", v_out), ("r", v_rnd)]}

tree65 = cKDTree(hsd.xyz_stars[np.nanmin(magmat, axis=1) <= 6.5])
def isolated(ra_deg, dec_deg, rad_deg=1.0, max_neighbors=1):
    xyz = hp.ang2vec(ra_deg, dec_deg, lonlat=True)
    r = 2.0 * np.sin(np.radians(rad_deg) / 2.0)
    return tree65.query_ball_point(xyz, r=r, return_length=True) <= max_neighbors

cand = np.where((magmat[:, j_r] > 0.0) & (magmat[:, j_r] <= 5.0)
                & (star_dec < 15) & (star_dec > -72))[0]
cand = cand[isolated(star_ra[cand], star_dec[cand])]

profs_o, profs_r = [], []
ref_mask = (RAD_C >= 0.50) & (RAD_C <= 0.90)
for ra0, dec0 in zip(star_ra[cand], star_dec[cand]):
    cb = local_counts(ra0, dec0, *rb["b"])
    pcb = radial(cb)
    if np.nanmin(pcb) < 5:
        continue
    po = radial(local_counts(ra0, dec0, *rb["o"])) / pcb - 1.0
    pr = radial(local_counts(ra0, dec0, *rb["r"])) / pcb - 1.0
    profs_o.append(po - np.nanmean(po[ref_mask]))
    profs_r.append(pr - np.nanmean(pr[ref_mask]))

profs_o = np.array(profs_o)
profs_r = np.array(profs_r)
print(f"Panel B (N={len(profs_o)} stelle r<=5) pronto in {time.time() - t0:.1f} s")

# ------------------------------------------------------------------ Panel C: DDF vicino a stella (RA=6.6, Dec=-43.7)
# Trova la stella esatta vicino a RA=6.6, Dec=-43.7
idx_ddf = np.argmin(angular_separation(star_ra, star_dec, 6.6, -43.7))
ra_d, dec_d = star_ra[idx_ddf], star_dec[idx_ddf]
cb_d = local_counts(ra_d, dec_d, *rb["b"])
co_d = local_counts(ra_d, dec_d, *rb["o"])
cr_d = local_counts(ra_d, dec_d, *rb["r"])
rel_o = np.where(cb_d >= 20, co_d / np.maximum(cb_d, 1) - 1.0, np.nan)
rel_r = np.where(cb_d >= 20, cr_d / np.maximum(cb_d, 1) - 1.0, np.nan)

# ------------------------------------------------------------------ Figura composta
fig = plt.figure(figsize=(14.5, 4.6))
gs = GridSpec(1, 4, width_ratios=[1.15, 1.25, 1.0, 1.0], wspace=0.28)

# Panel A
axA = fig.add_subplot(gs[0, 0])
axA.plot(sc, ho, color="#2ca02c", lw=2.0, label="outward (margin 0.015°)")
axA.plot(sc, hr, color="#1f77b4", lw=1.8, ls="--", label="random (margin 0.050°)")
axA.axvspan(1.95, 2.05, color="0.85", alpha=0.6, label="anello proibito r0")
axA.axhline(1.0, color="k", lw=0.8)
axA.set_xlim(1.80, 2.20)
axA.set_xlabel("separazione visita-stella (deg)")
axA.set_ylabel("densita' visite / baseline")
axA.set_title("A. Spostamento puntamenti\n(random spinge in entrambe le direzioni)", fontsize=10)
axA.legend(fontsize=7.5, loc="upper left")
axA.grid(alpha=0.3)

# Panel B
axB = fig.add_subplot(gs[0, 1])
m = RAD_C <= 0.90
for arr, col, ls, lbl in [
    (profs_o, "#2ca02c", "-",  "outward (deficit singolo)"),
    (profs_r, "#1f77b4", "--", "random (dipolo +/-)"),
]:
    mean = np.nanmean(arr, axis=0)
    err = np.nanstd(arr, axis=0) / np.sqrt(len(arr))
    axB.plot(RAD_C[m], 100 * mean[m], color=col, ls=ls, lw=2.0, label=lbl)
    axB.fill_between(RAD_C[m], 100 * (mean[m] - err[m]), 100 * (mean[m] + err[m]),
                     color=col, alpha=0.18)
axB.axvspan(0.20, 0.35, color="#2ca02c", alpha=0.10)
axB.axhline(0, color="k", lw=0.8)
axB.set_xlim(0.0, 0.90)
axB.set_xlabel("distanza dalla stella (deg)")
axB.set_ylabel(r"$\Delta$N/N - riferimento (%)")
axB.set_title(f"B. Profilo coverage WFD (N={len(profs_o)} stelle r≤5)\n(random non cancella l'artifact)", fontsize=10)
axB.legend(fontsize=7.5, loc="lower right")
axB.grid(alpha=0.3)

# Panel C1 & C2: DDF zoom
axC1 = fig.add_subplot(gs[0, 2])
axC2 = fig.add_subplot(gs[0, 3], sharex=axC1, sharey=axC1)
for ax, img, ttl in [
    (axC1, rel_o, "C1. DDF vicino a stella: outward\n(shift coerente e compatto)"),
    (axC2, rel_r, "C2. DDF vicino a stella: random\n(alone >+15%, bordo degradato)"),
]:
    im = ax.imshow(100 * img, origin="lower", cmap="RdBu_r",
                   extent=[-HALF, HALF, -HALF, HALF], vmin=-15, vmax=15)
    ax.plot(0, 0, "k+", ms=7, mew=1.4)
    ax.set_xlim(-0.5, 4.1)
    ax.set_ylim(-2.8, 2.0)
    ax.set_xlabel("ΔRA (deg)")
    ax.set_title(ttl, fontsize=9.5)
axC1.set_ylabel("ΔDec (deg)")
plt.setp(axC2.get_yticklabels(), visible=False)
fig.colorbar(im, ax=[axC1, axC2], shrink=0.88, pad=0.02, label=r"$\Delta$N/N (%)")

fig.suptitle("Perche' outward e' preferibile a random (preset r0: 1.95–2.05°, mag ≤ 5)",
             fontsize=11.5, fontweight="bold", y=1.03)
out_path = os.path.join(OUT_DIR, "9_perche_evitare_rand.png")
plt.savefig(out_path, bbox_inches="tight")
plt.close()
print(f"Salvato {out_path} in {time.time() - t0:.1f} s")
