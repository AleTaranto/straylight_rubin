#!/usr/bin/env python3
"""Genera i cutout 2D impilati (come cella 36 di comp_near_bright.ipynb) + zoom 1 deg
+ esempi su singole stelle per i nuovi database `vimag` in banda r.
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
import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from rubin_scheduler.utils import angular_separation, gnomonic_project_toxy
from horseshoe_detailer import HorseshoeAvoidanceDetailer

plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

OUT_DIR = os.path.join(SIM_DIR, "vimag_figs")
os.makedirs(OUT_DIR, exist_ok=True)

BANDS = ["u", "g", "r", "i", "z", "y"]
FOV_DEG = 1.75
BASELINE_DB = (
    "/sdf/group/rubin/web_data/sim-data/sims_featureScheduler_runs5.3"
    "/baseline/baseline_v5.3.7_10yrs.db"
)

RUNS = {
    "baseline":     BASELINE_DB,
    "r0 m5 vimag":  os.path.join(SIM_DIR, "horseshoe_radius_0_mag_5_vimag_v5.3.7_10yrs.db"),
    "r0 m5 rand":   os.path.join(SIM_DIR, "horseshoe_radius_0_mag_5_vimag_rand_v5.3.7_10yrs.db"),
    "r1 m5 vimag":  os.path.join(SIM_DIR, "horseshoe_radius_1_mag_5_vimag_v5.3.7_10yrs.db"),
    "r1 m5 rand":   os.path.join(SIM_DIR, "horseshoe_radius_1_mag_5_vimag_rand_v5.3.7_10yrs.db"),
}
CONFIGS = ["r0 m5 vimag", "r0 m5 rand", "r1 m5 vimag", "r1 m5 rand"]

t0 = time.time()
cat_path = os.path.join(DETAILER_DIR, "bright_stars_lsst_mags.fits")
hsd = HorseshoeAvoidanceDetailer(catalog_path=cat_path)
magmat = np.column_stack([hsd.star_mags[b] for b in BANDS])
star_ra = np.degrees(hsd.star_ra_rad)
star_dec = np.degrees(hsd.star_dec_rad)

def load_r(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    import pandas as pd
    df = pd.read_sql(
        "select fieldRA, fieldDec from observations where band='r';",
        con,
    )
    con.close()
    return {
        "ra": df["fieldRA"].values.astype(np.float64),
        "dec": df["fieldDec"].values.astype(np.float64),
    }

rsub = {k: load_r(p) for k, p in RUNS.items()}
print(f"DB caricati in {time.time() - t0:.1f} s")

HALF = 4.2
PIX = 0.025
NG = int(round(2 * HALF / PIX))
GRID = -HALF + (np.arange(NG) + 0.5) * PIX
MIN_COV = 20
HP_WIN = 31

def local_counts(ra0, dec0, v):
    sel = angular_separation(v["ra"], v["dec"], ra0, dec0) < HALF * np.sqrt(2) + FOV_DEG
    x, y = gnomonic_project_toxy(
        np.radians(v["ra"][sel]), np.radians(v["dec"][sel]),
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

# Stessi campioni di analyze_vimag_r.py (seed 42)
rng = np.random.default_rng(42)
tree65 = cKDTree(hsd.xyz_stars[np.nanmin(magmat, axis=1) <= 6.5])

def isolated(ra_deg, dec_deg, rad_deg, max_neighbors):
    xyz = hp.ang2vec(ra_deg, dec_deg, lonlat=True)
    r = 2.0 * np.sin(np.radians(rad_deg) / 2.0)
    return tree65.query_ball_point(xyz, r=r, return_length=True) <= max_neighbors

j_r = BANDS.index("r")
samples = {}
for lo, hi in [(0.0, 4.0), (4.0, 5.0)]:
    cand = np.where((magmat[:, j_r] > lo) & (magmat[:, j_r] <= hi)
                    & (star_dec < 15) & (star_dec > -72))[0]
    cand = cand[isolated(star_ra[cand], star_dec[cand], 1.0, 1)]
    pick = rng.choice(cand, size=min(1200, len(cand)), replace=False)
    samples[f"r {lo:g}-{hi:g}"] = (star_ra[pick], star_dec[pick])

# skip r 5-6 draw to keep exact same CONTROL as analyze_vimag_r.py
cand56 = np.where((magmat[:, j_r] > 5.0) & (magmat[:, j_r] <= 6.0)
                  & (star_dec < 15) & (star_dec > -72))[0]
cand56 = cand56[isolated(star_ra[cand56], star_dec[cand56], 1.0, 1)]
_ = rng.choice(cand56, size=min(1200, len(cand56)), replace=False)

ref_dec = samples["r 0-4"][1]
cra, cdec = [], []
while len(cra) < 200:
    ra_t = rng.uniform(0, 360, 400)
    dec_t = rng.choice(ref_dec, 400) + rng.uniform(-1.5, 1.5, 400)
    ok = isolated(ra_t, dec_t, 2.5, 0)
    cra += list(ra_t[ok])
    cdec += list(dec_t[ok])
samples["controllo"] = (np.array(cra[:200]), np.array(cdec[:200]))

stack2d = {s: {c: np.zeros((NG, NG)) for c in CONFIGS} for s in samples}
stack2d_n = {s: {c: np.zeros((NG, NG)) for c in CONFIGS} for s in samples}
n_used = {s: 0 for s in samples}
single_examples = []

for sname, (sra, sdec) in samples.items():
    for idx, (ra0, dec0) in enumerate(zip(sra, sdec)):
        cb = local_counts(ra0, dec0, rsub["baseline"])
        if cb.mean() < 5:
            continue
        n_used[sname] += 1
        ex = {"sname": sname, "ra": ra0, "dec": dec0, "maps": {}} if (sname == "r 0-4" and len(single_examples) < 2 and cb.min() >= MIN_COV) else None
        for c in CONFIGS:
            cc = local_counts(ra0, dec0, rsub[c])
            rel = np.where(cb >= MIN_COV, cc / np.maximum(cb, 1) - 1.0, np.nan)
            stack2d[sname][c] += np.nan_to_num(rel)
            stack2d_n[sname][c] += np.isfinite(rel)
            if ex is not None:
                ex["maps"][c] = rel
        if ex is not None:
            single_examples.append(ex)
    print(f"Stack {sname:<10s} (N={n_used[sname]}): {time.time() - t0:.1f} s")

# Aggiungi pooled r <= 5
stack2d["r <= 5 (tutte)"] = {c: stack2d["r 0-4"][c] + stack2d["r 4-5"][c] for c in CONFIGS}
stack2d_n["r <= 5 (tutte)"] = {c: stack2d_n["r 0-4"][c] + stack2d_n["r 4-5"][c] for c in CONFIGS}
n_used["r <= 5 (tutte)"] = n_used["r 0-4"] + n_used["r 4-5"]

def get_hp_img(sname, c):
    n = stack2d_n[sname][c]
    img = np.where(n > 0, stack2d[sname][c] / np.maximum(n, 1), np.nan)
    return img - uniform_filter(np.nan_to_num(img), size=HP_WIN)

# 1) Griglia completa +-4.2 deg (come cella 36 del vecchio notebook)
row_names = ["r <= 5 (tutte)", "r 0-4", "r 4-5", "controllo"]
fig, axes = plt.subplots(len(row_names), len(CONFIGS), figsize=(12.5, 11.5), sharex=True, sharey=True)
for r_i, sname in enumerate(row_names):
    imgs = [get_hp_img(sname, c) for c in CONFIGS]
    vmax = max(np.nanpercentile(np.abs(im), 99.2) for im in imgs)
    vmax = max(vmax, 1e-4)
    for c_i, (c, img) in enumerate(zip(CONFIGS, imgs)):
        ax = axes[r_i, c_i]
        im = ax.imshow(
            100 * img, origin="lower", cmap="RdBu_r",
            extent=[-HALF, HALF, -HALF, HALF],
            norm=TwoSlopeNorm(0, -100 * vmax, 100 * vmax),
        )
        if r_i == 0:
            ax.set_title(c, fontsize=10, fontweight="bold")
        if c_i == 0:
            ax.set_ylabel(f"{sname}\n(N={n_used[sname]})\nΔDec (deg)", fontsize=9)
        if r_i == len(row_names) - 1:
            ax.set_xlabel("ΔRA (deg)", fontsize=9)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_yticks([-4, -2, 0, 2, 4])
    fig.colorbar(im, ax=axes[r_i, :], shrink=0.85, pad=0.02, label=r"$\Delta$N/N (%)")
fig.suptitle("Cutout 2D impilati (banda r, passa-alto, +-4.2 deg)", fontsize=12, y=0.995)
plt.savefig(os.path.join(OUT_DIR, "6_stack2d_full_4p2deg.png"), bbox_inches="tight")
plt.close()

# 2) Zoom +-1.0 deg per vedere bene gli anelli interni
zoom_rows = ["r <= 5 (tutte)", "r 4-5", "controllo"]
fig, axes = plt.subplots(len(zoom_rows), len(CONFIGS), figsize=(12.5, 9.0), sharex=True, sharey=True)
z_lim = 1.0
for r_i, sname in enumerate(zoom_rows):
    imgs = [get_hp_img(sname, c) for c in CONFIGS]
    # scala comune su r <= 5 e r 4-5 per confronto diretto
    vmax = max(np.nanpercentile(np.abs(im), 99.5) for im in imgs)
    vmax = max(vmax, 1e-4)
    for c_i, (c, img) in enumerate(zip(CONFIGS, imgs)):
        ax = axes[r_i, c_i]
        im = ax.imshow(
            100 * img, origin="lower", cmap="RdBu_r",
            extent=[-HALF, HALF, -HALF, HALF],
            norm=TwoSlopeNorm(0, -100 * vmax, 100 * vmax),
        )
        ax.set_xlim(-z_lim, z_lim)
        ax.set_ylim(-z_lim, z_lim)
        # cerchi di riferimento a 0.20 e 0.35 deg
        for rad, ls in [(0.20, ":"), (0.35, "--")]:
            circ = plt.Circle((0, 0), rad, fill=False, color="k", lw=0.7, ls=ls, alpha=0.55)
            ax.add_patch(circ)
        if r_i == 0:
            ax.set_title(c, fontsize=10, fontweight="bold")
        if c_i == 0:
            ax.set_ylabel(f"{sname}\n(N={n_used[sname]})\nΔDec (deg)", fontsize=9)
        if r_i == len(zoom_rows) - 1:
            ax.set_xlabel("ΔRA (deg)", fontsize=9)
    fig.colorbar(im, ax=axes[r_i, :], shrink=0.85, pad=0.02, label=r"$\Delta$N/N (%)")
fig.suptitle("Zoom +-1.0 deg sui cutout 2D impilati (cerchi a r = 0.20 e 0.35 deg)", fontsize=12, y=0.995)
plt.savefig(os.path.join(OUT_DIR, "7_stack2d_zoom_1deg.png"), bbox_inches="tight")
plt.close()

# 3) Esempi su 2 singole stelle brillanti (r < 4)
if single_examples:
    fig, axes = plt.subplots(len(single_examples), len(CONFIGS), figsize=(12.5, 3.0 * len(single_examples)), sharex=True, sharey=True)
    if len(single_examples) == 1:
        axes = axes[None, :]
    for r_i, ex in enumerate(single_examples):
        for c_i, c in enumerate(CONFIGS):
            ax = axes[r_i, c_i]
            img = ex["maps"][c]
            im = ax.imshow(
                100 * img, origin="lower", cmap="RdBu_r",
                extent=[-HALF, HALF, -HALF, HALF],
                vmin=-15, vmax=15,
            )
            ax.plot(0, 0, "k+", ms=7, mew=1.2)
            if r_i == 0:
                ax.set_title(c, fontsize=10, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"Stella (RA={ex['ra']:.1f}, Dec={ex['dec']:.1f})\nΔDec (deg)", fontsize=8.5)
            if r_i == len(single_examples) - 1:
                ax.set_xlabel("ΔRA (deg)", fontsize=9)
        fig.colorbar(im, ax=axes[r_i, :], shrink=0.85, pad=0.02, label=r"$\Delta$N/N (%)")
    fig.suptitle("Cutout grezzi su 2 singole stelle r <= 4 (dominati dal caos ±10-15%)", fontsize=12, y=0.995)
    plt.savefig(os.path.join(OUT_DIR, "8_single_star_cutouts.png"), bbox_inches="tight")
    plt.close()

print(f"Fatto in {time.time() - t0:.1f} s. Salvati 6_stack2d_full_4p2deg.png, 7_stack2d_zoom_1deg.png, 8_single_star_cutouts.png")
