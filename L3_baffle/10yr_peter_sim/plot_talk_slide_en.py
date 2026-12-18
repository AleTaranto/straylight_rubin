#!/usr/bin/env python3
"""Generate English-language figures comparing outward vs. random bearing on r0 (mag <= 5):
1. en_1_pointing_and_wfd_profile.png  (Panels A & B)
2. en_2_ddf_near_bright_star.png      (Panels C1 & C2: DDF comparison)
3. en_slide_outward_vs_random.png     (16:9 talk slide combining all visuals + key numbers)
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

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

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

# ------------------------------------------------------------------ Panel A data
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
print(f"Panel A ready in {time.time() - t0:.1f} s")

# ------------------------------------------------------------------ Panel B data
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
print(f"Panel B (N={len(profs_o)} stars r<=5) ready in {time.time() - t0:.1f} s")

# ------------------------------------------------------------------ Panel C data (DDF near star)
idx_ddf = np.argmin(angular_separation(star_ra, star_dec, 6.6, -43.7))
ra_d, dec_d = star_ra[idx_ddf], star_dec[idx_ddf]
cb_d = local_counts(ra_d, dec_d, *rb["b"])
co_d = local_counts(ra_d, dec_d, *rb["o"])
cr_d = local_counts(ra_d, dec_d, *rb["r"])
rel_o = np.where(cb_d >= 20, co_d / np.maximum(cb_d, 1) - 1.0, np.nan)
rel_r = np.where(cb_d >= 20, cr_d / np.maximum(cb_d, 1) - 1.0, np.nan)

# Helper plotting functions
def draw_panel_a(ax):
    ax.plot(sc, ho, color="#2ca02c", lw=2.2, label="Outward (margin 0.015°)")
    ax.plot(sc, hr, color="#1f77b4", lw=2.0, ls="--", label="Random (margin 0.050°)")
    ax.axvspan(1.95, 2.05, color="0.85", alpha=0.65, label="Forbidden ring r0 (1.95–2.05°)")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xlim(1.80, 2.20)
    ax.set_xlabel("Star–boresight separation (deg)")
    ax.set_ylabel("Visit density / baseline")
    ax.set_title("A. Pointing Displacements\n(random pushes both inward & outward)", fontsize=10.5, pad=8)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.3)

def draw_panel_b(ax):
    m = RAD_C <= 0.90
    for arr, col, ls, lbl in [
        (profs_o, "#2ca02c", "-",  "Outward: single deficit (−0.93% mean)"),
        (profs_r, "#1f77b4", "--", "Random: +/− dipole (+0.87% / −0.6%)"),
    ]:
        mean = np.nanmean(arr, axis=0)
        err = np.nanstd(arr, axis=0) / np.sqrt(len(arr))
        ax.plot(RAD_C[m], 100 * mean[m], color=col, ls=ls, lw=2.2, label=lbl)
        ax.fill_between(RAD_C[m], 100 * (mean[m] - err[m]), 100 * (mean[m] + err[m]),
                         color=col, alpha=0.18)
    ax.axvspan(0.20, 0.35, color="#2ca02c", alpha=0.10)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlim(0.0, 0.90)
    ax.set_xlabel("Angular distance from protected star (deg)")
    ax.set_ylabel(r"$\Delta$N/N − reference (%)")
    ax.set_title(f"B. Stacked WFD Coverage Profile (N={len(profs_o)} stars, r ≤ 5)\n(random does not cancel the radial artifact)", fontsize=10.5, pad=8)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.92)
    ax.grid(alpha=0.3)

# ==================================================================
# IMAGE 1: Pointing Displacements & WFD Coverage Profile (English)
# ==================================================================
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
draw_panel_a(ax1)
draw_panel_b(ax2)
fig1.suptitle("Outward vs. Random Bearing — Pointing & WFD Coverage (r0: 1.95–2.05°, mag ≤ 5)",
              fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
p1 = os.path.join(OUT_DIR, "en_1_pointing_and_wfd_profile.png")
plt.savefig(p1, bbox_inches="tight")
plt.close()

# ==================================================================
# IMAGE 2: DDF Near Bright Star (English)
# ==================================================================
fig2, (axc1, axc2) = plt.subplots(1, 2, figsize=(9.2, 4.4), sharex=True, sharey=True)
for ax, img, ttl in [
    (axc1, rel_o, "Outward (margin 0.015°)\nCoherent shift, compact DDF"),
    (axc2, rel_r, "Random (margin 0.050°)\n> +15% scattered halo, degraded edge"),
]:
    im = ax.imshow(100 * img, origin="lower", cmap="RdBu_r",
                   extent=[-HALF, HALF, -HALF, HALF], vmin=-15, vmax=15)
    ax.plot(0, 0, "k+", ms=8, mew=1.5, label="Bright star (r ≤ 4)")
    ax.set_xlim(-0.5, 4.1)
    ax.set_ylim(-2.8, 2.0)
    ax.set_xlabel("ΔRA (deg)")
    ax.set_title(ttl, fontsize=10.5, pad=8)
axc1.set_ylabel("ΔDec (deg)")
axc1.legend(fontsize=8, loc="upper left", framealpha=0.9)
cbar = fig2.colorbar(im, ax=[axc1, axc2], shrink=0.88, pad=0.03, label=r"$\Delta$N/N vs. baseline (%)")
fig2.suptitle(f"Deep Drilling Field ~2° from Bright Star (RA={ra_d:.1f}°, Dec={dec_d:.1f}°)",
              fontsize=11.5, fontweight="bold", y=1.02)
p2 = os.path.join(OUT_DIR, "en_2_ddf_near_bright_star.png")
plt.savefig(p2, bbox_inches="tight")
plt.close()

# ==================================================================
# IMAGE 3: Single 16:9 Talk Slide PNG (English)
# ==================================================================
figS = plt.figure(figsize=(16, 9), facecolor="white")

# Header banner
figS.text(0.035, 0.945,
          "L3 Baffle Horseshoe Avoidance: Outward vs. Random Bearing",
          fontsize=21, fontweight="bold", color="#111827")
figS.text(0.035, 0.903,
          "10-year Rubin opsim (r-band, preset r0: 1.95–2.05°, mag ≤ 5)  —  Outward is cleaner, deterministic, and preserves Deep Drilling Fields",
          fontsize=12.5, color="#374151")

# Main 4-axis grid inside slide
gs = GridSpec(1, 4, figure=figS, left=0.055, right=0.925, top=0.82, bottom=0.19,
              width_ratios=[1.12, 1.22, 0.95, 0.95], wspace=0.28)

axS_A = figS.add_subplot(gs[0, 0])
axS_B = figS.add_subplot(gs[0, 1])
axS_C1 = figS.add_subplot(gs[0, 2])
axS_C2 = figS.add_subplot(gs[0, 3], sharex=axS_C1, sharey=axS_C1)

draw_panel_a(axS_A)
draw_panel_b(axS_B)

for ax, img, ttl in [
    (axS_C1, rel_o, "C1. DDF Near Star: Outward\n(coherent shift, compact)"),
    (axS_C2, rel_r, "C2. DDF Near Star: Random\n(> +15% halo, smeared edge)"),
]:
    imS = ax.imshow(100 * img, origin="lower", cmap="RdBu_r",
                    extent=[-HALF, HALF, -HALF, HALF], vmin=-15, vmax=15)
    ax.plot(0, 0, "k+", ms=8, mew=1.5)
    ax.set_xlim(-0.5, 4.1)
    ax.set_ylim(-2.8, 2.0)
    ax.set_xlabel("ΔRA (deg)")
    ax.set_title(ttl, fontsize=10.5, pad=8)

axS_C1.set_ylabel("ΔDec (deg)")
plt.setp(axS_C2.get_yticklabels(), visible=False)

# Dedicated colorbar axis so it never overlaps any title
cax = figS.add_axes([0.935, 0.21, 0.013, 0.59])
figS.colorbar(imS, cax=cax, label=r"$\Delta$N/N vs. baseline (%)")

# Bottom takeaway bar
takeaway = (
    "Key Metrics (r0, mag ≤ 5):   "
    "• Outward: 0 leaks / 1.81M visits, ΔN = +0.07%, all-sky Δm5 rms = 72.3 mmag (vs 72.1 mmag survey chaos), "
    "WFD ring = −0.93% (−6.3 mmag), sky >1% = 0.10%\n"
    "• Random: 14 leaks, turns deficit into ±2% radial dipole, and scatters DDF visits into a >15% halo  "
    "→  Recommendation: Outward (r0: 1.95–2.05°, mag ≤ 5, margin 0.015°)"
)
figS.text(0.035, 0.055, takeaway, fontsize=10.5, color="#1f2937",
          bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f4f6", edgecolor="#d1d5db", lw=1.0))

p3 = os.path.join(OUT_DIR, "en_slide_outward_vs_random.png")
plt.savefig(p3, dpi=150)
plt.close()

print(f"Saved:\n  {p1}\n  {p2}\n  {p3}\nin {time.time() - t0:.1f} s")
