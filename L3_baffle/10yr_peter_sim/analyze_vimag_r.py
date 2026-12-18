#!/usr/bin/env python3
"""Analisi in banda r di completeness, coverage e depth coadd intorno alle stelle
brillanti per i nuovi database `vimag` (catalogo `bright_stars_lsst_mags.fits`,
mag_limit=5, outward vs random bearing).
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
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import median_filter, uniform_filter
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp
from rubin_scheduler.utils import (
    angular_separation,
    bearing,
    dest_latlon,
    gnomonic_project_toxy,
)
from horseshoe_detailer import HorseshoeAvoidanceDetailer

plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

OUT_DIR = os.path.join(SIM_DIR, "vimag_figs")
os.makedirs(OUT_DIR, exist_ok=True)

BANDS = ["u", "g", "r", "i", "z", "y"]
MAP_BANDS = ["r"]
FOV_DEG = 1.75
NOM_INNER, NOM_OUTER = 1.995, 2.025

BASELINE_DB = (
    "/sdf/group/rubin/web_data/sim-data/sims_featureScheduler_runs5.3"
    "/baseline/baseline_v5.3.7_10yrs.db"
)

# label -> (db_path, inner, outer, mag_limit, escape_margin, mode)
RUNS = {
    "baseline":     (BASELINE_DB, None, None, None, 0.015, "none"),
    "r0 m5 vimag":  (os.path.join(SIM_DIR, "horseshoe_radius_0_mag_5_vimag_v5.3.7_10yrs.db"),      1.95, 2.05, 5.0, 0.015, "outward"),
    "r0 m5 rand":   (os.path.join(SIM_DIR, "horseshoe_radius_0_mag_5_vimag_rand_v5.3.7_10yrs.db"), 1.95, 2.05, 5.0, 0.050, "random"),
    "r1 m5 vimag":  (os.path.join(SIM_DIR, "horseshoe_radius_1_mag_5_vimag_v5.3.7_10yrs.db"),      1.90, 2.10, 5.0, 0.015, "outward"),
    "r1 m5 rand":   (os.path.join(SIM_DIR, "horseshoe_radius_1_mag_5_vimag_rand_v5.3.7_10yrs.db"), 1.90, 2.10, 5.0, 0.050, "random"),
    "legacy m3":    (os.path.join(SIM_DIR, "horseshoe_v5.3.7_10yrs.db"),                           1.995, 2.025, 3.0, 0.015, "legacy"),
}

CONFIGS = [k for k in RUNS if k != "baseline"]
VIMAG_CONFIGS = [c for c in CONFIGS if c != "legacy m3"]
CLAIM = ["r0 m5 vimag", "r0 m5 rand"]
POSCTRL = ["r1 m5 vimag", "r1 m5 rand"]

COLORS = {
    "baseline": "k",
    "r0 m5 vimag": "#2ca02c",
    "r0 m5 rand": "#1f77b4",
    "r1 m5 vimag": "#9467bd",
    "r1 m5 rand": "#ff7f0e",
    "legacy m3": "0.55",
}
LS = {
    "baseline": "-",
    "r0 m5 vimag": "-",
    "r0 m5 rand": "--",
    "r1 m5 vimag": "-",
    "r1 m5 rand": "--",
    "legacy m3": ":",
}

t_start = time.time()

# ------------------------------------------------------------------ Catalogo
cat_path = os.path.join(DETAILER_DIR, "bright_stars_lsst_mags.fits")
hsd = HorseshoeAvoidanceDetailer(catalog_path=cat_path)
magmat = np.column_stack([hsd.star_mags[b] for b in BANDS])
star_ra = np.degrees(hsd.star_ra_rad)
star_dec = np.degrees(hsd.star_dec_rad)
print(f"Catalogo: {len(star_ra)} stelle, {hsd.catalog_path.name}")
cnt = pd.DataFrame(
    {b: [int((magmat[:, j] <= lim).sum()) for lim in [3, 4, 5, 6]]
     for j, b in enumerate(BANDS)},
    index=["mag<=3", "mag<=4", "mag<=5", "mag<=6"],
)
print("\nStelle protette per banda e limite (nuovo catalogo):")
print(cnt.to_string())

# ------------------------------------------------------------------ Caricamento DB
def load_run(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    df = pd.read_sql(
        "select fieldRA, fieldDec, band, night, fiveSigmaDepth from observations;",
        con,
    )
    con.close()
    code = np.full(len(df), -1, dtype=np.int8)
    bvals = df["band"].values
    for j, b in enumerate(BANDS):
        code[bvals == b] = j
    return {
        "ra": df["fieldRA"].values.astype(np.float64),
        "dec": df["fieldDec"].values.astype(np.float64),
        "m5": df["fiveSigmaDepth"].values.astype(np.float32),
        "night": df["night"].values.astype(np.int32),
        "bcode": code,
    }

print("\nCaricamento database:")
visits = {}
for label, (db, *_) in RUNS.items():
    visits[label] = load_run(db)
    print(f"  {label:<14s} {len(visits[label]['ra'])} visite")

rsub = {b: {} for b in MAP_BANDS}
for b in MAP_BANDS:
    j = BANDS.index(b)
    for label in ["baseline"] + CONFIGS:
        v = visits[label]
        m = v["bcode"] == j
        rsub[b][label] = {
            "ra": v["ra"][m],
            "dec": v["dec"][m],
            "m5": v["m5"][m].astype(np.float64),
        }
    print(f"Banda {b}: {len(rsub[b]['baseline']['ra'])} visite nella baseline")

# Statistiche globali
rows = []
nb = len(visits["baseline"]["ra"])
for label in ["baseline"] + CONFIGS:
    v = visits[label]
    row = {
        "run": label,
        "N visite": len(v["ra"]),
        "dN vs base (%)": 100 * (len(v["ra"]) - nb) / nb,
    }
    for j, b in enumerate(BANDS):
        row["N " + b] = int((v["bcode"] == j).sum())
    rows.append(row)
print("\n=== Statistiche globali ===")
print(pd.DataFrame(rows).set_index("run").round(3).to_string())

# ------------------------------------------------------------------ 1. Rimozione horseshoe
_TREE_CACHE = {}

def _tree(mag_cut):
    if mag_cut not in _TREE_CACHE:
        keep = np.where(np.nanmin(magmat, axis=1) <= mag_cut)[0]
        _TREE_CACHE[mag_cut] = (keep, cKDTree(hsd.xyz_stars[keep]))
    return _TREE_CACHE[mag_cut]

def annulus_hits(v, r_max_deg, r_min_deg=0.0, mag_cut=6.5, chunk=200_000):
    sidx, tree = _tree(mag_cut)
    d_max = 2.0 * np.sin(np.radians(r_max_deg) / 2.0)
    d_min = 2.0 * np.sin(np.radians(r_min_deg) / 2.0)
    ra, dec = np.radians(v["ra"]), np.radians(v["dec"])
    ov, os_, osep = [], [], []
    for start in range(0, len(ra), chunk):
        sl = slice(start, min(start + chunk, len(ra)))
        xyz = np.column_stack([
            np.cos(dec[sl]) * np.cos(ra[sl]),
            np.cos(dec[sl]) * np.sin(ra[sl]),
            np.sin(dec[sl]),
        ])
        lists = tree.query_ball_point(xyz, r=d_max)
        lens = np.fromiter((len(l) for l in lists), int, len(lists))
        if lens.sum() == 0:
            continue
        flat = np.concatenate([l for l in lists if len(l)])
        owner = np.repeat(np.arange(len(lists)), lens)
        d = np.linalg.norm(hsd.xyz_stars[sidx[flat]] - xyz[owner], axis=1)
        m = d >= d_min
        ov.append(owner[m].astype(np.int32) + start)
        os_.append(sidx[flat[m]].astype(np.int32))
        osep.append(2.0 * np.degrees(np.arcsin(np.clip(d[m] / 2.0, 0, 1))))
    vi = np.concatenate(ov)
    si = np.concatenate(os_)
    sep = np.concatenate(osep)
    mag = magmat[si, v["bcode"][vi]]
    good = np.isfinite(mag) & (mag <= mag_cut)
    return vi[good], si[good], sep[good], mag[good].astype(np.float32)

MAG_CUT = 6.5
SEP_BINS = np.arange(0.0, 3.0001, 0.005)
MAG_EDGES = [0.0, 4.0, 5.0, 6.0]

summary = {}
print("\n=== Verifica rimozione horseshoe (tutte le bande) ===")
for label in ["baseline"] + CONFIGS:
    v = visits[label]
    vi, si, sep, mag = annulus_hits(v, r_max_deg=3.0, mag_cut=MAG_CUT)
    n = len(v["ra"])
    out = {"n_visits": n}
    innom = (sep >= NOM_INNER) & (sep <= NOM_OUTER)
    mm = np.full(n, np.inf, dtype=np.float32)
    np.fmin.at(mm, vi[innom], mag[innom])
    out["min_mag_nominal"] = mm

    inner, outer = (RUNS[label][1], RUNS[label][2]) if label != "baseline" else (NOM_INNER, NOM_OUTER)
    inown = (sep >= inner) & (sep <= outer)
    mo = np.full(n, np.inf, dtype=np.float32)
    np.fmin.at(mo, vi[inown], mag[inown])
    out["min_mag_own"] = mo

    out["sep_hist"] = []
    for lo, hi in zip(MAG_EDGES[:-1], MAG_EDGES[1:]):
        m = (mag > lo) & (mag <= hi)
        out["sep_hist"].append(np.histogram(sep[m], bins=SEP_BINS)[0])
    summary[label] = out
    print(f"  {label:<14s} hits={len(vi):8d}  visite con stella<={MAG_CUT:.1f} nell'anello nominale: {np.isfinite(mm).sum()}")
    del vi, si, sep, mag

print("\nTenuta nell'anello PROPRIO:")
for label in CONFIGS:
    inner, outer, lim = RUNS[label][1], RUNS[label][2], RUNS[label][3]
    leak = int((summary[label]["min_mag_own"] <= lim).sum())
    print(f"  {label:<14s} {inner:.3f}-{outer:.3f}  mag<={lim:.0f}   {leak} ({leak / summary[label]['n_visits']:.1e} del totale)")

mag_grid = np.arange(1.0, 6.51, 0.1)
res = {}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
for label in ["baseline"] + CONFIGS:
    mm = summary[label]["min_mag_nominal"]
    curve = np.array([(mm <= m).sum() for m in mag_grid])
    res[label] = curve
    ax1.plot(mag_grid, np.maximum(curve, 0.5), color=COLORS[label], ls=LS[label], lw=2, label=label)
    ax2.plot(mag_grid, 100 * curve / np.maximum(res["baseline"], 1), color=COLORS[label], ls=LS[label], lw=2, label=label)
ax1.set_yscale("log")
ax1.set_ylabel("visite compromesse (anello nominale)")
ax1.set_title("Horseshoe residuo vs limite fisico assunto")
ax2.set_ylabel("% della baseline")
ax2.set_title("Frazione non rimossa")
ax2.set_ylim(-5, 105)
for a in (ax1, ax2):
    a.set_xlabel("magnitudine fino a cui si assume che il horseshoe sia dannoso")
    a.grid(alpha=0.3)
    a.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "1_horseshoe_residuo.png"))
plt.close()

# Plot separazioni visita-stella
sc = 0.5 * (SEP_BINS[1:] + SEP_BINS[:-1])
win = (sc > 1.7) & (sc < 2.3)
vb = visits["baseline"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
for k, (lo, hi) in enumerate(zip(MAG_EDGES[:-1], MAG_EDGES[1:])):
    ax = axes[k]
    norm_b = summary["baseline"]["sep_hist"][k].astype(float) / len(vb["ra"])
    for label in VIMAG_CONFIGS:
        h = summary[label]["sep_hist"][k].astype(float) / summary[label]["n_visits"]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = h / norm_b
        ax.plot(sc[win], ratio[win], color=COLORS[label], ls=LS[label], lw=1.5, label=label)
    ax.axhline(1, color="k", lw=0.8)
    for xv in (1.90, 1.95, 2.05, 2.10):
        ax.axvline(xv, color="0.7", lw=0.7, ls=":")
    ax.set_title(f"stelle con {lo:g} < mag(banda) <= {hi:g}")
    ax.set_xlabel("separazione visita-stella (deg)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("densita' di coppie / baseline")
axes[0].legend(fontsize=8, ncol=1)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "2_separazioni_puntamenti.png"))
plt.close()

# ------------------------------------------------------------------ 4. Mappe locali e profili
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
_RNPIX = np.bincount(_RIBG, minlength=len(RAD_BINS) - 1).astype(float)
MIN_COV = 20

def local_maps(ra0, dec0, v):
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
        m = ((GRID[j0:j1][None, :] - xi) ** 2 + (GRID[i0:i1][:, None] - yi) ** 2) <= r2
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

# Campioni stellari in banda r
rng = np.random.default_rng(42)
N_POS = 1200
N_CTRL = 200
N_FWD = 20
STAR_BINS = [(0.0, 4.0), (4.0, 5.0), (5.0, 6.0)]

tree65 = cKDTree(hsd.xyz_stars[np.nanmin(magmat, axis=1) <= MAG_CUT])

def isolated(ra_deg, dec_deg, rad_deg, max_neighbors):
    xyz = hp.ang2vec(ra_deg, dec_deg, lonlat=True)
    r = 2.0 * np.sin(np.radians(rad_deg) / 2.0)
    return tree65.query_ball_point(xyz, r=r, return_length=True) <= max_neighbors

samples = {}
print("\n=== Campioni stellari (banda r) ===")
for b in MAP_BANDS:
    j = BANDS.index(b)
    samples[b] = {}
    for lo, hi in STAR_BINS:
        cand = np.where((magmat[:, j] > lo) & (magmat[:, j] <= hi)
                        & (star_dec < 15) & (star_dec > -72))[0]
        cand = cand[isolated(star_ra[cand], star_dec[cand], 1.0, 1)]
        pick = rng.choice(cand, size=min(N_POS, len(cand)), replace=False)
        samples[b][f"{b} {lo:g}-{hi:g}"] = (star_ra[pick], star_dec[pick])
        print(f"  banda {b}, bin {lo:g}-{hi:g}: {len(cand)} candidate, {len(pick)} usate")

ref_dec = samples[MAP_BANDS[0]][list(samples[MAP_BANDS[0]])[0]][1]
cra, cdec = [], []
while len(cra) < N_CTRL:
    ra_t = rng.uniform(0, 360, 400)
    dec_t = rng.choice(ref_dec, 400) + rng.uniform(-1.5, 1.5, 400)
    ok = isolated(ra_t, dec_t, 2.5, 0)
    cra += list(ra_t[ok])
    cdec += list(dec_t[ok])
CONTROL = (np.array(cra[:N_CTRL]), np.array(cdec[:N_CTRL]))
for b in MAP_BANDS:
    samples[b]["controllo"] = CONTROL
print(f"  controllo: {len(CONTROL[0])} posizioni")

# Modello geometrico diretto per template outward (r0 e r1)
FWD_ANNULI = {
    "preset 0  1.95-2.05": (1.95, 2.05),
    "preset 1  1.90-2.10": (1.90, 2.10),
}

def fwd_key(label):
    return "preset 0  1.95-2.05" if label.startswith("r0") else "preset 1  1.90-2.10"

def forward_nudge(ra_deg, dec_deg, s_ra, s_dec, inner, outer, margin=0.015):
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

fwd_prof = {b: {k: [] for k in FWD_ANNULI} for b in MAP_BANDS}
fwd_depth = {b: {k: [] for k in FWD_ANNULI} for b in MAP_BANDS}
fwd_2d = {b: {k: np.zeros((NG, NG)) for k in FWD_ANNULI} for b in MAP_BANDS}
fwd_2dn = {b: {k: np.zeros((NG, NG)) for k in FWD_ANNULI} for b in MAP_BANDS}

for b in MAP_BANDS:
    base_b = rsub[b]["baseline"]
    fra, fdec = samples[b][f"{b} 0-4"]
    for ra0, dec0 in zip(fra[:N_FWD], fdec[:N_FWD]):
        c0, f0 = local_maps(ra0, dec0, base_b)
        p0 = radial(c0)
        if np.nanmin(p0) < 5:
            continue
        pm0 = radial(coadd(f0))
        for k, (inner, outer) in FWD_ANNULI.items():
            ra_n, dec_n, _ = forward_nudge(base_b["ra"], base_b["dec"], ra0, dec0, inner, outer)
            c1, f1 = local_maps(ra0, dec0, {"ra": ra_n, "dec": dec_n, "m5": base_b["m5"]})
            fwd_prof[b][k].append(radial(c1) / p0 - 1.0)
            fwd_depth[b][k].append(radial(coadd(f1)) - pm0)
            rel = np.where(c0 >= MIN_COV, c1 / np.maximum(c0, 1) - 1.0, np.nan)
            fwd_2d[b][k] += np.nan_to_num(rel)
            fwd_2dn[b][k] += np.isfinite(rel)
    for k in FWD_ANNULI:
        fwd_prof[b][k] = np.array(fwd_prof[b][k])
        fwd_depth[b][k] = np.array(fwd_depth[b][k])

# Stimatori
HP_WIN = 31

def highpass(p):
    return p - median_filter(p, size=HP_WIN, mode="nearest")

def ring_windows(label):
    inner, outer, _, margin, _ = RUNS[label][1:]
    width = outer - inner + margin
    defi = (inner - FOV_DEG, outer - FOV_DEG + 0.05)
    ref = (defi[1] + 0.20, defi[1] + 0.60)
    exc = (outer + FOV_DEG - 0.02, outer + FOV_DEG + width + 0.05)
    return defi, ref, exc

def contrast_vals(profs, win, ref):
    a = (RAD_C >= win[0]) & (RAD_C <= win[1])
    b = (RAD_C >= ref[0]) & (RAD_C <= ref[1])
    with np.errstate(invalid="ignore"):
        vals = np.array([np.nanmean(p[a]) - np.nanmean(p[b]) for p in profs])
    return vals[np.isfinite(vals)]

def contrast(profs, win, ref):
    v = contrast_vals(profs, win, ref)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v)

def protetta(config, sname):
    if sname == "controllo":
        return False
    return float(sname.split("-")[-1]) <= RUNS[config][3]

FIT_RMIN, FIT_RMAX = 0.04, 2.6

def template(band, config, depth=False):
    src = fwd_depth if depth else fwd_prof
    return np.nanmean(src[band][fwd_key(config)], axis=0)

def matched_amp(profs, templ):
    m = (RAD_C >= FIT_RMIN) & (RAD_C <= FIT_RMAX) & np.isfinite(templ)
    T, W = templ[m], _RNPIX[m]
    vals = []
    for p in profs:
        d = p[m]
        ok = np.isfinite(d)
        if ok.sum() < 10:
            continue
        X = np.column_stack([T[ok], np.ones(int(ok.sum()))])
        sw = np.sqrt(W[ok])
        beta = np.linalg.lstsq(X * sw[:, None], d[ok] * sw, rcond=None)[0]
        vals.append(beta[0])
    return np.array(vals)

# Stack su tutte le stelle campione
print("\n=== Stack mappe locali (banda r) ===")
prof_counts = {b: {s: {c: [] for c in VIMAG_CONFIGS} for s in samples[b]} for b in MAP_BANDS}
prof_depth = {b: {s: {c: [] for c in VIMAG_CONFIGS} for s in samples[b]} for b in MAP_BANDS}
stack2d = {b: {s: {c: np.zeros((NG, NG)) for c in VIMAG_CONFIGS} for s in samples[b]} for b in MAP_BANDS}
stack2d_n = {b: {s: {c: np.zeros((NG, NG)) for c in VIMAG_CONFIGS} for s in samples[b]} for b in MAP_BANDS}

t0 = time.time()
for b in MAP_BANDS:
    for sname, (sra, sdec) in samples[b].items():
        for ra0, dec0 in zip(sra, sdec):
            cb, fb = local_maps(ra0, dec0, rsub[b]["baseline"])
            pcb = radial(cb)
            if np.nanmin(pcb) < 5:
                continue
            pmb = radial(coadd(fb))
            for c in VIMAG_CONFIGS:
                cc, fc = local_maps(ra0, dec0, rsub[b][c])
                prof_counts[b][sname][c].append(radial(cc) / pcb - 1.0)
                prof_depth[b][sname][c].append(radial(coadd(fc)) - pmb)
                rel = np.where(cb >= MIN_COV, cc / np.maximum(cb, 1) - 1.0, np.nan)
                stack2d[b][sname][c] += np.nan_to_num(rel)
                stack2d_n[b][sname][c] += np.isfinite(rel)
        print(f"  {b:<6s} {sname:<12s} {time.time() - t0:.0f} s")
for b in MAP_BANDS:
    for s in samples[b]:
        for c in VIMAG_CONFIGS:
            prof_counts[b][s][c] = np.array(prof_counts[b][s][c])
            prof_depth[b][s][c] = np.array(prof_depth[b][s][c])

# Plot profili radiali highpass + zoom interno
for b in MAP_BANDS:
    snames = list(samples[b])
    fig, axes = plt.subplots(len(snames), 1, figsize=(11, 3.0 * len(snames)), sharex=True)
    for ax, sname in zip(np.atleast_1d(axes), snames):
        for c in VIMAG_CONFIGS:
            if len(prof_counts[b][sname][c]) == 0:
                continue
            hpf = highpass(np.nanmean(prof_counts[b][sname][c], axis=0))
            p = protetta(c, sname)
            ax.plot(RAD_C, 100 * hpf, color=COLORS[c], ls=LS[c],
                    lw=2.0 if p else 1.0, alpha=1.0 if p else 0.5,
                    label=c + (" (protegge)" if p else ""))
        for c, col in [("r0 m5 vimag", "#2ca02c"), ("r1 m5 vimag", "#9467bd")]:
            inner, outer = RUNS[c][1], RUNS[c][2]
            ax.axvline(inner - FOV_DEG, color=col, lw=0.8, ls="--")
            ax.axvline(outer + FOV_DEG, color=col, lw=0.8, ls="--")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel(r"$\Delta$N/N passa-alto (%)")
        ax.set_title(f"stack su {sname} (N={len(prof_counts[b][sname][VIMAG_CONFIGS[0]])})")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=8, ncol=2)
    np.atleast_1d(axes)[-1].set_xlabel("separazione dalla stella (deg)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "3_profili_radiali_highpass.png"))
    plt.close()

    # Zoom interno
    fig, axes = plt.subplots(1, len(snames), figsize=(4.0 * len(snames), 3.8), sharey=True)
    for ax, sname in zip(np.atleast_1d(axes), snames):
        for c in VIMAG_CONFIGS:
            profs = prof_counts[b][sname][c]
            if len(profs) == 0:
                continue
            defi, ref, _ = ring_windows(c)
            msk = (RAD_C >= ref[0]) & (RAD_C <= ref[1])
            shifted = np.array([p - np.nanmean(p[msk]) for p in profs])
            mean = np.nanmean(shifted, axis=0)
            err = np.nanstd(shifted, axis=0) / np.sqrt(len(shifted))
            m = RAD_C < 1.2
            ax.errorbar(RAD_C[m], 100 * mean[m], yerr=100 * err[m],
                        color=COLORS[c], ls=LS[c], lw=1.4,
                        elinewidth=0.5, capsize=0, label=c)
        for c, col in [("r0 m5 vimag", "#2ca02c"), ("r1 m5 vimag", "#9467bd")]:
            defi, _, _ = ring_windows(c)
            ax.axvspan(defi[0], defi[1], color=col, alpha=0.12)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlim(0, 1.2)
        ax.set_title(sname)
        ax.set_xlabel("separazione dalla stella (deg)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel(r"$\Delta$N/N - riferimento (%)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "4_zoom_anello_interno.png"))
    plt.close()

# Tabella ampiezze A e contrasti
amp = {}
for b in MAP_BANDS:
    for sname in samples[b]:
        for c in VIMAG_CONFIGS:
            profs = prof_counts[b][sname][c]
            if len(profs) == 0:
                continue
            defi, ref, _ = ring_windows(c)
            vals_n = contrast_vals(profs, defi, ref)
            vals_m = contrast_vals(prof_depth[b][sname][c], defi, ref)
            A_n = matched_amp(profs, template(b, c))
            A_m = matched_amp(prof_depth[b][sname][c], template(b, c, True))
            a, e = vals_n.mean(), vals_n.std(ddof=1) / np.sqrt(len(vals_n))
            d, de = vals_m.mean(), vals_m.std(ddof=1) / np.sqrt(len(vals_m))
            an, ane = A_n.mean(), A_n.std(ddof=1) / np.sqrt(len(A_n))
            am, ame = A_m.mean(), A_m.std(ddof=1) / np.sqrt(len(A_m))
            pred, _, _ = contrast(fwd_prof[b][fwd_key(c)], defi, ref)
            predm, _, _ = contrast(fwd_depth[b][fwd_key(c)], defi, ref)
            amp[(b, sname, c)] = {
                "protegge": protetta(c, sname), "N": len(vals_n),
                "A": an, "errA": ane,
                "A da 0 (sigma)": an / ane if ane > 0 else np.nan,
                "A da 1 (sigma)": (1 - an) / ane if ane > 0 else np.nan,
                "A m5": am, "errA m5": ame,
                "dN/N (%)": 100 * a, "err (%)": 100 * e,
                "UL2s (%)": 100 * (abs(a) + 2 * e), "atteso (%)": 100 * pred,
                "dm5 (mmag)": 1000 * d, "err (mmag)": 1000 * de,
                "UL2s (mmag)": 1000 * (abs(d) + 2 * de), "atteso (mmag)": 1000 * predm,
                "_A_n": A_n, "_A_m": A_m, "_vals_n": vals_n,
            }

cols = ["protegge", "N", "A", "errA", "A da 0 (sigma)", "A da 1 (sigma)",
        "A m5", "errA m5", "dN/N (%)", "err (%)", "UL2s (%)", "atteso (%)",
        "dm5 (mmag)", "err (mmag)", "UL2s (mmag)", "atteso (mmag)"]
amp_df = pd.DataFrame({k: {kk: v[kk] for kk in cols} for k, v in amp.items()}).T
print("\n=== Ampiezze A e contrasti per bin (banda r) ===")
print(amp_df.round(3).to_string())

chaos = {}
for b in MAP_BANDS:
    nul = [k for k in amp if k[0] == b and not amp[k]["protegge"]]
    chaos[b] = {
        "rms dN/N (%)": float(np.std([amp[k]["dN/N (%)"] for k in nul])),
        "rms dm5 (mmag)": float(np.std([amp[k]["dm5 (mmag)"] for k in nul])),
        "n combinazioni": len(nul),
    }
print("\nLivello di caos (combinazioni senza segnale atteso):")
print(pd.DataFrame(chaos).T.round(3).to_string())

# ------------------------------------------------------------------ 4f. Uniformita' all-sky
NSIDE_SKY = 64

def sky_coadd(v, nside=NSIDE_SKY):
    flux = np.zeros(hp.nside2npix(nside))
    vec = hp.ang2vec(v["ra"], v["dec"], lonlat=True)
    f = 10.0 ** (0.8 * v["m5"])
    rad = np.radians(FOV_DEG)
    for k in range(len(f)):
        flux[hp.query_disc(nside, vec[k], rad, inclusive=False)] += f[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, 1.25 * np.log10(np.where(flux > 0, flux, 1)), np.nan)

sky = {b: {} for b in MAP_BANDS}
sky_df = {}
for b in MAP_BANDS:
    for label in ["baseline"] + CONFIGS:
        sky[b][label] = sky_coadd(rsub[b][label])
    mask = np.isfinite(sky[b]["baseline"]) & (sky[b]["baseline"] > 20)
    rows = []
    for c in CONFIGS:
        d = sky[b][c][mask] - sky[b]["baseline"][mask]
        rows.append({"run": c, "mediana (mmag)": 1000 * np.nanmedian(d),
                     "rms (mmag)": 1000 * np.nanstd(d)})
    sky_df[b] = pd.DataFrame(rows).set_index("run")
    print(f"\n=== Uniformita' all-sky banda {b} (mask: {mask.sum()} pixel) ===")
    print(sky_df[b].round(2).to_string())

# ------------------------------------------------------------------ 5. Verdetto pooled (tutte le stelle protette r <= 5)
def peak_of(templ):
    m = (RAD_C >= FIT_RMIN) & (RAD_C <= FIT_RMAX) & np.isfinite(templ)
    k = np.argmax(abs(templ[m]))
    return templ[m][k]

def pooled_A(b, c):
    prot = [s for s in samples[b] if (b, s, c) in amp and amp[(b, s, c)]["protegge"]]
    if not prot:
        return None
    vn = np.concatenate([amp[(b, s, c)]["_A_n"] for s in prot])
    vm = np.concatenate([amp[(b, s, c)]["_A_m"] for s in prot])
    vals_n = np.concatenate([amp[(b, s, c)]["_vals_n"] for s in prot])
    vals_m = np.concatenate([contrast_vals(prof_depth[b][s][c], *ring_windows(c)[:2]) for s in prot])
    return (vn.mean(), vn.std(ddof=1) / np.sqrt(len(vn)),
            vm.mean(), vm.std(ddof=1) / np.sqrt(len(vm)),
            vals_n.mean(), vals_n.std(ddof=1) / np.sqrt(len(vals_n)),
            vals_m.mean(), vals_m.std(ddof=1) / np.sqrt(len(vals_m)),
            len(vn))

# Riferimento realistico da r1 m5 vimag (outward)
r1_out = pooled_A("r", "r1 m5 vimag")
A_REF_r1 = r1_out[0]
print(f"\nAmpiezza realistica da r1 m5 vimag (outward): A_r1 = {A_REF_r1:.3f} +- {r1_out[1]:.3f}")

SKY_DEG2 = 41252.96
rows = []
for b in MAP_BANDS:
    j = BANDS.index(b)
    for c in VIMAG_CONFIGS:
        res_p = pooled_A(b, c)
        A, eA, Am, eAm, cn, ecn, cm, ecm, N = res_p
        s0, s1 = abs(A) / eA, abs(1 - A) / eA
        sref = abs(A_REF_r1 - A) / eA
        pk_n = 100 * peak_of(template(b, c))
        pk_m = 1000 * peak_of(template(b, c, True))

        key = fwd_key(c)
        nn = fwd_2dn[b][key]
        img = np.where(nn > 0, fwd_2d[b][key] / np.maximum(nn, 1), np.nan)
        nprot = int((magmat[:, j] <= RUNS[c][3]).sum())
        a_deg2_1pct = PIX ** 2 * int(np.nansum(abs(A * img) > 0.01))
        sky_1pct = 100 * (1 - np.exp(-nprot * a_deg2_1pct / SKY_DEG2))

        rows.append({
            "run": c, "N stelle": N,
            "A": A, "errA": eA, "sigma da 0": s0, "sigma da A_r1": sref, "sigma da 1": s1,
            "A (m5)": Am, "errA (m5)": eAm,
            "contrasto dN/N (%)": 100 * cn, "+- contr (%)": 100 * ecn,
            "contrasto dm5 (mmag)": 1000 * cm, "+- contr (mmag)": 1000 * ecm,
            "picco fit dN/N (%)": A * pk_n, "picco fit dm5 (mmag)": Am * pk_m,
            "cielo >1% (%)": sky_1pct,
        })

verdict_df = pd.DataFrame(rows).set_index("run")
print("\n=== VERDETTO POOLED (tutte le stelle protette r <= 5) ===")
print(verdict_df.round(3).to_string())

# Plot riepilogativo (A e picco fisico)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
xs = np.arange(len(VIMAG_CONFIGS))
axes[0].errorbar(xs, verdict_df["A"], yerr=verdict_df["errA"], fmt="o", ms=9, color="k", capsize=4)
for i, c in enumerate(VIMAG_CONFIGS):
    axes[0].plot(i, verdict_df.loc[c, "A"], "o", ms=9, color=COLORS[c], mec="k")
axes[0].axhline(0, color="k", lw=0.8)
axes[0].axhline(1, color="r", ls="--", lw=1.2, label="A=1 (geometria pura)")
axes[0].axhline(A_REF_r1, color="#9467bd", ls=":", lw=1.2, label=f"A_r1_out={A_REF_r1:.2f}")
axes[0].set_ylabel("Ampiezza A (template outward)")
axes[0].set_title("Ampiezza matched-filter (banda r, stelle r <= 5)")
axes[0].legend(fontsize=8)

axes[1].errorbar(xs, verdict_df["contrasto dN/N (%)"], yerr=verdict_df["+- contr (%)"], fmt="o", ms=9, color="k", capsize=4)
for i, c in enumerate(VIMAG_CONFIGS):
    axes[1].plot(i, verdict_df.loc[c, "contrasto dN/N (%)"], "o", ms=9, color=COLORS[c], mec="k")
axes[1].axhspan(-chaos["r"]["rms dN/N (%)"], chaos["r"]["rms dN/N (%)"], color="0.8", alpha=0.5, label="caos (1 rms)")
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_ylabel(r"Contrasto $\Delta$N/N anello interno (%)")
axes[1].set_title("Contrasto finestra-riferimento (banda r, stelle r <= 5)")
axes[1].legend(fontsize=8)

for a in axes:
    a.set_xticks(xs)
    a.set_xticklabels(VIMAG_CONFIGS, rotation=20, ha="right")
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "5_verdetto_ampiezza_contrasto.png"))
plt.close()

print(f"\nCompletato in {time.time() - t_start:.1f} s. Plot salvati in {OUT_DIR}")
