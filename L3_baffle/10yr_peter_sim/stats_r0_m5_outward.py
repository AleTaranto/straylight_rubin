#!/usr/bin/env python3
"""Calcola i numeri esatti su stelle affette, porzione di cielo (deficit interno ed
eccesso esterno) e intensita' in coverage e depth per r0 m5 outward (vimag).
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
from scipy.spatial import cKDTree
from rubin_scheduler.utils import angular_separation, bearing, dest_latlon, gnomonic_project_toxy
from horseshoe_detailer import HorseshoeAvoidanceDetailer

BANDS = ["u", "g", "r", "i", "z", "y"]
FOV_DEG = 1.75
SKY_DEG2 = 41252.96
BASELINE_DB = (
    "/sdf/group/rubin/web_data/sim-data/sims_featureScheduler_runs5.3"
    "/baseline/baseline_v5.3.7_10yrs.db"
)

cat_path = os.path.join(DETAILER_DIR, "bright_stars_lsst_mags.fits")
hsd = HorseshoeAvoidanceDetailer(catalog_path=cat_path)
magmat = np.column_stack([hsd.star_mags[b] for b in BANDS])
star_ra = np.degrees(hsd.star_ra_rad)
star_dec = np.degrees(hsd.star_dec_rad)
obs_sky = (star_dec > -72.0) & (star_dec < 15.0)

print("=== 1. STELLE PROTETTE (mag <= 5.0) IN bright_stars_lsst_mags.fits ===")
for j, b in enumerate(BANDS):
    n_all = int((magmat[:, j] <= 5.0).sum())
    n_obs = int(((magmat[:, j] <= 5.0) & obs_sky).sum())
    print(f"  banda {b}: {n_all:4d} tutto il cielo  |  {n_obs:4d} cielo osservabile (-72 < Dec < +15)")

any_le5 = np.nanmin(magmat, axis=1) <= 5.0
print(f"  almeno 1 banda <= 5: {int(any_le5.sum()):4d} tutto il cielo  |  {int((any_le5 & obs_sky).sum()):4d} cielo osservabile")

# Carica baseline per visite spostate e forward model
con = sqlite3.connect(f"file:{BASELINE_DB}?mode=ro", uri=True)
df = pd.read_sql("select fieldRA, fieldDec, band, fiveSigmaDepth from observations;", con)
con.close()

bcode = np.full(len(df), -1, dtype=np.int8)
for j, b in enumerate(BANDS):
    bcode[df["band"].values == b] = j

ra_all = df["fieldRA"].values.astype(np.float64)
dec_all = df["fieldDec"].values.astype(np.float64)
m5_all = df["fiveSigmaDepth"].values.astype(np.float32)

# Visite della baseline che cadono nell'anello r0 (1.95-2.05) con stella <= 5
keep = np.where(any_le5)[0]
tree5 = cKDTree(hsd.xyz_stars[keep])
d_max = 2.0 * np.sin(np.radians(2.05) / 2.0)
d_min = 2.0 * np.sin(np.radians(1.95) / 2.0)
n_shifted_tot = 0
n_shifted_r = 0
for start in range(0, len(ra_all), 250_000):
    sl = slice(start, min(start + 250_000, len(ra_all)))
    ra_r, dec_r = np.radians(ra_all[sl]), np.radians(dec_all[sl])
    xyz = np.column_stack([np.cos(dec_r) * np.cos(ra_r), np.cos(dec_r) * np.sin(ra_r), np.sin(dec_r)])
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
    mag = magmat[si, bcode[vi]]
    ok = np.isfinite(mag) & (mag <= 5.0)
    u_vi = np.unique(vi[ok])
    n_shifted_tot += len(u_vi)
    n_shifted_r += int((bcode[u_vi] == 2).sum())

print(f"\n=== 2. VISITE SPOSTATE (proxy sulla baseline) ===")
print(f"  Tutte le bande: {n_shifted_tot} / {len(ra_all)} ({100*n_shifted_tot/len(ra_all):.2f}%)")
print(f"  Banda r:        {n_shifted_r} / {int((bcode==2).sum())} ({100*n_shifted_r/(bcode==2).sum():.2f}%)")

# Frazione di cielo entro (2.05 + 1.75 = 3.80 deg) da una stella r <= 5
NSIDE = 256
pix_ra, pix_dec = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)), lonlat=True)
pix_xyz = hp.ang2vec(pix_ra, pix_dec, lonlat=True)
pix_obs = (pix_dec > -72.0) & (pix_dec < 15.0)
r_inf = 2.0 * np.sin(np.radians(2.05 + FOV_DEG) / 2.0)
s_r = np.where(magmat[:, 2] <= 5.0)[0]
t_r = cKDTree(hsd.xyz_stars[s_r])
hit_r = t_r.query_ball_point(pix_xyz, r=r_inf, return_length=True) > 0
print(f"  Cielo entro 3.80° da una stella r<=5: {100*hit_r.mean():.1f}% (tutto il cielo), {100*hit_r[pix_obs].mean():.1f}% (cielo osservabile)")

# Modello geometrico 2D su 30 stelle isolate r 0-5 per avere area precisa in counts e dm5
HALF, PIX = 4.2, 0.025
NG = int(round(2 * HALF / PIX))
GRID = -HALF + (np.arange(NG) + 0.5) * PIX
GX, GY = np.meshgrid(GRID, GRID)
RMAP = np.hypot(GX, GY)

mr = bcode == 2
ra_r, dec_r, m5_r = ra_all[mr], dec_all[mr], m5_all[mr].astype(np.float64)

def local_maps(ra0, dec0, ra, dec, m5):
    sel = angular_separation(ra, dec, ra0, dec0) < HALF * np.sqrt(2) + FOV_DEG
    x, y = gnomonic_project_toxy(np.radians(ra[sel]), np.radians(dec[sel]), np.radians(ra0), np.radians(dec0))
    x, y = np.degrees(x), np.degrees(y)
    f = 10.0 ** (0.8 * m5[sel])
    counts = np.zeros((NG, NG), dtype=np.int32)
    flux = np.zeros((NG, NG))
    r2 = FOV_DEG ** 2
    for xi, yi, fi in zip(x, y, f):
        i0, i1 = max(0, int((yi - FOV_DEG + HALF) / PIX)), min(NG, int(np.ceil((yi + FOV_DEG + HALF) / PIX)))
        j0, j1 = max(0, int((xi - FOV_DEG + HALF) / PIX)), min(NG, int(np.ceil((xi + FOV_DEG + HALF) / PIX)))
        if i1 <= i0 or j1 <= j0:
            continue
        m = ((GRID[j0:j1][None, :] - xi) ** 2 + (GRID[i0:i1][:, None] - yi) ** 2) <= r2
        counts[i0:i1, j0:j1] += m
        flux[i0:i1, j0:j1] += m * fi
    return counts, flux

def forward_nudge(ra_deg, dec_deg, s_ra, s_dec, inner=1.95, outer=2.05, margin=0.015):
    sep = angular_separation(ra_deg, dec_deg, s_ra, s_dec)
    m = (sep >= inner) & (sep <= outer)
    ra_out, dec_out = ra_deg.copy(), dec_deg.copy()
    if m.sum():
        b = bearing(np.radians(ra_deg[m]), np.radians(dec_deg[m]), np.radians(s_ra), np.radians(s_dec))
        d = np.radians(outer - sep[m] + margin)
        lat, lon = dest_latlon(d, b + np.pi, np.radians(dec_deg[m]), np.radians(ra_deg[m]))
        ra_out[m] = np.degrees(lon) % 360.0
        dec_out[m] = np.degrees(lat)
    return ra_out, dec_out

rng = np.random.default_rng(42)
cand = np.where((magmat[:, 2] <= 5.0) & obs_sky)[0]
pick = rng.choice(cand, size=30, replace=False)

sum_dn = np.zeros((NG, NG))
sum_dm = np.zeros((NG, NG))
n_2d = np.zeros((NG, NG))

for idx in pick:
    ra0, dec0 = star_ra[idx], star_dec[idx]
    c0, f0 = local_maps(ra0, dec0, ra_r, dec_r, m5_r)
    if c0.mean() < 20:
        continue
    ra_n, dec_n = forward_nudge(ra_r, dec_r, ra0, dec0)
    c1, f1 = local_maps(ra0, dec0, ra_n, dec_n, m5_r)
    ok = (c0 >= 20) & (f0 > 0) & (f1 > 0)
    dn = np.where(ok, c1 / np.maximum(c0, 1) - 1.0, 0.0)
    dm = np.where(ok, 1.25 * np.log10(np.maximum(f1, 1e-30) / np.maximum(f0, 1e-30)), 0.0)
    sum_dn += dn
    sum_dm += dm
    n_2d += ok

img_dn = np.where(n_2d > 0, sum_dn / np.maximum(n_2d, 1), np.nan)
img_dm = np.where(n_2d > 0, sum_dm / np.maximum(n_2d, 1), np.nan)

inner_zone = RMAP < 1.0
outer_zone = RMAP > 3.0

n_prot_r = int((magmat[:, 2] <= 5.0).sum())
print(f"\n=== 3. PORZIONE DI CIELO E INTENSITA' (banda r, N_stelle_protette = {n_prot_r}) ===")
scenarios = [
    ("Misurato su r0 m5 vimag (A=0.202, A_m5=0.342)", 0.202, 0.342),
    ("Stima realistica da r1 (A=0.523, A_m5=0.547)", 0.523, 0.547),
    ("Limite geometrico puro (A=1.000, A_m5=1.000)", 1.000, 1.000),
]

for title, an, am in scenarios:
    dn_s = an * img_dn
    dm_s = 1000.0 * am * img_dm  # mmag
    pk_in_n = 100.0 * np.nanmin(dn_s[inner_zone])
    pk_ex_n = 100.0 * np.nanmax(dn_s[outer_zone])
    pk_in_m = np.nanmin(dm_s[inner_zone])
    pk_ex_m = np.nanmax(dm_s[outer_zone])
    print(f"\n--- {title} ---")
    print(f"  Picco anello interno (0.20-0.35°): {pk_in_n:+.2f}% conteggi  |  {pk_in_m:+.1f} mmag")
    print(f"  Picco anello esterno (~3.80°):     {pk_ex_n:+.2f}% conteggi  |  {pk_ex_m:+.1f} mmag")
    for thr_n in (0.005, 0.01, 0.02):
        a_tot = PIX**2 * int(np.nansum(np.abs(dn_s) > thr_n))
        a_in = PIX**2 * int(np.nansum(np.abs(dn_s[inner_zone]) > thr_n))
        a_ex = PIX**2 * int(np.nansum(np.abs(dn_s[outer_zone]) > thr_n))
        sky_pct = 100.0 * (1.0 - np.exp(-n_prot_r * a_tot / SKY_DEG2))
        print(f"  |ΔN/N| > {100*thr_n:3.1f}%:  {a_tot:5.3f} deg²/stella (int {a_in:.3f}, est {a_ex:.3f}) -> {sky_pct:5.2f}% del cielo")
    for thr_m in (3.0, 5.0, 10.0):
        a_tot = PIX**2 * int(np.nansum(np.abs(dm_s) > thr_m))
        sky_pct = 100.0 * (1.0 - np.exp(-n_prot_r * a_tot / SKY_DEG2))
        print(f"  |Δm5|  > {thr_m:4.1f} mmag: {a_tot:5.3f} deg²/stella -> {sky_pct:5.2f}% del cielo")
