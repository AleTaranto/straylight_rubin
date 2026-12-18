#!/usr/bin/env python3
"""Genera una GIF animata (e il frame finale PNG) che confronta come si costruisce
il profilo radiale di coverage in modalita' Outward vs Random al crescere delle visite spostate.
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

plt.rcParams.update({"figure.dpi": 130, "font.size": 9.5})

OUT_DIR = "/sdf/home/a/ataranto/straylight/L3_baffle/10yr_peter_sim/vimag_figs"
os.makedirs(OUT_DIR, exist_ok=True)

# Geometria r0 (1.95 - 2.05 deg), FOV = 1.75 deg
INNER, OUTER = 1.95, 2.05
MARGIN_OUT = 0.015
MARGIN_RND = 0.050
FOV = 1.75
N_VIS = 36

HALF = 4.25
NG = 340
G = np.linspace(-HALF, HALF, NG)
GX, GY = np.meshgrid(G, G)
RMAP = np.hypot(GX, GY)
RAD_BINS = np.arange(0.0, HALF + 1e-9, 0.03)
RAD_C = 0.5 * (RAD_BINS[1:] + RAD_BINS[:-1])
RIB = np.digitize(RMAP.ravel(), RAD_BINS) - 1
RGOOD = (RIB >= 0) & (RIB < len(RAD_BINS) - 1)
RIBG = RIB[RGOOD]
RNPIX = np.bincount(RIBG, minlength=len(RAD_BINS) - 1).astype(float)

def radial_avg(img):
    vals = img.ravel()[RGOOD]
    s = np.bincount(RIBG, weights=vals, minlength=len(RAD_BINS) - 1)
    return s / np.maximum(RNPIX, 1.0)

def random_exit_shift(x0, y0, ux, uy, r_lo, r_hi):
    """Smallest positive t such that (x0 + t*ux, y0 + t*uy) is outside [r_lo, r_hi]."""
    b = 2.0 * (x0 * ux + y0 * uy)
    c0 = x0 * x0 + y0 * y0
    ts = []
    for R in (r_lo, r_hi):
        disc = b * b - 4.0 * (c0 - R * R)
        if disc >= 0:
            sd = np.sqrt(disc)
            for t in ((-b - sd) / 2.0, (-b + sd) / 2.0):
                if t > 1e-6:
                    ts.append(t)
    for t in sorted(ts):
        rn = np.hypot(x0 + t * ux, y0 + t * uy)
        if rn <= r_lo + 1e-5 or rn >= r_hi - 1e-5:
            return t
    return OUTER + MARGIN_RND - np.hypot(x0, y0)

# Genera 36 visite distribuite in azimut (ordine mescolato per effetto naturale)
rng = np.random.default_rng(7)
az = np.linspace(0, 2 * np.pi, N_VIS, endpoint=False)
order = rng.permutation(N_VIS)
az = az[order]
sep0 = rng.uniform(INNER, OUTER, N_VIS)

# Calcola delta mappe per ciascuna visita (Outward e Random)
orig_xy = []
out_xy = []
rnd_xy = []
deltas_out = []
deltas_rnd = []

r2 = FOV * FOV
for k in range(N_VIS):
    x0 = sep0[k] * np.cos(az[k])
    y0 = sep0[k] * np.sin(az[k])
    orig_fov = ((GX - x0) ** 2 + (GY - y0) ** 2) <= r2

    # Outward: spinge il centro radialmente via dalla stella (0,0)
    sep_out = OUTER + MARGIN_OUT
    xo = sep_out * np.cos(az[k])
    yo = sep_out * np.sin(az[k])
    out_fov = ((GX - xo) ** 2 + (GY - yo) ** 2) <= r2

    # Random: direzione casuale (spinge sia verso l'interno che verso l'esterno)
    phi = rng.uniform(0, 2 * np.pi)
    ux, uy = np.cos(phi), np.sin(phi)
    t_shift = random_exit_shift(x0, y0, ux, uy, INNER - MARGIN_RND, OUTER + MARGIN_RND)
    xr = x0 + t_shift * ux
    yr = y0 + t_shift * uy
    rnd_fov = ((GX - xr) ** 2 + (GY - yr) ** 2) <= r2

    orig_xy.append((x0, y0))
    out_xy.append((xo, yo))
    rnd_xy.append((xr, yr))
    deltas_out.append(out_fov.astype(np.float32) - orig_fov.astype(np.float32))
    deltas_rnd.append(rnd_fov.astype(np.float32) - orig_fov.astype(np.float32))

# Precalcola limiti radiali finali per y-axis fisso
prof_out_final = 100.0 * radial_avg(np.sum(deltas_out, axis=0) / N_VIS)
prof_rnd_final = 100.0 * radial_avg(np.sum(deltas_rnd, axis=0) / N_VIS)
ymax = max(np.max(np.abs(prof_out_final)), np.max(np.abs(prof_rnd_final))) * 1.25

# Rendering dei frame (0 .. N_VIS)
frames = []
cum_out = np.zeros((NG, NG), dtype=np.float32)
cum_rnd = np.zeros((NG, NG), dtype=np.float32)

# Colorbar symmetric range in units of accumulated visits
vlim = 4.5
norm = TwoSlopeNorm(0.0, -vlim, vlim)

for step in range(N_VIS + 1):
    if step > 0:
        cum_out += deltas_out[step - 1]
        cum_rnd += deltas_rnd[step - 1]

    fig, axes = plt.subplots(
        2, 2, figsize=(11.6, 8.6), facecolor="#f8fafc",
        gridspec_kw={"width_ratios": [1.0, 1.15], "hspace": 0.30, "wspace": 0.24},
    )

    fig.text(0.04, 0.96, "How Shifted Visits Build the Coverage Rings: Outward vs. Random",
             fontsize=15.5, fontweight="bold", color="#0f172a")
    fig.text(0.04, 0.925,
             f"Preset r0 (1.95–2.05°)  |  Outward leaves a single deficit/excess ring; Random creates a +/− dipole  |  Visits accumulated: {step} / {N_VIS}",
             fontsize=10.5, color="#334155")

    rows_cfg = [
        (0, "Outward (margin 0.015°)", cum_out, out_xy, "#10b981"),
        (1, "Random bearing (margin 0.050°)", cum_rnd, rnd_xy, "#2563eb"),
    ]

    for r_i, mode_lbl, cum_map, shifted_xy, fov_col in rows_cfg:
        ax2d = axes[r_i, 0]
        ax1d = axes[r_i, 1]
        ax2d.set_facecolor("white")
        ax1d.set_facecolor("white")

        # 2D map: red = deficit (<0), blue = excess (>0) matching uploaded figure
        ax2d.imshow(
            cum_map, origin="lower", cmap="RdBu",
            extent=[-HALF, HALF, -HALF, HALF], norm=norm, interpolation="nearest",
        )
        # Forbidden ring
        for rad in (INNER, OUTER):
            ax2d.add_patch(plt.Circle((0, 0), rad, fill=False, color="#8b5cf6", ls=":", lw=1.0, alpha=0.8))
        # Current visit FoV circles
        if step > 0:
            x0, y0 = orig_xy[step - 1]
            xs, ys = shifted_xy[step - 1]
            ax2d.add_patch(plt.Circle((x0, y0), FOV, fill=False, color="#475569", ls="--", lw=1.3))
            ax2d.add_patch(plt.Circle((xs, ys), FOV, fill=False, color=fov_col, ls="-", lw=1.7))
        ax2d.plot(0, 0, "*", color="#f59e0b", mec="#92400e", ms=11, zorder=10)
        ax2d.set_xlim(-HALF, HALF)
        ax2d.set_ylim(-HALF, HALF)
        ax2d.set_aspect("equal")
        ax2d.set_ylabel("Y [deg from star]", color="#334155")
        if r_i == 1:
            ax2d.set_xlabel("X [deg from star]", color="#334155")
        ax2d.set_title(f"{mode_lbl} — 2D Sky Coverage Change", fontsize=10.5, fontweight="bold", color="#0f172a")

        if r_i == 0:
            handles = [
                Line2D([0], [0], color="#475569", ls="--", lw=1.3, label="Original FoV"),
                Line2D([0], [0], color=fov_col, ls="-", lw=1.7, label="Shifted FoV"),
                Patch(facecolor="#dc2626", label="Deficit"),
                Patch(facecolor="#0284c7", label="Excess"),
            ]
            ax2d.legend(handles=handles, fontsize=7.5, loc="lower left", ncol=2, framealpha=0.92)

        # 1D azimuthally averaged radial profile
        prof = 100.0 * radial_avg(cum_map / N_VIS)
        ax1d.axhline(0, color="#0f172a", lw=1.1)
        ax1d.plot(RAD_C, prof, color="#0f172a" if r_i == 0 else "#1d4ed8", lw=2.2)
        ax1d.fill_between(RAD_C, 0, prof, where=(prof < 0), color="#ef4444", alpha=0.35)
        ax1d.fill_between(RAD_C, 0, prof, where=(prof > 0), color="#0ea5e9", alpha=0.35)
        ax1d.axvspan(0.15, 0.38, color="0.9", alpha=0.5)
        ax1d.set_xlim(0.0, HALF)
        ax1d.set_ylim(-ymax, ymax)
        ax1d.grid(alpha=0.25)
        ax1d.set_ylabel("Mean Δ Coverage [% of shifted visits]", color="#334155")
        if r_i == 1:
            ax1d.set_xlabel("Radial distance from star [deg]", color="#334155")
        ax1d.set_title(f"{mode_lbl} — Azimuthally Averaged Radial Profile", fontsize=10.5, fontweight="bold", color="#0f172a")

        if r_i == 0:
            ax1d.text(0.45, -ymax * 0.78, "Inner deficit ring\n(0.20°–0.35°)", color="#dc2626", fontsize=8.5, fontweight="bold")
            ax1d.text(3.15, ymax * 0.65, "Outer excess\n(~3.80°)", color="#0284c7", fontsize=8.5, fontweight="bold")
            ax1d.text(1.70, -ymax * 0.35, "Middle cancels out\n(Δ ≈ 0)", color="#475569", fontsize=8.5)
        else:
            ax1d.text(0.45, ymax * 0.62, "Dipole (+/−)\n(0.15°–0.38°)", color="#1d4ed8", fontsize=8.5, fontweight="bold")
            ax1d.text(3.05, -ymax * 0.78, "Outer dipole (−/+)\n(~3.65°–3.88°)", color="#475569", fontsize=8.5, fontweight="bold")

    fig.subplots_adjust(top=0.86, bottom=0.07, left=0.07, right=0.97)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor())
    if step == N_VIS:
        fig.savefig(os.path.join(OUT_DIR, "outward_vs_random_rings_final.png"),
                    dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

# Durate: 160 ms per frame, 2000 ms pausa sull'ultimo frame
durations = [160] * len(frames)
durations[0] = 500
durations[-1] = 2200

gif_path = os.path.join(OUT_DIR, "outward_vs_random_rings.gif")
frames[0].save(
    gif_path, save_all=True, append_images=frames[1:],
    duration=durations, loop=0, optimize=True,
)
print(f"Saved {gif_path} ({len(frames)} frames) and outward_vs_random_rings_final.png")
