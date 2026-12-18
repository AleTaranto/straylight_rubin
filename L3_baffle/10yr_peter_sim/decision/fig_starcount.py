"""Fig. 5: quante stelle vengono protette al crescere del mag_limit.

E' la figura che spiega il meccanismo di scala del problema: l'ampiezza
dell'artifact attorno a UNA stella non dipende dal mag_limit (dipende solo
dalla larghezza dell'anello), ma il NUMERO di stelle che hanno quell'anello
cresce molto rapidamente. Quindi il mag_limit non peggiora l'artifact locale:
moltiplica l'area di cielo interessata.

Il secondo pannello e' il punto: il costo cresce mentre il beneficio satura.
"""

import os
import sys

os.environ.setdefault("RUBIN_SIM_DATA_DIR", "/sdf/data/rubin/shared/rubin_sim_data")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(
    os.path.join(HERE, "..", "..", "sims_featureScheduler_runs5.3",
                 "technical", "horseshoe")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import empirical as E
from horseshoe_detailer import HorseshoeAvoidanceDetailer

FIGS = os.path.join(HERE, "figs")
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

BANDS = ["u", "g", "r", "i", "z", "y"]
SKY_DEG2 = 41252.96
FOV_DEG = 1.75
A_REAL = 0.536

# Anelli messi a confronto nel pannello 2
ANN = {"r0  1.95-2.05": ("#1f77b4", 1.95, 2.05),
       "emp full 1.99-2.11": ("#2ca02c", 1.99, 2.11)}

LAB = {
    "it": dict(
        xlab="limite di magnitudine",
        ylab1="stelle protette (conteggio cumulativo)",
        t1="Quante stelle vengono protette\n"
           "il catalogo YBSC ha 9096 stelle in totale",
        ylab2="COSTO: cielo con deficit > 0.5 % (%)",
        ylab2b="BENEFICIO: horseshoe rimosso (%)",
        t2="Il costo cresce, il beneficio satura\n"
           "oltre V ~ 4.5 si pagano stelle che non producono horseshoe",
        emp="spegnimento del meccanismo\nmisurato (V = 3 - 4.5)",
        sim="simulata",
        vband="V (unita' del dato empirico)",
        cost="costo, anello %s",
        ben="beneficio (modello empirico)",
        infl="%.0f %% del cielo\nentro influenza",
        incompl="oltre V ~ 6.5 il catalogo\nYBSC non e' completo",
        file="fig5_conteggio_stelle.png",
    ),
    "en": dict(
        xlab="magnitude limit",
        ylab1="protected stars (cumulative count)",
        t1="How many stars get protected\n"
           "the YBSC catalogue holds 9096 stars in total",
        ylab2="COST: sky with deficit > 0.5 % (%)",
        ylab2b="BENEFIT: horseshoe removed (%)",
        t2="Cost keeps growing, benefit saturates\n"
           "beyond V ~ 4.5 you pay for stars that produce no horseshoe",
        emp="measured switch-off of the\nmechanism (V = 3 - 4.5)",
        sim="simulated",
        vband="V (units of the empirical data)",
        cost="cost, %s annulus",
        ben="benefit (empirical model)",
        infl="%.0f %% of sky\nwithin influence",
        incompl="beyond V ~ 6.5 the YBSC\ncatalogue is incomplete",
        file="fig5_star_count_en.png",
    ),
}


def make(lang="it"):
    L = LAB[lang]
    hsd = HorseshoeAvoidanceDetailer()
    vmag = np.asarray(hsd.star_mags["V"], dtype=float)
    magmat = np.column_stack([hsd.star_mags[b] for b in BANDS])
    star_dec = np.degrees(hsd.star_dec_rad)
    obs = (star_dec < 15) & (star_dec > -72)      # cielo osservabile da Rubin

    mg = np.linspace(0.0, 8.0, 321)
    cum_v = np.array([np.sum(vmag <= m) for m in mg], dtype=float)
    cum_v_obs = np.array([np.sum((vmag <= m) & obs) for m in mg], dtype=float)

    cost = pd.read_csv(os.path.join(HERE, "cost_scan.csv"))
    cost = cost[cost["banda"] == "r"].set_index("anello")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.4, 5.3))

    # ------------------------------------------------- pannello 1: conteggi
    a1.axvspan(3.0, 4.5, color="#ff7f0e", alpha=0.16, lw=0, zorder=0)
    a1.text(3.9, 30, L["emp"], ha="center", va="top", fontsize=8,
            color="#b35600")
    for j, b in enumerate(BANDS):
        c = np.array([np.sum(magmat[:, j] <= m) for m in mg], dtype=float)
        a1.plot(mg, np.where(c > 0, c, np.nan), lw=1.2, alpha=0.75,
                label="banda %s" % b if lang == "it" else "%s band" % b)
    a1.plot(mg, np.where(cum_v > 0, cum_v, np.nan), "k-", lw=2.4,
            label=L["vband"], zorder=5)
    a1.plot(mg, np.where(cum_v_obs > 0, cum_v_obs, np.nan), "k--", lw=1.5,
            label="V, dec in (-72, 15)", zorder=5)

    for m, col in zip((4, 5, 6), ("#1f77b4", "#2ca02c", "#d62728")):
        a1.axvline(m, color=col, lw=1.6, ls=":", alpha=0.9)
        a1.text(m, 1.15, "%s %d" % (L["sim"], m), color=col, fontsize=7.5,
                rotation=90, va="bottom", ha="right")
    for m in (3, 4, 4.5, 6):
        n = int(np.sum(vmag <= m))
        a1.plot(m, n, "ko", ms=5, zorder=6)
        a1.annotate("V<%g: %d" % (m, n), (m, n), textcoords="offset points",
                    xytext=(6, -12), fontsize=8, fontweight="bold")

    # YBSC e' completo solo fino a V ~ 6.5: oltre, le curve si appiattiscono
    # perche' finisce il catalogo, non perche' finiscono le stelle.
    for ax in (a1, a2):
        ax.axvspan(6.5, 8.0, color="0.55", alpha=0.22, lw=0, zorder=0)
    a1.text(7.25, 1.8, L["incompl"], ha="center", va="bottom", fontsize=7.5,
            color="0.3")

    a1.set_yscale("log")
    a1.set_xlim(0.5, 8.0)
    a1.set_ylim(1, 1.2e4)
    a1.set_xlabel(L["xlab"])
    a1.set_ylabel(L["ylab1"])
    a1.set_title(L["t1"], fontsize=10.5)
    a1.grid(alpha=0.25, lw=0.5, which="both")
    a1.legend(fontsize=7.5, loc="upper left", ncol=2)

    # --------------------------------- pannello 2: costo che sale, beneficio piatto
    a2.axvspan(3.0, 4.5, color="#ff7f0e", alpha=0.16, lw=0, zorder=0)
    for name, (col, inner, outer) in ANN.items():
        a05 = float(cost.loc[name, "area >0.5% (deg2)"])
        sky = 100 * (1 - np.exp(-cum_v * a05 / SKY_DEG2))
        a2.plot(mg, sky, color=col, lw=2.2, label=L["cost"] % name)
    a2.set_yscale("log")
    a2.set_ylim(1e-3, 200)
    a2.set_xlim(0.5, 8.0)
    a2.set_xlabel(L["xlab"])
    a2.set_ylabel(L["ylab2"])
    a2.grid(alpha=0.25, lw=0.5, which="both")

    a2b = a2.twinx()
    ben = np.array([100 * E.benefit(1.99, 2.11, m) for m in mg])
    a2b.plot(mg, ben, color="#d62728", lw=2.4, ls="--", label=L["ben"])
    a2b.axhline(100 * E.CAP_ALL, color="#d62728", lw=1.0, ls=":", alpha=0.8)
    a2b.set_ylim(0, 100)
    a2b.set_ylabel(L["ylab2b"], color="#d62728")
    a2b.tick_params(axis="y", colors="#d62728")
    a2b.text(7.9, 100 * E.CAP_ALL + 2, "%.0f %%" % (100 * E.CAP_ALL),
             color="#d62728", fontsize=8, ha="right")

    # il raggio d'influenza: a mag 6 praticamente tutto il cielo e' toccato
    for m in (4.0, 5.0, 6.0):
        n = int(np.sum(vmag <= m))
        infl = 100 * (1 - np.exp(-n * np.pi * (2.10 + FOV_DEG) ** 2 / SKY_DEG2))
        a2.annotate(L["infl"] % infl, (m, 1.3e-3),
                    textcoords="offset points", xytext=(0, 0), fontsize=7,
                    rotation=90, va="bottom", ha="center", color="0.4")

    h1, l1 = a2.get_legend_handles_labels()
    h2, l2 = a2b.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    a2.set_title(L["t2"], fontsize=10.5)

    fig.tight_layout()
    p = os.path.join(FIGS, L["file"])
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("scritto", p)

    print("\nstelle protette (catalogo intero / cielo osservabile):")
    for m in (2, 3, 4, 4.5, 5, 6, 7):
        print("  V <= %-4g  %5d  /  %5d   (per banda r: %5d)"
              % (m, int(np.sum(vmag <= m)), int(np.sum((vmag <= m) & obs)),
                 int(np.sum(magmat[:, BANDS.index("r")] <= m))))


if __name__ == "__main__":
    make("it")
    make("en")
