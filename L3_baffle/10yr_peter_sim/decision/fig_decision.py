"""Fig. 2, 3, 4, 6: le figure che rispondono alle tre domande.

Fig. 2 - piano costo-beneficio (Pareto). Incrocia il COSTO misurato col modello
         diretto (cost_scan.py) e il BENEFICIO misurato sulle immagini
         (empirical.py). E' la figura che risponde alla domanda 2.
Fig. 3 - misurabilita': l'artifact misurato contro il livello di caos. Risponde
         alla domanda 1 in una sola occhiata.
Fig. 4 - profilo radiale a due lati: deficit ED eccesso ai raggi previsti.
Fig. 6 - proiezione di sensibilita': cosa serve per decidere su r0 m4 e m5.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import empirical as E

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

SKY_DEG2 = 41252.96
FOV_DEG = 1.75
MARGIN = 0.015

# Limiti di magnitudine (in V) da incrociare con gli anelli.
MAG_GRID = [2.0, 3.0, 4.0, 4.5, 5.0, 6.0]

# Ampiezza misurata nel notebook (cella 41, pooled su tutte le stelle protette)
# e livelli di caos (cella 43). Riusati invece di ricalcolarli: lo stacking
# delle run reali costa ~73 min per banda.
NB_A = {
    "r0 m4": (0.318, 0.406, 169), "r0 m5": (0.343, 0.220, 570),
    "r0 m6": (0.380, 0.123, 1740), "r1 m4": (0.691, 0.143, 169),
    "r1 m5": (0.621, 0.078, 570), "r1 m6": (0.488, 0.048, 1740),
}
NB_M5 = {   # picco di profondita' misurato, mmag, cella 43
    "r0 m4": (-7.267, 6.161), "r0 m5": (-2.098, 3.572),
    "r0 m6": (-5.819, 1.942), "r1 m4": (-24.111, 5.407),
    "r1 m5": (-14.938, 3.094), "r1 m6": (-15.436, 1.832),
}
CHAOS_LOCAL_MMAG = 1.967     # rms sulle combinazioni senza segnale atteso
CHAOS_SKY_MMAG = 72.0        # rms legacy m3 - baseline su tutto il cielo
A_R1 = 0.536


def load():
    df = pd.read_csv(os.path.join(HERE, "cost_scan.csv"))
    z = np.load(os.path.join(HERE, "cost_scan.npz"))
    nprot = dict(zip(z["nprot_V"][:, 0], z["nprot_V"][:, 1]))
    vmag = z["vmag"]
    return df, z, nprot, vmag


def nprot_V(vmag, m):
    return int(np.sum(vmag <= m))


def sky_frac(n_stars, area_per_star):
    """Frazione di cielo entro un anello di artifact, con sovrapposizioni.

    Formula di riempimento poissoniano, la stessa della cella 43. Assume stelle
    distribuite a caso: sottostima la concentrazione verso il piano galattico.
    """
    return 1.0 - np.exp(-n_stars * area_per_star / SKY_DEG2)


# Stringhe delle fig. 2 e 3 nelle due lingue. Le altre figure restano in
# italiano: queste due sono quelle che vanno in presentazione.
LABELS = {
    "it": {
        "f2_front": "frontiera di Pareto",
        "f2_sim": "  (simulata)",
        "f2_cand": "emp 1.99-2.11, V<4.5\n<- candidato",
        "f2_nothing": "non fare nulla",
        "f2_xlab": "horseshoe RESIDUO (% delle 105 etichette che sopravvivono)",
        "f2_ylab": "COSTO: cielo con deficit di copertura > 1 % (%)",
        "f2_title": "Piano costo-beneficio, banda %s\n"
                    "basso a sinistra = meglio; dimensione = mag_limit",
        "f2_cbar": "larghezza dell'anello (deg)",
        "f2_leg": "V < %.1f  (%d stelle)",
        "f2_legtitle": "limite in V",
        "f2_xlab2": "larghezza dell'anello proibito (deg)",
        "f2_ylab2": "cielo con deficit > 0.5 % (%)",
        "f2_title2": "Il costo e' guidato dalla LARGHEZZA, la magnitudine\n"
                     "moltiplica solo quante stelle lo hanno",
        "f2_nom": "nominale",
        "f2_file": "fig2_pareto_costo_beneficio.png",
        "f3_chaos_loc": "caos locale, 1 sigma (%.1f mmag)",
        "f3_chaos_sky": "caos fra due ri-simulazioni, tutto il cielo (%.0f mmag)",
        "f3_ylab": "deficit di profondita' coadd al picco |dm5| (mmag)",
        "f3_title": "Domanda 1: l'artifact e' misurabile ma piccolo\n"
                    "blu = anello 1.95-2.05 (tesi), viola = 1.90-2.10 "
                    "(controllo positivo)",
        "f3_file": "fig3_misurabilita.png",
        "f4_curves": {"nominale 1.995-2.025": "nominale 1.995-2.025",
                      "r0  1.95-2.05": "r0  1.95-2.05",
                      "emp full 1.99-2.11": "emp full 1.99-2.11",
                      "r1  1.90-2.10": "r1  1.90-2.10"},
        "f4_tdef": "DEFICIT, atteso a inner - 1.75",
        "f4_texc": "ECCESSO, atteso a [inner + 1.75, outer + 1.75]",
        "f4_xlab": "raggio dalla stella (deg)",
        "f4_ylab": "variazione relativa di conteggi (%%), scalata ad A = %.3f",
        "f4_sup": "La firma e' a DUE lati: cio' che si toglie a ~0.2 deg "
                  "ricompare a ~3.8 deg. Il notebook calcola la finestra di "
                  "eccesso e non la usa.",
        "f4_file": "fig4_firma_due_lati.png",
    },
    "en": {
        "f2_front": "Pareto frontier",
        "f2_sim": "  (simulated)",
        "f2_cand": "emp 1.99-2.11, V<4.5\n<- candidate",
        "f2_nothing": "do nothing",
        "f2_xlab": "RESIDUAL horseshoe (% of the 105 labels that survive)",
        "f2_ylab": "COST: sky with coverage deficit > 1 % (%)",
        "f2_title": "Cost-benefit plane, %s band\n"
                    "lower left = better; marker size = mag_limit",
        "f2_cbar": "annulus width (deg)",
        "f2_leg": "V < %.1f  (%d stars)",
        "f2_legtitle": "limit in V",
        "f2_xlab2": "width of the forbidden annulus (deg)",
        "f2_ylab2": "sky with deficit > 0.5 % (%)",
        "f2_title2": "Cost is driven by WIDTH; the magnitude limit only\n"
                     "multiplies how many stars carry the artifact",
        "f2_nom": "nominal",
        "f2_file": "fig2_pareto_cost_benefit_en.png",
        "f3_chaos_loc": "local chaos, 1 sigma (%.1f mmag)",
        "f3_chaos_sky": "chaos between two re-simulations, all sky (%.0f mmag)",
        "f3_ylab": "peak coadded-depth deficit |dm5| (mmag)",
        "f3_title": "Question 1: the artifact is measurable but small\n"
                    "blue = 1.95-2.05 annulus (claim), purple = 1.90-2.10 "
                    "(positive control)",
        "f3_file": "fig3_measurability_en.png",
        # "emp" e' opaco fuori dal memo: in inglese l'anello guidato dal dato
        # empirico si chiama "measured".
        "f4_curves": {"nominale 1.995-2.025": "nominal 1.995-2.025",
                      "r0  1.95-2.05": "r0  1.95-2.05",
                      "emp full 1.99-2.11": "measured 1.99-2.11",
                      "r1  1.90-2.10": "r1  1.90-2.10"},
        "f4_tdef": "DEFICIT, expected at inner - 1.75",
        "f4_texc": "EXCESS, expected at [inner + 1.75, outer + 1.75]",
        "f4_xlab": "radius from the star (deg)",
        "f4_ylab": "relative change in counts (%%), scaled to A = %.3f",
        "f4_sup": "The signature is TWO-SIDED: what is removed at ~0.2 deg "
                  "reappears at ~3.8 deg. The notebook computes the excess "
                  "window and never uses it.",
        "f4_file": "fig4_two_sided_signature_en.png",
    },
}


# ----------------------------------------------------------------- figura 2
def fig2_pareto(df, vmag, band="r", lang="it"):
    L = LABELS[lang]
    d = df[df["banda"] == band].set_index("anello")
    rows = []
    for name, r in d.iterrows():
        for m in MAG_GRID:
            n = nprot_V(vmag, m)
            a1 = r["area >1% (deg2)"]
            a05 = r["area >0.5% (deg2)"]
            rows.append({
                "anello": name, "mag": m,
                "larghezza": r["larghezza"],
                "residuo (%)": 100 * E.residual(r["inner"], r["outer"], m),
                "beneficio (%)": 100 * E.benefit(r["inner"], r["outer"], m),
                "cielo >1% (%)": 100 * sky_frac(n, a1),
                "cielo >0.5% (%)": 100 * sky_frac(n, a05),
                "picco reale (%)": r["picco deficit reale (%)"],
                "picco m5 reale (mmag)": r["picco m5 reale (mmag)"],
                "n protette": n,
                "visite spostate / stella": r["visite spostate / stella"],
            })
    P = pd.DataFrame(rows)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    # frontiera di Pareto: minimo costo a residuo <= x
    srt = P.sort_values("residuo (%)")
    front, best = [], np.inf
    for _, r in srt.iterrows():
        if r["cielo >1% (%)"] < best:
            best = r["cielo >1% (%)"]
            front.append(r)
    front = pd.DataFrame(front)

    wmin, wmax = P["larghezza"].min(), P["larghezza"].max()
    sc = ax.scatter(P["residuo (%)"], P["cielo >1% (%)"],
                    c=P["larghezza"], cmap="viridis",
                    s=28 + 52 * (P["mag"] - 2) / 4, vmin=wmin, vmax=wmax,
                    edgecolor="0.3", lw=0.4, zorder=3)
    ax.plot(front["residuo (%)"], front["cielo >1% (%)"], "-", color="#d62728",
            lw=1.4, alpha=0.8, zorder=2, label=L["f2_front"])

    # le configurazioni effettivamente simulate
    for name, mag, lab in [("r0  1.95-2.05", 4.0, "r0 m4"),
                           ("r0  1.95-2.05", 5.0, "r0 m5"),
                           ("r0  1.95-2.05", 6.0, "r0 m6"),
                           ("r1  1.90-2.10", 6.0, "r1 m6")]:
        q = P[(P["anello"] == name) & (P["mag"] == mag)].iloc[0]
        ax.annotate(lab + L["f2_sim"], (q["residuo (%)"], q["cielo >1% (%)"]),
                    textcoords="offset points", xytext=(7, 5), fontsize=8,
                    color="#d62728", fontweight="bold")
    # il candidato guidato dal dato empirico
    q = P[(P["anello"] == "emp full 1.99-2.11") & (P["mag"] == 4.5)].iloc[0]
    ax.annotate(L["f2_cand"],
                (q["residuo (%)"], q["cielo >1% (%)"]),
                textcoords="offset points", xytext=(10, -22), fontsize=8.5,
                color="#2ca02c", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2))
    ax.plot(100, 0, "ks", ms=9, zorder=4)
    ax.annotate(L["f2_nothing"], (100, 0), textcoords="offset points",
                xytext=(-12, 8), fontsize=8.5, ha="right")

    ax.set_xlabel(L["f2_xlab"])
    ax.set_ylabel(L["f2_ylab"])
    ax.set_title(L["f2_title"] % band, fontsize=10.5)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=8.5, loc="upper center")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(L["f2_cbar"], fontsize=9)

    # --------------- pannello 2: costo vs larghezza, a mag_limit fisso
    for m, col in zip([3.0, 4.5, 6.0], ["#2ca02c", "#1f77b4", "#d62728"]):
        q = P[P["mag"] == m].sort_values("larghezza")
        ax2.plot(q["larghezza"], q["cielo >0.5% (%)"], "o-", color=col,
                 ms=4.5, lw=1.5,
                 label=L["f2_leg"] % (m, q["n protette"].iloc[0]))
    ax2.set_xlabel(L["f2_xlab2"])
    ax2.set_ylabel(L["f2_ylab2"])
    ax2.set_title(L["f2_title2"], fontsize=10.5)
    ax2.set_yscale("log")
    ax2.grid(alpha=0.25, lw=0.5, which="both")
    ax2.legend(fontsize=8.5, title=L["f2_legtitle"], title_fontsize=8.5)
    for x, lab in [(0.10, "r0"), (0.20, "r1"), (0.03, L["f2_nom"]),
                   (0.12, "emp")]:
        ax2.axvline(x, color="0.75", lw=0.7, ls="--", zorder=0)
        ax2.text(x, ax2.get_ylim()[1], lab, fontsize=7.5, rotation=90,
                 va="top", ha="right", color="0.45")

    fig.tight_layout()
    p = os.path.join(FIGS, L["f2_file"])
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("scritto", p)
    P.to_csv(os.path.join(HERE, "pareto_%s.csv" % band), index=False)
    return P, front


# ----------------------------------------------------------------- figura 3
def fig3_misurabilita(lang="it"):
    L = LABELS[lang]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    names = list(NB_M5)
    x = np.arange(len(names))
    vals = np.array([abs(NB_M5[k][0]) for k in names])
    errs = np.array([NB_M5[k][1] for k in names])
    cols = ["#1f77b4" if k.startswith("r0") else "#9467bd" for k in names]

    ax.axhspan(0, CHAOS_LOCAL_MMAG, color="0.75", alpha=0.55, lw=0,
               label=L["f3_chaos_loc"] % CHAOS_LOCAL_MMAG)
    ax.axhline(CHAOS_SKY_MMAG, color="k", ls="--", lw=1.4,
               label=L["f3_chaos_sky"] % CHAOS_SKY_MMAG)
    ax.bar(x, vals, yerr=errs, color=cols, alpha=0.9, ecolor="0.25",
           capsize=4, zorder=3, width=0.62)
    for xi, v, e in zip(x, vals, errs):
        ax.text(xi, v + e + 0.6, "%.1f" % v, ha="center", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n%s" % (k.split()[0], k.split()[1]) for k in names])
    ax.set_ylabel(L["f3_ylab"])
    ax.set_yscale("log")
    ax.set_ylim(0.5, 160)
    ax.set_title(L["f3_title"], fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25, lw=0.5, axis="y", which="both")
    fig.tight_layout()
    p = os.path.join(FIGS, L["f3_file"])
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("scritto", p)


# ----------------------------------------------------------------- figura 4
def fig4_due_lati(z, band="r", lang="it"):
    L = LABELS[lang]
    rad = z["rad_c"]
    keys = ["nominale 1.995-2.025", "r0  1.95-2.05", "emp full 1.99-2.11",
            "r1  1.90-2.10"]
    cols = ["0.45", "#1f77b4", "#2ca02c", "#9467bd"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True)
    for k, col in zip(keys, cols):
        kk = "prof__%s__%s" % (band, k)
        if kk not in z:
            continue
        p = 100 * z["a_real"] * z[kk]
        a1.plot(rad, p, color=col, lw=1.8, label=L["f4_curves"][k])
        a2.plot(rad, p, color=col, lw=1.8, label=L["f4_curves"][k])
    for ax, (lo, hi), ttl in [(a1, (0.0, 0.70), L["f4_tdef"]),
                              (a2, (3.45, 4.05), L["f4_texc"])]:
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_xlabel(L["f4_xlab"])
        ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
    a1.set_ylabel(L["f4_ylab"] % z["a_real"])
    a1.legend(fontsize=8, loc="lower right")
    fig.suptitle(L["f4_sup"], fontsize=10.5, y=1.00)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = os.path.join(FIGS, L["f4_file"])
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("scritto", p)


# ----------------------------------------------------------------- figura 6
def fig6_sensibilita():
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    # errA misurato scala come 1/sqrt(N): si calibra sui tre punti del notebook
    Ns = np.array([NB_A[k][2] for k in ["r0 m4", "r0 m5", "r0 m6"]], dtype=float)
    Es = np.array([NB_A[k][1] for k in ["r0 m4", "r0 m5", "r0 m6"]])
    k_fit = float(np.mean(Es * np.sqrt(Ns)))
    ngrid = np.logspace(np.log10(100), np.log10(40000), 200)

    ax.plot(ngrid, k_fit / np.sqrt(ngrid), "-", color="0.35", lw=1.6,
            label="errA = %.1f / sqrt(N)  (calibrato sui 3 punti misurati)"
                  % k_fit)
    ax.plot(Ns, Es, "o", color="#1f77b4", ms=8, zorder=4,
            label="misurato, banda r")
    for k in ["r0 m4", "r0 m5", "r0 m6"]:
        A, e, n = NB_A[k]
        ax.annotate(k, (n, e), textcoords="offset points", xytext=(8, 4),
                    fontsize=8.5, color="#1f77b4")
    # proiezione a 6 bande: N effettivo ~6x (gli insiemi protetti differiscono)
    ax.plot(Ns * 6, k_fit / np.sqrt(Ns * 6), "s", color="#2ca02c", ms=8,
            zorder=4, label="proiezione, 6 bande (N x 6)")
    for k, n in zip(["r0 m4", "r0 m5", "r0 m6"], Ns * 6):
        ax.annotate(k + " x6", (n, k_fit / np.sqrt(n)),
                    textcoords="offset points", xytext=(8, -12), fontsize=8.5,
                    color="#2ca02c")

    # soglie di decisione: A misurato ~0.38
    A_obs = 0.380
    ax.axhline(A_obs / 3.0, color="#d62728", ls="--", lw=1.3,
               label="serve per 3 sigma da 0 se A = %.2f  (errA < %.3f)"
                     % (A_obs, A_obs / 3.0))
    ax.axhline((A_R1 - A_obs) / 2.0, color="#ff7f0e", ls=":", lw=1.5,
               label="serve per escludere A_r1 = %.2f a 2 sigma (errA < %.3f)"
                     % (A_R1, (A_R1 - A_obs) / 2.0))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("numero di stelle nello stack")
    ax.set_ylabel("errore su A")
    ax.set_title("Domanda 1: cosa serve per decidere su r0 m4 e r0 m5\n"
                 "le 6 bande bastano per m5, non per m4", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25, lw=0.5, which="both")
    fig.tight_layout()
    p = os.path.join(FIGS, "fig6_sensibilita.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("scritto", p)
    for k in ["r0 m4", "r0 m5"]:
        A, e, n = NB_A[k]
        e6 = k_fit / np.sqrt(n * 6)
        print("  %s: errA %.3f -> %.3f a 6 bande; A/errA %.1f -> %.1f sigma"
              % (k, e, e6, A / e, A / e6))


if __name__ == "__main__":
    df, z, nprot, vmag = load()
    print("stelle protette in V:", {int(k): int(v) for k, v in nprot.items()})
    P, front = fig2_pareto(df, vmag, "r")
    fig2_pareto(df, vmag, "r", lang="en")
    print("\nfrontiera di Pareto (banda r):")
    print(front[["anello", "mag", "residuo (%)", "cielo >1% (%)",
                 "picco m5 reale (mmag)", "n protette"]].round(3)
          .to_string(index=False))
    fig3_misurabilita()
    fig3_misurabilita(lang="en")
    fig4_due_lati(z, "r")
    fig4_due_lati(z, "r", lang="en")
    fig6_sensibilita()
