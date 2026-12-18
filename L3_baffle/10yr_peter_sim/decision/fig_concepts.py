"""Fig. 1 e Fig. 8: le due figure che non richiedono dati di simulazione.

Fig. 1 - cartone della geometria del nudge. Serve a chi non conosce il lavoro:
         spiega perche' l'artifact e' un anello sottile VICINO alla stella e non
         un buco centrato su di essa.
Fig. 8 - profilo radiale e dose-response MISURATI sulle immagini, con gli anelli
         proibiti dei preset sovrapposti. E' la figura che mostra che il preset
         0 e' disallineato rispetto al meccanismo reale.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Wedge

import empirical as E

FIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})

FOV = 1.75               # raggio equivalente del FOV, approssimato a un disco
MARGIN = 0.015           # escape_margin_deg del detailer
PRESETS = {
    "nominale 1.995-2.025": (1.995, 2.025, "0.40"),
    "preset 0  1.95-2.05": (1.95, 2.05, "#1f77b4"),
    "preset 1  1.90-2.10": (1.90, 2.10, "#9467bd"),
}


def arcfrac(d, r, fov=FOV):
    """Frazione del cerchio di raggio r (centrato sulla stella) coperta da un
    FOV di raggio fov il cui centro sta a distanza d dalla stella.

    Esatta: e' il problema dell'intersezione di due cerchi. Serve perche' i
    bordi di questa funzione (d - fov e d + fov) sono esattamente i raggi a cui
    il nudge toglie e aggiunge copertura.
    """
    d = np.asarray(d, dtype=float)
    r = np.asarray(r, dtype=float)
    out = np.zeros(np.broadcast(d, r).shape)
    inside = (r + d) <= fov
    out[inside] = 1.0
    partial = (~inside) & (d < r + fov) & (r < d + fov) & (r > 0)
    dd, rr = np.broadcast_arrays(d, r)
    cosang = (dd[partial] ** 2 + rr[partial] ** 2 - fov ** 2) / (
        2 * dd[partial] * rr[partial]
    )
    out[partial] = np.arccos(np.clip(cosang, -1, 1)) / np.pi
    return out


def fig1_cartoon(inner=1.95, outer=2.05):
    """Il cartone. Un pannello geometrico e uno di copertura radiale."""
    # Tutte le visite spostate finiscono a ESATTAMENTE outer + margin: la
    # spinta e' (outer - sep + margin), quindi sep_new = outer + margin per
    # qualunque sep iniziale. I bordi di copertura passano percio' da un
    # intervallo (sep in [inner, outer]) a un valore singolo, e deficit ed
    # eccesso hanno la STESSA larghezza, (outer - inner) + margin.
    #
    # Nota: ring_windows() nel notebook usa exc = (outer + FOV - 0.02, ...),
    # cioe' [3.78, 3.92] per il preset 0, mentre l'eccesso dell'ensemble sta in
    # [3.70, 3.815]. La finestra di eccesso del notebook e' spostata di ~0.1 deg
    # verso l'esterno (ed e' comunque calcolata e mai usata).
    d_after = outer + MARGIN
    lost = (inner - FOV, d_after - FOV)
    gain = (inner + FOV, d_after + FOV)

    fig, (axg, axc) = plt.subplots(1, 2, figsize=(12.6, 5.4))

    # ---------------------------------------------------- pannello geometrico
    axg.add_patch(Wedge((0, 0), outer, 0, 360, width=outer - inner,
                        facecolor="#d62728", alpha=0.30, edgecolor="#d62728",
                        lw=1.0, zorder=2))
    axg.add_patch(Wedge((0, 0), lost[1], 0, 360, width=lost[1] - lost[0],
                        facecolor="#d62728", alpha=0.55, edgecolor="none",
                        zorder=3))
    axg.add_patch(Wedge((0, 0), gain[1], 0, 360, width=gain[1] - gain[0],
                        facecolor="#2ca02c", alpha=0.55, edgecolor="none",
                        zorder=3))

    # il FOV prima (stella sul bordo interno dell'anello) e dopo lo spostamento
    axg.add_patch(Circle((inner, 0), FOV, fill=False, ec="0.35", lw=1.6,
                         ls="--", zorder=4))
    axg.add_patch(Circle((d_after, 0), FOV, fill=False, ec="k", lw=2.0,
                         zorder=5))
    axg.annotate("", xy=(d_after, 0), xytext=(inner, 0),
                 arrowprops=dict(arrowstyle="-|>", lw=2.2, color="k"),
                 zorder=6)
    axg.plot(0, 0, "*", ms=22, color="#ff7f0e", mec="k", mew=0.6, zorder=7)

    axg.text(0, -0.30, "stella\nbrillante", ha="center", va="top", fontsize=9)
    axg.text(inner - 0.1, FOV + 0.22, "centro del campo PRIMA", ha="right",
             fontsize=8.5, color="0.35")
    axg.text(d_after, -FOV - 0.20, "DOPO\n(spinto radialmente via)",
             ha="center", va="top", fontsize=8.5)
    axg.text(2.55, 2.45, "anello proibito\n%.2f-%.2f deg" % (inner, outer),
             fontsize=8.5, color="#d62728",
             bbox=dict(fc="w", ec="#d62728", alpha=0.85, lw=0.8))
    axg.annotate("copertura PERSA\n%.2f-%.2f deg" % lost,
                 xy=(0.26, 0.17), xytext=(-1.15, 3.45), fontsize=8.5,
                 color="#d62728",
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))
    axg.annotate("copertura GUADAGNATA\n%.2f-%.2f deg" % gain,
                 xy=(-3.78, 0.5), xytext=(-3.9, -2.9), fontsize=8.5,
                 color="#2ca02c",
                 arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2))

    # L'anello di deficit e' largo 0.115 deg su una scala di 8 deg: invisibile
    # senza ingrandimento, ed e' il punto che va capito. Inset a 0.5 deg.
    axi = axg.inset_axes([0.03, 0.655, 0.30, 0.30], facecolor="w")
    axi.add_patch(Wedge((0, 0), lost[1], 0, 360, width=lost[1] - lost[0],
                        facecolor="#d62728", alpha=0.65, edgecolor="none"))
    axi.add_patch(Circle((0, 0), lost[0], fill=False, ec="0.35", lw=1.2,
                         ls="--"))
    axi.add_patch(Circle((0, 0), lost[1], fill=False, ec="k", lw=1.6))
    axi.plot(0, 0, "*", ms=11, color="#ff7f0e", mec="k", mew=0.5)
    axi.set_xlim(-0.5, 0.5)
    axi.set_ylim(-0.5, 0.5)
    axi.set_aspect("equal")
    axi.set_xticks([])
    axi.set_yticks([])
    axi.set_title("zoom 0.5 deg: l'anello perso", fontsize=7.5, pad=2)
    for s in axi.spines.values():
        s.set_edgecolor("#d62728")

    axg.set_xlim(-4.3, 4.3)
    axg.set_ylim(-4.3, 4.3)
    axg.set_aspect("equal")
    axg.set_xlabel("gradi dalla stella")
    axg.set_ylabel("gradi dalla stella")
    axg.set_title("Cosa fa il detailer a una singola visita", fontsize=10.5)
    axg.grid(alpha=0.25, lw=0.5)

    # ------------------------------------------------- pannello di copertura
    r = np.linspace(0.01, 4.2, 1400)
    axc.axvspan(*lost, color="#d62728", alpha=0.20, lw=0)
    axc.axvspan(*gain, color="#2ca02c", alpha=0.20, lw=0)
    axc.plot(r, arcfrac(np.full_like(r, inner), r), "--", color="0.35", lw=1.8,
             label="PRIMA, stella a %.2f deg" % inner)
    axc.plot(r, arcfrac(np.full_like(r, outer), r), ":", color="0.55", lw=1.8,
             label="PRIMA, stella a %.2f deg" % outer)
    axc.plot(r, arcfrac(np.full_like(r, d_after), r), "-", color="k", lw=2.2,
             label="DOPO, stella a %.3f deg" % d_after)
    for x in (*lost, *gain):
        axc.axvline(x, color="0.7", lw=0.6, zorder=0)

    axc.set_xlim(0, 4.2)
    axc.set_ylim(-0.03, 1.08)
    axc.set_xlabel("raggio dalla stella (deg)")
    axc.set_ylabel("frazione dell'anello coperta da questa visita")
    axc.set_title("Il nudge sposta i BORDI della copertura, non il centro",
                  fontsize=10.5)
    axc.legend(fontsize=8.5, loc="upper right")
    axc.grid(alpha=0.25, lw=0.5)
    axc.text(0.22, 0.52, "deficit\n%.2f-%.2f" % lost, fontsize=8,
             color="#d62728", ha="left")
    axc.text(3.55, 0.52, "eccesso\n%.2f-%.2f" % gain, fontsize=8,
             color="#2ca02c", ha="right")

    fig.suptitle("Il detailer non buca il cielo attorno alla stella: "
                 "sposta un anello sottile di copertura da %.2f a %.2f deg"
                 % (lost[0], gain[1]), fontsize=11, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    p = os.path.join(FIGS, "fig1_geometria_nudge.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("scritto", p)
    print("  deficit atteso  %.3f - %.3f deg (larghezza %.3f)"
          % (*lost, lost[1] - lost[0]))
    print("  eccesso atteso  %.3f - %.3f deg (larghezza %.3f)"
          % (*gain, gain[1] - gain[0]))


def fig8_empirico():
    """Profilo radiale e dose-response misurati, vs gli anelli dei preset."""
    fig, (axr, axm) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # ------------------------------------------------------ profilo radiale
    lo = np.array([a for a, _, _, _ in E.RADIAL_PROFILE])
    hi = np.array([b for _, b, _, _ in E.RADIAL_PROFILE])
    nexp = np.array([n for _, _, n, _ in E.RADIAL_PROFILE], dtype=float)
    nlab = np.array([k for *_, k in E.RADIAL_PROFILE], dtype=float)
    rate = 100.0 * nlab / nexp
    # errore binomiale, solo indicativo: le esposizioni non sono indipendenti
    err = 100.0 * np.sqrt(nlab * (1 - nlab / nexp)) / nexp

    axr.bar(0.5 * (lo + hi), rate, width=0.045, color="#d62728", alpha=0.85,
            yerr=err, ecolor="0.3", capsize=2, zorder=3,
            label="tasso di etichettatura misurato")
    for (inner, outer, col), y in zip(PRESETS.values(), (41, 38, 35)):
        axr.axvspan(inner, outer, color=col, alpha=0.18, lw=0, zorder=1)
        axr.plot([inner, outer], [y, y], color=col, lw=3.5, solid_capstyle="butt")
    for lab, (inner, outer, col), y in zip(PRESETS, PRESETS.values(),
                                           (41, 38, 35)):
        axr.text(outer + 0.012, y, lab, color=col, fontsize=8, va="center")
    axr.axhline(E.RATE_NO_STAR, color="0.4", lw=1.0, ls=":",
                label="tasso senza stella in anello (%.3f %%)" % E.RATE_NO_STAR)

    axr.set_xlim(1.69, 2.36)
    axr.set_ylim(0, 45)
    axr.set_xlabel("separazione stella-boresight (deg)")
    axr.set_ylabel("esposizioni etichettate horseshoe (%)")
    axr.set_title("Il meccanismo vive in 2.00-2.10 deg, con bordo netto\n"
                  "(stelle V < %.1f, %d esposizioni, %d notti)"
                  % (E.WIN_VMAX, sum(nexp), E.WIN_NIGHTS), fontsize=10)
    axr.legend(fontsize=8, loc="center left")
    axr.grid(alpha=0.25, lw=0.5, axis="y")

    # ------------------------------------------------------- dose-response
    vc = np.array([0.5 * (a + b) for a, b, _, _ in E.MAG_DOSE])
    vw = np.array([b - a for a, b, _, _ in E.MAG_DOSE])
    mexp = np.array([n for _, _, n, _ in E.MAG_DOSE], dtype=float)
    mlab = np.array([k for *_, k in E.MAG_DOSE], dtype=float)
    mrate = 100.0 * mlab / mexp
    merr = 100.0 * np.sqrt(mlab * (1 - mlab / mexp)) / mexp

    axm.bar(vc, mrate, width=vw * 0.9, color="#1f77b4", alpha=0.85,
            yerr=merr, ecolor="0.3", capsize=2, zorder=3)
    for x, y, e, n, k in zip(vc, mrate, merr, mexp, mlab):
        axm.text(x, min(y + e + 1.2, 43.0), "%d/%d" % (k, n), ha="center",
                 fontsize=7.5, color="0.25")
    axm.axhline(E.RATE_NO_STAR, color="0.4", lw=1.0, ls=":",
                label="nessuna stella in anello (%.3f %%)" % E.RATE_NO_STAR)
    for m, col in zip((4, 5, 6), ("#1f77b4", "#2ca02c", "#d62728")):
        axm.axvline(m, color=col, lw=2.0, ls="--", alpha=0.8)
        axm.text(m, 47, "mag_limit\nsimulato %d" % m, color=col, fontsize=7.5,
                 ha="center", va="top")

    axm.set_xlim(-2.2, 6.6)
    axm.set_ylim(0, 52)
    axm.set_xlabel("V della stella in anello")
    axm.set_ylabel("esposizioni etichettate horseshoe (%)")
    axm.set_title("Il meccanismo si spegne fra V = 3 e V = 4.5\n"
                  "(Cochran-Armitage z = -10.8, brillanti/deboli 9.4x)",
                  fontsize=10)
    axm.legend(fontsize=8, loc="upper right")
    axm.grid(alpha=0.25, lw=0.5, axis="y")

    fig.suptitle("Il horseshoe misurato sulle immagini: le run simulate "
                 "proteggono 2 mag piu' a fondo del necessario, e l'anello "
                 "e' spostato", fontsize=11, y=1.00)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = os.path.join(FIGS, "fig8_horseshoe_empirico.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("scritto", p)


if __name__ == "__main__":
    print("frame: %d esposizioni, %d etichette (%.3f %%), %d stelle responsabili"
          % (E.N_EXP_TOT, E.N_LAB_TOT, E.RATE_TOT, E.N_STARS_RESPONSIBLE))
    print("tetto al beneficio: %.1f %% (V<2) ... %.1f %% (V<4.5)"
          % (100 * E.CAP_V2, 100 * E.CAP_ALL))
    print("beneficio ancorato, (2.000, 2.050, V=2.0) = %.3f  [atteso %.3f]"
          % (E.benefit(2.000, 2.050, 2.0), 35 / 105))
    fig1_cartoon()
    fig8_empirico()
