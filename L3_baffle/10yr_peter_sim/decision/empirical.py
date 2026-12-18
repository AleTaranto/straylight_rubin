"""Dati empirici del horseshoe, estratti da zemax_geometry/horseshoe_summary.txt.

Sono i numeri del lato BENEFICIO, quelli che il notebook comp_near_bright.ipynb
non usa: il notebook misura solo il costo (artifact di coverage introdotto dal
detailer) e tratta il limite fisico come incognita. Qui il limite e' misurato.

Frame dell'analisi: 72946 esposizioni su 160 notti ispezionate, 105 esposizioni
etichettate "horseshoe" (0.144%), su 48 notti e 62 run contigue. Il test
primario e' notte-aware (la dimensione campionaria effettiva e' il numero di
notti, non di esposizioni).
"""

import numpy as np

# ---------------------------------------------------------------- frame globale
N_EXP_TOT = 72946        # esposizioni ispezionate
N_LAB_TOT = 105          # esposizioni etichettate horseshoe
RATE_TOT = 100.0 * N_LAB_TOT / N_EXP_TOT          # 0.144 %
N_STARS_RESPONSIBLE = 9  # stelle distinte che producono le etichette in-anello

# Cella vincente dello scan (1759 anelli x 5 tier di brillantezza, 8795 celle):
# [2.000, 2.050) deg con una stella piu' brillante di V = 2.0.
WIN_INNER, WIN_OUTER, WIN_VMAX = 2.000, 2.050, 2.0
WIN_Z = 42.77            # z di ricorrenza (null attende 0.15 +/- 0.39 notti)
WIN_P = 0.0050           # p family-wise, il piu' conservativo dei due null
WIN_NIGHTS = 17          # notti con etichette in-anello

# ------------------------------------------------- profilo radiale (V < 2.0)
# Bordo netto a 2.000: sotto non c'e' NIENTE. "A sharp drop either side is a
# mechanism edge". Questo e' il dato che dice che il preset 0 (1.95-2.05) spreca
# meta' della sua larghezza sotto 2.00 e manca 2.05-2.10.
# (r_lo, r_hi, n_esposizioni, n_etichettate)
RADIAL_PROFILE = [
    (1.700, 1.750, 66, 0),
    (1.750, 1.800, 61, 0),
    (1.800, 1.850, 56, 0),
    (1.850, 1.900, 88, 1),
    (1.900, 1.950, 95, 0),
    (1.950, 2.000, 63, 0),
    (2.000, 2.050, 118, 35),   # <- vincente
    (2.050, 2.100, 140, 6),
    (2.100, 2.150, 59, 0),
    (2.150, 2.200, 56, 3),
    (2.200, 2.250, 63, 0),
    (2.250, 2.300, 47, 0),
    (2.300, 2.350, 62, 0),
]

# -------------------------------------- dose-response sull'anello vincente
# Tutte le magnitudini, non solo V<2. Cochran-Armitage z = -10.77, p = 0.0000:
# il tasso cala al calare della brillantezza. Rapporto brillanti/deboli 9.4x.
# Il meccanismo si spegne fra V = 3 e V = 4.5.
# (V_lo, V_hi, n_esposizioni, n_etichettate)
MAG_DOSE = [
    (-2.0, 0.0, 9, 4),
    (0.0, 1.0, 65, 13),
    (1.0, 2.0, 44, 18),
    (2.0, 3.0, 103, 11),
    (3.0, 4.5, 724, 14),
]
RATE_NO_STAR = 0.062     # % di esposizioni etichettate senza stella in anello

# Coerenza interna: 4 + 13 + 18 = 35, cioe' esattamente le etichettate V<2 del
# bin vincente nel profilo radiale. Le due tabelle sono marginali dello stesso
# campione, e questo permette di fattorizzarle.
N_LAB_WIN_V2 = 4 + 13 + 18          # 35
N_LAB_WIN_ALL = sum(k for *_, k in MAG_DOSE)   # 60

# Tetto al beneficio: anche un detailer perfetto sull'anello vincente non puo'
# toccare le etichette che non hanno nessuna stella brillante in anello.
CAP_V2 = N_LAB_WIN_V2 / N_LAB_TOT       # 0.333 -> il 33% citato nel summary
CAP_ALL = N_LAB_WIN_ALL / N_LAB_TOT     # 0.571 estendendo a V < 4.5

# ----------------------------------------------------- frame del meccanismo
# Caveat da mettere in cima, non in fondo: l'eccesso di concentrazione e'
# maggiore nel frame del CIELO che in quello della CAMERA, e il summary
# conclude "pointing repetition is the more economical explanation". Con ~1
# stella per esposizione in anello i tre frame non sono separabili dalla
# telemetria. Il legame stella-artifact e' solido (bordo netto + dose-response
# + leave-one-star-out), il meccanismo ottico non e' confermato.
FRAME_EXCESS = {"camera": 0.048, "horizon": 0.107, "sky": 0.060}

# ----------------------------------------------------- modello di beneficio
_R_LO = np.array([a for a, _, _, _ in RADIAL_PROFILE])
_R_HI = np.array([b for _, b, _, _ in RADIAL_PROFILE])
_R_LAB = np.array([k for *_, k in RADIAL_PROFILE], dtype=float)


def mag_cum(mag_limit):
    """Etichette dell'anello vincente con stella V <= mag_limit (interpolato)."""
    edges = [MAG_DOSE[0][0]] + [hi for _, hi, _, _ in MAG_DOSE]
    cum = np.cumsum([0] + [k for *_, k in MAG_DOSE]).astype(float)
    return float(np.interp(mag_limit, edges, cum))


def benefit(inner, outer, mag_limit):
    """Frazione delle 105 etichette horseshoe che (inner, outer, mag_limit) rimuove.

    Modello fattorizzato: le due tabelle empiriche sono marginali, non una
    distribuzione congiunta, quindi si assume che la distribuzione in
    magnitudine sia la stessa a tutti i raggi. L'ancoraggio e' esatto nel punto
    misurato -- benefit(2.000, 2.050, 2.0) riproduce 35/105 -- e diventa
    extrapolazione fuori da quel punto. Va riportato come tale.
    """
    # Peso radiale: etichette (V<2) nei bin coperti dall'anello candidato,
    # pesate per la FRAZIONE del bin effettivamente coperta. Contare i bin per
    # centro renderebbe 2.01-2.09 equivalente a 1.99-2.11, pur lasciando
    # scoperti i bordi: i bin empirici sono larghi 0.05 deg e l'anello
    # candidato puo' essere piu' fine di cosi'. La sovrapposizione frazionaria
    # assume le etichette uniformi dentro il bin -- e' il meglio che i dati
    # permettono, e non premia anelli che tagliano i bordi.
    frac = np.clip(
        (np.minimum(_R_HI, outer) - np.maximum(_R_LO, inner))
        / (_R_HI - _R_LO), 0.0, 1.0
    )
    lab_r = float((_R_LAB * frac).sum())
    # riscalatura in magnitudine, ancorata a V = 2
    f_mag = mag_cum(mag_limit) / mag_cum(WIN_VMAX)
    return min(lab_r * f_mag, N_LAB_TOT) / N_LAB_TOT


def residual(inner, outer, mag_limit):
    """Frazione di etichette horseshoe che SOPRAVVIVE alla configurazione."""
    return 1.0 - benefit(inner, outer, mag_limit)
