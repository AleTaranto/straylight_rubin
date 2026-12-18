"""Rischio concentrato: stelle brillanti a ~2 deg dai campi DDF.

L'area di cielo alterata del notebook e' una media su tutto il cielo, con una
formula di riempimento che assume stelle distribuite a caso. I DDF sono il
caso in cui quella media non serve: sono pochi campi, la profondita' e' il
prodotto scientifico, e un deficit lassu' vale molto piu' di un deficit
mediato. Se nessun DDF ha una stella brillante nell'anello, il rischio
concentrato e' nullo e si puo' dire; se ce l'ha, e' il primo numero da portare.
"""

import os
import sqlite3
import sys

os.environ.setdefault("RUBIN_SIM_DATA_DIR", "/sdf/data/rubin/shared/rubin_sim_data")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(
    os.path.join(HERE, "..", "..", "sims_featureScheduler_runs5.3",
                 "technical", "horseshoe")))

import numpy as np
import pandas as pd
from rubin_scheduler.utils import angular_separation

from horseshoe_detailer import HorseshoeAvoidanceDetailer

BASELINE_DB = (
    "/sdf/group/rubin/web_data/sim-data/sims_featureScheduler_runs5.3"
    "/baseline/baseline_v5.3.7_10yrs.db"
)
INNER, OUTER = 1.95, 2.10      # unione degli anelli in gioco
V_LIMITS = [2.0, 3.0, 4.0, 4.5, 6.0]


def main():
    hsd = HorseshoeAvoidanceDetailer()
    vmag = np.asarray(hsd.star_mags["V"], dtype=float)
    sra = np.degrees(hsd.star_ra_rad)
    sdec = np.degrees(hsd.star_dec_rad)

    con = sqlite3.connect("file:%s?mode=ro" % BASELINE_DB, uri=True)
    df = pd.read_sql(
        "select fieldRA, fieldDec, scheduler_note, count(*) as n "
        "from observations group by scheduler_note, "
        "round(fieldRA,2), round(fieldDec,2);", con)
    con.close()

    note = df["scheduler_note"].fillna("").str.lower()
    ddf = df[note.str.startswith("dd:") | note.str.startswith("dd: ")].copy()
    print("puntamenti DDF distinti: %d (%d visite)"
          % (len(ddf), int(ddf["n"].sum())))
    if len(ddf) == 0:
        print("nessuna nota DDF riconosciuta; note presenti:")
        print(sorted(set(note))[:40])
        return

    # raggruppa per campo: i DDF sono pochi centri con dithering attorno
    ddf["key"] = (ddf["fieldRA"].round(0).astype(int).astype(str) + "_"
                  + ddf["fieldDec"].round(0).astype(int).astype(str))
    rows = []
    for _, g in ddf.groupby("key"):
        ra0 = float(np.average(g["fieldRA"], weights=g["n"]))
        dec0 = float(np.average(g["fieldDec"], weights=g["n"]))
        sep = angular_separation(sra, sdec, ra0, dec0)
        row = {"RA": round(ra0, 3), "Dec": round(dec0, 3),
               "visite": int(g["n"].sum()),
               "note": g["scheduler_note"].iloc[0]}
        for v in V_LIMITS:
            inring = (sep >= INNER) & (sep <= OUTER) & (vmag <= v)
            row["stelle V<%.1f in %.2f-%.2f" % (v, INNER, OUTER)] = int(inring.sum())
        near = (vmag <= 4.5) & (sep < 4.0)
        row["V<4.5 entro 4 deg"] = int(near.sum())
        row["sep min V<4.5 (deg)"] = (round(float(np.nanmin(sep[vmag <= 4.5])), 3))
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("visite", ascending=False)
    pd.set_option("display.width", 220)
    print("\n" + out.to_string(index=False))
    out.to_csv(os.path.join(HERE, "ddf_check.csv"), index=False)

    tot = out[[c for c in out.columns if c.startswith("stelle V<4.5")]].sum().sum()
    print("\nstelle V<4.5 nell'anello di un DDF, in totale: %d" % tot)
    print("-> rischio concentrato %s" % ("PRESENTE" if tot else "nullo"))


if __name__ == "__main__":
    main()
