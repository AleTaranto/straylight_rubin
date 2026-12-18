"""Quick check: do the RA/Dec in BLOCK-T770.ipynb match the named stars (J2000/ICRS)?

Cross-matches against the Hipparcos main catalogue (I/239/hip_main) on VizieR,
using the same mirror list as common/geom_utils.py.
"""

from astropy import units as u
from astropy.coordinates import SkyCoord
from astroquery.vizier import VizierClass

TARGETS = [
    ("Alnair", 109268, "22:08:14.57", "-46:57:54.5"),  # Alnair = alpha Gru = HIP 109268
    ("HIP110130", 110130, "22:18:30.31", "-60:15:50.2"),
    ("HIP98495", 98495, "20:00:34.17", "-72:54:57.4"),
    ("HIP110649", 110649, "22:24:57.31", "-57:48:14.3"),
    ("HIP108626", 108626, "22:00:24.56", "-55:53:14.6"),
    ("HIP110842", 110842, "22:27:21.68", "-58:00:16.0"),
]

MIRRORS = ["vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"]

hips = [str(t[1]) for t in TARGETS]

table = None
for server in MIRRORS:
    try:
        v = VizierClass(
            columns=["HIP", "Vmag", "SpType", "_RA.icrs", "_DE.icrs"],
            vizier_server=server,
        )
        v.ROW_LIMIT = -1
        v.TIMEOUT = 120
        res = v.query_constraints(catalog="I/239/hip_main", HIP="=" + ",".join(hips))
        if res and len(res[0]):
            table = res[0]
            print(f"VizieR: using mirror {server}\n")
            break
        print(f"{server}: query returned no rows")
    except Exception as e:
        print(f"{server} unusable: {type(e).__name__}: {str(e)[:200]}")

if table is None:
    raise SystemExit("no VizieR mirror reachable -- cannot cross-check")

print("columns:", table.colnames, "\n")
ra_col = "_RA_icrs" if "_RA_icrs" in table.colnames else "_RA.icrs"
de_col = "_DE_icrs" if "_DE_icrs" in table.colnames else "_DE.icrs"

by_hip = {int(row["HIP"]): row for row in table}

print(f"{'target':<10} {'HIP':>7} {'sep':>9} {'dRA':>9} {'dDec':>9}  Vmag  catalogue position")
for name, hip, ra, dec in TARGETS:
    mine = SkyCoord(ra, dec, unit=(u.hourangle, u.deg), frame="icrs")
    row = by_hip.get(hip)
    if row is None:
        print(f"{name:<10} {hip:>7}  NOT FOUND in I/239/hip_main")
        continue
    ref = SkyCoord(row[ra_col] * u.deg, row[de_col] * u.deg, frame="icrs")
    sep = mine.separation(ref).arcsec
    import numpy as np
    dra = (mine.ra - ref.ra).wrap_at(180 * u.deg).arcsec * np.cos(mine.dec.rad)
    ddec = (mine.dec - ref.dec).arcsec
    print(
        f"{name:<10} {hip:>7} {sep:8.2f}\" {dra:8.2f}\" {ddec:8.2f}\" {row['Vmag']:5.2f}  "
        f"{ref.to_string('hmsdms', sep=':', precision=2)}"
    )

# --- Is the residual explained by proper motion to some other epoch? ---------
import numpy as np
from astropy.time import Time

v2 = VizierClass(columns=["HIP", "RArad", "DErad", "pmRA", "pmDE"],
                 vizier_server="vizier.cfa.harvard.edu")
v2.ROW_LIMIT = -1
pm = v2.query_constraints(catalog="I/311/hip2", HIP="=" + ",".join(hips))[0]
pm_by_hip = {int(r["HIP"]): r for r in pm}

print("\nresidual vs Hipparcos-2 position propagated to epoch:")
hdr = "  ".join(f"{e:>7.0f}" for e in [1991.25, 2000, 2026])
print(f"{'target':<10} {hdr}   (median separation, arcsec)")
rows = []
for name, hip, ra, dec in TARGETS:
    mine = SkyCoord(ra, dec, unit=(u.hourangle, u.deg), frame="icrs")
    r = pm_by_hip.get(hip)
    if r is None:
        print(f"{name:<10} no Hip2 entry")
        continue
    base = SkyCoord(ra=r["RArad"] * pm["RArad"].unit, dec=r["DErad"] * pm["DErad"].unit,
                    pm_ra_cosdec=r["pmRA"] * u.mas / u.yr,
                    pm_dec=r["pmDE"] * u.mas / u.yr,
                    obstime=Time(1991.25, format="jyear"))
    seps = []
    for ep in [1991.25, 2000.0, 2026.0]:
        moved = base.apply_space_motion(new_obstime=Time(ep, format="jyear"))
        seps.append(mine.separation(moved).arcsec)
    rows.append(seps)
    print(f"{name:<10} " + "  ".join(f"{s:7.2f}" for s in seps))
print(f"{'MEDIAN':<10} " + "  ".join(f"{s:7.2f}" for s in np.median(rows, axis=0)))
