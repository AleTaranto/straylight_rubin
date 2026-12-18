from astropy.utils.exceptions import AstropyDeprecationWarning
import warnings

warnings.filterwarnings(
    "ignore",
    category=AstropyDeprecationWarning,
)
from astroquery.vizier import VizierClass
import numpy as np
import pathlib
import re
from astropy.time import Time
from skyfield.api import load, Loader

# Anchored to this module's location, not the CWD: geom_utils is imported from
# several topic directories, so a relative path would resolve differently in each.
# Note skyfield's load() does NOT accept absolute paths (it joins the filename
# onto its loader directory), hence a Loader pointed at data/ephemeris/ and the
# bare filename below. A missing kernel would otherwise be silently re-downloaded
# from JPL (32 MB), so check first and fail loudly.
BSP_NAME = "de440s.bsp"
BSP_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "ephemeris"
BSP_PATH = BSP_DIR / BSP_NAME
_eph_load = Loader(str(BSP_DIR), verbose=False)
from astropy.coordinates import EarthLocation, SkyCoord, AltAz 
from astropy import units as u
import io
from time import sleep, time
from contextlib import redirect_stdout, redirect_stderr


def get_obj_position(mjd,obj):
    
    # Input time in MJD
    time_astropy = Time(mjd, format='mjd')
    ts = load.timescale()
    time = ts.tdb(jd=time_astropy.jd)

    # Load ephemeris
    if not BSP_PATH.exists():
        raise FileNotFoundError(f"ephemeris kernel missing: {BSP_PATH}")

    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        eph = _eph_load(BSP_NAME)

    # Observer (optional: for topocentric correction)
    earth = eph['earth']
    object = eph[obj]

    # Get position of the Moon from Earth's center (geocentric)
    moon_position = earth.at(time).observe(object).apparent()
    ra_moon, dec_moon, _ = moon_position.radec()

    ra_deg = ra_moon.hours * 15  # Convert hours to degrees
    dec_deg = dec_moon.degrees  # Already in degrees

    # Moon's position as SkyCoord
    moon_coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame='icrs')

    return moon_coord

def convert_radec_to_altaz(loc, t, radecCoord):
    if not isinstance(t, Time):
        t = Time(t)
    
    loc = EarthLocation.of_site(loc)
    altaz = AltAz(location=loc, obstime=t)
    radecCoord = SkyCoord(radecCoord)
    return radecCoord.transform_to(altaz)
    
class _HTTPVizier(VizierClass):
    """Vizier client that talks plain HTTP.

    astroquery hardcodes an "https://" prefix in _server_to_url(), but some
    mirrors (china-vo) serve no TLS at all, so the only way to reach them is
    to rewrite the scheme.
    """

    def _server_to_url(self, return_type='votable'):
        return super()._server_to_url(return_type=return_type).replace("https://", "http://", 1)


# Tried in order. All serve the same catalogues with the same columns. CfA
# (https://vizier.cfa.harvard.edu/) leads: the CDS primary is often unreachable
# from the SLAC network (the outbound proxy answers 503 to CONNECT), while CfA
# speaks https and is the fastest from here. china-vo is http-only, so it goes
# last.
VIZIER_MIRRORS = [
    ("vizier.cfa.harvard.edu", VizierClass),
    ("vizier.cds.unistra.fr", VizierClass),
    ("vizier.china-vo.org", _HTTPVizier),
]

# Two, not three: a dead mirror costs ~60 s per attempt (the proxy swallows the
# CONNECT until requests gives up), and the point of retrying is to ride out a
# blip, not to wait on an outage -- that is what the next mirror is for.
_VIZIER_ATTEMPTS = 2

# Mirror that answered last, tried first next time. Walking the full list costs
# ~2 min when the primary is down, and find_bright_stars is called once per
# visit in a loop, so without this the dead-primary penalty is paid every call.
_vizier_last_good = None

# A broken mirror answers HTTP 200 and reports the failure inside the VOTable:
# CfA sends <INFO ID="Error" value="The database is not currently reachable."/>
# when its Postgres backend is down, china-vo sends QUERY_STATUS=ERROR when its
# stats table has a corrupt page. astroquery parses both into an empty
# TableList, which is exactly what a healthy mirror returns for a field with no
# matching star -- so without reading these markers a mirror outage is
# indistinguishable from "no bright stars here" and would silently yield
# starless ZPL files. A healthy empty answer carries neither marker.
_VIZIER_ERROR_RE = re.compile(
    rb'<INFO[^>]*\bID="Error"'
    rb'|<INFO[^>]*name="QUERY_STATUS"[^>]*value="ERROR"',
    re.IGNORECASE)
_VIZIER_ERROR_MSG_RE = re.compile(rb'<INFO[^>]*name="Error"[^>]*value="([^"]*)"', re.IGNORECASE)


def _vizier_server_error(response):
    """Return the mirror's in-band error message, or None if the answer is sound."""
    content = response.content
    if not _VIZIER_ERROR_RE.search(content):
        return None

    for msg in _VIZIER_ERROR_MSG_RE.findall(content):
        msg = msg.decode(errors="replace").strip()
        if msg:
            return msg
    return "unspecified VizieR server error"


def _query_hipparcos(center, max_dist, mag_filter_dict):
    """Query the Hipparcos main catalogue, failing over between VizieR mirrors.

    Returns a TableList, which is empty when the field genuinely holds no star
    passing mag_filter_dict. Raises if every mirror is unusable, rather than
    passing an outage off as an empty sky.
    """
    global _vizier_last_good

    # Sorting is stable, so this only lifts the last known-good mirror to the
    # front and otherwise preserves the configured preference order.
    mirrors = sorted(VIZIER_MIRRORS, key=lambda m: m[0] != _vizier_last_good)
    last_error = None

    for server, vizier_cls in mirrors:
        vizier = vizier_cls(columns=["HIP", "Vmag", "_RA.icrs", "_DE.icrs"],
                            column_filters=mag_filter_dict,
                            vizier_server=server)
        vizier.ROW_LIMIT = -1
        vizier.TIMEOUT = 300

        for attempt in range(_VIZIER_ATTEMPTS):
            try:
                # Async + explicit parse, so the raw VOTable can be screened for
                # the in-band error markers before it is turned into tables.
                response = vizier.query_region_async(
                    center,
                    radius=max_dist * u.deg,
                    catalog="I/239/hip_main",
                    cache=False
                )
                response.raise_for_status()
                result = vizier._parse_result(response)

                # Screen for the in-band markers only when nothing came back:
                # china-vo routinely appends a failed METAstat bookkeeping
                # UPDATE to an otherwise complete table, so treating any error
                # marker as fatal would throw away good data. An error only
                # means the mirror is unusable if it also returned no rows.
                if len(result) == 0 or len(result[0]) == 0:
                    server_error = _vizier_server_error(response)
                    if server_error:
                        raise RuntimeError(f"{server} reported: {server_error}")

                if server != _vizier_last_good:
                    print(f"VizieR: using mirror {server}")
                    _vizier_last_good = server
                return result

            except Exception as e:
                last_error = e
                if attempt < _VIZIER_ATTEMPTS - 1:
                    sleep(2 ** attempt)

        print(f"VizieR: {server} unusable ({type(last_error).__name__}: "
              f"{str(last_error)[:120]}), trying next mirror")

    raise RuntimeError(
        f"all VizieR mirrors failed ({', '.join(s for s, _ in VIZIER_MIRRORS)}); "
        f"last error: {last_error!r}"
    ) from last_error


def find_bright_stars(center, max_dist, sorting='Vmag', mag_filter_dict = {"Vmag": "<4"},limit=5):

    # Query sul catalogo Hipparcos piu leggero tanto mi interessano solo le stelle piu brillanti che ci sono anche qua
    result = _query_hipparcos(center, max_dist, mag_filter_dict)

    # Reached only when the query really matched nothing: a mirror outage would
    # have raised in _query_hipparcos instead of arriving here as an empty list.
    if len(result) == 0 or len(result[0]) == 0:
        return None

    stars = result[0][['HIP', 'Vmag', '_RA.icrs', '_DE.icrs']]
    starCoord = SkyCoord(ra=stars['_RA.icrs'], dec=stars['_DE.icrs'], unit=(u.deg, u.deg), frame='icrs')

    radial_distance= starCoord.separation(center).deg
    stars['Radial_Distance'] = radial_distance
    # stars=stars[stars['Radial_Distance']>15]
    stars.sort(keys=sorting)

    # if len(stars) > 3:
    #     # print(f"Found {len(result[0])} stars in the specified region. Limiting to 5 brightest stars.")
    #     stars = stars[:limit]
    
    return stars[:limit+1] #[stars['Radial_Distance']>19]
    
def get_pos_ang(target, center, loc, tobs):
    # Convert to AltAz
    target_altaz = convert_radec_to_altaz(loc, tobs, target)
    center_altaz = convert_radec_to_altaz(loc, tobs, center)

    # Compute angular separation (great-circle distance)
    sep = target_altaz.separation(center_altaz)

    # Compute position angle from center to target, measured East of North (on the sphere)
    pa = center_altaz.position_angle(target_altaz)

    # Return both separation and position angle (in degrees)
    # For hour angle-like offset, you may want to return pa.to(u.deg).value
    return pa
    # return pa.to(u.deg).value
    