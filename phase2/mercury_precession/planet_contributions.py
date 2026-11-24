'''
Contribution of each planet to Mercury's perihelion precession.

Each run integrates the Sun, Mercury and one other planet for 200 years (Yoshida, h = 0.1 day).
The integrator's own precession, from a Sun-and-Mercury run, is subtracted. Two rates are given:
the longitude of perihelion varpi = Omega + omega in the fixed J2000 ecliptic, and the rotation of
the perihelion within Mercury's orbital plane, varpi_dot - Omega_dot (1 - cos i). Clemence's (1947)
values are listed for comparison.
Runtime: about five minutes.
'''
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nbody_integrator"))
from nbody import (  # noqa: E402, RUF100
    ARCSEC_PER_RAD,
    DAYS_PER_CENTURY,
    DAYS_PER_YEAR,
    PLANETS,
    elements,
    newtonian,
    propagate,
    rate,
    solar_system,
)

H, YEARS, SAVE = 0.1, 200, 10
N = int(YEARS * DAYS_PER_YEAR / H)
CLEMENCE = {"Venus": 277.856, "EMB": 90.038, "Mars": 2.536, "Jupiter": 153.584,
            "Saturn": 7.302, "Uranus": 0.141, "Neptune": 0.042}


def mercury(names):
    gm, r, v = solar_system(names)
    t, R, V = propagate(r, v, H, N, newtonian(gm), "yoshida", save_every=SAVE)
    el = elements(R[:, 1] - R[:, 0], V[:, 1] - V[:, 0], gm[0] + gm[1])
    return t, np.unwrap(el["varpi"]), np.unwrap(el["raan"]), el["i"].mean()


def per_century(t, x):
    return rate(t, x) * DAYS_PER_CENTURY * ARCSEC_PER_RAD


t, varpi0, node0, _ = mercury(["Mercury"])
print(f"{'planet':10s}{'fixed ecliptic':>16s}{'in orbit plane':>16s}{'Clemence':>12s}   [arcsec/century]")
totals = np.zeros(3)
for name in PLANETS[1:]:
    _, varpi, node, inc = mercury(["Mercury", name])
    fixed = per_century(t, varpi - varpi0)
    in_plane = fixed - per_century(t, node - node0) * (1 - np.cos(inc))
    totals += (fixed, in_plane, CLEMENCE[name])
    print(f"{name:10s}{fixed:16.3f}{in_plane:16.3f}{CLEMENCE[name]:12.3f}")
print(f"{'sum':10s}{totals[0]:16.3f}{totals[1]:16.3f}{totals[2]:12.3f}")
