'''
Check the analytic Yukawa precession against direct integration of the Sun and Mercury.

For each range lambda, alpha is chosen so that the analytic advance is 100 arcsec per century.
Each run is 100 years with Yoshida at h = 0.1 day; the integrator's own precession, from a Newtonian
run, is subtracted as in the Mercury section. Runtime: about four minutes.
'''
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nbody_integrator"))
from nbody import (solar_system, newtonian, propagate, elements, rate, ELEMENTS,  # noqa: E402
                   DAYS_PER_YEAR, DAYS_PER_CENTURY, ARCSEC_PER_RAD)
from yukawa import yukawa_accelerations, precession_per_century  # noqa: E402

H, YEARS, SAVE = 0.1, 100, 10
N = int(YEARS * DAYS_PER_YEAR / H)
TARGET = 100.0
a, e = ELEMENTS["Mercury"][:2]
gm, r, v = solar_system(["Mercury"])


def varpi(accel):
    t, R, V = propagate(r, v, H, N, accel, "yoshida", save_every=SAVE)
    return t, np.unwrap(elements(R[:, 1] - R[:, 0], V[:, 1] - V[:, 0], gm.sum())["varpi"])


t, floor = varpi(newtonian(gm))
print(f"Sun and Mercury, {YEARS} years, h = {H} day; integrator floor subtracted")
print(f"{'lambda [AU]':>12s}{'alpha':>12s}{'analytic':>11s}{'simulated':>11s}{'ratio':>9s}   [arcsec/century]")
for lam, sign in ((0.1, 1), (0.2, 1), (0.387, 1), (0.387, -1), (1.0, 1), (3.0, 1)):
    alpha = sign * TARGET / precession_per_century(a, e, 1.0, lam)
    _, w = varpi(lambda r, v, alpha=alpha, lam=lam: yukawa_accelerations(r, gm, alpha, lam))
    simulated = rate(t, w - floor) * DAYS_PER_CENTURY * ARCSEC_PER_RAD
    analytic = sign * TARGET
    print(f"{lam:12.3f}{alpha:12.3e}{analytic:11.2f}{simulated:11.3f}{simulated / analytic:9.4f}")
