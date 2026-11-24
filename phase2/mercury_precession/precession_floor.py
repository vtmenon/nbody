'''
The integrator's own perihelion precession for the Sun-Mercury two-body problem.

With purely Newtonian gravity the true precession is zero, so whatever rate the fixed-step Yoshida
integrator produces is numerical. It should fall by 16 per halving of the step (fourth order).
Runtime: about one minute.
'''
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nbody_integrator"))
from nbody import (solar_system, newtonian, propagate, elements, rate,  # noqa: E402
                   DAYS_PER_YEAR, DAYS_PER_CENTURY, ARCSEC_PER_RAD)

YEARS = 100
gm, r, v = solar_system(["Mercury"])
print(f"Sun and Mercury, Newtonian, Yoshida, {YEARS} years")
print(f"{'h [days]':>9s}{'steps/orbit':>13s}{'spurious rate [arcsec/century]':>33s}{'ratio':>8s}")
previous = None
for h in (1.0, 0.5, 0.25, 0.1):
    t, R, V = propagate(r, v, h, int(YEARS * DAYS_PER_YEAR / h), newtonian(gm), "yoshida",
                        save_every=max(1, int(round(1 / h))))
    varpi = elements(R[:, 1] - R[:, 0], V[:, 1] - V[:, 0], gm.sum())["varpi"]
    floor = rate(t, varpi) * DAYS_PER_CENTURY * ARCSEC_PER_RAD
    ratio = previous / floor if previous is not None and h != 0.1 else float("nan")
    print(f"{h:9.2f}{87.969 / h:13.0f}{floor:33.4f}{ratio:8.1f}")
    previous = floor
