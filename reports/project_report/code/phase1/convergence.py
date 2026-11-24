import numpy as np
from survey_tools import analytic_period, drifts, fit_rate
from twobody_propagator import (
    GM_E,
    R_E,
    cOrbitState,
    propagate,
    toCartesian,
    toElements,
)

C = 299792458.0
a_heo = np.cbrt(GM_E * (86164.0905 / 2)**2 / (4 * np.pi**2))
e_heo = 0.72
molniya = {"a": a_heo, "e": e_heo, "i": np.degrees(np.arccos(1 / np.sqrt(5))), "raan": 0, "argp": 270, "nu": 0}


def energy_table(label, state0, a, base_spo, levels=4, norb=2):
    print(f"\nEnergy drift, {label} ({norb} orbits)")
    print(f"{'steps/orbit':>12s}{'max |dE/E|':>14s}{'ratio':>8s}")
    previous = None
    for k in range(levels):
        spo = base_spo * 2**k
        dt = analytic_period(a) / spo
        dE, _ = drifts(propagate(state0, dt, norb * spo))
        err = np.abs(dE).max()
        print(f"{spo:12d}{err:14.2e}{(previous / err if previous else float('nan')):8.1f}")
        previous = err


energy_table("LEO", cOrbitState(400e3), R_E + 400e3, 50)
energy_table("Molniya", toCartesian(molniya), a_heo, 500)

norb = 10
pn = np.degrees(6 * np.pi * GM_E / (C**2 * a_heo * (1 - e_heo**2)))
print(f"\nSpurious argp drift, Molniya ({norb} orbits).  1PN advance = {pn:.3e} deg/orbit")
print(f"{'steps/orbit':>12s}{'drift [deg/orbit]':>20s}{'ratio':>8s}{'fraction of 1PN':>18s}")
previous = None
for spo in (2000, 4000, 8000):
    dt = analytic_period(a_heo) / spo
    states = propagate(toCartesian(molniya), dt, norb * spo)
    argp = np.array([toElements(states[k * spo])["argp"] for k in range(norb + 1)])
    drift = fit_rate(np.arange(norb + 1), argp)
    print(f"{spo:12d}{drift:20.3e}{(previous / drift if previous else float('nan')):8.1f}{drift / pn:18.2f}")
    previous = drift