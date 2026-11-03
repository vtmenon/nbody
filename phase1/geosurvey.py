
from functools import partial

import numpy as np
from survey_tools import wrap_diff
from twobody_propagator import (
    GM_E,
    GM_SUN,
    J2_E,
    N_SUN,
    OBLIQUITY,
    OMEGA_E,
    R_E,
    acceleration,
    cOrbitState,
    j2Acceleration,
    propagate,
    sunPosition,
    thirdBodyAcceleration,
)

r_geo = (GM_E / OMEGA_E**2) ** (1 / 3)
r_solar = (GM_E / (2 * np.pi / 86400)**2) ** (1 / 3)
print(f"r_GEO = {r_geo / 1e3:.3f} km, altitude = {(r_geo - R_E) / 1e3:.3f} km")
print(f"using the 86400 s solar day instead puts it {(r_solar - r_geo) / 1e3:.1f} km too high")

T = 2 * np.pi / OMEGA_E
spo = 200
dt = T / spo


def longitude_drift(states, t):
    lon = np.degrees(np.arctan2(states[:, 1], states[:, 0]) - OMEGA_E * t)
    return wrap_diff(lon, lon[0])


def report(label, states, t):
    r = np.linalg.norm(states[:, :3], axis=1)
    print(f"{label:34s} max |longitude change| = {np.abs(longitude_drift(states, t)).max():9.2e} deg,"
          f"  max |r - r0| = {np.abs(r - r[0]).max():9.2e} m")


n = 10 * spo
t = dt * np.arange(n + 1)
report("two-body", propagate(cOrbitState(r_geo - R_E), dt, n), t)

jtwo = [acceleration, j2Acceleration]
report("J2, started at the two-body radius", propagate(cOrbitState(r_geo - R_E), dt, n, jtwo), t)

r_j2 = r_geo
for _ in range(10):
    r_j2 = (GM_E * (1 + 1.5 * J2_E * (R_E / r_j2)**2) / OMEGA_E**2) ** (1 / 3)
print(f"J2 moves the synchronous radius by {(r_j2 - r_geo) / 1e3:.3f} km")
state_j2 = np.array([r_j2, 0.0, 0.0, 0.0, OMEGA_E * r_j2, 0.0])
report("J2, started at the corrected radius", propagate(state_j2, dt, n, jtwo), t)

sun = partial(thirdBodyAcceleration, mu3=GM_SUN, bodyPosition=sunPosition)
year = 365.25 * 86400
n = round(year / dt)
t = dt * np.arange(n + 1)
states = propagate(cOrbitState(r_geo - R_E), dt, n, [acceleration, sun])
h = np.cross(states[:, :3], states[:, 3:])
incl = np.degrees(np.arctan2(np.hypot(h[:, 0], h[:, 1]), h[:, 2]))
rate = np.polyfit(t / year, incl, 1)[0]
predicted = np.degrees(0.375 * (N_SUN**2 / OMEGA_E) * np.sin(2 * OBLIQUITY) * year)
print(f"\nSun only, {n} steps over one year:  inclination after 1 year = {incl[-1]:.4f} deg")
print(f"  fitted rate {rate:.4f} deg/yr   analytic (3/8)(n_sun^2/n) sin(2 eps) = {predicted:.4f} deg/yr")