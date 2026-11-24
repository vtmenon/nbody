'''
Perihelion precession of Mercury.

Four runs of 200 years with Yoshida's integrator, h = 0.1 day:
  A  Sun and Mercury, Newtonian          -> the integrator's own precession (the floor)
  B  Sun and Mercury, with the 1PN term  -> B - A is the relativistic precession
  C  all eight planets, Newtonian        -> C - A is the precession caused by the planets
  D  all eight planets, with the 1PN term -> D - C is the relativistic precession with planets present
The rate is the slope of Mercury's heliocentric longitude of perihelion, in arcsec per century.
Runtime: about five minutes.
'''
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nbody_integrator"))
from nbody import (solar_system, accelerations, propagate, elements, rate, C_LIGHT, GM_SUN,  # noqa: E402
                   ELEMENTS, PLANETS, DAYS_PER_YEAR, DAYS_PER_CENTURY, ARCSEC_PER_RAD)

FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
H, YEARS = 0.1, 200
N = int(YEARS * DAYS_PER_YEAR / H)
SAVE = 10                                             # one sample per day


def pn_acceleration(r, v, gm):
    '''First post-Newtonian (Schwarzschild, harmonic gauge) acceleration of each planet about the Sun:
    a = GM/(c^2 r^3) [ (4GM/r - v^2) r + 4 (r.v) v ], with r, v relative to the Sun.
    The Sun receives the equal and opposite momentum change.'''
    dr, dv = r[1:] - r[0], v[1:] - v[0]
    mu = gm[0]
    rn = np.linalg.norm(dr, axis=1)[:, None]
    v2 = np.sum(dv * dv, axis=1)[:, None]
    rv = np.sum(dr * dv, axis=1)[:, None]
    a = mu / (C_LIGHT**2 * rn**3) * ((4 * mu / rn - v2) * dr + 4 * rv * dv)
    out = np.zeros_like(r)
    out[1:] = a
    out[0] = -(gm[1:] @ a) / gm[0]
    return out


def mercury_varpi(names, relativity):
    '''Integrate and return times, Mercury's longitude of perihelion and node (unwrapped, radians),
    and its mean inclination.'''
    gm, r, v = solar_system(names)
    k = names.index("Mercury") + 1
    if relativity:
        def accel(r, v):
            return accelerations(r, gm) + pn_acceleration(r, v, gm)
    else:
        def accel(r, v):
            return accelerations(r, gm)
    t, R, V = propagate(r, v, H, N, accel, "yoshida", save_every=SAVE, implicit=relativity)
    el = elements(R[:, k] - R[:, 0], V[:, k] - V[:, 0], gm[0] + gm[k])
    return t, np.unwrap(el["varpi"]), np.unwrap(el["raan"]), el["i"].mean()


def per_century(t, varpi):
    return rate(t, varpi) * DAYS_PER_CENTURY * ARCSEC_PER_RAD


a, e = ELEMENTS["Mercury"][:2]
T = 2 * np.pi * np.sqrt(a**3 / GM_SUN)
gr_analytic = 6 * np.pi * GM_SUN / (C_LIGHT**2 * a * (1 - e**2)) * DAYS_PER_CENTURY / T * ARCSEC_PER_RAD
print(f"Analytic 1PN advance 6 pi GM / (c^2 a (1-e^2)): {gr_analytic:.4f} arcsec/century")
print(f"Runs: {YEARS} years, h = {H} day, {N} steps each\n")

runs = {}
for label, names, relativity in (("A", ["Mercury"], False), ("B", ["Mercury"], True),
                                 ("C", PLANETS, False), ("D", PLANETS, True)):
    t, w, node, inc = mercury_varpi(names, relativity)
    runs[label] = (t, w, node, inc)
    print(f"  run {label}: {per_century(t, w):10.4f} arcsec/century")

t = runs["A"][0]
floor = per_century(t, runs["A"][1])
gr_alone = per_century(t, runs["B"][1] - runs["A"][1])
planets = per_century(t, runs["C"][1] - runs["A"][1])
gr_with_planets = per_century(t, runs["D"][1] - runs["C"][1])
total = per_century(t, runs["D"][1] - runs["A"][1])
print(f"\nIntegrator floor (A):                     {floor:9.4f} arcsec/century")
print(f"Relativity, Sun and Mercury (B - A):      {gr_alone:9.4f}   analytic {gr_analytic:.4f}")
print(f"Planets, Newtonian (C - A):               {planets:9.2f}")
print(f"Relativity with planets present (D - C):  {gr_with_planets:9.4f}")
print(f"Planets plus relativity (D - A):          {total:9.2f}")

# varpi = Omega + omega is measured partly in the fixed ecliptic and partly in Mercury's orbital plane.
# The rotation of the perihelion within the orbital plane is omega_dot + Omega_dot cos i, which differs
# from varpi_dot by Omega_dot (1 - cos i). Clemence (1947) gives 531.50 arcsec/century for the planets.
node = per_century(t, runs["C"][2] - runs["A"][2])
in_plane = planets - node * (1 - np.cos(runs["C"][3]))
print(f"\nMercury's node, planets (C - A):          {node:9.2f} arcsec/century")
print(f"Planets, perihelion rotation in the orbital plane: {in_plane:.2f}   (fixed ecliptic {planets:.2f};"
      f" Clemence 531.50)")

years = t / DAYS_PER_YEAR
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.plot(years, (runs["C"][1] - runs["A"][1]) * ARCSEC_PER_RAD, linewidth=0.6, label="planets (C - A)")
ax1.plot(years, (runs["D"][1] - runs["A"][1]) * ARCSEC_PER_RAD, linewidth=0.6, label="planets and 1PN (D - A)")
ax1.set(xlabel="time [years]", ylabel="change in longitude of perihelion [arcsec]",
        title="Mercury's perihelion advance")
ax1.legend()
ax2.plot(years, (runs["B"][1] - runs["A"][1]) * ARCSEC_PER_RAD, linewidth=0.8, label="Sun and Mercury (B - A)")
ax2.plot(years, (runs["D"][1] - runs["C"][1]) * ARCSEC_PER_RAD, linewidth=0.8, label="with planets (D - C)")
ax2.plot(years, gr_analytic * years / 100, "--", color="grey", linewidth=0.8, label="analytic")
ax2.set(xlabel="time [years]", ylabel="relativistic advance [arcsec]", title="1PN contribution")
ax2.legend()
fig.tight_layout()
fig.savefig(FIG / "mercury_precession.png", dpi=150)
plt.show()
