'''
Validation of the N-body integrators.

1. Two-body period against Kepler's third law.
2. Long-run energy error: RK4 against leapfrog and Yoshida (Sun, Jupiter, Saturn, 10,000 years).
3. Convergence order (Sun and Mercury).
4. Angular momentum conservation.
5. Time reversibility.
6. The full solar system for 1000 years.
Figures are saved in figures/ next to this file. Runtime: about two minutes.
'''
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from nbody import (
    DAYS_PER_YEAR,
    PLANETS,
    angular_momentum,
    elements,
    energy,
    newtonian,
    propagate,
    solar_system,
)

FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
METHODS = ("leapfrog", "yoshida", "rk4")


def rel(x):
    return np.abs((x - x[0]) / x[0])


# --- 1. Two-body period ---------------------------------------------------------------------
gm, r, v = solar_system(["EMB"])
h, years = 1.0, 20
t, R, V = propagate(r, v, h, int(years * DAYS_PER_YEAR / h), newtonian(gm))
dr, dv = R[:, 1] - R[:, 0], V[:, 1] - V[:, 0]
mu = gm.sum()
a = 1 / (2 / np.linalg.norm(dr[0]) - dv[0] @ dv[0] / mu)
T_kepler = 2 * np.pi * np.sqrt(a**3 / mu)
theta = np.unwrap(np.arctan2(dr[:, 1], dr[:, 0])) - np.arctan2(dr[0, 1], dr[0, 0])
crossings = np.interp(2 * np.pi * np.arange(1, int(theta[-1] / (2 * np.pi)) + 1), theta, t)
T_measured = np.mean(np.diff(np.concatenate([[0.0], crossings])))
print("1. Sun and Earth-Moon, Yoshida, h = 1 day, 20 years")
print(f"   Kepler period {T_kepler:.6f} d, measured {T_measured:.6f} d, "
      f"relative difference {(T_measured - T_kepler) / T_kepler:.1e}")

# --- 2, 4. Long-run energy and angular momentum: Sun, Jupiter, Saturn -------------------------
gm, r, v = solar_system(["Jupiter", "Saturn"])
h, years = 20.0, 10000
n = int(years * DAYS_PER_YEAR / h)
print(f"\n2/4. Sun, Jupiter, Saturn, h = {h:.0f} days, {years} years ({n} steps)")
print(f"   {'method':10s}{'max |dE/E|':>14s}{'final |dE/E|':>15s}{'max |dL|/|L|':>15s}")
fig, ax = plt.subplots(figsize=(8, 4.5))
for m in METHODS:
    t, R, V = propagate(r, v, h, n, newtonian(gm), m, save_every=50)
    dE = rel(energy(R, V, gm))
    L = angular_momentum(R, V, gm)
    dL = np.linalg.norm(L - L[0], axis=1) / np.linalg.norm(L[0])
    print(f"   {m:10s}{dE.max():14.2e}{dE[-1]:15.2e}{dL.max():15.2e}")
    ax.semilogy(t / DAYS_PER_YEAR, np.maximum(dE, 1e-17), label=m, linewidth=0.8)
ax.set(xlabel="time [years]", ylabel="relative energy error",
       title="Sun, Jupiter and Saturn, step 20 days")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "energy_long_run.png", dpi=150)

# --- 3. Convergence order: Sun and Mercury ---------------------------------------------------
gm, r, v = solar_system(["Mercury"])
print("\n3. Sun and Mercury, 10 orbits: max |dE/E| and ratio per halving of h")
print(f"   {'h [days]':>9s}" + "".join(f"{m:>12s}{'ratio':>7s}" for m in METHODS))
steps = (1.0, 0.5, 0.25, 0.125)
errors = {m: [] for m in METHODS}
for h in steps:
    row = f"   {h:9.3f}"
    for m in METHODS:
        t, R, V = propagate(r, v, h, int(880 / h), newtonian(gm), m)
        errors[m].append(rel(energy(R, V, gm)).max())
        e = errors[m]
        row += f"{e[-1]:12.2e}{(e[-2] / e[-1] if len(e) > 1 else float('nan')):7.1f}"
    print(row)
fig, ax = plt.subplots(figsize=(6, 4.5))
for m in METHODS:
    ax.loglog(steps, errors[m], "o-", label=m)
ax.set(xlabel="step [days]", ylabel="max relative energy error", title="Convergence, Sun and Mercury")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "convergence.png", dpi=150)

# --- 5. Time reversibility -------------------------------------------------------------------
gm, r, v = solar_system(["Jupiter", "Saturn"])
print("\n5. Reversibility: 10,000 steps of 20 days forward, velocities flipped, 10,000 back")
for m in METHODS:
    _, R, V = propagate(r, v, 20.0, 10000, newtonian(gm), m, save_every=10000)
    _, R2, _ = propagate(R[-1], -V[-1], 20.0, 10000, newtonian(gm), m, save_every=10000)
    print(f"   {m:10s} max position error {np.abs(R2[-1] - r).max():.1e} AU")

# --- 6. Full solar system --------------------------------------------------------------------
gm, r, v = solar_system()
h, years = 1.0, 1000
t, R, V = propagate(r, v, h, int(years * DAYS_PER_YEAR / h), newtonian(gm), "yoshida", save_every=10)
dE = rel(energy(R, V, gm))
print(f"\n6. Sun and eight planets, Yoshida, h = 1 day, {years} years: max |dE/E| = {dE.max():.1e}")
print("   heliocentric semi-major axis: initial and largest relative change")
for k, name in enumerate(PLANETS, start=1):
    a = elements(R[:, k] - R[:, 0], V[:, k] - V[:, 0], gm[0] + gm[k])["a"]
    print(f"   {name:8s} {a[0]:10.5f} AU   {np.abs(a / a[0] - 1).max():.1e}")

plt.show()
