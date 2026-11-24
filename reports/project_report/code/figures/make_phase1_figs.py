import sys
from functools import partial
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, sys.argv[1])
from twobody_propagator import (propagate, toCartesian, toElements, cOrbitState, acceleration, j2Acceleration,
                                thirdBodyAcceleration, sunPosition, GM_E, R_E, J2_E, OMEGA_E, GM_SUN, N_SUN, OBLIQUITY)
from survey_tools import analytic_period, elements_history

OUT = Path(sys.argv[2])
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.8})
SIZE = (6.4, 3.8)

# 1. Molniya |r| against time
a_m = np.cbrt(GM_E * (86164.0905 / 2)**2 / (4 * np.pi**2))
mol = dict(a=a_m, e=0.72, i=np.degrees(np.arccos(1 / np.sqrt(5))), raan=0, argp=270, nu=0)
T = analytic_period(a_m); spo = 2000
S = propagate(toCartesian(mol), T / spo, 3 * spo)
t = np.arange(len(S)) / spo
r = np.linalg.norm(S[:, :3], axis=1) / 1e3
fig, ax = plt.subplots(figsize=SIZE)
ax.plot(t, r)
ax.axhline(a_m / 1e3, ls="--", color="grey", lw=1)
ax.text(0.05, a_m / 1e3 + 900, "r = a", color="grey")
ax.set(xlabel="time [orbits]", ylabel="|r| [km]")
fig.tight_layout(); fig.savefig(OUT / "molniya_r.png", dpi=200); plt.close(fig)

# 2. Stability: separation after a 1e-4 speed perturbation
a_l = R_E + 400e3; T = analytic_period(a_l); spo = 500; n = 20 * spo
base = cOrbitState(400e3); pert = base.copy(); pert[3:] *= 1 + 1e-4
da = toElements(pert)["a"] - toElements(base)["a"]
sep = np.linalg.norm(propagate(base, T / spo, n)[:, :3] - propagate(pert, T / spo, n)[:, :3], axis=1) / 1e3
x = np.arange(n + 1) / spo
fig, ax = plt.subplots(figsize=SIZE)
ax.plot(x, sep, label="simulated")
ax.plot(x, 3 * np.pi * da / 1e3 * x, "--", color="grey", lw=1.2, label=r"$3\pi\,\Delta a$ per orbit")
ax.set(xlabel="time [orbits]", ylabel="separation [km]")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "stability.png", dpi=200); plt.close(fig)

# 3. J2 node and perigee drift for an inclined LEO
el = dict(a=R_E + 400e3, e=0.01, i=51.6, raan=30, argp=40, nu=0)
T = analytic_period(el["a"]); spo = 500; n = 30 * spo
S = propagate(toCartesian(el), T / spo, n, forces=[acceleration, j2Acceleration])
idx, h = elements_history(S, stride=spo // 20)
days = idx * (T / spo) / 86400
nn = np.sqrt(GM_E / el["a"]**3); p = el["a"] * (1 - el["e"]**2); f = 1.5 * J2_E * nn * (R_E / p)**2
c = np.cos(np.radians(el["i"]))
rO, rw = np.degrees(-f * c) * 86400, np.degrees(0.5 * f * (5 * c**2 - 1)) * 86400
dO = np.degrees(np.unwrap(np.radians(h["raan"]))) - 30
dw = np.degrees(np.unwrap(np.radians(h["argp"]))) - 40
fig, ax = plt.subplots(figsize=SIZE)
ax.plot(days, dO, label=r"$\Omega-\Omega_0$")
ax.plot(days, dw, label=r"$\omega-\omega_0$")
ax.plot(days, rO * days, "--", color="black", lw=1, label="first-order theory")
ax.plot(days, rw * days, "--", color="black", lw=1)
ax.set(xlabel="time [days]", ylabel="change [deg]")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "j2_drift.png", dpi=200); plt.close(fig)

# 4. GEO inclination driven by the Sun, one year
r_geo = (GM_E / OMEGA_E**2) ** (1 / 3)
T = 2 * np.pi / OMEGA_E; spo = 200; dt = T / spo; year = 365.25 * 86400
n = int(round(year / dt))
sun = partial(thirdBodyAcceleration, mu3=GM_SUN, bodyPosition=sunPosition)
S = propagate(cOrbitState(r_geo - R_E), dt, n, forces=[acceleration, sun])[::50]
hv = np.cross(S[:, :3], S[:, 3:])
inc = np.degrees(np.arctan2(np.hypot(hv[:, 0], hv[:, 1]), hv[:, 2]))
tt = np.arange(len(S)) * 50 * dt / 86400
pred = np.degrees(0.375 * N_SUN**2 / OMEGA_E * np.sin(2 * OBLIQUITY)) * 86400
fig, ax = plt.subplots(figsize=SIZE)
ax.plot(tt, inc, label="simulated (Sun only)")
ax.plot(tt, pred * tt, "--", color="grey", lw=1.2, label=r"$\frac{3}{8}\frac{n_\odot^2}{n}\sin 2\epsilon$")
ax.set(xlabel="time [days]", ylabel="inclination [deg]")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "geo_sun.png", dpi=200); plt.close(fig)
print("done; final inclination", inc[-1], "analytic after 1 yr", pred * 365.25)
