'''
Low Earth Orbit: 400 kms.
Middle Earth Orbit: 20,200 kms.
Molniya-Type High Earth Orbit: e = 0.72, i = 63.43 deg, half a sidereal day.
'''
import matplotlib.pyplot as plt
import numpy as np
from survey_tools import (
    analytic_period,
    drifts,
    dwell_fraction_analytic,
    dwell_fraction_beyond_a,
    elements_history,
    periods_from_angle,
    wrap_diff,
)
from twobody_propagator import GM_E, R_E, cOrbitState, propagate, toCartesian

leoState = cOrbitState(400e3)
meoState = cOrbitState(202e5)

#Molniya State HEO
T_heo = 86164.0905/2
a = np.cbrt((GM_E*T_heo**2)/(4*np.pi**2))
molniya = {"a":a, "e":0.72, "i": np.rad2deg(np.arccos(1/np.sqrt(5))), "raan": 0, "argp":270, "nu":0}
heoState = toCartesian(molniya)

regimes = {   # state, semi-major axis, steps per orbit, number of orbits
    "LEO": (leoState, R_E + 400e3, 1000, 10),
    "MEO": (meoState, R_E + 20200e3, 1000, 5),
    "HEO": (heoState, a, 4000, 5),
}

runs = {}
for name, (state0, a_orbit, spo, norb) in regimes.items():
    T = analytic_period(a_orbit)
    dt = T / spo
    n = norb * spo + spo // 20
    states = propagate(state0, dt, n)
    t = dt * np.arange(n + 1)
    assert states.shape == (n + 1, 6) and states.dtype == np.float64
    assert np.all(np.isfinite(states)) and np.array_equal(states[0], state0)
    runs[name] = {"T": T, "a": a_orbit, "t": t, "states": states, "n_main": norb * spo}
 
# Conservation (Kepler's Second Law)
fig, (ax_e, ax_h) = plt.subplots(1, 2, figsize=(11, 4))
for name, d in runs.items():
    dE, dh = drifts(d["states"])
    x = d["t"] / d["T"]
    ax_e.semilogy(x, np.maximum(np.abs(dE), 1e-18), label=name)
    ax_h.semilogy(x, np.maximum(np.abs(dh), 1e-18), label=name)
    print(f"{name:4s} max |dE/E| = {np.abs(dE).max():.2e}   max |d|h|/|h|| = {np.abs(dh).max():.2e}")
ax_e.set(title="Relative energy drift", xlabel="time [orbits]")
ax_h.set(title="Relative |h| drift", xlabel="time [orbits]")
ax_e.legend()
 
# Kepler's Third Law
print(f"\n{'':4s}{'T analytic [s]':>16s}{'T measured [s]':>16s}{'rel. error':>12s}{'orbits':>8s}")
for name, d in runs.items():
    per = periods_from_angle(d["t"], d["states"])
    print(f"{name:4s}{d['T']:16.4f}{per.mean():16.4f}{(per.mean() - d['T']) / d['T']:12.2e}{len(per):8d}")
 
# Molniya
h = runs["HEO"]
idx, el = elements_history(h["states"], stride=max(1, len(h["states"]) // 400))
print("\nHEO element deviations over the run:")
print(f"  a: {np.abs((el['a'] - el['a'][0]) / el['a'][0]).max():.2e} (relative)   "
      f"e: {np.abs(el['e'] - el['e'][0]).max():.2e}")
for k in ("i", "raan", "argp"):
    print(f"  {k}: {np.abs(wrap_diff(el[k], el[k][0])).max():.2e} deg")
 
#Molniya, Kepler's Second Law, Dwell Asymmetry
frac = dwell_fraction_beyond_a(h["states"][: h["n_main"]], h["a"])
print(f"\nHEO time spent beyond r = a: measured {frac:.4f}, analytic {dwell_fraction_analytic(molniya['e']):.4f}")
 
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(h["t"] / h["T"], np.linalg.norm(h["states"][:, :3], axis=1) / 1e3)
ax.axhline(h["a"] / 1e3, color="grey", linestyle="--", linewidth=0.8)
ax.set(xlabel="time [orbits]", ylabel="|r| [km]", title="Molniya: |r| against time")
 
plt.show()