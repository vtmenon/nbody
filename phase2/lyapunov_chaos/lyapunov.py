'''
Largest Lyapunov exponents in the Sun-Jupiter system.

Method (Benettin et al.): integrate a reference orbit and a copy displaced by d0 = 1e-9 AU. Once a
year, measure their separation d, add ln(d/d0) to a running sum, and rescale the copy's position and
velocity offsets back to size d0 along the same direction. The finite-time exponent is the sum divided
by the elapsed time. For a chaotic orbit it settles to a positive constant; for a regular one it falls
roughly as ln(t)/t towards zero.

Cases (Yoshida, h = 2 days, 3000 years):
  regular   massless particle at a = 2.0 AU (inner asteroid belt), e = 0.05
  chaotic   massless particle at a = 4.2 AU, inside Jupiter's chaotic zone, e = 0.05
  planets   the real Sun-Jupiter-Saturn system, Saturn's position displaced by d0
The chaotic case is repeated at h = 1 day as a step-size check, and the raw separation (no rescaling)
is followed for 400 years to show exponential against linear growth.
Runtime: about three minutes.
'''
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nbody_integrator"))
from nbody import (  # noqa: E402
    DAYS_PER_YEAR,
    ELEMENTS,
    GM_SUN,
    elements_to_state,
    newtonian,
    propagate,
    solar_system,
)

FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
D0 = 1e-9
YEARS = 3000


def particle_pair(a_p, e_p=0.05):
    '''Sun, Jupiter and two massless particles (reference and copy) in Jupiter's orbital plane.
    Bodies 0, 1 are the Sun and Jupiter; the two orbits compared are bodies 2 and 3.'''
    gm, r, v = solar_system(["Jupiter"])
    _, _, inc, _, varpi, node = ELEMENTS["Jupiter"]
    rp, vp = elements_to_state(a_p, e_p, np.radians(inc), np.radians(node),
                               np.radians(varpi - node + 90), np.radians(200.0), GM_SUN)
    rp, vp = rp + r[0], vp + v[0]
    gm = np.append(gm, [0.0, 0.0])
    r = np.vstack([r, rp, rp + [D0, 0, 0]])
    v = np.vstack([v, vp, vp])
    return gm, r, v


def lyapunov_particles(a_p, h=2.0, years=YEARS):
    '''Finite-time exponent [1/yr] at each yearly rescaling, for the particle pair.'''
    gm, r, v = particle_pair(a_p)
    accel = newtonian(gm)
    n = int(round(DAYS_PER_YEAR / h))
    total, out = 0.0, []
    for k in range(1, years + 1):
        _, R, V = propagate(r, v, h, n, accel, "yoshida", save_every=n)
        r, v = R[-1].copy(), V[-1].copy()
        dr, dv = r[3] - r[2], v[3] - v[2]
        d = np.linalg.norm(dr)
        total += np.log(d / D0)
        r[3], v[3] = r[2] + dr * D0 / d, v[2] + dv * D0 / d
        out.append(total / k)
    return np.arange(1, years + 1), np.array(out)


def lyapunov_planets(h=20.0, years=YEARS):
    '''Same method for the real Sun-Jupiter-Saturn system: two separate copies, Saturn displaced.'''
    gm, r1, v1 = solar_system(["Jupiter", "Saturn"])
    r2, v2 = r1.copy(), v1.copy()
    r2[2] += [D0, 0, 0]
    accel = newtonian(gm)
    n = int(round(DAYS_PER_YEAR / h))
    total, out = 0.0, []
    for k in range(1, years + 1):
        _, R1, V1 = propagate(r1, v1, h, n, accel, "yoshida", save_every=n)
        _, R2, V2 = propagate(r2, v2, h, n, accel, "yoshida", save_every=n)
        r1, v1, r2, v2 = R1[-1], V1[-1], R2[-1], V2[-1]
        dr, dv = r2 - r1, v2 - v1
        d = np.linalg.norm(dr)
        total += np.log(d / D0)
        r2, v2 = r1 + dr * D0 / d, v1 + dv * D0 / d
        out.append(total / k)
    return np.arange(1, years + 1), np.array(out)


def raw_separation(a_p, years=400, h=2.0):
    '''Separation of the particle pair without rescaling, sampled yearly.'''
    gm, r, v = particle_pair(a_p)
    n = int(round(DAYS_PER_YEAR / h))
    _, R, _ = propagate(r, v, h, years * n, newtonian(gm), "yoshida", save_every=n)
    return np.arange(years + 1), np.linalg.norm(R[:, 3] - R[:, 2], axis=1)


results = {
    "regular particle, a = 2.0 AU": lyapunov_particles(2.0),
    "chaotic particle, a = 4.2 AU": lyapunov_particles(4.2),
    "Sun, Jupiter, Saturn": lyapunov_planets(),
}
check = lyapunov_particles(4.2, h=1.0)

print(f"Finite-time largest Lyapunov exponent [1/yr], d0 = {D0} AU")
print(f"{'case':32s}{'300 yr':>11s}{'1000 yr':>11s}{'3000 yr':>11s}")
for name, (t, lam) in list(results.items()) + [("chaotic particle, h = 1 day", check)]:
    print(f"{name:32s}{lam[299]:11.2e}{lam[999]:11.2e}{lam[-1]:11.2e}")
print("\nLog-log slope of the exponent over 1000-3000 yr (about -1 means it is falling to zero):")
for name, (t, lam) in results.items():
    slope = np.polyfit(np.log(t[999:]), np.log(lam[999:]), 1)[0]
    print(f"  {name:32s}{slope:6.2f}")
for name, (_, lam) in (("h = 2 days", results["chaotic particle, a = 4.2 AU"]), ("h = 1 day", check)):
    print(f"Chaotic particle, {name}: mean exponent over 1500-3000 yr {lam[1499:].mean():.2e} /yr, "
          f"Lyapunov time {1 / lam[1499:].mean():.0f} yr")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
for name, (t, lam) in results.items():
    ax1.loglog(t, lam, label=name, linewidth=1)
ax1.loglog(t, 3 / t, "--", color="grey", linewidth=0.8, label="slope -1")
ax1.set(xlabel="time [years]", ylabel="finite-time exponent [1/yr]", title="Largest Lyapunov exponent")
ax1.legend()
for a_p, label in ((4.2, "chaotic, a = 4.2 AU"), (2.0, "regular, a = 2.0 AU")):
    t, d = raw_separation(a_p)
    ax2.semilogy(t, d, label=label, linewidth=1)
ax2.set(xlabel="time [years]", ylabel="separation [AU]", title="Separation of neighbouring orbits")
ax2.legend()
fig.tight_layout()
fig.savefig(FIG / "lyapunov.png", dpi=150)
plt.show()
