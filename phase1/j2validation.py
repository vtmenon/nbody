import numpy as np
from survey_tools import analytic_period, elements_history, fit_rate
from twobody_propagator import (
    GM_E,
    J2_E,
    R_E,
    acceleration,
    j2Acceleration,
    propagate,
    toCartesian,
)


def secular_rates(a, e, i_deg):
    n = np.sqrt(GM_E / a**3)
    p = a * (1 - e**2)
    f = 1.5 * J2_E * n * (R_E / p)**2
    c = np.cos(np.radians(i_deg))
    return np.degrees(-f * c) * 86400, np.degrees(0.5 * f * (5 * c**2 - 1)) * 86400


def total_energy(states):
    r = np.linalg.norm(states[:, :3], axis=1)
    z = states[:, 2]
    phi = -GM_E / r * (1 - J2_E * (R_E / r)**2 * (3 * (z / r)**2 - 1) / 2)
    return 0.5 * np.sum(states[:, 3:]**2, axis=1) + phi


def max_rel(x):
    return np.abs((x - x[0]) / x[0]).max()


a_heo = np.cbrt(GM_E * (86164.0905 / 2)**2 / (4 * np.pi**2))
cases = {   
    "LEO": ({"a": R_E + 400e3, "e": 0.01, "i": 51.6, "raan": 30, "argp": 40, "nu": 0}, 500, 30),
    "Molniya": ({"a": a_heo, "e": 0.72, "i": np.degrees(np.arccos(1 / np.sqrt(5))), "raan": 0, "argp": 270, "nu": 0}, 4000, 20),
}

for name, (el, spo, norb) in cases.items():
    T = analytic_period(el["a"])
    dt = T / spo
    n = norb * spo
    states = propagate(toCartesian(el), dt, n, forces=[acceleration, j2Acceleration])
    t = dt * np.arange(n + 1)

    idx, hist = elements_history(states, stride=spo // 20)
    raan_dot = fit_rate(t[idx], hist["raan"]) * 86400
    argp_dot = fit_rate(t[idx], hist["argp"]) * 86400
    raan_th, argp_th = secular_rates(el["a"], el["e"], el["i"])

    print(f"\n{name}: {norb} orbits, {spo} steps/orbit")
    print(f"{'':8s}{'fitted [deg/day]':>18s}{'analytic [deg/day]':>20s}{'difference':>14s}")
    print(f"{'raan':8s}{raan_dot:18.5f}{raan_th:20.5f}{raan_dot - raan_th:14.2e}   (relative {(raan_dot - raan_th) / raan_th:.2e})")
    if abs(argp_th) > 1e-3:
        print(f"{'argp':8s}{argp_dot:18.5f}{argp_th:20.5f}{argp_dot - argp_th:14.2e}   (relative {(argp_dot - argp_th) / argp_th:.2e})")
    else:
        print(f"{'argp':8s}{argp_dot:18.5f}{argp_th:20.5f}{argp_dot - argp_th:14.2e}   (analytic rate is zero at the critical inclination)")

    hz = np.cross(states[:, :3], states[:, 3:])
    pm = 0.5 * np.sum(states[:, 3:]**2, axis=1) - GM_E / np.linalg.norm(states[:, :3], axis=1)
    print("max relative drift:  "
          f"total energy (with J2) {max_rel(total_energy(states)):.1e},  h_z {max_rel(hz[:, 2]):.1e},  "
          f"|h| {max_rel(np.linalg.norm(hz, axis=1)):.1e},  point-mass energy {max_rel(pm):.1e}")