'''
N-body gravity for the Sun and planets.

Units: astronomical units, days, and GM in AU^3/day^2 (so GM_sun = k^2, with k the Gaussian
gravitational constant). Positions and velocities are N x 3 arrays; gm is a length-N array.
Coordinates are the ecliptic and equinox of J2000.

Integrators: leapfrog (drift-kick-drift, second order), Yoshida's fourth-order composition of
leapfrog, and classical RK4 for comparison. Every acceleration function has the signature
accel(r, v) -> N x 3 array. If it depends on velocity, pass implicit=True to propagate(): the
kick then uses the midpoint velocity, which keeps the symplectic schemes time-reversible.
'''
import numpy as np

K_GAUSS = 0.01720209895
GM_SUN = K_GAUSS**2                                  # AU^3 / day^2
AU = 1.495978707e11                                  # m
C_LIGHT = 299792458.0 * 86400 / AU                   # AU / day
DAYS_PER_YEAR = 365.25
DAYS_PER_CENTURY = 36525.0
ARCSEC_PER_RAD = 180 / np.pi * 3600

# J2000 elements from JPL, "Approximate Positions of the Planets", Table 1 (valid 1800-2050):
# a [AU], e, I [deg], L (mean longitude) [deg], varpi (longitude of perihelion) [deg], Omega [deg].
ELEMENTS = {
    "Mercury": (0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593),
    "Venus":   (0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255),
    "EMB":     (1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0),
    "Mars":    (1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891),
    "Jupiter": (5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909),
    "Saturn":  (9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448),
    "Uranus":  (19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503),
    "Neptune": (30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574),
}
# Sun-to-planet mass ratios (IAU). EMB is the Earth-Moon system.
MASS_RATIO = {
    "Mercury": 6023600.0, "Venus": 408523.71, "EMB": 328900.56, "Mars": 3098708.0,
    "Jupiter": 1047.3486, "Saturn": 3497.898, "Uranus": 22902.98, "Neptune": 19412.24,
}
PLANETS = list(ELEMENTS)


# ---------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------
def elements_to_state(a, e, i, raan, argp, nu, mu):
    '''Heliocentric position and velocity from classical elements (angles in radians).'''
    p = a * (1 - e**2)
    r = p / (1 + e * np.cos(nu))
    k = np.sqrt(mu / p)
    cO, sO, cw, sw, ci, si = np.cos(raan), np.sin(raan), np.cos(argp), np.sin(argp), np.cos(i), np.sin(i)
    P = np.array([cO*cw - sO*sw*ci, sO*cw + cO*sw*ci, sw*si])
    Q = np.array([-cO*sw - sO*cw*ci, -sO*sw + cO*cw*ci, cw*si])
    return r * (np.cos(nu) * P + np.sin(nu) * Q), k * (-np.sin(nu) * P + (e + np.cos(nu)) * Q)


def planet_state(name):
    '''Heliocentric J2000 state of a planet from the JPL mean elements.'''
    a, e, I, L, varpi, Omega = ELEMENTS[name]
    M = np.radians(L - varpi)
    E = M
    for _ in range(50):                               # Kepler's equation by Newton's method
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    mu = GM_SUN * (1 + 1 / MASS_RATIO[name])
    return elements_to_state(a, e, np.radians(I), np.radians(Omega), np.radians(varpi - Omega), nu, mu)


def solar_system(names=PLANETS):
    '''Sun (index 0) plus the named planets, shifted to the barycentre. Returns gm, r, v.'''
    gm = np.array([GM_SUN] + [GM_SUN / MASS_RATIO[n] for n in names])
    r = np.zeros((len(names) + 1, 3))
    v = np.zeros_like(r)
    for k, n in enumerate(names, start=1):
        r[k], v[k] = planet_state(n)
    r -= gm @ r / gm.sum()
    v -= gm @ v / gm.sum()
    return gm, r, v


# ---------------------------------------------------------------------------
# Forces
# ---------------------------------------------------------------------------
def accelerations(r, gm):
    '''Newtonian pairwise accelerations.'''
    d = r[None, :, :] - r[:, None, :]                 # d[i, j] = r_j - r_i
    dist3 = np.sum(d * d, axis=-1) ** 1.5
    np.fill_diagonal(dist3, np.inf)
    return np.sum(d * (gm[None, :] / dist3)[..., None], axis=1)


def newtonian(gm):
    '''Acceleration function for pure Newtonian gravity.'''
    return lambda r, v: accelerations(r, gm)


# ---------------------------------------------------------------------------
# Integrators: one step of each
# ---------------------------------------------------------------------------
def _kick(r, v, h, accel, implicit):
    if not implicit:
        return v + h * accel(r, v)
    # Implicit midpoint in v, solved by one fixed-point iteration. This is enough when the
    # velocity-dependent part is tiny (the 1PN term is ~1e-8 of Newtonian gravity).
    w = v + h * accel(r, v)
    return v + h * accel(r, 0.5 * (v + w))


def leapfrog_step(r, v, h, accel, implicit=False):
    r = r + 0.5 * h * v
    v = _kick(r, v, h, accel, implicit)
    return r + 0.5 * h * v, v


_W1 = 1 / (2 - 2 ** (1 / 3))
_W0 = -(2 ** (1 / 3)) / (2 - 2 ** (1 / 3))
_C = (_W1 / 2, (_W0 + _W1) / 2, (_W0 + _W1) / 2, _W1 / 2)
_D = (_W1, _W0, _W1)


def yoshida_step(r, v, h, accel, implicit=False):
    for c, d in zip(_C[:3], _D):
        r = r + c * h * v
        v = _kick(r, v, d * h, accel, implicit)
    return r + _C[3] * h * v, v


def rk4_step(r, v, h, accel, implicit=False):
    a1 = accel(r, v)
    r2, v2 = r + 0.5 * h * v, v + 0.5 * h * a1
    a2 = accel(r2, v2)
    r3, v3 = r + 0.5 * h * v2, v + 0.5 * h * a2
    a3 = accel(r3, v3)
    r4, v4 = r + h * v3, v + h * a3
    a4 = accel(r4, v4)
    return (r + h / 6 * (v + 2 * v2 + 2 * v3 + v4),
            v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4))


STEPPERS = {"leapfrog": leapfrog_step, "yoshida": yoshida_step, "rk4": rk4_step}


def propagate(r0, v0, h, n, accel, method="yoshida", save_every=1, implicit=False):
    '''Integrate n steps of size h. Returns times and the saved positions and velocities.'''
    step = STEPPERS[method]
    n_save = n // save_every + 1
    R = np.empty((n_save,) + r0.shape)
    V = np.empty_like(R)
    R[0], V[0] = r0, v0
    r, v = r0.copy(), v0.copy()
    for k in range(1, n + 1):
        r, v = step(r, v, h, accel, implicit)
        if k % save_every == 0:
            R[k // save_every], V[k // save_every] = r, v
    return h * save_every * np.arange(n_save), R, V


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def energy(R, V, gm):
    '''Total energy (times G) for each saved state; R, V have shape (T, N, 3).'''
    kinetic = 0.5 * np.sum(gm * np.sum(V * V, axis=-1), axis=-1)
    i, j = np.triu_indices(len(gm), 1)
    dist = np.linalg.norm(R[:, i] - R[:, j], axis=-1)
    return kinetic - np.sum(gm[i] * gm[j] / dist, axis=-1)


def angular_momentum(R, V, gm):
    '''Total angular momentum vector (times G) for each saved state.'''
    return np.sum(gm[None, :, None] * np.cross(R, V), axis=1)


def elements(r, v, mu):
    '''Osculating a, e, i, Omega, omega and varpi (radians) for arrays of relative states (T, 3).'''
    h = np.cross(r, v)
    rn = np.linalg.norm(r, axis=-1)
    e_vec = np.cross(v, h) / mu - r / rn[:, None]
    hn = np.linalg.norm(h, axis=-1)
    n_vec = np.stack([-h[:, 1], h[:, 0], np.zeros(len(h))], axis=-1)       # z x h
    a = 1 / (2 / rn - np.sum(v * v, axis=-1) / mu)
    ecc = np.linalg.norm(e_vec, axis=-1)
    inc = np.arccos(np.clip(h[:, 2] / hn, -1, 1))
    raan = np.arctan2(n_vec[:, 1], n_vec[:, 0])
    n_hat = n_vec / np.linalg.norm(n_vec, axis=-1)[:, None]
    argp = np.arctan2(np.sum(np.cross(n_hat, e_vec) * h, axis=-1) / hn, np.sum(n_hat * e_vec, axis=-1))
    return {"a": a, "e": ecc, "i": inc, "raan": raan, "argp": argp, "varpi": raan + argp}


def rate(t, angle):
    '''Least-squares slope of an angle (radians) after unwrapping, per unit of t.'''
    return np.polyfit(t, np.unwrap(angle), 1)[0]
