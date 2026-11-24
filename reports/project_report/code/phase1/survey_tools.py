import numpy as np
from twobody_propagator import GM_E, toElements


def analytic_period(a, mu=GM_E):
    return 2 * np.pi * np.sqrt(a**3 / mu) 

def drifts(states, mu = GM_E):
    r, v = states[:, :3], states[:, 3:]
    energy = 0.5 * np.sum(v**2, axis=1) - mu / np.linalg.norm(r, axis=1)
    hmag = np.linalg.norm(np.cross(r, v), axis=1)
    return (energy - energy[0]) / abs(energy[0]), (hmag - hmag[0]) / hmag[0]


def periods_from_angle(t, states):
    r = states[:, :3]
    P = r[0] / np.linalg.norm(r[0])
    h0 = np.cross(r[0], states[0, 3:])
    W = h0 / np.linalg.norm(h0)
    Q = np.cross(W, P)
 
    theta = np.unwrap(np.arctan2(r @ Q, r @ P))
    n_complete = int(np.floor(theta[-1] / (2 * np.pi)))
    targets = 2 * np.pi * np.arange(1, n_complete + 1)
    crossing_times = np.interp(targets, theta, t)
    return np.diff(np.concatenate([[0.0], crossing_times]))

ELEMENT_KEYS = ["a", "e", "i", "raan", "argp", "nu"]
def elements_history(states, stride=1):
    idx = np.arange(0, len(states), stride)
    rows = [toElements(states[j]) for j in idx]
    return idx, {k: np.array([row[k] for row in rows], dtype=float) for k in ELEMENT_KEYS}

def fit_rate(t, angle_deg):
    return np.polyfit(t, np.degrees(np.unwrap(np.radians(angle_deg))), 1)[0]

def wrap_diff(x, ref):
    return (np.asarray(x) - ref + 180.0) % 360.0 - 180.0

def dwell_fraction_beyond_a(states, a):
    return np.mean(np.linalg.norm(states[:, :3], axis=1) > a)

def dwell_fraction_analytic(e):
    return 0.5 + e / np.pi