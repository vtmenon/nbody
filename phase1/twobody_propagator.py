import numpy as np
import matplotlib.pyplot as plt

GM_E = 3.986004418e14
R_E = 6.378137e6


def acceleration(r, mu = GM_E):
    r_norm = np.linalg.norm(r)
    return -mu * r / r_norm**3

def derivatives(state, mu = GM_E):
    r = state[:3]
    v = state[3:]
    a = acceleration(r, mu)
    return np.concatenate([v, a])

def rk4(state, dt, mu=GM_E):
    k1 = derivatives(state, mu)
    k2 = derivatives(state + 0.5*dt*k1, mu)
    k3 = derivatives(state + 0.5*dt*k2, mu)
    k4 = derivatives(state + dt*k3, mu)
    return state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def propagate(state0, dt, n, mu=GM_E):
    states = np.zeros((n+1, 6))
    states[0] = state0
    for i in range(n):
        states[i + 1] = rk4(states[i], dt, mu)
    return states

def vCircular(r, mu=GM_E):
    return np.sqrt(mu / r)

def visVivaSpeed(r, a, mu=GM_E):
    return np.sqrt(mu * (2.0/r - 1.0/a))

