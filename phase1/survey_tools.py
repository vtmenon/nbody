import numpy as np
from twobody_propagator import toElements, GM_E

 
R_EARTH = 6.378137e6                  
OMEGA_E = 2*np.pi/86164.0905

def analytic_period(a, mu=GM_E):
    return 2 * np.pi * np.sqrt(a**3 / mu) 

def drifts(states, mu=GM_E):

    r = states[:, :3]
    v = states[:, 3:]
    energy = 0.5 * np.sum(v**2, axis=1) - mu / np.linalg.norm(r, axis=1)
    h = np.cross(r, v)
    hmag = np.linalg.norm(h, axis=1)
 
    dE = (energy - energy[0]) / abs(energy[0])
    dh = (hmag - hmag[0]) / hmag[0]
    ang = np.arctan2(np.linalg.norm(np.cross(h, h[0]), axis=1), h @ h[0])
    return dE, dh, ang

