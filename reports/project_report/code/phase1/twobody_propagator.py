import numpy as np

GM_E = 3.986004418e14
R_E = 6.378137e6
J2_E = 1.08263e-3
OMEGA_E = 2 * np.pi / 86164.0905
GM_SUN = 1.32712440018e20
AU = 1.495978707e11
N_SUN = 2 * np.pi / (365.25 * 86400)
OBLIQUITY = np.radians(23.44)


def acceleration(state, t = 0.0, mu = GM_E):
    r = state[:3]
    r_norm = np.linalg.norm(r)
    return -mu * r / r_norm**3

def j2Acceleration(state, t = 0.0, mu = GM_E, J2 = J2_E, rbody = R_E):
    x, y, z = state[:3]
    r = np.linalg.norm(state[:3])
    k = -1.5 * J2 * mu * rbody**2 / r**4
    zz = 5 * z**2 / r**2
    return k * np.array([x/r * (1 - zz), y/r * (1 - zz), z/r * (3 - zz)])

def sunPosition(t):
    phi = N_SUN * t
    return AU * np.array([np.cos(phi), np.sin(phi)*np.cos(OBLIQUITY), np.sin(phi)*np.sin(OBLIQUITY)])
 
def thirdBodyAcceleration(state, t, mu3, bodyPosition):
    r3 = bodyPosition(t)
    d = r3 - state[:3]
    return mu3 * (d / np.linalg.norm(d)**3 - r3 / np.linalg.norm(r3)**3)

def derivatives(state, t, forces):
    v = state[3:]
    a = sum(force(state, t) for force in forces)
    return np.concatenate([v, a])

def rk4(state, t, dt, forces):
    k1 = derivatives(state, t, forces)
    k2 = derivatives(state + 0.5*dt*k1, t + 0.5*dt, forces)
    k3 = derivatives(state + 0.5*dt*k2, t + 0.5*dt, forces)
    k4 = derivatives(state + dt*k3, t + dt, forces)
    return state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def propagate(state0, dt, n, forces=None, t0=0.0):
    if forces is None:
        forces = [acceleration]
    states = np.zeros((n+1, 6))
    states[0] = state0
    for i in range(n):
        states[i + 1] = rk4(states[i], t0 + i*dt, dt, forces)
    return states

def vCircular(r, mu=GM_E):
    return np.sqrt(mu / r)

def visVivaSpeed(r, a, mu=GM_E):
    return np.sqrt(mu * (2.0/r - 1.0/a))

def cOrbitState(alt, mu = GM_E, rbody = R_E):
    r = rbody + alt
    v = vCircular(r, mu)
    rVect = np.array([r, 0.0, 0.0])
    vVect = np.array([0.0, v, 0.0])
    return np.concatenate([rVect, vVect])

def specificEnergy(state, mu = GM_E):
    r = np.linalg.norm(state[:3])
    v = np.linalg.norm(state[3:])
    return 0.5 * v**2 - mu/r

def specificAngularMomentum(state):
    return np.cross(state[:3], state[3:])


#Cartesian & Classical Orbit Conversion. 

def toElements(state, mu = GM_E):
    rVect, vVect = state[:3], state[3:]
    r, v = np.linalg.norm(rVect), np.linalg.norm(vVect)  # noqa: F841

    hVect = specificAngularMomentum(state)
    h = np.linalg.norm(hVect)

    nVect = np.cross([0, 0, 1], hVect)
    n = np.linalg.norm(nVect)

    eVect = (np.cross(vVect, hVect) / mu) - (rVect/r)
    e = np.linalg.norm(eVect)

    a = -mu / (2* specificEnergy(state, mu))

    i = np.arccos(np.clip(hVect[2] / h, -1.0, 1.0))

    if n > 1e-12:
        raan = np.arccos(np.clip(nVect[0] / n, -1.0, 1.0))
        if nVect[1] < 0:
            raan = 2 * np.pi - raan
    else:
        raan = 0.0
 
    if n > 1e-12 and e > 1e-12:
        argp = np.arccos(np.clip(np.dot(nVect, eVect) / (n * e), -1.0, 1.0))
        if eVect[2] < 0:
            argp = 2 * np.pi - argp
    else:
        argp = 0.0
 
    if e > 1e-12:
        nu = np.arccos(np.clip(np.dot(eVect, rVect) / (e * r), -1.0, 1.0))
        if np.dot(rVect, vVect) < 0:
            nu = 2 * np.pi - nu
    else:
        nu = 0.0
 
    return {
        "a": a, "e": e,
        "i": np.degrees(i), "raan": np.degrees(raan),
        "argp": np.degrees(argp), "nu": np.degrees(nu),
    }

def toCartesian(elements:dict, mu = GM_E):
    a = elements["a"]; e = elements["e"]; i = np.radians(elements["i"]); raan = np.radians(elements["raan"]); argp = np.radians(elements["argp"]); nu = np.radians(elements["nu"])

    if a <= 0 or not(e >= 0 and e < 1):
        raise ValueError("Check a or e values.")

    p = a * (1 - e**2)
    r = p / (1 + e*np.cos(nu))
    x_P = r*np.cos(nu)
    y_Q = r*np.sin(nu)
    k = np.sqrt(mu/p)
    v_P = -k*np.sin(nu)
    v_Q = k*(e + np.cos(nu))

    
    P = np.array([
        np.cos(raan)*np.cos(argp) - np.sin(raan)*np.sin(argp)*np.cos(i),
        np.sin(raan)*np.cos(argp) + np.cos(raan)*np.sin(argp)*np.cos(i),
        np.sin(argp)*np.sin(i)
    ])

    Q = np.array([
        -np.cos(raan)*np.sin(argp) - np.sin(raan)*np.cos(argp)*np.cos(i),
        -np.sin(raan)*np.sin(argp) + np.cos(raan)*np.cos(argp)*np.cos(i),
        np.cos(argp)*np.sin(i)
    ])

    W = np.cross(P, Q)

    R = np.array([P, Q, W]).T

    pVec, vVec = np.array([x_P, y_Q, 0]), np.array([v_P, v_Q, 0])

    return np.concatenate([R @ pVec, R @ vVec])

    

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    alt = 400e3
    state0 = cOrbitState(alt)

    T = 2*np.pi*np.sqrt((R_E + alt)**3 / GM_E)
    nOrbits = 5
    nSteps = 4000
    dt = (T*nOrbits)/nSteps

    states = propagate(state0, dt, nSteps)

    energies = np.array([specificEnergy(state) for state in states])
    hVecs = np.array([specificAngularMomentum(state) for state in states])
    hAbs = np.linalg.norm(hVecs, axis = 1)

    print(f"Analytic period:        {T:.3f} s")
    print(f"Energy drift over {nOrbits} orbits (RK4): "
          f"{(energies[-1]-energies[0])/abs(energies[0])*100:.6f} %")
    print(f"|h| drift over {nOrbits} orbits (RK4):    "
          f"{(hAbs[-1]-hAbs[0])/hAbs[0]*100:.6f} %")
    print("Orbital elements at t = 0:", toElements(state0, mu=GM_E))
 
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
 
    axes[0].plot(states[:, 0] / 1e3, states[:, 1] / 1e3)
    axes[0].set_aspect('equal')
    axes[0].set_xlabel("x (km)")
    axes[0].set_ylabel("y (km)")
    axes[0].set_title("Orbit (xy-plane)")
 
    axes[1].plot(energies)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("specific energy (J/kg)")
    axes[1].set_title("RK4 energy drift")
 
    axes[2].plot(hAbs)
    axes[2].set_xlabel("step")
    axes[2].set_ylabel("|h| (m^2/s)")
    axes[2].set_title("RK4 angular momentum drift")
 
    plt.tight_layout()
    plt.savefig("leoValidation.png", dpi=120)
    print("Saved leoValidation.png")