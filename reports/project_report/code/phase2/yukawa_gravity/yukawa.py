'''
Yukawa-type modification of gravity.

The potential of a mass M becomes  Phi = -(GM/r) [1 + alpha exp(-r/lambda)],
so the attraction becomes          a = -(GM/r^2) [1 + alpha (1 + r/lambda) exp(-r/lambda)] r_hat.
alpha is the strength relative to Newtonian gravity and lambda the range (AU).

Averaging the extra potential over a Keplerian orbit (via the eccentric anomaly) gives
<exp(-r/lambda)/r> = exp(-a/lambda) I0(a e/lambda) / a, and the Lagrange planetary equation for the
argument of perihelion then gives, to first order in alpha, the advance per orbit
    d(varpi) = 2 pi alpha sqrt(1 - e^2) (a / (lambda e)) exp(-a/lambda) I1(a e/lambda).
It vanishes as lambda -> infinity (a constant change in G closes the orbit) and as lambda -> 0.
'''
from pathlib import Path
import sys
import numpy as np
from scipy.special import ive

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nbody_integrator"))
from nbody import GM_SUN, DAYS_PER_CENTURY, ARCSEC_PER_RAD  # noqa: E402


def yukawa_accelerations(r, gm, alpha, lam):
    '''Pairwise accelerations with the Yukawa term added to Newtonian gravity.'''
    d = r[None, :, :] - r[:, None, :]                 # d[i, j] = r_j - r_i
    dist = np.sqrt(np.sum(d * d, axis=-1))
    factor = 1 + alpha * (1 + dist / lam) * np.exp(-dist / lam)
    dist3 = dist**3
    np.fill_diagonal(dist3, np.inf)
    return np.sum(d * (gm[None, :] * factor / dist3)[..., None], axis=1)


def precession_per_orbit(a, e, alpha, lam):
    '''First-order Yukawa perihelion advance per orbit [rad]. ive(1, x) = I1(x) exp(-x).'''
    x = a * e / lam
    return 2 * np.pi * alpha * np.sqrt(1 - e**2) * (a / (lam * e)) * ive(1, x) * np.exp(-a * (1 - e) / lam)


def precession_per_century(a, e, alpha, lam, mu=GM_SUN):
    '''First-order Yukawa perihelion advance [arcsec per century].'''
    period = 2 * np.pi * np.sqrt(a**3 / mu)
    return precession_per_orbit(a, e, alpha, lam) * DAYS_PER_CENTURY / period * ARCSEC_PER_RAD
