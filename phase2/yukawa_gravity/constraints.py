'''
How strong could a Yukawa force be without being noticed in the inner planets' perihelia?

Using the first-order precession formula (checked against direct integration in validate_yukawa.py),
the largest allowed strength at range lambda is  alpha_max = T / (precession per unit alpha),
where T is the precession that would go unnoticed. T = 0.65 arcsec per century is the probable
error of Mercury's observed advance in Clemence (1947), after removing the general precession.
The same T is applied to Venus, the Earth-Moon barycentre and Mars to compare their sensitivity;
it is not their actual observational uncertainty. Also shown: the alpha that would produce Mercury's whole 43 arcsec per
century without general relativity.
Runtime: about one second.
'''
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nbody_integrator"))
from nbody import ELEMENTS  # noqa: E402
from yukawa import precession_per_century  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
T = 0.65
lam = np.logspace(-2, 2, 400)                         # AU

fig, ax = plt.subplots(figsize=(8, 5))
print(f"Largest undetected |alpha| for a precession tolerance of {T} arcsec/century")
print(f"{'planet':10s}{'best lambda [AU]':>18s}{'smallest alpha_max':>20s}"
      + "".join(f"{'l=' + str(x):>11s}" for x in (0.1, 1.0, 10.0)))
for name in ("Mercury", "Venus", "EMB", "Mars"):
    a, e = ELEMENTS[name][:2]
    per_alpha = precession_per_century(a, e, 1.0, lam)
    alpha_max = T / per_alpha
    k = np.argmin(alpha_max)
    at = [T / precession_per_century(a, e, 1.0, x) for x in (0.1, 1.0, 10.0)]
    print(f"{name:10s}{lam[k]:18.3f}{alpha_max[k]:20.2e}" + "".join(f"{x:11.2e}" for x in at))
    ax.loglog(lam, alpha_max, label=f"{name}, T = {T} arcsec/century", linewidth=1)

a, e = ELEMENTS["Mercury"][:2]
alpha_43 = 42.98 / precession_per_century(a, e, 1.0, lam)
k = np.argmin(alpha_43)
print(f"\nalpha that gives Mercury 42.98 arcsec/century: smallest {alpha_43[k]:.2e} at lambda = {lam[k]:.3f} AU")
ax.loglog(lam, alpha_43, "--", color="black", linewidth=1, label="Mercury: alpha giving 43 arcsec/century")
ax.set(xlabel="range lambda [AU]", ylabel="strength |alpha|", ylim=(1e-10, 1e-2),
       title="Yukawa strengths excluded by perihelion precession (region above each curve)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "yukawa_constraints.png", dpi=150)
plt.show()
