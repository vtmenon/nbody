import matplotlib.pyplot as plt
import numpy as np
from survey_tools import analytic_period
from twobody_propagator import R_E, cOrbitState, propagate, toElements

eps = 1e-4
norb, spo = 20, 500
a = R_E + 400e3
T = analytic_period(a)
dt = T / spo

base = cOrbitState(400e3)
pert = base.copy()
pert[3:] *= 1 + eps

da = toElements(pert)["a"] - toElements(base)["a"]
predicted = 3 * np.pi * da
n = norb * spo
sep = np.linalg.norm(propagate(base, dt, n)[:, :3] - propagate(pert, dt, n)[:, :3], axis=1)

k = np.arange(1, norb + 1)
s_k = sep[k * spo]            
slope = np.polyfit(k, s_k, 1)[0]
print(f"velocity perturbation {eps:.0e}  ->  da = {da / 1e3:.3f} km")
print(f"predicted growth {predicted / 1e3:.3f} km/orbit,  fitted {slope / 1e3:.3f} km/orbit  "
      f"(relative difference {(slope - predicted) / predicted:.1e})")
print(f"s(20 orbits) / s(10 orbits) = {s_k[19] / s_k[9]:.3f}   (linear growth gives 2)")
print(f"{'orbit':>6s}{'separation [km]':>18s}{'per orbit [km]':>16s}")
for j in (1, 2, 5, 10, 15, 20):
    print(f"{j:6d}{s_k[j - 1] / 1e3:18.2f}{s_k[j - 1] / j / 1e3:16.3f}")

fig, ax = plt.subplots(figsize=(8, 4))
x = dt * np.arange(n + 1) / T
ax.plot(x, sep / 1e3, label="separation")
ax.plot(x, predicted * x / 1e3, "--", color="grey", linewidth=0.8, label="linear prediction")
ax.set(xlabel="time [orbits]", ylabel="separation [km]", title="Perturbed against unperturbed circular orbit")
ax.legend()
plt.show()