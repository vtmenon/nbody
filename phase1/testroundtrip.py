
import itertools

from survey_tools import wrap_diff
from twobody_propagator import toCartesian, toElements

TOL_A, TOL_E, TOL_ANGLE = 1e-9, 1e-9, 1e-7    # relative, absolute, degrees

a = 3e7
worst = {"a": 0.0, "e": 0.0, "i": 0.0, "raan": 0.0, "argp": 0.0, "nu": 0.0}
count = 0
for e, i, raan, argp, nu in itertools.product((0.05, 0.7), (20, 95, 160), (30, 200, 330),
                                              (15, 120, 250, 345), (10, 100, 190, 280)):
    out = toElements(toCartesian({"a": a, "e": e, "i": i, "raan": raan, "argp": argp, "nu": nu}))
    worst["a"] = max(worst["a"], abs(out["a"] - a) / a)
    worst["e"] = max(worst["e"], abs(out["e"] - e))
    for key, value in (("i", i), ("raan", raan), ("argp", argp), ("nu", nu)):
        worst[key] = max(worst[key], abs(wrap_diff(out[key], value)))
    count += 1

print(f"{count} generic cases")
print(f"  max |da|/a = {worst['a']:.1e}   max |de| = {worst['e']:.1e}")
print("  max angle error [deg]: " + "   ".join(f"{k} {worst[k]:.1e}" for k in ("i", "raan", "argp", "nu")))
assert worst["a"] < TOL_A and worst["e"] < TOL_E
assert all(worst[k] < TOL_ANGLE for k in ("i", "raan", "argp", "nu"))

circ = toElements(toCartesian({"a": a, "e": 0.0, "i": 40, "raan": 70, "argp": 110, "nu": 200}))
equa = toElements(toCartesian({"a": a, "e": 0.3, "i": 0.0, "raan": 70, "argp": 110, "nu": 200}))
print("\ne = 0 (argp, nu undefined):", {k: round(float(v), 6) for k, v in circ.items()})
print("i = 0 (raan undefined):    ", {k: round(float(v), 6) for k, v in equa.items()})
assert abs(circ["a"] - a) / a < TOL_A and abs(circ["i"] - 40) < TOL_ANGLE and abs(circ["raan"] - 70) < TOL_ANGLE
assert abs(equa["a"] - a) / a < TOL_A and abs(equa["e"] - 0.3) < TOL_E and abs(equa["i"]) < TOL_ANGLE
print("\nROUND TRIP PASSED")