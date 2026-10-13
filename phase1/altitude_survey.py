from twobody_propagator import propagate, toElements, cOrbitState, toCartesian, GM_E
import numpy as np
'''
Low Earth Orbit: 400 kms. 
Middle Earth Orbit: 20,200 kms.
Molniya-Type High Earth Orbit: Eccentricity e
'''

leoState = cOrbitState(400e3)
print(leoState)
meoState = cOrbitState(202e5)
print(meoState)

#Molniya State HEO
t = 86164.0905/2
a = np.cbrt((GM_E*t**2)/(4*np.pi**2))
molniya = {"a":a, "e":0.72, "i": np.rad2deg(np.arccos(1/np.sqrt(5))), "raan": 0, "argp":270, "nu":0}
heoState = toCartesian(molniya)
