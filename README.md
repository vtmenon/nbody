# N-Body Orbit Simulation Project

Course project supervised by Prof. Prasanta Kumar Das (BITS Pilani, Goa).

## Scope

A staged progression from elementary two-body orbital mechanics through to a
full N-body treatment incorporating general-relativistic corrections.

## Phases

### Phase 1 — Elementary Orbital Mechanics (Earth–satellite system)
Target: 19 September

1. Two-body Kepler propagator (RK4, vis-viva ICs, conservation diagnostics,
   Cartesian ↔ classical orbital elements)
2. Altitude regime survey (LEO / MEO / Molniya HEO)
3. Geostationary mechanics and its perturbations
4. J2 oblateness as a general perturbing potential
5. Phase 1 validation write-up

### Phase 2 — Full N-Body / GR Incorporation
Target: late November (scope to be triaged against Phase 1 outcomes)

- Post-Newtonian perihelion precession
- Modified-gravity (Yukawa) comparison
- Chaos / Lyapunov exponent analysis
- Symplectic integrators
- Kozai–Lidov mechanism under GR

## Repository layout

```
nbody-project/
├── phase1/   # two-body propagator, altitude survey, GEO, J2
├── phase2/            # N-body integration, PN corrections, chaos analysis
├── notebooks/                  # exploratory analysis, plots for write-ups
├── reports/                    # phase write-ups (markdown/PDF)
├── requirements.txt
└── README.md
```

## Environment

```
pip install -r requirements.txt
```

## Status

- [ ] Phase 1, Item 1 — two-body propagator
- [ ] Phase 1, Item 2 — altitude regime survey
- [ ] Phase 1, Item 3 — geostationary mechanics
- [ ] Phase 1, Item 4 — J2 perturbation
- [ ] Phase 1, Item 5 — write-up
