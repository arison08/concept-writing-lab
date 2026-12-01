# Frequency-tagging analyzer: toy verification and grid support

**Overall:** pass.

## Scalar toys from the reading note (32 × 32 phase sweep)

a = 0.6 cos φ_A, b = 0.5 cos φ_B, baseline z = −0.15, I = f(z+a+b) − f(z+a) − f(z+b) + f(z).

| activation | max abs I | mixed (±1, ±1) magnitudes | RMS outside those four |
|---|---:|---|---:|
| affine | 4.441e-16 | 2.1703e-18, 1.2062e-18, 1.2062e-18, 2.1703e-18 | 1.0454e-16 |
| hardswish | 0.100 | 0.0250, 0.0250, 0.0250, 0.0250 | 3.8288e-17 |
| relu | 0.450 | 0.0676, 0.0676, 0.0676, 0.0676 | 0.0999 |

Hardswish minus ab/3: 1.94e-16; inputs inside the quadratic region: True.

| check | result |
|---|---|
| affine_at_floor | pass |
| hardswish_equals_ab_over_3 | pass |
| hardswish_mixed_0.025 | pass |
| hardswish_nothing_else | pass |
| relu_rms_outside_0.0999 | pass |

## two_grating_phase__discovery__discovery_v1 — sf

A: 1 setting at 0.0°; B: 4 settings from 0.0° every 90.0°; Cartesian. Alias formula versus the grid DFT on a band-limited polynomial: 7.05e-15.

| component family | what this grid supports |
|---|---|
| mean | resolved only at the single A setting (every harmonic of that axis folds in); nearest alias order 1 |
| A first harmonic | unobservable (axis has one setting) |
| B first harmonic | resolved only at the single A setting (every harmonic of that axis folds in); nearest alias order 2 |
| A second harmonic | unobservable (axis has one setting) |
| B second harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 3 |
| mixed (±1, ±1): second order | unobservable (axis has one setting) |
| mixed (±2, ∓1), (±2, ±1): third order | unobservable (axis has one setting) |
| mixed (±1, ±2): third order | unobservable (axis has one setting) |

| toy | total I energy | mixed (±1, ±1) energy | other mixed energy |
|---|---:|---:|---:|
| affine | 6.163e-33 | 0.000 | 0.000 |
| hardswish | 0.005 | 0.000 | 0.000 |
| relu | 0.056 | 0.000 | 0.000 |

Leakage into a family's bins from harmonics the grid cannot separate (ReLU toy):

| family | status | leakage (abs) | relative |
|---|---|---:|---:|
| mixed (±1, ±1): second order | unobservable (axis has one setting) | – | – |
| mixed (±2, ∓1), (±2, ±1): third order | unobservable (axis has one setting) | – | – |

## two_grating_phase__discovery__discovery_v1 — ori

A: 1 setting at 0.0°; B: 4 settings from 0.0° every 90.0°; Cartesian. Alias formula versus the grid DFT on a band-limited polynomial: 7.05e-15.

| component family | what this grid supports |
|---|---|
| mean | resolved only at the single A setting (every harmonic of that axis folds in); nearest alias order 1 |
| A first harmonic | unobservable (axis has one setting) |
| B first harmonic | resolved only at the single A setting (every harmonic of that axis folds in); nearest alias order 2 |
| A second harmonic | unobservable (axis has one setting) |
| B second harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 3 |
| mixed (±1, ±1): second order | unobservable (axis has one setting) |
| mixed (±2, ∓1), (±2, ±1): third order | unobservable (axis has one setting) |
| mixed (±1, ±2): third order | unobservable (axis has one setting) |

| toy | total I energy | mixed (±1, ±1) energy | other mixed energy |
|---|---:|---:|---:|
| affine | 6.163e-33 | 0.000 | 0.000 |
| hardswish | 0.005 | 0.000 | 0.000 |
| relu | 0.056 | 0.000 | 0.000 |

Leakage into a family's bins from harmonics the grid cannot separate (ReLU toy):

| family | status | leakage (abs) | relative |
|---|---|---:|---:|
| mixed (±1, ±1): second order | unobservable (axis has one setting) | – | – |
| mixed (±2, ∓1), (±2, ±1): third order | unobservable (axis has one setting) | – | – |

## two_grating_phase__discovery__unseen_v1 — sf

A: 2 settings from 0.0° every 180.0°; B: 4 settings from 45.0° every 90.0°; Cartesian. Alias formula versus the grid DFT on a band-limited polynomial: 9.27e-15.

| component family | what this grid supports |
|---|---|
| mean | resolved; nearest alias order 2 |
| A first harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 3 |
| B first harmonic | resolved; nearest alias order 3 |
| A second harmonic | confounded with order-0 harmonics (same or lower order) |
| B second harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 |
| mixed (±1, ±1): second order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 |
| mixed (±2, ∓1), (±2, ±1): third order | confounded with order-1 harmonics (same or lower order) |
| mixed (±1, ±2): third order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 5 |

| toy | total I energy | mixed (±1, ±1) energy | other mixed energy |
|---|---:|---:|---:|
| affine | 1.541e-32 | 3.852e-33 | 0.000 |
| hardswish | 0.005 | 0.005 | 0.000 |
| relu | 0.047 | 0.031 | 0.000 |

Leakage into a family's bins from harmonics the grid cannot separate (ReLU toy):

| family | status | leakage (abs) | relative |
|---|---|---:|---:|
| mixed (±1, ±1): second order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 | 0.0102 | 0.075 |
| mixed (±2, ∓1), (±2, ±1): third order | confounded with order-1 harmonics (same or lower order) | 0.0294 | 1.240 |

## two_grating_phase__discovery__unseen_v1 — ori

A: 2 settings from 0.0° every 180.0°; B: 4 settings from 45.0° every 90.0°; Cartesian. Alias formula versus the grid DFT on a band-limited polynomial: 1.01e-14.

| component family | what this grid supports |
|---|---|
| mean | resolved; nearest alias order 2 |
| A first harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 3 |
| B first harmonic | resolved; nearest alias order 3 |
| A second harmonic | confounded with order-0 harmonics (same or lower order) |
| B second harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 |
| mixed (±1, ±1): second order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 |
| mixed (±2, ∓1), (±2, ±1): third order | confounded with order-1 harmonics (same or lower order) |
| mixed (±1, ±2): third order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 5 |

| toy | total I energy | mixed (±1, ±1) energy | other mixed energy |
|---|---:|---:|---:|
| affine | 1.541e-32 | 3.852e-33 | 0.000 |
| hardswish | 0.005 | 0.005 | 0.000 |
| relu | 0.047 | 0.031 | 0.000 |

Leakage into a family's bins from harmonics the grid cannot separate (ReLU toy):

| family | status | leakage (abs) | relative |
|---|---|---:|---:|
| mixed (±1, ±1): second order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 | 0.0102 | 0.075 |
| mixed (±2, ∓1), (±2, ±1): third order | confounded with order-1 harmonics (same or lower order) | 0.0294 | 1.240 |

## two_grating_phase_grid (unseen, proposed) — sf

A: 5 settings from 13.5° every 72.0°; B: 5 settings from 27.0° every 72.0°; Cartesian. Alias formula versus the grid DFT on a band-limited polynomial: 1.07e-14.

| component family | what this grid supports |
|---|---|
| mean | resolved; nearest alias order 5 |
| A first harmonic | resolved; nearest alias order 4 |
| B first harmonic | resolved; nearest alias order 4 |
| A second harmonic | resolved; nearest alias order 3 (adjacent) |
| B second harmonic | resolved; nearest alias order 3 (adjacent) |
| mixed (±1, ±1): second order | resolved; nearest alias order 5 |
| mixed (±2, ∓1), (±2, ±1): third order | resolved; nearest alias order 4 (adjacent) |
| mixed (±1, ±2): third order | resolved; nearest alias order 4 (adjacent) |

| toy | total I energy | mixed (±1, ±1) energy | other mixed energy |
|---|---:|---:|---:|
| affine | 3.106e-32 | 5.464e-34 | 2.491e-33 |
| hardswish | 0.003 | 0.003 | 0.000 |
| relu | 0.026 | 0.018 | 0.001 |

Leakage into a family's bins from harmonics the grid cannot separate (ReLU toy):

| family | status | leakage (abs) | relative |
|---|---|---:|---:|
| mixed (±1, ±1): second order | resolved; nearest alias order 5 | 0.0017 | 0.025 |
| mixed (±2, ∓1), (±2, ±1): third order | resolved; nearest alias order 4 (adjacent) | 0.0097 | 0.816 |

## two_grating_phase_grid (unseen, proposed) — ori

A: 5 settings from 13.5° every 72.0°; B: 5 settings from 13.5° every 72.0°; Cartesian. Alias formula versus the grid DFT on a band-limited polynomial: 1.55e-14.

| component family | what this grid supports |
|---|---|
| mean | resolved; nearest alias order 5 |
| A first harmonic | resolved; nearest alias order 4 |
| B first harmonic | resolved; nearest alias order 4 |
| A second harmonic | resolved; nearest alias order 3 (adjacent) |
| B second harmonic | resolved; nearest alias order 3 (adjacent) |
| mixed (±1, ±1): second order | resolved; nearest alias order 5 |
| mixed (±2, ∓1), (±2, ±1): third order | resolved; nearest alias order 4 (adjacent) |
| mixed (±1, ±2): third order | resolved; nearest alias order 4 (adjacent) |

| toy | total I energy | mixed (±1, ±1) energy | other mixed energy |
|---|---:|---:|---:|
| affine | 1.035e-32 | 9.023e-34 | 5.882e-33 |
| hardswish | 0.003 | 0.003 | 0.000 |
| relu | 0.028 | 0.018 | 0.002 |

Leakage into a family's bins from harmonics the grid cannot separate (ReLU toy):

| family | status | leakage (abs) | relative |
|---|---|---:|---:|
| mixed (±1, ±1): second order | resolved; nearest alias order 5 | 0.0018 | 0.027 |
| mixed (±2, ∓1), (±2, ±1): third order | resolved; nearest alias order 4 (adjacent) | 0.0085 | 0.714 |
