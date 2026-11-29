# Far-background cues for channel 229: smoke

Scope: far background (d <= -24 px, no annotated mask in the 16 px window). Cells: 426 in 2 images.
Split (seed 0): discovery 1 images, validation 1 images.
Tolerances: |object distance diff| <= 8 px, |border diff| <= 16 px, grid <= 4 cells.
Pairs: discovery 21 (from 1 images; 34 active cells unmatched); validation 55 (from 1 images; 52 unmatched).

## Discovery: active minus inactive, per cue

| cue | pairs | wins | ties | losses | balance | mean diff |
|---|---|---|---|---|---|---|
| contrast | 21 | 11 | 0 | 10 | +0.05 | -0.0309 |
| edge | 21 | 13 | 0 | 8 | +0.24 | -0.004 |
| brightness | 21 | 12 | 0 | 9 | +0.14 | 0.1132 |
| saturation | 21 | 9 | 0 | 12 | -0.14 | -0.0132 |

Chosen on discovery: edge (higher in active cells).

## Validation (scored once)

- pairs 55: wins 18, ties 0, losses 37; balance -0.35
- mean direction-adjusted difference: -0.0189
- 95% CI (image cluster bootstrap): [-0.0189, -0.0189] over 1 images

Counterexamples (validation pairs where the cue points the other way most strongly):
- image 187513: active cell [6, 7] (edge 0.009) vs inactive [7, 11] (0.163)
- image 187513: active cell [6, 6] (edge 0.011) vs inactive [7, 10] (0.159)
- image 187513: active cell [6, 15] (edge 0.009) vs inactive [7, 16] (0.152)

Crops: /home/aryan/Repos/wsp-replication/research/audit/far_background_crops/smoke (16 px window x4 and 64 px context; red marker at the cell centre; red mask edge in context).
