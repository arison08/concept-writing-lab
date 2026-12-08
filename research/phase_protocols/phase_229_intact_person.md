# phase_229_intact_person: does the c2 low-pass result transfer to person-adjacent cells in native person images?

Runner: `research/phase_229_intact_person.py`. Outputs: `research/audit/phase_runs/phase_229_intact_person/` only.

**Status: protocol fixed 2026-12-08, before any smoke or edited forward.**

**Label: exploratory engineering on previously exposed annotated person images.**

## Why this test

| Earlier study | Result |
|---|---|
| `phase_229_lowpass_prediction` (central far-background cells) | Supported: D = −0.135 [−0.222, −0.054] |
| `phase_229_person_background` (cutouts on replaced backgrounds) | Not supported: D in the balance on the opposite side, +0.14 [+0.01, +0.29] |

The composite study also carried large seams (25 of 30 person-cells failed the seam control) and mostly closed gates (240 of 300). This test uses the native image throughout, with no cutout, so there is no seam.

## Cohort (annotations only)

**Pool.** The same previously exposed slices as the composite study, in this order: tuning [0:500], [2500:2900], [3000:4000]. Excluded:
- the 75 development (nomination) images;
- the 12 frozen low-pass gallery images;
- every image used by the composite study (smoke and run persons and backgrounds).

The sealed reserves are refused.

**Image eligibility.**
- At least one person; no crowd annotation; every person has a polygon mask.
- The target person is the largest. Its area in the 320 × 320 canvas is 1,500 px to half the canvas.
- At least 30% of the canvas is fully edited (m = 1).

**Full run.** The first 200 eligible images in pool order. The smoke previews this list, and `run` stops if it differs.

**Smoke.** The first 4 eligible images among the 75 development images, which are already excluded from the run.

## Protection and edits

**Protection.** Every annotated person mask, with a fixed buffer:
- edit weight m = 0 within 16 px of any person (EDT distance);
- a cosine ramp to 1 at 24 px;
- 1 beyond.

Protected pixels must be bit-identical in every edited image.

**Edits.** Imported unchanged from `phase_229_person_background.edit_pair`, which uses the case simulator's recipe and its energy helpers:
- low-pass is the m-weighted blend toward a Gaussian blur, σ = 4 px;
- the coarse control is img − blur + region mean;
- the larger perturbation is scaled down until the energies match at dose 1.

**Identity replay.** The native image passes through the edit path at dose 0 and must reproduce the native records exactly. A hybrid with edited = native must too.

## Cells (mask geometry first, native forward second, both before any edited forward)

**Location classes.** Every interior cell (rows and columns 1–18) is classed against the target person mask:

| Class | Rule |
|---|---|
| inside | coverage ≥ 0.9 |
| boundary | 0.1 ≤ coverage < 0.9 |
| adjacent | coverage < 0.1 and minimum pixel distance ≤ 32 px |
| surround | coverage 0, distance in (32, 96] px, and no other person in the cell |

Each cell records its annulus edit cover: the share of its 40–120 px annulus with m = 1.

**Native forward.** It records g, E72, E8, Erest and B, and the native gate kind:
- closed: g ≤ 0;
- saturated: g ≥ 6;
- open input-72-dominant: E72 > 0 and E72 − E8 ≥ 0.30 g;
- open eight-dominant;
- open other.

**Primary group.** Person-adjacent cells (boundary or adjacent) that are open, input-72-dominant, with annulus edit cover ≥ 0.25.

`registration.json` holds every cell, its class, gate kind and primary flag, plus the yield table. It is written before the first edited forward.

**Sparsity rule.** The primary is scored only with ≥ 30 cells in ≥ 10 images. Otherwise it reads `too_sparse`, and eligibility is not changed.

## Readouts (all real forwards)

**Arms per cell.**
- native, low-pass, coarse;
- low-pass with input 72's projection into channel 229 restored from the native tap;
- coarse with input 72 restored.

Restorations are hybrid replays, checked against real spliced modules.

**Intervals.** Paired whole-image intervals: the cell mean within an image, then the mean over images, using `phase_gate_predict.Boot` with 5,000 replicates and seed 20261218.

## Decision rule (frozen)

**Primary.** At primary cells, D72 = E72(low-pass) − E72(coarse) = ΔE72(low-pass) − ΔE72(coarse). The predicted sign is −1. The primary is supported if the 95% interval lies below 0. The image share of negative D72 is reported.

**Contrast for comparison with the composite study.** Dbal = Δ(E72 − E8)(low-pass) − Δ(E72 − E8)(coarse). It is reported separately, with ΔE8 for both edits.

**Restoration.**
- Δg = g(low-pass) − g(native).
- U = g(low-pass) − g(low-pass, 72 restored), the signed amount undone.
- F = mean U / mean Δg.
- Supported if the Δg interval excludes 0 and F's lower bound is ≥ 0.5. Otherwise `not_supported`, or `denominator_not_established`.
- Signed U and Δg, the post-ReLU6 equivalents, and the count of cells with \|Δg\| < 0.01 are reported.

**ReLU6 transitions.** Native → low-pass and native → coarse, counted as closed, open or saturated.

**Width (own readouts, not gated).**
- Channel 229's encoded width w229: low-pass − native, coarse − native, low-pass − coarse, and its change under restoration.
- Full-head width Y: the same contrasts, and the change remaining after restoration.

**Geometry-defined cohort (separate readout).** The same summaries for every location class × {all, natively open, natively closed}, plus all cells together. This readout is not gated.

## Checks (any failure → run invalid)

- protected pixels bit-identical; edited share ≥ 0.30 per image; energy match within 0.1%; pixels in range;
- identity replay exact (≤ 1e−12) and the identity image bit-identical;
- restoring all 112 inputs returns native g, and Y_edit − w229_edit + w229_native, within 1e−9;
- explicit vs real modules ≤ 1e−4 for g and Y on every forward, including restorations;
- decomposition and set recombination ≤ 1e−9; width partition ≤ 1e−9.

## Smoke

The smoke covers the 4 development images end to end, plus:
- **Planted scoring.** A 10-image synthetic table with unequal cells exercises the supported, opposite, too-sparse and denominator branches, equal image weighting and transition counts.
- **Cohort and guards.** The run-cohort preview (200 images), the image guard, the overwrite guard, only smoke images loaded, every location class registered, and the gallery build.

## Commands

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/run_lock.py --out research/audit/phase_runs/phase_229_intact_person --log research/audit/phase_runs/phase_229_intact_person/smoke__v1.log -- .venv/bin/python research/phase_229_intact_person.py smoke --tag v1
.venv/bin/python research/run_lock.py --out research/audit/phase_runs/phase_229_intact_person --log research/audit/phase_runs/phase_229_intact_person/run__v1.log -- .venv/bin/python research/phase_229_intact_person.py run --smoke research/audit/phase_runs/phase_229_intact_person/smoke__v1.json --tag v1
```
