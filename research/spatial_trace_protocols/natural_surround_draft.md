# DRAFT: natural surround versus matched shuffle

**Status: draft, not frozen.** Nothing here has been measured on evaluation images. Two decisions, listed at the end, are needed before this becomes a TOML protocol and an `evaluate` command.

Module: [`research/natural_surround_controls.py`](../natural_surround_controls.py). Pixel comparison: [`comparison__v3.md`](../audit/natural_surround_runs/comparison__v3.md).

## Question

Does the photo's own texture in the surround annulus produce a different input-53 centre-by-surround interaction from its matched phase-shuffled twin, when all five upstream SE gains are fixed to the matched control's values within each four-arm comparison? If it does, does the difference reach full type-5 encoded width?

The block 8–9 reset contrast is recorded as a separate readout. It is not part of the primary question.

## Stimuli

| Arm | Content |
|---|---|
| ctrl | Gray-filled aperture of the photo (the pilot surround family) |
| C | Fixed centre grating: angle 90, period 32 px, RMS 0.24, radius 20 |
| S_nat, CS_nat | Natural annulus from `block89_transfer` unchanged: the photo's centred luminance under the 24–64 px annulus taper, normalised to RMS 0.12 and added to all three channels |
| S_shuf, CS_shuf | `annulus_matched` twin, specified below |

**The `annulus_matched` twin.** The construction has four steps:

1. Take the amplitude spectrum of the tapered annulus texture alone and give it random Fourier phase.
2. Run five alternating projections between the Fourier amplitude of the final natural perturbation and the annulus taper.
3. Apply the natural arm's masked centring and normalisation.
4. Apply a final scale so that the clipped annulus RMS equals the natural arm's.

Seeds are drawn in a fixed order from `stable_seed(image, row, col, "natural_shuffle_v2", k, base=20261204)`. The first draw that passes every pixel bar is used. Selection uses pixel statistics only and runs before any detector forward on that image.

### Pixel bars per cell

These come from the module's `CONFIG`:

- natural texture present: native RMS ≥ 0.03;
- channel values outside [0, 1] ≤ 0.5% of the square in every arm;
- clipped annulus RMS within 5% of the unclipped construction in every arm;
- shuffled/natural in-band (24–48 px) power-fraction ratio in [0.8, 1.25];
- shuffled/natural clipped annulus RMS in [0.95, 1.05];
- |in-band amplitude-weighted mean cos Δφ| ≤ 0.25 and |annulus pixel correlation| ≤ 0.25, against both the natural perturbation and its 180° rotation.

**Discovery evidence for this construction.** On the 44 discovery images that were not used to develop it:

- **Registered 16-draw budget:** 297/352 cells accepted (84.4%; 89.5% of cells whose natural arm is clean). This misses the 90% bar.
- **Post hoc 64-draw budget on the same images:** 317/352 (90.1%; 95.5% of clean cells).
- **Old block89 construction:** 211/352 under the block89 rule. With all bars and 64 draws it reached 305/352.

The remaining failures are cells where the natural arm itself clips (20) and gradient-dominated cells where any shuffle correlates by chance (15).

## Image group and exposure

The evaluation would use the 46 boundary-pilot validation images. This is the only group disjoint from discovery that the split notes allow without computing the val2017 shuffle. **These images are not fresh.** Beyond everything listed in `block89_transfer.toml`, the frozen `block89_transfer` v1 evaluation runs on them:

- the identical natural arm (S_nat, CS_nat);
- the old shuffled twin;
- all four arms under this same clamp;
- the additive block 3 start and the b8/b9 resets.

That run is now complete and scored. Its `report.md` and `score.json` contain unconditional natural and old-shuffle rows. I did not open them while preparing this draft. Whether anyone has read those rows determines how much this test can claim, so record that in the freeze manifest. If they have been read, the natural arm's input-53 interaction on these images is already known, and the primary contrast is only partly a new measurement. The new shuffled twin has never been rendered on them. `[3000:3200]` and `[4000:5000]` stay sealed.

## Measurements per cell

1. Natural batch `[ctrl, C, S_nat, CS_nat]` to obtain the control's five SE gain vectors. Every arm of both four-arm comparisons at that cell uses those vectors.
2. **Intact clamped four-arm comparison** for nat and for shuf, giving `I = CS − S − C + ctrl` for:
   - input 53 (3×3 mean; primary);
   - full type-5 encoded width `L0t5:dw`;
   - `route229_dw`, `g229_pre`, `x72` and `L0t5:person_margin`.
3. **Unclamped (natural-gain) interaction** for both, as a secondary readout.
4. **Separate readout:** the additive block 3 start and independent b8 and b9 resets (the `block89_transfer.four_arm` code), giving `D = I_b9 − I_b8` for nat and shuf.
5. **Pixel record** for every arm: clipped and unclipped annulus RMS, power, in-band fraction, clipping, phase coherence and correlation, seed, draws used and scale.

## Pre-specified analysis

All statistics are image-weighted, with 95% intervals from a 5,000-replicate image bootstrap.

- **Primary.** For each cell, compute `Δ53 = I_nat(x53) − I_shuf(x53)` from the intact clamped arms. The natural surround **differs** from its matched shuffle if the interval for `Δ53` excludes 0, two-sided. It **does not detectably differ** otherwise. In that case the report states the interval width as the bound.
- **Type-5 width, gated.** Only if the primary difference is detected: `Δw = I_nat(L0t5:dw) − I_shuf(L0t5:dw)`.
  - It **reaches** full type-5 width if the interval for `Δw` excludes 0.
  - Otherwise it is **not detected at width**.
  - `route229_dw` is reported descriptively, to separate the channel-229 route from the rest of the head.
  - If the primary difference is not detected, `Δw` is reported descriptively only.
- **Separate readout, outside both verdicts.**
  - `D_nat`, `D_shuf` and `D_nat − D_shuf`;
  - the signs of `I_b8` and `I_b9` for each arm.
- **Descriptive only:**
  - the unclamped interactions;
  - the secondary readouts;
  - the comparison against the old shuffle for the cells where it passed.

**Cell set.** Scoring uses the cells with an accepted control. The pixel go/no-go is evaluated on the evaluation images, from pixels alone, before any detector forward. If it fails, no detector measurement is made. The report lists excluded cells and their reasons.

## Checks per cell

These are the checks the two-image detector smoke verifies.

- The hooked natural forward equals the unhooked forward.
- The control gain vector is identical across the nat and shuf comparisons, and the gains applied equal the control's for all four arms.
- The natural arm is bit-identical to `block89_transfer`'s, and its readouts equal those saved in `block89_transfer__smoke__smoke_v3` on the smoke cells.
- The shuffled arm is regenerated from its saved seed and scale.
- Identity resets are exact, unpatched arms are unchanged, and the b12 reset zeroes input 53.
- No hooks remain.

## Detector smoke (discovery, two images)

[`detector_smoke__smoke_v1.json`](../audit/natural_surround_runs/detector_smoke__smoke_v1.json), images 2431 and 3255, 16 cells. It ran after the block89 evaluation finished, using the accepted draws from `pixels__smoke16__v3`. All 16 cells passed:

- hooked equals unhooked forward: 0;
- control gains identical across the nat and shuf comparisons: 0;
- the natural arm is bit-identical to block89's, and its readouts equal `block89_transfer__smoke__smoke_v3`'s: max |Δ| 0;
- the regenerated shuffled arm equals the pixel run's statistics: 0;
- identity resets and unpatched arms: 0;
- b12 reset |I53| ≤ 2.1e−7;
- no hooks remain.

The contrasts are descriptive. Two images give no interval and are not evidence about the question.

## Decisions needed before freezing

1. **Retry budget.** The registered budget of 16 did not reach 90% on the held-out discovery subset. A budget of 64 did, at 90.1%, but that was chosen after seeing that subset. Options:
   - (a) Adopt 64, labelled post hoc, and rely on the pixel go/no-go on the evaluation images, which involves no detector output.
   - (b) Keep 16 and accept a likely no-go.
2. **Cell eligibility.** Should cells where the natural arm alone fails clipping or RMS count against the 90% bar (the block89 rule), or should they be excluded first as a property of the stimulus? With budget 64 on discovery, the two rules give 90.1% and 95.5%.
