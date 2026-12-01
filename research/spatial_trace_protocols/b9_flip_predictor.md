# Block 8–9 flip predictor: evaluation protocol

Script: [`research/b9_flip_predictor.py`](../b9_flip_predictor.py).

- **Development:** [`development__v3.md`](../audit/b9_flip_predictor/development__v3.md), from records only.
- **Frozen model and predictions:** [`frozen__v1.json`](../audit/b9_flip_predictor/frozen__v1.json) and [table](../audit/b9_flip_predictor/frozen__v1.md).
- **Status:** the new grid has not been run through the detector.

## Question

Can a compact stimulus description predict input 53's interaction after the independent block 9 reset (signed), and the paired block 9 minus block 8 difference, for surround gratings that no fit has seen?

The setup is unchanged from `block89_transfer`:

- full-receptive-field additive block 3 start;
- the five SE gains fixed to the matched control's values within each four-arm comparison;
- independent b8 and b9 resets.

## Development evidence (records only)

Development used the scored `block89_transfer` v1 evaluation: seven grating conditions × 368 cells on the 46 validation images. The natural and shuffled rows were never loaded, so the natural-texture gate is untouched. Each fold held out one whole condition, so the same grating never appeared in both fit and check.

- **Block 9 reset interaction:**
  - Neither stimulus model beat the constant. Cell MAE was 0.190 (constant), 0.189 (params) and 0.190 (pixels).
  - Sign agreement was 70% for all three.
  - No model predicted the suppressive 45° condition (observed −0.065; every model predicted about +0.16).
  - In each fold the only other oblique condition is a single training point, so inner leave-one-condition-out chooses heavy shrinkage.
- **b9 − b8 difference:** the same pattern. Every cell was positive, so sign agreement was 100% for every model.
- **Image context:** a per-cell offset learned only from the fit conditions lowered block 9 cell MAE to about 0.12 and raised sign agreement to about 80%.
- **Interpretation:** cell-level variation mostly follows the image, and seven one-factor conditions cannot validate a between-condition orientation effect.

## Frozen models

All seven conditions are used. Ridge strength is chosen by leave-one-condition-out over the seven. Both obliques are present, so the parameter model can now use orientation.

| Model | Features |
|---|---|
| constant | mean of the seven condition means |
| params | cos 2(θ − 90), sin 2(θ − 90), log₂(period/32), cos φ, sin φ |
| pixels | Fixed quadrature Gabor bank (8 orientations, periods 16–64 px, σ = 0.5 period) on the rendered surround perturbation, pooled over the annulus: cardinal energy contrast (0° − 90°), oblique energy contrast (45° − 135°), energy-weighted log period, and the signed even/odd response of the dominant filter centred on the cell |

The rendered perturbation does not depend on the image, because the aperture is gray-filled. Each variant also has a secondary `+offset` form, using per-cell offsets estimated from the seven development conditions.

## New grid (unscored)

All conditions use period 32 px and RMS contrast 0.24, with the centre unchanged.

| Name | Surround angle | Phase |
|---|---:|---:|
| a22 | 22.5 | 0 |
| a67 | 67.5 | 0 |
| a90 | 90 (iso-oriented; never run with resets) | 0 |
| a112 | 112.5 | 0 |
| a157 | 157.5 | 0 |
| ph45 | 0 | 45 |
| ph270 | 0 | 270 |
| a45ph180 | 45 | 180 |
| a135ph180 | 135 | 180 |

The original replay grating is run alongside the grid. Its interactions must equal the development records for the same cells. The two crossed conditions test whether orientation and phase effects add.

## Images

The evaluation uses the same 46 validation images as development, with new stimulus conditions only. This isolates generalisation across stimuli, but the result does not transfer to new images. **These images are not fresh.** Their exposure is listed in `block89_transfer.toml`, plus the `block89_transfer` v1 evaluation itself, which supplied the development data. `[3000:3200]` and `[4000:5000]` stay sealed.

## Pre-specified analysis

This is frozen in the script's `PRIMARY` and recorded in `frozen__v1.json`.

**Primary.** The target is the block 9 interaction. For params − constant and for pixels − constant, compute the image-weighted cell MAE difference pooled over the nine new conditions, using a 5,000-replicate paired image bootstrap at 97.5% (Bonferroni over two comparisons).

- **Model better:** the upper bound is below 0.
- **Constant at least as good:** the lower bound is above 0.
- **Otherwise:** inconclusive.

**Disclosure.** I revised this primary after development and before freezing; no new-grid detector output existed. The original declaration was pixels − constant only, at 95%. For block 9 the final pixel fit shrank to within 0.003 of the constant, which would have made that comparison uninformative by construction. The record keeps both.

**Secondary.**

- pixels − params on block 9;
- the same comparisons on b9 − b8;
- cell sign agreement for every model and target;
- per-condition predicted versus observed means and mean signs, including whether a67, a90 and a112 go negative as the params model predicts;
- the `+offset` variants;
- the replay check.

## Commands (fish)

`selftest` has already run. It used the replay grating only, on one discovery image, and rendered no new-grid condition into the detector. Run the evaluation, then score:

```fish
cd ~/Repos/wsp-replication
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="b9 flip grid" nice -n 10 .venv/bin/python research/b9_flip_predictor.py evaluate --frozen research/audit/b9_flip_predictor/frozen__v1.json --tag v1 --hours 2 >> research/audit/b9_flip_predictor/evaluation__v1.log 2>&1 &
.venv/bin/python research/b9_flip_predictor.py score --run research/audit/spatial_trace_runs/b9_flip_grid__evaluation__v1
```

The run measures 10 conditions per cell. At block89's rate (about 8 s per condition per image), expect roughly an hour.

- Rerun the `evaluate` line unchanged to resume.
- `evaluate` refuses if the script changed after the freeze.
- `score` runs once. It refuses unless every cell check passed, and it compares the replay control with the development records.
