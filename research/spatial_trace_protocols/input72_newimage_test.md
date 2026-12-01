# Input 72 width effect: frozen new-image test of the eight-channel shortlist

Script: [`research/input72_newimage_test.py`](../input72_newimage_test.py). Reference (exploratory, previously scored images): [`eval__v2.md`](../audit/input72_width_shortlist/eval__v2.md).

**Status:** audit, scorer parity and the discovery smoke are complete. The pixel gate, detector measurement and scoring on the new images have **not** been run.

## Question

On images never used in this study, do the measured contributions of the fixed eight-channel shortlist account for the type-5 width change produced by swapping input 72's 3×3 window between matched natural and shuffled surrounds?

This is a **channel-accounting test on measured activations**. Each prediction is a partial sum of the same measured 672-channel change, so its error is the omitted-channel remainder. Forecasting width from pixels is a separate experiment.

## Images

The audit is in [`audit__v2.md`](../audit/input72_newimage/audit__v2.md).

The group is the **first 100 IDs of `[500:1500]` in the project's shuffle order** that have no hit in any scanned record and a local image file. That slice is the original held-out detector test. Earlier runs passed every image in it through the detector, for baseline AP and for AP of the channel-146 ×1.5 edit, but saved only aggregate AP.

It was chosen over `[1500:2500]` because the reserve slice was used to ablate a ranked channel list containing six of the eight shortlist channels. The other slices are tuning, mechanism pilots, this study's 92 boundary images, the regression-shortlist test, the ROME confirmation, or sealed.

- **Checkpoint:** COCO val2017 was not used to train it, but it is the checkpoint's standard evaluation set.
- **Dissection and fine-tuning:** both used train2017, whose IDs are disjoint from val2017.
- **`[4000:5000]` stays sealed:** its positions are excluded by construction, its IDs are hashed in memory only to verify the order against the ROME manifest, and none is written or opened.

The audit scans text-like files, including gzip, under the repository's research, detector, comparison, tracking, harness, notes, skills and breakout directories, plus `~/Projects/weight-space-programming`. It uses three rules:

- the earlier freshness rule;
- a broad standalone-integer rule;
- file names.

It does not cover binary arrays, runs that never saved per-image records, other machines, or how torchvision selected the checkpoint.

## Frozen design

**Cells.** The eight standard cells: (5,5), (5,14), (14,5), (14,14), (8,8), (8,11), (11,8), (11,11).

**Pixel gate**, reused unchanged from `natural_surround_headroom_gate.assess`:

- the natural arm is the photo's annulus texture;
- the shuffled twin is `annulus_matched`;
- unclipped RMS is matched, then one shared RGB headroom scale is applied over S and CS for both textures;
- a 64-draw budget, a minimum fed annulus RMS of 0.06, and the existing pixel bars;
- the gate is pixel-only.

**Proceed to detector measurement only if all three hold:**

- at least 90% of all 800 cells pass;
- at least 40 images have eligible cells;
- at least 250 eligible cells.

**Intervention**, reused unchanged from `natural_surround_width_channels.cell_test`:

- the five SE gain vectors are fixed to the matched control's natural values for all four arms;
- input 72's 3×3 window at the final projection input is swapped between natural and shuffle in the S and CS arms, in both directions;
- control and centre are unchanged;
- the readout is the 672 post-ReLU6 regression contributions to level-0 type-5 width, oriented natural minus shuffle;
- every cell's 672-channel sum must reconstruct the measured width change within 1e−5.

**Lists, unchanged:**

- shortlist [229, 173, 43, 621, 255, 554, 596, 135];
- magnitude control [229, 173, 43, 653, 484, 65, 331, 402].

**Scoring**, reused unchanged from `input72_width_shortlist_eval`:

- the absolute error is scored separately in each direction, averaged within the cell, then within the image, then across images;
- the comparators are the magnitude-control sum, zero, and a direction-specific median that gives equal weight to each image and leaves out the entire scored image;
- intervals are 95% paired image bootstraps with 5,000 replicates and seed 20261206.

**Decision.** The shortlist **passes** only if the upper 95% bound is below 0 for each of:

- shortlist − control;
- shortlist − zero;
- shortlist − constant.

All three must pass. This is an intersection-union test, so no multiplicity correction is needed. Otherwise the shortlist **fails**.

**Secondary:**

- three-way sign agreement, with |x| < 0.05 counted as zero;
- the largest misses;
- per-direction errors and biases.

## Checks already run

- **Parity** ([`parity__v1.json`](../audit/input72_newimage/parity__v1.json)): the scorer path used here reproduces `eval__v2`'s results exactly on the saved 333 cells. The decision rule passes on those exploratory records.
- **Smoke** ([`smoke__v1/report.md`](../audit/input72_newimage/smoke__v1/report.md)), on the two already-used discovery images 2431 and 3255:
  - the pixel gate is rerun;
  - channel vectors and widths are regenerated and compared with the saved width-channel smoke;
  - control gains are compared with the saved fine-trace gains;
  - patch footprint: input 72 only, 3×3, nothing else changes;
  - width reconstruction.

## Commands (fish)

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/input72_newimage_test.py freeze --audit research/audit/input72_newimage/audit__v2.json --smoke research/audit/input72_newimage/smoke__v1 --parity research/audit/input72_newimage/parity__v1.json --tag v1
.venv/bin/python research/input72_newimage_test.py gate --frozen research/audit/input72_newimage/frozen__v1.json
.venv/bin/python research/input72_newimage_test.py measure --frozen research/audit/input72_newimage/frozen__v1.json
.venv/bin/python research/input72_newimage_test.py score --frozen research/audit/input72_newimage/frozen__v1.json
```

**Order and refusals:**

- `freeze` opens no new image. It refuses unless the smoke and parity passed with the current code hashes.
- `gate` reads pixels only and resumes per image; rerun it unchanged. If the gate result says `GATE FAILED`, stop there.
- `measure` refuses unless the gate passed and its records are unchanged, and while a b9 grid evaluation is running. It resumes per image.
- `score` runs once, after every accepted cell is measured with all checks passed.
