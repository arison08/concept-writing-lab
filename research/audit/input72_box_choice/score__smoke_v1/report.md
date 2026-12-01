# Choosing a whole-box input-72 edit without ground truth

**Tuning evidence on the 500 already-used tuning images: choices use no ground truth at inference; ground truth labels training folds and scores held-out choices. End-to-end detection and held-out runs are pending.**

**Smoke run** on the first two tuning images with an eligible detection. It verifies the pipeline; the numbers are not a result.

2 eligible person detections in 2 of 2 tuning images: score ≥ 0.3, interior level-0 type-5 source anchor, original-frame area ≤ 96². Eligibility used no ground truth. 2 detections in 2 images were matched to a person afterwards. 0 in 0 images were unmatched. 2 had at least one neighbor. Every method saw the same 12 frozen quarter-strength candidates plus no edit, as exact local-head boxes. Intervals resample images. [Protocol](../../../input72_box_choice_protocol.md) · [Frozen manifest](../frozen__smoke_v1.json) · [Curve](curve.svg)

Verification: `score__v1` reproduced (offsets 0.0e+00, IoU 0.0e+00); eligible set reproduced True; zero edit identical True; local versus patched forward 3.9e-06 offsets and 3.1e-05 px; no-edit box versus detector 0.0e+00 px; outside-window change 0.0e+00; held-out ground truth withheld: choices identical True, refits identical True.

## Matched detections

| Choice | IoU change vs no edit (primary) | Regret vs best exact candidate | Improved | Worsened | Left alone |
|---|---:|---:|---:|---:|---:|
| no_edit | +0.0000 | 0.0071 | 0.0% | 0.0% | 100.0% |
| random | +0.0006 | 0.0065 | 50.0% | 50.0% | 0.0% |
| neighbor_fixed | +0.0023 | 0.0048 | 50.0% | 50.0% | 0.0% |
| neighbor_tuned | +0.0000 | 0.0071 | 0.0% | 0.0% | 100.0% |
| learned | +0.0000 | 0.0071 | 0.0% | 0.0% | 100.0% |
| oracle | +0.0071 | 0.0000 | 100.0% | 0.0% | 0.0% |

| Paired difference in IoU change | Mean [95% interval] |
|---|---:|
| learned − neighbor_tuned | +0.0000 |
| learned − neighbor_fixed | -0.0023 |
| learned − random | -0.0006 |
| neighbor_tuned − random | -0.0006 |
| neighbor_fixed − random | +0.0017 |

## Unmatched detections

| Choice | Edit rate |
|---|---:|
| neighbor_fixed | — |
| neighbor_tuned | — |
| learned | — |

Random always edits. No edit never does.

## Fitted thresholds by fold

| Fold | Matched training detections | Neighbor margin | Learned penalty | Learned threshold |
|---:|---:|---:|---:|---:|
| 1 | 1 | inf | None | inf |
| 2 | 1 | inf | None | inf |
| 3 | 2 | inf | None | inf |
| 4 | 2 | inf | None | inf |
| 5 | 2 | inf | None | inf |

## IoU versus edit rate

Detection-pooled over matched detections. Thresholds sweep each method's confidence (agreement gain, predicted gain, exact gain for the oracle).

| Method | Edit rate (matched) | Edit rate (unmatched) | Mean IoU change | Improved | Worsened |
|---|---:|---:|---:|---:|---:|
| neighbor | 0.0% | — | +0.00000 | 0.0% | 0.0% |
| neighbor | 50.0% | — | +0.00420 | 50.0% | 0.0% |
| neighbor | 50.0% | — | +0.00420 | 50.0% | 0.0% |
| neighbor | 50.0% | — | +0.00420 | 50.0% | 0.0% |
| neighbor | 50.0% | — | +0.00420 | 50.0% | 0.0% |
| neighbor | 50.0% | — | +0.00420 | 50.0% | 0.0% |
| neighbor | 50.0% | — | +0.00420 | 50.0% | 0.0% |
| neighbor | 100.0% | — | +0.00230 | 50.0% | 50.0% |
| learned | 0.0% | — | +0.00000 | 0.0% | 0.0% |
| learned | 100.0% | — | +0.00569 | 100.0% | 0.0% |
| oracle | 0.0% | — | +0.00000 | 0.0% | 0.0% |
| oracle | 50.0% | — | +0.00431 | 50.0% | 0.0% |
| oracle | 50.0% | — | +0.00431 | 50.0% | 0.0% |
| oracle | 50.0% | — | +0.00431 | 50.0% | 0.0% |
| oracle | 50.0% | — | +0.00431 | 50.0% | 0.0% |
| oracle | 50.0% | — | +0.00431 | 50.0% | 0.0% |
| oracle | 50.0% | — | +0.00431 | 50.0% | 0.0% |
| oracle | 100.0% | — | +0.00707 | 100.0% | 0.0% |
