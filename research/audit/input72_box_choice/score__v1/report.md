# Choosing a whole-box input-72 edit without ground truth

**Tuning evidence on the 500 already-used tuning images: choices use no ground truth at inference; ground truth labels training folds and scores held-out choices. End-to-end detection and held-out runs are pending.**

51 eligible person detections in 33 of 500 tuning images: score ≥ 0.3, interior level-0 type-5 source anchor, original-frame area ≤ 96². Eligibility used no ground truth. 36 detections in 27 images were matched to a person afterwards. 15 in 14 images were unmatched. 51 had at least one neighbor. Every method saw the same 12 frozen quarter-strength candidates plus no edit, as exact local-head boxes. Intervals resample images. [Protocol](../../../input72_box_choice_protocol.md) · [Frozen manifest](../frozen__v1.json) · [Curve](curve.svg)

Verification: `score__v1` reproduced (offsets 0.0e+00, IoU 0.0e+00); eligible set reproduced True; zero edit identical True; local versus patched forward 6.2e-06 offsets and 4.6e-05 px; no-edit box versus detector 0.0e+00 px; outside-window change 0.0e+00; held-out ground truth withheld: choices identical True, refits identical True.

## Matched detections

| Choice | IoU change vs no edit (primary) | Regret vs best exact candidate | Improved | Worsened | Left alone |
|---|---:|---:|---:|---:|---:|
| no_edit | +0.0000 [+0.0000, +0.0000] | 0.0040 [0.0029, 0.0052] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 100.0% [100.0%, 100.0%] |
| random | +0.0000 [-0.0001, +0.0001] | 0.0040 [0.0029, 0.0051] | 48.8% [46.3%, 50.8%] | 50.9% [49.0%, 53.2%] | 0.0% [0.0%, 0.0%] |
| neighbor_fixed | +0.0004 [-0.0010, +0.0021] | 0.0035 [0.0022, 0.0050] | 48.8% [30.9%, 66.7%] | 51.2% [33.3%, 69.1%] | 0.0% [0.0%, 0.0%] |
| neighbor_tuned | +0.0008 [-0.0006, +0.0024] | 0.0032 [0.0020, 0.0045] | 32.7% [16.7%, 50.6%] | 25.3% [11.1%, 40.7%] | 42.0% [25.3%, 59.9%] |
| learned | +0.0013 [+0.0000, +0.0027] | 0.0027 [0.0016, 0.0041] | 40.7% [24.1%, 58.6%] | 24.1% [9.9%, 39.5%] | 35.2% [18.5%, 53.7%] |
| oracle | +0.0040 [+0.0029, +0.0052] | 0.0000 [0.0000, 0.0000] | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |

| Paired difference in IoU change | Mean [95% interval] |
|---|---:|
| learned − neighbor_tuned | +0.0005 [-0.0004, +0.0014] |
| learned − neighbor_fixed | +0.0008 [-0.0002, +0.0018] |
| learned − random | +0.0013 [+0.0000, +0.0027] |
| neighbor_tuned − random | +0.0008 [-0.0006, +0.0023] |
| neighbor_fixed − random | +0.0004 [-0.0010, +0.0021] |

## Unmatched detections

| Choice | Edit rate |
|---|---:|
| neighbor_fixed | 100.0% [100.0%, 100.0%] |
| neighbor_tuned | 71.4% [49.8%, 92.9%] |
| learned | 85.7% [64.3%, 100.0%] |

Random always edits. No edit never does.

## Fitted thresholds by fold

| Fold | Matched training detections | Neighbor margin | Learned penalty | Learned threshold |
|---:|---:|---:|---:|---:|
| 1 | 28 | 0.003 | 10.0 | 0.00026 |
| 2 | 25 | 0.003 | 1000.0 | 0.0 |
| 3 | 30 | 0.003 | 1000.0 | 0.0 |
| 4 | 32 | 0.003 | 1000.0 | 0.00122 |
| 5 | 29 | 0.003 | 1000.0 | 0.001221 |

## IoU versus edit rate

Detection-pooled over matched detections. Thresholds sweep each method's confidence (agreement gain, predicted gain, exact gain for the oracle).

| Method | Edit rate (matched) | Edit rate (unmatched) | Mean IoU change | Improved | Worsened |
|---|---:|---:|---:|---:|---:|
| neighbor | 0.0% | 0.0% | +0.00000 | 0.0% | 0.0% |
| neighbor | 11.1% | 13.3% | -0.00003 | 2.8% | 8.3% |
| neighbor | 27.8% | 20.0% | +0.00044 | 13.9% | 13.9% |
| neighbor | 36.1% | 46.7% | +0.00033 | 16.7% | 19.4% |
| neighbor | 55.6% | 53.3% | +0.00068 | 30.6% | 25.0% |
| neighbor | 69.4% | 73.3% | +0.00032 | 33.3% | 36.1% |
| neighbor | 83.3% | 86.7% | +0.00027 | 38.9% | 44.4% |
| neighbor | 100.0% | 100.0% | +0.00021 | 47.2% | 52.8% |
| learned | 0.0% | 0.0% | +0.00000 | 0.0% | 0.0% |
| learned | 5.6% | 6.7% | +0.00004 | 2.8% | 2.8% |
| learned | 19.4% | 40.0% | +0.00079 | 16.7% | 2.8% |
| learned | 36.1% | 46.7% | +0.00095 | 27.8% | 8.3% |
| learned | 52.8% | 60.0% | +0.00101 | 36.1% | 16.7% |
| learned | 72.2% | 66.7% | +0.00108 | 44.4% | 27.8% |
| learned | 83.3% | 86.7% | +0.00137 | 55.6% | 27.8% |
| learned | 100.0% | 100.0% | +0.00151 | 63.9% | 36.1% |
| oracle | 0.0% | — | +0.00000 | 0.0% | 0.0% |
| oracle | 11.1% | — | +0.00108 | 11.1% | 0.0% |
| oracle | 25.0% | — | +0.00200 | 25.0% | 0.0% |
| oracle | 38.9% | — | +0.00264 | 38.9% | 0.0% |
| oracle | 55.6% | — | +0.00313 | 55.6% | 0.0% |
| oracle | 69.4% | — | +0.00339 | 69.4% | 0.0% |
| oracle | 83.3% | — | +0.00357 | 83.3% | 0.0% |
| oracle | 100.0% | — | +0.00372 | 100.0% | 0.0% |
