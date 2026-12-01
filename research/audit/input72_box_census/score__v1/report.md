# Oracle census of input-72 box edits by detection score

**Tuning-only oracle census on the 500 already-used tuning images: ground truth picks the best of the frozen candidates. Chooser training, NMS and held-out detection scoring are pending.**

Eligibility follows `input72_box_choice` exactly except for the score floor: person, interior level-0 type-5 source anchor, original-frame area ≤ 96². Membership came from unedited outputs, and ground-truth matching followed. Every detection was offered the frozen 12 quarter-strength candidates plus no edit. The best gain is the oracle's choice among those 13 options, so it is never negative. Intervals are image bootstraps. [Protocol](../../../input72_box_census_protocol.md) · [Frozen manifest](../frozen__v1.json)

Verification: high band reproduces `input72_box_choice` v1 (51 detections; boxes 0.0e+00, IoU 0.0e+00, match flags equal True); `input72_box_edit` `score__v1` reproduced (offsets 0.0e+00, IoU 0.0e+00); anchor indexing and postprocess checks passed; eligible set reproduced True; zero edit identical True; local versus patched forward 1.3e-05 offsets and 1.2e-04 px; outside-window change 0.0e+00.

## Coverage

| Band | Eligible (images) | Matched (images) | Unmatched (images) | Unmatched share |
|---|---:|---:|---:|---:|
| [0.10, 0.20) | 1216 (98) | 58 (34) | 1158 (92) | 95% |
| [0.20, 0.30) | 42 (25) | 15 (15) | 27 (17) | 64% |
| ≥ 0.30 | 51 (33) | 36 (27) | 15 (14) | 29% |
| all ≥ 0.10 | 1309 (103) | 109 (57) | 1200 (95) | 92% |

## Opportunity on matched detections

| Band | Baseline IoU | Best-candidate gain | Best IoU | Gain ≥ 0.01 | No edit already best |
|---|---:|---:|---:|---:|---:|
| [0.10, 0.20) | 0.597 [0.575, 0.619] | 0.0199 [0.0157, 0.0247] | 0.617 [0.595, 0.640] | 76.2% [62.3%, 88.5%] | 0.0% [0.0%, 0.0%] |
| [0.20, 0.30) | 0.670 [0.619, 0.725] | 0.0120 [0.0079, 0.0173] | 0.682 [0.630, 0.740] | 33.3% [13.3%, 60.0%] | 0.0% [0.0%, 0.0%] |
| ≥ 0.30 | 0.751 [0.713, 0.787] | 0.0040 [0.0029, 0.0051] | 0.755 [0.718, 0.791] | 3.7% [0.0%, 11.1%] | 0.0% [0.0%, 0.0%] |
| all ≥ 0.10 | 0.666 [0.640, 0.693] | 0.0119 [0.0096, 0.0145] | 0.678 [0.653, 0.704] | 40.6% [30.0%, 51.9%] | 0.0% [0.0%, 0.0%] |

| Band difference (independent image bootstrap) | Best gain | Gain ≥ 0.01 |
|---|---:|---:|
| [0.10, 0.20) − ≥ 0.30 | +0.0160 [+0.0115, +0.0209] | +72.5% [+56.4%, +86.0%] |
| [0.20, 0.30) − ≥ 0.30 | +0.0080 [+0.0038, +0.0134] | +29.6% [+5.9%, +56.3%] |

Unmatched detections are kept in the coverage counts because any later edit policy will act on them too. Their IoU cannot be scored without a matched object.
