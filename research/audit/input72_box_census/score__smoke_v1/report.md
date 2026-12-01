# Oracle census of input-72 box edits by detection score

**Tuning-only oracle census on the 500 already-used tuning images: ground truth picks the best of the frozen candidates. Chooser training, NMS and held-out detection scoring are pending.**

**Smoke run** on the first two tuning images with an eligible detection; it verifies the pipeline.

Eligibility follows `input72_box_choice` exactly except for the score floor: person, interior level-0 type-5 source anchor, original-frame area ≤ 96². Membership came from unedited outputs, and ground-truth matching followed. Every detection was offered the frozen 12 quarter-strength candidates plus no edit. The best gain is the oracle's choice among those 13 options, so it is never negative. Intervals are image bootstraps. [Protocol](../../../input72_box_census_protocol.md) · [Frozen manifest](../frozen__smoke_v1.json)

Verification: high band reproduces `input72_box_choice` v1 (1 detections; boxes 0.0e+00, IoU 0.0e+00, match flags equal True); `input72_box_edit` `score__v1` reproduced (offsets 0.0e+00, IoU 0.0e+00); anchor indexing and postprocess checks passed; eligible set reproduced True; zero edit identical True; local versus patched forward 5.6e-06 offsets and 4.6e-05 px; outside-window change 0.0e+00.

## Coverage

| Band | Eligible (images) | Matched (images) | Unmatched (images) | Unmatched share |
|---|---:|---:|---:|---:|
| [0.10, 0.20) | 14 (1) | 0 (0) | 14 (1) | 100% |
| [0.20, 0.30) | 0 (0) | 0 (0) | 0 (0) | — |
| ≥ 0.30 | 1 (1) | 1 (1) | 0 (0) | 0% |
| all ≥ 0.10 | 15 (2) | 1 (1) | 14 (1) | 93% |

## Opportunity on matched detections

| Band | Baseline IoU | Best-candidate gain | Best IoU | Gain ≥ 0.01 | No edit already best |
|---|---:|---:|---:|---:|---:|
| [0.10, 0.20) | — | — | — | — | — |
| [0.20, 0.30) | — | — | — | — | — |
| ≥ 0.30 | 0.802 | 0.0055 | 0.807 | 0.0% | 0.0% |
| all ≥ 0.10 | 0.802 | 0.0055 | 0.807 | 0.0% | 0.0% |

| Band difference (independent image bootstrap) | Best gain | Gain ≥ 0.01 |
|---|---:|---:|
| [0.10, 0.20) − ≥ 0.30 | — | — |
| [0.20, 0.30) − ≥ 0.30 | — | — |

Unmatched detections are kept in the coverage counts because any later edit policy will act on them too. Their IoU cannot be scored without a matched object.
