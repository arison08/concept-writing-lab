# FCOS centerness versus person-logit swaps at aligned candidate cells

**Retrospective analysis of previously scored images.** Records only (native scale × translation sweep, 300 registered images; cohorts selected using the related resize outcome). Each candidate is a cell stored in both the recipient and donor arm at the same offset and grid; the recipient box and its IoU with the recipient-frame target are fixed. Score = sqrt(sigmoid(logit) · sigmoid(ctr)); ≥ 0.50 counts as above. **Crossings are candidate outcomes**: top-k, NMS, the cap and assignment are not replayed, so a crossing is not a detection rescue. Intervals: 95% percentile bootstrap over the 300 images (5000 draws, seed 17); fractions are of localized candidates (recipient IoU ≥ 0.50) in that sense.

## Crossings among localized candidates

Up = recipient score < 0.50, counted if the swap reaches ≥ 0.50. Down = recipient ≥ 0.50, counted if the swap falls below. `ctr not logit` = centerness swap alone crosses and logit swap alone does not; `only both` = neither single swap crosses but the joint swap does.

| Cohort | Recipient | Sense | Localized | Ctr swap | Logit swap | Both | Ctr not logit | Logit not ctr | Only both |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x | up | 5749 (27 images) | 103 (0.018 [0.011, 0.028]) | 190 (0.033 [0.022, 0.046]) | 346 (0.060 [0.044, 0.080]) | 68 (0.012 [0.007, 0.019]) | 155 (0.027 [0.017, 0.038]) | 128 (0.022 [0.015, 0.031]) |
| resize_only | 1.00x | down | 255 (20 images) | 16 (0.063 [0.015, 0.142]) | 96 (0.376 [0.212, 0.583]) | 85 (0.333 [0.179, 0.541]) | 3 (0.012 [0.000, 0.035]) | 83 (0.325 [0.151, 0.531]) | 1 (0.004 [0.000, 0.011]) |
| resize_only | 1.20x | up | 5881 (27 images) | 13 (0.002 [0.001, 0.004]) | 138 (0.023 [0.010, 0.044]) | 111 (0.019 [0.007, 0.036]) | 11 (0.002 [0.001, 0.003]) | 136 (0.023 [0.010, 0.044]) | 11 (0.002 [0.001, 0.004]) |
| resize_only | 1.20x | down | 552 (26 images) | 192 (0.348 [0.286, 0.430]) | 286 (0.518 [0.388, 0.657]) | 364 (0.659 [0.553, 0.782]) | 58 (0.105 [0.061, 0.153]) | 152 (0.275 [0.186, 0.373]) | 37 (0.067 [0.042, 0.093]) |
| neither | 1.00x | up | 9543 (48 images) | 22 (0.002 [0.001, 0.005]) | 57 (0.006 [0.002, 0.011]) | 107 (0.011 [0.005, 0.019]) | 20 (0.002 [0.001, 0.004]) | 55 (0.006 [0.002, 0.011]) | 49 (0.005 [0.002, 0.009]) |
| neither | 1.00x | down | 44 (11 images) | 4 (0.091 [0.017, 0.259]) | 14 (0.318 [0.156, 0.714]) | 13 (0.295 [0.151, 0.647]) | 1 (0.023 [0.000, 0.095]) | 11 (0.250 [0.115, 0.556]) | 0 (0.000 [0.000, 0.000]) |
| neither | 1.20x | up | 10018 (48 images) | 3 (0.000 [0.000, 0.001]) | 40 (0.004 [0.002, 0.007]) | 27 (0.003 [0.001, 0.005]) | 3 (0.000 [0.000, 0.001]) | 40 (0.004 [0.002, 0.007]) | 8 (0.001 [0.000, 0.001]) |
| neither | 1.20x | down | 132 (15 images) | 53 (0.402 [0.258, 0.552]) | 95 (0.720 [0.458, 0.929]) | 101 (0.765 [0.496, 0.946]) | 5 (0.038 [0.000, 0.087]) | 47 (0.356 [0.167, 0.516]) | 2 (0.015 [0.000, 0.047]) |

Full crossing patterns (which of ctr_swap, logit_swap, both cross):

- resize_only|1.00x: `{"both (down)": 1, "ctr_swap (down)": 1, "ctr_swap+both (down)": 2, "ctr_swap+logit_swap+both (down)": 13, "logit_swap (down)": 14, "logit_swap+both (down)": 69, "none (down)": 155, "both (up)": 128, "ctr_swap (up)": 33, "ctr_swap+both (up)": 35, "ctr_swap+logit_swap+both (up)": 35, "logit_swap (up)": 7, "logit_swap+both (up)": 148, "none (up)": 5363}`
- resize_only|1.20x: `{"both (down)": 37, "ctr_swap (down)": 16, "ctr_swap+both (down)": 42, "ctr_swap+logit_swap+both (down)": 134, "logit_swap (down)": 1, "logit_swap+both (down)": 151, "none (down)": 171, "both (up)": 11, "ctr_swap (up)": 9, "ctr_swap+both (up)": 2, "ctr_swap+logit_swap+both (up)": 2, "logit_swap (up)": 40, "logit_swap+both (up)": 96, "none (up)": 5721}`
- neither|1.00x: `{"ctr_swap (down)": 1, "ctr_swap+logit_swap+both (down)": 3, "logit_swap (down)": 1, "logit_swap+both (down)": 10, "none (down)": 29, "both (up)": 49, "ctr_swap (up)": 15, "ctr_swap+both (up)": 5, "ctr_swap+logit_swap+both (up)": 2, "logit_swap (up)": 4, "logit_swap+both (up)": 51, "none (up)": 9417}`
- neither|1.20x: `{"both (down)": 2, "ctr_swap+both (down)": 5, "ctr_swap+logit_swap+both (down)": 48, "logit_swap (down)": 1, "logit_swap+both (down)": 46, "none (down)": 30, "both (up)": 8, "ctr_swap (up)": 3, "logit_swap (up)": 21, "logit_swap+both (up)": 19, "none (up)": 9967}`

## By offset (counts, up and down)

| Cohort | Recipient | dx,dy | Up n | Up ctr | Up logit | Up both | Down n | Down ctr | Down logit | Down both |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x | -8,-8 | 601 | 19 | 22 | 44 | 26 | 4 | 12 | 12 |
| resize_only | 1.00x | +0,-8 | 621 | 3 | 22 | 42 | 27 | 0 | 10 | 10 |
| resize_only | 1.00x | +8,-8 | 616 | 11 | 29 | 47 | 29 | 2 | 9 | 9 |
| resize_only | 1.00x | -8,+0 | 631 | 17 | 21 | 37 | 41 | 2 | 18 | 17 |
| resize_only | 1.00x | +0,+0 | 671 | 5 | 20 | 43 | 5 | 1 | 1 | 1 |
| resize_only | 1.00x | +8,+0 | 673 | 9 | 22 | 34 | 32 | 1 | 12 | 8 |
| resize_only | 1.00x | -8,+8 | 649 | 11 | 19 | 34 | 34 | 3 | 16 | 13 |
| resize_only | 1.00x | +0,+8 | 626 | 13 | 19 | 31 | 28 | 0 | 5 | 3 |
| resize_only | 1.00x | +8,+8 | 661 | 15 | 16 | 34 | 33 | 3 | 13 | 12 |
| resize_only | 1.20x | -8,-8 | 610 | 3 | 20 | 15 | 57 | 25 | 32 | 45 |
| resize_only | 1.20x | +0,-8 | 625 | 2 | 15 | 15 | 67 | 24 | 38 | 45 |
| resize_only | 1.20x | +8,-8 | 646 | 3 | 14 | 11 | 67 | 20 | 41 | 47 |
| resize_only | 1.20x | -8,+0 | 650 | 0 | 23 | 19 | 63 | 17 | 25 | 38 |
| resize_only | 1.20x | +0,+0 | 636 | 0 | 7 | 5 | 58 | 28 | 45 | 50 |
| resize_only | 1.20x | +8,+0 | 691 | 2 | 13 | 10 | 60 | 18 | 29 | 35 |
| resize_only | 1.20x | -8,+8 | 672 | 1 | 19 | 17 | 58 | 21 | 29 | 36 |
| resize_only | 1.20x | +0,+8 | 664 | 0 | 12 | 5 | 64 | 17 | 24 | 33 |
| resize_only | 1.20x | +8,+8 | 687 | 2 | 15 | 14 | 58 | 22 | 23 | 35 |
| neither | 1.00x | -8,-8 | 1027 | 1 | 5 | 7 | 6 | 1 | 1 | 1 |
| neither | 1.00x | +0,-8 | 1072 | 3 | 8 | 11 | 4 | 1 | 0 | 0 |
| neither | 1.00x | +8,-8 | 1048 | 4 | 9 | 15 | 2 | 0 | 0 | 0 |
| neither | 1.00x | -8,+0 | 1046 | 0 | 3 | 10 | 5 | 0 | 0 | 0 |
| neither | 1.00x | +0,+0 | 1108 | 0 | 12 | 20 | 4 | 0 | 1 | 1 |
| neither | 1.00x | +8,+0 | 1074 | 1 | 8 | 14 | 3 | 1 | 1 | 1 |
| neither | 1.00x | -8,+8 | 1061 | 5 | 3 | 8 | 8 | 0 | 3 | 3 |
| neither | 1.00x | +0,+8 | 1069 | 4 | 4 | 12 | 6 | 0 | 2 | 2 |
| neither | 1.00x | +8,+8 | 1038 | 4 | 5 | 10 | 6 | 1 | 6 | 5 |
| neither | 1.20x | -8,-8 | 1072 | 0 | 0 | 1 | 14 | 2 | 5 | 6 |
| neither | 1.20x | +0,-8 | 1094 | 1 | 3 | 2 | 16 | 6 | 10 | 11 |
| neither | 1.20x | +8,-8 | 1111 | 0 | 8 | 2 | 17 | 7 | 15 | 15 |
| neither | 1.20x | -8,+0 | 1098 | 1 | 3 | 2 | 15 | 7 | 10 | 10 |
| neither | 1.20x | +0,+0 | 1082 | 1 | 6 | 7 | 22 | 9 | 19 | 19 |
| neither | 1.20x | +8,+0 | 1132 | 0 | 3 | 1 | 14 | 6 | 14 | 14 |
| neither | 1.20x | -8,+8 | 1137 | 0 | 7 | 3 | 10 | 4 | 5 | 6 |
| neither | 1.20x | +0,+8 | 1139 | 0 | 5 | 4 | 14 | 7 | 9 | 10 |
| neither | 1.20x | +8,+8 | 1153 | 0 | 5 | 5 | 10 | 5 | 8 | 10 |

## Coverage of the exact join

Recipient-arm stored cells (fixed members, mapped members, neighbourhood best, winner) and how many have a stored donor counterpart at the same key. Unjoined cells cannot be scored from saved records.

| Cohort | Recipient | Level | Stored | Joined | Unjoined | Unjoined localized |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| neither | 1.00x | P3 | 10754 | 10168 | 586 | 188 |
| neither | 1.00x | P4 | 4845 | 4594 | 251 | 77 |
| neither | 1.00x | P5 | 1927 | 1903 | 24 | 4 |
| neither | 1.00x | P6 | 111 | 108 | 3 | 0 |
| neither | 1.20x | P3 | 11212 | 10168 | 1044 | 49 |
| neither | 1.20x | P4 | 5571 | 4594 | 977 | 241 |
| neither | 1.20x | P5 | 2445 | 1903 | 542 | 112 |
| neither | 1.20x | P6 | 117 | 108 | 9 | 2 |
| resize_only | 1.00x | P3 | 6517 | 6194 | 323 | 84 |
| resize_only | 1.00x | P4 | 2747 | 2674 | 73 | 34 |
| resize_only | 1.00x | P5 | 759 | 758 | 1 | 0 |
| resize_only | 1.00x | P6 | 135 | 135 | 0 | 0 |
| resize_only | 1.20x | P3 | 6789 | 6194 | 595 | 40 |
| resize_only | 1.20x | P4 | 3161 | 2674 | 487 | 167 |
| resize_only | 1.20x | P5 | 934 | 758 | 176 | 23 |
| resize_only | 1.20x | P6 | 144 | 135 | 9 | 0 |

Joined candidates by recipient-cell source: resize_only|1.00x `{"mapped": 1465, "fixed+mapped": 5911, "fixed+mapped+winner": 222, "fixed+mapped+nbhd_best": 156, "fixed": 1846, "mapped+nbhd_best": 22, "nbhd_best": 15, "fixed+mapped+nbhd_best+winner": 57, "fixed+nbhd_best+winner": 3, "fixed+winner": 3, "nbhd_best+winner": 2, "mapped+winner": 25, "mapped+nbhd_best+winner": 15, "fixed+nbhd_best": 19}`; resize_only|1.20x `{"mapped": 1472, "fixed+mapped": 5119, "fixed": 2674, "fixed+mapped+winner": 128, "fixed+mapped+nbhd_best": 116, "mapped+nbhd_best": 23, "nbhd_best": 6, "fixed+mapped+nbhd_best+winner": 87, "mapped+winner": 22, "fixed+nbhd_best+winner": 36, "fixed+winner": 34, "fixed+nbhd_best": 23, "nbhd_best+winner": 4, "mapped+nbhd_best+winner": 17}`; neither|1.00x `{"fixed+mapped": 10240, "fixed+mapped+winner": 360, "fixed": 3224, "mapped": 2441, "fixed+mapped+nbhd_best": 183, "nbhd_best": 61, "fixed+mapped+nbhd_best+winner": 101, "mapped+winner": 55, "mapped+nbhd_best": 47, "mapped+nbhd_best+winner": 20, "fixed+nbhd_best": 38, "nbhd_best+winner": 1, "fixed+nbhd_best+winner": 2}`; neither|1.20x `{"fixed+mapped": 8645, "fixed": 4870, "fixed+mapped+winner": 255, "mapped": 2422, "fixed+winner": 39, "fixed+nbhd_best+winner": 13, "fixed+mapped+nbhd_best": 154, "fixed+nbhd_best": 51, "nbhd_best": 53, "nbhd_best+winner": 6, "mapped+winner": 67, "fixed+mapped+nbhd_best+winner": 121, "mapped+nbhd_best+winner": 22, "mapped+nbhd_best": 50, "winner": 5}`.

## Reference: the 22 residual-miss person-offset cases (1.00x recipient)

The residual replay stores recipient and donor values on its full expanded support (original P3/P4 cells plus the donor winner, 3×3 dilation). `Full` counts use that support; `joined` counts use only cells the saved sweep records. Detection verdicts are the replay's full postprocessing outcomes for donor logits (`exp_logit`) and donor logits plus centerness (`exp_logit_ctr`), with recipient boxes.

| Case | Group | Localized full / joined / full∩joined | Up: ctr, logit, both (full) | Up: ctr, logit, both (joined) | Detection, logit | Detection, logit+ctr |
| --- | --- | --- | --- | --- | --- | --- |
| 119641/553211/+0,+0 | inside_all_below | 12 / 11 / 11 | 1, 0, 2 | 1, 0, 2 | operating_threshold | success |
| 119641/553211/-8,+0 | inside_all_below | 8 / 8 / 8 | 1, 0, 2 | 1, 0, 2 | operating_threshold | success |
| 132375/263934/+0,+0 | inside_all_below | 14 / 12 / 12 | 0, 0, 1 | 0, 0, 1 | operating_threshold | success |
| 138639/1250467/+0,+0 | inside_all_below | 15 / 15 / 15 | 0, 0, 1 | 0, 0, 1 | operating_threshold | success |
| 345027/2006186/-8,+0 | inside_all_below | 4 / 4 / 4 | 1, 0, 1 | 1, 0, 1 | operating_threshold | success |
| 432898/1758095/+0,+0 | inside_all_below | 3 / 3 / 3 | 0, 0, 0 | 0, 0, 0 | operating_threshold | operating_threshold |
| 445602/2021646/+0,+0 | inside_all_below | 6 / 6 / 6 | 0, 0, 1 | 0, 0, 1 | operating_threshold | success |
| 445602/2021646/+8,+0 | inside_all_below | 6 / 6 / 6 | 0, 0, 1 | 0, 0, 1 | operating_threshold | success |
| 445602/2021646/-8,+0 | inside_all_below | 6 / 6 / 6 | 0, 0, 1 | 0, 0, 1 | operating_threshold | success |
| 554002/2031960/+0,+0 | inside_all_below | 26 / 20 / 20 | 0, 0, 0 | 0, 0, 0 | operating_threshold | operating_threshold |
| 57597/1332328/+0,+0 | inside_all_below | 19 / 15 / 15 | 0, 0, 1 | 0, 0, 1 | operating_threshold | success |
| 57597/1332328/-8,+0 | inside_all_below | 21 / 16 / 16 | 0, 0, 1 | 0, 0, 1 | operating_threshold | success |
| 136715/2031586/+0,+0 | outside_p3p4 | 40 / 28 / 28 | 0, 0, 1 | 0, 0, 0 | operating_threshold | success |
| 257566/1689328/+0,+0 | outside_p3p4 | 2 / 2 / 2 | 0, 0, 0 | 0, 0, 0 | operating_threshold | operating_threshold |
| 434247/228947/+0,+0 | outside_p3p4 | 5 / 5 / 5 | 0, 0, 1 | 0, 0, 1 | operating_threshold | success |
| 434247/228947/+8,+0 | outside_p3p4 | 6 / 5 / 5 | 0, 0, 0 | 0, 0, 0 | operating_threshold | operating_threshold |
| 434247/228947/-8,+0 | outside_p3p4 | 6 / 5 / 5 | 0, 0, 0 | 0, 0, 0 | operating_threshold | operating_threshold |
| 193162/1236401/+0,+0 | outside_p5plus | 46 / 41 / 34 | 0, 0, 4 | 0, 0, 5 | operating_threshold | success |
| 193162/1236401/+8,+0 | outside_p5plus | 44 / 46 / 39 | 0, 1, 1 | 0, 1, 1 | success | success |
| 259640/1305639/+0,+0 | outside_p5plus | 29 / 30 / 25 | 1, 0, 2 | 1, 0, 2 | assignment | assignment |
| 259640/1305639/+8,+0 | outside_p5plus | 25 / 28 / 24 | 2, 1, 2 | 2, 1, 2 | assignment | assignment |
| 259640/1305639/-8,+0 | outside_p5plus | 30 / 31 / 25 | 2, 1, 2 | 2, 1, 2 | assignment | assignment |

## Checks

`{"ineligible_neither": 24, "stored_scores_checked": 93132, "ineligible_resize_only": 1, "route_keys": 12984, "route_keys_joined": 12536, "residual_shared_cells": 459, "residual_cases": 22}`

Stored scores reproduce the engine formula within 1e-06; duplicated cells within an arm agree exactly; route-gap trace logits equal the joined logits at every shared key; residual-replay recipient and donor logits and centerness equal the joined values at every shared cell (IoU within 1e-9). The donor centerness is the donor render's value at the same anchor; the 1.20x donor describes the zoomed person, so its centerness is computed for a different box than the recipient's.
