# Channel 229 gate, visual cue: smoke_rescored

Discovery: 1200 cells (420 active), 385 matched pairs.
Test: 1200 cells (327 active), 327 matched pairs.

Discovery cue statistics (AUC with tied scores at average rank; pairs = active cell vs nearest inactive neighbour):

| cue | AUC | pairs wins | ties | losses | win rate |
|---|---|---|---|---|---|
| fg | 0.430 | 30 | 312 | 43 | 0.078 |
| vert | 0.496 | 208 | 0 | 177 | 0.540 |
| horiz | 0.531 | 212 | 0 | 173 | 0.551 |
| vert_ratio | 0.455 | 192 | 0 | 193 | 0.499 |
| contrast | 0.577 | 198 | 0 | 187 | 0.514 |

Proposed rule (discovery only): gate opens when contrast >= 0.0261 (discovery balanced accuracy 0.566).

Test set, frozen rule:
- AUC of the cue alone: 0.491
- balanced accuracy, rule: 0.507
- balanced accuracy, constant all-active: 0.500; constant all-inactive: 0.500 (baseline 0.5)
- matched pairs: 180 wins, 0 ties, 147 losses (win rate 0.55)

Test pairs by image (wins / ties / losses):
- image 577735: 24 / 0 / 27
- image 376206: 74 / 0 / 31
- image 391140: 82 / 0 / 89

Auc self-check: {"all_tied_example_auc": 0.5, "separable_example_auc": 1.0}

