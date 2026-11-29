# Channel 229 gate, visual cue: _smoke

Discovery: 1200 cells (420 active), 385 matched pairs. Test: 1200 cells, 327 active, 327 matched pairs.

Discovery cue statistics (AUC for active vs inactive; pair win rate = active cell's cue above its neighbour's):

| cue | AUC | pair win rate |
|---|---|---|
| fg | 0.646 | 0.078 |
| vert | 0.496 | 0.54 |
| horiz | 0.531 | 0.551 |
| vert_ratio | 0.455 | 0.499 |
| contrast | 0.577 | 0.514 |

Proposed rule (from discovery only): gate opens when fg >= 0.0629 (discovery balanced accuracy 0.438).

Test set, fixed rule:
- AUC of the cue alone: 0.614
- balanced accuracy: 0.477
- matched pair win rate: 0.11009174311926606

Crops: research/audit/gate_crops/ (active left, inactive right).
